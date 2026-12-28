// 单帧 VAE 融合归一化和 H16 权重量化。
#include "../cuda/rotation.cuh"

namespace {
constexpr int Threads = 256;
struct alignas(16) Vec16 { bf16 x[16]; };

// 每个卷积输出通道或每张特征图共用一个缩放系数。
template<int NT>
__device__ __forceinline__ void update_peak(float peak, float* scale) {
    __shared__ float peaks[NT/32];
    const int t = threadIdx.x, lane = t % 32;
    #pragma unroll
    for (int d = 16; d; d >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    if (!lane) peaks[t/32] = peak;
    __syncthreads();
    if (t < 32) {
        peak = t < NT/32 ? peaks[t] : 0.f;
        #pragma unroll
        for (int d = NT/64; d; d >>= 1)
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
        if (!t) atomicMax(reinterpret_cast<unsigned*>(scale),
                          __float_as_uint(fmaxf(peak, 1.e-20f) / 127.f));
    }
}

__device__ __forceinline__ int4 pack16(const float (&v)[4][4], float scale) {
    const float inv = __frcp_rn(scale);
    return make_int4(rot::pack(v[0], inv), rot::pack(v[1], inv),
                     rot::pack(v[2], inv), rot::pack(v[3], inv));
}

// 启动时按输出通道量化 OHWI 权重，整行末尾对齐到 64 字节。
template<bool FindPeak>
__global__ void quantize_weight(const Vec16* src, int4* dst, float* scales, int width, int pitch) {
    const int row = blockIdx.y, col = blockIdx.x * Threads + threadIdx.x;
    if constexpr (!FindPeak) {
        if (col >= pitch) return;
    }
    float v[4][4] = {};
    float peak = 0.f;
    if (col < width) {
        const Vec16 input = src[size_t(row) * width + col];
        #pragma unroll
        for (int i = 0; i < 16; ++i) v[i/4][i%4] = fp(input.x[i]);
        peak = rot::tokens16(v);
    }
    if constexpr (FindPeak) update_peak<Threads>(peak, scales + row);
    else dst[size_t(row) * pitch + col] = pack16(v, scales[row]);
}

// ---------- 逐像素 RMSNorm + SiLU + H16 + INT8 ----------
// 动态量化先归约全图峰值，固定量化直接执行 Pack。
// BF16 卷积直接读取 Activate 的结果。
enum Mode { Peak, Pack, Activate };
template<int C>
constexpr int NormLanes = C <= 128 ? 8 : C <= 256 ? 16 : C <= 512 ? 32 : C <= 1024 ? 64 : 128;

template<int C, Mode mode>
__global__ void norm_pack(const Vec16* x, const Vec16* gamma, void* out,
                          float* scale, int pixels) {
    constexpr int Groups = C/16;
    constexpr int Lanes = NormLanes<C>;
    constexpr int NT = 128;
    const int t = threadIdx.x, lane = t % Lanes;
    const int pixel = blockIdx.x * (NT/Lanes) + t/Lanes;
    const size_t pos = size_t(pixel)*Groups + lane;
    const bool valid = pixel < pixels && lane < Groups;
    const Vec16 a = valid ? x[pos] : Vec16{};
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) sum += fp(a.x[i]) * fp(a.x[i]);
    #pragma unroll
    for (int d = (Lanes < 32 ? Lanes : 32)/2; d; d >>= 1)
        sum += __shfl_xor_sync(0xffffffff, sum, d);
    if constexpr (Lanes > 32) {
        __shared__ float parts[NT/32];
        if (!(t % 32)) parts[t/32] = sum;
        __syncthreads();
        sum = 0.f;
        #pragma unroll
        for (int j = 0; j < Lanes/32; ++j) sum += parts[(t/Lanes)*(Lanes/32)+j];
    }
    float peak = 0.f;
    if (valid) {
        const float inv = rsqrtf(sum / C + 1.e-6f);
        const Vec16 g = gamma[lane];
        Vec16 act;
        float v[4][4];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float u = fp(bf(fp(a.x[i]) * inv * fp(g.x[i])));
            act.x[i] = bf(silu_value(u));
            v[i/4][i%4] = fp(act.x[i]);
        }
        if constexpr (mode == Activate) static_cast<Vec16*>(out)[pos] = act;
        else {
            peak = rot::tokens16(v);
            if constexpr (mode == Pack) static_cast<int4*>(out)[pos] = pack16(v, *scale);
        }
    }
    if constexpr (mode == Peak) update_peak<NT>(peak, scale);
}

template<int C>
void norm_launch(const Vec16* x, const Vec16* gamma, void* out, float* scale,
                 int pixels, int mode, cudaStream_t stream) {
    constexpr int rows = 128/NormLanes<C>;
    const int blocks = (pixels + rows-1) / rows;
    if (mode == Peak) norm_pack<C,Peak><<<blocks,128,0,stream>>>(x,gamma,out,scale,pixels);
    else if (mode == Pack) norm_pack<C,Pack><<<blocks,128,0,stream>>>(x,gamma,out,scale,pixels);
    else norm_pack<C,Activate><<<blocks,128,0,stream>>>(x,gamma,out,scale,pixels);
}

}  // namespace

// Vec16 只用于内部向量化访存，不能出现在 Linux 动态库的导出签名中。
OP int vae_norm(const bf16* input, const bf16* weight, void* out, float* scale,
                int pixels, int c, int mode, cudaStream_t stream) {
    if (pixels <= 0 || mode < Peak || mode > Activate) return cudaErrorInvalidValue;
    auto* x = reinterpret_cast<const Vec16*>(input);
    auto* gamma = reinterpret_cast<const Vec16*>(weight);
    switch (c) {
    case 96: norm_launch<96>(x,gamma,out,scale,pixels,mode,stream); break;
    case 192: norm_launch<192>(x,gamma,out,scale,pixels,mode,stream); break;
    case 384: norm_launch<384>(x,gamma,out,scale,pixels,mode,stream); break;
    case 768: norm_launch<768>(x,gamma,out,scale,pixels,mode,stream); break;
    case 144: norm_launch<144>(x,gamma,out,scale,pixels,mode,stream); break;
    case 288: norm_launch<288>(x,gamma,out,scale,pixels,mode,stream); break;
    case 576: norm_launch<576>(x,gamma,out,scale,pixels,mode,stream); break;
    case 1152: norm_launch<1152>(x,gamma,out,scale,pixels,mode,stream); break;
    default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

OP int vae_pack_weight(const bf16* input, int4* q, float* scales, int rows, int width,
                       int pitch, cudaStream_t stream) {
    if (rows <= 0 || rows > 65535 || width <= 0 || pitch < width)
        return cudaErrorInvalidValue;
    auto* x = reinterpret_cast<const Vec16*>(input);
    auto status = cudaMemsetAsync(scales, 0, rows*sizeof(float), stream);
    if (status != cudaSuccess) return status;
    const dim3 grid((pitch + Threads - 1) / Threads, rows);
    quantize_weight<true><<<grid,Threads,0,stream>>>(x,q,scales,width,pitch);
    quantize_weight<false><<<grid,Threads,0,stream>>>(x,q,scales,width,pitch);
    return cudaGetLastError();
}

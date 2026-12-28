// 共用 ConvRot、归约和 INT8 打包。不同精度的舍入规则在编译期选择。
#include "rotation.cuh"

namespace {
__device__ __forceinline__ float warp_max(float x) {
    #pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, offset));
    return x;
}

__device__ __forceinline__ float round_bf16(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

// BF16 路径保留原始 scale，计算时对除数和商舍入。FP32 路径使用对称范围。
enum class Quant { Bf16, Fp32 };

template<Quant Q>
__device__ __forceinline__ float scale_of(float peak) {
    if constexpr (Q == Quant::Bf16)
        return fmaxf(peak * (1.f / 127.f), 1.e-30f);
    else
        return fmaxf(peak, 1.e-20f) * (1.f / 127.f);
}

// 先在 warp 内归约，再由第一个 warp 汇总整行的最大绝对值。
template<int Threads, Quant Q>
__device__ __forceinline__ float row_divisor(float peak, float* scales) {
    static_assert(Threads % 32 == 0 && Threads <= 1024);
    __shared__ float peaks[Threads / 32];
    __shared__ float scale;
    const int t = threadIdx.x;
    peak = warp_max(peak);
    if (t % 32 == 0) peaks[t / 32] = peak;
    __syncthreads();

    if (t < 32) {
        peak = warp_max(t < Threads / 32 ? peaks[t] : 0.f);
        if (t == 0) scales[blockIdx.x] = scale = scale_of<Q>(peak);
    }
    __syncthreads();
    if constexpr (Q == Quant::Bf16) return round_bf16(scale);
    else return scale;
}

template<Quant Q>
__device__ __forceinline__ int8_t quantize_value(float x, float divisor) {
    if constexpr (Q == Quant::Bf16) {
        const float value = round_bf16(round_bf16(x) / divisor);
        return static_cast<int8_t>(__float2int_rn(fminf(127.f, fmaxf(-128.f, value))));
    } else {
        const float value = x / divisor;
        return static_cast<int8_t>(__float2int_rn(fmaxf(-127.f, fminf(127.f, value))));
    }
}

struct alignas(16) Input8 { bf16 v[8]; };
struct alignas(8) Output8 { int8_t v[8]; };

__device__ __forceinline__ float peak8(const float (&v)[8], float peak = 0.f) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) peak = fmaxf(peak, fabsf(v[i]));
    return peak;
}

template<Quant Q>
__device__ __forceinline__ Output8 pack8(const float (&v)[8], float divisor) {
    Output8 out;
    #pragma unroll
    for (int i = 0; i < 8; ++i) out.v[i] = quantize_value<Q>(v[i], divisor);
    return out;
}

// 保留独立量化，作为分离版对照。
__global__ void quantize_kernel(const float* x, int8_t* q, float* scales, int k) {
    const size_t row = size_t(blockIdx.x) * k;
    float peak = 0.0f;
    for (int i = threadIdx.x; i < k; i += blockDim.x)
        peak = fmaxf(peak, fabsf(x[row + i]));
    const float divisor = row_divisor<256, Quant::Bf16>(peak, scales);
    for (int i = threadIdx.x; i < k; i += blockDim.x)
        q[row + i] = quantize_value<Quant::Bf16>(x[row + i], divisor);
}

using rot::h4;
using rot::rotate_group;

// 各条路径共用这一段：每个 warp 旋转连续的 256 个元素，整行共享一个 scale。
template<int threads, int batches>
__device__ __forceinline__ void rotate_and_store(float (&values)[batches][8],
                                                Output8* q, float* scales) {
    const size_t start = size_t(blockIdx.x) * batches * threads + threadIdx.x;
    float peak = 0.0f;
    #pragma unroll
    for (int b = 0; b < batches; ++b) {
        rotate_group(values[b]);
        peak = peak8(values[b], peak);
    }

    const float divisor = row_divisor<threads, Quant::Bf16>(peak, scales);
    #pragma unroll
    for (int b = 0; b < batches; ++b)
        q[start + b * threads] = pack8<Quant::Bf16>(values[b], divisor);
}

// 可直接接两个独立的 gate、up 投影，或 DiT 单个 [M, 2K] 的 gate_up 投影。
template<int K, bool SwiGLU = false, bool Packed = false, int Threads = 512>
__global__ void fused_kernel(const Input8* x, Output8* q, float* scales, const Input8* up = nullptr) {
    constexpr int batches = K / (Threads * 8);
    static_assert(K % (Threads * 8) == 0);
    float values[batches][8];
    const size_t start = size_t(blockIdx.x) * (Packed ? 2 : 1) * (K / 8) + threadIdx.x;
    #pragma unroll
    for (int b = 0; b < batches; ++b) {
        const size_t idx = start + b * Threads;
        const Input8 input = x[idx];
        if constexpr (SwiGLU) {
            const Input8 other = Packed ? x[idx + K / 8] : up[idx];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = fp(input.v[i]);
                values[b][i] = round_bf16(silu_value(v) * fp(other.v[i]));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) values[b][i] = fp(input.v[i]);
        }
    }
    rotate_and_store<Threads>(values, q, scales);
}

// ---------- 融合归一化 ----------
// 每行固定 256 个线程，按列分摊，保持与 norm.cu 相同的归约顺序。
// 4096 维没有尾部检查。1152 维的最后 128 个空位不参与方差计算。
template<int Width, bool Center, bool Add = false>
__device__ __forceinline__ float normalize_row(const bf16* x, float (&a)[(Width + 255) / 256],
                                                float eps, const bf16* residual = nullptr,
                                                bf16* sum = nullptr) {
    constexpr int count = (Width + 255) / 256;
    const int t = threadIdx.x;
    float mean = 0.f;
    #pragma unroll
    for (int j = 0; j < count; ++j) {
        const int col = t + j * 256;
        if constexpr (Width % 256 != 0) {
            if (col >= Width) {
                a[j] = 0.f;
                continue;
            }
        }
        float v = fp(x[col]);
        if constexpr (Add) {
            v = round_bf16(v + fp(residual[col]));
            sum[col] = bf(v);
        }
        a[j] = v;
        if constexpr (Center) mean += v;
    }
    if constexpr (Center) mean = sum256(mean) / float(Width);
    float squares = 0.f;
    #pragma unroll
    for (int j = 0; j < count; ++j) {
        if constexpr (Width % 256 != 0) {
            if (t + j * 256 >= Width) continue;
        }
        a[j] -= mean;
        squares += a[j] * a[j];
    }
    return rsqrtf(sum256(squares) / float(Width) + eps);
}

// RMSNorm 可融合残差。DiT 的 LayerNorm 使用逐通道或逐元素调制。
template<bool LayerNorm, bool Add>
__global__ void norm_quant_kernel(const bf16* x, const bf16* param, const bf16* residual,
                                  bf16* sum, Output8* q, float* scales, float eps, bool broadcast) {
    __shared__ __align__(16) float tile[4096];
    const int t = threadIdx.x;
    const size_t base = size_t(blockIdx.x) * 4096;
    float a[16];
    const float inv = normalize_row<4096, LayerNorm, Add>(
        x + base, a, eps, Add ? residual + base : nullptr, Add ? sum + base : nullptr);
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int col = t + j * 256;
        float z = a[j] * inv;
        if constexpr (LayerNorm) z *= 1.f + fp(param[(broadcast ? 0 : base) + col]);
        else z = round_bf16(z) * fp(param[col]);
        tile[col] = round_bf16(z);
    }
    __syncthreads();

    // 从按列归约布局切换到每线程 8 个连续元素。中间张量不写回显存。
    float values[2][8];
    #pragma unroll
    for (int b = 0; b < 2; ++b) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) values[b][i] = tile[(b * 256 + t) * 8 + i];
    }
    rotate_and_store<256>(values, q, scales);
}
}  // namespace

OP int quantize(const float* x, int8_t* q, float* scales, int m, int k, cudaStream_t stream) {
    if (m <= 0 || k <= 0) return cudaErrorInvalidValue;
    quantize_kernel<<<m, 256, 0, stream>>>(x, q, scales, k);
    return cudaGetLastError();
}

OP int convrot_quantize(const __nv_bfloat16* x, int8_t* q, float* scales,
                            int m, int k, cudaStream_t stream) {
    if (m <= 0 || uintptr_t(x) % 16 || uintptr_t(q) % 8) return cudaErrorInvalidValue;
    auto* input = reinterpret_cast<const Input8*>(x);
    auto* output = reinterpret_cast<Output8*>(q);
    if (k == 4096)
        fused_kernel<4096><<<m, 512, 0, stream>>>(input, output, scales);
    else if (k == 12288)
        fused_kernel<12288><<<m, 512, 0, stream>>>(input, output, scales);
    else
        return cudaErrorInvalidValue;
    return cudaGetLastError();
}

// 导出函数只接收张量指针。匿名命名空间中的向量类型留在函数内部，避免 GCC 隐藏符号。
OP int swiglu_quantize(const bf16* gate, const bf16* up_data, int8_t* out, float* scales,
                       int m, int threads, cudaStream_t stream) {
    if (m <= 0 || ((uintptr_t(gate) | uintptr_t(up_data)) % 16) || uintptr_t(out) % 8)
        return cudaErrorInvalidValue;
    auto* x = reinterpret_cast<const Input8*>(gate);
    auto* up = reinterpret_cast<const Input8*>(up_data);
    auto* q = reinterpret_cast<Output8*>(out);
    if (threads == 512) {
        if (up) fused_kernel<12288,true,false,512><<<m,512,0,stream>>>(x,q,scales,up);
        else fused_kernel<12288,true,true,512><<<m,512,0,stream>>>(x,q,scales);
    } else if (threads == 768) {
        if (up) fused_kernel<12288,true,false,768><<<m,768,0,stream>>>(x,q,scales,up);
        else fused_kernel<12288,true,true,768><<<m,768,0,stream>>>(x,q,scales);
    } else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

OP int norm_quantize(const bf16* x, const bf16* param, const bf16* residual, bf16* sum,
                     int8_t* out, float* scales, int m, float eps, int mode, cudaStream_t stream) {
    if (m <= 0 || uintptr_t(out) % 8 || !(eps > 0.f)) return cudaErrorInvalidValue;
    auto* q = reinterpret_cast<Output8*>(out);
    if (mode == 0 && residual && sum)
        norm_quant_kernel<false,true><<<m,256,0,stream>>>(x,param,residual,sum,q,scales,eps,true);
    else if (mode == 0 && !residual && !sum)
        norm_quant_kernel<false,false><<<m,256,0,stream>>>(x,param,nullptr,nullptr,q,scales,eps,true);
    else if (mode == 1 || mode == 2)
        norm_quant_kernel<true,false><<<m,256,0,stream>>>(x,param,nullptr,nullptr,q,scales,eps,mode == 1);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

// ---------- FP32 权重旋转，尾组按实际宽度拆分 ----------

namespace {
// 每个 warp 处理一组。8 和 128 维在最后多做一级归一化 H2。
__device__ void small_group(const float* x, float* y, int size) {
    __shared__ float tile[128];
    const int lane = threadIdx.x;
    for (int i = lane; i < size; i += 32) tile[i] = x[i];
    __syncwarp();

    int step = 1;
    for (; step * 4 <= size; step *= 4) {
        if (lane < size / 4) {
            const int i = (lane / step) * 4 * step + lane % step;
            h4(tile[i], tile[i+step], tile[i+2*step], tile[i+3*step]);
        }
        __syncwarp();
    }
    if (step < size) {
        for (int i = lane; i < step; i += 32) {
            const float a = tile[i], b = tile[i+step];
            tile[i] = (a + b) * 0.7071067811865475f;
            tile[i+step] = (a - b) * 0.7071067811865475f;
        }
        __syncwarp();
    }
    for (int i = lane; i < size; i += 32) y[i] = tile[i];
}

__global__ void rotate_rows(const float* x, float* y, int k) {
    const int group = blockIdx.y, full = k / 256;
    const int row = blockIdx.x * k;
    if (group < full) {
        const int start = row + group * 256 + threadIdx.x * 8;
        float data[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) data[i] = x[start+i];
        rotate_group(data);
        #pragma unroll
        for (int i = 0; i < 8; ++i) y[start+i] = data[i];
        return;
    }
    // 按 2 的幂拆分不足 256 维的尾部，避免补零改变旋转结果。
    int start = row + full * 256, size = k - full * 256;
    for (int i = full; i < group; ++i) {
        const int width = 1 << (31 - __clz(size));
        start += width;
        size -= width;
    }
    small_group(x + start, y + start, 1 << (31 - __clz(size)));
}
}  // namespace

OP int convrot_fp32(const float* x, float* y, int rows, int k, cudaStream_t stream) {
    if (rows <= 0 || k <= 0 || k % 8) return cudaErrorInvalidValue;
    int groups = k / 256;
    for (int tail = k % 256; tail; tail &= tail - 1) ++groups;
    rotate_rows<<<dim3(rows, groups), 32, 0, stream>>>(x, y, k);
    return cudaGetLastError();
}

// ---------- 融合输入量化 ----------
// 与文本路径共用旋转、归约和访存实现。这里仅在归一化或激活后舍入到 BF16，
// 后续的旋转和逐行缩放均保持 FP32，与对应的权重量化规则一致。

namespace input_quant {
enum Mode { Plain, Norm, Gelu };

// 视觉投影使用标准 LayerNorm，缩放与偏置分别舍入。
__device__ __forceinline__ void normalize(const bf16* x, const bf16* w, const bf16* b, float* tile) {
    float a[5];
    const float inv = normalize_row<1152, true>(x, a, 1.e-6f);
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        int c = threadIdx.x + 256*i;
        // 与 norm.cu 的可选仿射参数一致，防止编译器把缩放和偏置合为 FMA。
        if (c < 1152) tile[c] = round_bf16(__fmul_rn(a[i]*inv, fp(w[c])) + fp(b[c]));
    }
    __syncthreads();
}

// 一个 block 处理一行。warp 0 处理非 256 维的尾部，其余 warp 各旋转一整组。
template<Mode M, int Threads>
__global__ void project_input(const bf16* src, const bf16* w, const bf16* b,
                              Output8* dst, float* scales) {
    constexpr int K = M == Gelu ? 4304 : 1152;
    constexpr int Padded = (K+31)/32*32;
    constexpr int Full = K / 256;
    static_assert(Threads >= (Full+1)*32 && (M != Norm || Threads == 256));
    __shared__ float tail[256];
    const int t = threadIdx.x, warp = t/32, lane = t%32;
    const int col = (warp ? warp-1 : Full)*256 + lane*8;
    const bf16* x = src + blockIdx.x*K;
    float v[8] = {};
    if constexpr (M == Norm) {
        __shared__ float tile[1152];
        normalize(x, w, b, tile);
        if (warp <= Full && col < K) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = tile[col+i];
        }
    } else if (col < K) {
        Input8 input = *reinterpret_cast<const Input8*>(x+col);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float z = fp(input.v[i]);
            if constexpr (M == Gelu) {
                z = round_bf16(gelu_tanh_value(z));
            }
            v[i] = z;
        }
    }
    if (warp == 0) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) tail[lane*8+i] = v[i];
        __syncwarp();
        small_group(tail, tail, 128);
        __syncwarp();
        if constexpr (M == Gelu) {
            small_group(tail+128, tail+128, 64);
            __syncwarp();
            small_group(tail+192, tail+192, 16);
            __syncwarp();
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = tail[lane*8+i];
    } else if (warp <= Full) {
        rotate_group(v);
    }
    const float scale = row_divisor<Threads, Quant::Fp32>(peak8(v), scales);
    // FC2 末尾的 16 个元素保持为零，未参与旋转。
    if (warp <= Full && col < Padded)
        dst[blockIdx.x * (Padded / 8) + col / 8] = pack8<Quant::Fp32>(v, scale);
}

// 72 = 64 + 8。8 个 lane 协作一行，首个 lane 单独处理最后 8 项。
__device__ __forceinline__ void read8(const bf16* x, float (&v)[8]) {
    Input8 a = *reinterpret_cast<const Input8*>(x);
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = fp(a.v[i]);
}

template<bool Center = false>
__device__ __forceinline__ void head_row(const bf16* src, Output8* dst, float* scales,
                                         int n, int padded, int row, const float* mean = nullptr) {
    const int lane = threadIdx.x % 8;
    const int index = blockIdx.y*padded + row;
    // 每个 warp 的 4 行必须全部参加 shuffle，补齐的行参与计算但输入置零。
    float a[8] = {}, b[8] = {};
    if (row < n) {
        const bf16* x = src + (blockIdx.y*n + row)*72;
        read8(x+lane*8, a);
        if (lane == 0) read8(x+64, b);
        if constexpr (Center) {
            const float* mu = mean + blockIdx.y*72;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                a[i] -= mu[lane*8+i];
                if (lane == 0) b[i] -= mu[64+i];
            }
        }
    }
    rotate_group<64>(a);
    float peak = peak8(a);
    if (lane == 0) {
        h4(b[0],b[1],b[2],b[3]);
        h4(b[4],b[5],b[6],b[7]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float lo = b[j], hi = b[j+4];
            b[j] = (lo+hi)*0.7071067811865475f;
            b[j+4] = (lo-hi)*0.7071067811865475f;
        }
        peak = fmaxf(peak,peak8(b));
    }
    #pragma unroll
    for (int i = 4; i; i >>= 1) peak = fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,i));
    const float s = scale_of<Quant::Fp32>(peak);
    dst[index*9+lane] = pack8<Quant::Fp32>(a, s);
    if (lane == 0) {
        dst[index*9+8] = pack8<Quant::Fp32>(b, s);
        scales[index] = s;
    }
}

// 读取 K 时完成去均值，复用原 64+8 旋转和逐行 INT8 量化。
__global__ void center_quant(const bf16* q, const bf16* k, const float* mean,
                             Output8* qo, Output8* ko, float* qs, float* ks, int n) {
    int row = blockIdx.x*16 + threadIdx.x/8;
    int nq = (n+15)/16*16, nk = (n+63)/64*64;
    if (row < nq) head_row(q,qo,qs,n,nq,row);
    head_row<true>(k,ko,ks,n,nk,row,mean);
}
}  // namespace input_quant

OP int quantize_input(const bf16* x, const bf16* w, const bf16* b, int8_t* out,
                      float* s, int m, int k, int mode, cudaStream_t stream) {
    using namespace input_quant;
    if (m <= 0) return cudaErrorInvalidValue;
    auto* y = reinterpret_cast<Output8*>(out);
    if (mode == Plain && k == 1152)
        project_input<Plain,160><<<m,160,0,stream>>>(x,w,b,y,s);
    else if (mode == Norm && k == 1152 && w && b)
        project_input<Norm,256><<<m,256,0,stream>>>(x,w,b,y,s);
    else if (mode == Gelu && k == 4304)
        project_input<Gelu,544><<<m,544,0,stream>>>(x,w,b,y,s);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

OP int quantize_qk72(const bf16* q, const bf16* k, const float* mean,
                     int8_t* q_out, int8_t* k_out, float* qs, float* ks,
                     int heads, int n, cudaStream_t stream) {
    if (heads <= 0 || n <= 0) return cudaErrorInvalidValue;
    auto* qo = reinterpret_cast<Output8*>(q_out);
    auto* ko = reinterpret_cast<Output8*>(k_out);
    dim3 grid((n + 63) / 64 * 4, heads);
    input_quant::center_quant<<<grid, 128, 0, stream>>>(q, k, mean, qo, ko, qs, ks, n);
    return cudaGetLastError();
}

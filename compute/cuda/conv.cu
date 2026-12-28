// NHWC × OHWI 的 INT8 3×3 互相关。直接读取邻域，避免展开 im2col。
#include "common.cuh"

namespace {
// ---------- 隐式 GEMM，M = 输出像素数，N = 输出通道，K = 9 × 输入通道 ----------
struct Conv {
    const int8_t *x, *w;
    const float *xs, *ws;
    const bf16 *bias, *skip;
    bf16* y;
    int h, w_in, ci, co, oh, ow, stride, top, left, pitch;
};

struct Pixel { int y, x; };
constexpr int WeightAlign = 64;

// K 按 [卷积位置, 通道] 排列。每个线程的 16 字节片段自行跨越通道边界，
// 144/288 等宽度只在整个 K 末尾补零，无需对九个位置分别补齐。
template<int BM, int BN, int NT, bool Upsample, int C, int BK, bool Direct>
__device__ __forceinline__ void prefetch(const Conv& a, unsigned dst, const Pixel* pixels,
                                         int offset, int& tap, int& channel) {
    constexpr int Parts = BK / 16;
    if (offset < (C ? 9*C : a.pitch)) {
        // 固定通道可以直接按 K 偏移定位卷积位置，避免依赖上一轮通道计数。
        if constexpr (C && (C % BK == 0 || Direct)) {
            const int lane_offset = (threadIdx.x % Parts) * 16;
            const int k = offset + (C % BK == 0 ? 0 : lane_offset);
            tap = k / C;
            channel = k % C + (C % BK == 0 ? lane_offset : 0);
        }
        const int dy = tap / 3, dx = tap - dy * 3;
        const int t = threadIdx.x;
        #pragma unroll
        for (int i = 0; i < (BM * Parts + NT-1) / NT; ++i) {
            const int r = (t + i * NT) / Parts;
            if constexpr (BM * Parts % NT) { if (r >= BM) continue; }
            const int y = pixels[i].y + dy, x = pixels[i].x + dx;
            // 最近邻放大时直接映射回原图，不创建放大四倍的输入。
            constexpr int factor = Upsample ? 2 : 1;
            const bool valid = tap < 9 && unsigned(y) < unsigned(a.h * factor)
                                       && unsigned(x) < unsigned(a.w_in * factor);
            const size_t index = (size_t(y / factor) * a.w_in + x / factor) * a.ci + channel;
            const int8_t* from = valid ? a.x + index : a.x;
            const unsigned to = dst + 16 * tile::shared_index<BK>(r, t % Parts);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(to), "l"(from), "r"(valid ? 16 : 0) : "memory");
        }
        const int n0 = blockIdx.y * BN;
        const int8_t* w = a.w + size_t(n0) * a.pitch + offset;
        tile::copy_tile<BN,BK,NT,(C == 0 || C % BN != 0)>(dst + BM * BK, w, a.pitch, a.co - n0);
        if constexpr (!C || (C % BK != 0 && !Direct)) {
            channel += BK;
            if (channel >= a.ci) {
                channel -= a.ci;
                ++tap;
            }
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

// C=0 保留动态通道路径。固定通道只用于输入、输出通道相同的卷积。
template<int BM, int BN, int WM, int WN, bool Upsample, int C=0, int BK=64, int Stages=3, bool Direct=false>
__global__ void conv3(Conv a) {
    if constexpr (C) {
        a.ci = a.co = C;
        a.pitch = (9*C + WeightAlign-1) / WeightAlign * WeightAlign;
    }
    constexpr int NT = 32 * (BM / WM) * (BN / WN);
    constexpr int Bytes = (BM + BN) * BK;
    constexpr int Parts = BK / 16;
    static_assert(BM % WM == 0 && BN % WN == 0 && WM % 16 == 0 && WN % 16 == 0);
    static_assert(Stages * Bytes <= 49152 && Stages >= 2);
    static_assert(BK == 32 || BK == 64);
    __shared__ __align__(16) int8_t storage[Stages * Bytes];
    const unsigned base = __cvta_generic_to_shared(storage);
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    const int wr = warp / (BN / WN) * WM, wc = warp % (BN / WN) * WN;
    const int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN;
    const int batch = blockIdx.z, m = a.oh * a.ow;
    a.x += size_t(batch) * a.h * a.w_in * a.ci;

    // 每个线程只算一次空间坐标。末块多余行不写回，读取也受边界保护。
    constexpr int Loads = (BM * Parts + NT-1) / NT;
    Pixel pixels[Loads];
    #pragma unroll
    for (int i = 0; i < Loads; ++i) {
        const int row = m0 + (t + i * NT) / Parts;
        const int y = row / a.ow, x = row - y * a.ow;
        pixels[i] = {y * a.stride - a.top, x * a.stride - a.left};
    }

    int tap = 0, channel = (t % Parts) * 16;
    int acc[WM/16][WN/8][4] = {};
    #pragma unroll
    for (int s = 0; s < Stages - 1; ++s)
        prefetch<BM,BN,NT,Upsample,C,BK,Direct>(a, base + s*Bytes, pixels, s*BK, tap, channel);
    int read = 0, write = Stages - 1;
    #pragma unroll 1
    for (int k = 0; k < (C ? 9*C : a.pitch); k += BK) {
        asm volatile("cp.async.wait_group %0;" :: "n"(Stages - 2) : "memory");
        __syncthreads();
        prefetch<BM,BN,NT,Upsample,C,BK,Direct>(a, base + write*Bytes, pixels,
                                                k + (Stages-1)*BK, tap, channel);
        const unsigned slot = base + read * Bytes;
        #pragma unroll
        for (int p = 0; p < BK; p += 32) {
            int q[WM/16][4];
            #pragma unroll
            for (int i = 0; i < WM/16; ++i)
                tile::load_fragment<BK>(q[i], slot, wr + i*16, p);
            #pragma unroll
            for (int j = 0; j < WN/16; ++j) {
                int b[4];
                tile::load_fragment<BK>(b, slot + BM*BK, wc + j*16, p);
                const int lo[2] = {b[0], b[2]}, hi[2] = {b[1], b[3]};
                #pragma unroll
                for (int i = 0; i < WM/16; ++i) {
                    tile::mma(acc[i][2*j], q[i], lo);
                    tile::mma(acc[i][2*j+1], q[i], hi);
                }
            }
        }
        write = read;
        read = (read + 1) % Stages;
    }

    // INT32 累加完全部九个位置，再反量化、加偏置和可选的同形残差。
    const float scale = a.xs[batch];
    #pragma unroll
    for (int j = 0; j < WN/8; ++j) {
        const int c = n0 + wc + j*8 + lane%4*2;
        if constexpr (!C || C % BN != 0) {
            if (c >= a.co) continue;
        }
        const float s0 = scale * a.ws[c], s1 = scale * a.ws[c+1];
        const float b0 = a.bias ? fp(a.bias[c]) : 0.f;
        const float b1 = a.bias ? fp(a.bias[c+1]) : 0.f;
        #pragma unroll
        for (int i = 0; i < WM/16; ++i) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = m0 + wr + i*16 + lane/4 + h*8;
                if (r >= m) continue;
                const size_t index = (size_t(batch)*m + r) * a.co + c;
                float lo = float(acc[i][j][2*h]) * s0 + b0;
                float hi = float(acc[i][j][2*h+1]) * s1 + b1;
                if (a.skip) {
                    lo += fp(a.skip[index]);
                    hi += fp(a.skip[index+1]);
                }
                *reinterpret_cast<__nv_bfloat162*>(a.y + index) = __floats2bfloat162_rn(lo, hi);
            }
        }
    }
}

template<int BM, int BN, int WM, int WN, int C=0, int BK=64, int Stages=3, bool Direct=false>
void launch(Conv a, int batch, bool upsample, cudaStream_t stream) {
    const dim3 grid((a.oh*a.ow + BM-1)/BM, (a.co + BN-1)/BN, batch);
    constexpr int nt = 32 * (BM/WM) * (BN/WN);
    if constexpr (C == 0) {
        if (upsample) {
            conv3<BM,BN,WM,WN,true><<<grid,nt,0,stream>>>(a);
            return;
        }
    }
    conv3<BM,BN,WM,WN,false,C,BK,Stages,Direct><<<grid,nt,0,stream>>>(a);
}
}  // namespace

OP int conv3_int8(const int8_t* x, const int8_t* w, const float* xs, const float* ws,
                 const bf16* bias, const bf16* skip, bf16* y,
                 int batch, int h, int width, int ci, int co, int oh, int ow,
                 int stride, int top, int left, int upsample, cudaStream_t stream) {
    if (ci < WeightAlign || ci % 16 || co <= 0 || co % 16 || batch <= 0 || batch > 65535 ||
        h <= 0 || width <= 0 || oh <= 0 || ow <= 0 || (stride != 1 && stride != 2))
        return cudaErrorInvalidValue;
    const int pitch = (9*ci + WeightAlign-1) / WeightAlign * WeightAlign;
    Conv a{x,w,xs,ws,bias,skip,y,h,width,ci,co,oh,ow,stride,top,left,pitch};
    // 同通道主干按实测选择分块。144 通道保留动态实现，放大和变通道也走原路径。
    const int fixed = !upsample && ci == co && stride == 1 ? ci : 0;
    if (fixed == 1152) launch<128,128,32,64,1152>(a,batch,false,stream);
    else if (fixed == 576) launch<96,144,48,48,576>(a,batch,false,stream);
    else if (fixed == 288) launch<96,144,48,48,288,64,3,true>(a,batch,false,stream);
    else if (co % 128 == 0) launch<128,128,64,32>(a,batch,upsample,stream);
    else if (co % 144 == 0) launch<96,144,48,48>(a,batch,upsample,stream);
    else launch<128,96,64,48>(a,batch,upsample,stream);
    return cudaGetLastError();
}

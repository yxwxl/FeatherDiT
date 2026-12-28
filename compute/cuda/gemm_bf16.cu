// BF16 输入，FP32 累加。视觉投影加偏置后舍入，DiT 辅助投影可省略偏置。
#include "gemm.cuh"

namespace {
template<int B, bool Bias, bool Tail>
__global__ void linear(const bf16* x, const bf16* w, const bf16* bias,
                       bf16* out, int m, int n, int k) {
    constexpr int W = B / 2;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int wr = warp / 2 * W, wc = warp % 2 * W;
    const int m0 = blockIdx.x * B, n0 = blockIdx.y * B;
    float acc[W/16][W/8][4] = {};
    tile::multiply<B,B,64,W,W,3,Tail,Bias>(
        reinterpret_cast<const int8_t*>(x + size_t(m0)*k),
        reinterpret_cast<const int8_t*>(w + size_t(n0)*k), k*2, m-m0, wr, wc, acc);

    const int r0 = m0 + wr + lane / 4, c0 = n0 + wc + lane % 4 * 2;
    #pragma unroll
    for (int j = 0; j < W/8; ++j) {
        const int c = c0 + j * 8;
        float2 b{};
        if constexpr (Bias) b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + c));
        #pragma unroll
        for (int i = 0; i < W/16; ++i) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = r0 + i * 16 + h * 8;
                if constexpr (Tail) { if (r >= m) continue; }
                auto* dst = reinterpret_cast<__nv_bfloat162*>(out + size_t(r) * n + c);
                float lo = acc[i][j][2*h], hi = acc[i][j][2*h+1];
                if constexpr (Bias) { lo += b.x; hi += b.y; }
                *dst = __floats2bfloat162_rn(lo, hi);
            }
        }
    }
}

template<int B>
void project(const bf16* x, const bf16* w, bf16* out, int m, int n, int k, cudaStream_t stream) {
    const dim3 grid((m+B-1)/B, n/B);
    if (m % B) linear<B,false,true><<<grid,128,0,stream>>>(x,w,nullptr,out,m,n,k);
    else linear<B,false,false><<<grid,128,0,stream>>>(x,w,nullptr,out,m,n,k);
}
}  // namespace

OP int gemm_bf16(const bf16* x, const bf16* w, const bf16* bias, bf16* out,
                 int m, int n, int k, cudaStream_t stream) {
    if (m <= 0 || n <= 0 || k <= 0 || k % 32 || (n % 128 && (bias || n != 64)))
        return cudaErrorInvalidValue;
    if (bias) {
        dim3 grid((m + 127) / 128, n / 128);
        linear<128,true,true><<<grid,128,0,stream>>>(x, w, bias, out, m, n, k);
    } else if (m <= 4) {
        tile::small_rows<<<dim3(n/8,m),256,0,stream>>>(x, w, nullptr, nullptr, out, n, k);
    } else if (n == 64) project<64>(x,w,out,m,n,k,stream);
    else project<128>(x,w,out,m,n,k,stream);
    return cudaGetLastError();
}

// Y[M,N] = (X[M,K] @ W[N,K]^T) * x_scale[M,1] * w_scale[1,N]
// 文本使用合并投影或残差写回。视觉投影按 K 选择分块并融合偏置。
#include "gemm.cuh"
#include <type_traits>

namespace {
using Pair = __nv_bfloat162;

// 每次写回相邻两列。先乘行缩放再乘列缩放，舍入到 BF16 后才加偏置和残差。
__device__ __forceinline__ Pair dequantize_pair(int lo, int hi, float scale, const float* ws) {
    return __floats2bfloat162_rn(float(lo) * scale * ws[0], float(hi) * scale * ws[1]);
}

struct Args {
    const int8_t *x, *w;
    const float *xs, *ws;
    bf16* y;
    int m, n, k;
};

// 沿 N 维逻辑拼接。每个 block 只访问一块权重，保留各自的 Scale 和输出地址。
struct Joined { Args a, b, c; };
struct Plain { Args a; };
struct Skip { Args a; const bf16* residual; };
struct Gated { Args a; const bf16 *residual, *gate; int prefix; };

template<class Params>
__device__ __forceinline__ Args select(const Params& g, int&) { return g.a; }
__device__ __forceinline__ Args select(const Joined& g, int& col) {
    if (col < g.a.n) return g.a;
    col -= g.a.n;
    if (col < g.b.n) return g.b;
    col -= g.b.n;
    return g.c;
}

// 文本和 DiT 主干共享分块与写回。最后的 64 通道输出使用小分块。
constexpr int BK = 64, Stages = 3;

template<bool Tail, int BM, int BN, int WM, int WN, class Params>
__global__ void tiled_kernel(Params args) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int wr = (warp / (BN / WN)) * WM, wc = (warp % (BN / WN)) * WN;
    const int m0 = blockIdx.x * BM;
    int n0 = blockIdx.y * BN;
    const Args g = select(args, n0);
    const int8_t* x = g.x + size_t(m0) * g.k;
    const int8_t* w = g.w + size_t(n0) * g.k;
    int acc[WM / 16][WN / 8][4] = {};

    tile::multiply<BM, BN, BK, WM, WN, Stages, Tail>(x, w, g.k, g.m - m0, wr, wc, acc);

    // 在寄存器中完成反量化和可选残差加法，直接写回 BF16。
    #pragma unroll
    for (int i = 0; i < WM / 16; ++i) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = m0 + wr + lane / 4 + 16 * i + 8 * h;
            if constexpr (Tail) { if (r >= g.m) continue; }
            const float scale = g.xs[r];
            #pragma unroll
            for (int j = 0; j < WN / 8; ++j) {
                const int c = n0 + wc + j * 8 + (lane % 4) * 2;
                const size_t index = size_t(r) * g.n + c;
                Pair value = dequantize_pair(acc[i][j][2*h], acc[i][j][2*h+1], scale, g.ws + c);
                if constexpr (std::is_same_v<Params, Gated>) {
                    // 门值已做 tanh，条件和目标图共用各自的通道向量。
                    const int offset = (r < args.prefix ? g.n : 0) + c;
                    const Pair gate = *reinterpret_cast<const Pair*>(args.gate + offset);
                    const Pair skip = *reinterpret_cast<const Pair*>(args.residual + index);
                    value = __hadd2(skip, __hmul2(gate, value));
                } else if constexpr (std::is_same_v<Params, Skip>) {
                    value = __hadd2(value, *reinterpret_cast<const Pair*>(args.residual + index));
                }
                *reinterpret_cast<Pair*>(g.y + index) = value;
            }
        }
    }
}

// Token 数可以不对齐。仅在最后一块不完整时启用边界处理。
template<int BM = 128, int BN = 128, int WM = 64, int WN = 32, class Params>
int launch(Params p, int n, cudaStream_t stream) {
    if (p.a.k % BK || p.a.n % BN) return cudaErrorInvalidValue;
    if constexpr (std::is_same_v<Params, Joined>) {
        if (p.b.n % BN || p.c.n % BN) return cudaErrorInvalidValue;
    }
    constexpr int threads = 32 * (BM / WM) * (BN / WN);
    const dim3 grid((p.a.m + BM - 1) / BM, n / BN);
    if (p.a.m % BM)
        tiled_kernel<true, BM, BN, WM, WN><<<grid, threads, 0, stream>>>(p);
    else
        tiled_kernel<false, BM, BN, WM, WN><<<grid, threads, 0, stream>>>(p);
    return cudaGetLastError();
}
}  // namespace

OP int gemm_joined(const int8_t* x, const float* xs,
                   const int8_t* wa, const float* sa, bf16* ya,
                   const int8_t* wb, const float* sb, bf16* yb,
                   const int8_t* wc, const float* sc, bf16* yc,
                   int m, int k, int na, int nb, int nc, cudaStream_t stream) {
    const Joined p{{x,wa,xs,sa,ya,m,na,k}, {x,wb,xs,sb,yb,m,nb,k}, {x,wc,xs,sc,yc,m,nc,k}};
    return launch(p, na + nb + nc, stream);
}

OP int gemm_residual(const int8_t* x, const int8_t* w, const float* xs, const float* ws,
                     const bf16* residual, bf16* y, int m, int n, int k, cudaStream_t stream) {
    const Skip p{{x,w,xs,ws,y,m,n,k}, residual};
    return launch(p, n, stream);
}

// 无偏置投影，门控和残差成对传入。普通路径不会读取门控参数。
OP int gemm_project(const int8_t* x, const int8_t* w, const float* xs, const float* ws,
                    const bf16* skip, const bf16* gate, bf16* out,
                    int m, int n, int k, int prefix, cudaStream_t stream) {
    if (m <= 0 || n <= 0 || (n != 64 && n % 128) || k <= 0 || k % BK ||
        prefix < 0 || prefix > m || bool(skip) != bool(gate)) return cudaErrorInvalidValue;
    Args a{x, w, xs, ws, out, m, n, k};
    if (gate) return launch(Gated{a, skip, gate, prefix}, n, stream);
    if (m <= 4) {
        tile::small_rows<<<dim3(n/8,m),256,0,stream>>>(x, w, xs, ws, out, n, k);
        return cudaGetLastError();
    }
    if (n == 64) return launch<64,64,32,32>(Plain{a}, n, stream);
    return launch(Plain{a}, n, stream);
}

// 带偏置的 INT8 投影。按实际输出宽度写回，残差在编译期选择。
namespace projection {

template<int BK, int Stages, bool Add>
__global__ void project(Args g, const bf16* bias, const bf16* residual, int width) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int wr = warp / 2 * 64, wc = warp % 2 * 64;
    const int m0 = blockIdx.x * 128, n0 = blockIdx.y * 128;
    int acc[4][8][4] = {};
    tile::multiply128<BK, Stages>(g.x, g.w, g.m, g.k, acc);

    // 与原分离计算逐步舍入。FC1 的填充列不访问 bias，也不写入下一层输入。
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int c = n0 + wc + j*8 + lane%4*2;
        if (c >= width) continue;
        const Pair bias2 = *reinterpret_cast<const Pair*>(bias+c);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                int row = m0 + wr + lane/4 + i*16 + h*8;
                if (row >= g.m) continue;
                const size_t index = size_t(row) * width + c;
                Pair y = dequantize_pair(acc[i][j][2*h], acc[i][j][2*h+1], g.xs[row], g.ws + c);
                y = __hadd2(y, bias2);
                if constexpr (Add)
                    y = __hadd2(y, *reinterpret_cast<const Pair*>(residual+index));
                *reinterpret_cast<Pair*>(g.y+index) = y;
            }
        }
    }
}

template<bool Add>
void launch_project(Args g, const bf16* bias, const bf16* residual, int width, cudaStream_t stream) {
    dim3 grid((g.m+127)/128, g.n/128);
    if (g.k == 1152) project<64,3,Add><<<grid,128,0,stream>>>(g,bias,residual,width);
    else project<32,5,Add><<<grid,128,0,stream>>>(g,bias,residual,width);
}
}  // namespace projection

OP int gemm_bias(const int8_t* x, const int8_t* w, const float* xs, const float* ws,
                          const bf16* bias, const bf16* residual,
                          bf16* y, int m, int n, int k, int width, cudaStream_t stream) {
    if (m <= 0 || n%128 || (k != 1152 && k != 4320) || width <= 0 || width > n || width%2)
        return cudaErrorInvalidValue;
    Args g{x,w,xs,ws,y,m,n,k};
    if (residual) projection::launch_project<true>(g,bias,residual,width,stream);
    else projection::launch_project<false>(g,bias,nullptr,width,stream);
    return cudaGetLastError();
}

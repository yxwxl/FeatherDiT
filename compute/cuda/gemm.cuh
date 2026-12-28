#pragma once
#include "common.cuh"

namespace tile {
// X 与 W 共用一组预取槽，整块提交一次。最后几轮也要提交空组以保持等待距离。
template<int BM, int BN, int BK, int Threads, bool Tail>
__device__ __forceinline__ void prefetch(unsigned dst, const int8_t* x, const int8_t* w,
                                         int pitch, int valid, int offset) {
    if (offset < pitch) {
        copy_tile<BM, BK, Threads, Tail>(dst, x + offset, pitch, valid);
        copy_tile<BN, BK, Threads>(dst + BM * BK, w + offset, pitch);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

// BK、pitch 和 K 方向偏移均按字节计。累加器为 INT32 时执行 INT8 MMA，
// 为 FP32 时执行 BF16 MMA。调用方选择矩阵起点、warp 坐标和写回方式。
template<int BM, int BN, int BK, int WM, int WN, int Stages, bool Tail,
         bool Compact = false, class Acc>
__device__ __forceinline__ void multiply(const int8_t* x, const int8_t* w, int pitch,
                                         int valid, int wr, int wc, Acc (&acc)[WM / 16][WN / 8][4]) {
    constexpr int threads = 32 * (BM / WM) * (BN / WN);
    constexpr int stride = (BM + BN) * BK;
    static_assert(Stages * stride <= 49152 && Stages >= 2);
    static_assert(BM % WM == 0 && BN % WN == 0 && WM % 16 == 0 && WN % 16 == 0);
    static_assert(BK == 32 || BK == 64 || BK == 128);
    __shared__ __align__(16) int8_t storage[Stages * stride];
    const unsigned base = __cvta_generic_to_shared(storage);

    // 文本路径展开预取序言。固定 128×128 投影将预取并入循环，交错读 X、W。
    if constexpr (!Compact) {
        #pragma unroll
        for (int s = 0; s < Stages - 1; ++s)
            prefetch<BM, BN, BK, threads, Tail>(base + s * stride, x, w, pitch, valid, s * BK);
    }
    constexpr int first = Compact ? -(Stages - 1) * BK : 0;
    int read = 0, write = Compact ? 0 : Stages - 1;
    for (int k0 = first; k0 < pitch; k0 += BK) {
        if (!Compact || k0 >= 0) {
            asm volatile("cp.async.wait_group %0;" :: "n"(Stages - 2) : "memory");
            __syncthreads();
        }
        const int next = k0 + (Stages - 1) * BK;
        prefetch<BM, BN, BK, threads, Tail>(base + write * stride, x, w, pitch, valid, next);
        if constexpr (Compact) {
            write = (write + 1 == Stages) ? 0 : write + 1;
            if (k0 < 0) continue;
        }

        const unsigned tile = base + read * stride;
        #pragma unroll
        for (int p = 0; p < BK; p += 32) {
            int a[WM / 16][4], b[WN / 16][4];
            #pragma unroll
            for (int i = 0; i < WM / 16; ++i) {
                load_fragment<BK>(a[i], tile, wr + i * 16, p);
                if constexpr (Compact) {
                    static_assert(WM == WN);
                    load_fragment<BK>(b[i], tile + BM * BK, wc + i * 16, p);
                }
            }
            if constexpr (!Compact) {
                #pragma unroll
                for (int j = 0; j < WN / 16; ++j)
                    load_fragment<BK>(b[j], tile + BM * BK, wc + j * 16, p);
            }
            #pragma unroll
            for (int j = 0; j < WN / 16; ++j) {
                // W 是 [N,K]，按左右两个 8 列片段重排寄存器即可。
                const int left[2] = {b[j][0], b[j][2]};
                const int right[2] = {b[j][1], b[j][3]};
                #pragma unroll
                for (int i = 0; i < WM / 16; ++i) {
                    mma(acc[i][2*j], a[i], left);
                    mma(acc[i][2*j+1], a[i], right);
                }
            }
        }
        if constexpr (!Compact) write = read;
        read = (read + 1 == Stages) ? 0 : read + 1;
    }
}

// 视觉 INT8 和 BF16 投影均由 4 个 warp 处理，M 方向允许尾块。
template<int BK, int Stages, class Acc>
__device__ __forceinline__ void multiply128(const int8_t* x, const int8_t* w, int m,
                                            int pitch, Acc (&acc)[4][8][4]) {
    const int warp = threadIdx.x / 32;
    const int m0 = blockIdx.x * 128, n0 = blockIdx.y * 128;
    multiply<128, 128, BK, 64, 64, Stages, true, true>(
        x + size_t(m0) * pitch, w + size_t(n0) * pitch, pitch, m - m0,
        warp / 2 * 64, warp % 2 * 64, acc);
}
// 时间步等小矩阵只有一两行。一个 warp 计算一列，避免把 M 补齐至整块。
template<class T>
__global__ void small_rows(const T* x, const T* w, const float* xs, const float* ws,
                           bf16* out, int n, int k) {
    const int row = blockIdx.y, col = blockIdx.x * 8 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    x += size_t(row) * k;
    w += size_t(col) * k;
    float y = 0.f;
    if constexpr (sizeof(T) == 1) {
        int sum = 0;
        for (int i = lane; i < k / 4; i += 32)
            sum = __dp4a(reinterpret_cast<const int*>(x)[i], reinterpret_cast<const int*>(w)[i], sum);
        #pragma unroll
        for (int d = 16; d; d /= 2) sum += __shfl_xor_sync(0xffffffff, sum, d);
        y = float(sum) * xs[row] * ws[col];
    } else {
        for (int i = lane; i < k; i += 32) y += fp(x[i]) * fp(w[i]);
        y = warp_sum(y);
    }
    if (!lane) out[row * n + col] = bf(y);
}
}  // namespace tile

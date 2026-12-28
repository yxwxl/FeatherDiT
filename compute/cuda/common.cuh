#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math_constants.h>
#include <cstdint>

#ifdef _WIN32
#define OP extern "C" __declspec(dllexport)
#else
#define OP extern "C"
#endif

using bf16 = __nv_bfloat16;

__device__ __forceinline__ float fp(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ bf16 bf(float x) { return __float2bfloat16_rn(x); }

// 独立激活和融合量化共享 FP32 公式，调用方决定 BF16 舍入位置。
__device__ __forceinline__ float silu_value(float x) {
    return x / (1.f + expf(-x));
}

__device__ __forceinline__ float gelu_tanh_value(float x) {
    return 0.5f * x * (1.f + tanhf(0.7978845608f * x * (1.f + 0.044715f * x * x)));
}

// 返回值在整个 warp 内相同。调用时 32 个线程均须参与。
__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for (int s = 16; s; s /= 2)
        x += __shfl_xor_sync(0xffffffff, x, s);
    return x;
}

// 固定 256 个线程共同处理一行。第二次同步防止下次归约提前覆盖共享内存。
__device__ __forceinline__ float sum256(float v) {
    __shared__ float sums[8];
    const int lane = threadIdx.x % 32;
    v = warp_sum(v);
    if (!lane) sums[threadIdx.x / 32] = v;
    __syncthreads();
    float part = lane < 8 ? sums[lane] : 0.f;
    __syncthreads();
    return warp_sum(part);
}

// GEMM 与量化注意力共用的分块访存和 Tensor Core 指令。
namespace tile {
// 视觉和 DiT Attention 的分数已预乘 log2(e)。
__device__ __forceinline__ float exp2_fast(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// 寄存器内每个 int 打包 4 个有符号 INT8，累加器始终是 INT32。
__device__ __forceinline__ void mma(int* c, const int* a, const int* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma(float* c, const int* a, const int* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// 每个线程异步搬 16 字节。按行异或置换，让 ldmatrix 同时读取的 8 行错开 bank。
template<int BK>
__device__ __forceinline__ int shared_index(int row, int part) {
    constexpr int parts = BK / 16;
    return row * parts + (part ^ ((row % 8) / (8 / parts)));
}

template<int Rows, int BK, int Threads, bool Tail = false>
__device__ __forceinline__ void copy_tile(unsigned dst, const int8_t* src, int k, int valid = Rows) {
    constexpr int parts = BK / 16;
    #pragma unroll
    for (int i = 0; i < Rows * parts; i += Threads) {
        const int v = threadIdx.x + i;
        if (v < Rows * parts) {
            const int r = v / parts, c = v % parts;
            unsigned address = dst + 16 * shared_index<BK>(r, c);
            if constexpr (Tail) {
                if (r >= valid) {
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;"
                                 :: "r"(address), "l"(src) : "memory");
                    continue;
                }
            }
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"(address), "l"(src + r * k + c * 16) : "memory");
        }
    }
}

// 每个 warp 协作读取 16 行 x 32 字节，返回四个 8x8 的 16 位片段。
template<int BK>
__device__ __forceinline__ void load_fragment(int* regs, unsigned base, int row, int p) {
    int lane = threadIdx.x % 32;
    unsigned addr = base + 16 * shared_index<BK>(row + lane % 16, p / 16 + lane / 16);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(regs[0]), "=r"(regs[1]), "=r"(regs[2]), "=r"(regs[3])
                 : "r"(addr) : "memory");
}

}  // namespace tile

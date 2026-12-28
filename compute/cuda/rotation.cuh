#pragma once
#include "common.cuh"

namespace rot {
// 权重与激活沿用原来的加法顺序，注意力用半和形式减少指令。
template<bool HalfSum = false>
__device__ __forceinline__ void h4(float& a, float& b, float& c, float& d) {
    const float x = a, y = b, z = c, w = d;
    if constexpr (HalfSum) {
        const float half = ((x + y) + (z + w)) * 0.5f;
        a = half - w;
        b = half - z;
        c = half - y;
        d = half - x;
    } else {
        a = ( x + y + z - w) * 0.5f;
        b = ( x + y - z + w) * 0.5f;
        c = ( x - y + z + w) * 0.5f;
        d = (-x + y + z + w) * 0.5f;
    }
}

// 交换一个寄存器位和一个 lane 位，支持每线程 4 或 8 个数。
template<int RegBit, int LaneBit, int Count>
__device__ __forceinline__ void exchange(float (&v)[Count]) {
    const bool high = (threadIdx.x & LaneBit) != 0;
    #pragma unroll
    for (int i = 0; i < Count; ++i) {
        if (i & RegBit) continue;
        const float other = __shfl_xor_sync(0xffffffff, high ? v[i] : v[i+RegBit], LaneBit);
        if (high) v[i] = other;
        else v[i+RegBit] = other;
    }
}

// 64 维与 256 维共用前三轮蝶形。256 维额外交换高两位，执行第四轮。
template<int Width = 256>
__device__ __forceinline__ void rotate_group(float (&v)[8]) {
    static_assert(Width == 64 || Width == 256);
    h4(v[0], v[1], v[2], v[3]);
    h4(v[4], v[5], v[6], v[7]);

    exchange<1, 1>(v);
    h4(v[0], v[4], v[1], v[5]);
    h4(v[2], v[6], v[3], v[7]);

    exchange<1, 2>(v);
    exchange<2, 4>(v);
    h4(v[0], v[1], v[2], v[3]);
    h4(v[4], v[5], v[6], v[7]);

    if constexpr (Width == 256) {
        exchange<1, 8>(v);
        exchange<2, 16>(v);
        h4(v[0], v[1], v[2], v[3]);
        h4(v[4], v[5], v[6], v[7]);
        exchange<2, 16>(v);
        exchange<1, 8>(v);
    }
    // 按相反顺序恢复列位置，与已旋转的权重一一对应。
    exchange<2, 4>(v);
    exchange<1, 2>(v);
    exchange<1, 1>(v);
}

// 128 = 4×4×4×2。Q、K 的输出置换完全相同，无需额外 shuffle 还原。
__device__ __forceinline__ void head128(float (&v)[4]) {
    h4<true>(v[0], v[1], v[2], v[3]);
    exchange<1,1>(v);
    exchange<2,2>(v);
    h4<true>(v[0], v[1], v[2], v[3]);
    exchange<1,4>(v);
    exchange<2,8>(v);
    h4<true>(v[0], v[1], v[2], v[3]);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float other = __shfl_xor_sync(0xffffffff, v[i], 16);
        v[i] = ((threadIdx.x & 16) ? other - v[i] : v[i] + other) * 0.7071067811865475f;
    }
}

// 连续 16 个 Token 一组，两个 H4 均只需本线程的寄存器。
__device__ __forceinline__ float tokens16(float (&v)[4][4]) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) h4<true>(v[j][0], v[j][1], v[j][2], v[j][3]);
    #pragma unroll
    for (int j = 0; j < 4; ++j) h4<true>(v[0][j], v[1][j], v[2][j], v[3][j]);
    float peak = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        #pragma unroll
        for (int l = 0; l < 4; ++l) peak = fmaxf(peak, fabsf(v[j][l]));
    }
    return peak;
}

__device__ __forceinline__ int pack(const float (&x)[4], float inv) {
    // P 和 V 共用相同的四字节顺序。按组缩放后舍入到 [-127,127]。
    const int a = __float2int_rn(x[0]*inv), b = __float2int_rn(x[1]*inv);
    const int c = __float2int_rn(x[2]*inv), d = __float2int_rn(x[3]*inv);
    int packed;
    asm("cvt.pack.sat.s8.s32.b32 %0, %1, %2, 0;" : "=r"(packed) : "r"(d), "r"(c));
    asm("cvt.pack.sat.s8.s32.b32 %0, %1, %2, %3;" : "=r"(packed) : "r"(b), "r"(a), "r"(packed));
    return packed;
}
}  // namespace rot

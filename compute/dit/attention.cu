// DiT 单序列注意力。前缀 K/V 常驻 INT8，当前步只传入本层的目标图 K/V。
// 按 16 个键在线更新 Softmax，不拼接 KV，不生成整张注意力矩阵。
#include "../cuda/rotation.cuh"
#include <type_traits>

namespace {
constexpr int D = 128, Heads = 32, Threads = 256, Rows = Threads / 2;
struct alignas(8) Bytes { int8_t x[8]; };
struct alignas(16) Values { bf16 x[8]; };

// 一个 warp 量化一个 (token, head)，K 和 V 分别保存独立的 FP32 scale。
template<bool Rotate>
__global__ void pack_heads(const bf16* x, int8_t* out, float* scales) {
    const int row = blockIdx.x * (Threads / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const size_t base = size_t(row) * D + lane * 4;
    float v[4], peak = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = fp(x[base+i]);
    if constexpr (Rotate) rot::head128(v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) peak = fmaxf(peak, fabsf(v[i]));
    #pragma unroll
    for (int d = 16; d; d /= 2)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    const float scale = fmaxf(peak, 1.e-20f) * (1.f / 127.f);
    if (!lane) scales[row] = scale;
    char4 q;
    q.x = __float2int_rn(v[0] / scale);
    q.y = __float2int_rn(v[1] / scale);
    q.z = __float2int_rn(v[2] / scale);
    q.w = __float2int_rn(v[3] / scale);
    *reinterpret_cast<char4*>(out + base) = q;
}

struct Inputs {
    const void *q, *k;
    const bf16* v;
    const float *qs, *ks;
    const int8_t *pk, *pv;
    const float *pks, *pvs;
    const int* limits;
    bf16* out;
    int nq, prefix, live;
};

struct alignas(16) Tile {
    Values k[256], v[256];
    float scales[16];
};

__device__ __forceinline__ Values expand(const int8_t* src, float scale) {
    const Bytes b = *reinterpret_cast<const Bytes*>(src);
    Values v;
    #pragma unroll
    for (int i = 0; i < 8; ++i) v.x[i] = bf(float(b.x[i]) * scale);
    return v;
}

// 允许同一块跨越前缀与目标图的边界。只在共享内存中展开本次 PV 需要的 V。
template<bool IntQK>
__device__ __forceinline__ void stage(Tile& s, const Inputs& a, int t, int h) {
    const int row = threadIdx.x / 16, part = threadIdx.x % 16;
    const int token = t + row;
    const bool cached = token < a.prefix;
    const bool valid = token < a.prefix + a.live;
    const int i = (cached ? token : token - a.prefix) * Heads + h;
    const size_t off = size_t(i) * D + part * 8;
    const int slot = row * 16 + (part ^ (row % 8));
    if constexpr (IntQK) {
        const auto* k = cached ? a.pk : static_cast<const int8_t*>(a.k);
        auto* dst = reinterpret_cast<Bytes*>(s.k);
        const int j = tile::shared_index<128>(row, part / 2) * 2 + part % 2;
        dst[j] = valid ? *reinterpret_cast<const Bytes*>(k + off) : Bytes{};
        if (!part) s.scales[row] = valid ? (cached ? a.pks : a.ks)[i] : 0.f;
    } else if (cached) {
        s.k[slot] = expand(a.pk + off, a.pks[i]);
    } else {
        s.k[slot] = valid ? static_cast<const Values*>(a.k)[off / 8] : Values{};
    }
    if (cached) s.v[slot] = expand(a.pv + off, a.pvs[i]);
    else s.v[slot] = valid ? *reinterpret_cast<const Values*>(a.v + off) : Values{};
}

// K 按行读取，V 通过 ldmatrix.trans 在寄存器中转置。
template<bool Transpose>
__device__ __forceinline__ void fragment(int* dst, unsigned base, int d) {
    const int lane = threadIdx.x % 32;
    const int col = (d * 2 + lane / 16) ^ (lane % 8);
    const unsigned addr = base + (lane % 16 * 16 + col) * 16;
    if constexpr (Transpose)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3]) : "r"(addr) : "memory");
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3]) : "r"(addr) : "memory");
}

__device__ __forceinline__ int pair_bits(float a, float b) {
    return int(__bfloat16_as_ushort(bf(a))) | (int(__bfloat16_as_ushort(bf(b))) << 16);
}

// 4 个 lane 共同归约两行。先应用 Q/K 各自的缩放，再做可见前缀裁剪。
template<bool IntQK, class Acc>
__device__ __forceinline__ void softmax(const Acc (&score)[2][4], const Tile& tile,
        const float* scale, const int* visible, int t, int u, float* peak, float* denom,
        int* prob, float (&sum)[16][4]) {
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        float z[4], top = peak[i];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = 2*u + (j/2)*8 + j%2;
            float v = float(score[j/2][2*i+j%2]) * scale[i];
            if constexpr (IntQK) v *= tile.scales[col];
            z[j] = t + col < visible[i] ? v : -CUDART_INF_F;
            top = fmaxf(top, z[j]);
        }
        top = fmaxf(top, __shfl_xor_sync(0xffffffff, top, 1));
        top = fmaxf(top, __shfl_xor_sync(0xffffffff, top, 2));
        const float factor = peak[i] == -CUDART_INF_F ? 0.f : __expf(peak[i] - top);
        float mass = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            z[j] = z[j] == -CUDART_INF_F ? 0.f : __expf(z[j] - top);
            mass += z[j];
        }
        mass += __shfl_xor_sync(0xffffffff, mass, 1);
        mass += __shfl_xor_sync(0xffffffff, mass, 2);
        denom[i] = denom[i] * factor + mass;
        peak[i] = top;
        prob[i] = pair_bits(z[0], z[1]);
        prob[i+2] = pair_bits(z[2], z[3]);
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            sum[j][2*i] *= factor;
            sum[j][2*i+1] *= factor;
        }
    }
}

template<bool IntQK>
__global__ void attend(Inputs a) {
    using Acc = std::conditional_t<IntQK, int, float>;
    constexpr int steps = IntQK ? 4 : 8;
    __shared__ Tile tile_data;
    const unsigned kb = __cvta_generic_to_shared(tile_data.k);
    const unsigned vb = __cvta_generic_to_shared(tile_data.v);
    const int h = blockIdx.x, lane = threadIdx.x % 32, u = lane % 4;
    const int first = blockIdx.y * Rows;
    const int r = first + threadIdx.x / 32 * 16 + lane / 4;
    const int total = a.prefix + a.live;
    // 分块因果的可见长度单调不减，块末行给出整个 CTA 的遍历上界。
    const int end = a.limits ? min(total, a.limits[min(first + Rows, a.nq) - 1]) : total;
    int visible[2], query[steps][4];
    float scale[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int row = r + 8*i;
        const int index = min(row, a.nq - 1) * Heads + h;
        visible[i] = row >= a.nq ? 0 : (a.limits ? min(total, a.limits[row]) : total);
        scale[i] = rsqrtf(float(D));
        if constexpr (IntQK) scale[i] *= a.qs[index];
        const int* p = static_cast<const int*>(a.q) + index * steps * 8;
        #pragma unroll
        for (int d = 0; d < steps; ++d) {
            query[d][i] = p[d*8 + u];
            query[d][i+2] = p[d*8 + u + 4];
        }
    }

    float peak[2] = {-CUDART_INF_F, -CUDART_INF_F}, denom[2] = {};
    float sum[16][4] = {};
    for (int t = 0; t < end; t += 16) {
        __syncthreads();
        stage<IntQK>(tile_data, a, t, h);
        __syncthreads();
        Acc scores[2][4] = {};
        #pragma unroll
        for (int d = 0; d < steps; ++d) {
            int key[4];
            if constexpr (IntQK) tile::load_fragment<128>(key, kb, 0, d * 32);
            else fragment<false>(key, kb, d);
            const int l[2] = {key[0], key[2]}, right[2] = {key[1], key[3]};
            tile::mma(scores[0], query[d], l);
            tile::mma(scores[1], query[d], right);
        }
        int prob[4];
        softmax<IntQK>(scores, tile_data, scale, visible, t, u, peak, denom, prob, sum);
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            int val[4];
            fragment<true>(val, vb, d);
            tile::mma(sum[2*d], prob, val);
            tile::mma(sum[2*d+1], prob, val + 2);
        }
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int row = r + i*8;
        if (row >= a.nq) continue;
        const float inv = denom[i] > 0.f ? 1.f / denom[i] : 0.f;
        auto* dst = a.out + (size_t(row)*Heads + h)*D + 2*u;
        #pragma unroll
        for (int j = 0; j < 16; ++j)
            *reinterpret_cast<__nv_bfloat162*>(dst + j*8) =
                __floats2bfloat162_rn(sum[j][2*i]*inv, sum[j][2*i+1]*inv);
    }
}
}  // namespace

OP int dit_pack_heads(const bf16* x, int8_t* out, float* scales, int n, int rotate, cudaStream_t stream) {
    if (n <= 0) return cudaErrorInvalidValue;
    const int blocks = n * (Heads / (Threads / 32));
    if (rotate) pack_heads<true><<<blocks, Threads, 0, stream>>>(x, out, scales);
    else pack_heads<false><<<blocks, Threads, 0, stream>>>(x, out, scales);
    return cudaGetLastError();
}

OP int dit_attention(const void* q, const void* k, const bf16* v, const float* qs, const float* ks,
                     const int8_t* pk, const int8_t* pv, const float* pks, const float* pvs,
                     const int* limits, bf16* out, int nq, int prefix, int live, cudaStream_t stream) {
    if (nq <= 0 || prefix < 0 || live <= 0 || bool(qs) != bool(ks) ||
        (prefix && (!pk || !pv || !pks || !pvs))) return cudaErrorInvalidValue;
    Inputs a{q,k,v,qs,ks,pk,pv,pks,pvs,limits,out,nq,prefix,live};
    dim3 grid(Heads, (nq + Rows - 1) / Rows);
    if (qs) attend<true><<<grid,Threads,0,stream>>>(a);
    else attend<false><<<grid,Threads,0,stream>>>(a);
    return cudaGetLastError();
}

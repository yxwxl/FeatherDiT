// BF16 单序列注意力，输入 [tokens, heads, dim]。在线 Softmax 不分配 N x N 矩阵。
#include "common.cuh"

namespace {
struct Attention {
    const bf16 *q, *k, *v;
    bf16* out;
    const int* limits;  // 可选：每个查询可见的 KV 前缀长度，供 DiT 分块因果注意力使用
    int nq, nk, hq, hk;
    bool causal;
    float scale;

    __device__ int visible(int i) const {
        if (i >= nq) return 0;
        if (limits) return max(0, min(nk, limits[i]));
        return causal ? nk - nq + i + 1 : nk;
    }
};

__device__ __forceinline__ unsigned pack(bf16 a, bf16 b) {
    return unsigned(__bfloat16_as_ushort(a)) | (unsigned(__bfloat16_as_ushort(b)) << 16);
}

__device__ __forceinline__ void mma(float* acc, const unsigned* a, unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template<int D>
__device__ __forceinline__ unsigned pair_at(const bf16* ptr, int t, int count, int stride, int col) {
    if (t >= count || col >= D) return 0;
    const bf16* a = ptr + size_t(t) * stride + col;
    return pack(a[0], a[1]);
}

// 两条路径共用相同的在线 Softmax，保持归约顺序和 BF16 舍入点。
template<int D>
__device__ __forceinline__ void update_softmax(float scores[2][4], float* peak, float* denom,
                                               float sum[][4], unsigned* prob, const int* visible,
                                               int t, int u, float scale) {
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        float z[4], top = peak[i];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = t + u + 8 * (j / 2) + j % 2;
            z[j] = col < visible[i] ? scores[j/2][i*2 + j%2] * scale : -CUDART_INF_F;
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
        prob[i] = pack(bf(z[0]), bf(z[1]));
        prob[i+2] = pack(bf(z[2]), bf(z[3]));
        #pragma unroll
        for (int j = 0; j < D / 8; ++j) {
            sum[j][i*2] *= factor;
            sum[j][i*2+1] *= factor;
        }
    }
}

// 每个 warp 同时处理 16 个查询，按 16 个键一组推进。
// 4 个连续 lane 共同维护两行 Softmax 的最大值、分母与加权和。
template<int D>
__global__ void tiled(Attention a) {
    const int lane = threadIdx.x % 32, g = lane / 4, u = 2 * (lane % 4);
    const int start = (blockIdx.x * 4 + threadIdx.x / 32) * 16;
    if (start >= a.nq) return;
    const int h = blockIdx.y, kv = h / (a.hq / a.hk);
    const int qs = a.hq * D, ks = a.hk * D;
    const bf16 *q = a.q + h * D, *k = a.k + kv * D, *v = a.v + kv * D;
    const int r = start + g;
    const int visible[2] = {a.visible(r), a.visible(r + 8)};
    const int end = a.causal ? min(a.nk, a.nk - a.nq + start + 16) : a.nk;
    float peak[2] = {-CUDART_INF_F, -CUDART_INF_F}, denom[2] = {};
    float sum[D / 8][4] = {};

    for (int t = 0; t < end; t += 16) {
        float scores[2][4] = {};
        #pragma unroll
        for (int d = 0; d < D; d += 16) {
            const unsigned query[4] = {
                pair_at<D>(q, r, a.nq, qs, d+u), pair_at<D>(q, r+8, a.nq, qs, d+u),
                pair_at<D>(q, r, a.nq, qs, d+u+8), pair_at<D>(q, r+8, a.nq, qs, d+u+8)
            };
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int key = t + j * 8 + g;
                mma(scores[j], query, pair_at<D>(k, key, a.nk, ks, d+u),
                    pair_at<D>(k, key, a.nk, ks, d+u+8));
            }
        }

        unsigned prob[4];
        update_softmax<D>(scores, peak, denom, sum, prob, visible, t, u, a.scale);

        #pragma unroll
        for (int j = 0; j < D / 8; ++j) {
            const int col = j * 8 + g;
            unsigned value[2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int key = t + u + i * 8;
                const size_t pos = size_t(key) * ks + col;
                value[i] = pack(key < a.nk ? v[pos] : bf(0.f),
                                key+1 < a.nk ? v[pos+ks] : bf(0.f));
            }
            mma(sum[j], prob, value[0], value[1]);
        }
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        if (r + i * 8 >= a.nq) continue;
        const float inv = denom[i] > 0.f ? 1.f / denom[i] : 0.f;
        bf16* out = a.out + size_t(r + i * 8) * qs + h * D;
        #pragma unroll
        for (int j = 0; j < D / 8; ++j) {
            out[j*8+u] = bf(sum[j][i*2] * inv);
            out[j*8+u+1] = bf(sum[j][i*2+1] * inv);
        }
    }
}

// Qwen 文本预填充专用。一个 block 的多个 warp 共享 16 个 K/V，
// 双缓冲让下一组的全局读与当前组的 QK、Softmax、PV 重叠。
template<int Warps>
__device__ __forceinline__ void stage_kv(unsigned dest, const bf16* k, const bf16* v, int stride) {
    #pragma unroll
    for (int j = 0; j < 256; j += 32 * Warps) {
        int i = threadIdx.x + j, row = i / 16, col = i % 16;
        unsigned addr = dest + (i ^ (row % 8)) * 16;
        int offset = row * stride + col * 8;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(addr), "l"(k + offset) : "memory");
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(addr + 4096), "l"(v + offset) : "memory");
    }
}

template<bool Transpose>
__device__ __forceinline__ void fragment(unsigned (&r)[4], unsigned base, int group) {
    const int lane = threadIdx.x % 32;
    const int col = (group * 2 + lane / 16) ^ (lane % 8);
    unsigned p = base + (lane % 16 * 16 + col) * 16;
    if constexpr (Transpose)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(p) : "memory");
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(p) : "memory");
}

template<int Warps>
__global__ void causal128(Attention a) {
    __shared__ __align__(16) bf16 buffers[2][4096];
    const unsigned base = __cvta_generic_to_shared(buffers);
    const int h = blockIdx.x, kv = h / (a.hq / a.hk);
    const int qs = a.hq * 128, ks = a.hk * 128;
    const bf16 *k = a.k + kv * 128, *v = a.v + kv * 128;
    const int lane = threadIdx.x % 32, g = lane / 4, u = 2 * (lane % 4);
    // 优先发射因果序列尾部的长任务，减少最后几个 block 的等待。
    const int end = a.nq - blockIdx.y * Warps * 16;
    const int start = end - Warps * 16 + threadIdx.x / 32 * 16;
    const int r = start + g;
    stage_kv<Warps>(base, k, v, ks);
    asm volatile("cp.async.commit_group;" ::: "memory");

    unsigned query[8][4];
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        const bf16* p = a.q + r * qs + h * 128 + d * 16 + u;
        query[d][0] = pack(p[0], p[1]);
        query[d][1] = pack(p[8*qs], p[8*qs+1]);
        query[d][2] = pack(p[8], p[9]);
        query[d][3] = pack(p[8*qs+8], p[8*qs+9]);
    }
    float peak[2] = {-CUDART_INF_F, -CUDART_INF_F}, denom[2] = {};
    float sum[16][4] = {};
    for (int t = 0; t < end; t += 16) {
        const unsigned slot = (t / 16 % 2) * 8192;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (t + 16 < end) {
            const int next = (t + 16) * ks;
            stage_kv<Warps>(base + (8192 - slot), k + next, v + next, ks);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        if (t > start) continue;
        float scores[2][4] = {};
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            unsigned key[4];
            fragment<false>(key, base + slot, d);
            mma(scores[0], query[d], key[0], key[2]);
            mma(scores[1], query[d], key[1], key[3]);
        }
        unsigned prob[4];
        const int visible[2] = {r + 1, r + 9};
        update_softmax<128>(scores, peak, denom, sum, prob, visible, t, u, a.scale);
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            unsigned val[4];
            fragment<true>(val, base + slot + 4096, d);
            mma(sum[2*d], prob, val[0], val[1]);
            mma(sum[2*d+1], prob, val[2], val[3]);
        }
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float inv = 1.f / denom[i];
        bf16* out = a.out + (r + i * 8) * qs + h * 128 + u;
        #pragma unroll
        for (int j = 0; j < 16; ++j)
            *reinterpret_cast<__nv_bfloat162*>(out + j * 8) =
                __floats2bfloat162_rn(sum[j][2*i] * inv, sum[j][2*i+1] * inv);
    }
}

// VAE 单宽头。QK 沿键分工，PV 沿输出通道分工，所有 warp 共用每行的 Softmax。
namespace wide_attn {
constexpr int M = 32, N = 128, Warps = 8, Threads = Warps * 32;
constexpr int Pitch = N/2 + 4;  // 两个相邻元素一组，行尾错开共享内存 bank
constexpr int BK = 64;          // QK 每级沿 D 搬 64 字节，即 32 个 BF16
constexpr int StageBytes = (M + N) * BK;
constexpr int VCols = 48, VStride = VCols/8 + 1;
constexpr int VBytes = 16 * VStride * 16;

// 三个阶段顺序复用同一片共享内存。概率在 PV 阶段仍需保留，单独存放。
union alignas(16) Scratch {
    int8_t qk[3][StageBytes];
    float2 scores[M][Pitch];
    int8_t values[Warps][2][VBytes];
};
struct Shared {
    Scratch scratch;
    unsigned prob[M][Pitch];
    float peak[M], mass[M], factor[M];
};
static_assert(sizeof(Shared) <= 48*1024);

template<int D>
__device__ __forceinline__ void prefetch_qk(unsigned dst, const bf16* q, const bf16* k,
                                           int qs, int ks, int mq, int nk, int d) {
    if (d < D) {
        tile::copy_tile<M,BK,Threads,true>(dst, reinterpret_cast<const int8_t*>(q+d), 2*qs, mq);
        tile::copy_tile<N,BK,Threads,true>(dst+M*BK, reinterpret_cast<const int8_t*>(k+d), 2*ks, nk);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

// 每个 warp 计算 32×16，三段流水覆盖整个头维。最后一块无效行异步补零。
template<int D>
__device__ __forceinline__ void dot(Shared& s, const bf16* q, const bf16* k,
                                    int qs, int ks, int mq, int nk) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned base = __cvta_generic_to_shared(s.scratch.qk);
    float scores[2][2][4] = {};
    prefetch_qk<D>(base, q, k, qs, ks, mq, nk, 0);
    prefetch_qk<D>(base+StageBytes, q, k, qs, ks, mq, nk, 32);
    #pragma unroll 1
    for (int d = 0, slot = 0; d < D; d += 32) {
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        const unsigned src = base + slot*StageBytes;
        const int next = slot == 0 ? 2 : slot-1;
        prefetch_qk<D>(base + next*StageBytes, q, k, qs, ks, mq, nk, d+64);
        #pragma unroll
        for (int p = 0; p < BK; p += 32) {
            int key[4];
            tile::load_fragment<BK>(key, src + M*BK, warp*16, p);
            const int lo[2] = {key[0],key[2]}, hi[2] = {key[1],key[3]};
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int query[4];
                tile::load_fragment<BK>(query, src, i*16, p);
                tile::mma(scores[i][0], query, lo);
                tile::mma(scores[i][1], query, hi);
            }
        }
        slot = slot == 2 ? 0 : slot+1;
    }
    __syncthreads();  // 全部 warp 读完最后的 Q/K 后才能覆盖 scratch
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int r = i*16 + lane/4, c = warp*8 + j*4 + lane%4;
            const float* z = scores[i][j];
            s.scratch.scores[r][c] = make_float2(z[0],z[1]);
            s.scratch.scores[r+8][c] = make_float2(z[2],z[3]);
        }
    }
    __syncthreads();
}

// 每个 warp 独立归约四行。分母和历史输出的缩放因子保留 FP32，
// 仅在送入 PV 的 Tensor Core 前，将未归一化的指数值舍入到 BF16。
__device__ __forceinline__ void softmax(Shared& s, const Attention& a, int first, int t) {
    const int lane = threadIdx.x % 32;
    #pragma unroll
    for (int i = 0; i < M/Warps; ++i) {
        const int row = i*Warps + threadIdx.x/32;
        const int valid = a.visible(first+row) - t;
        const float prev = __shfl_sync(0xffffffff, lane == 0 ? s.peak[row] : 0.f, 0);
        float top = prev, z[4];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int pair = lane + j*32;
            const float2 v = s.scratch.scores[row][pair];
            z[2*j]   = pair*2   < valid ? v.x*a.scale : -CUDART_INF_F;
            z[2*j+1] = pair*2+1 < valid ? v.y*a.scale : -CUDART_INF_F;
            top = fmaxf(top, fmaxf(z[2*j],z[2*j+1]));
        }
        #pragma unroll
        for (int d = 16; d; d >>= 1)
            top = fmaxf(top, __shfl_xor_sync(0xffffffff, top, d));
        float mass = 0.f;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float x = z[2*j]   == -CUDART_INF_F ? 0.f : __expf(z[2*j]-top);
            const float y = z[2*j+1] == -CUDART_INF_F ? 0.f : __expf(z[2*j+1]-top);
            s.prob[row][lane+j*32] = pack(bf(x),bf(y));
            mass += x+y;
        }
        mass = warp_sum(mass);
        if (!lane) {
            const float factor = prev == -CUDART_INF_F ? 0.f : __expf(prev-top);
            s.mass[row] = s.mass[row]*factor + mass;
            s.peak[row] = top;
            s.factor[row] = factor;
        }
    }
    __syncthreads();
}

// 每个 warp 使用独立的双缓冲，搬入 16 个 V 的 48 个通道。
__device__ __forceinline__ void prefetch_v(unsigned dst, const bf16* v, int stride, int valid) {
    const int lane = threadIdx.x % 32, r = lane/2;
    #pragma unroll
    for (int j = 0; j < VCols/16; ++j) {
        const int part = j*2 + lane%2;
        const unsigned addr = dst + (r*VStride + part)*16;
        const bf16* src = r < valid ? v + size_t(r)*stride + part*8 : v;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(addr), "l"(src), "r"(r < valid ? 16 : 0) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void weighted_sum(Shared& s, const bf16* v, int stride, int valid,
                                             float (&acc)[2][VCols/8][4]) {
    const int lane = threadIdx.x % 32, g = lane/4;
    const unsigned base = __cvta_generic_to_shared(s.scratch.values[threadIdx.x/32]);
    prefetch_v(base, v, stride, valid);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float lo = s.factor[i*16+g], hi = s.factor[i*16+g+8];
        #pragma unroll
        for (int j = 0; j < VCols/8; ++j) {
            acc[i][j][0] *= lo; acc[i][j][1] *= lo;
            acc[i][j][2] *= hi; acc[i][j][3] *= hi;
        }
    }
    #pragma unroll 1
    for (int p = 0; p < valid; p += 16) {
        const unsigned slot = (p/16 % 2)*VBytes;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncwarp();
        if (p+16 < valid)
            prefetch_v(base+VBytes-slot, v+size_t(p+16)*stride, stride, valid-p-16);
        const int col = p/2 + lane%4;
        unsigned prob[2][4];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = i*16+g;
            prob[i][0] = s.prob[r][col];   prob[i][1] = s.prob[r+8][col];
            prob[i][2] = s.prob[r][col+4]; prob[i][3] = s.prob[r+8][col+4];
        }
        #pragma unroll
        for (int j = 0; j < VCols/16; ++j) {
            const unsigned addr = base + slot + ((lane%16)*VStride + 2*j + lane/16)*16;
            unsigned b[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(addr) : "memory");
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                mma(acc[i][2*j], prob[i], b[0], b[1]);
                mma(acc[i][2*j+1], prob[i], b[2], b[3]);
            }
        }
    }
    __syncwarp();  // 尾块可能停在第一个槽，下一个通道分片会从该槽重新开始
}

template<int D>
__global__ void wide(Attention a) {
    static_assert(D % (Warps*VCols) == 0);
    constexpr int Panels = D/(Warps*VCols);
    __shared__ Shared s;
    const int first = blockIdx.x*M, h = blockIdx.y, kv = h/(a.hq/a.hk);
    const int qs = a.hq*D, ks = a.hk*D, warp = threadIdx.x/32, lane = threadIdx.x%32;
    const bf16* q = a.q + size_t(first)*qs + h*D;
    const int end = a.causal ? min(a.nk, a.nk-a.nq+first+M) : a.nk;
    if (threadIdx.x < M) {
        s.peak[threadIdx.x] = -CUDART_INF_F;
        s.mass[threadIdx.x] = 0.f;
    }
    float acc[Panels][2][VCols/8][4] = {};
    __syncthreads();
    for (int t = 0; t < end; t += N) {
        const int valid = min(N,end-t);
        const size_t offset = size_t(t)*ks + kv*D;
        dot<D>(s,q,a.k+offset,qs,ks,a.nq-first,valid);
        softmax(s,a,first,t);
        #pragma unroll
        for (int i = 0; i < Panels; ++i)
            weighted_sum(s,a.v+offset+(i*Warps+warp)*VCols,ks,valid,acc[i]);
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = i*8 + lane/4;
        if (first+row >= a.nq) continue;
        const float mass = s.mass[row], inv = mass > 0.f ? 1.f/mass : 0.f;
        bf16* out = a.out + size_t(first+row)*qs + h*D + lane%4*2;
        #pragma unroll
        for (int p = 0; p < Panels; ++p) {
            #pragma unroll
            for (int j = 0; j < VCols/8; ++j) {
                const float* pair = acc[p][i/2][j] + (i%2)*2;
                const int col = (p*Warps+warp)*VCols + j*8;
                out[col] = bf(pair[0]*inv);
                out[col+1] = bf(pair[1]*inv);
            }
        }
    }
}
}  // namespace wide_attn
}  // namespace

OP int attention_bf16(const bf16* q, const bf16* k, const bf16* v, bf16* out,
                      const int* limits, int nq, int nk, int hq, int hk, int dim,
                      int causal, float scale, cudaStream_t stream) {
    if (hk <= 0 || hq % hk || (causal && (nq > nk || limits))) return cudaErrorInvalidValue;
    if ((dim == 768 || dim == 1152) && ((uintptr_t(q) | uintptr_t(k) | uintptr_t(v)) & 15))
        return cudaErrorInvalidValue;
    Attention a{q,k,v,out,limits,nq,nk,hq,hk,causal != 0,scale};
    const dim3 grid((nq + 63) / 64, hq), wide_grid((nq + wide_attn::M-1) / wide_attn::M, hq);
    switch (dim) {
        case 72: tiled<72><<<grid, 128, 0, stream>>>(a); break;
        case 128: tiled<128><<<grid, 128, 0, stream>>>(a); break;
        case 768: wide_attn::wide<768><<<wide_grid, wide_attn::Threads, 0, stream>>>(a); break;
        case 1152: wide_attn::wide<1152><<<wide_grid, wide_attn::Threads, 0, stream>>>(a); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

// 非整块或任意掩码继续走通用 attention_bf16。
OP int causal_gqa(const bf16* q, const bf16* k, const bf16* v, bf16* out,
                  int m, int hq, int hk, int warps, float scale, cudaStream_t stream) {
    if ((warps != 2 && warps != 4 && warps != 8) || m <= 0 || m % (warps * 16) ||
        hk <= 0 || hq <= 0 || hq % hk || (uintptr_t(k) | uintptr_t(v)) % 16 ||
        uintptr_t(out) % 4) return cudaErrorInvalidValue;
    Attention a{q,k,v,out,nullptr,m,m,hq,hk,true,scale};
    const dim3 grid(hq, m / (16 * warps));
    if (warps == 2) causal128<2><<<grid,64,0,stream>>>(a);
    if (warps == 4) causal128<4><<<grid,128,0,stream>>>(a);
    if (warps == 8) causal128<8><<<grid,256,0,stream>>>(a);
    return cudaGetLastError();
}

// 72 维非因果注意力。INT8 QK、在线 Softmax 和 FP8 PV 共用同一份分块缓存。
// 对 SM80/86 只构建上面的 BF16 路径。
#ifdef COMPUTE_FP8
namespace mixed_attention {
using tile::shared_index;
using tile::copy_tile;
using tile::mma;

// FP8 与 INT8 使用相同的寄存器布局。每个寄存器存四个 E4M3 元素。
__device__ __forceinline__ void mma_fp8(float* c, const int* a, const int* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// QK 的最后 8 维只让每组前两条 lane 读数据，其余寄存器置零。
// 因而第三条指令只算 K=16，无需把整份 Q、K 在显存中扩展到 96。
__device__ __forceinline__ void tail8(int* c, int a0, int a1, int b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(b));
}

constexpr int D = 72, N = 64;
struct Inputs {
    const int8_t *q, *k, *vt;
    const float *qs, *ks, *vs;
    __nv_bfloat16* out;
    int tokens;
};

struct alignas(16) Tile {
    int8_t k[N][80];  // 每行最后 8 字节为零，末次 MMA 使用 K=16
    int8_t v[D][N];   // 按 shared_index<64> 置换
    float ks[N];
};

// 让 QK 输出的两对相邻分数直接组成 PV 需要的连续四个 FP8 元素。
// 每 16 个 key 中，原始位置的 bit 1 移到 bit 3，V 仍保持原顺序。
__device__ __forceinline__ int key_slot(int i) {
    return (i & ~14) | ((i & 2) << 2) | ((i & 12) >> 1);
}

template<int Warps, bool Tail>
__device__ __forceinline__ void prefetch(Tile& tile, const int8_t* k, const int8_t* vt,
                                         const float* ks, int stride, int t) {
    constexpr int threads = Warps * 32;
    unsigned dst = __cvta_generic_to_shared(tile.k);
    // 72 字节行仅保证 8 字节对齐。
    #pragma unroll
    for (int i = 0; i < N*9; i += threads) {
        int a = threadIdx.x + i;
        if (a < N*9) {
            unsigned addr = dst + key_slot(a / 9)*80 + (a % 9)*8;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 8;"
                         :: "r"(addr), "l"(k + t*D + a*8) : "memory");
        }
    }
    if (threadIdx.x < N/4) {
        int i = threadIdx.x * 4;
        unsigned addr = __cvta_generic_to_shared(tile.ks + i);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(addr), "l"(ks + t + i) : "memory");
    }
    unsigned vb = __cvta_generic_to_shared(tile.v);
    if (Tail && t + N > stride) {
        // V.T 的物理长度只补到 32。最后半块禁止跨行读取。
        #pragma unroll
        for (int j = 0; j < D*4; j += threads) {
            int i = threadIdx.x + j;
            if (i < D*4) {
                const int row = i/4, col = i%4;
                unsigned addr = vb + 16*shared_index<N>(row, col);
                const int8_t* src = vt + row*stride + t + (col%2)*16;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                             :: "r"(addr), "l"(src), "r"(col < 2 ? 16 : 0) : "memory");
            }
        }
    } else {
        copy_tile<D,N,threads>(vb, vt+t, stride);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ int pack4(float a, float b, float c, float d) {
    int bits;
    asm volatile("{ .reg .b16 lo, hi;\n"
                 "cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n"
                 "cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
                 "mov.b32 %0, {lo, hi}; }"
                 : "=r"(bits) : "f"(a), "f"(b), "f"(c), "f"(d));
    return bits;
}

using tile::exp2_fast;

// 每个 warp 计算 16×64，寄存器中固定两片 K32 和一片 K16 的 Q。
__device__ __forceinline__ void dot(const Tile& tile, const int q[3][4], int scores[8][4]) {
    const int lane = threadIdx.x % 32;
    const unsigned base = __cvta_generic_to_shared(tile.k);
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned addr = base + (j*16 + lane%16)*80 + p*32 + (lane/16)*16;
            int b[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(addr) : "memory");
            const int lo[2] = {b[0], b[2]}, hi[2] = {b[1], b[3]};
            mma(scores[2*j],   q[p], lo);
            mma(scores[2*j+1], q[p], hi);
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        unsigned addr = base + (j*16 + lane%16)*80 + 64;
        int b0, b1;
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                     : "=r"(b0), "=r"(b1) : "r"(addr) : "memory");
        tail8(scores[2*j],   q[2][0], q[2][1], b0);
        tail8(scores[2*j+1], q[2][0], q[2][1], b1);
    }
}

// 每 4 个 lane 共同维护 2 行。分母只在末尾归约一次，避免每个 KV 块重复通信。
template<bool Tail>
__device__ __forceinline__ void softmax(const int scores[8][4], const float* ks, int valid,
                                        const float* qs, float* peak, float* denom,
                                        float* factor, int prob[2][4]) {
    const int u = threadIdx.x % 4;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        float z[4][4];
        float top = peak[h];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                int col = j*16 + u*4 + l;
                float a = float(scores[2*j+l/2][2*h+l%2]) * ks[col] * qs[h];
                z[j][l] = Tail && col >= valid ? -CUDART_INF_F : a;
                top = fmaxf(top, z[j][l]);
            }
        }
        top = fmaxf(top, __shfl_xor_sync(0xffffffff, top, 1));
        top = fmaxf(top, __shfl_xor_sync(0xffffffff, top, 2));
        factor[h] = exp2_fast(peak[h] - top);
        peak[h] = top;
        float mass = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            // 分子、分母同时乘 448，利用 E4M3 的最大有限值，无需另算 absmax。
            #pragma unroll
            for (int l = 0; l < 4; ++l)
                z[j][l] = 448.f * exp2_fast(z[j][l] - top);
            mass += (z[j][0]+z[j][1]) + (z[j][2]+z[j][3]);
            prob[j/2][h+2*(j%2)] = pack4(z[j][0],z[j][1],z[j][2],z[j][3]);
        }
        denom[h] = denom[h]*factor[h] + mass;
    }
}

__device__ __forceinline__ void weighted_sum(const Tile& tile, const int prob[2][4],
                                            const float* factor, float acc[9][4]) {
    const unsigned base = __cvta_generic_to_shared(tile.v);
    #pragma unroll
    for (int j = 0; j < 9; ++j) {
        float partial[4] = {};
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int lane = threadIdx.x % 16;
            unsigned addr = base + 16*shared_index<N>(j*8 + lane%8, p*2 + lane/8);
            int b[2];
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                         : "=r"(b[0]), "=r"(b[1]) : "r"(addr) : "memory");
            mma_fp8(partial, prob[p], b);
        }
        #pragma unroll
        for (int l = 0; l < 4; ++l)
            acc[j][l] = acc[j][l]*factor[l/2] + partial[l];
    }
}

template<int Warps, bool Tail>
__global__ void fused(Inputs a) {
    __shared__ Tile tiles[2];
    const int lane = threadIdx.x % 32, u = lane%4, head = blockIdx.y;
    const int n = a.tokens, nq = (n+15)/16*16, nk = (n+63)/64*64, nv = (n+31)/32*32;
    const int start = (blockIdx.x*Warps + threadIdx.x/32)*16;
    const int row = start + lane/4;
    const int r = head*nq + (start < n ? row : lane/4);
    const int8_t* k = a.k + head*nk*D;
    const int8_t* vt = a.vt + head*D*nv;
    const float* ks = a.ks + head*nk;
    if (threadIdx.x < N) {
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            *reinterpret_cast<unsigned long long*>(&tiles[i].k[threadIdx.x][72]) = 0;
    }
    prefetch<Warps,Tail>(tiles[0], k, vt, ks, nv, 0);
    int q[3][4] = {};
    float qs[2];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int* src = reinterpret_cast<const int*>(a.q + (r+h*8)*D);
        qs[h] = a.qs[r+h*8] * (1.44269504089f / sqrtf(72.f));
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            q[p][h] = src[p*8+u];
            q[p][h+2] = src[p*8+u+4];
        }
        q[2][h] = u < 2 ? src[16+u] : 0;
    }
    float peak[2] = {-CUDART_INF_F, -CUDART_INF_F}, denom[2] = {};
    float acc[9][4] = {};
    for (int t = 0; t < n; t += N) {
        const int slot = (t/N) & 1;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (t+N < n) prefetch<Warps,Tail>(tiles[slot^1], k, vt, ks, nv, t+N);
        int scores[8][4] = {}, prob[2][4];
        float factor[2];
        dot(tiles[slot], q, scores);
        softmax<Tail>(scores, tiles[slot].ks, n-t, qs, peak, denom, factor, prob);
        weighted_sum(tiles[slot], prob, factor, acc);
    }
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        float mass = denom[h];
        mass += __shfl_xor_sync(0xffffffff, mass, 1);
        mass += __shfl_xor_sync(0xffffffff, mass, 2);
        const float inv = 1.f/mass;
        if (row+h*8 >= n) continue;
        #pragma unroll
        for (int j = 0; j < 9; ++j) {
            int col = j*8 + u*2;
            auto* dst = a.out + (head*n + row+h*8)*D + col;
            const float* s = a.vs + head*D + col;
            *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(
                acc[j][2*h]*inv*s[0], acc[j][2*h+1]*inv*s[1]);
        }
    }
}
}  // namespace mixed_attention

OP int attention_int8_fp8(const int8_t* q, const int8_t* k, const int8_t* vt,
                              const float* qs, const float* ks, const float* vs,
                              __nv_bfloat16* out, int heads, int n, int warps, cudaStream_t stream) {
    using namespace mixed_attention;
    if (n <= 0 || heads <= 0 || (warps != 4 && warps != 8)) return cudaErrorInvalidValue;
    Inputs a{q,k,vt,qs,ks,vs,out,n};
    dim3 grid((n+16*warps-1)/(16*warps), heads);
    if (warps == 8) {
        if (n%64) fused<8,true><<<grid,256,0,stream>>>(a);
        else fused<8,false><<<grid,256,0,stream>>>(a);
    } else {
        if (n%64) fused<4,true><<<grid,128,0,stream>>>(a);
        else fused<4,false><<<grid,128,0,stream>>>(a);
    }
    return cudaGetLastError();
}
#endif

// 目标图的双 INT8 Attention。条件和目标各自补齐到 64，分开存储、共用在线 Softmax。
#include "../cuda/rotation.cuh"

namespace {
constexpr int Heads = 32, D = 128, N = 64;
constexpr int Rows = 96, Threads = Rows * 2;
constexpr float LogScale = 1.44269504089f / 11.313708499f;

// 原始 Token = 16*u + 4*j + l，其中 u 是四个协作 lane 的编号。
// QK 的两对分数分别落在同一线程，H16 后直接拼成 PV 的四个 INT8。
__device__ __forceinline__ int key_slot(int token) {
    return (token & 12)*4 + (token >> 4)*2 + (token & 2)*4 + (token & 1);
}

// V: [tokens,32,128] -> [块,32,128,64]。每 64 行、8 通道共享一个 scale。
// 先按通道合并读，再在共享内存中把每四个 Token 的结果排成 MMA 的 K 维顺序。
__global__ void pack_v(const bf16* src, int8_t* vt, float* scales, int n) {
    __shared__ float peaks[4][16];
    __shared__ int packed[D][17];
    const int c = threadIdx.x % D, u = threadIdx.x / D;
    const int h = blockIdx.y, tile_id = blockIdx.x * Heads + h;
    const int row = blockIdx.x*N + u*16;
    float v[4][4];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const size_t offset = (size_t(row+i)*Heads + h)*D + c;
        v[i/4][i%4] = row+i < n ? fp(src[offset]) : 0.f;
    }
    float a = rot::tokens16(v);
    #pragma unroll
    for (int step = 4; step; step >>= 1)
        a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, step));
    if (c % 8 == 0) peaks[u][c/8] = a;
    __syncthreads();
    const int group = c / 8;
    a = fmaxf(fmaxf(peaks[0][group], peaks[1][group]), fmaxf(peaks[2][group], peaks[3][group]));
    const float scale = fmaxf(a, 1.e-20f) * (1.f / 127.f);
    if (!u && c % 8 == 0) scales[tile_id*16 + group] = scale;
    const float inv = __frcp_rn(scale);
    #pragma unroll
    for (int j = 0; j < 4; ++j) packed[c][j*4+u] = rot::pack(v[j], inv);
    __syncthreads();
    const int* p = &packed[threadIdx.x/4][threadIdx.x%4*4];
    reinterpret_cast<int4*>(vt + size_t(tile_id)*D*N)[threadIdx.x] = make_int4(p[0],p[1],p[2],p[3]);
}

struct KV {
    const int8_t *k, *vt;
    const float *ks, *vs;
    int n;
};
struct alignas(16) Tile {
    int8_t k[N*D], v[D*N];
    float ks[N], vs[D/8];
};

// K 保持 [token,head,dim]，首步因果条件分支也可直接读取。V 已按块转置。
__device__ __forceinline__ void prefetch(Tile& dst, KV src, int block, int h) {
    const int t = threadIdx.x;
    const unsigned kb = __cvta_generic_to_shared(dst.k);
    #pragma unroll
    for (int i = 0; i < N*D/16; i += Threads) {
        // 192 线程最后一轮只有 128 个有效的 16 字节片段。
        if (t+i >= N*D/16) continue;
        const int r = (t+i)/8, col = (t+i)%8, token = block*N+r;
        const unsigned addr = kb + 16*tile::shared_index<D>(key_slot(r), col);
        const int8_t* in = src.k + (size_t(min(token,src.n-1))*Heads + h)*D + 16*col;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(addr), "l"(in) : "memory");
    }
    if (t < N) {
        const int row = block*N + t;
        if (row < src.n) {
            const unsigned addr = __cvta_generic_to_shared(dst.ks + t);
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
                         :: "r"(addr), "l"(src.ks + row*Heads+h) : "memory");
        } else dst.ks[t] = -1.f;
    }
    const int id = block*Heads + h;
    if (t < 4) {
        const unsigned addr = __cvta_generic_to_shared(dst.vs + t*4);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(addr), "l"(src.vs + id*16+t*4) : "memory");
    }
    tile::copy_tile<D,N,Threads>(__cvta_generic_to_shared(dst.v), src.vt + size_t(id)*D*N, N);
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void dot(const Tile& s, const int (&q)[4][4], int (&scores)[8][4]) {
    const unsigned base = __cvta_generic_to_shared(s.k);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int b[4];
            tile::load_fragment<D>(b, base, j*16, p*32);
            const int lo[2] = {b[0], b[2]}, hi[2] = {b[1], b[3]};
            tile::mma(scores[2*j], q[p], lo);
            tile::mma(scores[2*j+1], q[p], hi);
        }
    }
}

__device__ __forceinline__ float max4(float a) {
    a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, 1));
    return fmaxf(a, __shfl_xor_sync(0xffffffff, a, 2));
}

using tile::exp2_fast;

// 每行按 64 个键独立量化。分母使用旋转前的 FP32 概率，四个 lane 在最后归约一次。
template<bool Tail>
__device__ __forceinline__ void probabilities(const Tile& s, const int (&score)[8][4],
        const float* qs, float* peak, float* denom, float* decay, float* ps, int (&p)[2][4]) {
    const int u = threadIdx.x % 4;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        float z[4][4], high = peak[i];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const float ks = s.ks[u*16 + j*4 + l];
                const float logit = float(score[2*j+l/2][2*i+l%2]) * ks * qs[i];
                z[j][l] = Tail && ks < 0.f ? -CUDART_INF_F : logit;
                high = fmaxf(high, z[j][l]);
            }
        }
        high = max4(high);
        decay[i] = exp2_fast(peak[i] - high);
        peak[i] = high;
        float mass = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int l = 0; l < 4; ++l)
                z[j][l] = exp2_fast(z[j][l] - high);
            mass += (z[j][0]+z[j][1]) + (z[j][2]+z[j][3]);
        }
        denom[i] = denom[i]*decay[i] + mass;
        ps[i] = fmaxf(max4(rot::tokens16(z)), 1.e-20f) * (1.f/127.f);
        const float inv = __frcp_rn(ps[i]);
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            p[j/2][i+2*(j%2)] = rot::pack(z[j], inv);
    }
}

__device__ __forceinline__ void pv(const Tile& s, const int (&p)[2][4], const float* decay,
                                   const float* ps, float (&sum)[16][4]) {
    const unsigned base = __cvta_generic_to_shared(s.v);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int partial[2][4] = {};
        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            int w[4];
            tile::load_fragment<N>(w, base, j*16, b*32);
            const int lo[2] = {w[0],w[2]}, hi[2] = {w[1],w[3]};
            tile::mma(partial[0], p[b], lo);
            tile::mma(partial[1], p[b], hi);
        }
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int c = 2*j+k;
            #pragma unroll
            for (int l = 0; l < 4; ++l)
                sum[c][l] = sum[c][l]*decay[l/2] + float(partial[k][l])*(ps[l/2]*s.vs[c]);
        }
    }
}

// 每个 warp 计算 16 行，6 个 warp 共用双缓冲 KV。
__global__ void __launch_bounds__(Threads, 2)
attend(const int8_t* q, const float* qs, KV prefix, KV live, bf16* out) {
    __shared__ Tile tiles[2];
    const int h = blockIdx.y, lane = threadIdx.x % 32, u = lane % 4;
    const int row = blockIdx.x*Rows + threadIdx.x/32*16 + lane/4;
    const int np = (prefix.n+N-1)/N, count = np + (live.n+N-1)/N;
    prefetch(tiles[0], prefix, 0, h);
    int query[4][4];
    float scale[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int index = min(row+i*8, live.n-1)*Heads+h;
        const int* src = reinterpret_cast<const int*>(q + size_t(index)*D);
        scale[i] = qs[index] * LogScale;
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            query[d][i] = src[d*8+u];
            query[d][i+2] = src[d*8+u+4];
        }
    }
    float peak[2] = {-CUDART_INF_F, -CUDART_INF_F}, denom[2] = {};
    float sum[16][4] = {};
    #pragma unroll 1
    for (int t = 0; t < count; ++t) {
        const int slot = t & 1;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (t+1 < count) {
            const bool cached = t+1 < np;
            prefetch(tiles[slot^1], cached ? prefix : live, cached ? t+1 : t+1-np, h);
        }
        const Tile& s = tiles[slot];
        int score[8][4] = {}, p[2][4];
        float decay[2], ps[2];
        dot(s, query, score);
        const bool tail = (t+1 == np && prefix.n%N) || (t+1 == count && live.n%N);
        if (tail) probabilities<true>(s, score, scale, peak, denom, decay, ps, p);
        else probabilities<false>(s, score, scale, peak, denom, decay, ps, p);
        pv(s, p, decay, ps, sum);
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        float mass = denom[i];
        mass += __shfl_xor_sync(0xffffffff, mass, 1);
        mass += __shfl_xor_sync(0xffffffff, mass, 2);
        if (row+i*8 >= live.n) continue;
        const float inv = __frcp_rn(mass);
        auto* dst = out + (size_t(row+i*8)*Heads+h)*D + 2*u;
        #pragma unroll
        for (int j = 0; j < 16; ++j)
            *reinterpret_cast<__nv_bfloat162*>(dst+j*8) =
                __floats2bfloat162_rn(sum[j][2*i]*inv, sum[j][2*i+1]*inv);
    }
}

}  // namespace

OP int dit_rotate_v(const bf16* v, int8_t* vt, float* vs, int n, cudaStream_t stream) {
    if (n <= 0) return cudaErrorInvalidValue;
    pack_v<<<dim3((n+N-1)/N,Heads),4*D,0,stream>>>(v,vt,vs,n);
    return cudaGetLastError();
}

OP int dit_attention_int8(const int8_t* q, const float* qs,
                          const int8_t* pk, const int8_t* pv, const float* pks, const float* pvs,
                          const int8_t* k, const int8_t* v, const float* ks, const float* vs,
                          bf16* out, int prefix, int live, cudaStream_t stream) {
    if (prefix <= 0 || live <= 0) return cudaErrorInvalidValue;
    const KV cached{pk,pv,pks,pvs,prefix}, current{k,v,ks,vs,live};
    attend<<<dim3((live+Rows-1)/Rows, Heads), Threads, 0, stream>>>(q, qs, cached, current, out);
    return cudaGetLastError();
}

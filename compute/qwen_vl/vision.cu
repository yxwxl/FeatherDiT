// 输入为加过 bias 的 [tokens, 3×1152]，输出直接匹配 72 维融合 Attention。
#include "../cuda/common.cuh"

namespace vision_prepare {
constexpr int Heads = 16, D = 72, Width = Heads * D, Rows = 64;

__device__ __forceinline__ void rotate(const bf16* x, bf16* y, float c, float s) {
    const float a = fp(x[0]), b = fp(x[D/2]);
    // 对齐 rope.cu 的舍入顺序：先算 sin 项，再融合 cos 项。
    y[0] = bf(__fmaf_rn(a,c,-__fmul_rn(b,s)));
    y[D/2] = bf(__fmaf_rn(b,c,__fmul_rn(a,s)));
}

// 一个 block 处理一个 head 中的 64 个 token，直接写 [head,token,dim]。
// K 必须先舍入到 BF16 再参与求和。V 只统计峰值，转置时直接从原始 QKV 读取。
__global__ void split_rope(const bf16* src, const float* cos, const float* sin,
                           bf16* q, bf16* k, float2* partial, int n) {
    __shared__ float4 buf[8][36];
    const int j = threadIdx.x, lane = threadIdx.y, head = blockIdx.y;
    const int col = head*D + j;
    float4 local = {};
    #pragma unroll
    for (int i = 0; i < Rows; i += 8) {
        int t = blockIdx.x*Rows + i + lane;
        if (t >= n) continue;
        int dst = (head*n+t)*D+j, pos = t*36+j;
        const bf16* x = src + t*3*Width + col;
        float c = cos[pos], s = sin[pos];
        rotate(x, q+dst, c, s);
        rotate(x+Width, k+dst, c, s);
        local.x += fp(k[dst]);
        local.y += fp(k[dst+36]);
        local.z = fmaxf(local.z, fabsf(fp(x[2*Width])));
        local.w = fmaxf(local.w, fabsf(fp(x[2*Width+36])));
    }
    buf[lane][j] = local;
    __syncthreads();
    if (lane == 0) {
        #pragma unroll
        for (int i = 1; i < 8; ++i) {
            float4 other = buf[i][j];
            local.x += other.x;
            local.y += other.y;
            local.z = fmaxf(local.z, other.z);
            local.w = fmaxf(local.w, other.w);
        }
        partial[blockIdx.x*Width+col] = make_float2(local.x, local.z);
        partial[blockIdx.x*Width+col+36] = make_float2(local.y, local.w);
    }
}

// 两个跨 token 的统计量共用一次归约，输出只占 2×1152 个 float。
__global__ void reduce_stats(const float2* partial, float* mean, float* scale, int n) {
    __shared__ float2 buf[8][32];
    int lane = threadIdx.x, part = threadIdx.y, col = blockIdx.x*32+lane;
    float sum = 0.f, peak = 0.f;
    for (int i = part; i < (n+Rows-1)/Rows; i += 8) {
        float2 a = partial[i*Width+col];
        sum += a.x;
        peak = fmaxf(peak,a.y);
    }
    buf[part][lane] = make_float2(sum,peak);
    __syncthreads();
    if (part == 0) {
        #pragma unroll
        for (int i = 1; i < 8; ++i) {
            sum += buf[i][lane].x;
            peak = fmaxf(peak,buf[i][lane].y);
        }
        mean[col] = sum * (1.f / n);
        scale[col] = fmaxf(peak,1.e-20f) * (1.f/448.f);
    }
}

// 32×64 转置块。每次读两个相邻通道，写回时每个 warp 连续写 32 个 token。
__global__ void transpose_v(const bf16* src, const float* scale, unsigned char* vt, int n) {
    __shared__ unsigned short tile[32][33];
    int x = threadIdx.x, y = threadIdx.y;
    int first = blockIdx.x*64, base = blockIdx.y*32;
    int col = first + x*2, stride = (n+31)/32*32;
    float s0 = scale[col], s1 = scale[col+1];
    #pragma unroll
    for (int i = y; i < 32; i += 8) {
        int t = base+i;
        unsigned short packed = 0;
        if (t < n) {
            const bf16* v = src + t*3*Width + 2*Width + col;
            float a = fp(v[0])/s0, b = fp(v[1])/s1;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(packed) : "f"(a), "f"(b));
        }
        tile[i][x] = packed;
    }
    __syncthreads();
    #pragma unroll
    for (int j = y; j < 32; j += 8) {
        unsigned short p = tile[x][j];
        int dst = (first+2*j)*stride + base+x;
        vt[dst] = p & 255;
        vt[dst+stride] = p >> 8;
    }
}
}  // namespace vision_prepare

OP int vision_split_rope(const bf16* src, const float* cos, const float* sin,
                             bf16* q, bf16* k, float2* partial, int n, cudaStream_t stream) {
    vision_prepare::split_rope<<<dim3((n+63)/64,vision_prepare::Heads),dim3(36,8),0,stream>>>(src,cos,sin,q,k,partial,n);
    return cudaGetLastError();
}

OP int vision_stats(const float2* partial, float* mean, float* scale, int n, cudaStream_t stream) {
    vision_prepare::reduce_stats<<<36,dim3(32,8),0,stream>>>(partial,mean,scale,n);
    return cudaGetLastError();
}

OP int vision_transpose_v(const bf16* src, const float* scale, unsigned char* vt,
                              int n, cudaStream_t stream) {
    vision_prepare::transpose_v<<<dim3(18,(n+31)/32),dim3(32,8),0,stream>>>(src,scale,vt,n);
    return cudaGetLastError();
}

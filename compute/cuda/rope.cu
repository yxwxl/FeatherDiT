#include "common.cuh"

namespace {
// 每个 warp 处理一个头，同时覆盖 Q、K 头数不同的 GQA。
// 模型侧准备好 [tokens, D/2] 的角度表，此处无需了解各轴的位置编号。
template<int D, bool Adjacent, bool Normalize>
__global__ void rotate(const bf16* q, const bf16* k, const bf16* qw, const bf16* kw,
                       const float* cos_table, const float* sin_table, bf16* qo, bf16* ko,
                       int tokens, int hq, int hk, float eps) {
    const int warp = blockIdx.x * 8 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int token = warp / (hq + hk);
    if (token >= tokens) return;
    const int head = warp % (hq + hk);
    const bool query = head < hq;
    const size_t row = query ? size_t(token) * hq + head : size_t(token) * hk + head - hq;
    const bf16* x = (query ? q : k) + row * D;
    bf16* out = (query ? qo : ko) + row * D;

    [[maybe_unused]] float inv = 1.f;
    if constexpr (Normalize) {
        float sum = 0.f;
        #pragma unroll
        for (int i = lane; i < D; i += 32) {
            float v = fp(x[i]);
            sum += v * v;
        }
        inv = rsqrtf(warp_sum(sum) / D + eps);
    }

    #pragma unroll
    for (int j = lane; j < D / 2; j += 32) {
        // Qwen-VL 前后半配对，DiT 的复数旋转使用相邻通道配对。
        const int a = Adjacent ? 2 * j : j;
        const int b = Adjacent ? a + 1 : j + D / 2;
        float left = fp(x[a]), right = fp(x[b]);
        if constexpr (Normalize) {
            const bf16* w = query ? qw : kw;
            left = fp(bf(fp(bf(left * inv)) * fp(w[a])));
            right = fp(bf(fp(bf(right * inv)) * fp(w[b])));
        }
        const size_t idx = size_t(token) * (D / 2) + j;
        const float c = cos_table[idx], s = sin_table[idx];
        out[a] = bf(left * c - right * s);
        out[b] = bf(left * s + right * c);
    }
}
}  // namespace

OP int qk_rope(const bf16* q, const bf16* k, const bf16* qw, const bf16* kw,
               const float* cos_table, const float* sin_table, bf16* qo, bf16* ko,
               int tokens, int hq, int hk, int dim, int adjacent, float eps, cudaStream_t stream) {
    const int blocks = (tokens * (hq + hk) + 7) / 8;
    if ((qw == nullptr) != (kw == nullptr)) return cudaErrorInvalidValue;
#define ROTATE(D,A,N) rotate<D,A,N><<<blocks, 256, 0, stream>>>(q,k,qw,kw,cos_table,sin_table,qo,ko,tokens,hq,hk,eps)
    if (dim == 72 && !adjacent && !qw) {
        ROTATE(72, false, false);  // Qwen-VL 视觉分支
    } else if (dim == 128) {
        if (adjacent) {
            if (qw) ROTATE(128, true, true);
            else ROTATE(128, true, false);
        } else {
            if (qw) ROTATE(128, false, true);
            else ROTATE(128, false, false);
        }
    } else {
        return cudaErrorInvalidValue;
    }
#undef ROTATE
    return cudaGetLastError();
}

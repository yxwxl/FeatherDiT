#include "common.cuh"

namespace {
// 视觉编码器使用 weight 和 bias。DiT 可省略仿射参数并直接融合 1 + scale。
template<bool RMS>
__global__ void normalize(const bf16* x, const bf16* weight, const bf16* bias,
                      const bf16* scale, bf16* out, int width, float eps, bool broadcast) {
    const size_t base = size_t(blockIdx.x) * width;
    float mean = 0.f;
    if constexpr (!RMS) {
        float sum = 0.f;
        for (int j = threadIdx.x; j < width; j += blockDim.x)
            sum += fp(x[base + j]);
        mean = sum256(sum) / width;
    }
    float squares = 0.f;
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        const float d = fp(x[base + j]) - mean;
        squares += d * d;
    }
    const float inv = rsqrtf(sum256(squares) / width + eps);
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        float v = (fp(x[base + j]) - mean) * inv;
        if (weight) v *= fp(weight[j]);
        if (bias) v += fp(bias[j]);
        if (scale) v *= 1.f + fp(scale[broadcast ? j : base + j]);
        out[base + j] = bf(v);
    }
}

}  // namespace

OP int layer_norm(const bf16* x, const bf16* w, const bf16* bias, const bf16* scale,
                  bf16* out, int rows, int width, float eps, int broadcast, cudaStream_t stream) {
    normalize<false><<<rows, 256, 0, stream>>>(x, w, bias, scale, out, width, eps, broadcast);
    return cudaGetLastError();
}

// DiT 文本投影前执行 RMSNorm，通道增益为 1 + weight。
OP int rms_norm_centered(const bf16* x, const bf16* w, bf16* out,
                         int rows, int width, float eps, cudaStream_t stream) {
    normalize<true><<<rows, 256, 0, stream>>>(x, nullptr, nullptr, w, out, width, eps, true);
    return cudaGetLastError();
}

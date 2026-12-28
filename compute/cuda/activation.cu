// Merger 的标准 GELU 使用 erf。Transformer Block 继续使用原有的 tanh 近似。
#include "common.cuh"

namespace {
enum Kind { Gelu, GeluTanh, Silu };

template<Kind K>
__global__ void activate(const bf16* x, bf16* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = fp(x[i]);
    if constexpr (K == Silu) y[i] = bf(silu_value(v));
    else if constexpr (K == GeluTanh) y[i] = bf(gelu_tanh_value(v));
    else y[i] = bf(0.5f * v * (1.f + erff(v * 0.7071067811865475f)));
}
}  // namespace

OP int gelu_bf16(const bf16* x, bf16* y, int n, cudaStream_t stream) {
    if (n <= 0) return cudaErrorInvalidValue;
    activate<Gelu><<<(n+255)/256,256,0,stream>>>(x,y,n);
    return cudaGetLastError();
}

OP int gelu_tanh_bf16(const bf16* x, bf16* y, int n, cudaStream_t stream) {
    if (n <= 0) return cudaErrorInvalidValue;
    activate<GeluTanh><<<(n+255)/256,256,0,stream>>>(x,y,n);
    return cudaGetLastError();
}

OP int silu_bf16(const bf16* x, bf16* y, int n, cudaStream_t stream) {
    if (n <= 0) return cudaErrorInvalidValue;
    activate<Silu><<<(n+255)/256,256,0,stream>>>(x,y,n);
    return cudaGetLastError();
}

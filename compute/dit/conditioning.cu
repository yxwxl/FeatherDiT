// 单样本 DiT 辅助算子。所有时间使用归一化 sigma，条件行固定为零。
#include "../cuda/common.cuh"

namespace {
__global__ void time_features(float sigma, bf16* out) {
    const int i = threadIdx.x;
    // 与调度器一致，先将 0..1000 时间步转为 BF16，再归一化送入模型。
    const float time = blockIdx.x ? 0.f : fp(bf(fp(bf(sigma * 1000.f)) / 1000.f));
    const float phase = 1000.f * time * expf(-logf(10000.f) * i / 128.f);
    float s, c;
    sincosf(phase, &s, &c);
    out[blockIdx.x * 256 + i] = bf(c);
    out[blockIdx.x * 256 + 128 + i] = bf(s);
}

// [时间行,4,4096] -> [4,时间行,4096]。每步只计算一次门值，供全部层复用。
__global__ void split_modulation(const bf16* x, bf16* out, int rows) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    const int part = blockIdx.y, row = blockIdx.z;
    const bf16 v = x[(row * 4 + part) * 4096 + channel];
    out[(part * rows + row) * 4096 + channel] = (part & 1) ? bf(tanhf(fp(v))) : v;
}

// 每次写一个文本段或一张图。三轴维度为 16/56/56，每对相邻通道共用一个角度。
// 文本逐 Token 因果，图像块内双向，均能看到前面的全部条件。
__global__ void positions(float* cos_table, float* sin_table, int* limits, int start,
                          int length, int frame, int height, int width) {
    const int row = blockIdx.x * 4 + threadIdx.x / 64, col = threadIdx.x % 64;
    if (row >= length) return;
    const int token = start + row;
    int pos = frame + row;
    if (width) {
        if (col < 8) pos = frame;
        else if (col < 36) pos = row / width - (height + 1) / 2;
        else pos = row % width - (width + 1) / 2;
    }
    const int dim = col < 8 ? 8 : 28;
    const int i = col < 8 ? col : (col - 8) % 28;
    const float angle = float(pos) / powf(10000.f, float(i) / dim);
    sincosf(angle, sin_table + token * 64 + col, cos_table + token * 64 + col);
    if (col == 0) limits[token] = width ? start + length : token + 1;
}

__global__ void euler(const bf16* x, const bf16* prediction, bf16* out, int count, float delta) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = bf(fp(x[i]) + delta * fp(prediction[i]));
}
}  // namespace

OP int dit_time(bf16* out, int rows, float sigma, cudaStream_t stream) {
    if (rows != 1 && rows != 2) return cudaErrorInvalidValue;
    time_features<<<rows,128,0,stream>>>(sigma, out);
    return cudaGetLastError();
}

OP int dit_modulation(const bf16* x, bf16* out, int rows, cudaStream_t stream) {
    if (rows != 1 && rows != 2) return cudaErrorInvalidValue;
    split_modulation<<<dim3(16,4,rows),256,0,stream>>>(x, out, rows);
    return cudaGetLastError();
}

OP int dit_positions(float* c, float* s, int* limits, int start, int length,
                     int frame, int height, int width, cudaStream_t stream) {
    if (length <= 0 || start < 0 || (width && height * width != length)) return cudaErrorInvalidValue;
    positions<<<(length+3)/4,256,0,stream>>>(c, s, limits, start, length, frame, height, width);
    return cudaGetLastError();
}

OP int dit_euler(const bf16* x, const bf16* pred, bf16* out, int count, float delta, cudaStream_t stream) {
    if (count <= 0) return cudaErrorInvalidValue;
    euler<<<(count+255)/256,256,0,stream>>>(x, pred, out, count, delta);
    return cudaGetLastError();
}

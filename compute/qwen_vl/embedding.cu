// Qwen-VL 文本 Embedding。CPU 按 Token 顺序选行，只传本次使用的权重和 scale。
#include "../cuda/common.cuh"

namespace {
constexpr int HIDDEN = 4096;
constexpr int GROUP = 256;
constexpr int GROUPS_PER_BLOCK = 4;
constexpr int BLOCKS_PER_ROW = HIDDEN / (GROUP * GROUPS_PER_BLOCK);
constexpr int THREADS_PER_GROUP = GROUP / 4;

// 与 quantize.cu 使用相同的对称正交 H4，逆变换与正变换相同。
// 四级蝶形先用 INT32 精确求和，最后一次性乘以 scale / 16。
__device__ __forceinline__ void butterfly(int& a, int& b, int& c, int& d) {
    const int sum = a + b + c + d;
    const int x = sum - 2 * d, y = sum - 2 * c;
    d = sum - 2 * a;
    c = sum - 2 * b;
    a = x;
    b = y;
}

__global__ void embedding_kernel(const int8_t* rows, const float* scales, bf16* out) {
    __shared__ int tile[GROUPS_PER_BLOCK][GROUP];
    const int slot = threadIdx.x / THREADS_PER_GROUP;
    const int lane = threadIdx.x % THREADS_PER_GROUP;
    const size_t base = (size_t(blockIdx.x) * GROUPS_PER_BLOCK + slot) * GROUP;
    const float scale = scales[blockIdx.x / BLOCKS_PER_ROW] * (1.f / 16.f);
    int* v = tile[slot];

    // 每组 64 个线程，每个线程处理 4 项。反向遍历四级步长。
    #pragma unroll
    for (int stride = 64; stride > 0; stride /= 4) {
        const int i = (lane / stride) * (4 * stride) + lane % stride;
        int values[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = i + j * stride;
            values[j] = stride == 64 ? int(rows[base + col]) : v[col];
        }
        butterfly(values[0], values[1], values[2], values[3]);

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = i + j * stride;
            if (stride == 1) out[base + col] = bf(float(values[j]) * scale);
            else v[col] = values[j];
        }
        if (stride != 1) __syncthreads();
    }
}
}  // namespace

// 连续显存输入 rows INT8[M,4096]、scales FP32[M,1]，输出 out BF16[M,4096]。
// 异步提交到调用方的流，输入缓冲区需保留到该流执行完本次计算。
OP int embedding(const int8_t* rows, const float* scales, bf16* out, int m, cudaStream_t stream) {
    if (!rows || !scales || !out || m <= 0 || m > 0x7fffffff / BLOCKS_PER_ROW)
        return cudaErrorInvalidValue;
    embedding_kernel<<<m * BLOCKS_PER_ROW, GROUPS_PER_BLOCK * THREADS_PER_GROUP, 0, stream>>>(
        rows, scales, out);
    return cudaGetLastError();
}

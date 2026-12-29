#include "launch.h"
#include "video.h"

#include <algorithm>
#include <cstring>
#include <cuda_fp16.h>

namespace {
constexpr unsigned Threads = 256;

unsigned blocks(uint64_t n) {
    return static_cast<unsigned>(std::min<uint64_t>((n + Threads - 1) / Threads, 65535));
}

__global__ void lower(const half *x, half *columns, video::Shape shape, uint32_t first,
                      uint64_t elements) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < elements;
         i += gridDim.x * blockDim.x) {
        uint64_t source;
        columns[i] = shape.source(first + i / shape.depth(), i % shape.depth(), source)
                         ? x[source]
                         : __float2half(0.0f);
    }
}

__global__ void finish(const float *sums, const float *bias, const half *residual, half *out,
                       uint64_t offset, uint64_t elements, uint32_t outputs) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < elements;
         i += gridDim.x * blockDim.x) {
        float v = sums[i] + bias[i % outputs];
        if (residual)
            v += __half2float(residual[offset + i]);
        out[offset + i] = __float2half(v);
    }
}
} // namespace

cudaError_t launch_convolution(const char *name, void *const *b, size_t n, const uint32_t *p,
                               size_t np, uint64_t count, unsigned group, bool groups,
                               cudaStream_t stream, cublasHandle_t blas) {
    if (!name || std::strcmp(name, "mpp_video_convolution") || !b || n != 5 || !p || np != 15 ||
        !groups || group != 256 || !blas)
        return cudaErrorInvalidValue;
    video::Shape s;
    static_assert(sizeof(s) == 15 * sizeof(*p));
    std::memcpy(&s, p, sizeof(s));
    if (!s.valid() || count != ((s.rows + 127ull) / 128) * ((s.outputs + 127ull) / 128) || !b[0] ||
        !b[1] || !b[2] || (s.residual && !b[3]) || !b[4])
        return cudaErrorInvalidValue;
    const uint64_t depth = s.depth(), outputs = s.outputs;
    const uint32_t step = std::min<uint64_t>(
        s.rows, std::max<uint64_t>(1, (32ull << 20) / (2 * depth + 4 * outputs)));
    const uint64_t column_bytes = (2 * step * depth + 255) & ~uint64_t(255);
    half *columns = nullptr;
    auto err = cudaMallocAsync(&columns, column_bytes + 4 * step * outputs, stream);
    if (err != cudaSuccess)
        return err;
    auto *sums = reinterpret_cast<float *>(columns + column_bytes / 2);
    const float one = 1, zero = 0;
    for (uint32_t first = 0; first < s.rows; first += step) {
        const uint32_t rows = std::min(step, s.rows - first);
        lower<<<blocks(rows * depth), Threads, 0, stream>>>(static_cast<const half *>(b[0]),
                                                            columns, s, first, rows * depth);
        err = cudaGetLastError();
        if (err != cudaSuccess)
            break;
        if (cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, outputs, rows, depth, &one, b[1],
                         CUDA_R_16F, depth, columns, CUDA_R_16F, depth, &zero, sums, CUDA_R_32F,
                         outputs, CUBLAS_COMPUTE_32F,
                         CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
            err = cudaErrorUnknown;
            break;
        }
        finish<<<blocks(rows * outputs), Threads, 0, stream>>>(
            sums, static_cast<const float *>(b[2]),
            s.residual ? static_cast<const half *>(b[3]) : nullptr, static_cast<half *>(b[4]),
            first * outputs, rows * outputs, s.outputs);
        err = cudaGetLastError();
        if (err != cudaSuccess)
            break;
    }
    auto release = cudaFreeAsync(columns, stream);
    return err == cudaSuccess ? release : err;
}

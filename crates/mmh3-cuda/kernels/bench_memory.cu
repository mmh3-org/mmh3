#include "bench_common.cuh"

namespace {

__global__ void copy_kernel(const uint4 *source, uint4 *destination, size_t count) {
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < count;
         index += stride) {
        destination[index] = source[index];
    }
}

} // namespace

extern "C" int mmh3_bench_memory_copy(size_t bytes, int iterations,
                                      float *kernel_gigabytes_per_second,
                                      float *memcpy_gigabytes_per_second, char *message,
                                      size_t message_size) {
    if (!kernel_gigabytes_per_second || !memcpy_gigabytes_per_second || !bytes ||
        bytes % sizeof(uint4) != 0 || bytes > SIZE_MAX / 2 || iterations <= 0) {
        return cuda_failure(cudaErrorInvalidValue, "memory copy", message, message_size);
    }
    int processors;
    cudaError_t status = benchmark_processors(&processors);
    if (status != cudaSuccess) {
        return cuda_failure(status, "multiprocessor count", message, message_size);
    }
    DeviceMemory source, destination;
    if ((status = cudaMalloc(&source.pointer, bytes)) != cudaSuccess ||
        (status = cudaMalloc(&destination.pointer, bytes)) != cudaSuccess) {
        return cuda_failure(status, "cudaMalloc", message, message_size);
    }
    if ((status = fill_pattern(source.pointer, bytes, 3)) != cudaSuccess) {
        return cuda_failure(status, "fill", message, message_size);
    }
    const size_t count = bytes / sizeof(uint4);
    const unsigned blocks = processors * 16;
    auto copy = [&]() {
        copy_kernel<<<blocks, 256>>>(static_cast<const uint4 *>(source.pointer),
                                     static_cast<uint4 *>(destination.pointer), count);
        return cudaGetLastError();
    };
    float elapsed;
    if ((status = copy()) != cudaSuccess) {
        return cuda_failure(status, "copy kernel", message, message_size);
    }
    if (int error =
            measure_cuda(&elapsed, iterations, "copy kernel", message, message_size, copy)) {
        return error;
    }
    *kernel_gigabytes_per_second =
        static_cast<float>(2.0 * bytes * iterations / (elapsed * 1e-3) / 1e9);

    auto transfer = [&]() {
        return cudaMemcpyAsync(destination.pointer, source.pointer, bytes,
                               cudaMemcpyDeviceToDevice);
    };
    if ((status = cudaMemcpy(destination.pointer, source.pointer, bytes,
                             cudaMemcpyDeviceToDevice)) != cudaSuccess) {
        return cuda_failure(status, "cudaMemcpy", message, message_size);
    }
    if (int error =
            measure_cuda(&elapsed, iterations, "cudaMemcpy", message, message_size, transfer)) {
        return error;
    }
    *memcpy_gigabytes_per_second =
        static_cast<float>(2.0 * bytes * iterations / (elapsed * 1e-3) / 1e9);
    return 0;
}

#pragma once

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>

namespace {

struct DeviceMemory {
    void *pointer = nullptr;
    ~DeviceMemory() {
        if (pointer != nullptr) {
            cudaFree(pointer);
        }
    }
};

struct EventPair {
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    ~EventPair() {
        if (start != nullptr) {
            cudaEventDestroy(start);
        }
        if (stop != nullptr) {
            cudaEventDestroy(stop);
        }
    }
};

void write_message(char *message, size_t message_size, const char *text) {
    if (message != nullptr && message_size > 0) {
        std::snprintf(message, message_size, "%s", text);
    }
}

int cuda_failure(cudaError_t status, const char *what, char *message, size_t message_size) {
    char text[256];
    std::snprintf(text, sizeof(text), "%s: %s", what, cudaGetErrorString(status));
    write_message(message, message_size, text);
    return static_cast<int>(status);
}

__global__ void fill_pattern_kernel(uint8_t *data, size_t bytes, uint32_t seed) {
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < bytes;
         index += stride) {
        uint32_t hash = static_cast<uint32_t>(index) * 2654435761u ^ seed;
        hash ^= hash >> 15;
        data[index] = static_cast<uint8_t>(hash & 0x3F);
    }
}

inline cudaError_t fill_pattern(void *data, size_t bytes, uint32_t seed) {
    fill_pattern_kernel<<<1024, 256>>>(static_cast<uint8_t *>(data), bytes, seed);
    return cudaGetLastError();
}

inline cudaError_t benchmark_processors(int *processors) {
    int device;
    cudaError_t status = cudaGetDevice(&device);
    if (status != cudaSuccess) {
        return status;
    }
    status = cudaDeviceGetAttribute(processors, cudaDevAttrMultiProcessorCount, device);
    if (status != cudaSuccess) {
        return status;
    }
    return *processors > 0 && *processors <= INT_MAX / 16 ? cudaSuccess : cudaErrorInvalidValue;
}

template <typename Run>
int measure_cuda(float *elapsed, int iterations, const char *name, char *message,
                 size_t message_size, Run run) {
    EventPair events;
    cudaError_t status;
    if ((status = cudaEventCreate(&events.start)) != cudaSuccess ||
        (status = cudaEventCreate(&events.stop)) != cudaSuccess ||
        (status = cudaEventRecord(events.start)) != cudaSuccess) {
        return cuda_failure(status, name, message, message_size);
    }
    for (int i = 0; i < iterations; i++) {
        if ((status = run()) != cudaSuccess) {
            return cuda_failure(status, name, message, message_size);
        }
    }
    if ((status = cudaEventRecord(events.stop)) != cudaSuccess ||
        (status = cudaEventSynchronize(events.stop)) != cudaSuccess ||
        (status = cudaEventElapsedTime(elapsed, events.start, events.stop)) != cudaSuccess) {
        return cuda_failure(status, name, message, message_size);
    }
    if (!std::isfinite(*elapsed) || *elapsed <= 0.0f) {
        write_message(message, message_size, "CUDA events reported an invalid elapsed time");
        return static_cast<int>(cudaErrorInvalidValue);
    }
    return 0;
}

} // namespace

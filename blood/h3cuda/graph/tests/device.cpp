#include <cassert>
#include <cuda_runtime.h>

static int current, calls, queries, last_request;
struct cudaFuncAttributes {
    size_t sharedSizeBytes;
};
static cudaError_t result;
enum {
    cudaFuncAttributeMaxDynamicSharedMemorySize,
    cudaDevAttrComputeCapabilityMajor,
    cudaDevAttrMultiProcessorCount
};

cudaError_t cudaGetDevice(int *p) {
    *p = current;
    return current < 0 ? cudaErrorInvalidDevice : cudaSuccess;
}
cudaError_t cudaFuncSetAttribute(int kernel, int attribute, int bytes) {
    assert(attribute == cudaFuncAttributeMaxDynamicSharedMemorySize);
    assert((kernel == 7 && bytes == 65536) || kernel == 8);
    last_request = bytes;
    ++calls;
    return result;
}
cudaError_t cudaDeviceGetAttribute(int *, int, int);

cudaError_t cudaFuncGetAttributes(cudaFuncAttributes *attributes, int kernel) {
    assert(kernel == 8);
    ++queries;
    attributes->sharedSizeBytes = current == 0 ? 2048 : 512;
    return result;
}

#include "device.cuh"

int main() {
    Mmh3SharedMemory state{};
    auto configure = [&]() { return mmh3_configure_shared_memory(state, 7, 65536); };
    current = -1;
    assert(configure() == cudaErrorInvalidDevice && calls == 0);
    current = MMH3_MAX_DEVICES - 1;
    assert(configure() == cudaSuccess && configure() == cudaSuccess && calls == 1);
    current = MMH3_MAX_DEVICES;
    assert(configure() == cudaSuccess && calls == 2);
    result = cudaErrorLaunchFailure;
    assert(configure() == cudaErrorLaunchFailure && calls == 3);
    current = MMH3_MAX_DEVICES - 1;
    assert(configure() == cudaSuccess && calls == 3);

    Mmh3SharedMemoryLimit limit;
    auto route = [&](int bytes) { return mmh3_raise_shared_memory(limit, 8, bytes); };
    constexpr int weights = 2400 * 4 * (sizeof(float) + 1);
    current = 0;
    result = cudaSuccess;
    assert(route(48 * 1024 - 2048) == cudaSuccess && calls == 3);
    assert(route(weights) == cudaSuccess && calls == 4 && last_request == weights);
    assert(route(weights - 1) == cudaSuccess && calls == 4 && queries == 1);
    result = cudaErrorLaunchFailure;
    assert(route(weights + 1) == result && calls == 5);
    result = cudaSuccess;
    assert(route(weights + 1) == cudaSuccess && calls == 6);
    current = 1;
    result = cudaErrorLaunchFailure;
    assert(route(weights) == result && calls == 6);
    result = cudaSuccess;
    assert(route(weights) == cudaSuccess && calls == 6 && queries == 3);
    current = MMH3_MAX_DEVICES;
    assert(route(65536) == cudaSuccess && calls == 7);
    assert(route(65535) == cudaSuccess && calls == 7);
}

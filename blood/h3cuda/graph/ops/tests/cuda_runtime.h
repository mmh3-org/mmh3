#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#define __device__
#define __global__
#define __shared__
using std::max;
using std::min;
struct uint4 {
    unsigned x, y, z, w;
};
struct uint2 {
    unsigned x, y;
};
inline uint2 make_uint2(unsigned x, unsigned y) { return {x, y}; }
inline unsigned __popc(unsigned x) { return __builtin_popcount(x); }
struct float2 {
    float x, y;
};
inline float2 make_float2(float x, float y) { return {x, y}; }
struct Index {
    unsigned x;
};
inline Index threadIdx, blockIdx, blockDim;
inline float rsqrtf(float x) { return 1 / sqrtf(x); }
inline float __uint_as_float(unsigned x) {
    float y;
    memcpy(&y, &x, 4);
    return y;
}
inline unsigned __float_as_uint(float x) {
    unsigned y;
    memcpy(&y, &x, 4);
    return y;
}
inline void __syncthreads() { std::abort(); }
inline void __syncwarp() { std::abort(); }
template <class T> T __shfl_xor_sync(unsigned, T, unsigned) { std::abort(); }
inline unsigned __shfl_up_sync(unsigned, unsigned, unsigned) { std::abort(); }
inline unsigned atomicAdd(unsigned *, unsigned) { std::abort(); }
using cudaStream_t = void *;
enum cudaError_t {
    cudaSuccess,
    cudaErrorInvalidValue,
    cudaErrorLaunchFailure,
    cudaErrorInvalidDevice
};
cudaError_t cudaLaunchKernel(const void *, unsigned, unsigned, void **, size_t, cudaStream_t);

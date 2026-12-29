#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

namespace {
using uchar = unsigned char;
using ushort = unsigned short;
using uint = unsigned int;
using i8 = signed char;

struct Arguments {
    void *buffers[11];
    uint words[11];
    uint count;
};

template <class T> __device__ T clamp(T x, T lo, T hi) { return min(max(x, lo), hi); }

__device__ float2 operator*(float2 a, float b) { return make_float2(a.x * b, a.y * b); }
__device__ float2 operator+(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }

template <class T> __device__ T simd_shuffle_xor(T x, uint mask) {
    return __shfl_xor_sync(0xffffffffu, x, mask);
}

template <class T> __device__ T simd_sum(T x) {
    for (int d = 16; d; d >>= 1)
        x += simd_shuffle_xor(x, d);
    return x;
}

__device__ float simd_max(float x) {
    for (int d = 16; d; d >>= 1)
        x = fmaxf(x, simd_shuffle_xor(x, d));
    return x;
}

__device__ uint simd_prefix_exclusive_sum(uint x) {
    uint sum = x;
    for (uint d = 1; d < 32; d <<= 1) {
        uint prev = __shfl_up_sync(0xffffffffu, sum, d);
        if (threadIdx.x % 32 >= d)
            sum += prev;
    }
    return sum - x;
}

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {

constexpr int ROW_THREADS = 256;
constexpr int HEAD_DIM = 128;

// RMSNorm of one head of 128 values from `source` with its weight, then the split-half rotary
// embedding of the first 2 × pairs dimensions when angles are given. One warp works on the head,
// which it leaves in FP32 in `values`.
//
// NOTE: the _rn intrinsics spell out the multiply-adds that the compiler forms from the plain
// expressions, so that every kernel normalizing heads rounds the same way.
__device__ __forceinline__ void normalize_rotate_head(const __nv_bfloat16 *source, float *values,
                                                      const __nv_bfloat16 *__restrict__ weight,
                                                      const float *__restrict__ token_angles,
                                                      int pairs, float epsilon) {
    const int lane = threadIdx.x % 32;
    float squares = 0.0f;
    for (int index = lane; index < HEAD_DIM; index += 32) {
        const float value = __bfloat162float(source[index]);
        values[index] = value;
        squares = __fmaf_rn(value, value, squares);
    }
    for (int offset = 16; offset > 0; offset /= 2) {
        squares += __shfl_xor_sync(0xffffffff, squares, offset);
    }
    const float inverse = rsqrtf(__fmaf_rn(squares, 1.0f / HEAD_DIM, epsilon));
    for (int index = lane; index < HEAD_DIM; index += 32) {
        values[index] =
            __fmul_rn(values[index], __fmul_rn(inverse, __bfloat162float(weight[index])));
    }
    __syncwarp();
    if (token_angles != nullptr) {
        for (int pair = lane; pair < pairs; pair += 32) {
            float sine, cosine;
            sincosf(token_angles[pair], &sine, &cosine);
            const float first = values[pair];
            const float second = values[pair + pairs];
            values[pair] = __fmaf_rn(cosine, first, -__fmul_rn(sine, second));
            values[pair + pairs] = __fmaf_rn(sine, first, __fmul_rn(cosine, second));
        }
        __syncwarp();
    }
}

} // namespace

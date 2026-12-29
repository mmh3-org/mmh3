#ifdef __CUDACC__
#include "../launch.h"
#include "tensor_core.cuh"
#endif
#include "quantized_workspace.cuh"

#include <climits>
#include <cmath>
#include <cstddef>

bool supports_int8_fp8(int gpu) {
    if constexpr (MMH3_FP8_SM < 89)
        return false;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, gpu) != cudaSuccess || prop.major != MMH3_FP8_SM / 10)
        return false;
#ifdef MMH3_EXACT_SM
    return prop.minor == MMH3_FP8_SM % 10;
#else
    return prop.minor >= MMH3_FP8_SM % 10;
#endif
}

cudaError_t launch_int8_fp8(bool supported, void *const *b, const size_t *sizes, size_t n,
                            const uint32_t *p, size_t words, uint64_t count, unsigned group,
                            bool groups, cudaStream_t stream) {
    if constexpr (MMH3_FP8_SM < 89) {
        return cudaErrorNotSupported;
    } else {
        if (!supported)
            return cudaErrorNotSupported;
        if (!b || !sizes || n != 3 || !p || words != 3 || !groups || group != 256)
            return cudaErrorInvalidValue;
        for (size_t i = 0; i < n; ++i)
            if (!b[i] || reinterpret_cast<uintptr_t>(b[i]) % 16)
                return cudaErrorInvalidValue;
        if (b[0] == b[1] || b[0] == b[2] || b[1] == b[2])
            return cudaErrorInvalidValue;

        const uint32_t rows = p[0], heads = p[1], windows = p[2];
        if (!rows || rows > INT_MAX || !heads || heads > 65535 || !windows || rows % windows)
            return cudaErrorInvalidValue;
        const int64_t tokens = rows / windows;
        const int64_t blocks = (tokens + 63) / 64, padded = blocks * 64;
        // The native tile loader stores offsets within a transposed V head in signed ints.
        if (tokens > INT_MAX - 63 || 127 * padded + 48 > INT_MAX || heads * blocks > INT_MAX ||
            count != uint64_t(windows) * heads * blocks)
            return cudaErrorInvalidValue;
        const int64_t width = heads * 128, stride = 3 * width;
        const size_t elements = tokens * width;
        Mmh3QuantizedWorkspace workspace{};
        if (sizes[0] != rows * stride * sizeof(__nv_bfloat16) ||
            sizes[1] != rows * width * sizeof(__nv_bfloat16) ||
            !quantized_workspace(b[2], sizes[2], tokens, heads, blocks, workspace))
            return cudaErrorInvalidValue;

        const Mmh3AttentionLayout layout{
            {stride, stride, stride, width}, {128, 128, 128, 128}, {}, 0, 0};
        for (size_t i = 0; i < windows; ++i) {
            auto *base = static_cast<__nv_bfloat16 *>(b[0]) + i * 3 * elements;
            auto *out = static_cast<__nv_bfloat16 *>(b[1]) + i * elements;
            const int err = mmh3_attention_quantized(
                base, base + width, base + 2 * width, out, tokens, heads, &layout,
                1.0f / std::sqrt(128.0f), nullptr, &workspace, 0, stream);
            if (err)
                return static_cast<cudaError_t>(err);
        }
        return cudaSuccess;
    }
}

#ifdef __CUDACC__
#include "../launch.h"
#include "tensor_core.cuh"
#endif

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

extern "C" int mmh3_qk_norm_rope(__nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bfloat16 *,
                                 const float *, int, int, int, int, float, cudaStream_t);
extern "C" int mmh3_attention(int, int, const void *, const void *, const void *, void *, int, int,
                              int, const Mmh3AttentionLayout *, float, cudaStream_t);

cudaError_t launch_bf16(const char *name, void *const *b, const size_t *sizes, size_t n,
                        const uint32_t *p, size_t words, uint64_t count, unsigned group,
                        bool groups, cudaStream_t stream) {
    if (!name || !b || !sizes || !p || !groups || group != 256)
        return cudaErrorInvalidValue;
    const bool norm = !std::strcmp(name, "mpp_qk_norm_rope_bf16");
    if (!norm && std::strcmp(name, "mpp_attention_bf16_128"))
        return cudaErrorNotSupported;
    if (words != (norm ? 4u : 3u))
        return cudaErrorInvalidValue;
    // The token refiner normalises the heads without rotary embeddings.
    if (n != (norm ? (p[2] ? 4u : 3u) : 2u))
        return cudaErrorInvalidValue;
    for (size_t i = 0; i < n; ++i)
        if (!b[i] || (i && b[i] == b[0]))
            return cudaErrorInvalidValue;

    const uint32_t rows = p[0], heads = p[1];
    if (!rows || rows > INT_MAX || !heads || heads > 65535)
        return cudaErrorInvalidValue;
    const int64_t width = heads * 128;
    const int64_t stride = 3 * width;
    auto *qkv = static_cast<__nv_bfloat16 *>(b[0]);
    if (sizes[0] != rows * stride * sizeof(*qkv))
        return cudaErrorInvalidValue;
    if (norm) {
        const uint32_t pairs = p[2];
        float epsilon;
        std::memcpy(&epsilon, p + 3, sizeof(epsilon));
        // Each of the eight warps normalises one Q or K head.
        if (pairs > 64 || !std::isfinite(epsilon) || epsilon <= 0 ||
            sizes[1] != 128 * sizeof(*qkv) || sizes[2] != sizes[1] ||
            (pairs && sizes[3] != size_t(rows) * pairs * sizeof(float)) ||
            count != (uint64_t(rows) * heads + 3) / 4 || count > INT_MAX)
            return cudaErrorInvalidValue;
        return static_cast<cudaError_t>(mmh3_qk_norm_rope(
            qkv, static_cast<const __nv_bfloat16 *>(b[1]), static_cast<const __nv_bfloat16 *>(b[2]),
            pairs ? static_cast<const float *>(b[3]) : nullptr, pairs, rows, heads, heads, epsilon,
            stream));
    }

    const uint32_t windows = p[2];
    if (!windows || windows > 65535 || rows % windows || sizes[1] != rows * width * sizeof(*qkv))
        return cudaErrorInvalidValue;
    const int64_t tokens = rows / windows;
    if (tokens > INT_MAX - 127 || count != uint64_t(windows) * heads * ((tokens + 127) / 128))
        return cudaErrorInvalidValue;
    const Mmh3AttentionLayout layout = {
        {stride, stride, stride, width},
        {128, 128, 128, 128},
        {tokens * stride, tokens * stride, tokens * stride, tokens * width},
        1,
        0};
    return static_cast<cudaError_t>(mmh3_attention(0, 128, qkv, qkv + width, qkv + 2 * width, b[1],
                                                   tokens, heads, windows, &layout,
                                                   1.0f / std::sqrt(128.0f), stream));
}

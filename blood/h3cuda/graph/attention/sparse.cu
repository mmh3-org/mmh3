#ifdef __CUDACC__
#include "../launch.h"
#include "tensor_core.cuh"
#endif
#include "quantized_workspace.cuh"

#include <cmath>
#include <cstddef>
#include <cstring>

extern "C" int mmh3_sparse_attention(const void *, const void *, const void *, void *, int, int,
                                     const Mmh3AttentionLayout *, float, float, int, int, int, int,
                                     const Mmh3SparseWorkspace *, const Mmh3QuantizedWorkspace *,
                                     int, cudaStream_t);
extern "C" int mmh3_vsa_attention(const void *, const void *, const void *, const void *, int64_t,
                                  void *, int, int, const Mmh3AttentionLayout *, float, int, int,
                                  int, const Mmh3VsaWorkspace *, const Mmh3QuantizedWorkspace *,
                                  int, cudaStream_t);

#if MMH3_FP8_SM < 89
// Both native objects reference their quantised branches even with null scratch.
extern "C" int mmh3_attention_quantized(const void *, const void *, const void *, void *, int, int,
                                        const Mmh3AttentionLayout *, float,
                                        const Mmh3SparseWorkspace *, const Mmh3QuantizedWorkspace *,
                                        int, cudaStream_t) {
    return cudaErrorNotSupported;
}
extern "C" int mmh3_vsa_attention_quantized(const void *, const void *, int64_t, void *, int, int,
                                            const Mmh3AttentionLayout *, float, int,
                                            const Mmh3VsaWorkspace *,
                                            const Mmh3QuantizedWorkspace *, int, cudaStream_t) {
    return cudaErrorNotSupported;
}
#else
extern "C" int mmh3_attention_inputs(__nv_bfloat16 *, const __nv_bfloat16 *, const __nv_bfloat16 *,
                                     const float *, int, int, int, float,
                                     const Mmh3SparseWorkspace *, const Mmh3QuantizedWorkspace *,
                                     const int32_t *, const int32_t *, int, const float *,
                                     cudaStream_t);
#endif

cudaError_t launch_sparse(bool supported, const char *name, void *const *b, const size_t *sizes,
                          size_t n, const uint32_t *p, size_t words, uint64_t count, unsigned group,
                          bool groups, cudaStream_t stream) {
    if (!name || !b || !sizes || !p || !groups || group != 256)
        return cudaErrorInvalidValue;
    const bool sol8 = !std::strcmp(name, "mpp_sol_int8_fp8_128");
    const bool vsa8 = !std::strcmp(name, "mpp_vsa_int8_fp8_128");
    const bool sol = sol8 || !std::strcmp(name, "mpp_sol_bf16_128");
    if ((!sol && !vsa8 && std::strcmp(name, "mpp_vsa_bf16_128")) ||
        ((sol8 || vsa8) && (!supported || MMH3_FP8_SM < 89)))
        return cudaErrorNotSupported;
    if (words != (sol ? 9u : vsa8 ? 8u : 6u))
        return cudaErrorInvalidValue;
    const uint32_t pairs = vsa8 ? p[6] : 0;
    const size_t required = sol ? 11 + sol8 : vsa8 ? 13 + (pairs != 0) : 10;
    const bool gated = !sol && n == required + 1;
    if (n != required && !gated)
        return cudaErrorInvalidValue;
    for (size_t i = 0; i < n; ++i) {
        if (!b[i] || ((sol8 || vsa8) && reinterpret_cast<uintptr_t>(b[i]) % 16))
            return cudaErrorInvalidValue;
        for (size_t j = 0; j < i; ++j)
            if (b[i] == b[j])
                return cudaErrorInvalidValue;
    }

    const uint32_t rows = p[0], heads = p[1], windows = p[2], tiles = p[3];
    if (!rows || !heads || heads > 65535 || !windows || windows > 65535 || rows % windows ||
        !tiles || tiles > 4096 || rows > UINT32_MAX / (3 * 128) / heads)
        return cudaErrorInvalidValue;
    const size_t tokens = rows / windows, entries = size_t(heads) * tiles;
    const int64_t width = heads * 128, stride = width * 3;
    const size_t output = size_t(rows) * width * sizeof(__nv_bfloat16);
    if (tokens < tiles || tokens > tiles * 64 || count != entries * windows ||
        sizes[0] != output * 3 || sizes[1] != output)
        return cudaErrorInvalidValue;

    float tau = 0;
    if (sol) {
        std::memcpy(&tau, p + 4, sizeof(tau));
        if (!std::isfinite(tau) || tiles != (tokens + 63) / 64 || p[5] > p[6] || p[6] > tiles ||
            p[7] > p[8] || p[8] > tiles || sizes[5] != heads * 128 * sizeof(float) ||
            sizes[6] != sizes[5] || sizes[7] != heads * tokens * sizeof(float))
            return cudaErrorInvalidValue;
    } else if (p[4] >= tiles || !p[5] || p[5] > tiles - p[4] ||
               sizes[2] != tiles * sizeof(int32_t) || sizes[3] != sizes[2] ||
               (gated && sizes[required] != output)) {
        return cudaErrorInvalidValue;
    }

    Mmh3QuantizedWorkspace workspace{};
    const int index = sol ? 11 : 10;
    if ((sol8 || vsa8) &&
        !quantized_workspace(b[index], sizes[index], tokens, heads, tiles, workspace))
        return cudaErrorInvalidValue;
    float epsilon = 0;
    if (vsa8) {
        std::memcpy(&epsilon, p + 7, sizeof(epsilon));
        if (pairs > 64 || !std::isfinite(epsilon) || epsilon <= 0 ||
            sizes[11] != 128 * sizeof(__nv_bfloat16) || sizes[12] != sizes[11] ||
            (pairs && sizes[13] != size_t(rows) * pairs * sizeof(float)))
            return cudaErrorInvalidValue;
    }

    const int pool = sol ? 2 : 4, route = sol ? 8 : 7;
    if (sizes[pool] != entries * 128 * sizeof(float) || sizes[pool + 1] != sizes[pool] ||
        sizes[pool + 2] != sizes[pool] || sizes[route] != entries * tiles * sizeof(uint16_t) ||
        sizes[route + 1] != entries * sizeof(int32_t) ||
        sizes[route + 2] != entries * 130 * sizeof(float))
        return cudaErrorInvalidValue;

    const Mmh3AttentionLayout layout = {
        {stride, stride, stride, width}, {128, 128, 128, 128}, {}, 1, 0};
    const float scale = 1.0f / std::sqrt(128.0f);
    auto floats = [&](int i) { return static_cast<float *>(b[i]); };
    auto *routes = static_cast<uint16_t *>(b[route]);
    auto *counts = static_cast<int32_t *>(b[route + 1]);
    auto *tails = floats(route + 2);
    for (uint32_t i = 0; i < windows; ++i) {
        const size_t offset = i * tokens * width;
        auto *q = static_cast<__nv_bfloat16 *>(b[0]) + 3 * offset;
        auto *out = static_cast<__nv_bfloat16 *>(b[1]) + offset;
        int err;
        if (sol) {
            const Mmh3SparseWorkspace scratch = {
                floats(2), floats(3), floats(4), floats(5),       floats(6),          floats(7),
                routes,    counts,    tails,     tails + entries, tails + 2 * entries};
            err = mmh3_sparse_attention(q, q + width, q + 2 * width, out, tokens, heads, &layout,
                                        scale, tau, p[5], p[6], p[7], p[8], &scratch,
                                        sol8 ? &workspace : nullptr, 0, stream);
        } else {
            const Mmh3VsaWorkspace scratch = {static_cast<const int32_t *>(b[2]),
                                              static_cast<const int32_t *>(b[3]),
                                              floats(4),
                                              floats(5),
                                              floats(6),
                                              routes,
                                              counts,
                                              tails};
#if MMH3_FP8_SM >= 89
            if (vsa8) {
                Mmh3SparseWorkspace pools{};
                pools.centroids = scratch.pooled_query;
                pools.block_keys = scratch.pooled_key;
                pools.value_sums = scratch.pooled_value;
                const float *angles = pairs ? floats(13) + i * tokens * pairs : nullptr;
                err = mmh3_attention_inputs(
                    q, static_cast<__nv_bfloat16 *>(b[11]), static_cast<__nv_bfloat16 *>(b[12]),
                    angles, pairs, tokens, heads, epsilon, &pools, &workspace, scratch.tile_starts,
                    scratch.tile_lengths, tiles, nullptr, stream);
                if (err)
                    return static_cast<cudaError_t>(err);
            }
#endif
            auto *gate = gated ? static_cast<__nv_bfloat16 *>(b[required]) + offset : nullptr;
            err = mmh3_vsa_attention(q, q + width, q + 2 * width, gate, width, out, tokens, heads,
                                     &layout, scale, tiles, p[4], p[5], &scratch,
                                     vsa8 ? &workspace : nullptr, vsa8 ? 1 : 0, stream);
        }
        if (err)
            return static_cast<cudaError_t>(err);
    }
    return cudaSuccess;
}

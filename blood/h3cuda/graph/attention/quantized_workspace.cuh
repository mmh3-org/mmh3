#pragma once

#include "attention_workspace.cuh"
#include <cstddef>

inline bool quantized_workspace(void *data, size_t bytes, size_t tokens, size_t heads,
                                size_t blocks, Mmh3QuantizedWorkspace &workspace) {
    const size_t elements = tokens * heads * 128, scales = blocks * heads;
    const size_t values = scales * 64 * 128;
    if (bytes != 2 * elements + values + sizeof(float) * (3 * scales + heads))
        return false;
    auto *q = static_cast<uint8_t *>(data);
    auto *k = q + elements;
    auto *v = k + elements;
    auto *qs = reinterpret_cast<float *>(v + values);
    auto *ks = qs + scales;
    auto *vs = ks + scales;
    workspace = {q, k, v, qs, ks, vs, vs + heads};
    return true;
}

#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {
struct Attention {
    const half *q, *k, *v;
    float *out;
    const int *q8, *k8;
    const float *scales;
    const uint32_t *starts, *lengths;
    const uint16_t *routes;
    const uint32_t *counts;
    const float *tails, *mean, *gate;
    unsigned heads, kv_heads, rows, keys, tiles;
    size_t scale_base;
    float scale;
    bool causal, sol, gated;
};

__device__ float warp_sum(float x) {
#pragma unroll
    for (int delta = 16; delta; delta /= 2)
        x += __shfl_xor_sync(0xffffffffu, x, delta);
    return x;
}

__device__ int dot4(int a, int b) {
#if __CUDA_ARCH__ >= 610
    return __dp4a(a, b, 0);
#else
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        sum += int(int8_t(a >> (8 * i))) * int(int8_t(b >> (8 * i)));
    return sum;
#endif
}

// Eight neighbouring queries share the K/V cache lines. Each warp owns a row,
// so short tiles can retire whole warps without a block barrier.
template <int D, bool Quant, bool Sparse> __global__ void attention_rows(Attention a) {
    constexpr int parts = D / 32;
    const unsigned lane = threadIdx.x % 32;
    const unsigned local = blockIdx.y * 8 + threadIdx.x / 32;
    const size_t g = blockIdx.x;
    size_t query, first_key = 0;
    unsigned head, limit = 0;
    if constexpr (Sparse) {
        const unsigned tile = g % a.tiles;
        if (local >= a.lengths[tile])
            return;
        head = g / a.tiles;
        query = (size_t(a.starts[tile]) + local) * a.heads + head;
    } else {
        const unsigned blocks = 1 + (a.rows - 1) / 64;
        const unsigned row = (g % blocks) * 64 + local;
        if (row >= a.rows)
            return;
        head = g / blocks % a.heads;
        const size_t window = g / blocks / a.heads;
        query = (window * a.rows + row) * a.heads + head;
        first_key = window * a.keys * a.kv_heads + head / (a.heads / a.kv_heads);
        limit = a.causal && row < a.keys ? row + 1 : a.keys;
    }

    float q[parts], out[parts] = {};
    int packed = 0;
    float qscale = 0, offset = 0;
    if constexpr (Quant) {
        packed = a.q8[query * (D / 4) + lane];
        qscale = a.scales[query];
    }
    if (!Quant || a.sol) {
#pragma unroll
        for (int i = 0; i < parts; ++i) {
            const unsigned d = i * 32 + lane;
            q[i] = __half2float(a.q[query * D + d]);
            if (a.sol)
                offset += q[i] * a.mean[head * D + d];
        }
        if (a.sol)
            offset = warp_sum(offset) * a.scale;
    }

    float reference = -INFINITY, total = 0;
    const unsigned entries = Sparse ? a.counts[g] : 1;
    for (unsigned entry = 0; entry < entries; ++entry) {
        if constexpr (Sparse) {
            const unsigned tile = a.routes[g * a.tiles + entry];
            first_key = size_t(a.starts[tile]) * a.heads + head;
            limit = a.lengths[tile];
        }
        for (size_t base = 0; base < limit; base += 4) {
            float scores[4], maximum = reference;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                scores[j] = -INFINITY;
                if (base + j >= limit)
                    continue;
                const size_t key = first_key + (base + j) * a.kv_heads;
                float score = 0;
                if constexpr (Quant) {
                    score = warp_sum(float(dot4(packed, a.k8[key * (D / 4) + lane]))) *
                            (qscale * a.scales[a.scale_base + key]);
                } else {
#pragma unroll
                    for (int i = 0; i < parts; ++i)
                        score += q[i] * __half2float(a.k[key * D + i * 32 + lane]);
                    score = warp_sum(score);
                }
                scores[j] = score * a.scale - offset;
                maximum = fmaxf(maximum, scores[j]);
            }
            const float correction = exp2f(reference - maximum);
            reference = maximum;
            total *= correction;
#pragma unroll
            for (int i = 0; i < parts; ++i)
                out[i] *= correction;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (base + j >= limit)
                    continue;
                const size_t key = first_key + (base + j) * a.kv_heads;
                const float weight = exp2f(scores[j] - maximum);
                total += weight;
#pragma unroll
                for (int i = 0; i < parts; ++i)
                    out[i] += weight * __half2float(a.v[key * D + i * 32 + lane]);
            }
        }
    }

    const size_t tail = g * (D + 2);
    if (a.sol) {
        const float pooled = a.tails[tail + D];
        const float merged = fmaxf(reference, pooled);
        const float left = exp2f(reference - merged), right = exp2f(pooled - merged);
        total = total * left + a.tails[tail + D + 1] * right;
#pragma unroll
        for (int i = 0; i < parts; ++i)
            out[i] = out[i] * left + a.tails[tail + i * 32 + lane] * right;
    }
    const float inverse = 1.f / total;
#pragma unroll
    for (int i = 0; i < parts; ++i) {
        const unsigned d = i * 32 + lane;
        const size_t index = query * D + d;
        float value = out[i] * inverse;
        if (a.gated)
            value += a.gate[index] * a.tails[tail + d];
        a.out[index] = value;
    }
}
} // namespace

cudaError_t launch_attention(const char *name, void *const *b, size_t n, const uint32_t *p,
                             size_t np, uint64_t count, unsigned group, bool groups,
                             cudaStream_t stream) {
    if (!name)
        return cudaErrorInvalidValue;
    const bool sparse8 = !std::strcmp(name, "mpp_sparse_attention_int8_128");
    const bool sparse = sparse8 || !std::strcmp(name, "mpp_sparse_attention_128");
    const bool quant = sparse8 || !std::strcmp(name, "mpp_attention_int8_128");
    const bool unmasked64 = !std::strcmp(name, "mpp_attention_unmasked_64");
    const bool unmasked = unmasked64 || !std::strcmp(name, "mpp_attention_unmasked_128");
    const unsigned dim = (unmasked64 || !std::strcmp(name, "mpp_attention_64")) ? 64
                         : !std::strcmp(name, "mpp_attention_96")               ? 96
                                                                                : 128;
    if (dim == 128 && !sparse && !quant && !unmasked && std::strcmp(name, "mpp_attention_128"))
        return cudaErrorNotSupported;
    const size_t buffers = sparse ? 11 : 4;
    if (!groups || group != 128 || !count || count > 0x7fffffff || !p || !b ||
        np != (sparse ? 5u : 6u) + quant || n != buffers + 3 * quant || !p[0] || !p[1])
        return cudaErrorInvalidValue;
    for (size_t i = 0; i < n; ++i)
        if (!b[i])
            return cudaErrorInvalidValue;

    Attention a{};
    a.q = static_cast<const half *>(b[0]);
    a.k = static_cast<const half *>(b[1]);
    a.v = static_cast<const half *>(b[2]);
    a.out = static_cast<float *>(b[3]);
    a.heads = p[1];
    if (quant) {
        a.q8 = static_cast<const int *>(b[buffers]);
        a.k8 = static_cast<const int *>(b[buffers + 1]);
        a.scales = static_cast<const float *>(b[buffers + 2]);
        a.scale_base = size_t(p[np - 1]) * a.heads;
    }
    const dim3 grid(unsigned(count), 8);
    if (sparse) {
        if (count != uint64_t(p[0]) * p[1] || p[2] > 1 || p[3] > p[2] || (quant && !p[5]))
            return cudaErrorInvalidValue;
        a.tiles = p[0];
        a.kv_heads = a.heads;
        a.sol = p[2] == 0;
        a.gated = p[3] != 0;
        std::memcpy(&a.scale, p + 4, sizeof(float));
        a.starts = static_cast<const uint32_t *>(b[4]);
        a.lengths = static_cast<const uint32_t *>(b[5]);
        a.routes = static_cast<const uint16_t *>(b[6]);
        a.counts = static_cast<const uint32_t *>(b[7]);
        a.tails = static_cast<const float *>(b[8]);
        a.mean = static_cast<const float *>(b[9]);
        a.gate = static_cast<const float *>(b[10]);
        if (quant)
            attention_rows<128, true, true><<<grid, 256, 0, stream>>>(a);
        else
            attention_rows<128, false, true><<<grid, 256, 0, stream>>>(a);
    } else {
        a.keys = p[0];
        a.kv_heads = p[2];
        a.rows = p[5];
        a.causal = !unmasked && p[4];
        a.scale = 1.4426950408889634f / std::sqrt(float(dim));
        if (!a.rows || !a.kv_heads || a.heads % a.kv_heads || p[3] != dim)
            return cudaErrorInvalidValue;
        const uint64_t per_window = uint64_t(a.heads) * (1 + (a.rows - 1) / 64);
        if (count % per_window || (quant && count / per_window * a.rows != p[6]))
            return cudaErrorInvalidValue;
        if (quant)
            attention_rows<128, true, false><<<grid, 256, 0, stream>>>(a);
        else if (dim == 64)
            attention_rows<64, false, false><<<grid, 256, 0, stream>>>(a);
        else if (dim == 96)
            attention_rows<96, false, false><<<grid, 256, 0, stream>>>(a);
        else
            attention_rows<128, false, false><<<grid, 256, 0, stream>>>(a);
    }
    return cudaGetLastError();
}

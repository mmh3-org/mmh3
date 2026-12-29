#include <cassert>
#include <cuda_runtime.h>

using __nv_bfloat16 = uint16_t;
constexpr auto cudaErrorNotSupported = cudaErrorInvalidDevice;
struct Mmh3AttentionLayout {
    int64_t token_stride[4], head_stride[4], batch_stride[4];
    int32_t heads_per_key_value, causal;
};

#include "../attention/sparse.cu"

constexpr int heads = 3, tokens = 65, tiles = 2, windows = 3, rows = windows * tokens;
constexpr int width = heads * 128, entries = heads * tiles, elements = tokens * width;
alignas(16) static uint16_t packed[3 * rows * width], output[rows * width], gate[rows * width];
alignas(16) static float qpool[entries * 128], kpool[entries * 128], vpool[entries * 128];
alignas(16) static float mean[width], variance[width], offsets[heads * tokens],
    tails[entries * 130];
alignas(16) static int32_t starts[] = {64, 0}, lengths[] = {1, 64}, counts[entries];
alignas(16) static uint16_t routes[entries * tiles];
constexpr int count = windows * entries;
static int calls, fail_at;
static bool gated, quantised, prepared, fail_inputs;
alignas(16) static uint16_t query[128], key[128];
alignas(16) static float rope[rows * 48];
alignas(16) static uint8_t scratch[2 * elements + tiles * 64 * width + 4 * (3 * entries + heads)];

static void check_workspace(const Mmh3QuantizedWorkspace *a) {
    assert(a && a->query == scratch && a->key == scratch + elements);
    assert(a->value == scratch + 2 * elements);
    assert(a->query_scales == reinterpret_cast<float *>(a->value + tiles * 64 * width));
    assert(a->key_scales == a->query_scales + entries);
    assert(a->value_scales == a->key_scales + entries);
    assert(a->value_maxima == a->value_scales + heads);
}

extern "C" int mmh3_attention_inputs(uint16_t *qkv, const uint16_t *q, const uint16_t *k,
                                     const float *angles, int pairs, int t, int h, float epsilon,
                                     const Mmh3SparseWorkspace *pool,
                                     const Mmh3QuantizedWorkspace *a, const int32_t *first,
                                     const int32_t *length, int blocks, const float *maxima,
                                     cudaStream_t stream) {
    assert(!prepared && quantised && qkv == packed + calls * elements * 3);
    assert(q == query && k == key && t == tokens && h == heads && epsilon == 1e-5f);
    assert(pairs == (gated ? 48 : 0) &&
           angles == (gated ? rope + calls * tokens * pairs : nullptr));
    assert(pool->centroids == qpool && pool->block_keys == kpool && pool->value_sums == vpool);
    assert(first == starts && length == lengths && blocks == tiles && !maxima && stream == &calls);
    check_workspace(a);
    if (fail_inputs)
        return cudaErrorLaunchFailure;
    prepared = true;
    return cudaSuccess;
}

static int check(const void *q, const void *k, const void *v, void *out, int t, int h,
                 const Mmh3AttentionLayout *layout, float scale,
                 const Mmh3QuantizedWorkspace *quant, int ready, cudaStream_t stream) {
    auto *base = packed + calls * elements * 3;
    assert(q == base && k == base + width && v == base + width * 2);
    assert(out == output + calls * elements && t == tokens && h == heads);
    assert(scale == 1.0f / std::sqrt(128.0f) && stream == &calls);
    assert(ready == int(prepared) && bool(quant) == quantised);
    if (quantised)
        check_workspace(quant);
    prepared = false;
    assert(!layout->causal && layout->heads_per_key_value == 1);
    for (int i = 0; i < 4; ++i) {
        assert(layout->token_stride[i] == (i == 3 ? width : 3 * width));
        assert(layout->head_stride[i] == 128 && !layout->batch_stride[i]);
    }
    return ++calls == fail_at ? cudaErrorLaunchFailure : cudaSuccess;
}

extern "C" int mmh3_sparse_attention(const void *q, const void *k, const void *v, void *out, int t,
                                     int h, const Mmh3AttentionLayout *layout, float scale,
                                     float tau, int ks, int ke, int qs, int qe,
                                     const Mmh3SparseWorkspace *w, const Mmh3QuantizedWorkspace *a,
                                     int ready, cudaStream_t stream) {
    assert(!ready);
    assert(tau == 1.3f && ks == 0 && ke == 1 && qs == 1 && qe == 2);
    assert(w->centroids == qpool && w->block_keys == kpool && w->value_sums == vpool);
    assert(w->key_mean == mean && w->key_variance == variance && w->row_offsets == offsets);
    assert(w->routes == routes && w->route_counts == counts && w->tail_max == tails);
    assert(w->tail_sum == tails + entries && w->tail_values == tails + 2 * entries);
    return check(q, k, v, out, t, h, layout, scale, a, ready, stream);
}

extern "C" int mmh3_vsa_attention(const void *q, const void *k, const void *v, const void *g,
                                  int64_t stride, void *out, int t, int h,
                                  const Mmh3AttentionLayout *layout, float scale, int blocks,
                                  int prefix, int kept, const Mmh3VsaWorkspace *w,
                                  const Mmh3QuantizedWorkspace *a, int ready, cudaStream_t stream) {
    assert(ready == int(quantised));
    assert(g == (gated ? gate + calls * elements : nullptr) && stride == width);
    assert(blocks == tiles && prefix == 1 && kept == 1);
    assert(w->tile_starts == starts && w->tile_lengths == lengths);
    assert(w->pooled_query == qpool && w->pooled_key == kpool && w->pooled_value == vpool);
    assert(w->routes == routes && w->route_counts == counts && w->coarse == tails);
    return check(q, k, v, out, t, h, layout, scale, a, ready, stream);
}

template <typename... Buffers>
static void test(const char *name, uint32_t *p, size_t words, Buffers &...buffers) {
    void *b[] = {buffers...};
    size_t sizes[] = {sizeof(buffers)...};
    constexpr size_t n = sizeof...(buffers);
    bool supported = true;
    auto run = [&](size_t num, size_t len, int total = count, unsigned group = 256,
                   bool groups = true) {
        calls = 0;
        return launch_sparse(supported, name, b, sizes, num, p, len, total, group, groups, &calls);
    };
    if (quantised) {
        supported = false;
        assert(run(n, words) == cudaErrorNotSupported && !calls);
        supported = true;
        if (MMH3_FP8_SM < 89) {
            assert(run(n, words) == cudaErrorNotSupported && !calls);
            return;
        }
        if (words == 8) {
            fail_inputs = true;
            assert(run(n, words) == cudaErrorLaunchFailure && !calls);
            fail_inputs = false;
        }
    }
    fail_at = 0;
    assert(run(n, words) == cudaSuccess && calls == windows);
    fail_at = 2;
    assert(run(n, words) == cudaErrorLaunchFailure && calls == 2);
    assert(run(n + 2, words) == cudaErrorInvalidValue && !calls);
    assert(run(n, words - 1) == cudaErrorInvalidValue && !calls);
    assert(run(n, words, count - 1) == cudaErrorInvalidValue && !calls);
    assert(run(n, words, count, 128) == cudaErrorInvalidValue && !calls);
    assert(run(n, words, count, 256, false) == cudaErrorInvalidValue && !calls);
    for (size_t i = 0; i < n; ++i) {
        --sizes[i];
        assert(run(n, words) == cudaErrorInvalidValue && !calls);
        ++sizes[i];
        auto *saved = b[i];
        b[i] = i ? b[0] : nullptr;
        assert(run(n, words) == cudaErrorInvalidValue && !calls);
        b[i] = saved;
    }
    auto reject = [&](int i, uint32_t value) {
        auto saved = p[i];
        p[i] = value;
        assert(run(n, words) == cudaErrorInvalidValue && !calls);
        p[i] = saved;
    };
    reject(0, UINT32_MAX);
    reject(1, 65536);
    reject(2, 0);
    reject(2, 65536);
    reject(2, 2);
    reject(3, 4097);
    if (words == 9) {
        reject(4, __float_as_uint(INFINITY));
        reject(4, __float_as_uint(NAN));
        reject(5, 2);
        reject(6, 3);
        reject(7, 3);
        reject(8, 3);
    } else {
        reject(4, 3);
        reject(5, 0);
        reject(5, 2);
        if (words == 8) {
            reject(6, 65);
            reject(7, 0);
            reject(7, __float_as_uint(NAN));
        }
    }
}

int main() {
    uint32_t sol[] = {rows, heads, windows, tiles, __float_as_uint(1.3f), 0, 1, 1, 2};
    test("mpp_sol_bf16_128", sol, 9, packed, output, qpool, kpool, vpool, mean, variance, offsets,
         routes, counts, tails);
    uint32_t vsa[] = {rows, heads, windows, tiles, 1, 1};
    test("mpp_vsa_bf16_128", vsa, 6, packed, output, starts, lengths, qpool, kpool, vpool, routes,
         counts, tails);
    gated = true;
    test("mpp_vsa_bf16_128", vsa, 6, packed, output, starts, lengths, qpool, kpool, vpool, routes,
         counts, tails, gate);
    quantised = true;
    gated = false;
    test("mpp_sol_int8_fp8_128", sol, 9, packed, output, qpool, kpool, vpool, mean, variance,
         offsets, routes, counts, tails, scratch);
    uint32_t tiled[] = {rows, heads, windows, tiles, 1, 1, 0, __float_as_uint(1e-5f)};
    test("mpp_vsa_int8_fp8_128", tiled, 8, packed, output, starts, lengths, qpool, kpool, vpool,
         routes, counts, tails, scratch, query, key);
    gated = true;
    tiled[6] = 48;
    test("mpp_vsa_int8_fp8_128", tiled, 8, packed, output, starts, lengths, qpool, kpool, vpool,
         routes, counts, tails, scratch, query, key, rope, gate);
}

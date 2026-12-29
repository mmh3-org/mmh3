#include <cassert>
#include <cuda_runtime.h>

using __nv_bfloat16 = uint16_t;
constexpr auto cudaErrorNotSupported = cudaErrorInvalidDevice;
struct Mmh3AttentionLayout {
    int64_t token_stride[4], head_stride[4], batch_stride[4];
    int32_t heads_per_key_value, causal;
};
struct cudaDeviceProp {
    int major, minor;
};
static cudaDeviceProp device{8, 9};
cudaError_t cudaGetDeviceProperties(cudaDeviceProp *prop, int gpu) {
    *prop = device;
    return gpu == 2 ? cudaSuccess : cudaErrorInvalidDevice;
}

#include "../attention/quantized.cu"

constexpr int heads = 3, width = heads * 128, tokens = 65, windows = 3;
constexpr int elements = tokens * width, rows = windows * tokens;
alignas(16) static uint16_t fused[rows * 3 * width], output[rows * width];
alignas(16) static uint8_t scratch[2 * elements + 128 * width + 4 * heads * 7];
static int calls, fail_at;

#if MMH3_FP8_SM
extern "C" int mmh3_attention_quantized(const void *q, const void *k, const void *v, void *out,
                                        int t, int h, const Mmh3AttentionLayout *layout,
                                        float scale, const Mmh3SparseWorkspace *sparse,
                                        const Mmh3QuantizedWorkspace *w, int ready,
                                        cudaStream_t s) {
    auto *base = fused + calls * 3 * elements;
    assert(q == base && k == base + width && v == base + 2 * width);
    assert(out == output + calls * elements && t == tokens && h == heads);
    assert(!sparse && !ready && s == &calls && scale == 1.0f / std::sqrt(128.0f));
    assert(!layout->causal && !layout->heads_per_key_value);
    for (int i = 0; i < 4; ++i) {
        assert(layout->token_stride[i] == (i == 3 ? width : 3 * width));
        assert(layout->head_stride[i] == 128 && !layout->batch_stride[i]);
    }
    assert(w->query == scratch && w->key == scratch + elements);
    assert(w->value == scratch + 2 * elements);
    auto *scales = reinterpret_cast<float *>(scratch + 2 * elements + 128 * width);
    assert(w->query_scales == scales && w->key_scales == scales + 2 * heads);
    assert(w->value_scales == scales + 4 * heads && w->value_maxima == scales + 5 * heads);
    return ++calls == fail_at ? cudaErrorLaunchFailure : cudaSuccess;
}
#endif

int main() {
    void *b[] = {fused, output, scratch};
    size_t sizes[] = {sizeof(fused), sizeof(output), sizeof(scratch)};
    uint32_t p[] = {rows, heads, windows};
    auto run = [&](bool enabled = true, unsigned count = 18, unsigned group = 256,
                   bool grouped = true, size_t n = 3, size_t words = 3) {
        return launch_int8_fp8(enabled, b, sizes, n, p, words, count, group, grouped, &calls);
    };
    assert(run(false) == cudaErrorNotSupported);
    assert(!supports_int8_fp8(1));
    if (!MMH3_FP8_SM) {
        assert(!supports_int8_fp8(2) && run() == cudaErrorNotSupported && !calls);
        return 0;
    }
    device = {MMH3_FP8_SM / 10, MMH3_FP8_SM % 10};
    assert(supports_int8_fp8(2));
    device = {8, 6};
    assert(!supports_int8_fp8(2));
    device = {MMH3_FP8_SM / 10 + 1, 0};
    assert(!supports_int8_fp8(2));
    assert(run() == cudaSuccess && calls == windows);
    calls = 0;
    fail_at = 2;
    assert(run() == cudaErrorLaunchFailure && calls == 2);
    assert(run(true, 17) == cudaErrorInvalidValue);
    assert(run(true, 18, 128) == cudaErrorInvalidValue);
    assert(run(true, 18, 256, false) == cudaErrorInvalidValue);
    assert(run(true, 18, 256, true, 2) == cudaErrorInvalidValue);
    assert(run(true, 18, 256, true, 3, 2) == cudaErrorInvalidValue);
    for (int i = 0; i < 3; ++i) {
        --sizes[i];
        assert(run() == cudaErrorInvalidValue);
        ++sizes[i];
        void *original = b[i];
        b[i] = b[(i + 1) % 3];
        assert(run() == cudaErrorInvalidValue);
        b[i] = nullptr;
        assert(run() == cudaErrorInvalidValue);
        b[i] = original;
    }
    b[2] = scratch + 1;
    assert(run() == cudaErrorInvalidValue);
    b[2] = scratch;
    p[2] = 0;
    assert(run() == cudaErrorInvalidValue);
    p[2] = 2;
    assert(run() == cudaErrorInvalidValue);
    p[2] = p[1] = 1;
    p[0] = (INT_MAX / 127 / 64 + 1) * 64;
    sizes[0] = size_t(p[0]) * 768;
    sizes[1] = size_t(p[0]) * 256;
    sizes[2] = size_t(p[0]) * 384 + 4 * (3 * (p[0] / 64) + 1);
    assert(run(true, p[0] / 64) == cudaErrorInvalidValue && calls == 2);

    p[0] = 64 * 65536;
    p[1] = 32768;
    const size_t values = size_t(p[0]) * p[1] * 128;
    const size_t scales = size_t(p[0] / 64) * p[1];
    sizes[0] = 6 * values;
    sizes[1] = 2 * values;
    sizes[2] = 3 * values + 4 * (3 * scales + p[1]);
    assert(run(true, scales) == cudaErrorInvalidValue && calls == 2);
}

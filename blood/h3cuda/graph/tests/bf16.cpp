#include <cassert>
#include <cstdint>

using __nv_bfloat16 = uint16_t;
using cudaStream_t = void *;
enum cudaError_t { cudaSuccess, cudaErrorInvalidValue, cudaErrorNotSupported, failed };
struct Mmh3AttentionLayout {
    int64_t token_stride[4], head_stride[4], batch_stride[4];
    int32_t heads_per_key_value, causal;
};

#include "../attention/bf16.cu"

constexpr int rows = 387, heads = 3, width = heads * 128, pairs = 48;
static uint16_t fused[rows * 3 * width], q[128], k[128], output[rows * width];
static float rope[rows * pairs];
static int calls;
static cudaError_t result;

extern "C" int mmh3_qk_norm_rope(uint16_t *x, const uint16_t *qw, const uint16_t *kw,
                                 const float *angles, int rotations, int tokens, int h, int kv,
                                 float epsilon, cudaStream_t stream) {
    ++calls;
    assert(x == fused && qw == q && kw == k);
    assert((rotations == pairs && angles == rope) || (!rotations && !angles));
    assert(tokens == rows && h == heads && kv == heads);
    assert(epsilon == 1e-6f && stream == &calls);
    return result;
}

extern "C" int mmh3_attention(int type, int dim, const void *query, const void *key,
                              const void *value, void *out, int tokens, int h, int batch,
                              const Mmh3AttentionLayout *layout, float scale, cudaStream_t stream) {
    ++calls;
    assert(type == 0 && dim == 128 && tokens == 129 && h == heads && batch == 3);
    assert(query == fused && key == fused + width && value == fused + 2 * width && out == output);
    assert(scale == 1.0f / std::sqrt(128.0f) && stream == &calls);
    assert(layout->heads_per_key_value == 1 && !layout->causal);
    for (int i = 0; i < 4; ++i) {
        const int stride = i == 3 ? width : 3 * width;
        assert(layout->token_stride[i] == stride && layout->head_stride[i] == 128);
        assert(layout->batch_stride[i] == stride * 129);
    }
    return result;
}

int main() {
    void *b[] = {fused, q, k, rope};
    size_t sizes[] = {sizeof(fused), sizeof(q), sizeof(k), sizeof(rope)};
    uint32_t p[] = {rows, heads, pairs, 0};
    const float epsilon = 1e-6f;
    std::memcpy(p + 3, &epsilon, sizeof(epsilon));
    auto norm = [&](unsigned count = 291) {
        return launch_bf16("mpp_qk_norm_rope_bf16", b, sizes, 4, p, 4, count, 256, true, &calls);
    };
    assert(norm() == cudaSuccess);
    auto refiner = [&](size_t words = 4) {
        return launch_bf16("mpp_qk_norm_rope_bf16", b, sizes, 3, p, words, 291, 256, true, &calls);
    };
    assert(refiner() == cudaErrorInvalidValue);
    p[2] = 0;
    assert(refiner() == cudaSuccess);
    assert(refiner(2) == cudaErrorInvalidValue);
    assert(norm() == cudaErrorInvalidValue);
    p[2] = pairs;
    result = failed;
    assert(norm() == failed);
    assert(norm(290) == cudaErrorInvalidValue);
    sizes[1] *= 2;
    assert(norm() == cudaErrorInvalidValue);
    sizes[1] = sizeof(q);
    p[2] = 65;
    sizes[3] = rows * 65 * sizeof(float);
    assert(norm() == cudaErrorInvalidValue);

    b[1] = output;
    sizes[1] = sizeof(output);
    p[2] = 3;
    auto attend = [&](unsigned count = 18, unsigned threads = 256, size_t words = 3) {
        return launch_bf16("mpp_attention_bf16_128", b, sizes, 2, p, words, count, threads, true,
                           &calls);
    };
    assert(attend() == failed);
    result = cudaSuccess;
    assert(attend() == cudaSuccess);
    assert(attend(9) == cudaErrorInvalidValue);
    assert(attend(18, 128) == cudaErrorInvalidValue);
    assert(attend(18, 256, 2) == cudaErrorInvalidValue);
    p[2] = 2;
    assert(attend() == cudaErrorInvalidValue);
    p[2] = 3;
    sizes[1] *= 2;
    assert(attend() == cudaErrorInvalidValue);
    sizes[1] = sizeof(output);
    sizes[0]--;
    assert(attend() == cudaErrorInvalidValue);
    assert(calls == 5);
}

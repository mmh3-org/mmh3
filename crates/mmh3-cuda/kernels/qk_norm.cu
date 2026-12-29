#include <cstdint>

#include "qk_norm.cuh"

namespace {

// Per-head RMSNorm of q and k in rows of [q (query_heads × 128) | k (key_heads × 128) | v
// (key_heads × 128)], then the split-half rotary embedding on the first 2 × pairs dimensions when
// angles are given. One warp handles one head of q or k.
__global__ void qk_norm_rope_kernel(__nv_bfloat16 *qkv,
                                    const __nv_bfloat16 *__restrict__ query_weight,
                                    const __nv_bfloat16 *__restrict__ key_weight,
                                    const float *__restrict__ angles, int pairs, int tokens,
                                    int query_heads, int key_heads, float epsilon) {
    __shared__ float values[ROW_THREADS / 32][HEAD_DIM];
    const int warp_in_block = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int heads_per_token = query_heads + key_heads;
    const int64_t item = static_cast<int64_t>(blockIdx.x) * (blockDim.x / 32) + warp_in_block;
    if (item >= static_cast<int64_t>(tokens) * heads_per_token) {
        return;
    }
    const int head = static_cast<int>(item % heads_per_token);
    const int64_t token = item / heads_per_token;
    const bool is_key = head >= query_heads;
    __nv_bfloat16 *vector =
        qkv + token * (query_heads + 2 * key_heads) * HEAD_DIM + head * HEAD_DIM;
    float *shared = values[warp_in_block];
    normalize_rotate_head(vector, shared, is_key ? key_weight : query_weight,
                          angles != nullptr ? angles + token * pairs : nullptr, pairs, epsilon);
    for (int index = lane; index < HEAD_DIM; index += 32) {
        vector[index] = __float2bfloat16_rn(shared[index]);
    }
}

} // namespace

extern "C" int mmh3_qk_norm_rope(__nv_bfloat16 *qkv, const __nv_bfloat16 *query_weight,
                                 const __nv_bfloat16 *key_weight, const float *angles, int pairs,
                                 int tokens, int query_heads, int key_heads, float epsilon,
                                 cudaStream_t stream) {
    const int64_t items = static_cast<int64_t>(tokens) * (query_heads + key_heads);
    const int warps_per_block = ROW_THREADS / 32;
    const unsigned blocks = static_cast<unsigned>((items + warps_per_block - 1) / warps_per_block);
    qk_norm_rope_kernel<<<blocks, ROW_THREADS, 0, stream>>>(
        qkv, query_weight, key_weight, angles, pairs, tokens, query_heads, key_heads, epsilon);
    return static_cast<int>(cudaGetLastError());
}

#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "attention_workspace.cuh"
#include "qk_norm.cuh"

namespace {

constexpr int INPUT_BLOCK = 64;
constexpr int INPUT_THREADS = 2 * HEAD_DIM;
constexpr int INPUT_WARPS = INPUT_THREADS / 32;

__device__ __forceinline__ float warp_max(float value) {
    for (int offset = 16; offset > 0; offset /= 2) {
        value = fmaxf(value, __shfl_xor_sync(0xffffffff, value, offset));
    }
    return value;
}

// qk_norm_rope_kernel for one 64-token block and one head of the fused qkv rows of `heads` heads,
// together with what the attention needs from that block. With tile tables, the blocks are VSA
// tiles of up to 64 tokens instead:
//
// - STATS: Sol-Attn's block statistics, the mean query, the mean key and the summed value, as
// block_stats_kernel in
//   sparse_attention.cu computes them.
// - QUANTIZE: INT8 q and k with their block scales, and the block maximum of |v|, as quantize_qk
// and value_max in
//   quantized_attention.cu compute them. With `value_head_maxima`, the per-head maxima of |v|,
//   FP8 V and its scales instead of the block maxima, as value_scales and quantize_value compute
//   them.
//
// Normalized q goes back to qkv in BF16 when the attention or the Sol-Attn row offsets read it, and
// normalized k when the attention reads BF16 keys. q, k and then v take turns in one tile, and the
// rows of each load while the one before is worked on. The register limit fits four CTAs on an SM,
// so that the loads of some overlap the arithmetic of others.
template <bool STATS, bool QUANTIZE>
__global__ void __launch_bounds__(INPUT_THREADS, 4) attention_inputs_kernel(
    __nv_bfloat16 *__restrict__ qkv, const __nv_bfloat16 *__restrict__ query_weight,
    const __nv_bfloat16 *__restrict__ key_weight, const float *__restrict__ angles, int pairs,
    int tokens, int heads, float epsilon, Mmh3SparseWorkspace sparse,
    Mmh3QuantizedWorkspace quantized, const int32_t *__restrict__ tile_starts,
    const int32_t *__restrict__ tile_lengths, const float *__restrict__ value_head_maxima) {
    // A row of 128 BF16 values is 16 chunks of 16 bytes.
    constexpr int CHUNKS_PER_THREAD = INPUT_BLOCK * 16 / INPUT_THREADS;
    __shared__ __align__(16) __nv_bfloat16 tile[INPUT_BLOCK][HEAD_DIM];
    __shared__ float head_values[INPUT_WARPS][HEAD_DIM];
    __shared__ float maxima[2][HEAD_DIM / 32];
    const int block = blockIdx.x;
    const int head = blockIdx.y;
    const int blocks = gridDim.x;
    const int rows = tile_lengths != nullptr ? tile_lengths[block]
                                             : min(INPUT_BLOCK, tokens - block * INPUT_BLOCK);
    const int inner = heads * HEAD_DIM;
    const int64_t row_stride = 3 * static_cast<int64_t>(inner);
    const int64_t first_token =
        tile_starts != nullptr ? tile_starts[block] : static_cast<int64_t>(block) * INPUT_BLOCK;
    __nv_bfloat16 *block_rows = qkv + first_token * row_stride + head * HEAD_DIM;
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const size_t statistic = (static_cast<size_t>(head) * blocks + block) * HEAD_DIM;

    uint4 chunks[CHUNKS_PER_THREAD];
    auto load = [&](int part) {
        #pragma unroll
        for (int index = 0; index < CHUNKS_PER_THREAD; index++) {
            const int chunk = threadIdx.x + index * INPUT_THREADS;
            if (chunk / 16 < rows) {
                chunks[index] = *reinterpret_cast<const uint4 *>(
                    block_rows + (chunk / 16) * row_stride + part * inner + (chunk % 16) * 8);
            }
        }
    };
    // With the maxima of |v|, v takes a third turn in the tile and leaves as FP8.
    const bool values = QUANTIZE && value_head_maxima != nullptr;
    const int parts = values ? 3 : 2;
    load(0);
    for (int part = 0; part < parts; part++) {
        #pragma unroll
        for (int index = 0; index < CHUNKS_PER_THREAD; index++) {
            const int chunk = threadIdx.x + index * INPUT_THREADS;
            if (chunk / 16 < rows) {
                *reinterpret_cast<uint4 *>(&tile[chunk / 16][(chunk % 16) * 8]) = chunks[index];
            }
        }
        __syncthreads();
        if (part + 1 < parts) {
            load(part + 1);
        }
        if (part == 2) {
            // Sums as the turn of q takes them from global memory, then FP8 V transposed into 64
            // columns per block as quantize_value and quantize_value_tiles write it, with the scale
            // value_scales takes from the same maximum. Each thread writes one sector: 32 rows of
            // one dimension.
            const int dimension = threadIdx.x % HEAD_DIM;
            const int first_row = threadIdx.x / HEAD_DIM * 32;
            if constexpr (STATS) {
                if (threadIdx.x < HEAD_DIM) {
                    float sum = 0.0f;
                    for (int row = 0; row < rows; row++) {
                        sum += __bfloat162float(tile[row][dimension]);
                    }
                    sparse.value_sums[statistic + dimension] = sum;
                }
            }
            const float scale = fmaxf(value_head_maxima[head] / 448.0f, 1e-30f);
            if (block == 0 && threadIdx.x == 0) {
                quantized.value_scales[head] = scale;
            }
            uint32_t words[8];
            #pragma unroll
            for (int word = 0; word < 8; word++) {
                uint32_t packed = 0;
                #pragma unroll
                for (int byte = 0; byte < 4; byte++) {
                    const int row = first_row + word * 4 + byte;
                    const float element =
                        row < rows ? __bfloat162float(tile[row][dimension]) : 0.0f;
                    packed |= static_cast<uint32_t>(
                                  __nv_cvt_float_to_fp8(element / scale, __NV_SATFINITE, __NV_E4M3))
                              << (8 * byte);
                }
                words[word] = packed;
            }
            uint4 *destination = reinterpret_cast<uint4 *>(
                quantized.value +
                (static_cast<int64_t>(head) * HEAD_DIM + dimension) * blocks * INPUT_BLOCK +
                static_cast<int64_t>(block) * INPUT_BLOCK + first_row);
            destination[0] = make_uint4(words[0], words[1], words[2], words[3]);
            destination[1] = make_uint4(words[4], words[5], words[6], words[7]);
            break;
        }
        for (int row = warp; row < rows; row += INPUT_WARPS) {
            normalize_rotate_head(
                tile[row], head_values[warp], part ? key_weight : query_weight,
                angles != nullptr ? angles + (first_token + row) * pairs : nullptr, pairs, epsilon);
            for (int index = lane; index < HEAD_DIM; index += 32) {
                tile[row][index] = __float2bfloat16_rn(head_values[warp][index]);
            }
            __syncwarp();
        }
        __syncthreads();

        // Sums and maxima over the rows of the block, one thread per dimension, and for v during
        // the turn of q.
        if (threadIdx.x < HEAD_DIM) {
            const int dimension = threadIdx.x;
            float sum = 0.0f, maximum = 0.0f;
            for (int row = 0; row < rows; row++) {
                const float value = __bfloat162float(tile[row][dimension]);
                sum += value;
                maximum = fmaxf(maximum, fabsf(value));
            }
            if constexpr (STATS) {
                (part ? sparse.block_keys : sparse.centroids)[statistic + dimension] = sum / rows;
            }
            maximum = warp_max(maximum);
            if (lane == 0) {
                maxima[0][warp] = maximum;
            }
        } else if (part == 0 && !values) {
            const int dimension = threadIdx.x - HEAD_DIM;
            const __nv_bfloat16 *value = block_rows + 2 * inner + dimension;
            float sum = 0.0f, maximum = 0.0f;
            #pragma unroll 8
            for (int row = 0; row < rows; row++) {
                const float element = __bfloat162float(value[row * row_stride]);
                sum += element;
                maximum = fmaxf(maximum, fabsf(element));
            }
            if constexpr (STATS) {
                sparse.value_sums[statistic + dimension] = sum;
            }
            maximum = warp_max(maximum);
            if (lane == 0) {
                maxima[1][warp - HEAD_DIM / 32] = maximum;
            }
        }

        if constexpr (QUANTIZE) {
            __syncthreads();
            float maximum = maxima[0][0];
            for (int index = 1; index < HEAD_DIM / 32; index++) {
                maximum = fmaxf(maximum, maxima[0][index]);
            }
            const float scale = fmaxf(maximum / 127.0f, 1e-30f);
            if (threadIdx.x == 0) {
                (part ? quantized.key_scales : quantized.query_scales)[head * blocks + block] =
                    scale;
                if (part == 0 && !values) {
                    float value_max = maxima[1][0];
                    for (int index = 1; index < HEAD_DIM / 32; index++) {
                        value_max = fmaxf(value_max, maxima[1][index]);
                    }
                    quantized.value_maxima[head * blocks + block] = value_max;
                }
            }
            // A row of 128 INT8 values is 8 chunks of 16 bytes, each from 16 BF16 values.
            uint8_t *destination =
                (part ? quantized.key : quantized.query) + (first_token * heads + head) * HEAD_DIM;
            for (int chunk = threadIdx.x; chunk < rows * 8; chunk += INPUT_THREADS) {
                const uint4 *source =
                    reinterpret_cast<const uint4 *>(&tile[chunk / 8][(chunk % 8) * 16]);
                const uint4 halves[2] = {source[0], source[1]};
                const __nv_bfloat16 *values = reinterpret_cast<const __nv_bfloat16 *>(halves);
                uint32_t words[4];
                #pragma unroll
                for (int word = 0; word < 4; word++) {
                    uint32_t packed = 0;
                    #pragma unroll
                    for (int byte = 0; byte < 4; byte++) {
                        const int8_t value = static_cast<int8_t>(
                            __float2int_rn(__bfloat162float(values[word * 4 + byte]) / scale));
                        packed |= static_cast<uint32_t>(static_cast<uint8_t>(value)) << (8 * byte);
                    }
                    words[word] = packed;
                }
                *reinterpret_cast<uint4 *>(
                    destination + static_cast<int64_t>(chunk / 8) * heads * HEAD_DIM +
                    (chunk % 8) * 16) = make_uint4(words[0], words[1], words[2], words[3]);
            }
        }

        // Sol-Attn's row offsets read BF16 q, and INT8/FP8 VSA neither q nor k.
        if (part == 0 ? (STATS && tile_starts == nullptr) || !QUANTIZE : !QUANTIZE) {
            for (int chunk = threadIdx.x; chunk < rows * 16; chunk += INPUT_THREADS) {
                *reinterpret_cast<uint4 *>(block_rows + (chunk / 16) * row_stride + part * inner +
                                           (chunk % 16) * 8) =
                    *reinterpret_cast<const uint4 *>(&tile[chunk / 16][(chunk % 16) * 8]);
            }
        }
        __syncthreads();
    }
}

} // namespace

// mmh3_qk_norm_rope over rows of heads × (q, k, v) fused with the attention's per-block work: the
// Sol-Attn block statistics when `sparse` is given and the INT8 q and k with the |v| block maxima
// when `quantized` is given. The attention that follows skips those steps. Non-null tile tables
// (`tiles` runs of at most 64 tokens covering the sequence) replace the 64-token blocks, for VSA.
// With `value_head_maxima`, the maximum |v| of each head (as the qkv GEMM leaves it), the pass also
// writes the FP8 V and its scales, and the attention runs with inputs_ready = 2.
extern "C" int mmh3_attention_inputs(__nv_bfloat16 *qkv, const __nv_bfloat16 *query_weight,
                                     const __nv_bfloat16 *key_weight, const float *angles,
                                     int pairs, int tokens, int heads, float epsilon,
                                     const Mmh3SparseWorkspace *sparse,
                                     const Mmh3QuantizedWorkspace *quantized,
                                     const int32_t *tile_starts, const int32_t *tile_lengths,
                                     int tiles, const float *value_head_maxima,
                                     cudaStream_t stream) {
    if (tokens <= 0 || heads <= 0 || (sparse == nullptr && quantized == nullptr) ||
        (tile_starts != nullptr && (tile_lengths == nullptr || tiles <= 0)) ||
        (value_head_maxima != nullptr && quantized == nullptr)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const dim3 grid(tile_starts != nullptr ? tiles : (tokens + INPUT_BLOCK - 1) / INPUT_BLOCK,
                    heads);
    const Mmh3SparseWorkspace sparse_workspace =
        sparse != nullptr ? *sparse : Mmh3SparseWorkspace{};
    const Mmh3QuantizedWorkspace quantized_workspace =
        quantized != nullptr ? *quantized : Mmh3QuantizedWorkspace{};
    auto launch = [&](auto kernel) {
        kernel<<<grid, INPUT_THREADS, 0, stream>>>(
            qkv, query_weight, key_weight, angles, pairs, tokens, heads, epsilon, sparse_workspace,
            quantized_workspace, tile_starts, tile_lengths, value_head_maxima);
    };
    if (sparse != nullptr && quantized != nullptr) {
        launch(attention_inputs_kernel<true, true>);
    } else if (sparse != nullptr) {
        launch(attention_inputs_kernel<true, false>);
    } else {
        launch(attention_inputs_kernel<false, true>);
    }
    return static_cast<int>(cudaGetLastError());
}

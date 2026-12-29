#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "convrot.cuh"
#include "nvfp4.cuh"
#include "qk_norm.cuh"

// Elementwise and row-wise kernels of the DiT blocks. The residual stream is FP32 and the inputs of
// the linear layers are BF16. Modulation tables are FP32 `[rows, chunks, hidden]`, and every token
// picks its row.

namespace {

__device__ __forceinline__ float block_sum(float value, float *scratch) {
    for (int offset = 16; offset > 0; offset /= 2) {
        value += __shfl_xor_sync(0xffffffff, value, offset);
    }
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    if (lane == 0) {
        scratch[warp] = value;
    }
    __syncthreads();
    float total = 0.0f;
    for (int index = 0; index < static_cast<int>(blockDim.x / 32); index++) {
        total += scratch[index];
    }
    __syncthreads();
    return total;
}

__device__ __forceinline__ void store(float *output, float value) { *output = value; }

__device__ __forceinline__ void store(__nv_bfloat16 *output, float value) {
    *output = __float2bfloat16_rn(value);
}

// output = rms_norm(input) · weight · (1 + scale) + shift, where shift and scale come from the
// token's modulation row. Without a modulation table it is a plain RMSNorm. Works in place when
// input and output alias.
template <typename Output>
__global__ void __launch_bounds__(ROW_THREADS)
    rms_norm_modulate_kernel(const float *input, const __nv_bfloat16 *__restrict__ weight,
                             const float *__restrict__ modulation, const int32_t *__restrict__ rows,
                             int chunks, int shift_chunk, int scale_chunk, Output *output,
                             int hidden, float epsilon) {
    __shared__ float scratch[ROW_THREADS / 32];
    const int token = blockIdx.x;
    const float *row = input + static_cast<size_t>(token) * hidden;
    float squares = 0.0f;
    for (int index = threadIdx.x; index < hidden; index += blockDim.x) {
        squares += row[index] * row[index];
    }
    const float inverse = rsqrtf(block_sum(squares, scratch) / hidden + epsilon);
    const float *shift = nullptr;
    const float *scale = nullptr;
    if (modulation != nullptr) {
        const float *vectors = modulation + static_cast<size_t>(rows[token]) * chunks * hidden;
        shift = vectors + static_cast<size_t>(shift_chunk) * hidden;
        scale = vectors + static_cast<size_t>(scale_chunk) * hidden;
    }
    Output *output_row = output + static_cast<size_t>(token) * hidden;
    for (int index = threadIdx.x; index < hidden; index += blockDim.x) {
        float value = row[index] * inverse * __bfloat162float(weight[index]);
        if (modulation != nullptr) {
            value = value * (1.0f + scale[index]) + shift[index];
        }
        store(output_row + index, value);
    }
}

__global__ void gated_residual_add_kernel(float *__restrict__ residual,
                                          const __nv_bfloat16 *__restrict__ delta,
                                          const float *__restrict__ modulation,
                                          const int32_t *__restrict__ rows, int chunks,
                                          int gate_chunk, size_t count, int hidden) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < count;
         index += stride) {
        float value = __bfloat162float(delta[index]);
        if (modulation != nullptr) {
            const size_t token = index / hidden;
            const int column = static_cast<int>(index % hidden);
            value *= modulation[(static_cast<size_t>(rows[token]) * chunks + gate_chunk) * hidden +
                                column];
        }
        residual[index] += value;
    }
}

__global__ void swiglu_kernel(const __nv_bfloat16 *__restrict__ input,
                              __nv_bfloat16 *__restrict__ output, size_t count, int ffn) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < count;
         index += stride) {
        const size_t token = index / ffn;
        const int column = static_cast<int>(index % ffn);
        const float gate = __bfloat162float(input[token * 2 * ffn + column]);
        const float up = __bfloat162float(input[token * 2 * ffn + ffn + column]);
        output[index] = __float2bfloat16_rn(gate / (1.0f + __expf(-gate)) * up);
    }
}

// One block per row.
template <int GROUPS_PER_WARP, typename Pair>
__global__ void rotate_quantize_kernel(const Pair *__restrict__ input, int8_t *__restrict__ output,
                                       float *__restrict__ scales, int columns) {
    const size_t row_offset = static_cast<size_t>(blockIdx.x) * columns;
    rotate_quantize_row<GROUPS_PER_WARP>(input + row_offset / 2, output + row_offset,
                                         scales + blockIdx.x, columns);
}

// For token `token`: residual += gate ⊙ delta when a delta is given, with the gate from
// `gate_modulation`, then rms_norm(residual) ⊙ weight ⊙ (1 + scale) + shift in BF16 with shift and
// scale from `modulation`, left in `normalized_row` in shared memory and kept in `normalized` when
// it is not null. Both modulation tables share the token's row. Without UPDATE, the residual keeps
// its values and the sum is taken on the fly.
//
// NOTE: The result matches gated_residual_add_kernel and rms_norm_modulate_kernel run one after
// the other in every bit. The compiler fuses the residual update, the sum of squares and the
// modulation of those kernels into multiply-adds, which the _rn intrinsics spell out here.
template <bool UPDATE = true>
__device__ __forceinline__ void add_normalize_row(
    int64_t token, float *__restrict__ residual, const __nv_bfloat16 *__restrict__ delta,
    const float *__restrict__ gate_modulation, const float *__restrict__ modulation,
    const int32_t *__restrict__ rows, int chunks, int gate_chunk, int shift_chunk, int scale_chunk,
    const __nv_bfloat16 *__restrict__ weight, __nv_bfloat16 *__restrict__ normalized,
    __nv_bfloat16 *normalized_row, float *scratch, int hidden, float epsilon) {
    float *row = residual + token * hidden;
    const float *vectors = modulation != nullptr
                               ? modulation + static_cast<size_t>(rows[token]) * chunks * hidden
                               : nullptr;
    const float *gate_vectors =
        gate_modulation != nullptr
            ? gate_modulation + static_cast<size_t>(rows[token]) * chunks * hidden
            : nullptr;

    auto updated = [&](int index) {
        const float value = row[index];
        if (delta == nullptr) {
            return value;
        }
        const float change = __bfloat162float(delta[token * hidden + index]);
        return gate_vectors != nullptr
                   ? __fmaf_rn(change,
                               gate_vectors[static_cast<size_t>(gate_chunk) * hidden + index],
                               value)
                   : __fadd_rn(value, change);
    };
    float squares = 0.0f;
    for (int index = threadIdx.x; index < hidden; index += blockDim.x) {
        const float value = updated(index);
        if (UPDATE && delta != nullptr) {
            row[index] = value;
        }
        squares = __fmaf_rn(value, value, squares);
    }
    const float inverse = rsqrtf(block_sum(squares, scratch) / hidden + epsilon);
    for (int index = threadIdx.x; index < hidden; index += blockDim.x) {
        const float sum = UPDATE ? row[index] : updated(index);
        float value = __fmul_rn(__fmul_rn(sum, inverse), __bfloat162float(weight[index]));
        if (vectors != nullptr) {
            value = __fmaf_rn(
                value, __fadd_rn(1.0f, vectors[static_cast<size_t>(scale_chunk) * hidden + index]),
                vectors[static_cast<size_t>(shift_chunk) * hidden + index]);
        }
        const __nv_bfloat16 rounded = __float2bfloat16_rn(value);
        normalized_row[index] = rounded;
        if (normalized != nullptr) {
            normalized[token * hidden + index] = rounded;
        }
    }
    __syncthreads();
}

// add_normalize_row, then the row's ConvRot rotation quantized to INT8 with the row's scale. The
// normalized row reaches the rotation through shared memory in BF16, so the result matches
// rotate_quantize_kernel on the kept BF16 rows in every bit.
template <int GROUPS_PER_WARP>
__global__ void __launch_bounds__(ROW_THREADS)
    add_norm_quantize_kernel(float *__restrict__ residual, const __nv_bfloat16 *__restrict__ delta,
                             const float *__restrict__ gate_modulation,
                             const float *__restrict__ modulation, const int32_t *__restrict__ rows,
                             int chunks, int gate_chunk, int shift_chunk, int scale_chunk,
                             const __nv_bfloat16 *__restrict__ weight,
                             __nv_bfloat16 *__restrict__ normalized, int8_t *__restrict__ quantized,
                             float *__restrict__ scales, int hidden, float epsilon) {
    extern __shared__ __align__(16) __nv_bfloat16 normalized_row[];
    __shared__ float scratch[ROW_THREADS / 32];
    const int64_t token = blockIdx.x;
    add_normalize_row(token, residual, delta, gate_modulation, modulation, rows, chunks, gate_chunk,
                      shift_chunk, scale_chunk, weight, normalized, normalized_row, scratch, hidden,
                      epsilon);
    rotate_quantize_row<GROUPS_PER_WARP>(reinterpret_cast<const __nv_bfloat162 *>(normalized_row),
                                         quantized + token * hidden, scales + token, hidden);
}

// Loads the eight values lane `lane` holds of 256-column group `group` of a normalized row in
// shared memory and rotates the group, returning their largest magnitude.
__device__ __forceinline__ float load_rotated_group(const __nv_bfloat16 *normalized_row, int group,
                                                    int lane, float (&values)[8]) {
    const uint4 packed =
        *reinterpret_cast<const uint4 *>(normalized_row + group * CONVROT_GROUP + lane * 8);
    const __nv_bfloat162 *pairs = reinterpret_cast<const __nv_bfloat162 *>(&packed);
    #pragma unroll
    for (int pair = 0; pair < 4; pair++) {
        const float2 value = __bfloat1622float2(pairs[pair]);
        values[pair * 2] = value.x;
        values[pair * 2 + 1] = value.y;
    }
    rotate_group(values, lane);
    float maximum = 0.0f;
    #pragma unroll
    for (int index = 0; index < 8; index++) {
        maximum = fmaxf(maximum, fabsf(values[index]));
    }
    return maximum;
}

// add_normalize_row without the residual update, then the row's largest rotated magnitude, folded
// into `maximum`.
__global__ void __launch_bounds__(ROW_THREADS)
    add_norm_maximum_kernel(float *__restrict__ residual, const __nv_bfloat16 *__restrict__ delta,
                            const float *__restrict__ gate_modulation,
                            const float *__restrict__ modulation, const int32_t *__restrict__ rows,
                            int chunks, int gate_chunk, int shift_chunk, int scale_chunk,
                            const __nv_bfloat16 *__restrict__ weight, unsigned *maximum, int hidden,
                            float epsilon) {
    extern __shared__ __align__(16) __nv_bfloat16 normalized_row[];
    __shared__ float scratch[ROW_THREADS / 32];
    const int64_t token = blockIdx.x;
    add_normalize_row<false>(token, residual, delta, gate_modulation, modulation, rows, chunks,
                             gate_chunk, shift_chunk, scale_chunk, weight, nullptr, normalized_row,
                             scratch, hidden, epsilon);
    float local = 0.0f;
    for (int group = threadIdx.x / 32; group < hidden / CONVROT_GROUP; group += ROW_THREADS / 32) {
        float group_values[8];
        local =
            fmaxf(local, load_rotated_group(normalized_row, group, threadIdx.x % 32, group_values));
    }
    nvfp4_fold_maximum(local, maximum, scratch);
}

// add_normalize_row, then the row's ConvRot rotation quantized to NVFP4 with the tensor scale of
// margin · reference, which also goes to `tensor_scale`, into the first `hidden` of `columns`
// columns. The rows' largest rotated magnitude goes to `observed` when it is not null.
__global__ void __launch_bounds__(ROW_THREADS) add_norm_quantize_nvfp4_kernel(
    float *__restrict__ residual, const __nv_bfloat16 *__restrict__ delta,
    const float *__restrict__ gate_modulation, const float *__restrict__ modulation,
    const int32_t *__restrict__ rows, int chunks, int gate_chunk, int shift_chunk, int scale_chunk,
    const __nv_bfloat16 *__restrict__ weight, uint8_t *__restrict__ values,
    uint8_t *__restrict__ scales, float *tensor_scale, const unsigned *reference, float margin,
    unsigned *observed, int hidden, int columns, float epsilon) {
    extern __shared__ __align__(16) __nv_bfloat16 normalized_row[];
    __shared__ float scratch[ROW_THREADS / 32];
    const int64_t token = blockIdx.x;
    add_normalize_row(token, residual, delta, gate_modulation, modulation, rows, chunks, gate_chunk,
                      shift_chunk, scale_chunk, weight, nullptr, normalized_row, scratch, hidden,
                      epsilon);
    const float scale = nvfp4_tensor_scale(__uint_as_float(*reference) * margin);
    const float inverse_tensor_scale = 1.0f / scale;
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    float local = 0.0f;
    for (int group = warp; group < hidden / CONVROT_GROUP; group += ROW_THREADS / 32) {
        float group_values[8];
        local = fmaxf(local, load_rotated_group(normalized_row, group, lane, group_values));
        nvfp4_store_group(group_values, lane, static_cast<int>(token), group, columns,
                          inverse_tensor_scale, values, scales);
    }
    if (observed != nullptr) {
        nvfp4_fold_maximum(local, observed, scratch);
    }
    if (token == 0 && threadIdx.x == 0) {
        *tensor_scale = scale;
    }
}

// output[step, o] = Σ_r time_embedding[step, r] · weight[o, r] + bias[o], with FP16 weights.
// The bias is FP16, or BF16 with `bias_bf16`, as MiniMax H3 Image's pruned checkpoints keep it.
__global__ void modulation_kernel(const float *__restrict__ time_embedding,
                                  const __half *__restrict__ weight, const void *__restrict__ bias,
                                  bool bias_bf16, float *__restrict__ output, int steps, int rank,
                                  int outputs) {
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= outputs) {
        return;
    }
    const float offset = bias_bf16
                             ? __bfloat162float(static_cast<const __nv_bfloat16 *>(bias)[column])
                             : __half2float(static_cast<const __half *>(bias)[column]);
    for (int step = 0; step < steps; step++) {
        float value = offset;
        for (int index = 0; index < rank; index++) {
            value += time_embedding[step * rank + index] *
                     __half2float(weight[static_cast<size_t>(column) * rank + index]);
        }
        output[static_cast<size_t>(step) * outputs + column] = value;
    }
}

__global__ void bf16_to_f32_kernel(const __nv_bfloat16 *__restrict__ input,
                                   float *__restrict__ output, size_t count) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < count;
         index += stride) {
        output[index] = __bfloat162float(input[index]);
    }
}

// One block per row of FP32 values, rotated in place group by group like ConvRot activations.
__global__ void rotate_rows_kernel(float *__restrict__ rows, int columns) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    float *row = rows + static_cast<size_t>(blockIdx.x) * columns;
    for (int group = warp; group < columns / CONVROT_GROUP; group += blockDim.x / 32) {
        float *values_pointer = row + group * CONVROT_GROUP + lane * 8;
        float values[8];
        #pragma unroll
        for (int index = 0; index < 8; index++) {
            values[index] = values_pointer[index];
        }
        rotate_group(values, lane);
        #pragma unroll
        for (int index = 0; index < 8; index++) {
            values_pointer[index] = values[index];
        }
    }
}

constexpr int MERGE_ROWS = 8;
constexpr int MERGE_MAX_RANK = 512;

// Blocks of MERGE_ROWS rows of an INT8 weight [n, k]: each row w · scale + up[row] · down, with
// down [rank, k] shared by the block's rows, quantized again like rotate_quantize_row. The first
// pass finds the rows' maxima and the second computes the same values again to quantize them.
__global__ void __launch_bounds__(ROW_THREADS)
    merge_low_rank_kernel(int8_t *__restrict__ weights, float *__restrict__ scales,
                          const float *__restrict__ up, const float *__restrict__ down, int n,
                          int k, int rank) {
    __shared__ float up_rows[MERGE_ROWS][MERGE_MAX_RANK];
    __shared__ float warp_maxima[ROW_THREADS / 32][MERGE_ROWS];
    __shared__ float new_scales[MERGE_ROWS];
    const int first_row = blockIdx.x * MERGE_ROWS;
    const int rows = min(MERGE_ROWS, n - first_row);
    for (int index = threadIdx.x; index < MERGE_ROWS * rank; index += blockDim.x) {
        const int row = index / rank;
        up_rows[row][index % rank] =
            row < rows ? up[static_cast<size_t>(first_row + row) * rank + index % rank] : 0.0f;
    }
    float old_scales[MERGE_ROWS];
    #pragma unroll
    for (int row = 0; row < MERGE_ROWS; row++) {
        old_scales[row] = row < rows ? scales[first_row + row] : 0.0f;
    }
    __syncthreads();

    auto merged = [&](int column, float (&values)[MERGE_ROWS]) {
        #pragma unroll
        for (int row = 0; row < MERGE_ROWS; row++) {
            values[row] = row < rows
                              ? static_cast<float>(
                                    weights[static_cast<size_t>(first_row + row) * k + column]) *
                                    old_scales[row]
                              : 0.0f;
        }
        for (int index = 0; index < rank; index++) {
            const float down_value = down[static_cast<size_t>(index) * k + column];
            #pragma unroll
            for (int row = 0; row < MERGE_ROWS; row++) {
                values[row] = fmaf(up_rows[row][index], down_value, values[row]);
            }
        }
    };

    float maxima[MERGE_ROWS] = {};
    for (int column = threadIdx.x; column < k; column += blockDim.x) {
        float values[MERGE_ROWS];
        merged(column, values);
        #pragma unroll
        for (int row = 0; row < MERGE_ROWS; row++) {
            maxima[row] = fmaxf(maxima[row], fabsf(values[row]));
        }
    }
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    #pragma unroll
    for (int row = 0; row < MERGE_ROWS; row++) {
        for (int offset = 16; offset > 0; offset /= 2) {
            maxima[row] = fmaxf(maxima[row], __shfl_xor_sync(0xffffffff, maxima[row], offset));
        }
        if (lane == 0) {
            warp_maxima[warp][row] = maxima[row];
        }
    }
    __syncthreads();
    if (threadIdx.x < MERGE_ROWS) {
        float maximum = 0.0f;
        for (int index = 0; index < static_cast<int>(blockDim.x / 32); index++) {
            maximum = fmaxf(maximum, warp_maxima[index][threadIdx.x]);
        }
        new_scales[threadIdx.x] = fmaxf(maximum / 127.0f, 1e-30f);
    }
    __syncthreads();

    // NOTE: Each thread rewrites only the weights it read itself, so the second pass sees the old
    // values in its own columns.
    for (int column = threadIdx.x; column < k; column += blockDim.x) {
        float values[MERGE_ROWS];
        merged(column, values);
        #pragma unroll
        for (int row = 0; row < MERGE_ROWS; row++) {
            if (row < rows) {
                weights[static_cast<size_t>(first_row + row) * k + column] = static_cast<int8_t>(
                    fminf(fmaxf(rintf(values[row] / new_scales[row]), -128.0f), 127.0f));
            }
        }
    }
    if (threadIdx.x < rows) {
        scales[first_row + threadIdx.x] = new_scales[threadIdx.x];
    }
}

unsigned grid_for(size_t count) {
    size_t blocks = (count + ROW_THREADS - 1) / ROW_THREADS;
    return static_cast<unsigned>(blocks < 8192 ? blocks : 8192);
}

} // namespace

extern "C" int mmh3_rms_norm_modulate(const float *input, const __nv_bfloat16 *weight,
                                      const float *modulation, const int32_t *rows, int chunks,
                                      int shift_chunk, int scale_chunk, void *output,
                                      int output_is_f32, int tokens, int hidden, float epsilon,
                                      cudaStream_t stream) {
    if (output_is_f32) {
        rms_norm_modulate_kernel<float><<<tokens, ROW_THREADS, 0, stream>>>(
            input, weight, modulation, rows, chunks, shift_chunk, scale_chunk,
            static_cast<float *>(output), hidden, epsilon);
    } else {
        rms_norm_modulate_kernel<__nv_bfloat16><<<tokens, ROW_THREADS, 0, stream>>>(
            input, weight, modulation, rows, chunks, shift_chunk, scale_chunk,
            static_cast<__nv_bfloat16 *>(output), hidden, epsilon);
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int mmh3_gated_residual_add(float *residual, const __nv_bfloat16 *delta,
                                       const float *modulation, const int32_t *rows, int chunks,
                                       int gate_chunk, int tokens, int hidden,
                                       cudaStream_t stream) {
    const size_t count = static_cast<size_t>(tokens) * hidden;
    gated_residual_add_kernel<<<grid_for(count), ROW_THREADS, 0, stream>>>(
        residual, delta, modulation, rows, chunks, gate_chunk, count, hidden);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int mmh3_swiglu(const __nv_bfloat16 *input, __nv_bfloat16 *output, int tokens, int ffn,
                           cudaStream_t stream) {
    const size_t count = static_cast<size_t>(tokens) * ffn;
    swiglu_kernel<<<grid_for(count), ROW_THREADS, 0, stream>>>(input, output, count, ffn);
    return static_cast<int>(cudaGetLastError());
}

namespace {

template <typename Pair>
int launch_rotate_quantize(const Pair *input, int8_t *output, float *scales, int tokens,
                           int columns, cudaStream_t stream) {
    const int groups = columns / CONVROT_GROUP;
    const int groups_per_warp = (groups + 31) / 32;
    if (columns % CONVROT_GROUP != 0 || groups == 0 || groups_per_warp > MAX_GROUPS_PER_WARP) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int threads = (groups + groups_per_warp - 1) / groups_per_warp * 32;
    switch (groups_per_warp) {
    case 1:
        rotate_quantize_kernel<1><<<tokens, threads, 0, stream>>>(input, output, scales, columns);
        break;
    case 2:
        rotate_quantize_kernel<2><<<tokens, threads, 0, stream>>>(input, output, scales, columns);
        break;
    case 3:
        rotate_quantize_kernel<3><<<tokens, threads, 0, stream>>>(input, output, scales, columns);
        break;
    default:
        rotate_quantize_kernel<4><<<tokens, threads, 0, stream>>>(input, output, scales, columns);
        break;
    }
    return static_cast<int>(cudaGetLastError());
}

} // namespace

extern "C" int mmh3_rotate_quantize(const void *input, int input_is_f16, int8_t *output,
                                    float *scales, int tokens, int columns, cudaStream_t stream) {
    if (input_is_f16) {
        return launch_rotate_quantize(static_cast<const __half2 *>(input), output, scales, tokens,
                                      columns, stream);
    }
    return launch_rotate_quantize(static_cast<const __nv_bfloat162 *>(input), output, scales,
                                  tokens, columns, stream);
}

// Adds up · down to an INT8 ConvRot weight [n, k] with per-row scales and quantizes its rows again,
// which merges a LoRA into the layer. down [rank, k] is rotated in place like the activations
// first, and up is [n, rank], both FP32.
extern "C" int mmh3_merge_low_rank(int8_t *weights, float *scales, const float *up, float *down,
                                   int n, int k, int rank, cudaStream_t stream) {
    if (k % CONVROT_GROUP != 0 || rank <= 0 || rank > MERGE_MAX_RANK || n <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    rotate_rows_kernel<<<rank, ROW_THREADS, 0, stream>>>(down, k);
    merge_low_rank_kernel<<<(n + MERGE_ROWS - 1) / MERGE_ROWS, ROW_THREADS, 0, stream>>>(
        weights, scales, up, down, n, k, rank);
    return static_cast<int>(cudaGetLastError());
}

// mmh3_add_norm_quantize with NVFP4 output, see add_norm_quantize_nvfp4_kernel. With `exact`, the
// tensor scale comes from the rows' own largest magnitude, found in a first pass and left in
// `reference`, like mmh3_nvfp4_quantize.
extern "C" int mmh3_add_norm_quantize_nvfp4(
    float *residual, const __nv_bfloat16 *delta, const float *gate_modulation,
    const float *modulation, const int32_t *rows, int chunks, int gate_chunk, int shift_chunk,
    int scale_chunk, const __nv_bfloat16 *weight, uint8_t *values, uint8_t *scales,
    float *tensor_scale, unsigned *reference, float margin, unsigned *observed, int exact,
    int tokens, int hidden, int columns, float epsilon, cudaStream_t stream) {
    if (hidden % CONVROT_GROUP != 0 || columns < hidden || columns % 64 != 0 || tokens <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const cudaError_t status =
        cudaMemsetAsync(exact ? reference : observed, 0, sizeof(unsigned), stream);
    if (status != cudaSuccess) {
        return static_cast<int>(status);
    }
    const size_t shared_bytes = static_cast<size_t>(hidden) * sizeof(__nv_bfloat16);
    if (exact) {
        add_norm_maximum_kernel<<<tokens, ROW_THREADS, shared_bytes, stream>>>(
            residual, delta, gate_modulation, modulation, rows, chunks, gate_chunk, shift_chunk,
            scale_chunk, weight, reference, hidden, epsilon);
        margin = 1.0f;
        observed = nullptr;
    }
    add_norm_quantize_nvfp4_kernel<<<tokens, ROW_THREADS, shared_bytes, stream>>>(
        residual, delta, gate_modulation, modulation, rows, chunks, gate_chunk, shift_chunk,
        scale_chunk, weight, values, scales, tensor_scale, reference, margin, observed, hidden,
        columns, epsilon);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int mmh3_modulation(const float *time_embedding, const __half *weight, const void *bias,
                               int bias_bf16, float *output, int steps, int rank, int outputs,
                               cudaStream_t stream) {
    modulation_kernel<<<(outputs + ROW_THREADS - 1) / ROW_THREADS, ROW_THREADS, 0, stream>>>(
        time_embedding, weight, bias, bias_bf16 != 0, output, steps, rank, outputs);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int mmh3_bf16_to_f32(const __nv_bfloat16 *input, float *output, size_t count,
                                cudaStream_t stream) {
    bf16_to_f32_kernel<<<grid_for(count), ROW_THREADS, 0, stream>>>(input, output, count);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int mmh3_add_norm_quantize(float *residual, const __nv_bfloat16 *delta,
                                      const float *gate_modulation, const float *modulation,
                                      const int32_t *rows, int chunks, int gate_chunk,
                                      int shift_chunk, int scale_chunk, const __nv_bfloat16 *weight,
                                      __nv_bfloat16 *normalized, int8_t *quantized, float *scales,
                                      int tokens, int hidden, float epsilon, cudaStream_t stream) {
    const int groups = hidden / CONVROT_GROUP;
    const int groups_per_warp = (groups + ROW_THREADS / 32 - 1) / (ROW_THREADS / 32);
    if (hidden % CONVROT_GROUP != 0 || groups == 0 || groups_per_warp > MAX_GROUPS_PER_WARP) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const size_t shared_bytes = static_cast<size_t>(hidden) * sizeof(__nv_bfloat16);
    auto launch = [&](auto kernel) {
        kernel<<<tokens, ROW_THREADS, shared_bytes, stream>>>(
            residual, delta, gate_modulation, modulation, rows, chunks, gate_chunk, shift_chunk,
            scale_chunk, weight, normalized, quantized, scales, hidden, epsilon);
    };
    switch (groups_per_warp) {
    case 1:
        launch(add_norm_quantize_kernel<1>);
        break;
    case 2:
        launch(add_norm_quantize_kernel<2>);
        break;
    case 3:
        launch(add_norm_quantize_kernel<3>);
        break;
    default:
        launch(add_norm_quantize_kernel<4>);
        break;
    }
    return static_cast<int>(cudaGetLastError());
}

// Ulysses moves a block's attention between two layouts. Before it, a rank holds its own tokens and
// every head; after it, every token and its own heads. Both kernels are pure gathers.
//
// NOTE: `grid_for` caps the grid at 8192 blocks, so both walk their work with a grid stride. A
// 768p block exchanges several times that, and without the stride the tail is silently left behind.

namespace {

constexpr int SHARD_LANES = 8;

// Gathers heads `[first_head, first_head + span)` out of `[tokens][tensors][heads][dim]` into
// `[tokens][tensors][span][dim]`, which is the same shape the attention already reads. q, k and v
// go together as three tensors and VSA's compressed query follows as one.
__global__ void shard_pack_kernel(const float4 *source, float4 *packed, int64_t groups, int heads,
                                  int dim_groups, int first_head, int span, int tensors) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t index = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
         index < groups; index += stride) {
        const int lane = static_cast<int>(index % dim_groups);
        const int64_t rest = index / dim_groups;
        const int head = static_cast<int>(rest % span) + first_head;
        const int64_t above = rest / span;
        const int tensor = static_cast<int>(above % tensors);
        const int64_t token = above / tensors;
        packed[index] = source[((token * tensors + tensor) * heads + head) * dim_groups + lane];
    }
}

// Scatters one rank's share of an attention output, `[tokens][span][dim]`, into the rows this rank
// carries onward, `[tokens][heads][dim]`, at head `first_head`.
__global__ void shard_unpack_kernel(const float4 *part, float4 *output, int64_t groups, int heads,
                                    int dim_groups, int first_head, int span) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t index = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
         index < groups; index += stride) {
        const int lane = static_cast<int>(index % dim_groups);
        const int64_t rest = index / dim_groups;
        const int head = static_cast<int>(rest % span) + first_head;
        const int64_t token = rest / span;
        output[(token * heads + head) * dim_groups + lane] = part[index];
    }
}

} // namespace

extern "C" int mmh3_dit_shard_pack(const void *source, void *packed, int tokens, int tensors,
                                   int heads, int dim, int first_head, int span,
                                   cudaStream_t stream) {
    if (dim % SHARD_LANES != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int dim_groups = dim / SHARD_LANES;
    const int64_t groups = static_cast<int64_t>(tokens) * tensors * span * dim_groups;
    shard_pack_kernel<<<grid_for(static_cast<size_t>(groups)), ROW_THREADS, 0, stream>>>(
        static_cast<const float4 *>(source), static_cast<float4 *>(packed), groups, heads,
        dim_groups, first_head, span, tensors);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int mmh3_dit_shard_unpack(const void *part, void *output, int tokens, int heads, int dim,
                                     int first_head, int span, cudaStream_t stream) {
    if (dim % SHARD_LANES != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int dim_groups = dim / SHARD_LANES;
    const int64_t groups = static_cast<int64_t>(tokens) * span * dim_groups;
    shard_unpack_kernel<<<grid_for(static_cast<size_t>(groups)), ROW_THREADS, 0, stream>>>(
        static_cast<const float4 *>(part), static_cast<float4 *>(output), groups, heads, dim_groups,
        first_head, span);
    return static_cast<int>(cudaGetLastError());
}

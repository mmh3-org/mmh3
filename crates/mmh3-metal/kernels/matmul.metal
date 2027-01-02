// Loaded lazily on macOS 26+, independently of the macOS 15 FP32 kernels.
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include <metal_tensor>
using namespace metal;
using namespace mpp::tensor_ops;

// What a product does to its result besides the rows' scales, as bits of its flags: scale each
// output by the weight's own scale, add a bias, add what the output already holds, and add a
// LoRA's up projection of the down projection's result, `mid`. With SWIGLU, only the INT8 product
// takes it. Each pair of fragments writes silu(gate) · up, half as many outputs, as the swiglu
// kernel would from its whole result.
constant constexpr uint SCALE_OUTPUTS = 1, ADD_BIAS = 2, ACCUMULATE = 4, ADD_LORA = 8, SWIGLU = 16;

// A 128×64 tile over eight SIMD groups suits full FP16 products. Short INT8 products
// use smaller tiles so enough threadgroups can work on the same few rows at once.
// Row scales restore the activation range after conversion or quantisation.
//
// A LoRA's up projection is a product of its own over the tile, with the rank for depth. Written
// out whole it would be an FP32 output the size of the layer's, written once and read back once,
// so the tile's share goes to threadgroup memory and the product's writes add it. It goes in BF16:
// in FP32 it would fill the 32 KB a threadgroup has and slow the product, and in FP16 a LoRA that
// adds more than 65504 to an output, as the MLPs of the last blocks can, would add infinity. Its
// rounding is a small fraction of the INT8 activations' own.
template <typename Input, typename Weight, typename Accumulator, int GROUPS, uint MASK, int TM,
          int TN>
void packed_product(device Input *a, device Weight *b, device float *c, device const float *scales,
                    device const float *outputs, device const float *bias, device float *mid,
                    device half *up, constant uint *p, uint g, threadgroup bfloat *lora) {
    const int M = p[0], N = p[1], K = p[2], rank = p[4];
    const uint flags = p[3] & MASK;
    // Threadgroups go down bands of p[5] row tiles, so the ones running together share weights in
    // the cache.
    const uint tiles = (uint(N) + TN - 1) / TN, row_tiles = (uint(M) + TM - 1) / TM;
    const uint BAND = max(p[5], 1u);
    const uint band = g / (BAND * tiles), in_band = g % (BAND * tiles);
    const uint band_rows = min(BAND, row_tiles - band * BAND);
    const int col = (in_band / band_rows) * TN, row = (band * BAND + in_band % band_rows) * TM;
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, true, false);

    // Declared outside the branch that fills it: the M6's compiler refuses to make a pipeline of a
    // kernel that declares a cooperative tensor inside one.
    tensor<device float, dextents<int, 2>, tensor_inline> Mid(mid, dextents<int, 2>(rank, M),
                                                              array<int, 2>{1, rank});
    tensor<device half, dextents<int, 2>, tensor_inline> Up(up, dextents<int, 2>(rank, N),
                                                            array<int, 2>{1, rank});
    auto mt = Mid.slice(0, row);
    auto ut = Up.slice(0, col);
    matmul2d<desc, execution_simdgroups<GROUPS>> lora_op;
    auto added =
        lora_op.template get_destination_cooperative_tensor<decltype(mt), decltype(ut), float>();
    if (flags & ADD_LORA) {
        lora_op.run(mt, ut, added);
#pragma unroll
        for (uint i = 0; i < added.get_capacity(); ++i) {
            if (added.is_valid_element(i)) {
                auto xy = added.get_multidimensional_index(i);
                lora[xy[1] * TN + xy[0]] = bfloat(added[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    tensor<device Input, dextents<int, 2>, tensor_inline> A(a, dextents<int, 2>(K, M),
                                                            array<int, 2>{1, K});
    tensor<device Weight, dextents<int, 2>, tensor_inline> B(b, dextents<int, 2>(K, N),
                                                             array<int, 2>{1, K});
    auto at = A.slice(0, row);
    auto bt = B.slice(0, col);
    matmul2d<desc, execution_simdgroups<GROUPS>> op;
    auto acc =
        op.template get_destination_cooperative_tensor<decltype(at), decltype(bt), Accumulator>();
    op.run(at, bt, acc);
#pragma unroll
    for (uint i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto xy = acc.get_multidimensional_index(i);
            const int r = row + xy[1], n = col + xy[0];
            if (r < M && n < N) {
                float value = float(acc[i]) * scales[r];
                if (flags & SCALE_OUTPUTS)
                    value *= outputs[n];
                if (flags & ADD_BIAS)
                    value += bias[n];
                if (flags & ACCUMULATE)
                    value += c[r * N + n];
                if (flags & ADD_LORA)
                    value += float(lora[xy[1] * TN + xy[0]]);
                c[r * N + n] = value;
            }
        }
    }
}

#define PACKED_PRODUCT(NAME, INPUT, WEIGHT, ACCUMULATOR, GROUPS, MASK, TM, TN)                     \
    kernel void NAME(device INPUT *a [[buffer(0)]], device WEIGHT *b [[buffer(1)]],                \
                     device float *c [[buffer(2)]], device const float *scales [[buffer(3)]],      \
                     device const float *outputs [[buffer(4)]],                                    \
                     device const float *bias [[buffer(5)]], device float *mid [[buffer(6)]],      \
                     device half *up [[buffer(7)]], constant uint *p [[buffer(8)]],                \
                     uint g [[threadgroup_position_in_grid]]) {                                    \
        threadgroup bfloat lora[((MASK) & ADD_LORA) ? TM * TN : 1];                                \
        packed_product<INPUT, WEIGHT, ACCUMULATOR, GROUPS, MASK, TM, TN>(                          \
            a, b, c, scales, outputs, bias, mid, up, p, g, lora);                                  \
    }
PACKED_PRODUCT(mpp_fp16, half, int8_t, float, 8, ~0u, 128, 64)
// mpp_fp16 of FP16 weights, for a model whose checkpoint is not INT8.
PACKED_PRODUCT(mpp_fp16_weights, half, half, float, 8, ~0u, 128, 64)
// A runtime flag alone reserves the LoRA tile's 16 KiB even for a plain product.
PACKED_PRODUCT(mpp_fp16_weights_plain, half, half, float, 8, ADD_BIAS, 128, 64)
#if MMH3_INT8_DEPTH_32 && !FRAGMENT_PAIRS
PACKED_PRODUCT(mpp_int8_32x32, int8_t, int8_t, int, 4, SCALE_OUTPUTS | ADD_BIAS, 32, 32)
PACKED_PRODUCT(mpp_int8_64x64, int8_t, int8_t, int, 4, SCALE_OUTPUTS | ADD_BIAS, 64, 64)
#endif
#undef PACKED_PRODUCT

// C = A · Bᵀ for FP32 activations and FP16 weights, the two products of a LoRA. A 64×64 tile a
// threadgroup: a LoRA's down projection has few outputs, and larger tiles would leave most of
// the GPU without one.
kernel void mpp_lora(device float *a [[buffer(0)]], device half *b [[buffer(1)]],
                     device float *c [[buffer(2)]], constant uint *p [[buffer(3)]],
                     uint g [[threadgroup_position_in_grid]]) {
    constexpr int TM = 64, TN = 64;
    const int M = p[0], N = p[1], K = p[2];
    const uint tiles = (uint(N) + TN - 1) / TN;
    const int col = (g % tiles) * TN, row = (g / tiles) * TM;
    tensor<device float, dextents<int, 2>, tensor_inline> A(a, dextents<int, 2>(K, M),
                                                            array<int, 2>{1, K});
    tensor<device half, dextents<int, 2>, tensor_inline> B(b, dextents<int, 2>(K, N),
                                                           array<int, 2>{1, K});
    auto at = A.slice(0, row);
    auto bt = B.slice(0, col);
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(at), decltype(bt), float>();
    op.run(at, bt, acc);
#pragma unroll
    for (uint i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto xy = acc.get_multidimensional_index(i);
            const int r = row + xy[1], n = col + xy[0];
            if (r < M && n < N)
                c[r * N + n] = acc[i];
        }
    }
}

// Flash attention on the matrix units, after MLX's attention for the Neural Accelerators: each SIMD
// group owns 16 query rows and keeps their scores, softmax and output in its registers, as 16 × 16
// fragments of the matrix units' cooperative tensors, so no threadgroup memory or barrier is
// needed. A fragment's lane holds rows r and r + 8 and four of the columns from c, the same in
// both. Products take FP16 queries, keys and values with FP32 accumulation, and the scores stay
// FP32 into the product with the values. The scores are in log2 units.
constant constexpr int FRAGMENT = 16, ATTENTION_QUERIES = 64, ATTENTION_KEYS = 32;

using fragment_half = vec<half, 8>;
using fragment_float = vec<float, 8>;

// Where the cooperative tensors put their elements depends on the GPU, so the runtime sets
// FRAGMENT_PAIRS for one without the Neural Accelerators. There a lane holds columns c, c + 1,
// c + 8 and c + 9 of a fragment rather than c to c + 3, a 16 × 32 tensor goes through its two
// fragments' first rows before their second, and the right operand of a product with b transposed
// holds its columns of b by the lane's rows. Either way, the lanes that hold a row differ in bits 0
// and 3.
#ifndef FRAGMENT_PAIRS
#define FRAGMENT_PAIRS 0
#endif
#ifndef MMH3_INT8_DEPTH_32
#define MMH3_INT8_DEPTH_32 0
#endif

// The column c and first row r of a lane's elements in a fragment.
short2 fragment_coord(ushort lane) {
    const short row = (lane & 16) >> 2 | ((lane >> 1) & 3);
    return FRAGMENT_PAIRS ? short2{short((lane & 1) * 2 + ((lane >> 3) & 1) * 4), row}
                          : short2{short((lane & 1) * 4 + ((lane >> 3) & 1) * 8), row};
}

// How far the j-th of a lane's four columns in a fragment is from its first, c.
constexpr short fragment_column(short j) { return FRAGMENT_PAIRS ? (j & 1) + (j >> 1) * 8 : j; }

// A fragment of `src`, rows `stride` apart, or with RIGHT the right operand of a product with b
// transposed that `src` holds, b's columns as its rows. With CHECK, only its first `rows` rows and
// `depth` columns are read and the rest are zero; a whole block skips the checks, which slow the
// attention down markedly. A lane's columns are offsets from one address, so that the consecutive
// ones are read together.
template <bool CHECK, bool RIGHT, typename U, typename T>
vec<U, 8> load_block(device const T *src, int stride, int rows, int depth, short2 at) {
    vec<U, 8> out;
    _Pragma("clang loop unroll(full)") for (short i = 0; i < 2; ++i) {
        const int r = at.y + i * 8;
        _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j) {
            const short column = fragment_column(j);
            if constexpr (RIGHT && FRAGMENT_PAIRS) {
                const bool inside = !CHECK || (at.x + column < rows && r < depth);
                out[i * 4 + j] = inside ? U(src[(at.x + column) * stride + r]) : U(0);
            } else {
                const bool inside = !CHECK || (r < rows && at.x + column < depth);
                out[i * 4 + j] = inside ? U(src[r * stride + at.x + column]) : U(0);
            }
        }
    }
    return out;
}

// load_block of all of a fragment's columns.
template <bool CHECK, bool RIGHT = false, typename T = half>
vec<T, 8> load_fragment(device const T *src, int stride, int rows, short2 at) {
    return load_block<CHECK, RIGHT, T>(src, stride, rows, FRAGMENT, at);
}

// Which fragment of a 16 × 32 tensor, and which of its elements, is the tensor's element i.
constexpr short fragment_of(short i) { return FRAGMENT_PAIRS ? (i >> 2) & 1 : i >> 3; }
constexpr short element_of(short i) { return FRAGMENT_PAIRS ? (i >> 3) << 2 | (i & 3) : i & 7; }

// c (16 × 32, two fragments) += a (16 × 16) · b (16 × 32, two fragments), with b transposed when
// TRANSPOSE: then its fragments are its rows 0 to 15 and 16 to 31 as stored, loaded with RIGHT.
template <bool TRANSPOSE, typename A, typename B = half, typename C = float>
void multiply_fragments(thread vec<C, 8> &c0, thread vec<C, 8> &c1, thread const vec<A, 8> &a,
                        thread const vec<B, 8> &b0, thread const vec<B, 8> &b1) {
    constexpr auto desc = matmul2d_descriptor(FRAGMENT, 2 * FRAGMENT, FRAGMENT, false, TRANSPOSE,
                                              true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<A, B, C>();
    auto right = op.template get_right_input_cooperative_tensor<A, B, C>();
    auto out =
        op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(left)>,
                                                       remove_addrspace_t<decltype(right)>, C>();
    _Pragma("clang loop unroll(full)") for (short i = 0; i < 8; ++i) left[i] = a[i];
    _Pragma("clang loop unroll(full)") for (short i = 0; i < 16; ++i) {
        const short e = element_of(i);
        right[i] = fragment_of(i) ? b1[e] : b0[e];
        out[i] = fragment_of(i) ? c1[e] : c0[e];
    }
    op.run(left, right, out);
    _Pragma("clang loop unroll(full)") for (short i = 0; i < 16; ++i) {
        if (fragment_of(i))
            c1[element_of(i)] = out[i];
        else
            c0[element_of(i)] = out[i];
    }
}

// The scores of a SIMD group's 16 query rows against a block of up to 32 keys, by FP16 products:
// `queries` are the group's rows, `rows` of them real, and `keys` the block's, `length` of them
// real.
template <int D> struct HalfScores {
    device const half *queries, *keys;
    int q_stride, kv_stride;
    thread const fragment_half *saved = nullptr;

    template <bool CHECK>
    void score(thread fragment_float (&s)[2], int rows, int length, short2 at) const {
        _Pragma("clang loop unroll(full)") for (short part = 0; part < D / FRAGMENT; ++part) {
            const fragment_half a =
                saved ? saved[part]
                      : load_fragment<CHECK>(queries + part * FRAGMENT, q_stride, rows, at);
            const fragment_half b0 =
                load_fragment<CHECK, true>(keys + part * FRAGMENT, kv_stride, length, at);
            const fragment_half b1 = load_fragment<CHECK, true>(
                keys + FRAGMENT * kv_stride + part * FRAGMENT, kv_stride, length - FRAGMENT, at);
            multiply_fragments<true>(s[0], s[1], a, b0, b1);
        }
    }
};

// HalfScores by INT8 products with INT32 accumulation, each score then taking its query's and
// key's scales. Grouped keys have fewer scales per row than queries.
template <int D> struct Int8Scores {
    device const int8_t *queries, *keys;
    device const float *query_scales, *key_scales;
    int q_stride, kv_stride, query_heads, key_heads;

    template <bool CHECK>
    void score(thread fragment_float (&s)[2], int rows, int length, short2 at) const {
        vec<int, 8> products[2] = {0, 0};
        _Pragma("clang loop unroll(full)") for (short part = 0; part < D / FRAGMENT; ++part) {
            const vec<int8_t, 8> a =
                load_fragment<CHECK>(queries + part * FRAGMENT, q_stride, rows, at);
            const vec<int8_t, 8> b0 =
                load_fragment<CHECK, true>(keys + part * FRAGMENT, kv_stride, length, at);
            const vec<int8_t, 8> b1 = load_fragment<CHECK, true>(
                keys + FRAGMENT * kv_stride + part * FRAGMENT, kv_stride, length - FRAGMENT, at);
            multiply_fragments<true, int8_t, int8_t, int>(products[0], products[1], a, b0, b1);
        }
        _Pragma("clang loop unroll(full)") for (short i = 0; i < 2; ++i) {
            const int r = at.y + i * 8;
            const float query = !CHECK || r < rows ? query_scales[r * query_heads] : 0.0f;
            _Pragma("clang loop unroll(full)") for (short f = 0; f < 2; ++f) {
                _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j) {
                    const int key = f * FRAGMENT + at.x + fragment_column(j);
                    const float scale =
                        !CHECK || key < length ? query * key_scales[key * key_heads] : 0.0f;
                    s[f][i * 4 + j] = float(products[f][i * 4 + j]) * scale;
                }
            }
        }
    }
};

// The running softmax of a SIMD group's 16 query rows over the keys seen so far: its output before
// the division, and each of the lane's two rows' reference and total.
template <int D> struct AttentionState {
    fragment_float out[D / FRAGMENT];
    float reference[2] = {-INFINITY, -INFINITY}, total[2] = {0, 0};

    AttentionState() {
        _Pragma("clang loop unroll(full)") for (short f = 0; f < D / FRAGMENT; ++f) out[f] = 0;
    }

    // Takes in a block of up to 32 keys, which `scores` scores against the group's rows, `rows`
    // of them real. `values` point at the block's first, rows `kv_stride` apart, and `length` of
    // them are real. `seen` says whether a (row, key) pair takes part, and `offset` is taken off
    // each of the lane's rows.
    template <bool CHECK, typename Scores, typename Seen>
    void attend(thread const Scores &scores, int rows, device const half *values, int kv_stride,
                int length, float scale_log2, thread const float *offset, Seen seen, short2 at,
                bool pace = true) {
        constexpr int PARTS = D / FRAGMENT;
        // Keep the groups close enough to reuse cached keys and values. No sums are shared.
        if (pace)
            threadgroup_barrier(mem_flags::mem_none);
        fragment_float s[2] = {0, 0};
        scores.template score<CHECK>(s, rows, length, at);

        float maximum[2];
        _Pragma("clang loop unroll(full)") for (short i = 0; i < 2; ++i) {
            maximum[i] = reference[i];
            _Pragma("clang loop unroll(full)") for (short f = 0; f < 2; ++f) {
                _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j) {
                    const int key = f * FRAGMENT + at.x + fragment_column(j);
                    const float x = key < length && seen(at.y + i * 8, key)
                                        ? s[f][i * 4 + j] * scale_log2 - offset[i]
                                        : -INFINITY;
                    s[f][i * 4 + j] = x;
                    maximum[i] = max(maximum[i], x);
                }
            }
            maximum[i] = max(maximum[i], simd_shuffle_xor(maximum[i], 1));
            maximum[i] = max(maximum[i], simd_shuffle_xor(maximum[i], 8));
        }
        _Pragma("clang loop unroll(full)") for (short i = 0; i < 2; ++i) {
            // A row with no key seen yet takes nothing from this block.
            const float shift = maximum[i] == -INFINITY ? 0.0f : maximum[i];
            const float correction = reference[i] == -INFINITY ? 0.0f : exp2(reference[i] - shift);
            float sum = 0;
            _Pragma("clang loop unroll(full)") for (short f = 0; f < 2; ++f) {
                _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j) {
                    const float x = exp2(s[f][i * 4 + j] - shift);
                    s[f][i * 4 + j] = x;
                    sum += x;
                }
            }
            sum += simd_shuffle_xor(sum, 1);
            sum += simd_shuffle_xor(sum, 8);
            total[i] = total[i] * correction + sum;
            reference[i] = maximum[i];
            _Pragma("clang loop unroll(full)") for (short f = 0; f < PARTS; ++f)
                _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j)
                    out[f][i * 4 + j] *= correction;
        }

        _Pragma("clang loop unroll(full)")

            for (short part = 0; part < PARTS; part += 2) {
            _Pragma("clang loop unroll(full)") for (short half_block = 0; half_block < 2;
                                                    ++half_block) {
                device const half *rows_of = values + half_block * FRAGMENT * kv_stride;
                const int left = length - half_block * FRAGMENT;
                const fragment_half b0 =
                    load_fragment<CHECK>(rows_of + part * FRAGMENT, kv_stride, left, at);
                const fragment_half b1 =
                    load_fragment<CHECK>(rows_of + (part + 1) * FRAGMENT, kv_stride, left, at);
                multiply_fragments<false>(out[part], out[part + 1], s[half_block], b0, b1);
            }
        }
    }
};

// A block holds 64 queries of one head. SPLIT assigns each half to a separate threadgroup
// so that two SIMD groups can share cached keys without waiting for two more.
template <bool SPLIT, bool INT8, bool SAVED> inline int query_start(thread uint &group) {
    static_assert(!SPLIT || (!INT8 && SAVED), "split attention needs zero-padded query fragments");
    if constexpr (SPLIT) {
        const int start = (group % 2) * (ATTENTION_QUERIES / 2);
        group /= 2;
        return start;
    }
    return 0;
}

template <int D, bool INT8, bool UNMASKED = false, bool SPLIT = false>
void flash_attention(device half *q, device half *k, device half *v, device float *o,
                     device const int8_t *q8, device const int8_t *k8, device const float *scales,
                     constant uint *p, uint g, uint simd, uint lane) {
    const int count = p[0], heads = p[1], kv_heads = p[2], causal = UNMASKED ? 0 : p[4],
              rows = p[5];
    // Threadgroups take a head's query blocks one after another, so the ones running together
    // read the same keys and values, which then stay in the cache. Taking the heads of one block
    // together instead is far slower.
    const int blocks = (rows + ATTENTION_QUERIES - 1) / ATTENTION_QUERIES;
    const uint groups_per_window = blocks * heads;
    const int start = query_start<SPLIT, INT8, UNMASKED>(g);
    const uint window = g / groups_per_window;
    const size_t query_offset = size_t(window) * rows * heads;
    const size_t key_offset = size_t(window) * count * kv_heads;
    q += query_offset * D;
    o += query_offset * D;
    k += key_offset * D;
    v += key_offset * D;
    if constexpr (INT8) {
        q8 += query_offset * D;
        k8 += key_offset * D;
    }
    g %= groups_per_window;
    const int head = g / blocks, kv_head = head / (heads / kv_heads), block = g % blocks;
    const int row = block * ATTENTION_QUERIES + start;
    if (row >= rows)
        return;
    // A single SIMD group past the end must still meet its neighbours at every barrier.
    const int first = row + simd * FRAGMENT;
    const int mine = rows - first;
    const short2 at = fragment_coord(lane);
    const float scale_log2 = rsqrt(float(D)) * M_LOG2E_F, offset[2] = {0, 0};
    const int q_stride = heads * D, kv_stride = kv_heads * D;
    device const half *queries = q + (first * heads + head) * D;
    // Each unmasked query visits every key block. Keep its fragments across the whole sweep.
    fragment_half saved[D / FRAGMENT];
    if constexpr (UNMASKED) {
        _Pragma("clang loop unroll(full)") for (short part = 0; part < D / FRAGMENT; ++part)
            saved[part] = load_fragment<true>(queries + part * FRAGMENT, q_stride, mine, at);
    }
    const int prefix = count - rows;
    const int limit = causal ? min(count, prefix + (block + 1) * ATTENTION_QUERIES) : count;
    AttentionState<D> state;
    for (int base = 0; base < limit; base += ATTENTION_KEYS) {
        device const half *keys = k + (base * kv_heads + kv_head) * D;
        device const half *values = v + (base * kv_heads + kv_head) * D;
        const int length = min(ATTENTION_KEYS, count - base);
        auto seen = [&](int row, int key) { return !causal || base + key <= prefix + first + row; };
        auto attend = [&](thread const auto &scores) {
            const bool pace = !SPLIT || D == 64 || base % (2 * ATTENTION_KEYS) == 0;
            // Saved queries already include zero padding, even in a partial query fragment.
            if (length == ATTENTION_KEYS && (SPLIT || mine >= FRAGMENT))
                state.template attend<false>(scores, mine, values, kv_stride, length, scale_log2,
                                             offset, seen, at, pace);
            else
                state.template attend<true>(scores, mine, values, kv_stride, length, scale_log2,
                                            offset, seen, at, pace);
        };
        if constexpr (INT8)
            attend(Int8Scores<D>{
                q8 + (first * heads + head) * D, k8 + (base * kv_heads + kv_head) * D,
                scales + query_offset + first * heads + head,
                // All query scales precede all key scales, including those of later windows.
                scales + size_t(p[6]) * heads + key_offset + base * kv_heads + kv_head, q_stride,
                kv_stride, heads, kv_heads});
        else
            attend(HalfScores<D>{queries, keys, q_stride, kv_stride, UNMASKED ? saved : nullptr});
    }
    _Pragma("clang loop unroll(full)") for (short i = 0; i < 2; ++i) {
        const int r = at.y + i * 8;
        if (r >= mine)
            continue;
        _Pragma("clang loop unroll(full)") for (short f = 0; f < D / FRAGMENT; ++f)
            _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j)
                o[((first + r) * heads + head) * D + f * FRAGMENT + at.x + fragment_column(j)] =
                    state.out[f][i * 4 + j] / state.total[i];
    }
}

#define ATTENTION(NAME, D, UNMASKED)                                                               \
    [[kernel, max_total_threads_per_threadgroup(128)]] void mpp_attention_##NAME(                  \
        device half *q [[buffer(0)]], device half *k [[buffer(1)]], device half *v [[buffer(2)]],  \
        device float *o [[buffer(3)]], constant uint *p [[buffer(4)]],                             \
        uint g [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],     \
        uint lane [[thread_index_in_simdgroup]]) {                                                 \
        flash_attention<D, false, UNMASKED>(q, k, v, o, nullptr, nullptr, nullptr, p, g, simd,     \
                                            lane);                                                 \
    }
ATTENTION(64, 64, false)
ATTENTION(96, 96, false)
ATTENTION(128, 128, false)
// Keep the original register footprint on GPUs without Neural Accelerators.
ATTENTION(unmasked_64, 64, !FRAGMENT_PAIRS)
ATTENTION(unmasked_128, 128, !FRAGMENT_PAIRS)
#undef ATTENTION

#if !FRAGMENT_PAIRS
[[kernel, max_total_threads_per_threadgroup(64)]] void mpp_attention_unmasked_128_split(
    device half *q [[buffer(0)]], device half *k [[buffer(1)]], device half *v [[buffer(2)]],
    device float *o [[buffer(3)]], constant uint *p [[buffer(4)]],
    uint g [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    flash_attention<128, false, true, true>(q, k, v, o, nullptr, nullptr, nullptr, p, g, simd,
                                            lane);
}

[[kernel, max_total_threads_per_threadgroup(64)]] void mpp_attention_unmasked_64_split(
    device half *q [[buffer(0)]], device half *k [[buffer(1)]], device half *v [[buffer(2)]],
    device float *o [[buffer(3)]], constant uint *p [[buffer(4)]],
    uint g [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    flash_attention<64, false, true, true>(q, k, v, o, nullptr, nullptr, nullptr, p, g, simd, lane);
}
#endif

// mpp_attention_128 with the scores of INT8 queries and keys, one scale a token and head.
[[kernel, max_total_threads_per_threadgroup(128)]] void mpp_attention_int8_128(
    device half *q [[buffer(0)]], device half *k [[buffer(1)]], device half *v [[buffer(2)]],
    device float *o [[buffer(3)]], device const int8_t *q8 [[buffer(4)]],
    device const int8_t *k8 [[buffer(5)]], device const float *scales [[buffer(6)]],
    constant uint *p [[buffer(7)]], uint g [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    flash_attention<128, true>(q, k, v, o, q8, k8, scales, p, g, simd, lane);
}

// Block-sparse attention on the matrix units over heads of 128, the last step of Sol-Attn and VSA
// (see ops.metal). Both halves of a query tile follow the same routes. Sol-Attn centres the keys by
// their mean, which a row takes off its scores, and merges the pooled tail at the end. Gated VSA
// adds the gate times the coarse output.
//
// Parameters: tiles, heads, the method (0 for Sol-Attn, 1 for VSA), whether VSA is gated, and the
// scale in log2 units.
template <bool INT8, bool SAVE_QUERIES = false, bool SPLIT = false>
void sparse_attention(device half *q, device half *k, device half *v, device float *o,
                      device const uint *starts, device const uint *lengths,
                      device const ushort *routes, device const uint *counts,
                      device const float *tails, device const float *key_mean,
                      device const float *gate, device const int8_t *q8, device const int8_t *k8,
                      device const float *scales, constant uint *p, uint g, uint simd, uint lane) {
    constexpr int D = 128, TAIL = D + 2;
    const int tiles = p[0], heads = p[1], gated = p[3];
    const bool sol = p[2] == 0;
    const float scale_log2 = as_type<float>(p[4]);
    const int start = query_start<SPLIT, INT8, SAVE_QUERIES>(g);
    const int tile = g % tiles, head = g / tiles, index = g;
    if (uint(start) >= lengths[tile])
        return;
    const int row = start + int(simd) * FRAGMENT;
    const int first = starts[tile] + row;
    const int mine = int(lengths[tile]) - row;
    const short2 at = fragment_coord(lane);
    const int stride = heads * D;
    device const half *queries = q + (first * heads + head) * D;

    float offset[2] = {0, 0};
    for (short i = 0; i < 2 && sol; ++i) {
        const int r = at.y + i * 8;
        if (r >= mine)
            continue;
        for (int d = 0; d < D; ++d)
            offset[i] += float(queries[r * stride + d]) * key_mean[head * D + d];
        offset[i] *= scale_log2;
    }

    // Each query tile visits every routed key block. Keep its fragments in registers across the
    // sweep on GPUs with Neural Accelerators, matching mpp_attention_unmasked_128.
    fragment_half saved[D / FRAGMENT];
    if constexpr (!INT8 && SAVE_QUERIES) {
        _Pragma("clang loop unroll(full)") for (short part = 0; part < D / FRAGMENT; ++part)
            saved[part] = load_fragment<true>(queries + part * FRAGMENT, stride, mine, at);
    }

    AttentionState<D> state;
    device const ushort *route = routes + index * tiles;
    for (int entry = 0; entry < int(counts[index]); ++entry) {
        const int base = starts[route[entry]], length = lengths[route[entry]];
        for (int block = 0; block < length; block += ATTENTION_KEYS) {
            const int at_key = ((base + block) * heads + head) * D;
            const int keys = min(ATTENTION_KEYS, length - block);
            auto seen = [](int, int) { return true; };
            auto attend = [&](thread const auto &scores) {
                const bool pace = !SPLIT || block == 0;
                if (keys == ATTENTION_KEYS && (SPLIT || mine >= FRAGMENT))
                    state.template attend<false>(scores, mine, v + at_key, stride, keys, scale_log2,
                                                 offset, seen, at, pace);
                else
                    state.template attend<true>(scores, mine, v + at_key, stride, keys, scale_log2,
                                                offset, seen, at, pace);
            };
            if constexpr (INT8)
                attend(Int8Scores<D>{q8 + (first * heads + head) * D, k8 + at_key,
                                     scales + first * heads + head,
                                     scales + (int(p[5]) + base + block) * heads + head, stride,
                                     stride, heads, heads});
            else
                attend(HalfScores<D>{queries, k + at_key, stride, stride,
                                     SAVE_QUERIES ? saved : nullptr});
        }
    }

    // Each row's weights for the routed keys and the pooled tail, worked out once. The loops
    // are unrolled so the output fragments stay in registers: indexing them at run time here puts
    // them in memory for the whole kernel, which made it far slower.
    device const float *tail = tails + index * TAIL;
    float routed[2], pooled[2];
    _Pragma("clang loop unroll(full)") for (short i = 0; i < 2; ++i) {
        if (sol) {
            const float merged = max(state.reference[i], tail[D]);
            const float inverse = 1.0f / (state.total[i] * exp2(state.reference[i] - merged) +
                                          tail[D + 1] * exp2(tail[D] - merged));
            routed[i] = exp2(state.reference[i] - merged) * inverse;
            pooled[i] = exp2(tail[D] - merged) * inverse;
        } else {
            routed[i] = 1.0f / state.total[i];
            pooled[i] = gated ? 1.0f : 0.0f;
        }
    }
    _Pragma("clang loop unroll(full)") for (short i = 0; i < 2; ++i) {
        const int r = at.y + i * 8;
        if (r >= mine)
            continue;
        _Pragma("clang loop unroll(full)") for (short f = 0; f < D / FRAGMENT; ++f) {
            _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j) {
                const int d = f * FRAGMENT + at.x + fragment_column(j),
                          out = ((first + r) * heads + head) * D + d;
                const float extra = sol ? tail[d] : gated ? gate[out] * tail[d] : 0.0f;
                o[out] = state.out[f][i * 4 + j] * routed[i] + extra * pooled[i];
            }
        }
    }
}

#define SPARSE_ATTENTION(NAME, THREADS)                                                            \
    [[kernel, max_total_threads_per_threadgroup(THREADS)]] void NAME(                              \
        device half *q [[buffer(0)]], device half *k [[buffer(1)]], device half *v [[buffer(2)]],  \
        device float *o [[buffer(3)]], device const uint *starts [[buffer(4)]],                    \
        device const uint *lengths [[buffer(5)]], device const ushort *routes [[buffer(6)]],       \
        device const uint *counts [[buffer(7)]], device const float *tails [[buffer(8)]],          \
        device const float *key_mean [[buffer(9)]], device const float *gate [[buffer(10)]],       \
        constant uint *p [[buffer(11)]], uint g [[threadgroup_position_in_grid]],                  \
        uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {   \
        sparse_attention<false, !FRAGMENT_PAIRS, THREADS == 64>(                                   \
            q, k, v, o, starts, lengths, routes, counts, tails, key_mean, gate, nullptr, nullptr,  \
            nullptr, p, g, simd, lane);                                                            \
    }
SPARSE_ATTENTION(mpp_sparse_attention_128, 128)
#if !FRAGMENT_PAIRS
SPARSE_ATTENTION(mpp_sparse_attention_128_split, 64)
#endif
#undef SPARSE_ATTENTION

// mpp_sparse_attention_128 with the scores of INT8 queries and keys, one scale a token and head.
// Parameters: those of mpp_sparse_attention_128, and the tokens.
[[kernel, max_total_threads_per_threadgroup(128)]] void mpp_sparse_attention_int8_128(
    device half *q [[buffer(0)]], device half *k [[buffer(1)]], device half *v [[buffer(2)]],
    device float *o [[buffer(3)]], device const uint *starts [[buffer(4)]],
    device const uint *lengths [[buffer(5)]], device const ushort *routes [[buffer(6)]],
    device const uint *counts [[buffer(7)]], device const float *tails [[buffer(8)]],
    device const float *key_mean [[buffer(9)]], device const float *gate [[buffer(10)]],
    device const int8_t *q8 [[buffer(11)]], device const int8_t *k8 [[buffer(12)]],
    device const float *scales [[buffer(13)]], constant uint *p [[buffer(14)]],
    uint g [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    sparse_attention<true>(q, k, v, o, starts, lengths, routes, counts, tails, key_mean, gate, q8,
                           k8, scales, p, g, simd, lane);
}

// The INT8 product of packed rows and a ConvRot layer's INT8 weights, C = A · Bᵀ, finished as
// packed_product finishes its own, after MLX's GEMM for the Neural Accelerators. A threadgroup
// takes 128 × 128 outputs, and each of its eight SIMD groups 64 × 32 of them, kept in its registers
// as INT32 fragments of the matrix units' cooperative tensors. A group reads its rows and weights
// straight from memory, and the groups take each 256 of the depth together, so that what one reads
// is in the cache for the others. Threadgroups go down bands of p[5] row tiles, as packed_product's
// do.
//
// Against packed_product, which shares one product among four SIMD groups, this is faster at both a
// DiT block's and a video VAE tile's shapes, and the product alone reaches most of the rate the
// matrix units run INT8 products at.
constant constexpr int PRODUCT_TILE = 128, PRODUCT_DEPTH = 256;
constant constexpr int PRODUCT_GROUP_ROWS = 64, PRODUCT_GROUP_COLS = 32;
constant constexpr int PRODUCT_FRAGMENT_ROWS = PRODUCT_GROUP_ROWS / FRAGMENT;
constant constexpr int PRODUCT_FRAGMENT_COLS = PRODUCT_GROUP_COLS / FRAGMENT;

// The depth [begin, end) of a SIMD group's product: `a` and `b` at its first row and weight row,
// `rows` and `cols` of them real.
template <bool CHECK>
void product_depth(thread vec<int, 8> (&acc)[PRODUCT_FRAGMENT_ROWS][PRODUCT_FRAGMENT_COLS],
                   device const int8_t *a, device const int8_t *b, int K, int rows, int cols,
                   int begin, int end, short2 at, int weight_step) {
    for (int k = begin; k < end; k += FRAGMENT) {
        vec<int8_t, 8> left[PRODUCT_FRAGMENT_ROWS], right[PRODUCT_FRAGMENT_COLS];
        _Pragma("clang loop unroll(full)") for (short m = 0; m < PRODUCT_FRAGMENT_ROWS; ++m)
            left[m] = load_block<CHECK, false, int8_t>(a + m * FRAGMENT * K + k, K,
                                                       rows - m * FRAGMENT, K - k, at);
        _Pragma("clang loop unroll(full)") for (short n = 0; n < PRODUCT_FRAGMENT_COLS; ++n)
            right[n] = load_block<CHECK, true, int8_t>(b + n * weight_step * K + k, K,
                                                       cols - n * FRAGMENT, K - k, at);
        _Pragma("clang loop unroll(full)") for (short m = 0; m < PRODUCT_FRAGMENT_ROWS; ++m)
            _Pragma("clang loop unroll(full)") for (short n = 0; n < PRODUCT_FRAGMENT_COLS; n += 2)
                multiply_fragments<true, int8_t, int8_t, int>(acc[m][n], acc[m][n + 1], left[m],
                                                              right[n], right[n + 1]);
    }
}

#if MMH3_INT8_DEPTH_32 && !FRAGMENT_PAIRS
// For the transposed right operand the two column fragments are adjacent within each
// depth, so the second depth starts at element 16. The runtime checks this lane layout.
void paired_depth_product(thread vec<int, 8> &c0, thread vec<int, 8> &c1,
                          thread const vec<int8_t, 8> &a0, thread const vec<int8_t, 8> &a1,
                          thread const vec<int8_t, 8> &b0, thread const vec<int8_t, 8> &b1,
                          thread const vec<int8_t, 8> &b2, thread const vec<int8_t, 8> &b3) {
    constexpr auto desc = matmul2d_descriptor(FRAGMENT, 2 * FRAGMENT, 2 * FRAGMENT, false, true,
                                              true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
    auto right = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int>();
    auto out =
        op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(left)>,
                                                       remove_addrspace_t<decltype(right)>, int>();
    _Pragma("clang loop unroll(full)") for (short i = 0; i < 8; ++i) {
        left[i] = a0[i];
        left[8 + i] = a1[i];
        right[i] = b0[i];
        right[8 + i] = b1[i];
        right[16 + i] = b2[i];
        right[24 + i] = b3[i];
        out[i] = c0[i];
        out[8 + i] = c1[i];
    }
    op.run(left, right, out);
    _Pragma("clang loop unroll(full)") for (short i = 0; i < 8; ++i) {
        c0[i] = out[i];
        c1[i] = out[8 + i];
    }
}

// Only the last 16-row fragment of a short product can be partial. Keep the
// other loads unchecked, even on the short path, so they can be vectorised.
template <bool SHORT, short COUNT>
vec<int8_t, 8> product_left(device const int8_t *a, int K, short m, int rows, short2 at) {
    const device int8_t *src = a + m * FRAGMENT * K;
    if (SHORT && m == COUNT - 1)
        return load_fragment<true, false, int8_t>(src, K, rows - m * FRAGMENT, at);
    return load_fragment<false, false, int8_t>(src, K, 0, at);
}

template <bool SHORT, short COUNT>
void product_paired_depth(thread vec<int, 8> (&acc)[PRODUCT_FRAGMENT_ROWS][PRODUCT_FRAGMENT_COLS],
                          device const int8_t *a, device const int8_t *b, int K, short2 at,
                          int weight_step, int rows) {
    static_assert(PRODUCT_FRAGMENT_COLS == 2, "a depth product pairs two column fragments");
    static_assert(PRODUCT_DEPTH % (2 * FRAGMENT) == 0, "a whole depth pairs fragments");
    _Pragma("clang loop unroll_count(2)") for (int k = 0; k < PRODUCT_DEPTH; k += 2 * FRAGMENT) {
        vec<int8_t, 8> left0[COUNT], right0[PRODUCT_FRAGMENT_COLS];
        _Pragma("clang loop unroll(full)") for (short m = 0; m < COUNT; ++m) left0[m] =
            product_left<SHORT, COUNT>(a + k, K, m, rows, at);
        _Pragma("clang loop unroll(full)") for (short n = 0; n < PRODUCT_FRAGMENT_COLS; ++n)
            right0[n] = load_block<false, true, int8_t>(b + n * weight_step * K + k, K, 0, 0, at);
        vec<int8_t, 8> left1[COUNT], right1[PRODUCT_FRAGMENT_COLS];
        _Pragma("clang loop unroll(full)") for (short m = 0; m < COUNT; ++m) left1[m] =
            product_left<SHORT, COUNT>(a + k + FRAGMENT, K, m, rows, at);
        _Pragma("clang loop unroll(full)") for (short n = 0; n < PRODUCT_FRAGMENT_COLS;
                                                ++n) right1[n] =
            load_block<false, true, int8_t>(b + n * weight_step * K + k + FRAGMENT, K, 0, 0, at);
        _Pragma("clang loop unroll(full)") for (short m = 0; m < COUNT; ++m) paired_depth_product(
            acc[m][0], acc[m][1], left0[m], left1[m], right0[0], right0[1], right1[0], right1[1]);
    }
}
#endif

// product_depth<false> over one whole PRODUCT_DEPTH from `a` and `b`, which point at its start.
// With the depth's length known and the offsets taken from its own start, the compiler keeps the
// loads' addresses simple and overlaps loads with the preceding products.
template <bool SHORT>
void product_whole_depth(thread vec<int, 8> (&acc)[PRODUCT_FRAGMENT_ROWS][PRODUCT_FRAGMENT_COLS],
                         device const int8_t *a, device const int8_t *b, int K, short2 at,
                         int weight_step, int rows) {
#if MMH3_INT8_DEPTH_32 && !FRAGMENT_PAIRS
    static_assert(PRODUCT_FRAGMENT_ROWS == 4, "a short product takes up to four row fragments");
    if constexpr (!SHORT) {
        product_paired_depth<false, PRODUCT_FRAGMENT_ROWS>(acc, a, b, K, at, weight_step, rows);
    } else if (rows <= FRAGMENT) {
        product_paired_depth<true, 1>(acc, a, b, K, at, weight_step, rows);
    } else if (rows <= 2 * FRAGMENT) {
        product_paired_depth<true, 2>(acc, a, b, K, at, weight_step, rows);
    } else if (rows <= 3 * FRAGMENT) {
        product_paired_depth<true, 3>(acc, a, b, K, at, weight_step, rows);
    } else {
        product_paired_depth<true, PRODUCT_FRAGMENT_ROWS>(acc, a, b, K, at, weight_step, rows);
    }
#else
    _Pragma("clang loop unroll_count(4)") for (int k = 0; k < PRODUCT_DEPTH; k += FRAGMENT) {
        vec<int8_t, 8> left[PRODUCT_FRAGMENT_ROWS], right[PRODUCT_FRAGMENT_COLS];
        _Pragma("clang loop unroll(full)") for (short m = 0; m < PRODUCT_FRAGMENT_ROWS; ++m) {
            if constexpr (SHORT) {
                _Pragma("clang loop unroll(full)") for (short i = 0; i < 2; ++i) {
                    const int r = min(m * FRAGMENT + at.y + i * 8, rows - 1);
                    _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j)
                        left[m][i * 4 + j] = a[r * K + k + at.x + fragment_column(j)];
                }
            } else {
                left[m] = load_block<false, false, int8_t>(a + m * FRAGMENT * K + k, K, 0, 0, at);
            }
        }
        _Pragma("clang loop unroll(full)") for (short n = 0; n < PRODUCT_FRAGMENT_COLS; ++n)
            right[n] = load_block<false, true, int8_t>(b + n * weight_step * K + k, K, 0, 0, at);
        _Pragma("clang loop unroll(full)") for (short m = 0; m < PRODUCT_FRAGMENT_ROWS; ++m)
            _Pragma("clang loop unroll(full)") for (short n = 0; n < PRODUCT_FRAGMENT_COLS; n += 2)
                multiply_fragments<true, int8_t, int8_t, int>(acc[m][n], acc[m][n + 1], left[m],
                                                              right[n], right[n + 1]);
    }
#endif
}

// A LoRA's up projection of its down projection's result `mid`, FP32 products added to a SIMD
// group's outputs. `mid` can pass FP16's largest value, 65504, in the MLPs of the last blocks,
// where it would turn into infinity, and the rank is too small a depth for FP16 to save any time.
template <bool CHECK>
void lora_up(thread fragment_float (&result)[PRODUCT_FRAGMENT_ROWS][PRODUCT_FRAGMENT_COLS],
             device const float *mid, device const half *up, int rank, int row, int col, int rows,
             int cols, short2 at, int weight_step) {
    for (int k = 0; k < rank; k += FRAGMENT) {
        fragment_float down[PRODUCT_FRAGMENT_ROWS], ups[PRODUCT_FRAGMENT_COLS];
        _Pragma("clang loop unroll(full)") for (short m = 0; m < PRODUCT_FRAGMENT_ROWS; ++m)
            down[m] = load_block<CHECK, false, float>(mid + (max(row, 0) + m * FRAGMENT) * rank + k,
                                                      rank, rows - m * FRAGMENT, rank - k, at);
        _Pragma("clang loop unroll(full)") for (short n = 0; n < PRODUCT_FRAGMENT_COLS; ++n)
            ups[n] = load_block<CHECK, true, float>(up + (max(col, 0) + n * weight_step) * rank + k,
                                                    rank, cols - n * FRAGMENT, rank - k, at);
        _Pragma("clang loop unroll(full)") for (short m = 0; m < PRODUCT_FRAGMENT_ROWS; ++m)
            _Pragma("clang loop unroll(full)") for (short n = 0; n < PRODUCT_FRAGMENT_COLS; n += 2)
                multiply_fragments<true, float, float>(result[m][n], result[m][n + 1], down[m],
                                                       ups[n], ups[n + 1]);
    }
}

// A lane may share its last tile with a group shifted back from the edge.
// Pack only consecutive columns it owns. A partial row stride need not align to float4.
inline void store_product(device float *c, size_t dest, int column, int own_col, int N,
                          bool accumulate, bool whole, float4 values) {
    if constexpr (!FRAGMENT_PAIRS) {
        if (whole || (column >= own_col && column + 3 < N)) {
            auto dst = reinterpret_cast<device packed_float4 *>(c + dest);
            *dst = accumulate ? float4(*dst) + values : values;
            return;
        }
    }
    _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j) {
        const int offset = fragment_column(j);
        if (column + offset >= own_col && column + offset < N)
            c[dest + offset] = accumulate ? c[dest + offset] + values[j] : values[j];
    }
}

// With INSIDE, the product of at least PRODUCT_GROUP_ROWS rows and PRODUCT_GROUP_COLS weights and
// a depth of whole PRODUCT_DEPTHs. A group whose outputs run past the last row or column moves back
// until they end there and writes only those of its own outputs it did not move over, so it reads
// whole fragments and the product needs no checked loads, which slow the loop down by a tenth even
// where they never run. With SHORT fewer rows than a group takes are available: repeat the last
// row for lanes that never write, placing all eight groups side by side in the 256-thread entry
// point or one group per threadgroup in the 32-thread split variant.
// Narrow projections such as LoRA down have few column tiles. Give each SIMD group
// its own threadgroup so it can run independently and skip empty columns.
template <bool INSIDE, bool HALVES, bool SHORT, int THREADS>
void int8_product(device int8_t *a, device int8_t *b, device float *c, device const float *scales,
                  device const float *outputs, device const float *bias, device float *mid,
                  device half *up, constant uint *p, uint g, uint simd, uint lane) {
    constexpr bool NARROW = THREADS == 32;
    if constexpr (THREADS == 64) {
        // Adjacent pairs of SIMD groups share the same rows. Each pair can advance
        // through the depth without waiting for the other six groups of the tile.
        simd += (g % 4) * 2;
        g /= 4;
    }
    constexpr int TM = NARROW ? PRODUCT_GROUP_ROWS : PRODUCT_TILE;
    constexpr int TN = NARROW ? PRODUCT_GROUP_COLS : PRODUCT_TILE;
    constexpr int GROUP_COLUMNS = TN / PRODUCT_GROUP_COLS;
    const int M = p[0], N = p[1], K = p[2], rank = p[4];
    const uint flags = p[3];
    const int tiles = (N + TN - 1) / TN;
    if constexpr (SHORT && NARROW) {
        if (g >= uint(tiles))
            return;
    }
    const int row_tiles = (M + TM - 1) / TM, BAND = NARROW ? 1 : max(int(p[5]), 1);
    const int band = g / (BAND * tiles), in_band = g % (BAND * tiles);
    const int band_rows = min(BAND, row_tiles - band * BAND);
    // The group's own first output row and column, and those it reads from.
    constexpr int GROUPS = (TM / PRODUCT_GROUP_ROWS) * GROUP_COLUMNS;
    const int own_row = SHORT ? 0
                              : (band * BAND + in_band % band_rows) * TM +
                                    int(simd / GROUP_COLUMNS) * PRODUCT_GROUP_ROWS;
    const int own_col =
        SHORT ? (int(g) * GROUPS + int(simd)) * PRODUCT_GROUP_COLS
              : (in_band / band_rows) * TN + int(simd % GROUP_COLUMNS) * PRODUCT_GROUP_COLS;
    if constexpr (THREADS == 64) {
        // Only a whole pair can leave before the first barrier.
        if (own_row >= M || own_col - int(simd % 2) * PRODUCT_GROUP_COLS >= N)
            return;
    }
    const int row = INSIDE ? min(own_row, M - PRODUCT_GROUP_ROWS) : own_row;
    const int col = INSIDE || SHORT ? min(own_col, N - PRODUCT_GROUP_COLS) : own_col;
    // A spare SIMD group in a live threadgroup still takes every depth. Its checked loads
    // read nothing, or with INSIDE it reads the last outputs again.
    const int rows = M - row, cols = N - col;
    const short2 at = fragment_coord(lane);

    vec<int, 8> acc[PRODUCT_FRAGMENT_ROWS][PRODUCT_FRAGMENT_COLS];
    _Pragma("clang loop unroll(full)") for (short m = 0; m < PRODUCT_FRAGMENT_ROWS; ++m)
        _Pragma("clang loop unroll(full)") for (short n = 0; n < PRODUCT_FRAGMENT_COLS; ++n)
            acc[m][n] = 0;
    const bool whole =
        INSIDE || (rows >= PRODUCT_GROUP_ROWS && cols >= PRODUCT_GROUP_COLS && K % FRAGMENT == 0);
    // The DiT stores the gates first, followed by the up rows. Pair their fragments at
    // load time so the weights, scales and LoRA can all stay in checkpoint order.
    const int weight_col = HALVES ? col / 2 : col;
    const int weight_step = HALVES ? N / 2 : FRAGMENT;
    device const int8_t *left = a + max(row, 0) * K, *right = b + max(weight_col, 0) * K;
    for (int depth = 0; depth < K; depth += PRODUCT_DEPTH) {
        if constexpr (!NARROW)
            threadgroup_barrier(mem_flags::mem_none);
        if constexpr (INSIDE || SHORT) {
            product_whole_depth<SHORT>(acc, left + depth, right + depth, K, at, weight_step, rows);
            continue;
        }
        const int end = min(depth + PRODUCT_DEPTH, K);
        if (whole)
            product_depth<false>(acc, left, right, K, rows, cols, depth, end, at, weight_step);
        else
            product_depth<true>(acc, left, right, K, rows, cols, depth, end, at, weight_step);
    }

    fragment_float result[PRODUCT_FRAGMENT_ROWS][PRODUCT_FRAGMENT_COLS];
    _Pragma("clang loop unroll(full)") for (short m = 0; m < PRODUCT_FRAGMENT_ROWS; ++m) {
        _Pragma("clang loop unroll(full)") for (short n = 0; n < PRODUCT_FRAGMENT_COLS; ++n) {
            _Pragma("clang loop unroll(full)") for (short i = 0; i < 2; ++i) {
                const int r = row + m * FRAGMENT + at.y + i * 8;
                const float row_scale = r < M ? scales[r] : 0.0f;
                _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j) {
                    const int column = weight_col + n * weight_step + at.x + fragment_column(j);
                    float value = float(acc[m][n][i * 4 + j]) * row_scale;
                    if (column < N) {
                        if (flags & SCALE_OUTPUTS)
                            value *= outputs[column];
                        if (flags & ADD_BIAS)
                            value += bias[column];
                    }
                    result[m][n][i * 4 + j] = value;
                }
            }
        }
    }
    if (flags & ADD_LORA) {
        if (whole && rank % FRAGMENT == 0)
            lora_up<false>(result, mid, up, rank, row, weight_col, rows, cols, at, weight_step);
        else
            lora_up<true>(result, mid, up, rank, row, weight_col, rows, cols, at, weight_step);
    }
    const bool whole_columns = INSIDE && col == own_col;
    if (flags & SWIGLU) {
        // A group's two fragments of columns are 16 gate outputs and their 16 up outputs.
        static_assert(PRODUCT_FRAGMENT_COLS == 2, "a group holds one gate and one up fragment");
        _Pragma("clang loop unroll(full)") for (short m = 0; m < PRODUCT_FRAGMENT_ROWS; ++m) {
            _Pragma("clang loop unroll(full)") for (short i = 0; i < 2; ++i) {
                const int r = row + m * FRAGMENT + at.y + i * 8;
                if (r < own_row || r >= M)
                    continue;
                float4 values;
                _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j) {
                    const float gate = result[m][0][i * 4 + j], up = result[m][1][i * 4 + j];
                    values[j] = gate / (1 + exp(-gate)) * up;
                }
                store_product(c, size_t(r) * (N / 2) + col / 2 + at.x, col + at.x, own_col, N,
                              false, whole_columns, values);
            }
        }
        return;
    }
    _Pragma("clang loop unroll(full)") for (short m = 0; m < PRODUCT_FRAGMENT_ROWS; ++m) {
        _Pragma("clang loop unroll(full)") for (short n = 0; n < PRODUCT_FRAGMENT_COLS; ++n) {
            _Pragma("clang loop unroll(full)") for (short i = 0; i < 2; ++i) {
                const int r = row + m * FRAGMENT + at.y + i * 8;
                if (r < own_row || r >= M)
                    continue;
                float4 values;
                _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j) values[j] =
                    result[m][n][i * 4 + j];
                const int column = col + n * FRAGMENT + at.x;
                store_product(c, size_t(r) * N + column, column, own_col, N,
                              (flags & ACCUMULATE) != 0, whole_columns, values);
            }
        }
    }
}

#define INT8_PRODUCT(NAME, INSIDE, HALVES, SHORT, THREADS)                                         \
    [[kernel, max_total_threads_per_threadgroup(THREADS)]] void NAME(                              \
        device int8_t *a [[buffer(0)]], device int8_t *b [[buffer(1)]],                            \
        device float *c [[buffer(2)]], device const float *scales [[buffer(3)]],                   \
        device const float *outputs [[buffer(4)]], device const float *bias [[buffer(5)]],         \
        device float *mid [[buffer(6)]], device half *up [[buffer(7)]],                            \
        constant uint *p [[buffer(8)]], uint g [[threadgroup_position_in_grid]],                   \
        uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {   \
        int8_product<INSIDE, HALVES, SHORT, THREADS>(a, b, c, scales, outputs, bias, mid, up, p,   \
                                                     g, simd, lane);                               \
    }
INT8_PRODUCT(mpp_int8, false, false, false, 256)
INT8_PRODUCT(mpp_int8_inside, true, false, false, 256)
INT8_PRODUCT(mpp_int8_narrow, true, false, false, 32)
INT8_PRODUCT(mpp_int8_halves, false, true, false, 256)
INT8_PRODUCT(mpp_int8_halves_inside, true, true, false, 256)
INT8_PRODUCT(mpp_int8_short, false, false, true, 256)
INT8_PRODUCT(mpp_int8_halves_short, false, true, true, 256)
#if !FRAGMENT_PAIRS
INT8_PRODUCT(mpp_int8_inside_split, true, false, false, 64)
INT8_PRODUCT(mpp_int8_halves_inside_split, true, true, false, 64)
INT8_PRODUCT(mpp_int8_short_split, false, false, true, 32)
INT8_PRODUCT(mpp_int8_halves_short_split, false, true, true, 32)
#endif
#undef INT8_PRODUCT

// A planar head keeps dimensions lane + {0, 32, 64, 96} in one lane. In the first 96
// dimensions each rotary partner is 48 places away, always in the opposite 16-lane half.
// Exchange all three partners before overwriting any of their source registers.
inline void rotate_48(thread float *x, device const float *angles, uint lane) {
    const float a = x[0], b = x[1], c = x[2];
    const float3 partners = simd_shuffle_xor(lane < 16 ? float3(c, a, b) : float3(b, c, a), 16);
    const float first = angles[lane], middle = angles[lane < 16 ? lane + 32 : lane - 16];
    const float last = angles[lane + 16];
    x[0] = a * cos(first) - partners.x * sin(first);
    x[1] = lane < 16 ? b * cos(middle) - partners.y * sin(middle)
                     : partners.y * sin(middle) + b * cos(middle);
    x[2] = partners.z * sin(last) + c * cos(last);
}

// A 64-wide head keeps dimensions lane + {0, 32} in one lane. With 24 rotary pairs the
// partner of each low lane is 24 places away: in x[0] of lane + 24 for lanes 0..7, and in
// x[1] of lane - 8 for lanes 8..23.
inline void rotate_24(thread float *x, device const float *angles, uint lane) {
    constexpr uint PAIRS = 24;
    const float partner = simd_shuffle(lane < PAIRS ? x[1] : x[0], ushort((lane + PAIRS) % 32));
    float second = 0.0f;
    if (lane < PAIRS) {
        const float angle = angles[lane];
        const float a = x[0], cs = cos(angle), sn = sin(angle);
        x[0] = a * cs - partner * sn;
        second = a * sn + partner * cs;
    }
    const float value = simd_shuffle(second, ushort((lane + 32 - PAIRS) % 32));
    if (lane >= PAIRS)
        x[0] = value;
    if (lane + 32 < 2 * PAIRS)
        x[1] = value;
}

// DiT stores [3, heads, 128]. DWD and the video VAE store [heads, 3, 64], so a 128-column
// tile holds two adjacent heads of the sequence Q0 K0 V0 Q1 K1 V1, while the split 64-column
// tile holds one head alone.
template <bool PER_HEAD, int ROW_GROUPS>
void qkv_product(
    device int8_t *a, device int8_t *b, device const float *scales, device const float *outputs,
    device const float *bias, device float *mid, device half *up, device const float *q_norm,
    device const float *k_norm, device const float *angles, device half *q, device half *k,
    device half *v, constant uint *p,
    threadgroup float (&head_tile)[ROW_GROUPS][FRAGMENT][PER_HEAD && ROW_GROUPS == 1 ? 64 : 128],
    uint g, uint simd, uint lane) {
    constexpr int TILE_WIDTH = PER_HEAD && ROW_GROUPS == 1 ? 64 : PRODUCT_TILE;
    constexpr int GROUP_COLUMNS = TILE_WIDTH / PRODUCT_GROUP_COLS;
    constexpr int ROWS = FRAGMENT / GROUP_COLUMNS;
    constexpr int DIM = PER_HEAD ? 64 : 128, PER_TILE = TILE_WIDTH / DIM;

    const int M = int(p[0]), columns = int(p[1]), K = int(p[2]), rank = int(p[4]);
    const uint flags = p[3];
    const int N = 3 * columns * 128;
    const int tiles = N / TILE_WIDTH;
    // Both hosts count 128-row tiles. Keep each band the same height, but move any unused
    // half-tiles to the end so active groups stay contiguous in the last band.
    constexpr int GROUP_HEIGHT = PRODUCT_GROUP_ROWS * ROW_GROUPS;
    const int row_tiles = (M + GROUP_HEIGHT - 1) / GROUP_HEIGHT;
    const int BAND = max(int(p[5]), 1) * (PRODUCT_TILE / GROUP_HEIGHT);
    if (ROW_GROUPS == 1 && g >= uint(row_tiles) * uint(tiles))
        return;
    const int band = int(g) / (BAND * tiles), in_band = int(g) % (BAND * tiles);
    const int band_rows = min(BAND, row_tiles - band * BAND);
    const int col_tile = in_band / band_rows;
    const int heads = columns * (128 / DIM);
    const int row_group = int(simd / GROUP_COLUMNS), col_group = int(simd % GROUP_COLUMNS);
    const int own_row =
        (band * BAND + in_band % band_rows) * GROUP_HEIGHT + row_group * PRODUCT_GROUP_ROWS;
    const int col = col_tile * TILE_WIDTH + col_group * PRODUCT_GROUP_COLS;
    const int row = min(own_row, M - PRODUCT_GROUP_ROWS);
    const int rows = M - row, cols = N - col;
    const short2 at = fragment_coord(lane);

    vec<int, 8> acc[PRODUCT_FRAGMENT_ROWS][PRODUCT_FRAGMENT_COLS];
    _Pragma("clang loop unroll(full)") for (short m = 0; m < PRODUCT_FRAGMENT_ROWS; ++m)
        _Pragma("clang loop unroll(full)") for (short n = 0; n < PRODUCT_FRAGMENT_COLS; ++n)
            acc[m][n] = 0;
    device const int8_t *left = a + max(row, 0) * K, *right = b + col * K;
    // Each SIMD group owns its sums. Pacing independent loads for cache reuse slows
    // split QKV tiles on consecutive fragments. The first shared data is head_tile below.
    for (int depth = 0; depth < K; depth += PRODUCT_DEPTH) {
        if constexpr ((PER_HEAD && ROW_GROUPS == 2) || FRAGMENT_PAIRS)
            threadgroup_barrier(mem_flags::mem_none);
        product_whole_depth<false>(acc, left + depth, right + depth, K, at, FRAGMENT, rows);
    }

    fragment_float result[PRODUCT_FRAGMENT_ROWS][PRODUCT_FRAGMENT_COLS];
    _Pragma("clang loop unroll(full)") for (short m = 0; m < PRODUCT_FRAGMENT_ROWS; ++m) {
        _Pragma("clang loop unroll(full)") for (short n = 0; n < PRODUCT_FRAGMENT_COLS; ++n) {
            _Pragma("clang loop unroll(full)") for (short i = 0; i < 2; ++i) {
                const int r = row + m * FRAGMENT + at.y + i * 8;
                const float row_scale = r < M ? scales[r] : 0.0f;
                _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j) {
                    const int column = col + n * FRAGMENT + at.x + fragment_column(j);
                    float value = float(acc[m][n][i * 4 + j]) * row_scale;
                    if (flags & SCALE_OUTPUTS)
                        value *= outputs[column];
                    if (flags & ADD_BIAS)
                        value += bias[column];
                    result[m][n][i * 4 + j] = value;
                }
            }
        }
    }
    if (flags & ADD_LORA) {
        if (rank % FRAGMENT == 0)
            lora_up<false>(result, mid, up, rank, row, col, rows, cols, at, FRAGMENT);
        else
            lora_up<true>(result, mid, up, rank, row, col, rows, cols, at, FRAGMENT);
    }

    // A single-head tile can contain V alone and skip the exchange in threadgroup memory.
    if (PER_TILE == 1 && (PER_HEAD ? col_tile % 3 == 2 : col_tile >= 2 * columns)) {
        const int head = PER_HEAD ? col_tile / 3 : col_tile - 2 * columns;
        _Pragma("clang loop unroll(full)") for (short m = 0; m < PRODUCT_FRAGMENT_ROWS; ++m) {
            _Pragma("clang loop unroll(full)") for (short n = 0; n < PRODUCT_FRAGMENT_COLS; ++n) {
                _Pragma("clang loop unroll(full)") for (short i = 0; i < 2; ++i) {
                    const int r = row + m * FRAGMENT + at.y + i * 8;
                    if (r >= own_row && r < M) {
                        const size_t base = (size_t(r) * size_t(heads) + size_t(head)) * DIM;
                        _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j) {
                            const int d = col_group * PRODUCT_GROUP_COLS + n * FRAGMENT + at.x +
                                          fragment_column(j);
                            v[base + size_t(d)] = half(result[m][n][i * 4 + j]);
                        }
                    }
                }
            }
        }
        return;
    }

    const uint pairs = p[6];
    const float epsilon = as_type<float>(p[7]);
    for (short m = 0; m < PRODUCT_FRAGMENT_ROWS; ++m) {
        _Pragma("clang loop unroll(full)") for (short n = 0; n < PRODUCT_FRAGMENT_COLS; ++n) {
            _Pragma("clang loop unroll(full)") for (short i = 0; i < 2; ++i) {
                const int local_r = at.y + i * 8;
                _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j) {
                    const int local_c =
                        col_group * PRODUCT_GROUP_COLS + n * FRAGMENT + at.x + fragment_column(j);
                    head_tile[row_group][local_r][local_c] = result[m][n][i * 4 + j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int rr = 0; rr < ROWS * PER_TILE; ++rr) {
            const int local_r = col_group * ROWS + rr / PER_TILE;
            const int r = row + m * FRAGMENT + local_r;
            if (r < own_row || r >= M)
                continue;

            const int part = rr % PER_TILE;
            const int segment = col_tile * PER_TILE + part;
            const int tensor = PER_HEAD ? segment % 3 : segment / heads;
            const int head = PER_HEAD ? segment / 3 : segment % heads;
            threadgroup float *values = head_tile[row_group][local_r] + part * DIM;
            float x[DIM / 32], squares = 0.0f;
            // Keep the accumulation order of attention_inputs. Reassociating the two
            // squares of a 64-wide head can change an FP16 result at a rounding boundary.
            for (uint c = 0; c < DIM / 32; ++c) {
                x[c] = values[lane + c * 32];
                squares += x[c] * x[c];
            }
            if (tensor != 2) {
                const float inverse = rsqrt(simd_sum(squares) / float(DIM) + epsilon);
                device const float *weight = tensor == 0 ? q_norm : k_norm;
                for (uint c = 0; c < DIM / 32; ++c)
                    x[c] *= inverse * weight[lane + c * 32];
                if (!PER_HEAD && ROW_GROUPS == 1 && pairs == 48) {
                    rotate_48(x, angles + size_t(r) * 48, lane);
                } else if (PER_HEAD && ROW_GROUPS == 1 && pairs == 24) {
                    rotate_24(x, angles + size_t(r) * 24, lane);
                } else if (pairs) {
                    for (uint c = 0; c < DIM / 32; ++c)
                        values[lane + c * 32] = x[c];
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint c = 0; c < DIM / 32; ++c) {
                        const uint d = lane + c * 32, pair = d % pairs;
                        if (d >= 2 * pairs)
                            continue;
                        const float angle = angles[size_t(r) * size_t(pairs) + pair];
                        const float first = values[pair], second = values[pair + pairs];
                        x[c] = d < pairs ? first * cos(angle) - second * sin(angle)
                                         : first * sin(angle) + second * cos(angle);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            device half *out = tensor == 0 ? q : tensor == 1 ? k : v;
            const size_t base = (size_t(r) * size_t(heads) + size_t(head)) * DIM;
            for (uint c = 0; c < DIM / 32; ++c)
                out[base + lane + c * 32] = half(x[c]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define QKV_PRODUCT(NAME, PER_HEAD, ROW_GROUPS)                                                    \
    [[                                                                                             \
        kernel,                                                                                    \
        max_total_threads_per_threadgroup((PER_HEAD && ROW_GROUPS == 1 ? 64 : 128) * ROW_GROUPS)   \
    ]] void                                                                                        \
    NAME(device int8_t *a [[buffer(0)]], device int8_t *b [[buffer(1)]],                           \
         device const float *scales [[buffer(2)]], device const float *outputs [[buffer(3)]],      \
         device const float *bias [[buffer(4)]], device float *mid [[buffer(5)]],                  \
         device half *up [[buffer(6)]], device const float *q_norm [[buffer(7)]],                  \
         device const float *k_norm [[buffer(8)]], device const float *angles [[buffer(9)]],       \
         device half *q [[buffer(10)]], device half *k [[buffer(11)]],                             \
         device half *v [[buffer(12)]], constant uint *p [[buffer(13)]],                           \
         uint g [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],    \
         uint lane [[thread_index_in_simdgroup]]) {                                                \
        threadgroup float head_tile[ROW_GROUPS][FRAGMENT][PER_HEAD && ROW_GROUPS == 1 ? 64 : 128]; \
        qkv_product<PER_HEAD, ROW_GROUPS>(a, b, scales, outputs, bias, mid, up, q_norm, k_norm,    \
                                          angles, q, k, v, p, head_tile, g, simd, lane);           \
    }
QKV_PRODUCT(mpp_int8_qkv_inside, false, 2)
QKV_PRODUCT(mpp_int8_qkv_per_head_64, true, 2)
#if !FRAGMENT_PAIRS
QKV_PRODUCT(mpp_int8_qkv_inside_split, false, 1)
QKV_PRODUCT(mpp_int8_qkv_per_head_64_split, true, 1)
#endif
#undef QKV_PRODUCT

// A convolution of the video VAE's encoder as a product over im2col rows that are never written:
// each SIMD group reads the taps of its output pixels straight from the FP16 activation
// [sequences, frames, height, width, channels], so the nine or twenty-seven columns of every pixel
// come from the cache rather than from memory. A tap reflects its pixel at the edges, one pixel on
// each side at stride one and one after the input at stride two, and reads zeros before the first
// frame of its sequence, the reference's causal padding. The weights are FP16 [outputs, (kt, ky,
// kx, channel)], and the products accumulate in FP32.
//
// A threadgroup takes 128 × 128 outputs and each of its eight SIMD groups 64 × 32 of them, as
// int8_product does. Rows and weights past the end are read at the last one and never written, so
// the loads need no checks.
//
// p: rows, outputs, channels, input frames, height and width, output frames, height and width,
// kernel, temporal taps, stride, temporal stride, whether to add `residual`, which is [rows,
// outputs] like the output, and whether to pad with zeros: three centered taps that read zeros
// past every edge of the input, in time and in space, as a Conv3d with padding one does.
template <int THREADS>
void video_convolution(device const half *x, device const half *w, device const float *bias,
                       device const half *residual, device half *y, constant uint *p, uint g,
                       uint simd, uint lane) {
    static_assert(THREADS == 256 || (THREADS == 64 && !FRAGMENT_PAIRS),
                  "split video convolution needs consecutive fragments");
    if constexpr (THREADS == 64) {
        simd += (g % 4) * 2;
        g /= 4;
    }
    constexpr int GROUP_COLUMNS = PRODUCT_TILE / PRODUCT_GROUP_COLS;
    const int M = p[0], N = p[1], C = p[2];
    const int input_frames = p[3], input_height = p[4], input_width = p[5];
    const int output_frames = p[6], output_height = p[7], output_width = p[8];
    const int size = p[9], taps = p[10], stride = p[11], time_stride = p[12];
    const bool add_residual = p[13], zero_padding = p[14];
    const int K = taps * size * size * C, pad = size == 3 && stride == 1 ? 1 : 0;
    const int tiles = (N + PRODUCT_TILE - 1) / PRODUCT_TILE;
    const int row = int(g) / tiles * PRODUCT_TILE + int(simd / GROUP_COLUMNS) * PRODUCT_GROUP_ROWS;
    const int col = int(g) % tiles * PRODUCT_TILE + int(simd % GROUP_COLUMNS) * PRODUCT_GROUP_COLS;
    if constexpr (THREADS == 64) {
        // Only a whole 64x64 pair can leave before the first pacing barrier.
        if (row >= M || col - int(simd % 2) * PRODUCT_GROUP_COLS >= N)
            return;
    }
    const short2 at = fragment_coord(lane);

    // The first input frame of the sequence of each of the lane's rows, and the frame, row and
    // column its first tap reads.
    int first_frame[PRODUCT_FRAGMENT_ROWS][2], frame[PRODUCT_FRAGMENT_ROWS][2];
    int pixel_y[PRODUCT_FRAGMENT_ROWS][2], pixel_x[PRODUCT_FRAGMENT_ROWS][2];
    const int plane = output_height * output_width;
    _Pragma("clang loop unroll(full)") for (short m = 0; m < PRODUCT_FRAGMENT_ROWS; ++m) {
        _Pragma("clang loop unroll(full)") for (short i = 0; i < 2; ++i) {
            const int r = min(row + m * FRAGMENT + at.y + i * 8, M - 1);
            const int sequence_frame = r / plane, pixel = r % plane;
            first_frame[m][i] = sequence_frame / output_frames * input_frames;
            frame[m][i] =
                sequence_frame % output_frames * time_stride - (zero_padding ? taps / 2 : taps - 1);
            pixel_y[m][i] = pixel / output_width * stride - pad;
            pixel_x[m][i] = pixel % output_width * stride - pad;
        }
    }
    // The weight rows a lane reads, those past the last output at the last one: with
    // FRAGMENT_PAIRS its four columns of a fragment, and otherwise its two rows.
    device const half *weights[PRODUCT_FRAGMENT_COLS][4];
    _Pragma("clang loop unroll(full)") for (short n = 0; n < PRODUCT_FRAGMENT_COLS; ++n) {
        _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j) {
            const int output = FRAGMENT_PAIRS ? col + n * FRAGMENT + at.x + fragment_column(j)
                                              : col + n * FRAGMENT + at.y + (j & 1) * 8;
            weights[n][j] = w + min(output, N - 1) * K;
        }
    }

    fragment_float acc[PRODUCT_FRAGMENT_ROWS][PRODUCT_FRAGMENT_COLS];
    _Pragma("clang loop unroll(full)") for (short m = 0; m < PRODUCT_FRAGMENT_ROWS; ++m)
        _Pragma("clang loop unroll(full)") for (short n = 0; n < PRODUCT_FRAGMENT_COLS; ++n)
            acc[m][n] = 0;
    // For a still image the other temporal planes multiply only padding. The upscaler
    // keeps the centre plane and the causal encoder keeps the last one.
    const bool still = input_frames == 1 && output_frames == 1;
    const int first = still ? (zero_padding ? taps / 2 : taps - 1) * size * size : 0;
    const int end = still ? first + size * size : taps * size * size;
    for (int tap = first; tap < end; ++tap) {
        threadgroup_barrier(mem_flags::mem_none);
        const int kt = tap / (size * size), ky = tap / size % size, kx = tap % size;
        // Where each of the lane's rows reads this tap, and whether it is a frame of its sequence
        // rather than the zeros before it.
        device const half *source[PRODUCT_FRAGMENT_ROWS][2];
        bool inside[PRODUCT_FRAGMENT_ROWS][2];
        _Pragma("clang loop unroll(full)") for (short m = 0; m < PRODUCT_FRAGMENT_ROWS; ++m) {
            _Pragma("clang loop unroll(full)") for (short i = 0; i < 2; ++i) {
                const int t = frame[m][i] + kt;
                int sy = pixel_y[m][i] + ky, sx = pixel_x[m][i] + kx;
                if (zero_padding) {
                    inside[m][i] = t >= 0 && t < input_frames && sy >= 0 && sy < input_height &&
                                   sx >= 0 && sx < input_width;
                    sy = clamp(sy, 0, input_height - 1);
                    sx = clamp(sx, 0, input_width - 1);
                } else {
                    sy = sy < 0 ? -sy : (sy >= input_height ? 2 * input_height - 2 - sy : sy);
                    sx = sx < 0 ? -sx : (sx >= input_width ? 2 * input_width - 2 - sx : sx);
                    inside[m][i] = t >= 0;
                }
                source[m][i] =
                    x +
                    ((size_t(first_frame[m][i] + clamp(t, 0, input_frames - 1)) * input_height +
                      sy) *
                         input_width +
                     sx) *
                        C +
                    at.x;
            }
        }
        const int depth = tap * C;
        for (int k = 0; k < C; k += FRAGMENT) {
            fragment_half left[PRODUCT_FRAGMENT_ROWS], right[PRODUCT_FRAGMENT_COLS];
            _Pragma("clang loop unroll(full)") for (short m = 0; m < PRODUCT_FRAGMENT_ROWS; ++m) {
                _Pragma("clang loop unroll(full)") for (short i = 0; i < 2; ++i) {
                    _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j) {
                        const half value = source[m][i][k + fragment_column(j)];
                        left[m][i * 4 + j] = inside[m][i] ? value : half(0);
                    }
                }
            }
            _Pragma("clang loop unroll(full)") for (short n = 0; n < PRODUCT_FRAGMENT_COLS; ++n) {
                _Pragma("clang loop unroll(full)") for (short i = 0; i < 2; ++i) {
                    _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j) {
                        right[n][i * 4 + j] =
                            FRAGMENT_PAIRS ? weights[n][j][depth + k + at.y + i * 8]
                                           : weights[n][i][depth + k + at.x + fragment_column(j)];
                    }
                }
            }
            _Pragma("clang loop unroll(full)") for (short m = 0; m < PRODUCT_FRAGMENT_ROWS; ++m)
                multiply_fragments<true, half, half, float>(acc[m][0], acc[m][1], left[m], right[0],
                                                            right[1]);
        }
    }

    _Pragma("clang loop unroll(full)") for (short m = 0; m < PRODUCT_FRAGMENT_ROWS; ++m) {
        _Pragma("clang loop unroll(full)") for (short n = 0; n < PRODUCT_FRAGMENT_COLS; ++n) {
            _Pragma("clang loop unroll(full)") for (short i = 0; i < 2; ++i) {
                const int r = row + m * FRAGMENT + at.y + i * 8;
                _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j) {
                    const int column = col + n * FRAGMENT + at.x + fragment_column(j);
                    if (r < M && column < N) {
                        float value = acc[m][n][i * 4 + j] + bias[column];
                        if (add_residual)
                            value += float(residual[size_t(r) * N + column]);
                        y[size_t(r) * N + column] = half(value);
                    }
                }
            }
        }
    }
}

#define VIDEO_CONVOLUTION(NAME, THREADS)                                                           \
    [[kernel, max_total_threads_per_threadgroup(THREADS)]] void NAME(                              \
        device const half *x [[buffer(0)]], device const half *w [[buffer(1)]],                    \
        device const float *bias [[buffer(2)]], device const half *residual [[buffer(3)]],         \
        device half *y [[buffer(4)]], constant uint *p [[buffer(5)]],                              \
        uint g [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],     \
        uint lane [[thread_index_in_simdgroup]]) {                                                 \
        video_convolution<THREADS>(x, w, bias, residual, y, p, g, simd, lane);                     \
    }
VIDEO_CONVOLUTION(mpp_video_convolution, 256)
#if !FRAGMENT_PAIRS
VIDEO_CONVOLUTION(mpp_video_convolution_split, 64)
#endif
#undef VIDEO_CONVOLUTION

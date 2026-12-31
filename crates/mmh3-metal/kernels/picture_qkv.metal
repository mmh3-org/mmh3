#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include <metal_tensor>
using namespace metal;
using namespace mpp::tensor_ops;

// Interleaved Q, K and V put a whole head in a product tile. Reassign the tile to one
// SIMD group per row for the same RMS reduction as attention_inputs, without a full FP32 result.
[[kernel, max_total_threads_per_threadgroup(256)]]
void mpp_picture_qkv(device half *a [[buffer(0)]], device half *b [[buffer(1)]],
                     device const float *scales [[buffer(2)]],
                     device const float *bias [[buffer(3)]],
                     device const float *angles [[buffer(4)]], device half *q [[buffer(5)]],
                     device half *k [[buffer(6)]], device half *v [[buffer(7)]],
                     constant uint *p [[buffer(8)]], uint g [[threadgroup_position_in_grid]],
                     uint simd [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 128, TN = 64, GROUPS = 8;
    constexpr uint ADD_BIAS = 2, PAIRS = 16;
    threadgroup float tile[TM][TN];
    const int M = int(p[0]), N = int(p[1]), K = int(p[2]);
    const uint flags = p[3];
    const uint tiles = (uint(N) + TN - 1) / TN, row_tiles = (uint(M) + TM - 1) / TM;
    const uint BAND = max(p[5], 1u);
    const uint band = g / (BAND * tiles), in_band = g % (BAND * tiles);
    const uint band_rows = min(BAND, row_tiles - band * BAND);
    const uint segment = in_band / band_rows;
    const int col = int(segment) * TN;
    const int row = int(band * BAND + in_band % band_rows) * TM;
    const uint heads = uint(N) / (3 * TN);
    const uint kind = segment % 3, head = segment / 3;

    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, true, false);
    tensor<device half, dextents<int, 2>, tensor_inline> A(a, dextents<int, 2>(K, M),
                                                           array<int, 2>{1, K});
    tensor<device half, dextents<int, 2>, tensor_inline> B(b, dextents<int, 2>(K, N),
                                                           array<int, 2>{1, K});
    auto at = A.slice(0, row);
    auto bt = B.slice(0, col);
    matmul2d<desc, execution_simdgroups<GROUPS>> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(at), decltype(bt), float>();
    op.run(at, bt, acc);

#pragma unroll
    for (uint i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i))
            continue;
        auto xy = acc.get_multidimensional_index(i);
        const int r = row + xy[1], n = col + xy[0];
        if (r >= M || n >= N)
            continue;
        float value = float(acc[i]) * scales[r];
        if (flags & ADD_BIAS)
            value += bias[n];
        if (kind == 2)
            v[(size_t(r) * heads + head) * TN + xy[0]] = half(value);
        else
            tile[xy[1]][xy[0]] = value;
    }
    if (kind == 2)
        return;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint spatial_tiles = p[4];
    const float epsilon = as_type<float>(p[6]);
    device half *out = kind == 0 ? q : k;
    for (int rr = int(simd); rr < TM; rr += GROUPS) {
        const int r = row + rr;
        if (r >= M)
            break;
        float lo = tile[rr][lane], hi = tile[rr][lane + 32];
        // Preserve attention_inputs' accumulation order when the compiler contracts a multiply-add.
        float squares = 0;
        squares += lo * lo;
        squares += hi * hi;
        const float inverse = rsqrt(simd_sum(squares) / float(TN) + epsilon);
        lo *= inverse;
        hi *= inverse;

        // All spatial tiles of a token share its angles. Only the first 32 channels rotate.
        const float partner = simd_shuffle_xor(lo, PAIRS);
        const float angle = angles[(uint(r) / spatial_tiles) * PAIRS + lane % PAIRS];
        const float cosine = cos(angle), sine = sin(angle);
        const float first = lane < PAIRS ? lo : partner;
        const float second = lane < PAIRS ? partner : lo;
        const size_t offset = (size_t(r) * heads + head) * TN + lane;
        out[offset] =
            half(lane < PAIRS ? first * cosine - second * sine : first * sine + second * cosine);
        out[offset + 32] = half(hi);
    }
}

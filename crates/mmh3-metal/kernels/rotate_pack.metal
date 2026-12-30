// Metal-only threadgroup specializations of rotate_pack from ops.metal.
// Narrow (256 threads, 1 block/SIMD) keeps cols <= 2,048 in 8 float registers per thread.
// Wide (512 threads, 4 blocks/SIMD) keeps cols <= 16,384 in 32 float registers per thread,
// avoiding the register spills of the 7-block fallback.

kernel void rotate_pack_linear_input_narrow(device const float *x [[buffer(0)]],
                                            device uchar *packed [[buffer(1)]],
                                            device float *scales [[buffer(2)]],
                                            constant uint *p [[buffer(3)]],
                                            uint row [[threadgroup_position_in_grid]],
                                            uint simd [[simdgroup_index_in_threadgroup]],
                                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float maxima[8];
    rotate_pack<8, 1>((device const uchar *)x, packed, scales, row, simd, lane, p[0], p[1], p[2], 0,
                      maxima);
}

kernel void rotate_pack_linear_input_wide(device const float *x [[buffer(0)]],
                                          device uchar *packed [[buffer(1)]],
                                          device float *scales [[buffer(2)]],
                                          constant uint *p [[buffer(3)]],
                                          uint row [[threadgroup_position_in_grid]],
                                          uint simd [[simdgroup_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float maxima[16];
    rotate_pack<16, 4>((device const uchar *)x, packed, scales, row, simd, lane, p[0], p[1], p[2],
                       0, maxima);
}

kernel void rotate_pack_int8_narrow(device const uchar *x [[buffer(0)]],
                                    device uchar *packed [[buffer(1)]],
                                    device float *scales [[buffer(2)]],
                                    constant uint *p [[buffer(3)]],
                                    uint row [[threadgroup_position_in_grid]],
                                    uint simd [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float maxima[8];
    rotate_pack<8, 1>(x, packed + p[2], scales, row, simd, lane, p[0], true, false, p[1], maxima);
}

kernel void rotate_pack_int8_wide(device const uchar *x [[buffer(0)]],
                                  device uchar *packed [[buffer(1)]],
                                  device float *scales [[buffer(2)]],
                                  constant uint *p [[buffer(3)]],
                                  uint row [[threadgroup_position_in_grid]],
                                  uint simd [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float maxima[16];
    rotate_pack<16, 4>(x, packed + p[2], scales, row, simd, lane, p[0], true, false, p[1], maxima);
}

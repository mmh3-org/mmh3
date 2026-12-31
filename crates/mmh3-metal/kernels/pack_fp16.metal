// Keep normalize_row's four live values per thread in the same order. Moving columns
// between threads changes the sum of squares and can round a packed half differently.
kernel void
add_norm_pack_fp16(device const float *x [[buffer(0)]], device const float *delta [[buffer(1)]],
                   device const float *scale [[buffer(2)]], device const float *w [[buffer(3)]],
                   device float *hidden [[buffer(4)]], device half *packed [[buffer(5)]],
                   device float *scales [[buffer(6)]], constant uint *p [[buffer(7)]],
                   uint row [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint width = 1024;
    threadgroup float scratch[8];
    const size_t offset = size_t(row) * width;
    float v[4], squares = 0;
    _Pragma("clang loop unroll(full)") for (uint i = 0; i < 4; ++i) {
        const uint c = tid + i * 256;
        const size_t index = offset + c;
        const float value = x[index] + delta[index] * scale[c];
        hidden[index] = value;
        v[i] = value;
        squares += value * value;
    }
    const float inv = rsqrt(row_sum(squares, scratch, tid) / width + as_type<float>(p[0]));
    float maximum = 0;
    _Pragma("clang loop unroll(full)") for (uint i = 0; i < 4; ++i) {
        const uint c = tid + i * 256;
        v[i] = v[i] * inv * w[c];
        maximum = max(maximum, abs(v[i]));
    }
    maximum = row_max(maximum, scratch, tid);
    const float row_scale = maximum == 0 ? 1.0f : maximum;
    if (tid == 0)
        scales[row] = row_scale;
    _Pragma("clang loop unroll(full)") for (uint i = 0; i < 4; ++i) {
        const uint c = tid + i * 256;
        packed[offset + c] = half(v[i] / row_scale);
    }
}

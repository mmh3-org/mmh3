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

kernel void attention_qwen_inputs(device const float *qkv [[buffer(0)]],
                                  device const float *qw [[buffer(1)]],
                                  device const float *kw [[buffer(2)]],
                                  device const float *angles [[buffer(3)]],
                                  device half *query [[buffer(4)]], device half *key [[buffer(5)]],
                                  device half *value [[buffer(6)]], constant uint *p [[buffer(7)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    const uint rows = p[0], q_heads = p[1], kv_heads = p[2];
    const uint heads = q_heads + 2 * kv_heads;
    const uint simd = tid / 32, lane = tid % 32;
    const uint head = group * 8 + simd;
    if (head >= rows * heads)
        return;
    const uint token = head / heads, part = head % heads;
    device const float *src = qkv + head * 128;
    const float x0 = src[lane], x1 = src[lane + 32], x2 = src[lane + 64], x3 = src[lane + 96];
    if (part >= q_heads + kv_heads) {
        device half *dst = value + (token * kv_heads + part - q_heads - kv_heads) * 128;
        dst[lane] = half(x0);
        dst[lane + 32] = half(x1);
        dst[lane + 64] = half(x2);
        dst[lane + 96] = half(x3);
        return;
    }
    device const float *w = part < q_heads ? qw : kw;
    device half *dst = part < q_heads ? query + (token * q_heads + part) * 128
                                      : key + (token * kv_heads + part - q_heads) * 128;
    // Keep normalize_row's four consecutive SIMD sums in order. Pairing
    // the terms across dimensions first changes the final FP16 rounding.
    const float s0 = simd_sum(x0 * x0);
    const float s1 = simd_sum(x1 * x1);
    const float s2 = simd_sum(x2 * x2);
    const float s3 = simd_sum(x3 * x3);
    float sum = 0;
    sum += s0;
    sum += s1;
    sum += s2;
    sum += s3;
    const float inv = rsqrt(sum / 128.0f + as_type<float>(p[3]));
    const float y0 = x0 * inv * w[lane];
    const float y1 = x1 * inv * w[lane + 32];
    const float y2 = x2 * inv * w[lane + 64];
    const float y3 = x3 * inv * w[lane + 96];
    const float a0 = angles[token * 64 + lane];
    const float a1 = angles[token * 64 + lane + 32];
    const float cos0 = cos(a0), sin0 = sin(a0);
    const float cos1 = cos(a1), sin1 = sin(a1);
    dst[lane] = half(y0 * cos0 - y2 * sin0);
    dst[lane + 32] = half(y1 * cos1 - y3 * sin1);
    dst[lane + 64] = half(y0 * sin0 + y2 * cos0);
    dst[lane + 96] = half(y1 * sin1 + y3 * cos1);
}

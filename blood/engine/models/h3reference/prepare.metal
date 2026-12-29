kernel void h3_reference_blend(device const half *moments [[buffer(0)]],
                               device const uint *mapping [[buffer(1)]],
                               device float *mean [[buffer(2)]],
                               device float *log_scale [[buffer(3)]],
                               constant uint *p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
#ifdef __METAL_VERSION__
    // Host blending rounds each product before the addition.
    #pragma clang fp contract(off)
#endif
    if (i >= p[0])
        return;
    const uint channel = i % 24, pixel = i / 24 % p[1], token = i / 24 / p[1];
    device const uint *entry = mapping + pixel * 5;
    float2 values[3];
    for (uint j = 0; j < 3; ++j) {
        const uint tile = entry[j] / p[2], local_pixel = entry[j] % p[2];
        const uint src = ((tile * p[3] + token) * p[2] + local_pixel) * 48 + channel;
        values[j] = float2(moments[src], moments[src + 24]);
    }
    const float y = as_type<float>(entry[3]), x = as_type<float>(entry[4]);
    const float2 vertical = values[1] * (1.0f - y) + values[0] * y;
    const float2 blended = values[2] * (1.0f - x) + vertical * x;
    const uint dst = channel * p[5] + (p[4] + token) * p[1] + pixel;
    mean[dst] = blended.x;
    log_scale[dst] = 0.5f * clamp(blended.y, -30.0f, 20.0f);
}

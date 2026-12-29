// Fusing the products with the additions can move a value across a half-integer
// and change a byte relative to the host BT.709 conversion.
inline float yuv_luma(float3 rgb) {
#pragma clang fp contract(off)
    return 0.2126f * rgb.r + (1.0f - 0.2126f - 0.0722f) * rgb.g + 0.0722f * rgb.b;
}

inline uchar yuv_byte(float value) {
    return isnan(value) ? 0 : uchar(clamp(round(value), 0.0f, 255.0f));
}

inline bool video_yuv420_block(device const float *rgb, device uchar *bytes, constant uint *p,
                               uint i) {
#pragma clang fp contract(off)
    const uint width = p[0], height = p[1], frames = p[2];
    const size_t plane = size_t(width) * height, count = plane * frames;
    if (i >= count / 4)
        return true;
    const uint frame = i / (plane / 4), block = i % (plane / 4);
    const uint x = 2 * (block % (width / 2)), y = 2 * (block / (width / 2));
    const size_t corner = size_t(y) * width + x;
    device uchar *out = bytes + frame * (plane + plane / 2);
    bool finite = true;
    float3 sum = 0.0f;
    for (uint k = 0; k < 4; ++k) {
        const size_t pos = corner + (k / 2) * width + k % 2;
        const size_t at = frame * plane + pos;
        const float3 value = float3(rgb[at], rgb[count + at], rgb[2 * count + at]);
        finite = finite && all(isfinite(value));
        out[pos] = yuv_byte(16.0f + 219.0f * yuv_luma(value));
        sum += value;
    }
    const float3 mean = sum * 0.25f;
    const float luma = yuv_luma(mean);
    const float cb = (mean.b - luma) / (2.0f * (1.0f - 0.0722f));
    const float cr = (mean.r - luma) / (2.0f * (1.0f - 0.2126f));
    out[plane + block] = yuv_byte(128.0f + 224.0f * cb);
    out[plane + plane / 4 + block] = yuv_byte(128.0f + 224.0f * cr);
    return finite;
}

kernel void video_yuv420(device const float *rgb [[buffer(0)]], device uchar *bytes [[buffer(1)]],
                         constant uint *p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    video_yuv420_block(rgb, bytes, p, i);
}

// Blood rejects non-finite pixels before handing the clip to the encoder or a peer.
kernel void checked_video_yuv420(device const float *rgb [[buffer(0)]],
                                 device uchar *bytes [[buffer(1)]], constant uint *p [[buffer(2)]],
                                 uint i [[thread_position_in_grid]]) {
    if (!video_yuv420_block(rgb, bytes, p, i)) {
        const size_t count = size_t(p[0]) * p[1] * p[2];
        device atomic_uint *status = (device atomic_uint *)bytes + (count + count / 2 + 3) / 4;
        atomic_store_explicit(status, 1u, memory_order_relaxed);
    }
}

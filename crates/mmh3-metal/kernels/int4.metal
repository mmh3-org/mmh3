// Pair the halves of a SIMD group so that unpacking can write consecutive vectors.
kernel void pack_int4_weights(device const char *source [[buffer(0)]],
                              device uchar *codes [[buffer(1)]],
                              device char2 *endpoints [[buffer(2)]], constant uint *p [[buffer(3)]],
                              uint i [[thread_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    if (i >= p[0])
        return;
    int value = source[i];
    int low = simd_min(value), high = simd_max(value);
    int span = high - low;
    uint code = ((value - low) * 15 + span / 2) / max(span, 1);
    uint other = simd_shuffle_xor(code, 16);
    if (lane == 0)
        endpoints[i / 32] = char2(low, high);
    if (lane < 16)
        codes[(i / 32) * 16 + lane] = uchar(code | (other << 4));
}

kernel void unpack_int4_weights(device const uchar4 *codes [[buffer(0)]],
                                device const char2 *endpoints [[buffer(1)]],
                                device char4 *target [[buffer(2)]], constant uint *p [[buffer(3)]],
                                uint i [[thread_position_in_grid]]) {
    if (i >= p[0])
        return;
    short2 ends = short2(endpoints[i / 4]);
    short span = ends.y - ends.x;
    short4 code = short4(codes[i]);
    uint base = (i / 4) * 8 + i % 4;
    target[base] = char4(ends.x + ((code & 15) * span + 7) / 15);
    target[base + 4] = char4(ends.x + ((code >> 4) * span + 7) / 15);
}

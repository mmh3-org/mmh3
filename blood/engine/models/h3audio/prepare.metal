#include <metal_stdlib>
using namespace metal;

kernel void h3_audio_normalise(device const float *x [[buffer(0)]],
                               device const float *mean [[buffer(1)]],
                               device const float *deviation [[buffer(2)]],
                               device float *out [[buffer(3)]], constant uint *p [[buffer(4)]],
                               uint i [[thread_position_in_grid]]) {
    if (i < p[0]) {
        uint c = i % p[1];
        out[i] = p[2] ? x[i] * deviation[c] + mean[c] : (x[i] - mean[c]) / deviation[c];
    }
}

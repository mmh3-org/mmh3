// Metal-only specialized variants of ops.metal kernels. Kept separate from ops.metal so the
// CUDA translator only sees portable kernels. Every specialization here preserves the exact
// floating-point reduction order and bit-identical output of its base kernel.

// Register-only specialization of attention_inputs for dim == 64, pairs == 16, p[6] == 0
// (e.g. the picture VAE's 64-wide heads with 2D spatial RoPE). Eliminates threadgroup memory
// and barriers and tiles across 8-head chunks so all GPU cores stay busy even at low token counts.
[[kernel, max_total_threads_per_threadgroup(256)]] void attention_inputs_64_16_tiled(
    device const float *qkv [[buffer(0)]], device const float *q_norm [[buffer(1)]],
    device const float *k_norm [[buffer(2)]], device const float *angles [[buffer(3)]],
    device uchar *q [[buffer(4)]], device uchar *k [[buffer(5)]], device uchar *v [[buffer(6)]],
    device char *q8 [[buffer(7)]], device char *k8 [[buffer(8)]], device float *scales [[buffer(9)]],
    constant uint *p [[buffer(10)]], uint g [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    (void)q8;
    (void)k8;
    (void)scales;
    const uint heads = p[0], total_h = 3 * heads;
    const size_t inner = size_t(heads) * 64;
    const uint head_chunks = total_h / 8 + (total_h % 8 != 0);
    const uint token = g / head_chunks;
    const uint h = (g % head_chunks) * 8 + simd;
    if (h >= total_h)
        return;
    const uint tensor = h / heads, head = h % heads;
    const float epsilon = as_type<float>(p[3]);
    device const float *row = qkv + size_t(token) * 3 * inner +
                              (p[5] ? size_t(head * 3 + tensor) * 64
                                    : size_t(tensor) * inner + size_t(head) * 64);
    float x0 = row[lane];
    float x1 = row[lane + 32];
    if (tensor < 2) {
        // Match attention_inputs's sequential accumulation order and runtime divisor p[4].
        float sq = 0;
        sq += x0 * x0;
        sq += x1 * x1;
        const float inverse = rsqrt(simd_sum(sq) / p[4] + epsilon);
        device const float *weight = tensor == 0 ? q_norm : k_norm;
        x0 *= inverse * weight[lane];
        x1 *= inverse * weight[lane + 32];
        // pairs == 16: dims 0..15 partner with 16..31 (lane ^ 16); dims 32..63 are untouched.
        const float partner = simd_shuffle_xor(x0, 16);
        const float a = angles[size_t(token) * 16 + (lane & 15)];
        const float first = lane < 16 ? x0 : partner;
        const float second = lane < 16 ? partner : x0;
        x0 = lane < 16 ? (first * cos(a) - second * sin(a)) : (first * sin(a) + second * cos(a));
    }
    device uchar *out = tensor == 0 ? q : tensor == 1 ? k : v;
    const size_t base = (size_t(token) * heads + head) * 64;
    if (p[2]) {
        ((device half *)out)[base + lane] = half(x0);
        ((device half *)out)[base + lane + 32] = half(x1);
    } else {
        ((device float *)out)[base + lane] = x0;
        ((device float *)out)[base + lane + 32] = x1;
    }
}

// Fast exact-order specialization of video_encoder_norm_partials for power-of-two channel counts
// dividing 256 (32, 64, 128, 256). Uses a single slot and visits only the group's own lanes in
// ascending thread order instead of scanning all 256 * VIDEO_NORM_SLOTS entries.
[[kernel, max_total_threads_per_threadgroup(256)]] void
video_encoder_norm_partials_fast(device const half *x [[buffer(0)]],
                                 device float *partials [[buffer(1)]],
                                 constant uint *p [[buffer(2)]],
                                 uint g [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sums[256 * 2];
    const uint pixels = p[0], channels = p[1], chunks = p[2];
    const uint group_size = channels / VIDEO_GROUPS;
    x += size_t(g / chunks) * pixels * channels;
    const uint lanes = channels, lane = tid % lanes, step = 256 / lanes;
    const uint first = g % chunks * VIDEO_NORM_PIXELS;
    const uint last = min(first + VIDEO_NORM_PIXELS, pixels);
    float sum = 0, squares = 0;
    const float shift = float(x[lane / group_size * group_size]);
    for (uint pixel = first + tid / lanes; pixel < last; pixel += step) {
        const float value = float(x[size_t(pixel) * channels + lane]) - shift;
        sum += value;
        squares = fma(value, value, squares);
    }
    sums[tid * 2] = sum;
    sums[tid * 2 + 1] = squares;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= VIDEO_GROUPS)
        return;
    float gsum = 0, gsq = 0;
    const uint g_start = tid * group_size, g_end = g_start + group_size;
    for (uint base = 0; base < 256; base += lanes) {
        for (uint c = g_start; c < g_end; ++c) {
            const uint other = base + c;
            gsum += sums[other * 2];
            gsq += sums[other * 2 + 1];
        }
    }
    partials[(size_t(g) * VIDEO_GROUPS + tid) * 2] = gsum;
    partials[(size_t(g) * VIDEO_GROUPS + tid) * 2 + 1] = gsq;
}

// Wide exact-order specialization of video_encoder_norm_partials for 512 and 1024 channels
// (1 thread per channel). Since group_size (16 or 32) divides 256, each group lies inside one
// 256-channel slot and ascending channel order matches the base kernel's (other, slot) order.
template <uint THREADS>
void video_encoder_norm_partials_wide(device const half *x, device float *partials,
                                      constant uint *p, threadgroup float *sums, uint g, uint tid) {
    const uint pixels = p[0], channels = p[1], chunks = p[2];
    const uint group_size = channels / VIDEO_GROUPS;
    x += size_t(g / chunks) * pixels * channels;
    const uint first = g % chunks * VIDEO_NORM_PIXELS;
    const uint last = min(first + VIDEO_NORM_PIXELS, pixels);
    float sum = 0, squares = 0;
    if (tid < channels) {
        const float shift = float(x[tid / group_size * group_size]);
        for (uint pixel = first; pixel < last; ++pixel) {
            const float value = float(x[size_t(pixel) * channels + tid]) - shift;
            sum += value;
            squares = fma(value, value, squares);
        }
    }
    sums[tid * 2] = sum;
    sums[tid * 2 + 1] = squares;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= VIDEO_GROUPS)
        return;
    float gsum = 0, gsq = 0;
    const uint g_start = tid * group_size;
    for (uint c = g_start; c < g_start + group_size; ++c) {
        gsum += sums[c * 2];
        gsq += sums[c * 2 + 1];
    }
    partials[(size_t(g) * VIDEO_GROUPS + tid) * 2] = gsum;
    partials[(size_t(g) * VIDEO_GROUPS + tid) * 2 + 1] = gsq;
}

[[kernel, max_total_threads_per_threadgroup(512)]] void
video_encoder_norm_partials_512(device const half *x [[buffer(0)]],
                                device float *partials [[buffer(1)]],
                                constant uint *p [[buffer(2)]],
                                uint g [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sums[512 * 2];
    video_encoder_norm_partials_wide<512>(x, partials, p, sums, g, tid);
}

[[kernel, max_total_threads_per_threadgroup(1024)]] void
video_encoder_norm_partials_1024(device const half *x [[buffer(0)]],
                                 device float *partials [[buffer(1)]],
                                 constant uint *p [[buffer(2)]],
                                 uint g [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sums[1024 * 2];
    video_encoder_norm_partials_wide<1024>(x, partials, p, sums, g, tid);
}

// 512-thread specialization of pack_linear_input for 2048 < cols <= 4096 (8 values per thread
// instead of 16, halving register pressure and nearly doubling DRAM bandwidth on gated 4096-wide
// picture VAE MLP rows).
[[kernel, max_total_threads_per_threadgroup(512)]] void
pack_linear_input_wide(device const float *x [[buffer(0)]], device uchar *packed [[buffer(1)]],
                       device float *scales [[buffer(2)]], constant uint *p [[buffer(3)]],
                       uint row [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint KEEP = 8;
    threadgroup float maxima[16];
    const uint cols = p[0], gated = p[2];
    device const float *in = x + size_t(row) * size_t(cols) * (gated ? 2 : 1);
    float v[KEEP], maximum = 0;
    _Pragma("clang loop unroll(full)") for (uint k = 0; k < KEEP; ++k) {
        const uint j = tid + k * 512;
        if (j >= cols)
            continue;
        v[k] = gated_value(in, j, cols, gated);
        maximum = max(maximum, abs(v[k]));
    }
    maximum = simd_max(maximum);
    if (lane == 0)
        maxima[sg] = maximum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    maximum = simd_max(lane < 16 ? maxima[lane] : 0.0f);
    const float scale = maximum == 0 ? 1.0f : maximum;
    if (tid == 0)
        scales[row] = p[1] ? scale / 127.0f : scale;
    _Pragma("clang loop unroll(full)") for (uint k = 0; k < KEEP; ++k) {
        const uint j = tid + k * 512;
        if (j >= cols)
            continue;
        const size_t i = size_t(row) * size_t(cols) + j;
        const float normalized = v[k] / scale;
        if (p[1])
            ((device char *)packed)[i] = char(rint(clamp(normalized * 127.0f, -127.0f, 127.0f)));
        else
            ((device half *)packed)[i] = half(normalized);
    }
}

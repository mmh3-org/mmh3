struct Operation {
    const char *name;
    const void *kernel;
    size_t buffers, words;
    bool grouped;
    unsigned dimensions;
};

const Operation operations[] = {MMH3_GENERATED_OPERATIONS};

bool valid_shape(const Operation &op, const uint *p, uint64_t count) {
    for (unsigned i = 0; i < op.words; ++i)
        if ((op.dimensions & (1u << i)) && !p[i])
            return false;
    const void *k = op.kernel;
    if (k == (const void *)op_attention_inputs)
        return p[4] <= 256 && p[1] <= p[4] / 2;
    if (k == (const void *)op_add_norm_pack)
        return p[0] % 256 == 0 && p[0] <= PACK_BLOCKS * 8 * 256;
    if (k == (const void *)op_rotate_pack_int8)
        return p[0] % 256 == 0 && p[1] <= 2 && count * p[0] <= UINT32_MAX - p[2];
    if (k == (const void *)op_rotate_pack_linear_input)
        return p[0] % 256 == 0;
    if (k == (const void *)op_sol_route || k == (const void *)op_vsa_select)
        return p[0] <= SPARSE_MAX_TILES;
    if (k == (const void *)op_veda_select)
        return p[2] <= p[1] && p[1] <= p[0] && p[1] <= SPARSE_MAX_TILES && p[0] <= 32768;
    if (k == (const void *)op_video_encoder_norm_partials)
        return p[1] <= VIDEO_NORM_SLOTS * 256 && p[1] % VIDEO_GROUPS == 0;
    if (k == (const void *)op_video_encoder_norm_statistics ||
        k == (const void *)op_video_encoder_norm_silu)
        return p[2] % VIDEO_GROUPS == 0;
    if (k == (const void *)op_pack_convolution_weight)
        return p[5] <= p[4] && p[2] <= p[3];
    if (k == (const void *)op_rotary)
        return p[3] <= p[2] / 2;
    if (k == (const void *)op_pad_heads_to_half || k == (const void *)op_unpad_heads)
        return p[1] <= p[2];
    if (k == (const void *)op_attention_sparse_128)
        return p[0] <= UINT32_MAX / 8;
    if (k == (const void *)op_attention_unmasked_128) {
        const uint64_t per_window = ((uint64_t(p[5]) + 31) / 32) * p[1];
        const uint64_t windows = count / per_window;
        return p[3] == 128 && !p[4] && p[1] % p[2] == 0 && windows && count % per_window == 0 &&
               uint64_t(p[5]) * p[1] <= UINT32_MAX / 128 / windows &&
               uint64_t(p[0]) * p[2] <= UINT32_MAX / 128 / windows;
    }
    unsigned width = k == (const void *)op_attention_32    ? 32
                     : k == (const void *)op_attention_64  ? 64
                     : k == (const void *)op_attention_128 ? 128
                     : k == (const void *)op_attention_256 ? 256
                                                           : 0;
    if (width)
        return p[3] <= width && p[1] % p[2] == 0 &&
               ((uint64_t(p[5]) + 7) / 8) * p[1] <= UINT32_MAX && p[5] <= UINT32_MAX - 7;
    return true;
}
} // namespace

cudaError_t launch_ops(const char *name, void *const *b, size_t n, const uint32_t *p, size_t np,
                       uint64_t count, unsigned group, bool groups, cudaStream_t stream) {
    if (!name || !b || !p || !count || count > UINT32_MAX || !group || group > 1024 ||
        (groups && group != 256))
        return cudaErrorInvalidValue;
    const uint64_t blocks = groups ? count : (count + group - 1) / group;
    if (blocks > INT32_MAX || (!groups && blocks * group > uint64_t(UINT32_MAX) + 1))
        return cudaErrorInvalidValue;
    for (const auto &op : operations) {
        if (strcmp(name, op.name) != 0)
            continue;
        if (groups != op.grouped || n != op.buffers || np != op.words || !valid_shape(op, p, count))
            return cudaErrorInvalidValue;
        Arguments args{};
        for (size_t i = 0; i < n; ++i) {
            if (!b[i])
                return cudaErrorInvalidValue;
            args.buffers[i] = b[i];
        }
        memcpy(args.words, p, np * sizeof(*p));
        args.count = uint32_t(count);
        void *params[] = {&args};
        return cudaLaunchKernel(op.kernel, unsigned(blocks), group, params, 0, stream);
    }
    return cudaErrorInvalidValue;
}

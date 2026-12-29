#pragma once

#include <climits>
#include <cstdint>

#ifdef __CUDACC__
#define HOST_DEVICE __host__ __device__
#else
#define HOST_DEVICE
#endif

namespace video {
struct Shape {
    uint32_t rows, outputs, channels;
    uint32_t frames, height, width;
    uint32_t target_frames, target_height, target_width;
    uint32_t size, taps, stride, time_stride, residual, zeros;

    HOST_DEVICE uint32_t depth() const { return channels * size * size * taps; }

    bool valid() const {
        if (!rows || !outputs || !channels || !frames || !height || !width || !target_frames ||
            !target_height || !target_width || (size != 1 && size != 3) ||
            (taps != 1 && taps != 3) || !stride || stride > 2 || !time_stride || time_stride > 2 ||
            residual > 1 || zeros > 1 || rows > INT_MAX || outputs > INT_MAX ||
            uint64_t(channels) * taps * size * size > INT_MAX)
            return false;
        if (target_frames > frames || target_height > height || target_width > width ||
            frames > INT_MAX || height > INT_MAX || width > INT_MAX)
            return false;
        if (rows % target_frames || rows / target_frames % target_height ||
            rows / target_frames / target_height % target_width)
            return false;
        const uint64_t sequences = rows / target_frames / target_height / target_width;
        return sequences <= UINT64_MAX / frames / height / width / channels / 2;
    }

    // The reference encoder reflects spatial borders and uses causal time.
    // The upscaler can instead zero-pad symmetrically in all three dimensions.
    HOST_DEVICE bool source(uint32_t row, uint32_t column, uint64_t &index) const {
        const uint32_t pixel = row % (target_height * target_width);
        const uint32_t f = row / (target_height * target_width);
        const uint32_t kernel = column / channels;
        const int pad = size == 3 && stride == 1 ? 1 : 0;
        const int64_t t = int64_t(f % target_frames) * time_stride - (zeros ? taps / 2 : taps - 1) +
                          kernel / (size * size);
        int64_t y = int64_t(pixel / target_width) * stride - pad + kernel / size % size;
        int64_t x = int64_t(pixel % target_width) * stride - pad + kernel % size;
        if (t < 0 || t >= frames)
            return false;
        if (!zeros) {
            y = y < 0 ? -y : y >= height ? 2 * int64_t(height) - 2 - y : y;
            x = x < 0 ? -x : x >= width ? 2 * int64_t(width) - 2 - x : x;
        }
        if (y < 0 || y >= height || x < 0 || x >= width)
            return false;
        const uint64_t frame = uint64_t(f / target_frames) * frames + t;
        index = ((frame * height + y) * width + x) * channels + column % channels;
        return true;
    }
};
} // namespace video

#undef HOST_DEVICE

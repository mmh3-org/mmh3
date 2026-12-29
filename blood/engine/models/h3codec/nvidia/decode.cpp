#include "cuda.hpp"
#include "nvdec.cpp"

namespace nv {
void rgb(const Clip &clip, size_t index, float *out) {
    auto w = clip.w, h = clip.h, n = w * h;
    float r = .299f, b = .114f;
    switch (clip.matrix) {
    case 5:
    case 6:
        break;
    case 7:
        r = .212f;
        b = .087f;
        break;
    case 9:
    case 10:
        r = .2627f;
        b = .0593f;
        break;
    default:
        if (clip.matrix == 1 || h > 576) {
            r = .2126f;
            b = .0722f;
        }
    }
    auto code = [](float x) { return std::round(std::clamp(x, 0.f, 1.f) * 255) / 255; };
    const float cr = 2 * (1 - r), cb = 2 * (1 - b), g = 1 - r - b;
    auto &data = clip.frames[index];
    for (size_t i = 0; i < n; i++) {
        auto k = n + i / w / 2 * w + i % w / 2 * 2;
        float y = (data[i] - (clip.full ? 0 : 16)) / (clip.full ? 255.f : 219.f);
        float u = (data[k] - 128) / (clip.full ? 255.f : 224.f);
        float v = (data[k + 1] - 128) / (clip.full ? 255.f : 224.f);
        out[i] = code(y + cr * v);
        out[n + i] = code(y - cb * b / g * u - cr * r / g * v);
        out[2 * n + i] = code(y + cb * u);
    }
}

void decode(const fs::path &path, size_t limit, Clip &clip) {
    Driver driver;
    std::ifstream stream(path, std::ios::binary);
    Bytes chunk(65536);
    auto next = [&]() {
        stream.read(reinterpret_cast<char *>(chunk.data()), chunk.size());
        require(stream.good() || stream.eof(), "Cannot read H.264 stream");
        return size_t(stream.gcount());
    };
    auto n = next();
    void *handle = nullptr;
    require(n && !mmh3_nvdec_create(chunk.data(), n, &handle), "Cannot open NVDEC parser");
    std::unique_ptr<void, decltype(&mmh3_nvdec_destroy)> session(handle, mmh3_nvdec_destroy);
    for (;;) {
        while (mmh3_nvdec_ready(handle)) {
            int w, h;
            require(!mmh3_nvdec_size(handle, &w, &h, &clip.matrix, &clip.full) &&
                        size_t(w) == clip.w && size_t(h) == clip.h,
                    "Unexpected NVDEC dimensions");
            auto count = clip.frames.size() + 1;
            require(count < 5 || count - (count - 5) % 17 <= 89478485 / (clip.w * clip.h),
                    "Clip exceeds 256 MiB RGB24");
            auto &frame = clip.frames.emplace_back(clip.w * clip.h * 3 / 2);
            require(!mmh3_nvdec_take(handle, frame.data(), frame.size()),
                    "Cannot take NVDEC frame");
            if (clip.frames.size() == limit)
                return;
        }
        if (!n)
            break;
        n = next();
        if (n ? mmh3_nvdec_feed(handle, chunk.data(), n) : mmh3_nvdec_flush(handle)) {
            auto message = mmh3_nvdec_error(handle);
            throw std::runtime_error(message ? message : "NVDEC rejected H.264");
        }
    }
    require(clip.frames.size() >= 5, "Too few decoded frames");
    clip.frames.resize(clip.frames.size() - (clip.frames.size() - 5) % 17);
}
} // namespace nv

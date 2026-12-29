#include "cuda.hpp"
#include "nvenc.cpp"

namespace nv {
void nv12(const float *pixels, size_t w, size_t h, size_t t, size_t frame, size_t pitch,
          Bytes &out) {
    const size_t stride = w * h * t;
    auto byte = [](float x) { return uint8_t(std::round(std::clamp(x, 0.f, 255.f))); };
    for (size_t y = 0; y < h; y += 2)
        for (size_t x = 0; x < w; x += 2) {
            float u = 0, v = 0;
            for (size_t j = 0; j < 4; j++) {
                const auto i = (frame * h + y + j / 2) * w + x + j % 2;
                auto channel = [&](size_t c) {
                    return std::clamp(pixels[i + c * stride], 0.f, 1.f);
                };
                float r = channel(0), g = channel(1), b = channel(2);
                float l = .2126f * r + .7152f * g + .0722f * b;
                out[(y + j / 2) * pitch + x + j % 2] = byte(16 + 219 * l);
                u += b - l;
                v += r - l;
            }
            auto uv = (h + y / 2) * pitch + x;
            out[uv] = byte(128 + 28 * u / (1 - .0722f));
            out[uv + 1] = byte(128 + 28 * v / (1 - .2126f));
        }
}

void nv12(const uint8_t *frames, size_t w, size_t h, size_t, size_t frame, size_t pitch,
          Bytes &out) {
    const auto n = w * h;
    const auto y = frames + frame * n * 3 / 2;
    const auto u = y + n;
    const auto v = u + n / 4;
    for (size_t row = 0; row < h; ++row)
        std::copy_n(y + row * w, w, out.data() + row * pitch);
    for (size_t row = 0; row < h / 2; ++row) {
        auto uv = out.data() + (h + row) * pitch;
        for (size_t x = 0; x < w / 2; ++x) {
            auto i = row * (w / 2) + x;
            uv[2 * x] = u[i];
            uv[2 * x + 1] = v[i];
        }
    }
}

void encode(const fs::path &path, Frames pixels, size_t w, size_t h, size_t t) {
    Driver driver;
    auto upload = driver.symbol<tcuMemcpyHtoD_v2>("cuMemcpyHtoD_v2");
    struct Allocation {
        tcuMemFree_v2 *free;
        CUdeviceptr ptr = 0;
        ~Allocation() {
            if (ptr)
                free(ptr);
        }
    } buffer{driver.symbol<tcuMemFree_v2>("cuMemFree_v2")};
    size_t pitch = (w + 255) / 256 * 256;
    Bytes data(pitch * h * 3 / 2);
    require(driver.symbol<tcuMemAlloc_v2>("cuMemAlloc_v2")(&buffer.ptr, data.size()) ==
                CUDA_SUCCESS,
            "CUDA allocation failed");
    char error[1024]{};
    std::unique_ptr<void, decltype(&mmh3_nvenc_close)> session(
        mmh3_nvenc_open(reinterpret_cast<void *>(buffer.ptr), w, h, pitch, 24, error, sizeof error),
        mmh3_nvenc_close);
    require(bool(session), error);
    std::ofstream stream;
    stream.exceptions(std::ios::failbit | std::ios::badbit);
    stream.open(path, std::ios::binary);
    auto append = [&](const uint8_t *p, uint32_t n) {
        require(p && n, "Empty NVENC packet");
        stream.write(reinterpret_cast<const char *>(p), n);
    };
    const uint8_t *header = nullptr;
    uint32_t size = 0;
    mmh3_nvenc_headers(session.get(), &header, &size);
    append(header, size);
    for (size_t f = 0; f < t; f++) {
        std::visit([&](auto p) { nv12(p, w, h, t, f, pitch, data); }, pixels);
        require(upload(buffer.ptr, data.data(), data.size()) == CUDA_SUCCESS, "CUDA upload failed");
        Mmh3Packet packet{};
        if (mmh3_nvenc_encode(session.get(), f, &packet, error, sizeof error))
            throw std::runtime_error(error);
        std::unique_ptr<void, decltype(&mmh3_nvenc_release)> lock(session.get(),
                                                                  mmh3_nvenc_release);
        require(packet.pts == f, "Unexpected NVENC timestamp");
        append(packet.data, packet.size);
    }
    if (mmh3_nvenc_finish(session.get(), error, sizeof error))
        throw std::runtime_error(error);
    stream.close();
}
} // namespace nv

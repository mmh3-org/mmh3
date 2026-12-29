#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <variant>
#include <vector>

namespace nv {
namespace fs = std::filesystem;
using Bytes = std::vector<uint8_t>;
using Samples = std::vector<float>;
inline void require(bool ok, const std::string &message) {
    if (!ok)
        throw std::runtime_error(message);
}
inline void dimensions(size_t w, size_t h) {
    require(w && h && w <= 16384 && h <= 16384 && !(w % 2 || h % 2),
            "Expected even dimensions up to 16384");
}
struct Clip {
    size_t w = 0, h = 0;
    int matrix = 2, full = 0;
    std::vector<Bytes> frames;
    Samples sound;
};
void rgb(const Clip &, size_t, float *);
void nv12(const float *, size_t, size_t, size_t, size_t, size_t, Bytes &);
void nv12(const uint8_t *, size_t, size_t, size_t, size_t, size_t, Bytes &);
using Frames = std::variant<const float *, const uint8_t *>;
void encode(const fs::path &, Frames, size_t, size_t, size_t);
void decode(const fs::path &, size_t, Clip &);
} // namespace nv

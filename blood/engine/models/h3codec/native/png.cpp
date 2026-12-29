#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <unistd.h>

extern "C" {
unsigned long compressBound(unsigned long sourceLen);
int compress2(uint8_t *dest, unsigned long *destLen, const uint8_t *source, unsigned long sourceLen,
              int level);
unsigned long crc32(unsigned long crc, const uint8_t *buf, unsigned int len);
}

// Bit-pattern finiteness check: immune to -ffast-math and requires no libm/libc++.
static inline bool is_finite_f32(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    return (bits & 0x7f800000u) != 0x7f800000u;
}

// Must round exactly like h3media.rgb, so PNG and FFmpeg outputs hold the same codes.
static inline uint8_t code(float x) {
    const float scaled = x * 255.0f;
    if (scaled >= 255.0f)
        return 255;
    if (scaled > 0.0f)
        return static_cast<uint8_t>(scaled);
    return 0;
}

// planes: RGB [3, height, width]. rows: height * (3 * width + 1) bytes of
// Sub-filtered PNG scanlines. Returns 1 on a non-finite pixel.
extern "C" int32_t h3codec_png_rows(const float *planes, uint8_t *rows, uint64_t width,
                                    uint64_t height) {
    const uint64_t n = width * height;
    for (uint64_t y = 0; y < height; ++y) {
        uint8_t left[3] = {0, 0, 0};
        *rows++ = 1;
        bool bad = false;
        for (uint64_t i = y * width; i < (y + 1) * width; ++i) {
            for (int c = 0; c < 3; ++c) {
                const float x = planes[c * n + i];
                if (!is_finite_f32(x))
                    bad = true;
                const uint8_t value = code(x);
                *rows++ = static_cast<uint8_t>(value - left[c]);
                left[c] = value;
            }
        }
        if (bad)
            return 1;
    }
    return 0;
}

static inline void put_be32(uint8_t *p, uint32_t v) {
    p[0] = static_cast<uint8_t>((v >> 24) & 0xff);
    p[1] = static_cast<uint8_t>((v >> 16) & 0xff);
    p[2] = static_cast<uint8_t>((v >> 8) & 0xff);
    p[3] = static_cast<uint8_t>(v & 0xff);
}

static size_t write_chunk(uint8_t *dst, const char type[4], const uint8_t *data, uint32_t len) {
    put_be32(dst, len);
    std::memcpy(dst + 4, type, 4);
    if (len > 0)
        std::memcpy(dst + 8, data, len);
    unsigned long c = crc32(0, dst + 4, 4);
    if (len > 0)
        c = crc32(c, dst + 8, len);
    put_be32(dst + 8 + len, static_cast<uint32_t>(c));
    return 12 + static_cast<size_t>(len);
}

static bool write_all(int fd, const uint8_t *data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        const ssize_t n = write(fd, data + sent, len - sent);
        if (n < 0) {
            if (errno == EINTR)
                continue;
            return false;
        }
        if (n == 0)
            return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

// End-to-end atomic PNG writer without libc++ dependencies so macOS links cleanly with -lz only.
// Returns: 0 ok, 1 non-finite pixel, 2 size overflow, 3 zlib failure, 4 I/O error.
extern "C" int32_t h3codec_write_png(const char *path, const float *planes, uint64_t width,
                                     uint64_t height) {
    if (!path || path[0] == '\0' || width == 0 || height == 0 || width > 2147483647ULL ||
        height > 2147483647ULL) {
        return 2;
    }
    const uint64_t stride = width * 3 + 1;
    if (height > std::numeric_limits<uint64_t>::max() / stride)
        return 2;
    const uint64_t raw_len = height * stride;
    if (raw_len > 2147483647ULL)
        return 2;

    uint8_t *raw = static_cast<uint8_t *>(std::malloc(static_cast<size_t>(raw_len)));
    if (!raw)
        return 4;
    if (h3codec_png_rows(planes, raw, width, height) != 0) {
        std::free(raw);
        return 1;
    }

    unsigned long comp_len = compressBound(static_cast<unsigned long>(raw_len));
    if (comp_len == 0 || comp_len > 2147483647UL) {
        std::free(raw);
        return 2;
    }
    // Layout: [8 sig][25 IHDR][8 IDAT hdr][comp_len IDAT body][4 IDAT crc][12 IEND] = comp_len
    // + 57.
    uint8_t *png = static_cast<uint8_t *>(std::malloc(static_cast<size_t>(comp_len) + 57));
    if (!png) {
        std::free(raw);
        return 4;
    }
    uint8_t *idat_body = png + 8 + 25 + 8;
    const int zrc = compress2(idat_body, &comp_len, raw, static_cast<unsigned long>(raw_len), 1);
    std::free(raw);
    if (zrc != 0 || comp_len > 2147483647UL) {
        std::free(png);
        return 3;
    }

    static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    std::memcpy(png, sig, 8);
    uint8_t ihdr[13];
    put_be32(ihdr, static_cast<uint32_t>(width));
    put_be32(ihdr + 4, static_cast<uint32_t>(height));
    ihdr[8] = 8;
    ihdr[9] = 2;
    ihdr[10] = 0;
    ihdr[11] = 0;
    ihdr[12] = 0;
    size_t pos = 8;
    pos += write_chunk(png + pos, "IHDR", ihdr, 13);
    // IDAT body is already in place at png + pos + 8; write length, tag, and CRC without copying.
    put_be32(png + pos, static_cast<uint32_t>(comp_len));
    std::memcpy(png + pos + 4, "IDAT", 4);
    unsigned long idat_crc = crc32(0, png + pos + 4, 4);
    if (comp_len > 0)
        idat_crc = crc32(idat_crc, png + pos + 8, static_cast<unsigned int>(comp_len));
    put_be32(png + pos + 8 + comp_len, static_cast<uint32_t>(idat_crc));
    pos += 12 + static_cast<size_t>(comp_len);
    pos += write_chunk(png + pos, "IEND", nullptr, 0);

    const size_t path_len = std::strlen(path);
    static const char suffix[] = ".tmp.XXXXXX";
    char *tmp = static_cast<char *>(std::malloc(path_len + sizeof(suffix)));
    if (!tmp) {
        std::free(png);
        return 4;
    }
    std::memcpy(tmp, path, path_len);
    std::memcpy(tmp + path_len, suffix, sizeof(suffix));

    const int fd = mkstemp(tmp);
    if (fd < 0) {
        std::free(tmp);
        std::free(png);
        return 4;
    }
    const bool ok = write_all(fd, png, pos);
    const int closed = close(fd);
    std::free(png);
    if (!ok || closed != 0 || rename(tmp, path) != 0) {
        unlink(tmp);
        std::free(tmp);
        return 4;
    }
    std::free(tmp);
    return 0;
}

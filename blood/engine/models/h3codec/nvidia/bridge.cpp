#include "media.hpp"
#include <cerrno>
#include <cstdio>
#include <spawn.h>
#include <sstream>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __APPLE__
#include <crt_externs.h>
#else
extern char **environ;
#endif

namespace nv {
struct Temp {
    fs::path dir;
    explicit Temp(fs::path parent = fs::temp_directory_path()) {
        auto name = (fs::absolute(parent) / ".h3codec-XXXXXX").string();
        require(mkdtemp(name.data()) != nullptr, "Cannot create temporary media directory");
        dir = name;
    }
    ~Temp() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};

void run(std::vector<std::string> args) {
    std::vector<char *> argv;
    for (auto &s : args)
        argv.push_back(s.data());
    argv.push_back(nullptr);
    pid_t pid;
#ifdef __APPLE__
    auto env = *_NSGetEnviron();
#else
    auto env = environ;
#endif
    require(!posix_spawnp(&pid, argv[0], nullptr, nullptr, argv.data(), env),
            "Cannot start " + args.front());
    int status;
    pid_t result;
    do {
        result = waitpid(pid, &status, 0);
    } while (result < 0 && errno == EINTR);
    require(result == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0,
            args.front() + " failed");
}

std::istringstream probe(const fs::path &file, const fs::path &dir, std::string stream,
                         std::string fields) {
    auto out = dir / stream;
    run({"ffprobe", "-v", "error", "-protocol_whitelist", "file", "-select_streams", stream,
         "-show_entries", "stream=" + fields, "-of", "default=nw=1:nk=1", "-o", out, "-i", file});
    require(fs::file_size(out) <= 4096, "Oversized stream metadata");
    std::ifstream input(out);
    std::ostringstream data;
    data << input.rdbuf();
    return std::istringstream(data.str());
}

Samples soundtrack(const fs::path &file, const fs::path &dir) {
    auto info = probe(file, dir, "a:0", "channels,time_base,duration_ts");
    if (info.peek() == EOF)
        return {};
    int channels;
    int64_t num, den;
    char slash;
    std::string duration;
    require((info >> channels >> num >> slash >> den >> duration) && channels > 0 &&
                channels <= 64 && slash == '/' && num > 0 && den > 0,
            "Invalid audio metadata");
    std::string filter = channels == 1 ? "pan=stereo|c0=c0|c1=c0" : "pan=stereo|c0=c0|c1=c1";
    filter += ",aresample=32000";
    if (duration != "N/A") {
        int64_t ticks = std::stoll(duration);
        require(ticks > 0 && ticks <= INT64_MAX / 32000 / num, "Invalid audio duration");
        auto count = ticks * 32000 * num / den;
        require(count > 0 && count <= 16777216, "Audio exceeds 128 MiB or is empty");
        filter += ",atrim=end_sample=" + std::to_string(count);
    }
    auto out = dir / "pcm";
    run({"ffmpeg", "-nostdin", "-v", "error", "-xerror", "-protocol_whitelist", "file", "-i", file,
         "-map", "0:a:0", "-af", filter, "-fs", "134217736", "-f", "f32le", out});
    auto bytes = fs::file_size(out);
    require(bytes && bytes % 8 == 0 && bytes <= 134217728, "Invalid or oversized stereo audio");
    Samples samples(bytes / 4);
    std::ifstream input(out, std::ios::binary);
    for (size_t i = 0; i < bytes / 8; i++) {
        float pair[2];
        require(input.read(reinterpret_cast<char *>(pair), 8) && std::isfinite(pair[0]) &&
                    std::isfinite(pair[1]),
                "Invalid PCM");
        for (size_t c = 0; c < 2; c++)
            samples[c * bytes / 8 + i] = std::clamp(pair[c], -1.f, 1.f);
    }
    return samples;
}

size_t demux(const fs::path &file, const fs::path &dir, Clip &clip, double &rate, size_t limit) {
    require(fs::is_regular_file(file), "Expected a regular file");
    auto info = probe(file, dir, "v:0", "codec_name,width,height,pix_fmt,avg_frame_rate");
    std::string codec, format;
    int64_t num, den;
    char slash;
    require((info >> codec >> clip.w >> clip.h >> format >> num >> slash >> den) &&
                codec == "h264" && (format == "yuv420p" || format == "yuvj420p") && slash == '/' &&
                num > 0 && den > 0,
            "Expected 8-bit 4:2:0 H.264 with a valid frame rate");
    dimensions(clip.w, clip.h);
    rate = double(num) / den;
    require(limit >= 5 && limit <= 12582, "Invalid frame limit");
    limit -= (limit - 5) % 17;
    auto capacity = 89478485 / (clip.w * clip.h);
    require(capacity >= 5, "Clip exceeds 256 MiB RGB24");
    // Allow H.264 reordering past the requested display frame.
    run({"ffmpeg",
         "-nostdin",
         "-v",
         "error",
         "-xerror",
         "-protocol_whitelist",
         "file",
         "-i",
         file,
         "-map",
         "0:v:0",
         "-c:v",
         "copy",
         "-bsf:v",
         "h264_mp4toannexb",
         "-frames:v",
         std::to_string(std::min(limit, capacity + 16) + 16),
         "-fs",
         "268435457",
         "-f",
         "h264",
         dir / "video"});
    auto bytes = fs::file_size(dir / "video");
    require(bytes && bytes <= 268435456, "Empty or oversized H.264 stream");
    return limit;
}

void mux(const fs::path &file, const fs::path &dir, const float *sound, size_t samples, size_t t) {
    std::ofstream audio;
    audio.exceptions(std::ios::badbit | std::ios::failbit);
    audio.open(dir / "pcm", std::ios::binary);
    for (size_t i = 0; i < t * 32000 / 24; i++) {
        for (size_t c = 0; c < 2; c++) {
            float x = i < samples ? std::clamp(sound[c * samples + i], -1.f, 1.f) : 0.f;
            audio.write(reinterpret_cast<const char *>(&x), 4);
        }
    }
    audio.close();
    run({"ffmpeg", "-nostdin", "-v",          "error", "-xerror", "-r",   "24",    "-f",
         "h264",   "-i",       dir / "video", "-f",    "f32le",   "-ar",  "32000", "-ac",
         "2",      "-i",       dir / "pcm",   "-map",  "0:v:0",   "-map", "1:a:0", "-c:v",
         "copy",   "-c:a",     "aac",         "-b:a",  "192k",    "-f",   "mp4",   dir / "output"});
    require(fs::file_size(dir / "output") > 0, "Empty MP4");
    fs::rename(dir / "output", file);
}
} // namespace nv

using namespace nv;
template <class T>
static int32_t writeFrames(const char *path, const T *pixels, const float *sound, uint64_t w,
                           uint64_t h, uint64_t t, uint64_t samples, char *error) {
    try {
        dimensions(w, h);
        require(path && *path && pixels && sound && samples && samples <= SIZE_MAX / 8 && t &&
                    t <= 12582,
                "Invalid video input");
        auto file = fs::absolute(path);
        require(!fs::exists(file) || fs::is_regular_file(file), "Expected a regular output file");
        Temp temp(file.parent_path());
        encode(temp.dir / "video", pixels, w, h, t);
        mux(file, temp.dir, sound, samples, t);
        return 0;
    } catch (const std::exception &e) {
        snprintf(error, 1024, "%s", e.what());
        return -1;
    }
}
extern "C" int32_t h3codec_write(const char *path, const float *pixels, const float *sound,
                                 uint64_t w, uint64_t h, uint64_t t, uint64_t samples,
                                 char *error) {
    return writeFrames(path, pixels, sound, w, h, t, samples, error);
}
extern "C" int32_t h3codec_write_yuv(const char *path, const uint8_t *pixels, const float *sound,
                                     uint64_t w, uint64_t h, uint64_t t, uint64_t samples,
                                     char *error) {
    return writeFrames(path, pixels, sound, w, h, t, samples, error);
}
extern "C" int32_t h3codec_write_device(const char *, uint64_t, const float *, uint64_t, uint64_t,
                                        uint64_t, uint64_t, char *error) {
    snprintf(error, 1024, "NVENC currently requires host frames");
    return -1;
}
extern "C" int32_t h3codec_apple() { return 0; }
extern "C" uint64_t h3codec_read(const char *path, uint64_t mode, uint64_t limit, uint64_t *info,
                                 double *rate, char *error) {
    try {
        require(mode == 2 && path && *path && info && rate, "Invalid clip input");
        auto file = fs::absolute(path);
        Temp temp;
        auto clip = std::make_unique<Clip>();
        auto count = demux(file, temp.dir, *clip, *rate, limit);
        decode(temp.dir / "video", count, *clip);
        clip->sound = soundtrack(file, temp.dir);
        info[0] = clip->w;
        info[1] = clip->h;
        info[2] = clip->frames.size();
        info[3] = clip->sound.size();
        return reinterpret_cast<uint64_t>(clip.release());
    } catch (const std::exception &e) {
        snprintf(error, 1024, "%s", e.what());
        return 0;
    }
}
extern "C" int32_t h3codec_copy(uint64_t handle, uint64_t index, float *dest, uint64_t count) {
    auto clip = reinterpret_cast<Clip *>(handle);
    if (!clip || !dest || !count || index > clip->frames.size())
        return -1;
    if (index == clip->frames.size()) {
        if (count != clip->sound.size())
            return -1;
        std::copy(clip->sound.begin(), clip->sound.end(), dest);
    } else {
        if (clip->frames[index].empty() || count != 3 * clip->w * clip->h)
            return -1;
        rgb(*clip, index, dest);
        Bytes{}.swap(clip->frames[index]);
    }
    return 0;
}
extern "C" void h3codec_close(uint64_t handle) { delete reinterpret_cast<Clip *>(handle); }

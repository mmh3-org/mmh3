#include "bridge.cpp"
#include <cassert>

int main() {
    Samples pixels(24);
    std::fill_n(pixels.begin() + 4, 4, 1.f);
    Bytes data(256 * 3);
    nv12(pixels.data(), 2, 2, 2, 1, 256, data);
    assert(data[0] == 63 && data[257] == 63 && data[512] == 102 && data[513] == 240);
    Bytes planar(24, 99);
    for (size_t i = 0; i < 24; ++i)
        planar.push_back(uint8_t(i));
    Bytes pitched(6 * 6, 255);
    nv12(planar.data(), 4, 4, 2, 1, 6, pitched);
    assert(pitched ==
           Bytes({0,  1,  2,  3,  255, 255, 4,  5,  6,  7,  255, 255, 8,  9,  10, 11, 255, 255,
                  12, 13, 14, 15, 255, 255, 16, 20, 17, 21, 255, 255, 18, 22, 19, 23, 255, 255}));
    auto clip = new Clip{2, 2, 1, 0, {{63, 63, 63, 63, 102, 240}}, {.3f, -.2f}};
    auto handle = reinterpret_cast<uint64_t>(clip);
    float values[12]{};
    assert(h3codec_copy(handle, 0, values, 11));
    assert(!h3codec_copy(handle, 0, values, 12));
    assert(values[0] > .99 && values[4] < .01 && values[8] < .01);
    assert(h3codec_copy(handle, 0, values, 12));
    assert(!h3codec_copy(handle, 1, values, 2) && values[1] == -.2f);
    assert(h3codec_copy(handle, 2, values, 2));
    h3codec_close(handle);
    char error[1024]{};
    uint64_t info[4]{};
    double rate;
    assert(!h3codec_read(".", 2, 5, info, &rate, error) && *error);
    assert(h3codec_write("unused", values, values, 3, 2, 1, 1, error));
    assert(h3codec_write_yuv("unused", planar.data(), values, 4, 3, 1, 1, error));
    assert(h3codec_write_yuv("unused", planar.data(), values, 4, 4, UINT64_MAX, 1, error));
    Temp root;
    auto file = root.dir / "- odd ' $(touch injected) 🐦.mp4";
    {
        Temp output(root.dir);
        run({"ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=red:s=64x48:r=24",
             "-frames:v", "6", "-c:v", "libx264", "-bf", "0", "-f", "h264", output.dir / "video"});
        assert(soundtrack(output.dir / "video", output.dir).empty());
        Samples sound(12000);
        for (int i = 0; i < 6000; i++)
            sound[i] = .6f * std::sin(i * .1f);
        mux(file, output.dir, sound.data(), 6000, 6);
        assert(fs::file_size(output.dir / "pcm") == 64000);
    }
    assert(!fs::exists("injected"));
    Temp input(root.dir);
    Clip result;
    assert(demux(file, input.dir, result, rate, 21) == 5);
    assert(result.w == 64 && result.h == 48 && rate == 24);
    auto audio = soundtrack(file, input.dir);
    assert(audio.size() == 16000 && *std::max_element(audio.begin(), audio.begin() + 6000) > .4f);
    assert(*std::max_element(audio.begin() + 7000, audio.end()) < .01f);
    auto original = fs::file_size(file);
    try {
        Temp bad(root.dir);
        mux(file, bad.dir, values, 1, 1);
        assert(false);
    } catch (const std::runtime_error &) {
    }
    assert(fs::file_size(file) == original &&
           std::distance(fs::directory_iterator(root.dir), fs::directory_iterator{}) == 2);
}

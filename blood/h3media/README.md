# h3media

Standalone Blood 0.0.25 package. Add `h3media` to the consuming workspace and dependencies. Provide `std.sys.Host` or supply `std.sys.Fs` and `std.sys.Process`. All three calls can fail with `h3media.Error { message: str }` or `std.sys.IoError`. Install FFmpeg on PATH with PNG, libx264, AAC, libvpx-vp9 and libopus support.

```blood
h3media.image("frame.png", rgb, width, height)?
h3media.video("clip.mp4", frames_rgb, stereo, width, height, frames, [])?
let picture = h3media.still("frame.png")?
```

- Paths are `str`, dimensions and frame counts are positive `u64`, tensors are flat contiguous `[f32]` slices with finite values. The destination parent must exist.
- `image` takes RGB `[3,H,W]` in 0–1, scales by 255, clamps and truncates. `still` decodes the first frame of a local file to `Picture { width: u64, height: u64, pixels: Vec<f32> }` in the same layout. FFmpeg supplies RGB24, with a 256 MiB PPM capture limit. No reference fitting, alpha compositing, clip or audio import.
- `video` takes RGB `[3,T,H,W]` in 0–1 at 24 fps. Offset is `((channel*T+frame)*H+y)*W+x`. Both spatial dimensions must be even. Conversion follows mmh3-core's limited-range BT.709 Y4M with centred 2×2 chroma and ties rounded away from zero.
- `yuv420(pixels, width, height, frames)?` performs the same conversion without I/O and returns a `Vec<u8>` or `h3media.Error`. Each frame contains the Y plane followed by U and V, with no headers or padding. `video_yuv(path, frames420, audio, width, height, frames, ffmpeg)?` accepts exactly `T*H*W*3/2` bytes in this format and uses the same encoding options as `video`.
- Audio is 32 kHz stereo `[2,S]`, all left samples followed by all right samples. S must be positive. Clamp to ±1, multiply by 32767, round ties away from zero and interleave as signed little-endian PCM16.
- Empty `ffmpeg: [str]` selects H.264/AAC for MP4 or VP9/Opus for WebM. Silence padding and trimming target floor(T × 32000 / 24) samples per channel for MP4, or T × 2000 after resampling to 48 kHz for WebM. AAC packet padding may appear in raw decodes.
- Custom arguments receive the full WAV and Y4M as in the Rust FFmpeg backend. Output-only options follow both inputs and precede the output path. For lossless fixture checks use `["-c:v","rawvideo","-c:a","pcm_s16le","-f","nut"]`. Whole arguments `{video}`, `{audio}` or `{out}` switch to a full template requiring `{out}`, e.g. `["-i","{video}","-an","-c:v","rawvideo","-f","nut","{out}"]`. Only accept trusted arguments and media. FFmpeg runs directly and can access other files.
- Each job creates a private sibling directory and renames a non-empty result into place on success. Input conversion buffers a whole Y4M or WAV in memory. Encoded file bytes depend on FFmpeg and differ from native encoders.

From the repository root, run the checks in a scratch copy.

```sh
export BLOOD_JOBS=1 PATH="$PWD/target/tenx/tools/bin:$PATH"
compiler="$PWD/target/tenx/blood/blood"
mkdir -p target/tenx/media-work
work=$(mktemp -d "$PWD/target/tenx/media-work/check.XXXXXX")
cp -R blood/h3media "$work/"
(cd "$work/h3media" && "$compiler" check && "$compiler" lint && "$compiler" test)
```

Tests use tiny synthetic tensors. The NUT test compares FFmpeg-decoded bytes with the white/red and stereo fixtures in `crates/mmh3-core/src/media.rs`. It also checks PNG truncation and still import, MP4 and WebM frame counts, WebM padding and trimming, and preservation of previous output on failure.

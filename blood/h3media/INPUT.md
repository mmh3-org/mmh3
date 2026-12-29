# Local reference inputs

Provide `std.sys.Fs` and `std.sys.Process` and handle `h3media.Error` and `std.sys.IoError`. Put FFmpeg and ffprobe on PATH. Use trusted local media. Both programs run directly with the file protocol enabled and can read local files referenced by a container.

- `still(path: str) -> Picture` reads one RGB frame.
- `clip(path: str, limit: u64) -> ReferenceClip` returns `frames: Vec<Picture>`, `fps: f64` and `sound: Option<Vec<f32>>`. Frames are in presentation order, with no frame rate conversion. The count is the largest 17n + 5 within both the limit and the decoded count. Fewer than five frames fail. The rate is the first video stream's average. The optional soundtrack covers the full audio stream.
- `audio(path: str) -> Vec<f32>` requires an audio track. Both audio paths take the first audio stream, duplicate mono or keep the first two channels, resample to 32 kHz and clamp to ±1. The left plane precedes the right plane.

Pictures contain native-size planar RGB floats in [0, 1]. Fit to the reference canvas in the caller before packing frames for the VAE. FFmpeg colour conversion, edit handling and resampling can differ from the native Rust backends.

The readers buffer up to 256 MiB of PPM data per picture sequence and 128 MiB of interleaved float audio. Truncated capture fails. Decoded float pictures need roughly four times the PPM payload in addition to the capture buffer.

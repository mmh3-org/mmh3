# H3 reference encoder

This capability-free Blood package appends operations to an existing `h3graph.Graph`. Load the VAE header under its original tensor names, including `encoder.*`, `quant_conv.*`, and the latent statistics. Append `h3reference/prepare.metal` after `ops.metal` in the same Metal source so it can use `load_value`. Include the existing `matmul.metal` library for `mpp_video_convolution`. Group dispatches use 256 threads. No Rust or Python runtime is involved.

## Interface

The graph functions below fail with `h3graph.Problem`. All dimensions are `u64`. The caller supplies contiguous FP32 RGB values in [0, 1], interleaved in frame, row, column, channel order. A flat buffer can be reshaped to three columns without a copy.

- `h3reference.encode_picture(mut g, pixels, height, width)? -> Posterior` takes a `height * width` by 3 buffer for one keyframe or edit image. Call once for each picture. Only the last temporal tap contributes.
- `h3reference.encode_clip(mut g, pixels, frames, height, width)? -> Posterior` takes a `frames * height * width` by 3 buffer. Each full group before the last contributes five tokens. The last contributes two and reads only five frames, repeating the final frame if needed.
- `h3reference.latent_frames(frames) -> u64` returns zero for zero, otherwise `5 * ceil(frames / 17) - 3`. A one-frame clip yields two tokens. A picture yields one.
- `p.mean` and `p.deviation` are unnormalised FP32 buffers with 24 rows and `p.frames * p.height * p.width` columns. These dimensions are latent units, with spatial reduction by 16. Columns run in frame, row, column order.
- `h3reference.mean_latent(mut g, p)? -> h3graph.Buffer` normalises the raw mean by channel.
- `h3reference.sampled_latent(mut g, p, noise)? -> h3graph.Buffer` expects FP32 noise with the same shape as the mean. It rounds the sample to FP16 before channel normalisation. Both helpers return FP32 in the same layout and must use the graph that produced the posterior.

## Scope and verification

The graph targets the released six levels with two residual blocks each, four downsampling convolutions, 32 groups and 24 latent channels. Both inspected headers store the encoder in FP16, including the INT8 video VAE. Missing statistics use the picture constants only when the decoder projects to 768 outputs. Tiles are fixed at 256 pixels with a minimum overlap of 64. Each axis must be divisible by 16 and at least 32 pixels because reflection in the deepest convolution needs two positions. Zero frames are rejected. Input range, noise generation, media processing and conditioning placement belong to the caller.

Pure tests construct graphs from header-shaped fixtures, check buffer lifetimes and dispatch arguments, and evaluate the overlap map against the Rust `blend_encoded_tiles` example. They do not compile or execute Metal, read model payloads, or establish numerical parity on a device. GPU arithmetic, including contraction and exponential rounding, can differ from Rust CPU arithmetic.

# H3 VAE decoding

Call `h3vae.decode(mut g, latent, frames, height, width)?` with **latent** dimensions and an FP32 buffer shaped `[channels, frames * height * width]`. Strip any checkpoint prefix when registering tensors in the graph. Both standalone VAE files use the empty prefix. Keep `post_quant_conv.*`, `decoder.*` and the available `latents_mean` and `latents_std` entries. The graph accepts ordinary checkpoint order for SwiGLU weights.

The output holds FP32 RGB in [0, 1] with shape `[3, output_frames * (16 * height) * (16 * width)]`. The projection width determines the decoder.

- The FP16 picture checkpoint has 24 latent channels, 24 blocks of width 1024, four registers and 768 projection outputs. It accepts one frame and uses the release statistics when absent. Picture tiles share attention dispatches with separate heads per tile.
- The ConvRot INT8 video checkpoint has 24 latent channels, 36 blocks of width 2048, four registers and 3072 projection outputs. One latent frame yields one image. A sequence of 5n + 2 latent frames yields 17n + 5 output frames for positive n. Shorter final chunks repeat the last latent and trim the output.

The plain decode helper uses FP32. The CLI enables the accelerated mode of `decode_using` for FP16 picture projections, INT8 video blocks and the requested attention precision. The default tile side is 256 pixels with minimum overlaps of 64 pixels for pictures and 32 for video. Use `decode_tiled` with two additional arguments for the tile side and minimum overlap in pixels, both multiples of 16. Overlap must be smaller than the side.

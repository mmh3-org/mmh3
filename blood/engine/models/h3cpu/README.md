# h3cpu

`forward(weights, config, inputs)` runs one dense FP32 audio and video DiT call on the CPU. It returns a `DitTrace` with refined text, the packed hidden state after each block, and signed video and audio velocities in input order. Dot products, RMS reductions and softmax use FP64 accumulators. Retaining every block makes this suitable for small reference runs.

- Supply `DitWeights.tensors` as unique `h3file.F32Tensor` entries with checkpoint names such as `condition_proj.weight`. Strip any file-specific prefix. The curve table and inverse frequencies determine the AdaLN rank, grid size and rotary span.
- Build `DitInputs.layout` with `h3layout.PackedLayout.text_to_video` or `h3layout.PackedLayout.new`. Use `set_text_modalities` for mixed prompts. Provide unbatched row-major context [tokens, text_dim], video [channels, frames, height, width] and audio [channels, 2, frames].
- Supply one `Condition` per keyframe or reference segment in layout order. Use its segment kind, raw latent values with any conditioning noise already mixed in, and the latent width for video or zero for audio. A reference clip's soundtrack precedes its video.
- Provide the video sigma in [0, 1] and positive video and audio shifts. Invalid inputs and missing or misshapen weights raise `Problem`.

From the Blood workspace root, run `blood check h3cpu` and `blood test h3cpu -k h3cpu`. The tests read the repository's synthetic ComfyUI fixture. The forward pass itself needs no filesystem access.

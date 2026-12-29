# H3 audio VAE

Add the original checkpoint tensor names to `g.tensors` after stripping any configured prefix. Leave convolution weights in checkpoint order. Include `prepare.metal` alongside the existing Metal kernels when building the library. It supplies the encoder’s latent normalisation. For each decoder SnakeBeta activation, bind the host-computed parameters under the layer name ending in .act. Computing the exponentials on the host keeps 16-bit PCM rounding consistent with Rust.

All graph inputs and outputs are row-major FP32. For S sequences, T samples per sequence and F frames per sequence,

- `encode(mut g, waveform)?` takes [S, T] at 32 kHz in [−1, 1], pads each row on the right with zeros, and returns the normalised posterior mean [32 × S, F]. F is `latent_frames(T)`, rounded up at 800 samples per frame. The reference uses the mean directly and draws no posterior noise.
- `decode(mut g, latent)?` takes [32 × S, F] and returns clipped audio [S, 800 × F]. Latent row c × S + s holds channel c of sequence s. Trim the padded tail to T when reconstructing a waveform.

The graph records convolution packing on demand, including a separate pack per encoder sequence. It limits im2col buffers to 64 MiB for H3 shapes. The graph tests exercise dispatch and shape contracts only. Compare native results with the reference before relying on numerical parity, especially Metal exponentiation, division and multiply-add rounding where the reference prepares values on the CPU.

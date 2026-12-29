//! Sample rates, resampling and geometry of the audio VAE's latents.

/// Sample rate of the waveforms the audio VAE encodes and decodes.
pub const SAMPLE_RATE: usize = 32_000;
/// Samples per latent frame: the product of the encoder's strides and of the decoder's upsampling
/// rates.
pub const SAMPLES_PER_LATENT: usize = 800;
/// Latent frames per second.
pub const LATENT_RATE: usize = SAMPLE_RATE / SAMPLES_PER_LATENT;

/// Smallest chunk of at least 1024 input frames that gives the FFT filter a
/// whole-sample delay on both sides of the rate conversion.
pub fn resampling_chunk(input: usize, output: usize) -> Result<usize, &'static str> {
    if input == 0 || output == 0 {
        return Err("audio sample rates must be positive");
    }
    let (mut a, mut b) = (input, output);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    // The reduced ratio has at least one odd term. Two periods make both
    // lengths even, so removing half a chunk preserves the phase.
    // A rate from a file header can otherwise request enormous FFT plans
    // even for a few input samples. Bound both sides to 4 MiB per f32 plane.
    const MAX_FRAMES: usize = 1 << 20;
    let source = input / a;
    let target = output / a;
    let periods = 1024usize.div_ceil(source).next_multiple_of(2);
    if source > MAX_FRAMES / periods || target > MAX_FRAMES / periods {
        return Err("audio resampling chunk is too large");
    }
    Ok(source * periods)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft_chunks_keep_both_centres_on_a_sample() {
        for (source, target, length) in [
            (44_100, SAMPLE_RATE, 1_764),
            (44_100, 48_000, 1_176),
            (SAMPLE_RATE, 48_000, 1_024),
            (48_000, SAMPLE_RATE, 1_026),
            (192_000, SAMPLE_RATE, 1_032),
        ] {
            let n = resampling_chunk(source, target).unwrap();
            assert_eq!(n, length);
            assert_eq!(n % 2, 0);
            assert_eq!(n * target % (2 * source), 0);
        }
        assert!(resampling_chunk(0, SAMPLE_RATE).is_err());
        assert!(resampling_chunk(SAMPLE_RATE, 0).is_err());
        assert!(resampling_chunk(usize::MAX, 2).is_err());
        assert!(resampling_chunk(1, SAMPLE_RATE).is_err());
        assert!(resampling_chunk(1_000_000_001, SAMPLE_RATE).is_err());
    }
}

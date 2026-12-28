//! Audio files, decoded with Symphonia and resampled to the audio VAE's sample rate.

use mmh3_core::audio::{SAMPLE_RATE, resampling_chunk};
use mmh3_core::tensor::Tensor;
use rubato::{FftFixedInOut, Resampler};
use std::error::Error;
use std::fs::File;
use std::io;
use std::path::Path;
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::codecs::audio::well_known::{
    CODEC_ID_MP1, CODEC_ID_MP2, CODEC_ID_MP3, CODEC_ID_VORBIS,
};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

/// Channels of a waveform the audio VAE encodes, which are its latent's stereo axis.
const CHANNELS: usize = 2;

/// One channel per plane, as the file holds them.
struct Decoded {
    planes: Vec<Vec<f32>>,
    rate: usize,
}

/// Reads an audio file as a waveform `[2, samples]` in [−1, 1] at the audio VAE's sample rate.
/// Symphonia reads WAV, FLAC, MP3, AAC, ALAC, Ogg Vorbis, CAF, MP4 and Matroska files. A mono file
/// fills both channels and a file with more channels keeps the first two.
pub fn load_audio(path: &Path) -> Result<Tensor, Box<dyn Error>> {
    load_audio_if_any(path)?
        .ok_or_else(|| format!("{}: the file has no audio track", path.display()).into())
}

/// The waveform of a file that may carry no sound, such as the MP4 of a reference clip.
pub fn load_audio_if_any(path: &Path) -> Result<Option<Tensor>, Box<dyn Error>> {
    let Some(decoded) = decode(path)? else {
        return Ok(None);
    };
    let waveform = resample(stereo(decoded.planes), decoded.rate)?;
    let samples = waveform[0].len();
    let mut data = Vec::with_capacity(CHANNELS * samples);
    for channel in &waveform {
        // Float files may carry samples outside the range the VAE was trained on.
        for &value in channel {
            if !value.is_finite() {
                return Err(format!("{}: non-finite reference audio", path.display()).into());
            }
            data.push(value.clamp(-1.0, 1.0));
        }
    }
    Ok(Some(Tensor::new(vec![CHANNELS, samples], data)))
}

/// Decodes the file's default audio track into one vector per channel, with its sample rate, or
/// nothing when the file carries no sound.
fn decode(path: &Path) -> Result<Option<Decoded>, Box<dyn Error>> {
    let file = File::open(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let stream = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(extension) = path.extension().and_then(|extension| extension.to_str()) {
        hint.with_extension(extension);
    }
    let mut format = symphonia::default::get_probe()
        .probe(
            &hint,
            stream,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|error| format!("{}: {error}", path.display()))?;
    let Some(track) = format.default_track(TrackType::Audio) else {
        return Ok(None);
    };
    // Symphonia reports the whole media, so the edit list or the iTunes tag of an MP4, which hides
    // the priming a codec needs, is read separately.
    let mut length = track.num_frames.map(|frames| frames as usize);
    let track_id = track.id;
    let parameters = track
        .codec_params
        .as_ref()
        .and_then(|parameters| parameters.audio())
        .ok_or_else(|| {
            format!(
                "{}: the audio track has no codec parameters",
                path.display()
            )
        })?;
    let mut delay = track.delay.unwrap_or(0) as usize;
    let trims_packets = matches!(
        parameters.codec,
        CODEC_ID_MP1 | CODEC_ID_MP2 | CODEC_ID_MP3 | CODEC_ID_VORBIS
    );
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(parameters, &AudioDecoderOptions::default())
        .map_err(|error| format!("{}: {error}", path.display()))?;

    let mut planes: Vec<Vec<f32>> = Vec::new();
    let mut decoded = Vec::new();
    let mut rate = 0;
    loop {
        let packet = match format.next_packet() {
            Ok(Some(packet)) => packet,
            Ok(None) => break,
            // A truncated file ends where its samples end, as it would for a player.
            Err(SymphoniaError::IoError(error)) if error.kind() == io::ErrorKind::UnexpectedEof => {
                break;
            }
            Err(error) => return Err(format!("{}: {error}", path.display()).into()),
        };
        if packet.track_id != track_id {
            continue;
        }
        // Keep the decoder's overlap and padding handling. A track can also declare priming
        // that is absent from its packets, as in CAF with MPEG audio.
        if trims_packets {
            delay = delay.saturating_sub(usize::try_from(packet.trim_start.get())?);
        }
        let audio = match decoder.decode(&packet) {
            Ok(audio) => audio,
            // A damaged packet is skipped and the rest of the file still decodes.
            Err(SymphoniaError::DecodeError(_) | SymphoniaError::IoError(_)) => continue,
            Err(error) => return Err(format!("{}: {error}", path.display()).into()),
        };
        if audio.frames() == 0 {
            continue;
        }
        let packet_rate = audio.spec().rate() as usize;
        audio.copy_to_vecs_planar(&mut decoded);
        if planes.is_empty() {
            planes = vec![Vec::new(); decoded.len()];
            rate = packet_rate;
        } else if packet_rate != rate || decoded.len() != planes.len() {
            return Err(format!(
                "{}: the sample rate or the channel count changes inside the file",
                path.display()
            )
            .into());
        }
        for (channel, decoded) in planes.iter_mut().zip(&decoded) {
            channel.extend_from_slice(decoded);
        }
    }
    if rate == 0 || planes.is_empty() {
        return Err(format!("{}: the audio track has no samples", path.display()).into());
    }
    if let Ok(Some((skip, samples))) = mmh3_input::mp4::audio_trim_for(path, track_id, rate as u32)
    {
        delay = delay.max(usize::try_from(skip)?);
        length = Some(usize::try_from(samples)?);
    }
    for channel in &mut planes {
        channel.drain(..delay.min(channel.len()));
        if let Some(length) = length {
            channel.truncate(length);
        }
    }
    if planes[0].is_empty() {
        return Err(format!("{}: the audio track has no samples", path.display()).into());
    }
    Ok(Some(Decoded { planes, rate }))
}

/// The latent's stereo axis holds two channels, so a mono file fills both and a file with more
/// channels keeps the first two.
fn stereo(mut planes: Vec<Vec<f32>>) -> Vec<Vec<f32>> {
    if planes.len() == 1 {
        planes.push(planes[0].clone());
    } else {
        planes.truncate(CHANNELS);
    }
    planes
}

/// A resampler to the VAE's rate whose delay is a whole number of output samples.
fn resampler(rate: usize) -> Result<FftFixedInOut<f32>, Box<dyn Error>> {
    let chunk = resampling_chunk(rate, SAMPLE_RATE)?;
    Ok(FftFixedInOut::new(rate, SAMPLE_RATE, chunk, CHANNELS)?)
}

/// Resamples to the VAE's rate with the FFT resampler, whose delay is removed from the output.
fn resample(planes: Vec<Vec<f32>>, rate: usize) -> Result<Vec<Vec<f32>>, Box<dyn Error>> {
    if rate == SAMPLE_RATE {
        return Ok(planes);
    }
    if rate == 0 {
        return Err("audio sample rate must be positive".into());
    }
    if planes.iter().flatten().any(|value| !value.is_finite()) {
        return Err("non-finite reference audio before resampling".into());
    }
    let source = planes[0].len();
    let target = usize::try_from(source as u128 * SAMPLE_RATE as u128 / rate as u128)?;
    if target == 0 {
        return Err(format!(
            "{source} samples at {rate} Hz are shorter than one sample at the VAE's rate"
        )
        .into());
    }
    let mut resampler = resampler(rate)?;
    let delay = resampler.output_delay();
    let mut output = vec![Vec::new(); CHANNELS];
    let mut offset = 0;
    while output[0].len() < delay + target {
        let needed = resampler.input_frames_next();
        let mut input = vec![vec![0.0f32; needed]; CHANNELS];
        let count = needed.min(source - offset);
        for (channel, input) in input.iter_mut().enumerate() {
            input[..count].copy_from_slice(&planes[channel][offset..offset + count]);
        }
        offset += count;
        for (channel, chunk) in output.iter_mut().zip(resampler.process(&input, None)?) {
            channel.extend(chunk);
        }
    }
    for channel in &mut output {
        channel.drain(..delay);
        channel.truncate(target);
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mmh3_core::media::write_wav;
    use std::f32::consts::TAU;
    use std::io::BufWriter;

    /// A sine of `frequency` Hz per channel, the second one at half the amplitude.
    fn sine(channels: usize, samples: usize, rate: usize, frequency: f32) -> Tensor {
        let mut data = Vec::with_capacity(channels * samples);
        for channel in 0..channels {
            let amplitude = 0.8 / (channel + 1) as f32;
            data.extend(
                (0..samples).map(|sample| {
                    amplitude * (TAU * frequency * sample as f32 / rate as f32).sin()
                }),
            );
        }
        Tensor::new(vec![channels, samples], data)
    }

    fn write(directory: &Path, waveform: &Tensor, rate: usize) -> std::path::PathBuf {
        let path = directory.join("audio.wav");
        let file = File::create(&path).unwrap();
        let mut writer = BufWriter::new(file);
        write_wav(&mut writer, waveform, rate).unwrap();
        path
    }

    #[test]
    fn trims_mp3_priming_and_padding_once() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("silence.mp3");
        // An Info frame and five silent MPEG-1 Layer III frames, mono at 32 kHz and 128 kbps.
        let mut frame = [0; 576];
        frame[..4].copy_from_slice(&[0xff, 0xfb, 0x98, 0xc0]);
        let mut stream = frame.repeat(6);
        stream[21..25].copy_from_slice(b"Info");
        stream[25..29].copy_from_slice(&1u32.to_be_bytes());
        stream[29..33].copy_from_slice(&5u32.to_be_bytes());
        stream[33..42].copy_from_slice(b"LAME3.100");
        // Two 12-bit fields encode 576 samples of priming and 1,152 samples of padding.
        stream[54..57].copy_from_slice(&[0x24, 0x04, 0x80]);
        std::fs::write(&path, &stream).unwrap();
        let read = load_audio(&path).unwrap();
        assert_eq!(read.shape, vec![2, 5 * 1152 - 576 - 1152]);
        assert!(read.data.iter().all(|&sample| sample == 0.0));

        // Damage the middle frame. Its loss must not expose the final packet's padding.
        stream[3 * 576 + 6..3 * 576 + 12].fill(0xff);
        std::fs::write(&path, stream).unwrap();
        assert_eq!(
            load_audio(&path).unwrap().shape,
            vec![2, 4 * 1152 - 576 - 1152]
        );
    }

    #[test]
    fn a_caf_packet_table_can_carry_the_only_mpeg_delay() {
        // The CAF packet table declares 1,105 priming frames. Its MP3 packets have no trim.
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/impulse.caf");
        let audio = load_audio(&path).unwrap();
        assert_eq!(audio.shape, vec![2, 32_000]);
        assert_eq!(peak(&audio), 8_000);
    }

    fn peak(audio: &Tensor) -> usize {
        audio.data[..audio.shape[1]]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .unwrap()
            .0
    }

    #[test]
    fn vorbis_starts_on_the_same_sample_in_ogg_and_matroska() {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        // The same 32 kHz packets carry an impulse at 250 ms. Only Ogg declares the end padding.
        let ogg = load_audio(&fixtures.join("impulse.ogg")).unwrap();
        let mkv = load_audio(&fixtures.join("impulse.mka")).unwrap();
        assert_eq!(ogg.shape, vec![2, 32_000]);
        assert_eq!(mkv.shape, vec![2, 32_832]);
        assert_eq!(peak(&ogg), 8_000);
        for (a, b) in ogg.data.chunks(32_000).zip(mkv.data.chunks(32_832)) {
            assert_eq!(a, &b[..a.len()]);
        }
    }

    #[test]
    fn rejects_non_finite_float_audio_and_clips_finite_values() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("float.wav");
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.5, -1.5] {
            let mut wav = b"RIFF\x28\0\0\0WAVEfmt \x10\0\0\0\x03\0\x01\0".to_vec();
            wav.extend_from_slice(&32_000u32.to_le_bytes());
            wav.extend_from_slice(&128_000u32.to_le_bytes());
            wav.extend_from_slice(b"\x04\0\x20\0data\x04\0\0\0");
            wav.extend_from_slice(&value.to_le_bytes());
            std::fs::write(&path, wav).unwrap();
            if value.is_finite() {
                assert_eq!(load_audio(&path).unwrap().data, vec![value.signum(); 2]);
            } else {
                assert!(load_audio(&path).is_err());
            }
        }
    }

    #[test]
    fn reads_a_stereo_file_at_the_vae_rate() {
        let directory = tempfile::tempdir().unwrap();
        let waveform = sine(2, 4_000, SAMPLE_RATE, 1_000.0);
        let path = write(directory.path(), &waveform, SAMPLE_RATE);
        let read = load_audio(&path).unwrap();
        assert_eq!(read.shape, vec![2, 4_000]);
        // 16-bit PCM quantizes the samples, everything else is untouched.
        for (read, written) in read.data.iter().zip(&waveform.data) {
            assert!((read - written).abs() < 1e-4, "{read} against {written}");
        }
    }

    #[test]
    fn fills_both_channels_from_a_mono_file() {
        let directory = tempfile::tempdir().unwrap();
        let waveform = sine(1, 1_000, SAMPLE_RATE, 500.0);
        let path = write(directory.path(), &waveform, SAMPLE_RATE);
        let read = load_audio(&path).unwrap();
        assert_eq!(read.shape, vec![2, 1_000]);
        assert_eq!(read.data[..1_000], read.data[1_000..]);
    }

    #[test]
    fn resamples_a_48_khz_file() {
        let directory = tempfile::tempdir().unwrap();
        let path = write(directory.path(), &sine(2, 24_000, 48_000, 1_000.0), 48_000);
        let read = load_audio(&path).unwrap();
        assert_eq!(read.shape, vec![2, 16_000]);
        // The same tone at the VAE's rate, in phase. The FFT resampler rings at both edges.
        let expected = sine(2, 16_000, SAMPLE_RATE, 1_000.0);
        for channel in 0..2 {
            for sample in 500..15_500 {
                let index = channel * 16_000 + sample;
                let (read, expected) = (read.data[index], expected.data[index]);
                assert!(
                    (read - expected).abs() < 0.02,
                    "channel {channel} sample {sample}: {read} against {expected}"
                );
            }
        }
    }

    #[test]
    fn rejects_short_or_unbounded_inputs_before_creating_fft_plans() {
        assert!(resample(vec![vec![f32::NAN; 48]; CHANNELS], 48_000).is_err());
        for rate in [0, 48_000, 1_000_000_001] {
            assert!(resample(vec![vec![0.0]; CHANNELS], rate).is_err());
        }
    }

    #[test]
    fn resamples_every_common_rate_in_phase() {
        const FREQUENCY: f64 = 1_000.0;
        for rate in [
            8_000, 11_025, 12_000, 16_000, 22_050, 24_000, 44_100, 48_000, 64_000, 88_200, 96_000,
            176_400, 192_000,
        ] {
            let resampler = resampler(rate).unwrap();
            let (input, output) = (
                resampler.input_frames_next(),
                resampler.output_frames_next(),
            );
            assert_eq!((input % 2, output % 2), (0, 0), "{rate} Hz");
            assert_eq!(input * SAMPLE_RATE, output * rate, "{rate} Hz");

            let step = std::f64::consts::TAU * FREQUENCY / rate as f64;
            let tone: Vec<f32> = (0..rate * 2 / 5)
                .map(|sample| (step * sample as f64).sin() as f32)
                .collect();
            let read = resample(vec![tone.clone(), tone], rate).unwrap();
            assert_eq!(read[0].len(), SAMPLE_RATE * 2 / 5, "{rate} Hz");
            // Correlating whole periods away from the edges with the tone and its quadrature
            // gives how far the output leads.
            let step = std::f64::consts::TAU * FREQUENCY / SAMPLE_RATE as f64;
            let (mut sine, mut cosine) = (0.0, 0.0);
            for (sample, &value) in read[0].iter().enumerate().take(9_600).skip(3_200) {
                let value = f64::from(value);
                sine += value * (step * sample as f64).sin();
                cosine += value * (step * sample as f64).cos();
            }
            let lead = cosine.atan2(sine) / step;
            assert!(lead.abs() < 1e-3, "{rate} Hz leads by {lead} samples");
        }
    }
}

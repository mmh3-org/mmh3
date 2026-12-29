//! Text-to-video generation with a synchronized soundtrack, written to a file.
//!
//! The command and the server both arrive here with the same arguments, since a form field and a
//! command-line option stand for the same thing and turning one into the other is all the server
//! does with them. What they generate is therefore the same run.

use crate::cli::{parse_options, split_ffmpeg_arguments};
#[cfg(not(any(feature = "cuda", feature = "metal")))]
use crate::generation::sample;
use crate::generation::{FLAGS, OPTIONS, Settings};
#[cfg(any(feature = "cuda", feature = "metal"))]
use crate::models::{AUDIO_VAE_FILE, option_path, video_vae_path};
#[cfg(any(feature = "cuda", feature = "metal"))]
use mmh3_core::safetensors::SafeTensors;
#[cfg(any(feature = "cuda", not(feature = "metal")))]
use mmh3_core::worker::CAPABILITY_DECODE_AUDIO;
use mmh3_core::worker::CAPABILITY_DECODE_VIDEO;
use std::collections::HashMap;
use std::error::Error;
use std::path::Path;

fn command_options<'a>(
    arguments: &'a [String],
    usage: &str,
) -> Result<HashMap<&'a str, &'a str>, Box<dyn Error>> {
    parse_options(
        arguments,
        &[
            OPTIONS,
            &["out", "audio-vae", "save-draft", "resume-draft"],
            #[cfg(feature = "metal")]
            &["dit-weights", "seeds", "batch-size"],
        ]
        .concat(),
        FLAGS,
        usage,
    )
}

fn output_shape(
    options: &HashMap<&str, &str>,
    settings: &Settings,
) -> Result<mmh3_core::generation::GenerationShape, Box<dyn Error>> {
    if options.contains_key("save-draft") {
        settings.preview_shape(options)
    } else {
        Ok(settings.shape)
    }
}

/// Generates video and audio, then passes the decoded media to the selected output backend.
/// `usage` is what an argument this does not understand is answered with.
#[cfg(any(feature = "cuda", feature = "metal"))]
pub fn run(arguments: &[String], usage: &'static str) -> Result<(), Box<dyn Error>> {
    use crate::generation::{SampledVideo, sample_videos};
    use mmh3_core::generation::FPS;
    #[cfg(feature = "cuda")]
    use mmh3_cuda::audio_vae::{CudaAudioDecoder as AudioDecoder, SAMPLE_RATE};
    #[cfg(feature = "cuda")]
    use mmh3_cuda::vae::dwd::CudaDwdDecoder as DwdDecoder;
    #[cfg(feature = "metal")]
    use mmh3_metal::audio_vae::{MetalAudioDecoder as AudioDecoder, SAMPLE_RATE};
    #[cfg(feature = "metal")]
    use mmh3_metal::vae::dwd::MetalDwdDecoder as DwdDecoder;
    use mmh3_output::MediaSpec;
    use std::time::Instant;

    let (arguments, ffmpeg_arguments) = split_ffmpeg_arguments(arguments);
    let options = command_options(arguments, usage)?;
    #[cfg(feature = "cuda")]
    {
        mmh3_cuda::check_device()?;
        // Before the models load, which takes seconds a run that cannot compute would waste.
        if options.get("linear-precision").copied() == Some("nvfp4") {
            mmh3_cuda::nvfp4::check_supported()?;
        }
        crate::models::load_algorithm_cache();
    }
    #[cfg(feature = "metal")]
    let batch = crate::seeds::Batch::parse(&options)?;
    let dwd_path = crate::models::model_file(&options, "dwd", &["patches", "loras"])?;
    let dwd_file = if let Some(path) = dwd_path.as_deref() {
        if options.contains_key("patch") {
            return Err("--dwd already applies the adapter as a patch".into());
        }
        let file = SafeTensors::open(Path::new(path))?;
        if file
            .get("diffusion_model.dwd_norm_out.linear.weight")
            .is_none()
        {
            return Err("--dwd needs an adapter converted with tools/models/pih3_patch.py".into());
        }
        DwdDecoder::validate(&file)?;
        Some(file)
    } else {
        None
    };
    let template = *options.get("out").ok_or(usage)?;
    let path_for = |seed: u64| {
        #[cfg(feature = "metal")]
        if batch.is_some() {
            return crate::seeds::Batch::path(template, seed);
        }
        let _ = seed;
        Path::new(template).to_path_buf()
    };
    // Where the video goes is checked before this machine's cards are lent, so that a run that
    // could not write it starts no worker.
    let prepare = |settings: &Settings, seed| {
        if options.contains_key("save-draft") {
            let path = video_vae_path(&options)?;
            if !Path::new(&path).is_file() {
                return Err(format!("a draft preview needs a video VAE at {path}").into());
            }
        }
        let shape = output_shape(&options, settings)?;
        let spec = MediaSpec {
            width: shape.width,
            height: shape.height,
            frames: shape.frames,
            fps: FPS,
            sample_rate: SAMPLE_RATE,
            channels: 2,
        };
        crate::output::prepare(ffmpeg_arguments, spec, &path_for(seed))
    };
    let (settings, first) = Settings::parse_then(&options, arguments, |settings| {
        #[cfg(feature = "metal")]
        let seed = batch
            .as_ref()
            .map_or(settings.seed, crate::seeds::Batch::first);
        #[cfg(feature = "cuda")]
        let seed = settings.seed;
        prepare(settings, seed)
    })?;
    let mut first = Some(first);
    #[cfg(feature = "metal")]
    let mut refiner = None;
    let mut audio_decoder = None;
    let mut video_decoder = None;
    sample_videos(
        &options,
        &settings,
        dwd_file.as_ref(),
        #[cfg(feature = "metal")]
        batch.as_ref(),
        |seed, video, audio| {
            #[cfg(feature = "metal")]
            let options = crate::generation::supporting_options(&settings.workers, &options);
            #[cfg(feature = "metal")]
            let more = batch.as_ref().is_some_and(|seeds| seeds.has_next(seed));
            #[cfg(feature = "cuda")]
            let more = false;
            let video_path = path_for(seed);
            let mut output = match first.take() {
                Some(output) => output,
                None => prepare(&settings, seed)?,
            };

            // The audio goes to a worker on a connection of its own, since a worker finishes its share of
            // the video before this machine finishes blending its own and is idle until then.
            #[cfg(feature = "cuda")]
            let remote_audio = crate::worker::RemoteAudio::start(
                settings.workers_owned(CAPABILITY_DECODE_AUDIO),
                settings.token.clone(),
                crate::worker::AUDIO_VAE_ROLE,
                &audio,
            );

            match video {
                SampledVideo::Latent(video) => decode_video(
                    &options,
                    &settings,
                    &video,
                    &mut output,
                    &mut video_decoder,
                    more,
                )?,
                SampledVideo::Dwd(features) => {
                    let started = Instant::now();
                    let file = dwd_file.as_ref().expect("DWD output uses a DWD adapter");
                    #[cfg(feature = "cuda")]
                    {
                        let frames = crate::resident::with_room(|| {
                            Ok(DwdDecoder::load(file)?.decode(&features)?)
                        })?;
                        output.write_cuda_video(&frames)?;
                    }
                    #[cfg(feature = "metal")]
                    {
                        let linear = crate::metal::linear_precision(&options)?;
                        let attention = crate::metal::attention_precision(&options)?;
                        let frames = if crate::generation::keeps_models() {
                            let key = (file.local_identity(), linear, attention);
                            crate::resident::Table::new(crate::resident::current_device())
                                .with_room(|models| {
                                    Ok(models.dwd_decoder(file, key)?.decode(&features)?)
                                })?
                        } else {
                            let decoder = match &refiner {
                                Some(decoder) => decoder,
                                None => refiner.insert(DwdDecoder::load(file, linear, attention)?),
                            };
                            decoder.decode(&features)?
                        };
                        if !more {
                            refiner = None;
                        }
                        output.write_metal_video(&frames)?;
                    }
                    println!(
                        "refined and submitted the video with DWD in {:.1} s",
                        started.elapsed().as_secs_f64()
                    );
                    #[cfg(feature = "cuda")]
                    crate::models::save_algorithm_cache();
                }
            }
            let started = Instant::now();
            #[cfg(feature = "cuda")]
            let remote_waveform = remote_audio.take()?;
            #[cfg(not(feature = "cuda"))]
            let remote_waveform: Option<mmh3_core::tensor::Tensor> = None;
            let waveform = match remote_waveform {
                Some(waveform) => {
                    println!(
                        "took the audio from a worker in {:.1} s",
                        started.elapsed().as_secs_f64()
                    );
                    waveform
                }
                None => {
                    let path = option_path(&options, "audio-vae", AUDIO_VAE_FILE)?;
                    let waveform = if crate::generation::keeps_models() {
                        let key = SafeTensors::open(Path::new(&path))?.local_identity();
                        crate::resident::Table::new(crate::resident::current_device()).with_room(
                            |models| {
                                Ok(models
                                    .audio_decoder(Path::new(&path), key)?
                                    .decode(&audio)?)
                            },
                        )?
                    } else {
                        let decoder = match &audio_decoder {
                            Some(decoder) => decoder,
                            None => audio_decoder.insert(AudioDecoder::load(
                                &SafeTensors::open(Path::new(&path))?,
                                "",
                            )?),
                        };
                        decoder.decode(&audio)?
                    };
                    println!(
                        "decoded the audio in {:.1} s",
                        started.elapsed().as_secs_f64()
                    );
                    waveform
                }
            };
            let started = Instant::now();
            output.write_audio(waveform)?;
            output.finish()?;
            println!(
                "wrote {} in {:.1} s",
                video_path.display(),
                started.elapsed().as_secs_f64()
            );
            Ok(())
        },
    )
}

#[cfg(any(feature = "cuda", feature = "metal"))]
fn decode_video(
    options: &std::collections::HashMap<&str, &str>,
    settings: &Settings,
    video: &mmh3_core::tensor::Tensor,
    output: &mut crate::output::PreparedOutput,
    kept: &mut Option<crate::resident::VideoDecoder>,
    more: bool,
) -> Result<(), Box<dyn Error>> {
    #[cfg(feature = "cuda")]
    use mmh3_cuda::vae::{
        CudaVideoDecoder as VideoDecoder, DEFAULT_TILE_OVERLAP_MIN, DEFAULT_TILE_SIZE,
    };
    #[cfg(feature = "metal")]
    use mmh3_metal::vae::{
        DEFAULT_TILE_OVERLAP_MIN, DEFAULT_TILE_SIZE, MetalVideoDecoder as VideoDecoder,
    };
    use std::time::Instant;

    let started = Instant::now();
    let path = video_vae_path(options)?;
    let file = SafeTensors::open(Path::new(&path))?;
    // A run with workers hands every chunk out and only puts the canvases together, so it reads
    // the weights that made them only if one never arrives.
    let chunks_out = settings.workers_for(CAPABILITY_DECODE_VIDEO);
    #[allow(unused_mut)]
    let mut decoder = match kept.take() {
        Some(decoder) => decoder,
        None if chunks_out.is_empty() => {
            VideoDecoder::load(&file, "", DEFAULT_TILE_SIZE, DEFAULT_TILE_OVERLAP_MIN)?
        }
        None => VideoDecoder::to_assemble(&file, "", DEFAULT_TILE_SIZE, DEFAULT_TILE_OVERLAP_MIN)?,
    };
    #[cfg(feature = "metal")]
    decoder.set_precision(
        crate::metal::default_linear_precision(),
        crate::metal::attention_precision(options)?,
    )?;
    // Chunks of the decode go to whichever machines answer, and this one walks the rest while
    // they work. A chunk that does not come back is decoded here.
    let mut remote = crate::worker::RemoteCanvases::start(
        crate::worker::connect_all(&chunks_out, &settings.token),
        crate::worker::VIDEO_VAE_ROLE,
        video,
        decoder.plan(video)?.chunks,
        DEFAULT_TILE_SIZE,
        DEFAULT_TILE_OVERLAP_MIN,
    );
    if !remote.chunks().is_empty() {
        println!("chunks {:?} decode elsewhere", remote.chunks());
    }
    let mut release = |decoder| {
        if more {
            *kept = Some(decoder);
        }
    };
    #[cfg(feature = "cuda")]
    {
        // The card this machine lends a worker of its own holds its models, and the decode makes
        // room beside them. A canvas it took is one the workers do not send twice, so trying again
        // asks them for those chunks once more.
        let mut again: Option<crate::worker::RemoteCanvases> = None;
        let mut taken = Vec::new();
        let decoded = crate::resident::with_room(|| {
            let decoded = decoder.decode_device_with(video, &mut |chunk| {
                let canvas = match again.as_mut() {
                    Some(again) if again.chunks().contains(&chunk) => again.take(chunk)?,
                    _ => remote.take(chunk)?,
                };
                if canvas.is_some() && !taken.contains(&chunk) {
                    taken.push(chunk);
                }
                Ok(canvas)
            });
            if matches!(&decoded, Err(error) if error.is_out_of_memory()) && !taken.is_empty() {
                again = Some(crate::worker::RemoteCanvases::start_for(
                    crate::worker::connect_all(&chunks_out, &settings.token),
                    crate::worker::VIDEO_VAE_ROLE,
                    video,
                    taken.clone(),
                    DEFAULT_TILE_SIZE,
                    DEFAULT_TILE_OVERLAP_MIN,
                ));
            }
            Ok(decoded?)
        })?;
        release(decoder);
        output.write_cuda_video(&decoded)?;
        // The sampling saved what it chose, and the decode has chosen for shapes of its own since.
        crate::models::save_algorithm_cache();
    }
    #[cfg(feature = "metal")]
    if output.streams_metal_video() {
        decoder.decode_stream_with(video, &mut |chunk| remote.take(chunk), |frames| {
            output
                .write_metal_video_chunk(frames)
                .map_err(|e| mmh3_metal::Error::new(e.to_string()))
        })?;
        release(decoder);
    } else {
        let decoded = decoder.decode_device_with(video, &mut |chunk| remote.take(chunk))?;
        release(decoder);
        output.write_metal_video(&decoded)?;
    }
    println!(
        "decoded and submitted the video with {path} in {:.1} s",
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

/// The same generation on a machine with no device of its own: the prompt, the steps, the decode
/// and the soundtrack all happen on the workers, and this process holds the plan and the file.
#[cfg(not(any(feature = "cuda", feature = "metal")))]
pub fn run(arguments: &[String], usage: &'static str) -> Result<(), Box<dyn Error>> {
    use crate::worker::{AUDIO_VAE_ROLE, RemoteAudio, VIDEO_VAE_ROLE, decode_whole_on_worker};
    use mmh3_core::audio::SAMPLE_RATE;
    use mmh3_core::generation::FPS;
    use mmh3_output::MediaSpec;
    use std::time::Instant;

    let (arguments, ffmpeg_arguments) = split_ffmpeg_arguments(arguments);
    let options = command_options(arguments, usage)?;
    let video_path = Path::new(options.get("out").ok_or(usage)?).to_path_buf();
    let settings = Settings::parse(&options, arguments)?;
    if settings.workers.is_empty() {
        return Err("this build runs nothing of its own: name a worker with --worker".into());
    }
    let shape = output_shape(&options, &settings)?;
    let spec = MediaSpec {
        width: shape.width,
        height: shape.height,
        frames: shape.frames,
        fps: FPS,
        sample_rate: SAMPLE_RATE,
        channels: 2,
    };
    let mut output = crate::output::prepare(ffmpeg_arguments, spec, &video_path)?;
    let (video, audio) = sample(&options, &settings)?;

    // The audio goes on a connection of its own while the video decodes, as it does anywhere else.
    let remote_audio = RemoteAudio::start(
        settings.workers_owned(CAPABILITY_DECODE_AUDIO),
        settings.token.clone(),
        AUDIO_VAE_ROLE,
        &audio,
    );

    let started = Instant::now();
    let frames = decode_whole_on_worker(
        &settings.workers_owned(CAPABILITY_DECODE_VIDEO),
        &settings.token,
        VIDEO_VAE_ROLE,
        &video,
    )
    .ok_or("no worker decoded the video: name one that holds the video VAE with --worker")?;
    println!(
        "took {} frames from a worker in {:.1} s",
        frames.frames,
        started.elapsed().as_secs_f64()
    );
    output.write_host_video(frames)?;

    let started = Instant::now();
    let waveform = remote_audio
        .take()?
        .ok_or("no worker decoded the audio: name one that holds the audio VAE with --worker")?;
    println!(
        "took the audio from a worker in {:.1} s",
        started.elapsed().as_secs_f64()
    );
    output.write_audio(waveform)?;
    output.finish()?;
    println!(
        "wrote {} in {:.1} s",
        video_path.display(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cli_preview_sets_the_output_size_on_any_leader() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("draft.safetensors");
        let mut args = [
            "--save-draft",
            path.to_str().unwrap(),
            "--draft-steps",
            "1",
            "--width",
            "640",
            "--height",
            "384",
            "--frames",
            "73",
        ]
        .map(str::to_owned);
        let dimensions = |args: &[String]| {
            let options = command_options(args, "usage").unwrap();
            let settings = Settings::read_inputs(&options, args, &[], String::new()).unwrap();
            let shape = output_shape(&options, &settings).unwrap();
            (shape.width, shape.height, shape.frames)
        };
        assert_eq!(dimensions(&args), (320, 192, 73));
        std::fs::write(path, b"draft").unwrap();
        args[0] = "--resume-draft".into();
        assert_eq!(dimensions(&args), (640, 384, 73));
    }
}

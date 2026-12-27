#![cfg(all(feature = "metal", target_os = "macos"))]
//! Exercises the real CLI with the existing small golden models and an independent MP4 decoder.
use mmh3_core::{
    safetensors::{SafeTensors, write_f32},
    tensor::Tensor,
};
use std::{path::Path, process::Command};

fn extract_model(fixture: &str, path: &Path) {
    let file = SafeTensors::open(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(fixture),
    )
    .unwrap();
    let tensors: Vec<_> = file
        .tensors()
        .iter()
        .filter_map(|info| {
            info.name
                .strip_prefix("weight.")
                .map(|name| (name, Tensor::load(&file, info).unwrap()))
        })
        .collect();
    let values: Vec<_> = tensors
        .iter()
        .map(|(name, tensor)| (*name, tensor.shape.as_slice(), tensor.data.as_slice()))
        .collect();
    write_f32(path, &values, &[]).unwrap();
}

#[test]
fn samples_decodes_and_writes_native_mp4_without_ffmpeg() {
    generate(false, "5");
}

#[test]
fn samples_decodes_and_writes_mp4_with_ffmpeg_override() {
    generate(true, "5");
}

#[test]
fn streams_multiple_temporal_chunks_to_native_mp4() {
    generate(false, "39");
}

fn fixture_command(dir: &Path) -> Command {
    let dit = dir.join("dit.safetensors");
    let video = dir.join("video.safetensors");
    let audio = dir.join("audio.safetensors");
    extract_model("dit_tiny.safetensors", &dit);
    extract_model("vae_tiny.safetensors", &video);
    extract_model("audio_vae_tiny.safetensors", &audio);
    let fixture = SafeTensors::open(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/dit_tiny.safetensors"),
    )
    .unwrap();
    let context = Tensor::load(&fixture, fixture.get("input.context").unwrap()).unwrap();
    let context_path = dir.join("context.safetensors");
    write_f32(
        &context_path,
        &[("context", &context.shape, &context.data)],
        &[],
    )
    .unwrap();
    let mut command = Command::new(env!("CARGO_BIN_EXE_mmh3"));
    command
        .arg("generate")
        .arg("--context")
        .arg(&context_path)
        .arg("--dit")
        .arg(&dit)
        .arg("--video-vae")
        .arg(&video)
        .arg("--audio-vae")
        .arg(&audio);
    command
}

#[test]
fn single_seed_releases_the_transformer_before_decoding() {
    let dir = tempfile::tempdir().unwrap();
    let destination = dir.path().join("bounded.nut");
    // The tiny decoder and its working buffers fit in 8 MiB by themselves.
    let result = fixture_command(dir.path())
        .args([
            "--width",
            "64",
            "--height",
            "64",
            "--frames",
            "5",
            "--steps",
            "1",
            "--linear-precision",
            "fp32",
            "--attention-precision",
            "fp32",
            "--vram-budget",
            "0.0078125",
            "--out",
        ])
        .arg(&destination)
        .args([
            "--ffmpeg",
            "-loglevel",
            "error",
            "-c:v",
            "rawvideo",
            "-threads",
            "1",
            "-c:a",
            "pcm_f32le",
        ])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(destination.metadata().unwrap().len() > 0);
}

#[test]
fn packed_and_tail_seeds_match_independent_drafts_with_fresh_noise() {
    let dir = tempfile::tempdir().unwrap();
    let command = fixture_command(dir.path());
    let run = |seeds: &[&str], output: &str| {
        let mut process = Command::new(command.get_program());
        let result = process
            .args(command.get_args())
            .args([
                "--width",
                "64",
                "--height",
                "64",
                "--frames",
                "5",
                "--steps",
                "3",
                "--draft-steps",
                "1",
                "--sampler",
                "renoise",
            ])
            .args(seeds)
            .arg("--out")
            .arg(dir.path().join(output))
            .args([
                "--ffmpeg",
                "-loglevel",
                "error",
                "-c:v",
                "rawvideo",
                "-threads",
                "1",
                "-c:a",
                "pcm_f32le",
            ])
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
    };
    let streams = |name: &str| {
        let output = Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(dir.path().join(name))
            .args([
                "-map",
                "0:v",
                "-map",
                "0:a",
                "-c",
                "copy",
                "-f",
                "streamhash",
                "-",
            ])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        // FFmpeg 9.1's streamhash format v2 prefixes comment headers with '#'.
        let hashes: Vec<_> = String::from_utf8(output.stdout)
            .unwrap()
            .lines()
            .filter(|line| !line.trim().is_empty() && !line.starts_with('#'))
            .map(str::to_owned)
            .collect();
        assert_eq!(hashes.len(), 2, "{hashes:?}");
        hashes
    };

    run(
        &["--seeds", "9,2,7", "--batch-size", "2"],
        "joint-{seed}.nut",
    );
    for seed in ["9", "2", "7"] {
        let file = format!("single-{seed}.nut");
        run(&["--seed", seed], &file);
        assert_eq!(streams(&file), streams(&format!("joint-{seed}.nut")));
    }
    assert_ne!(streams("joint-9.nut"), streams("joint-2.nut"));
}

fn generate(ffmpeg: bool, frames: &str) {
    let dir = tempfile::tempdir().unwrap();
    let destination = dir.path().join("clip.mp4");
    let mut command = fixture_command(dir.path());
    command
        .args([
            "--width", "32", "--height", "32", "--frames", frames, "--steps", "1",
        ])
        .arg("--out")
        .arg(&destination);
    if ffmpeg {
        command.arg("--ffmpeg");
    } else {
        // The generation process cannot locate ffmpeg or any other external executable.
        command.env("PATH", dir.path().join("no-executables"));
    }

    let run = command.output().unwrap();
    assert!(
        run.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-count_frames",
            "-show_entries",
            "stream=codec_type,width,height,nb_read_frames,sample_rate,channels",
            "-of",
            "default",
        ])
        .arg(&destination)
        .output()
        .expect("ffprobe is required for output verification");
    assert!(
        probe.status.success(),
        "{}",
        String::from_utf8_lossy(&probe.stderr)
    );
    let details = String::from_utf8(probe.stdout).unwrap();

    for expected in [
        "codec_type=video",
        "width=32",
        "height=32",
        &format!("nb_read_frames={frames}"),
        "codec_type=audio",
        "sample_rate=32000",
        "channels=2",
    ] {
        assert!(details.contains(expected), "missing {expected}: {details}");
    }

    let decoded = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(&destination)
        .args(["-f", "null", "-"])
        .output()
        .unwrap();
    assert!(
        decoded.status.success() && decoded.stderr.is_empty(),
        "{}",
        String::from_utf8_lossy(&decoded.stderr)
    );
}

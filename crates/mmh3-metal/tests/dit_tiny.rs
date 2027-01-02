#![cfg(target_os = "macos")]

//! Runs the Metal DiT on the tiny golden fixture from tools/golden/dit_tiny.py.

use mmh3_core::dit::inputs::DitInputs;
use mmh3_core::safetensors::SafeTensors;
use mmh3_core::tensor::Tensor;
use mmh3_metal::dit::MetalDit;
use std::path::Path;

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/fixtures/dit_tiny.safetensors"
);

fn tensor(file: &SafeTensors, name: &str) -> Tensor {
    Tensor::load(
        file,
        file.get(name).unwrap_or_else(|| panic!("missing {name}")),
    )
    .unwrap()
}

fn unbatched(mut tensor: Tensor) -> Tensor {
    tensor.shape.remove(0);
    tensor
}

fn metadata_number(file: &SafeTensors, key: &str) -> f32 {
    file.metadata()
        .iter()
        .find(|(name, _)| name == key)
        .unwrap()
        .1
        .parse()
        .unwrap()
}

fn assert_close(name: &str, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "{name}: length");
    let dot: f64 = actual
        .iter()
        .zip(expected)
        .map(|(&left, &right)| left as f64 * right as f64)
        .sum();
    let norm = |values: &[f32]| {
        values
            .iter()
            .map(|&value| value as f64 * value as f64)
            .sum::<f64>()
            .sqrt()
    };

    let cosine = dot / (norm(actual) * norm(expected));
    let scale = expected
        .iter()
        .fold(0.0f32, |maximum, &value| maximum.max(value.abs()));
    let worst = actual
        .iter()
        .zip(expected)
        .fold(0.0f32, |maximum, (&left, &right)| {
            maximum.max((left - right).abs())
        });
    eprintln!("{name}: cosine {cosine:.7}, max error {worst:.3e}, scale {scale:.3}");
    assert!(
        cosine > 0.999_999 && worst <= scale * 1e-4,
        "{name}: cosine {cosine}, max error {worst}, scale {scale}"
    );
}

fn video_inputs(file: &SafeTensors) -> DitInputs {
    DitInputs {
        video: unbatched(tensor(file, "input.video")),
        audio: unbatched(tensor(file, "input.audio")),
        context: unbatched(tensor(file, "input.context")),
        context_modalities: Vec::new(),
        keyframes: Vec::new(),
        references: Vec::new(),
        sigma: tensor(file, "input.timestep").data[0] / 1000.0,
        shift_video: metadata_number(file, "shift_video"),
        shift_audio: metadata_number(file, "shift_audio"),
    }
}

fn check_forward() {
    let file = SafeTensors::open(Path::new(FIXTURE)).unwrap();
    let dit = MetalDit::load(&file, "weight.").unwrap();
    let inputs = video_inputs(&file);
    let outputs = dit.forward(&inputs, &[0, 1], None).unwrap();
    assert_close(
        "text states",
        &outputs.text_states,
        &tensor(&file, "intermediate.text_states").data,
    );
    for (index, block) in &outputs.blocks {
        assert_close(
            &format!("block {index}"),
            block,
            &tensor(&file, &format!("intermediate.block.{index}")).data,
        );
    }

    assert_close("video", &outputs.video, &tensor(&file, "output.video").data);
    assert_close("audio", &outputs.audio, &tensor(&file, "output.audio").data);

    // Repeated calls produce the same output.
    let repeated = dit.forward(&inputs, &[], None).unwrap();
    assert!(repeated.video == outputs.video && repeated.audio == outputs.audio);
    let context = inputs.context.clone();
    let prepared = dit.prepare_text(&context).unwrap();
    let cached = prepared.forward(&inputs, &[], None).unwrap();
    assert_eq!(cached.video, outputs.video);
    assert_eq!(cached.audio, outputs.audio);
    assert!(cached.text_states.is_empty());
    let mut changed = inputs;
    changed.sigma *= 0.5;
    let expected = dit.forward(&changed, &[], None).unwrap();
    let actual = prepared.forward(&changed, &[], None).unwrap();
    assert_eq!(actual.video, expected.video);
    assert_eq!(actual.audio, expected.audio);
    changed.context.data[0] += 1.0;
    assert!(prepared.forward(&changed, &[], None).is_err());
}

#[test]
fn matches_comfyui_golden_forward() {
    check_forward();
}

#[test]
fn one_worker_returns_the_same_video_and_audio_as_local_steps() {
    use mmh3_core::dit::layout::PackedLayout;
    use mmh3_core::dit::sparse::SparseAttention;
    use mmh3_core::shard::Shard;
    use mmh3_metal::shard::{ShardContext, WholeExchange};

    let file = SafeTensors::open(Path::new(FIXTURE)).unwrap();
    let dit = MetalDit::load(&file, "weight.").unwrap();
    let worker = MetalDit::load_resident(&file, "weight.").unwrap();
    let mut video = unbatched(tensor(&file, "input.video"));
    // More than four columns of patches put neighbouring rows in different VSA cubes.
    video.shape[3] *= 2;
    video.data.extend_from_within(..);
    let inputs = DitInputs {
        video,
        audio: unbatched(tensor(&file, "input.audio")),
        context: unbatched(tensor(&file, "input.context")),
        context_modalities: Vec::new(),
        keyframes: Vec::new(),
        references: Vec::new(),
        sigma: 0.75,
        shift_video: 12.0,
        shift_audio: 3.0,
    };
    let layout = PackedLayout::for_inputs(&inputs);
    let order = mmh3_core::dit::vsa::VsaPlan::for_layout(&layout).video_order;
    assert!(order.iter().copied().ne(0..order.len()));
    let tokens = layout.len();
    let mut exchange = WholeExchange::new(worker.device());
    let mut rank = ShardContext {
        shard: Shard::even(0, 1, tokens, dit.config().heads, 1),
        exchange: &mut exchange,
        timing: Default::default(),
    };
    let sol = SparseAttention {
        min_tokens: 0,
        ..SparseAttention::default()
    };
    let vsa = SparseAttention::vsa(0.5);
    worker.prepare_worker(tokens, &mut || false).unwrap();
    let prepared = worker.prepare_text(&inputs.context).unwrap();
    for sparse in [None, Some(&sol), Some(&vsa)] {
        let local = dit.forward(&inputs, &[], sparse).unwrap();
        let part = prepared.forward_shard(&inputs, sparse, &mut rank).unwrap();
        assert_eq!(part.rows, 0..tokens);
        let assembled = dit.assemble_velocity(&inputs, sparse, &[part]).unwrap();
        assert_eq!(local.video, assembled.video);
        assert_eq!(local.audio, assembled.audio);
        assert!(rank.timing.gather.is_zero() && rank.timing.attend.is_zero());
    }
    rank.shard.tokens[0].start = 1;
    assert!(worker.forward_shard(&inputs, None, &mut rank).is_err());
    rank.shard.tokens[0].start = 0;
    rank.shard.heads[0].end -= 1;
    assert!(worker.forward_shard(&inputs, None, &mut rank).is_err());
}

#[test]
fn a_group_of_clips_reuses_text_and_keeps_each_seed_independent() {
    let file = SafeTensors::open(Path::new(FIXTURE)).unwrap();
    let dit = MetalDit::load(&file, "weight.").unwrap();
    let context = unbatched(tensor(&file, "input.context"));
    let prepared = dit.prepare_text(&context).unwrap();
    let mut batch: Vec<_> = [1.0, -0.5, 0.25]
        .into_iter()
        .map(|factor| {
            let mut video = unbatched(tensor(&file, "input.video"));
            let mut audio = unbatched(tensor(&file, "input.audio"));
            video.data.iter_mut().for_each(|v| *v *= factor);
            audio.data.iter_mut().for_each(|v| *v *= factor);
            DitInputs {
                video,
                audio,
                context: context.clone(),
                context_modalities: Vec::new(),
                keyframes: Vec::new(),
                references: Vec::new(),
                sigma: 0.75,
                shift_video: 12.0,
                shift_audio: 3.0,
            }
        })
        .collect();
    let layout = mmh3_core::dit::layout::PackedLayout::for_inputs(&batch[0]);
    assert!(dit.batch_capacity(&layout).unwrap() >= batch.len());
    let outputs = prepared.forward_batch(&batch, None, false).unwrap();
    assert_eq!(outputs.len(), batch.len());
    for (input, (output, features)) in batch.iter().zip(outputs) {
        let alone = prepared.forward(input, &[], None).unwrap();
        assert_eq!(output.video, alone.video);
        assert_eq!(output.audio, alone.audio);
        assert!(features.is_none());
    }
    assert!(prepared.forward_batch(&[], None, false).is_err());
    batch[1].sigma = 0.5;
    assert!(prepared.forward_batch(&batch, None, false).is_err());
    batch[1].sigma = 0.75;
    batch[2].context.data[0] += 1.0;
    assert!(prepared.forward_batch(&batch, None, false).is_err());
    let sparse = mmh3_core::dit::sparse::SparseAttention::default();
    batch[0].video.shape.clear();
    assert!(
        prepared
            .forward_batch(&batch[..1], Some(&sparse), false)
            .is_err()
    );
}

/// Frames `[first, first + count)` of a latent `[channels, frames, ...]`.
fn frames(latent: &Tensor, first: usize, count: usize) -> Tensor {
    let (channels, total) = (latent.shape[0], latent.shape[1]);
    let frame_values: usize = latent.shape[2..].iter().product();
    let mut data = Vec::with_capacity(channels * count * frame_values);
    for channel in 0..channels {
        let start = (channel * total + first) * frame_values;
        data.extend_from_slice(&latent.data[start..start + count * frame_values]);
    }

    let mut shape = latent.shape.clone();
    shape[1] = count;
    Tensor::new(shape, data)
}

/// The CPU reference's outputs for `inputs` with the fixture's weights.
fn cpu_forward(file: &SafeTensors, inputs: &DitInputs) -> mmh3_cpu::dit::DitTrace {
    use mmh3_core::dit::config::DitConfig;
    use std::collections::HashMap;

    let mut tensors = HashMap::new();
    for info in file.tensors() {
        if let Some(name) = info.name.strip_prefix("weight.") {
            tensors.insert(name.to_owned(), Tensor::load(file, info).unwrap());
        }
    }

    let config =
        DitConfig::from_shapes(|name| tensors.get(name).map(|tensor| tensor.shape.clone()))
            .unwrap();
    mmh3_cpu::dit::forward(&mmh3_cpu::dit::DitWeights::new(tensors), &config, inputs)
}

/// The largest difference between the video outputs of two calls.
fn video_change(left: &[f32], right: &[f32]) -> f32 {
    left.iter()
        .zip(right)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0, f32::max)
}

/// The first `count` frames of a stereo audio latent `[channels, 2, frames]`.
fn audio_frames(audio: &Tensor, count: usize) -> Tensor {
    let mut shape = audio.shape.clone();
    shape[2] = count;
    let data = (0..audio.shape[0] * 2)
        .flat_map(|row| audio.data[row * audio.shape[2]..][..count].to_vec())
        .collect();
    Tensor::new(shape, data)
}

#[test]
fn temporal_draft_preserves_the_audio_grid_and_changes_video_positions() {
    use mmh3_core::dit::draft::TemporalDraft;
    let file = SafeTensors::open(Path::new(FIXTURE)).unwrap();
    let dit = MetalDit::load(&file, "weight.").unwrap();
    let sample = || DitInputs {
        video: unbatched(tensor(&file, "input.video")),
        audio: unbatched(tensor(&file, "input.audio")),
        context: unbatched(tensor(&file, "input.context")),
        context_modalities: Vec::new(),
        keyframes: Vec::new(),
        references: Vec::new(),
        sigma: 0.75,
        shift_video: 3.0,
        shift_audio: 3.0,
    };
    let inputs = sample();
    let prepared = dit.prepare_text(&inputs.context).unwrap();
    let full = prepared.forward(&inputs, &[], None).unwrap();
    let draft = TemporalDraft::new(2 * inputs.video.shape[1] - 1).unwrap();
    let coarse = prepared
        .forward_temporal_draft(&inputs, None, draft)
        .unwrap();
    assert_eq!(coarse.video.len(), inputs.video.data.len());
    assert_eq!(coarse.audio.len(), inputs.audio.data.len());
    assert!(
        coarse
            .audio
            .iter()
            .chain(&coarse.video)
            .all(|v| v.is_finite())
    );
    assert!(video_change(&full.video, &coarse.video) > 1e-6);
    let mut other = sample();
    other.video.data[0] += 1.0;
    let second = prepared
        .forward_temporal_draft(&other, None, draft)
        .unwrap();
    let results = prepared
        .forward_batch_pass(
            &[sample(), other],
            None,
            mmh3_core::dit::inputs::VideoPass::TemporalDraft(draft),
        )
        .unwrap();
    assert_eq!(results.len(), 2);
    for ((result, features), expected) in results.iter().zip([coarse, second]) {
        assert!(features.is_none());
        assert_eq!(result.video, expected.video);
        assert_eq!(result.audio, expected.audio);
    }
}

#[test]
fn follows_the_cpu_reference_with_keyframes() {
    use mmh3_core::dit::inputs::Keyframe;
    use mmh3_core::dit::timestep::Modality;

    let file = SafeTensors::open(Path::new(FIXTURE)).unwrap();
    let video = unbatched(tensor(&file, "input.video"));
    let audio = unbatched(tensor(&file, "input.audio"));
    let context = unbatched(tensor(&file, "input.context"));
    // Keyframes made from the input's own latents: the first frame, and the last latent frame with
    // the first audio frames, anchored at the last pixel frame.
    let latent_frames = video.shape[1];
    let pixel_frames = (latent_frames - 2) / 5 * 17 + 5;
    let keyframes = vec![
        Keyframe {
            frame_index: 0,
            video: Some(frames(&video, 0, 1)),
            audio: None,
        },
        Keyframe {
            frame_index: pixel_frames - 1,
            video: Some(frames(&video, latent_frames - 1, 1)),
            audio: Some(audio_frames(&audio, 3)),
        },
    ];
    let context_modalities: Vec<Modality> = (0..context.shape[0])
        .map(|token| {
            if (2..6).contains(&token) {
                Modality::Video
            } else {
                Modality::Text
            }
        })
        .collect();
    let inputs = DitInputs {
        video,
        audio,
        context,
        context_modalities,
        keyframes,
        references: Vec::new(),
        sigma: 0.6,
        shift_video: metadata_number(&file, "shift_video"),
        shift_audio: metadata_number(&file, "shift_audio"),
    };

    let expected = cpu_forward(&file, &inputs);

    let dit = MetalDit::load(&file, "weight.").unwrap();
    let outputs = dit.forward(&inputs, &[], None).unwrap();
    assert_close("video", &outputs.video, &expected.video);
    assert_close("audio", &outputs.audio, &expected.audio);

    // The keyframes change the result.
    let plain = DitInputs {
        keyframes: Vec::new(),
        context_modalities: Vec::new(),
        ..inputs
    };

    let without = dit.forward(&plain, &[], None).unwrap();
    let change = video_change(&without.video, &outputs.video);
    assert!(change > 1e-3, "keyframes change the video by only {change}");
}

#[test]
fn follows_the_cpu_reference_with_references() {
    use mmh3_core::dit::inputs::Reference;

    let file = SafeTensors::open(Path::new(FIXTURE)).unwrap();
    let video = unbatched(tensor(&file, "input.video"));
    let audio = unbatched(tensor(&file, "input.audio"));
    let context = unbatched(tensor(&file, "input.context"));
    // A picture on a grid of its own, 2 × 8 latents from the input's values, a clip of the
    // input's first two latent frames with a soundtrack, and a sound.
    let channels = video.shape[0];
    let picture = Tensor::new(
        vec![channels, 1, 2, 8],
        video.data[..channels * 2 * 8].to_vec(),
    );
    let references = vec![
        Reference::Picture(picture),
        Reference::Video {
            video: frames(&video, 0, 2),
            audio: Some(audio_frames(&audio, 4)),
        },
        Reference::Audio(audio_frames(&audio, 5)),
    ];
    let inputs = DitInputs {
        video,
        audio,
        context,
        context_modalities: Vec::new(),
        keyframes: Vec::new(),
        references,
        sigma: 0.6,
        shift_video: metadata_number(&file, "shift_video"),
        shift_audio: metadata_number(&file, "shift_audio"),
    };

    let expected = cpu_forward(&file, &inputs);

    let dit = MetalDit::load(&file, "weight.").unwrap();
    let outputs = dit.forward(&inputs, &[], None).unwrap();
    assert_close("video", &outputs.video, &expected.video);
    assert_close("audio", &outputs.audio, &expected.audio);

    let plain = DitInputs {
        references: Vec::new(),
        ..inputs
    };

    let without = dit.forward(&plain, &[], None).unwrap();
    let change = video_change(&without.video, &outputs.video);
    assert!(
        change > 1e-3,
        "references change the video by only {change}"
    );
}

#[test]
fn adapter_lora_matches_a_cpu_weight_update() {
    use mmh3_core::{dit::config::DitConfig, safetensors::write_f32};
    use std::collections::HashMap;
    let file = SafeTensors::open(Path::new(FIXTURE)).unwrap();
    let inputs = DitInputs {
        video: unbatched(tensor(&file, "input.video")),
        audio: unbatched(tensor(&file, "input.audio")),
        context: unbatched(tensor(&file, "input.context")),
        context_modalities: Vec::new(),
        keyframes: Vec::new(),
        references: Vec::new(),
        sigma: 0.6,
        shift_video: 12.0,
        shift_audio: 3.0,
    };

    let mut tensors: HashMap<_, _> = file
        .tensors()
        .iter()
        .filter_map(|info| {
            info.name
                .strip_prefix("weight.")
                .map(|name| (name.to_owned(), Tensor::load(&file, info).unwrap()))
        })
        .collect();
    let weight = tensors.get_mut("blocks.0.attn.out_proj.weight").unwrap();
    let (outputs, features, rank) = (weight.shape[0], weight.shape[1], 3);
    let down: Vec<f32> = (0..rank * features)
        .map(|i| (i as f32 * 0.37).sin() * 0.03)
        .collect();
    let up: Vec<f32> = (0..outputs * rank)
        .map(|i| (i as f32 * 0.13).cos() * 0.04)
        .collect();
    let (alpha, strength) = (2.0, 0.6);
    let path = std::env::temp_dir().join(format!(
        "mmh3-metal-lora-{}.safetensors",
        std::process::id()
    ));
    write_f32(
        &path,
        &[
            (
                "diffusion_model.blocks.0.attn.out_proj.lora_A.weight",
                &[rank, features],
                &down,
            ),
            (
                "diffusion_model.blocks.0.attn.out_proj.lora_B.weight",
                &[outputs, rank],
                &up,
            ),
            (
                "diffusion_model.blocks.0.attn.out_proj.alpha",
                &[],
                &[alpha],
            ),
            // A converted DWD patch also carries tensors for the pixel refiner.
            ("dwd_pixel_refiner.register_tokens", &[1], &[0.0]),
        ],
        &[],
    )
    .unwrap();
    let lora = SafeTensors::open(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    let mut dit = MetalDit::load(&file, "weight.").unwrap();
    let original = dit.forward(&inputs, &[], None).unwrap();
    assert_eq!(dit.add_lora(&lora, strength).unwrap(), 1);
    let actual = dit.forward(&inputs, &[], None).unwrap();

    for o in 0..outputs {
        for i in 0..features {
            weight.data[o * features + i] += (0..rank)
                .map(|r| up[o * rank + r] * down[r * features + i])
                .sum::<f32>()
                * strength
                * alpha
                / rank as f32;
        }
    }

    let config = DitConfig::from_shapes(|name| tensors.get(name).map(|t| t.shape.clone())).unwrap();
    let expected =
        mmh3_cpu::dit::forward(&mmh3_cpu::dit::DitWeights::new(tensors), &config, &inputs);
    assert_close("LoRA video", &actual.video, &expected.video);
    assert_close("LoRA audio", &actual.audio, &expected.audio);
    assert!(video_change(&original.video, &actual.video) > 1e-4);
    assert!(dit.add_lora(&lora, strength).is_err());
}

/// The sigmas MiniMax H3 Image's bank of output heads was distilled on, one per head.
const IMAGE_SIGMAS: [f32; 6] = [
    1.0,
    0.967_523_7,
    0.887_548_5,
    0.75,
    0.532_773_9,
    0.232_008_87,
];

/// A tensor as a checkpoint stores it.
struct Stored {
    name: String,
    dtype: mmh3_core::safetensors::DType,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

/// A checkpoint written for a test, which the DiT reads from its path while it loads.
struct Checkpoint {
    file: SafeTensors,
    path: std::path::PathBuf,
}

impl Drop for Checkpoint {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn write_checkpoint(tensors: &[Stored], metadata: &[(&str, &str)]) -> Checkpoint {
    use mmh3_core::json::quote;
    use std::io::Write;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let mut entries = vec![format!(
        "\"__metadata__\":{{{}}}",
        metadata
            .iter()
            .map(|(key, value)| format!("{}:{}", quote(key), quote(value)))
            .collect::<Vec<_>>()
            .join(",")
    )];
    let mut offset = 0;
    for tensor in tensors {
        let end = offset + tensor.bytes.len();
        entries.push(format!(
            "{}:{{\"dtype\":\"{}\",\"shape\":{:?},\"data_offsets\":[{offset},{end}]}}",
            quote(&tensor.name),
            tensor.dtype.name(),
            tensor.shape
        ));
        offset = end;
    }
    let mut header = format!("{{{}}}", entries.join(","));
    while !header.len().is_multiple_of(8) {
        header.push(' ');
    }

    static WRITTEN: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "mmh3-metal-dit-image-{}-{}.safetensors",
        std::process::id(),
        WRITTEN.fetch_add(1, Ordering::Relaxed)
    ));
    let mut file = std::fs::File::create(&path).unwrap();
    file.write_all(&(header.len() as u64).to_le_bytes())
        .unwrap();
    file.write_all(header.as_bytes()).unwrap();
    for tensor in tensors {
        file.write_all(&tensor.bytes).unwrap();
    }
    Checkpoint {
        file: SafeTensors::open(&path).unwrap(),
        path,
    }
}

fn veda_checkpoint() -> Checkpoint {
    use mmh3_core::safetensors::DType;

    let mut tensors = Vec::new();
    // The file order differs from both the layer order and the two projection buffers.
    for (i, part) in ["1.proj_k", "0.proj_q", "1.proj_q", "0.proj_k"]
        .into_iter()
        .enumerate()
    {
        let name = format!("layers.{part}");
        tensors.push(Stored {
            name: name.clone(),
            dtype: DType::F8E4M3,
            shape: vec![2, 384, 128],
            bytes: (0..2 * 384 * 128)
                .map(|j| {
                    let bits = (j * 2_654_435_761usize + i * 40_503) >> 7;
                    (bits % 0x60) as u8 | (bits & 0x80) as u8
                })
                .collect(),
        });
        tensors.push(Stored {
            name: format!("{name}.__scale"),
            dtype: DType::F32,
            shape: vec![2],
            bytes: [0.002 + i as f32 * 0.001, 0.003]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        });
    }
    write_checkpoint(
        &tensors,
        &[
            ("format", "miowtion-veda-predictor-v1"),
            ("num_layers", "2"),
            ("num_heads", "2"),
            ("head_dim", "128"),
            ("keep_ratio", "0.25"),
            ("dtype", "float8_e4m3fn"),
            (
                "plans",
                r#"{"test":{"grid":[7,8,12],"shapes":["4x4x8","2x8x8"],"head_shape":[[0,1],[1,0]]}}"#,
            ),
        ],
    )
}

fn span_veda_tiles(mut inputs: DitInputs) -> DitInputs {
    inputs.video.shape[2] *= 4;
    inputs.video.shape[3] *= 4;
    inputs.video.data = inputs.video.data.repeat(16);
    inputs
}

#[test]
fn a_direct_veda_read_matches_an_owned_predictor_after_the_file_is_gone() {
    use mmh3_core::dit::{sparse::SparseAttention, veda::VedaPredictor};

    let checkpoint = veda_checkpoint();
    let file = SafeTensors::open(Path::new(FIXTURE)).unwrap();
    let inputs = span_veda_tiles(video_inputs(&file));
    let method = SparseAttention::veda(0.75, 0.75);
    let mut dit = MetalDit::load(&file, "weight.").unwrap();
    let owned = VedaPredictor::from_safetensors(&checkpoint.file).unwrap();
    dit.set_veda_predictor(&owned).unwrap();
    let expected = dit.forward(&inputs, &[], Some(&method)).unwrap();
    assert!(expected.routed_fraction.is_some_and(|v| v > 0.0 && v < 1.0));

    let mut direct = MetalDit::load(&file, "weight.").unwrap();
    assert_eq!(direct.load_veda_predictor(&checkpoint.file).unwrap(), 0.25);
    drop(checkpoint);
    assert!(direct.load_veda_predictor(&file).is_err());
    let actual = direct.forward(&inputs, &[], Some(&method)).unwrap();
    assert_eq!(actual.routed_fraction, expected.routed_fraction);
    assert_eq!(actual.video, expected.video);
    assert_eq!(actual.audio, expected.audio);
}

/// The fixture's weights as MiniMax H3 Image's checkpoint holds its own: without the audio stream,
/// with BF16 AdaLN biases, with ComfyUI's attention hint beside a block, and with a bank of
/// `heads` output heads, the first the fixture's and the others stored as offsets from it, with
/// their sigmas in the metadata when `sigmas` is set. With `merged`, the checkpoint instead has
/// the one head that is the first plus the offset of head `merged`.
fn image_checkpoint(heads: usize, sigmas: bool, merged: Option<usize>) -> Checkpoint {
    use mmh3_core::numeric::f32_to_bf16;
    use mmh3_core::safetensors::DType;

    let file = SafeTensors::open(Path::new(FIXTURE)).unwrap();
    let mut tensors = Vec::new();
    for info in file.tensors() {
        let Some(name) = info.name.strip_prefix("weight.") else {
            continue;
        };
        if name.starts_with("audio_patch_proj.") || name.starts_with("final_layer.audio_out.") {
            continue;
        }
        let tensor = Tensor::load(&file, info).unwrap();
        let (dtype, shape, values) = if name.starts_with("final_layer.video_out.") {
            let size = tensor.data.len();
            let offset = |head: usize, index: usize| {
                ((index * 7 + head * 13) as f32 * 0.61).sin() * 0.05 * head as f32
            };
            let first = &tensor.data;
            let bank: Vec<f32> = match merged {
                Some(head) => (0..size)
                    .map(|index| first[index] + offset(head, index))
                    .collect(),
                None => (0..heads)
                    .flat_map(|head| {
                        (0..size).map(move |index| match head {
                            0 => first[index],
                            _ => offset(head, index),
                        })
                    })
                    .collect(),
            };
            let mut shape = tensor.shape.clone();
            shape[0] *= bank.len() / size;
            let bytes = bank.iter().flat_map(|value| value.to_le_bytes()).collect();
            (DType::F32, shape, bytes)
        } else if name.ends_with("adaln_proj.linear.bias") {
            let bytes = tensor
                .data
                .iter()
                .flat_map(|&value| f32_to_bf16(value).to_le_bytes())
                .collect();
            (DType::BF16, tensor.shape.clone(), bytes)
        } else {
            (info.dtype, info.shape.clone(), file.data(info).to_vec())
        };
        tensors.push(Stored {
            name: name.to_owned(),
            dtype,
            shape,
            bytes: values,
        });
    }
    let hint = br#"{"sage_attention": false}"#;
    tensors.push(Stored {
        name: "blocks.0.attn.comfy_attention.config".to_owned(),
        dtype: DType::U8,
        shape: vec![hint.len()],
        bytes: hint.to_vec(),
    });

    let config = format!(
        "{{\"transformer\": {{\"pdd_sigmas\": {:?}}}}}",
        IMAGE_SIGMAS.iter().chain(&[0.0]).collect::<Vec<_>>()
    );
    let named = [("config", config.as_str())];
    write_checkpoint(&tensors, if sigmas { &named } else { &[] })
}

/// One step of text-to-image at `sigma` on the fixture's first latent frame.
fn image_inputs(sigma: f32) -> DitInputs {
    let file = SafeTensors::open(Path::new(FIXTURE)).unwrap();
    DitInputs {
        video: frames(&unbatched(tensor(&file, "input.video")), 0, 1),
        audio: Tensor::new(vec![0, 2, 0], Vec::new()),
        context: unbatched(tensor(&file, "input.context")),
        context_modalities: Vec::new(),
        keyframes: Vec::new(),
        references: Vec::new(),
        sigma,
        shift_video: 1.0,
        shift_audio: 1.0,
    }
}

#[test]
fn reads_an_image_checkpoint() {
    let checkpoint = image_checkpoint(6, true, None);
    let dit = MetalDit::load(&checkpoint.file, "").unwrap();
    let config = dit.config();
    assert_eq!(config.audio_channels, 0);
    assert_eq!(config.step_sigmas, IMAGE_SIGMAS);

    let unnamed = image_checkpoint(6, false, None);
    assert!(MetalDit::load(&unnamed.file, "").is_err());
}

/// ConvRot needs multiples of 256. Give the tiny DiT a hidden width of 256
/// and packed block projections so this exercises the joint path even on small images.
fn packed_image_checkpoint() -> Checkpoint {
    use mmh3_core::safetensors::DType;

    let source = image_checkpoint(1, false, Some(0));
    let mut tensors = Vec::new();
    for info in source.file.tensors() {
        let name = &info.name;
        if name.contains("comfy_attention") || name.starts_with("token_refiner.blocks.") {
            continue;
        }
        let mut shape = info.shape.clone();
        for size in &mut shape {
            if *size == 192 || (name.contains("adaln_proj") && *size > 8) {
                *size = *size / 192 * 256;
            }
        }
        let count = shape.iter().product::<usize>();
        let projection = name.starts_with("blocks.")
            && name.ends_with(".weight")
            && shape.len() == 2
            && !name.contains("adaln_proj");
        let (dtype, bytes) = if projection {
            let hint = br#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}"#;
            tensors.push(Stored {
                name: name.replace(".weight", ".comfy_quant"),
                dtype: DType::U8,
                shape: vec![hint.len()],
                bytes: hint.to_vec(),
            });
            tensors.push(Stored {
                name: format!("{name}_scale"),
                dtype: DType::F32,
                shape: vec![shape[0]],
                bytes: 0.0005_f32.to_le_bytes().repeat(shape[0]),
            });
            let bytes = (0..count)
                .map(|i| ((i * 71 + i / 11) % 251) as u8)
                .collect();
            (DType::I8, bytes)
        } else {
            let original = Tensor::load(&source.file, info).unwrap();
            let bytes = original
                .data
                .iter()
                .cycle()
                .take(count)
                .flat_map(|x| x.to_le_bytes())
                .collect();
            (DType::F32, bytes)
        };
        tensors.push(Stored {
            name: name.clone(),
            shape,
            dtype,
            bytes,
        });
    }
    write_checkpoint(&tensors, &[])
}

#[test]
fn a_worker_reads_its_heads_and_can_switch_to_the_other_half_or_all_heads() {
    use mmh3_core::safetensors::DType;
    use mmh3_metal::{ops::Array, shard::Memory};

    let checkpoint = packed_image_checkpoint();
    let mut whole = MetalDit::load(&checkpoint.file, "").unwrap();
    let mut worker = MetalDit::load_resident(&checkpoint.file, "").unwrap();
    let (cols, outputs) = (worker.config().hidden, 3 * worker.config().inner());
    assert_eq!(worker.config().heads, 2);
    let tokens = 7;
    let values = (0..tokens * cols)
        .map(|i| (i % 43) as f32 / 43.0 - 0.5)
        .collect::<Vec<_>>();
    let input = Memory::zeroed(worker.device(), tokens * cols).unwrap();
    let x = Array::from_f32(worker.device(), tokens, cols, &values).unwrap();
    let scales = input.write_quantized(0, &x).unwrap();
    let project = |dit: &MetalDit, heads| {
        dit.project_exchanged_inputs("blocks.0", &input, &scales, tokens, heads)
            .and_then(|a| a.to_f32())
    };

    let tensor = |name: &str, shape: Vec<usize>| Stored {
        name: format!("diffusion_model.blocks.0.attn.qkv_proj.{name}"),
        dtype: DType::F32,
        bytes: (0..shape.iter().product::<usize>())
            .flat_map(|i| (((i * 13 + 1) % 31) as f32 * 0.0002).to_le_bytes())
            .collect(),
        shape,
    };
    let patch = write_checkpoint(
        &[
            Stored {
                name: "diffusion_model.blocks.0.attn.qkv_proj.weight".into(),
                dtype: DType::I8,
                shape: vec![outputs, cols],
                bytes: (0..outputs * cols)
                    .map(|i| ((i * 41 + i / 23) % 251) as u8)
                    .collect(),
            },
            tensor("weight_scale", vec![outputs]),
            tensor("bias", vec![outputs]),
            tensor("lora_A.weight", vec![16, cols]),
            tensor("lora_B.weight", vec![outputs, 16]),
            Stored {
                bytes: 16.0_f32.to_le_bytes().to_vec(),
                ..tensor("alpha", vec![1])
            },
        ],
        &[],
    );
    let before = project(&whole, 0..1).unwrap();
    for apply in [false, true] {
        if apply {
            whole.add_lora(&patch.file, 1.0).unwrap();
            worker.add_lora(&patch.file, 1.0).unwrap();
            assert_ne!(project(&whole, 0..1).unwrap(), before);
        }
        for (own, other) in [(0..1, 1..2), (1..2, 0..1), (1..2, 0..1), (0..1, 1..2)] {
            worker
                .prepare_rank(tokens, own.clone(), &mut || false)
                .unwrap();
            assert!(project(&worker, other).is_err());
            assert_eq!(
                project(&worker, own.clone()).unwrap(),
                project(&whole, own).unwrap()
            );
        }
        for bad in [0..0, 1..3] {
            assert!(
                worker
                    .prepare_rank(tokens, bad.clone(), &mut || false)
                    .is_err()
            );
            assert!(whole.prepare_rank(tokens, bad, &mut || false).is_err());
        }
        assert_eq!(
            project(&worker, 0..1).unwrap(),
            project(&whole, 0..1).unwrap()
        );
        let inputs = image_inputs(0.75);
        let local = worker.forward(&inputs, &[], None).unwrap();
        assert_eq!(
            local.video,
            whole.forward(&inputs, &[], None).unwrap().video
        );
        worker.prepare_worker(tokens, &mut || false).unwrap();
        assert_eq!(
            project(&worker, 0..2).unwrap(),
            project(&whole, 0..2).unwrap()
        );
    }
}

#[test]
fn packed_image_steps_match_both_seeds_at_each_attention_precision() {
    use mmh3_metal::{AttentionPrecision, Device, LinearPrecision};

    if !Device::new().unwrap().supports_tensor_ops() {
        return;
    }
    let checkpoint = packed_image_checkpoint();
    let mut dit = MetalDit::load_fitting(&checkpoint.file, "").unwrap();
    dit.load_veda_predictor(&veda_checkpoint().file).unwrap();
    let pictures = || {
        let mut inputs = [image_inputs(0.75), image_inputs(0.75)];
        inputs[1].video.data.reverse();
        inputs
    };
    let pair = pictures();
    let tiled = pictures().map(span_veda_tiles);
    for linear in [LinearPrecision::Int8, LinearPrecision::Fp16] {
        dit.set_linear_precision(linear).unwrap();
        for attention in [
            AttentionPrecision::Fp32,
            AttentionPrecision::Fp16,
            AttentionPrecision::Int8,
        ] {
            dit.set_attention_precision(attention).unwrap();
            let prepared = dit.prepare_text(&pair[0].context).unwrap();
            use mmh3_core::dit::sparse::{SparseAttention, SparseMethod};
            for method in [
                None,
                Some(SparseMethod::Sol { tau: 1.3 }),
                Some(SparseMethod::Vsa { sparsity: 0.5 }),
                Some(SparseMethod::Veda {
                    sparsity: 0.5,
                    reference_sparsity: 0.0,
                }),
            ] {
                let sparse = method.map(|method| SparseAttention {
                    method,
                    min_tokens: 0,
                    start_fraction: 0.0,
                });
                let veda = matches!(method, Some(SparseMethod::Veda { .. }));
                let seeds = if veda { &tiled } else { &pair };
                let results = prepared
                    .forward_batch(seeds, sparse.as_ref(), false)
                    .unwrap();
                assert_eq!(results.len(), seeds.len());
                assert_ne!(results[0].0.video, results[1].0.video);
                for ((out, _), input) in results.iter().zip(seeds) {
                    if veda {
                        assert!(out.routed_fraction.is_some_and(|v| v > 0.0 && v < 1.0));
                    }
                    let alone = prepared.forward(input, &[], sparse.as_ref()).unwrap();
                    assert_eq!(
                        out.video, alone.video,
                        "{linear:?} {attention:?} {method:?}"
                    );
                    assert_eq!(out.routed_fraction, alone.routed_fraction);
                }
            }
        }
    }
}

#[test]
fn a_group_of_pictures_uses_the_head_for_its_step_without_audio() {
    let checkpoint = image_checkpoint(6, true, None);
    let dit = MetalDit::load_fitting(&checkpoint.file, "").unwrap();
    for sigma in [IMAGE_SIGMAS[0], IMAGE_SIGMAS[5]] {
        let mut pair = [image_inputs(sigma), image_inputs(sigma)];
        pair[1].video.data.reverse();
        let prepared = dit.prepare_text(&pair[0].context).unwrap();
        let results = prepared.forward_batch(&pair, None, false).unwrap();
        assert_eq!(results.len(), pair.len());
        for ((out, features), input) in results.iter().zip(&pair) {
            let alone = prepared.forward(input, &[], None).unwrap();
            assert_eq!(out.video, alone.video);
            assert!(out.audio.is_empty() && features.is_none());
        }
    }
}

#[test]
fn projects_each_step_with_its_merged_head() {
    let bank = MetalDit::load(&image_checkpoint(6, true, None).file, "").unwrap();
    let mut outputs = Vec::new();
    for head in [0, 3, 5] {
        let single = MetalDit::load(&image_checkpoint(1, false, Some(head)).file, "").unwrap();
        assert!(single.config().step_sigmas.is_empty());
        let inputs = image_inputs(IMAGE_SIGMAS[head]);
        let expected = single.forward(&inputs, &[], None).unwrap();
        let actual = bank.forward(&inputs, &[], None).unwrap();
        assert_close(&format!("head {head}"), &actual.video, &expected.video);
        assert!(actual.audio.is_empty());
        outputs.push(actual.video);
    }
    assert!(video_change(&outputs[0], &outputs[1]) > 1e-3);

    // A sigma between two of the bank's takes the nearer head.
    let near = bank.forward(&image_inputs(0.74), &[], None).unwrap();
    let single = MetalDit::load(&image_checkpoint(1, false, Some(3)).file, "").unwrap();
    let expected = single.forward(&image_inputs(0.74), &[], None).unwrap();
    assert_close("nearest head", &near.video, &expected.video);
}

#[test]
fn refuses_inputs_that_do_not_match_the_streams() {
    let image = MetalDit::load(&image_checkpoint(6, true, None).file, "").unwrap();
    let file = SafeTensors::open(Path::new(FIXTURE)).unwrap();
    let mut with_audio = image_inputs(0.5);
    with_audio.audio = unbatched(tensor(&file, "input.audio"));
    assert!(image.forward(&with_audio, &[], None).is_err());

    let video = MetalDit::load(&file, "weight.").unwrap();
    assert_eq!(video.config().audio_channels, 32);
    let mut silent = image_inputs(0.5);
    silent.audio = Tensor::new(vec![32, 2, 0], Vec::new());
    assert!(video.forward(&silent, &[], None).is_err());
}

/// A patch that replaces the bank of output heads reaches the steps, and one of another shape is
/// refused.
#[test]
fn a_patch_replaces_the_bank_of_output_heads() {
    use mmh3_core::safetensors::DType;

    let checkpoint = image_checkpoint(6, true, None);
    let shape = checkpoint
        .file
        .get("final_layer.video_out.weight")
        .unwrap()
        .shape
        .clone();
    let mut dit = MetalDit::load(&checkpoint.file, "").unwrap();
    let inputs = image_inputs(IMAGE_SIGMAS[3]);
    let before = dit.forward(&inputs, &[], None).unwrap();

    let bank = |shape: Vec<usize>| {
        let bytes = vec![0; shape.iter().product::<usize>() * 4];
        write_checkpoint(
            &[Stored {
                name: "diffusion_model.final_layer.video_out.weight".to_owned(),
                dtype: DType::F32,
                shape,
                bytes,
            }],
            &[],
        )
    };
    let single = vec![shape[0] / IMAGE_SIGMAS.len(), shape[1]];
    assert!(dit.add_lora(&bank(single).file, 1.0).is_err());
    assert_eq!(dit.add_lora(&bank(shape).file, 1.0).unwrap(), 1);
    let after = dit.forward(&inputs, &[], None).unwrap();
    assert!(video_change(&before.video, &after.video) > 1e-3);
}

/// MiniMax H3 Image's DiT: the fixture without its audio layers and with an output head per step,
/// stacked as ComfyUI's PDD bank, the first head whole and the others as offsets from it. A step
/// follows the CPU reference of the fixture whose output layer is the head of the step's sigma,
/// on a picture with no audio frames, and with a reference picture to edit.
#[test]
fn follows_the_cpu_reference_with_a_head_per_step_and_no_audio() {
    use mmh3_core::{dit::config::DitConfig, safetensors::write_f32};
    use std::collections::HashMap;

    let file = SafeTensors::open(Path::new(FIXTURE)).unwrap();
    let tensors: HashMap<_, _> = file
        .tensors()
        .iter()
        .filter_map(|info| {
            info.name
                .strip_prefix("weight.")
                .map(|name| (name.to_owned(), Tensor::load(&file, info).unwrap()))
        })
        .collect();
    let video = unbatched(tensor(&file, "input.video"));
    let picture = Tensor::new(
        vec![video.shape[0], 1, video.shape[2], video.shape[3]],
        frames(&video, 0, 1).data,
    );

    // The heads after the first are offsets from it.
    let sigmas = [1.0f32, 0.6, 0.3];
    let heads: Vec<HashMap<&str, Vec<f32>>> = (0..sigmas.len())
        .map(|head| {
            ["weight", "bias"]
                .into_iter()
                .map(|suffix| {
                    let base = &tensors[&format!("final_layer.video_out.{suffix}")].data;
                    let offset = |i: usize| (i as f32 * 0.41 + head as f32).sin() * 0.05;
                    let values = match head {
                        0 => base.clone(),
                        _ => (0..base.len()).map(offset).collect(),
                    };
                    (suffix, values)
                })
                .collect()
        })
        .collect();
    let mut stacked: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    for (name, tensor) in &tensors {
        if name.starts_with("audio_patch_proj.") || name.starts_with("final_layer.audio_out.") {
            continue;
        }
        let Some(suffix) = name.strip_prefix("final_layer.video_out.") else {
            stacked.push((name.clone(), tensor.shape.clone(), tensor.data.clone()));
            continue;
        };
        let mut shape = tensor.shape.clone();
        shape[0] *= sigmas.len();
        let values = heads.iter().flat_map(|head| head[suffix].clone()).collect();
        stacked.push((name.clone(), shape, values));
    }
    let path = std::env::temp_dir().join(format!(
        "mmh3-metal-image-dit-{}.safetensors",
        std::process::id()
    ));
    let entries: Vec<(&str, &[usize], &[f32])> = stacked
        .iter()
        .map(|(name, shape, values)| (name.as_str(), shape.as_slice(), values.as_slice()))
        .collect();
    write_f32(
        &path,
        &entries,
        &[(
            "config",
            r#"{"transformer": {"pdd_steps": 3, "pdd_sigmas": [1.0, 0.6, 0.3, 0.0]}}"#,
        )],
    )
    .unwrap();
    // The weights are read from the file's path, so it goes once they are.
    let dit = MetalDit::load(&SafeTensors::open(&path).unwrap(), "");
    std::fs::remove_file(&path).unwrap();
    let dit = dit.unwrap();
    assert!(!dit.config().has_audio());
    assert_eq!(dit.config().step_sigmas, sigmas);

    // The last step edits a picture on a grid of its own, from the input's values.
    let channels = picture.shape[0];
    let reference = mmh3_core::dit::inputs::Reference::Picture(Tensor::new(
        vec![channels, 1, 2, 8],
        video.data[..channels * 2 * 8].to_vec(),
    ));
    for (head, &sigma) in sigmas.iter().enumerate() {
        let inputs = DitInputs {
            video: picture.clone(),
            audio: Tensor::new(vec![0, 2, 0], Vec::new()),
            context: unbatched(tensor(&file, "input.context")),
            context_modalities: Vec::new(),
            keyframes: Vec::new(),
            references: match head + 1 == sigmas.len() {
                true => vec![reference.clone()],
                false => Vec::new(),
            },
            sigma: sigma - 0.01,
            shift_video: 1.0,
            shift_audio: 1.0,
        };
        let outputs = dit.forward(&inputs, &[], None).unwrap();
        assert!(outputs.audio.is_empty());

        let mut reference = tensors.clone();
        for suffix in ["weight", "bias"] {
            let output = reference
                .get_mut(&format!("final_layer.video_out.{suffix}"))
                .unwrap();
            if head > 0 {
                for (value, offset) in output.data.iter_mut().zip(&heads[head][suffix]) {
                    *value += offset;
                }
            }
        }
        let config =
            DitConfig::from_shapes(|name| reference.get(name).map(|t| t.shape.clone())).unwrap();
        let expected =
            mmh3_cpu::dit::forward(&mmh3_cpu::dit::DitWeights::new(reference), &config, &inputs);
        assert_close(&format!("head {head}"), &outputs.video, &expected.video);
    }

    // A DiT without audio layers takes no audio frames.
    let mut inputs = DitInputs {
        video: picture,
        audio: unbatched(tensor(&file, "input.audio")),
        context: unbatched(tensor(&file, "input.context")),
        context_modalities: Vec::new(),
        keyframes: Vec::new(),
        references: Vec::new(),
        sigma: 0.5,
        shift_video: 1.0,
        shift_audio: 1.0,
    };
    assert!(dit.forward(&inputs, &[], None).is_err());
    inputs.audio = Tensor::new(vec![0, 2, 0], Vec::new());
    assert!(dit.forward(&inputs, &[], None).is_ok());
}

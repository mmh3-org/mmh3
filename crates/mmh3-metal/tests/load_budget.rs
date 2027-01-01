#![cfg(target_os = "macos")]
//! The allocation limit is process-wide, so exercise the loaders in their own binary.

use mmh3_core::safetensors::{SafeTensors, write_f32};
use mmh3_metal::{allocated_bytes, dit::MetalDit, set_allocation_limit};
use std::path::Path;

#[test]
fn loading_with_room_only_for_the_final_weights() {
    resident_defers_blocks_but_still_checks_the_whole_budget();
    load_adapter();
    if mmh3_metal::Device::shared().unwrap().supports_tensor_ops() {
        load_encoder();
    }
}

fn resident_defers_blocks_but_still_checks_the_whole_budget() {
    let file = SafeTensors::open(Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/dit_tiny.safetensors"
    )))
    .unwrap();
    let eager = MetalDit::load(&file, "weight.").unwrap();
    let full = allocated_bytes();
    drop(eager);
    let worker = MetalDit::load_resident(&file, "weight.").unwrap();
    let initial = allocated_bytes();
    assert!(initial < full);
    worker
        .prepare_worker(32, &mut || panic!("room available"))
        .unwrap();
    assert_eq!(allocated_bytes(), full);
    worker
        .prepare_worker(32, &mut || panic!("blocks already loaded"))
        .unwrap();
    assert_eq!(allocated_bytes(), full);
    drop(worker);
    set_allocation_limit(full);
    assert!(MetalDit::load_resident(&file, "weight.").is_err_and(|e| e.is_out_of_memory()));
    let worker = MetalDit::load_fitting(&file, "weight.").unwrap();
    let mut asked = false;
    worker
        .prepare_worker(32, &mut || {
            asked = true;
            false
        })
        .unwrap();
    assert!(asked);
    assert_eq!(allocated_bytes(), initial);
    worker
        .prepare_worker(32, &mut || {
            set_allocation_limit(0);
            true
        })
        .unwrap();
    assert_eq!(allocated_bytes(), full);
    set_allocation_limit(0);
}

fn load_adapter() {
    let file = SafeTensors::open(Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/dit_tiny.safetensors"
    )))
    .unwrap();
    let mut dit = MetalDit::load(&file, "weight.").unwrap();
    let weight = file.get("weight.blocks.0.attn.out_proj.weight").unwrap();
    let [outputs, inputs] = weight.shape[..] else {
        panic!("expected a matrix");
    };
    let rank = 3;
    let path = std::env::temp_dir().join(format!(
        "mmh3-metal-budget-{}.safetensors",
        std::process::id()
    ));
    write_f32(
        &path,
        &[
            (
                "diffusion_model.blocks.0.attn.out_proj.lora_A.weight",
                &[rank, inputs],
                &vec![0.25; rank * inputs],
            ),
            (
                "diffusion_model.blocks.0.attn.out_proj.lora_B.weight",
                &[outputs, rank],
                &vec![0.5; outputs * rank],
            ),
            ("diffusion_model.blocks.0.attn.out_proj.alpha", &[], &[1.0]),
        ],
        &[],
    )
    .unwrap();
    let lora = SafeTensors::open(&path).unwrap();
    std::fs::remove_file(&path).unwrap();

    let bytes = if dit.device().supports_tensor_ops() {
        2
    } else {
        4
    };
    let limit = allocated_bytes() + bytes * rank * (inputs + outputs);
    set_allocation_limit(limit - 1);
    assert!(dit.add_lora(&lora, 0.5).unwrap_err().is_out_of_memory());
    set_allocation_limit(limit);
    assert_eq!(dit.add_lora(&lora, 0.5).unwrap(), 1);
    assert_eq!(allocated_bytes(), limit);
    set_allocation_limit(0);
    drop(dit);

    let mut streamed = MetalDit::load_fitting(&file, "weight.").unwrap();
    let initial = allocated_bytes();
    streamed.prepare_worker(32, &mut || false).unwrap();
    let full = allocated_bytes();
    assert!(full > initial);
    set_allocation_limit(full);
    assert_eq!(streamed.add_lora(&lora, 0.5).unwrap(), 1);
    assert_eq!(
        allocated_bytes(),
        initial + bytes * rank * (inputs + outputs)
    );
    set_allocation_limit(0);
    streamed.prepare_worker(32, &mut || false).unwrap();
    assert_eq!(allocated_bytes(), limit);
}

fn load_encoder() {
    use mmh3_core::tensor::Tensor;
    use mmh3_metal::video_encoder::{MetalVideoEncoder, Temporal};

    let file = SafeTensors::open(Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/video_encoder_tiny.safetensors"
    )))
    .unwrap();
    let clip = Tensor::load(&file, file.get("input.pixels").unwrap()).unwrap();
    let shape = clip.shape[1..].to_vec();
    let pixels = shape.iter().product::<usize>();
    let picture = Tensor::new(shape, clip.data[..pixels].to_vec());
    for temporal in [Temporal::Frame, Temporal::Clip] {
        let load = || MetalVideoEncoder::load(&file, temporal, 32, 16).unwrap();
        let encode = |encoder: &MetalVideoEncoder| match temporal {
            Temporal::Frame => encoder.encode_picture(&picture).unwrap().mean_latent(),
            Temporal::Clip => encoder.encode_clip(&clip).unwrap().mean_latent(),
        };
        let encoder = load();
        let limit = allocated_bytes();
        let expected = encode(&encoder);
        drop(encoder);

        set_allocation_limit(limit);
        let compact = load();
        assert_eq!(allocated_bytes(), limit);
        set_allocation_limit(0);
        assert_eq!(encode(&compact), expected, "{temporal:?}");
    }
}

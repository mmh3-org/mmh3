#![cfg(target_os = "macos")]
//! The allocation counter and limit belong to the process, so these checks share one test
//! in their own binary.

use mmh3_core::dit::inputs::DitInputs;
use mmh3_core::safetensors::SafeTensors;
use mmh3_core::tensor::Tensor;
use mmh3_metal::dit::MetalDit;
use mmh3_metal::text_encoder::MetalTextEncoder;
use std::path::Path;

mod common;

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/fixtures/dit_tiny.safetensors"
);

fn input(file: &SafeTensors, name: &str) -> Tensor {
    let mut tensor = Tensor::load(file, file.get(name).unwrap()).unwrap();
    tensor.shape.remove(0);
    tensor
}

#[test]
fn streaming_keeps_only_the_weights_that_will_be_used_again() {
    one_prompt();
    repeated_steps();
    sharing_a_warm_model();
}

fn one_prompt() {
    let (file, _) = common::tiny_checkpoint("streaming");
    let ids = [2, 1, 5, 3];
    let eager = MetalTextEncoder::load(&file).unwrap();
    let expected = eager.encode(&ids, &[0, 1]).unwrap();
    let resident_bytes = mmh3_metal::allocated_bytes();
    drop(eager);

    let mut streamed = MetalTextEncoder::load_fitting(&file).unwrap();
    let before = mmh3_metal::allocated_bytes();
    assert!(before < resident_bytes);
    streamed.read_once();
    let actual = streamed.encode(&ids, &[0, 1]).unwrap();
    std::fs::remove_file(file.path()).unwrap();
    assert_eq!(actual.context, expected.context);
    assert_eq!(actual.layers, expected.layers);
    assert_eq!(mmh3_metal::allocated_bytes(), before);
}

fn repeated_steps() {
    let file = SafeTensors::open(Path::new(FIXTURE)).unwrap();
    let inputs = DitInputs {
        video: input(&file, "input.video"),
        audio: input(&file, "input.audio"),
        context: input(&file, "input.context"),
        context_modalities: Vec::new(),
        keyframes: Vec::new(),
        references: Vec::new(),
        sigma: 0.7,
        shift_video: 3.0,
        shift_audio: 3.0,
    };
    let eager = MetalDit::load(&file, "weight.").unwrap();
    let resident_bytes = mmh3_metal::allocated_bytes();
    let whole = eager.forward(&inputs, &[], None).unwrap();
    drop(eager);

    // The smaller budget leaves less than the headroom, so no blocks can stay between calls.
    for limit in [0, mmh3_metal::allocated_bytes() + (256 << 20)] {
        mmh3_metal::set_allocation_limit(limit);
        let streamed = MetalDit::load_fitting(&file, "weight.").unwrap();
        let before = mmh3_metal::allocated_bytes();
        assert!(before < resident_bytes);
        for _ in 0..2 {
            let output = streamed.forward(&inputs, &[], None).unwrap();
            assert_eq!(output.video, whole.video);
            assert_eq!(output.audio, whole.audio);
        }
        if limit == 0 {
            assert!(mmh3_metal::allocated_bytes() > before);
        } else {
            assert_eq!(mmh3_metal::allocated_bytes(), before);
        }
    }
    mmh3_metal::set_allocation_limit(0);
}

fn sharing_a_warm_model() {
    let file = SafeTensors::open(Path::new(FIXTURE)).unwrap();
    let dit = MetalDit::load_fitting(&file, "weight.").unwrap();
    let heads = 0..dit.config().heads;
    let fixed = mmh3_metal::allocated_bytes();

    // Enough for one rank to keep the tiny model. Half is below the working headroom.
    mmh3_metal::set_allocation_limit(1536 << 20);
    dit.prepare_rank(1, heads.clone(), &mut || false).unwrap();
    assert!(mmh3_metal::allocated_bytes() > fixed);
    dit.prepare_shared_rank(1, heads.clone(), 2, &mut || {
        panic!("evicting another model cannot increase this slot's share")
    })
    .unwrap();
    assert_eq!(mmh3_metal::allocated_bytes(), fixed);
    dit.prepare_rank(1, heads, &mut || false).unwrap();
    assert!(mmh3_metal::allocated_bytes() > fixed);
    mmh3_metal::set_allocation_limit(0);
}

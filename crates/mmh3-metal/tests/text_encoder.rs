#![cfg(target_os = "macos")]
use mmh3_core::dit::timestep::Modality;
use mmh3_core::safetensors::{SafeTensors, write_f32};
use mmh3_core::vision::VisionPrompt;
use mmh3_metal::{
    AttentionPrecision, Device, LinearPrecision, ops::Array, text_encoder::MetalTextEncoder,
    vision::VisionEmbeddings,
};

mod common;

fn tiny_encoder(name: &str) -> (MetalTextEncoder, Vec<f32>) {
    let (file, embedding) = common::tiny_checkpoint(name);
    let encoder = MetalTextEncoder::load(&file).unwrap();
    std::fs::remove_file(file.path()).unwrap();
    (encoder, embedding)
}

#[test]
fn a_gap_in_the_layer_norms_reports_the_missing_weight() {
    let path = std::env::temp_dir().join(format!(
        "mmh3-metal-text-incomplete-{}.safetensors",
        std::process::id()
    ));
    write_f32(
        &path,
        &[(
            "model.layers.1.post_attention_layernorm.weight",
            &[1],
            &[1.0],
        )],
        &[],
    )
    .unwrap();
    let file = SafeTensors::open(&path).unwrap();
    let result = MetalTextEncoder::load_fitting(&file);
    std::fs::remove_file(path).unwrap();
    let Err(error) = result else {
        panic!("accepted a checkpoint with a missing layer norm");
    };
    assert!(
        error
            .to_string()
            .contains("model.layers.0.input_layernorm.weight"),
        "{error}"
    );
}

#[test]
fn language_tower_preserves_causal_prefixes_and_captures_final_hidden_states() {
    let (encoder, _) = tiny_encoder("causal");
    let prefix = encoder.encode(&[2, 1], &[]).unwrap();
    let full = encoder.encode(&[2, 1, 5, 3], &[0, 1]).unwrap();
    assert_eq!(full.context.shape, [4, 32]);
    assert_eq!(full.layers.len(), 2);
    assert_eq!(full.layers[1].1.data, full.context.data);

    for (&a, &b) in prefix.context.data.iter().zip(&full.context.data) {
        assert!(
            a.is_finite() && b.is_finite() && (a - b).abs() < 2e-5,
            "causal prefix changed: {a} != {b}"
        );
    }

    assert!(
        full.layers[0]
            .1
            .data
            .iter()
            .zip(&full.context.data)
            .any(|(&a, &b)| (a - b).abs() > 1e-3)
    );
    assert!(encoder.encode(&[], &[]).is_err());
    assert!(encoder.encode(&[8], &[]).is_err());
}

#[test]
fn pictures_take_their_rows_positions_and_deepstack_features() {
    let (encoder, table) = tiny_encoder("pictures");
    let device = Device::shared().unwrap();
    let ids = [2, 1, 7, 7, 7, 5, 3];
    let (start, tokens) = (2, 3);
    let text_positions: Vec<[usize; 3]> = (0..ids.len()).map(|t| [t; 3]).collect();
    let prompt = |positions: Vec<[usize; 3]>| VisionPrompt {
        ids: ids.to_vec(),
        picture_starts: vec![start],
        modalities: vec![Modality::Text; ids.len()],
        positions,
    };
    let rows = |values: &[f32]| Array::from_f32(&device, tokens, 32, values).unwrap();
    let picture = |merged: &[f32], deepstack: &[Vec<f32>]| VisionEmbeddings {
        merged: rows(merged),
        deepstack: deepstack.iter().map(|values| rows(values)).collect(),
        tokens,
    };
    let text = encoder.encode(&ids, &[0, 1]).unwrap();

    // Without pictures, a prompt is its text.
    let plain = VisionPrompt {
        picture_starts: Vec::new(),
        ..prompt(text_positions.clone())
    };
    let encoded = encoder.encode_prompt(&plain, &[], &[0, 1]).unwrap();
    assert_eq!(encoded.context.data, text.context.data);
    assert!(
        encoder
            .encode_prompt(&plain, &[picture(&[0.0; 96], &[])], &[])
            .is_err()
    );

    // A picture whose embeddings are its tokens' own and whose features are zeros changes
    // nothing.
    let own = &table[7 * 32..8 * 32].repeat(tokens);
    let zeros = vec![vec![0.0; tokens * 32]; 3];
    let same = encoder
        .encode_prompt(
            &prompt(text_positions.clone()),
            &[picture(own, &zeros)],
            &[0, 1],
        )
        .unwrap();
    assert_eq!(same.context.data, text.context.data);

    // Other embeddings change the picture's rows and the ones after them, but not the ones
    // before, which attend to nothing later.
    let other: Vec<f32> = (0..tokens * 32).map(|i| (i as f32 * 0.7).cos()).collect();
    let embedded = encoder
        .encode_prompt(
            &prompt(text_positions.clone()),
            &[picture(&other, &zeros)],
            &[0],
        )
        .unwrap();
    let before = start * 32;
    assert_eq!(embedded.context.data[..before], text.context.data[..before]);
    for row in start..ids.len() {
        let range = row * 32..(row + 1) * 32;
        assert_ne!(
            embedded.context.data[range.clone()],
            text.context.data[range]
        );
    }

    // A layer's DeepStack features add to the picture's rows after that layer is captured.
    let features: Vec<Vec<f32>> = (0..3)
        .map(|layer| {
            (0..tokens * 32)
                .map(|i| ((i + 5 * layer) as f32 * 0.3).sin())
                .collect()
        })
        .collect();
    let stacked = encoder
        .encode_prompt(
            &prompt(text_positions.clone()),
            &[picture(&other, &features)],
            &[0, 1],
        )
        .unwrap();
    assert_eq!(stacked.layers[0].1.data, embedded.layers[0].1.data);
    // Layer 1 sees layer 0's features, and the context takes those of layer 1 on top.
    let second = &stacked.layers[1].1.data;
    assert_eq!(second[..before], embedded.context.data[..before]);
    assert_ne!(second[before..], embedded.context.data[before..]);
    let after = (start + tokens) * 32;
    let context = &stacked.context.data;
    for (index, (&with, &without)) in context[before..after]
        .iter()
        .zip(&second[before..after])
        .enumerate()
    {
        let expected = without + features[1][index];
        assert!((with - expected).abs() < 1e-6, "{with} != {expected}");
    }
    assert_eq!(context[after..], second[after..]);

    // The picture's rows spread over the height and width axes of the rotary positions.
    let mut positions = text_positions;
    for (index, position) in positions[start..start + tokens].iter_mut().enumerate() {
        *position = [start, start + index / 2, start + index % 2];
    }
    let placed = encoder
        .encode_prompt(&prompt(positions), &[picture(&other, &zeros)], &[])
        .unwrap();
    assert_eq!(placed.context.data[..before], text.context.data[..before]);
    // The picture's first token sits at [2, 2, 2] either way.
    assert_eq!(
        placed.context.data[before..before + 32],
        embedded.context.data[before..before + 32]
    );
    assert_ne!(
        placed.context.data[before + 32..],
        embedded.context.data[before + 32..]
    );
}

#[test]
fn floating_point_weights_skip_prefix_storage_even_in_int8_mode() {
    let device = Device::shared().unwrap();
    if !device.supports_tensor_ops() {
        return;
    }
    let (mut encoder, _) = tiny_encoder("prefix-float");
    encoder
        .set_precision(LinearPrecision::Int8, AttentionPrecision::Fp16)
        .unwrap();
    let mut prompt = VisionPrompt {
        ids: vec![2, 7, 1, 3],
        picture_starts: vec![1],
        positions: (0..4).map(|i| [i; 3]).collect(),
        modalities: vec![Modality::Text; 4],
    };
    let pictures = [VisionEmbeddings {
        merged: Array::from_f32(&device, 1, 32, &[0.125; 32]).unwrap(),
        deepstack: vec![],
        tokens: 1,
    }];
    let whole = encoder.encode_prompt(&prompt, &pictures, &[]).unwrap();
    let (context, prefix) = encoder.encode_picture_prefix(&prompt, &pictures).unwrap();
    assert!(prefix.is_none());
    assert_eq!(context.data, whole.context.data);
    prompt.picture_starts[0] = usize::MAX;
    assert!(encoder.encode_picture_prefix(&prompt, &pictures).is_err());
}

#[test]
#[ignore = "needs the Qwen3-VL INT8 checkpoint in MMH3_TEXT_ENCODER and Metal tensor operations"]
fn picture_prefix_matches_the_complete_language_tower_bit_for_bit() {
    use mmh3_core::{
        picture::Picture,
        tokenizer::Tokenizer,
        vision::{VisionGrid, picture_prompt},
    };
    use mmh3_metal::vision::MetalVisionEncoder;
    let path = std::env::var_os("MMH3_TEXT_ENCODER").unwrap();
    let file = SafeTensors::open(std::path::Path::new(&path)).unwrap();
    let tokenizer = Tokenizer::h3();
    for (width, height) in [(608, 96), (1024, 1024)] {
        let picture = Picture {
            width,
            height,
            pixels: (0..width * height * 3).map(|i| (i % 251) as u8).collect(),
        };
        let grid = VisionGrid::for_picture(height, width);
        let prompt = |instruction: &str| picture_prompt(&tokenizer, instruction, &[grid], 4096);
        let pictures = {
            let mut vision = MetalVisionEncoder::load(&file).unwrap();
            vision
                .set_precision(LinearPrecision::Int8, AttentionPrecision::Fp16)
                .unwrap();
            [vision.encode(&picture.to_tensor()).unwrap()]
        };
        let mut encoder = MetalTextEncoder::load_fitting(&file).unwrap();
        encoder
            .set_precision(LinearPrecision::Int8, AttentionPrecision::Fp16)
            .unwrap();
        let original = prompt("A ship on the water.");
        let (first, prefix) = encoder.encode_picture_prefix(&original, &pictures).unwrap();
        let saved = prefix.unwrap();
        let check = |prompt: &VisionPrompt, actual: &mmh3_core::tensor::Tensor| {
            let expected = encoder
                .encode_prompt(prompt, &pictures, &[])
                .unwrap()
                .context;
            assert_eq!(actual.shape, expected.shape);
            assert_eq!(actual.data.len(), expected.data.len());
            for (i, (a, b)) in actual.data.iter().zip(&expected.data).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "first difference at {i} of {} tokens",
                    prompt.ids.len()
                );
            }
        };
        check(&original, &first);
        for n in [0, 1, 63, 64, 65] {
            let edited = prompt(&" blue".repeat(n));
            assert_eq!(edited.ids.len(), saved.rows() + n);
            let actual = encoder.continue_prompt(&edited, &saved).unwrap().unwrap();
            check(&edited, &actual);
        }
    }
}

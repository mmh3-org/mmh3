use super::{
    ContextKey, ContextPicture, Kind, Models, PromptInput, SafeTensors, encode_prompt, locked,
};
use mmh3_core::{dit::timestep::Modality, vision::VisionPrompt};
use mmh3_metal::{
    AttentionPrecision, Device, LinearPrecision, ops::Array, text_encoder::MetalTextEncoder,
    vision::VisionEmbeddings,
};
use std::io::Write;
use std::path::Path;

const WIDTH: usize = 256;

fn tiny_int8_encoder(path: &Path) -> SafeTensors {
    let mut entries = Vec::new();
    let mut data = Vec::new();
    let mut add = |name: String, kind: &str, shape: &[usize], bytes: Vec<u8>| {
        let start = data.len();
        data.extend(bytes);
        entries.push(format!(
            r#""model.{name}":{{"dtype":"{kind}","shape":{shape:?},"data_offsets":[{start},{}]}}"#,
            data.len()
        ));
    };
    let floats = |n: usize, scale: f32| scale.to_le_bytes().repeat(n);
    let table = (0..8 * WIDTH)
        .flat_map(|i| ((i % 43) as f32 * 0.01).to_le_bytes())
        .collect();
    add("embed_tokens.weight".into(), "F32", &[8, WIDTH], table);
    for i in 0..2 {
        for (part, dim) in [
            ("input_layernorm", WIDTH),
            ("post_attention_layernorm", WIDTH),
            ("self_attn.q_norm", 128),
            ("self_attn.k_norm", 128),
        ] {
            add(
                format!("layers.{i}.{part}.weight"),
                "F32",
                &[dim],
                floats(dim, 1.0),
            );
        }
        for (part, outputs) in [
            ("self_attn.q_proj", WIDTH),
            ("self_attn.k_proj", 128),
            ("self_attn.v_proj", 128),
            ("self_attn.o_proj", WIDTH),
            ("mlp.gate_proj", WIDTH),
            ("mlp.up_proj", WIDTH),
            ("mlp.down_proj", WIDTH),
        ] {
            let name = format!("layers.{i}.{part}");
            let hint = br#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}"#;
            add(
                format!("{name}.comfy_quant"),
                "U8",
                &[hint.len()],
                hint.to_vec(),
            );
            let weights = (0..outputs * WIDTH)
                .map(|j| ((j * 17 + 11 * i) % 31) as i8 - 15)
                .map(|v| v as u8)
                .collect();
            add(format!("{name}.weight"), "I8", &[outputs, WIDTH], weights);
            add(
                format!("{name}.weight_scale"),
                "F32",
                &[outputs],
                floats(outputs, 0.002),
            );
        }
    }
    let mut header = format!("{{{}}}", entries.join(","));
    while !header.len().is_multiple_of(8) {
        header.push(' ');
    }
    let mut file = std::fs::File::create(path).unwrap();
    file.write_all(&(header.len() as u64).to_le_bytes())
        .unwrap();
    file.write_all(header.as_bytes()).unwrap();
    file.write_all(&data).unwrap();
    drop(file);
    SafeTensors::open(path).unwrap()
}

fn prompt(rows: usize, suffix: usize) -> VisionPrompt {
    let n = rows + suffix;
    VisionPrompt {
        ids: (0..n).map(|i| (i % 8) as u32).collect(),
        positions: (0..n).map(|i| [i; 3]).collect(),
        modalities: vec![Modality::Text; n],
        picture_starts: vec![1],
    }
}

fn features(device: &Device, rows: usize) -> Vec<VisionEmbeddings> {
    let tokens = rows - 2;
    let data: Vec<_> = (0..tokens * WIDTH)
        .map(|i| (i % 53) as f32 * 0.01)
        .collect();
    let merged = Array::from_f32(device, tokens, WIDTH, &data).unwrap();
    vec![VisionEmbeddings {
        deepstack: vec![merged.clone()],
        merged,
        tokens,
    }]
}

#[test]
fn exact_prefix_on_either_side_of_a_query_tile() {
    let device = Device::shared().unwrap();
    if !device.supports_tensor_ops() {
        return;
    }
    let temp = tempfile::tempdir().unwrap();
    let file = tiny_int8_encoder(&temp.path().join("encoder.safetensors"));
    let mut encoder = MetalTextEncoder::load(&file).unwrap();
    encoder
        .set_precision(LinearPrecision::Int8, AttentionPrecision::Fp16)
        .unwrap();
    for rows in [63, 64, 65] {
        let pictures = features(&device, rows);
        let (_, prefix) = encoder
            .encode_picture_prefix(&prompt(rows, 4), &pictures)
            .unwrap();
        let prefix = prefix.unwrap();
        for n in [0, 1, 63, 64, 65] {
            let changed = prompt(rows, n);
            let got = encoder.continue_prompt(&changed, &prefix).unwrap().unwrap();
            let full = encoder
                .encode_prompt(&changed, &pictures, &[])
                .unwrap()
                .context;
            assert_eq!(got.shape, full.shape);
            assert_eq!(got.data.len(), full.data.len());
            for (i, (a, b)) in got.data.iter().zip(&full.data).enumerate() {
                assert!(
                    a.is_finite() && a.to_bits() == b.to_bits(),
                    "mismatch in {rows}+{n} tokens at {i}: {a} vs {b}"
                );
            }
        }
        let mut models = Models::new(0);
        models.prefix = Some((vec![ContextPicture::Video(1)], prefix));
        if rows == 64 {
            assert_eq!(models.release_all(), 0);
        } else {
            assert!(matches!(
                models.release_oldest_except(&[]),
                Some(Kind::PicturePrefix)
            ));
        }
        assert!(models.prefix.is_none());
    }
}

#[test]
fn a_clip_can_reclaim_the_previous_picture_prefix() {
    let device = Device::shared().unwrap();
    if !device.supports_tensor_ops() {
        return;
    }
    let temp = tempfile::tempdir().unwrap();
    let file = tiny_int8_encoder(&temp.path().join("encoder.safetensors"));
    let picture = prompt(64, 1);
    let mut key = ContextKey::text(file.local_identity(), picture.ids.clone());
    key.references = vec![ContextPicture::Video(1)];
    let options = std::collections::HashMap::new();
    encode_prompt(
        &file,
        Some(key),
        &options,
        PromptInput::Vision(&picture),
        || Ok(features(&device, 64)),
    )
    .unwrap();
    assert!(locked(0).prefix.is_some());

    let clip = prompt(65, 3);
    encode_prompt(&file, None, &options, PromptInput::Vision(&clip), || {
        if locked(0).prefix.is_some() {
            return Err(mmh3_metal::Error::out_of_memory("no room for clip".into()).into());
        }
        Ok(features(&device, 65))
    })
    .unwrap();
    let mut models = locked(0);
    assert!(models.prefix.is_none());
    if !models.stream_text {
        assert!(models.text_encoder.kept.is_some());
    }
    models.release_all();
}

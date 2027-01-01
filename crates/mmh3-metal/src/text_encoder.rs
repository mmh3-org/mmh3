//! Qwen3-VL language tower for prompts of text and of the pictures the vision tower embeds. The
//! output precedes the final model norm.
//!
//! A single prompt reads each layer as it runs. The embedding table stays on the disk, and
//! an encoder reads the rows of the prompt from there.
use crate::{
    Buffer, Error, Result,
    model::{Concatenated, Weight, Weights},
    ops::{Array, attends_in_half},
    streaming::{Stream, fits},
    vision::VisionEmbeddings,
};
use mmh3_core::{
    safetensors::{DType, SafeTensors},
    streaming::{Arrangement, Files, give_up_order},
    tensor::Tensor,
    vision::VisionPrompt,
};
use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;

mod prefix;
use prefix::Pass;
pub use prefix::PicturePrefix;

const PREFIX: &str = "model.";
const EMBEDDING: &str = "embed_tokens.weight";
const HEAD_DIM: usize = 128;
const NORM_EPS: f32 = 1e-6;
const ROPE_THETA: f32 = 5_000_000.0;
/// The layers of a block that read one input, read as one layer each so that the input is rotated
/// and packed once for them and one product covers their outputs.
const CONCATENATED: [(&str, &[&str]); 2] = [
    (
        "self_attn.qkv_proj",
        &["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
    ),
    ("mlp.gate_up_proj", &["mlp.gate_proj", "mlp.up_proj"]),
];

/// The layers of the checkpoint's `layers` blocks that are read concatenated.
fn concatenations(layers: usize) -> Vec<Concatenated> {
    (0..layers)
        .flat_map(|layer| {
            CONCATENATED.iter().map(move |(name, parts)| Concatenated {
                name: format!("layers.{layer}.{name}"),
                parts: parts
                    .iter()
                    .map(|part| format!("layers.{layer}.{part}"))
                    .collect(),
            })
        })
        .collect()
}

/// How many blocks the checkpoint has.
fn layer_count(file: &SafeTensors) -> Result<usize> {
    let layers = (0..)
        .take_while(|i| {
            file.get(&format!("{PREFIX}layers.{i}.input_layernorm.weight"))
                .is_some()
        })
        .count();
    if file.tensors().iter().any(|info| {
        info.name
            .strip_prefix(PREFIX)
            .and_then(layer_of)
            .is_some_and(|index| index >= layers)
    }) {
        return Err(Error::new(format!(
            "missing tensor {PREFIX}layers.{layers}.input_layernorm.weight"
        )));
    }
    Ok(layers)
}

pub struct MetalTextEncoder {
    identity: u64,
    weights: Weights,
    hidden: usize,
    layers: usize,
    heads: usize,
    kv_heads: usize,
    /// The layers read on the way, when some are.
    stream: Option<RefCell<Stream>>,
    /// The checkpoint, the offset and the type of the embedding table.
    embedding: (File, u64, DType),
}

pub struct TextEncoding {
    pub context: Tensor,
    pub layers: Vec<(usize, Tensor)>,
}

/// The layer a tensor belongs to.
fn layer_of(name: &str) -> Option<usize> {
    name.strip_prefix("layers.")?
        .split_once('.')?
        .0
        .parse()
        .ok()
}

/// The checkpoint, the offset and the type of the embedding table, whose rows a prompt reads.
fn embedding(file: &SafeTensors) -> Result<(File, u64, DType)> {
    let embedding = file
        .get(&format!("{PREFIX}{EMBEDDING}"))
        .ok_or_else(|| Error::new(format!("missing tensor {PREFIX}{EMBEDDING}")))?;
    Ok((
        file.reader().try_clone()?,
        file.file_offset(embedding),
        embedding.dtype,
    ))
}

impl MetalTextEncoder {
    /// Loads the whole encoder but its embedding table, or fails as out of memory when it does not
    /// fit in the GPU's share, which Metal would fill past by paging rather than refuse.
    pub fn load(file: &SafeTensors) -> Result<Self> {
        let embedding = embedding(file)?;
        let bytes = file
            .tensors()
            .iter()
            .filter(|info| {
                info.name
                    .strip_prefix(PREFIX)
                    .is_some_and(|name| name != EMBEDDING)
            })
            .map(|info| info.byte_count())
            .sum();
        if !fits(bytes)? {
            return Err(Error::out_of_memory(format!(
                "the text encoder's {bytes} bytes do not fit in the GPU's share of memory"
            )));
        }
        let layers = layer_count(file)?;
        let weights = Weights::load_concatenating(
            file,
            PREFIX,
            |_| true,
            |name| name == EMBEDDING,
            &concatenations(layers),
        )?;
        Self::from_weights(file, layers, weights, None, embedding)
    }

    /// Select the precisions of the encoder's INT8 layers and of its attention.
    pub fn set_precision(
        &mut self,
        linear: crate::LinearPrecision,
        attention: crate::AttentionPrecision,
    ) -> Result<()> {
        self.weights.set_precision((linear, attention))
    }

    /// Reads layers as the prompt runs, keeping those that fit unless `read_once` is set.
    /// Keep the checkpoint available for later reads. Use `load` to read up front.
    pub fn load_fitting(file: &SafeTensors) -> Result<Self> {
        let mut files = Files::default();
        let layers = layer_count(file)?;
        let concatenated = concatenations(layers);
        let mut units: Vec<_> = (0..layers)
            .map(|layer| crate::streaming::unit(&format!("layers.{layer}")))
            .collect();
        let is_part = |layer: &str| {
            concatenated
                .iter()
                .any(|whole| whole.parts.iter().any(|part| part == layer))
        };
        for info in file.tensors() {
            let Some(name) = info.name.strip_prefix(PREFIX) else {
                continue;
            };
            let Some(layer) = layer_of(name) else {
                continue;
            };
            if name.ends_with(".comfy_quant")
                || name
                    .rsplit_once('.')
                    .is_some_and(|(layer, _)| is_part(layer))
            {
                continue;
            }
            units[layer].insert(
                name,
                info.dtype,
                info.shape.clone(),
                vec![files.piece(file, info)],
                Arrangement::Contiguous,
            );
        }
        for whole in &concatenated {
            let layer = layer_of(&whole.name).expect("a block's layer");
            for (name, infos, shape) in whole.tensors(file, PREFIX)? {
                units[layer].insert(
                    &name,
                    infos[0].dtype,
                    shape,
                    infos.iter().map(|info| files.piece(file, info)).collect(),
                    Arrangement::Contiguous,
                );
            }
        }
        let embedding = embedding(file)?;
        let weights = Weights::load_concatenating(
            file,
            PREFIX,
            |_| true,
            |name| name == EMBEDDING || layer_of(name).is_some(),
            &concatenated,
        )?;
        let order = give_up_order(units.len());
        let stream = Stream::new("text encoder layers", files, units, order);
        Self::from_weights(file, layers, weights, Some(stream), embedding)
    }

    /// Reads every layer on the way, keeping none back, for an encoder that encodes one prompt.
    /// It reads each layer once either way, and layers kept back would press the rest of the
    /// system's memory into swap and hold what the DiT wants next.
    pub fn read_once(&mut self) {
        if let Some(stream) = &self.stream {
            stream.borrow_mut().keep_none();
        }
    }

    fn from_weights(
        file: &SafeTensors,
        layers: usize,
        weights: Weights,
        stream: Option<Stream>,
        embedding: (File, u64, DType),
    ) -> Result<Self> {
        let hidden = weights.shape(EMBEDDING)?[1];
        // The query, key and value projections are read as one layer, so their widths come from
        // the checkpoint.
        let outputs = |name: &str| -> Result<usize> {
            let name = format!("{PREFIX}layers.0.self_attn.{name}_proj.weight");
            file.get(&name)
                .and_then(|info| info.shape.first().copied())
                .ok_or_else(|| Error::new(format!("missing tensor {name}")))
        };
        let heads = outputs("q")? / HEAD_DIM;
        let kv_heads = outputs("k")? / HEAD_DIM;
        if heads == 0 || kv_heads == 0 || !heads.is_multiple_of(kv_heads) || layers == 0 {
            return Err(Error::new("unsupported text encoder configuration".into()));
        }

        Ok(Self {
            identity: file.local_identity(),
            weights,
            hidden,
            layers,
            heads,
            kv_heads,
            stream: stream.map(RefCell::new),
            embedding,
        })
    }

    /// The prompt's rows of the embedding table.
    fn embed(&self, ids: &[u32]) -> Result<Array> {
        let w = &self.weights;
        let (file, offset, dtype) = &self.embedding;
        let row_bytes = self.hidden * dtype.size_in_bytes();
        let (unique, order) = embedding_rows(ids);
        let mut rows = vec![0; unique.len() * row_bytes];
        for (&id, row) in unique.iter().zip(rows.chunks_exact_mut(row_bytes)) {
            file.read_exact_at(row, offset + (id as usize * row_bytes) as u64)?;
        }
        let table = Weight {
            buffer: w.device.alloc(rows.len(), Some(&rows))?,
            shape: vec![unique.len(), self.hidden],
            dtype: *dtype,
        };
        w.embedding_of(&table, &order)
    }

    /// Rotary angles `[tokens, 64]` of (time, height, width) positions with Qwen3-VL's interleaved
    /// MRoPE: frequency i rotates by the height for i % 3 == 1 and by the width for i % 3 == 2
    /// among the first 60, and by the time otherwise. Text sits at the same position on all three
    /// axes, which makes these the plain rotary angles of its position.
    fn rope_angles(positions: &[[usize; 3]]) -> Vec<f32> {
        if positions.is_empty() {
            return Vec::new();
        }
        // Multiplying by rounded reciprocals would change some angles by one ULP.
        let divisors: [f32; HEAD_DIM / 2] =
            std::array::from_fn(|i| ROPE_THETA.powf(i as f32 / (HEAD_DIM / 2) as f32));
        let rows: Vec<[f32; HEAD_DIM / 2]> = positions
            .iter()
            .map(|position| {
                let axes = position.map(|v| v as f32);
                let mut row = [axes[0]; HEAD_DIM / 2];
                row[..60].as_chunks_mut::<3>().0.fill(axes);
                std::array::from_fn(|i| row[i] / divisors[i])
            })
            .collect();
        rows.into_flattened()
    }

    /// `rows` with each picture's rows replaced by what `replacement` gives for the picture, when
    /// it gives anything. The pictures come in order and do not overlap.
    fn with_pictures<'a>(
        rows: &Array,
        pictures: &[(usize, &'a VisionEmbeddings)],
        replacement: impl Fn(&'a VisionEmbeddings) -> Option<&'a Array>,
    ) -> Result<Array> {
        let [count, width] = rows.shape();
        let mut parts = Vec::new();
        let mut next = 0;
        for &(start, picture) in pictures {
            let Some(replacement) = replacement(picture) else {
                continue;
            };
            if start > next {
                parts.push(rows.slice(next, start - next, 0, width)?);
            }
            parts.push(replacement.clone());
            next = start + picture.tokens;
        }
        if next < count {
            parts.push(rows.slice(next, count - next, 0, width)?);
        }
        Array::concat(&parts, false)
    }

    /// Encodes token ids and returns the conditioning `[tokens, hidden]`, capturing the hidden
    /// states after the listed layers.
    pub fn encode(&self, ids: &[u32], capture: &[usize]) -> Result<TextEncoding> {
        let positions: Vec<[usize; 3]> = (0..ids.len()).map(|position| [position; 3]).collect();
        self.encode_positions(ids, &positions, &[], capture, Pass::Full)
    }

    /// Encodes a prompt with the embeddings of its pictures, in order: the pictures' rows take
    /// their embeddings in place of the pad tokens' and add their DeepStack features after the
    /// first layers, after those layers' hidden states are captured.
    pub fn encode_prompt(
        &self,
        prompt: &VisionPrompt,
        pictures: &[VisionEmbeddings],
        capture: &[usize],
    ) -> Result<TextEncoding> {
        self.encode_pictures(prompt, pictures, capture, Pass::Full)
    }

    fn encode_pictures(
        &self,
        prompt: &VisionPrompt,
        pictures: &[VisionEmbeddings],
        capture: &[usize],
        pass: Pass<'_>,
    ) -> Result<TextEncoding> {
        if pictures.len() != prompt.picture_starts.len() {
            return Err(Error::new(format!(
                "the prompt holds {} pictures, not {}",
                prompt.picture_starts.len(),
                pictures.len()
            )));
        }
        let pictures: Vec<(usize, &VisionEmbeddings)> = prompt
            .picture_starts
            .iter()
            .copied()
            .zip(pictures)
            .collect();
        self.encode_positions(&prompt.ids, &prompt.positions, &pictures, capture, pass)
    }

    fn encode_positions(
        &self,
        ids: &[u32],
        positions: &[[usize; 3]],
        pictures: &[(usize, &VisionEmbeddings)],
        capture: &[usize],
        mut prefix: Pass<'_>,
    ) -> Result<TextEncoding> {
        let w = &self.weights;
        let vocabulary = w.shape(EMBEDDING)?[0];
        if ids.is_empty() || ids.iter().any(|&id| id as usize >= vocabulary) {
            return Err(Error::new("invalid prompt token ids".into()));
        }
        if positions.len() != ids.len() {
            return Err(Error::new(
                "the prompt's positions do not match its ids".into(),
            ));
        }
        let mut end = 0;
        for &(start, picture) in pictures {
            let fits = |rows: &Array| rows.shape() == [picture.tokens, self.hidden];
            if start < end
                || start
                    .checked_add(picture.tokens)
                    .is_none_or(|end| end > ids.len())
                || !fits(&picture.merged)
                || !picture.deepstack.iter().all(fits)
            {
                return Err(Error::new(
                    "a picture's embeddings do not fit the prompt".into(),
                ));
            }
            end = start + picture.tokens;
        }

        let mut stream = self.stream.as_ref().map(RefCell::borrow_mut);
        if let Some(stream) = &mut stream {
            // FP32 rows of the residual, the projections and the MLP, several of each alive at once.
            let ffn = w.shape("layers.0.mlp.gate_up_proj.weight")?[0] / 2;
            stream.settle(
                w,
                ids.len() * (self.hidden * 64 + ffn * 16) + prefix.workspace(),
            )?;
        }
        let mut hidden = self.embed(ids)?;
        if !pictures.is_empty() {
            hidden = Self::with_pictures(&hidden, pictures, |picture| Some(&picture.merged))?;
        }
        let angles = Array::from_f32(
            &w.device,
            ids.len(),
            HEAD_DIM / 2,
            &Self::rope_angles(positions),
        )?;
        let mut layers = Vec::new();
        let mut pass = stream
            .as_mut()
            .map(|stream| stream.pass(w, 0..self.layers))
            .transpose()?;

        for layer in 0..self.layers {
            if let Some(pass) = &mut pass {
                pass.enter(layer)?;
            }
            let p = format!("layers.{layer}");
            let normalized = w.norm(&hidden, &format!("{p}.input_layernorm"), NORM_EPS)?;
            // The queries, the keys and the values side by side, from one product.
            let qkv = w.linear(&normalized, &format!("{p}.self_attn.qkv_proj"))?;
            let attended = self.attend(&mut prefix, layer, &p, &qkv, &angles)?;
            hidden = hidden.add(&w.linear(&attended, &format!("{p}.self_attn.o_proj"))?)?;
            let normalized = w.norm(&hidden, &format!("{p}.post_attention_layernorm"), NORM_EPS)?;
            let gate_up = format!("{p}.mlp.gate_up_proj");
            let down = format!("{p}.mlp.down_proj");
            let mlp = if w.linear_precision == crate::LinearPrecision::Int8 {
                // The INT8 product can pair the two halves before writing them to memory.
                w.linear(&w.linear_swiglu(&normalized, &gate_up)?, &down)?
            } else {
                w.linear_gated(&w.linear(&normalized, &gate_up)?, &down)?
            };
            hidden = hidden.add(&mlp)?;
            if let Some(pass) = &mut pass {
                pass.leave();
            }

            if capture.contains(&layer) {
                layers.push((
                    layer,
                    Tensor::new(vec![ids.len(), self.hidden], hidden.to_f32()?),
                ));
            }
            // The pictures' DeepStack features for this layer, with zeros in the other rows,
            // which leave them as they are.
            if prefix.adds_zeros(layer) {
                hidden = hidden.add(&Array::zeros(&w.device, ids.len(), self.hidden)?)?;
            } else if pictures
                .iter()
                .any(|(_, picture)| picture.deepstack.len() > layer)
            {
                let zeros = Array::zeros(&w.device, ids.len(), self.hidden)?;
                hidden = hidden.add(&Self::with_pictures(&zeros, pictures, |picture| {
                    picture.deepstack.get(layer)
                })?)?;
            }
        }

        Ok(TextEncoding {
            context: Tensor::new(vec![ids.len(), self.hidden], hidden.to_f32()?),
            layers,
        })
    }

    fn attend(
        &self,
        prefix: &mut Pass<'_>,
        layer: usize,
        p: &str,
        qkv: &Array,
        angles: &Array,
    ) -> Result<Array> {
        let w = &self.weights;
        let rows = qkv.shape()[0];
        if attends_in_half(&w.device, w.attention_precision, HEAD_DIM)
            && !w.contains(&format!("{p}.self_attn.q_norm.bias"))
            && !w.contains(&format!("{p}.self_attn.k_norm.bias"))
        {
            let q_norm = w.vector(&format!("{p}.self_attn.q_norm.weight"))?;
            let k_norm = w.vector(&format!("{p}.self_attn.k_norm.weight"))?;
            if let Some(inputs) =
                qwen_attention_inputs(qkv, &q_norm, &k_norm, angles, self.heads, self.kv_heads)?
            {
                return prefix.attend(self, layer, rows, inputs);
            }
        }

        let (q_width, kv_width) = (self.heads * HEAD_DIM, self.kv_heads * HEAD_DIM);
        let project = |name: &str, column: usize, heads: usize| -> Result<Array> {
            let x = qkv.slice(0, rows, column, heads * HEAD_DIM)?;
            w.norm(
                &x.reshape(rows * heads, HEAD_DIM)?,
                &format!("{p}.self_attn.{name}_norm"),
                NORM_EPS,
            )?
            .reshape(rows, heads * HEAD_DIM)?
            .rope(heads, angles)
        };

        let q = project("q", 0, self.heads)?;
        let k = project("k", q_width, self.kv_heads)?;
        let v = qkv.slice(0, rows, q_width + kv_width, kv_width)?;
        if matches!(prefix, Pass::Full) {
            q.attention_at(
                &k,
                &v,
                self.heads,
                self.kv_heads,
                true,
                w.attention_precision,
            )
        } else {
            prefix.attend(
                self,
                layer,
                rows,
                [q.to_half()?, k.to_half()?, v.to_half()?],
            )
        }
    }
}

fn qwen_attention_inputs(
    qkv: &Array,
    q_norm: &Array,
    k_norm: &Array,
    angles: &Array,
    heads: usize,
    kv_heads: usize,
) -> Result<Option<[Buffer; 3]>> {
    let [tokens, cols] = qkv.shape();
    let width = kv_heads
        .checked_mul(2)
        .and_then(|kv| heads.checked_add(kv))
        .and_then(|count| count.checked_mul(HEAD_DIM));
    if kv_heads == 0
        || heads == 0
        || !heads.is_multiple_of(kv_heads)
        || width != Some(cols)
        || q_norm.len() != HEAD_DIM
        || k_norm.len() != HEAD_DIM
        || angles.shape() != [tokens, HEAD_DIM / 2]
    {
        return Ok(None);
    }

    // Array bounds the whole projection to u32::MAX elements. Each output
    // is a subset, and eight SIMD groups each take one 128-element head.
    let groups = (qkv.len() / HEAD_DIM).div_ceil(8);
    let query_bytes = tokens * heads * HEAD_DIM * 2;
    let kv_bytes = tokens * kv_heads * HEAD_DIM * 2;
    let device = qkv.device();
    let query = device.scratch(query_bytes)?;
    let key = device.scratch(kv_bytes)?;
    let value = device.scratch(kv_bytes)?;
    device.run(
        "attention_qwen_inputs",
        &[
            &qkv.buffer,
            &q_norm.buffer,
            &k_norm.buffer,
            &angles.buffer,
            &query,
            &key,
            &value,
        ],
        &[
            tokens as u32,
            heads as u32,
            kv_heads as u32,
            NORM_EPS.to_bits(),
        ],
        groups,
        true,
    )?;
    Ok(Some([query, key, value]))
}

// Picture placeholders can repeat one token thousands of times. Read each row once and
// let the existing embedding gather restore the positions, including the placeholders.
fn embedding_rows(ids: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let mut indices = HashMap::new();
    let mut unique = Vec::new();
    let mut order = Vec::with_capacity(ids.len());
    for &id in ids {
        let row = indices.entry(id).or_insert_with(|| {
            let index = unique.len() as u32;
            unique.push(id);
            index
        });
        order.push(*row);
    }
    (unique, order)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_qwen_heads_match_separate_projections() -> Result<()> {
        let device = crate::Device::new()?;
        if !device.supports_tensor_ops() {
            return Ok(());
        }
        let array = |rows: usize, cols: usize, seed: usize| {
            let values = (0..rows * cols)
                .map(|i| {
                    let n = (i * 313 + seed * 113) % 1009;
                    (n as f32 - 504.) / (17 + i % 37) as f32
                })
                .collect::<Vec<_>>();
            Array::from_f32(&device, rows, cols, &values)
        };
        let qw = array(1, HEAD_DIM, 1)?;
        let kw = array(1, HEAD_DIM, 2)?;
        for (rows, heads, kv_heads) in [(1, 1, 1), (3, 3, 1), (47, 64, 8), (65, 4, 2)] {
            let q_width = heads * HEAD_DIM;
            let kv_width = kv_heads * HEAD_DIM;
            let qkv = array(rows, q_width + 2 * kv_width, 3)?;
            let angles = array(rows, HEAD_DIM / 2, 4)?;
            let project = |offset, count, weight: &Array| {
                qkv.slice(0, rows, offset, count * HEAD_DIM)?
                    .reshape(rows * count, HEAD_DIM)?
                    .norm(weight, 1e-6, false)?
                    .reshape(rows, count * HEAD_DIM)?
                    .rope(count, &angles)?
                    .to_half()
            };
            let expected = [
                project(0, heads, &qw)?,
                project(q_width, kv_heads, &kw)?,
                qkv.slice(0, rows, q_width + kv_width, kv_width)?
                    .to_half()?,
            ];
            let actual = qwen_attention_inputs(&qkv, &qw, &kw, &angles, heads, kv_heads)?.unwrap();
            for ((left, right), name) in expected.iter().zip(&actual).zip(["Q", "K", "V"]) {
                let (left, right) = (left.to_bytes()?, right.to_bytes()?);
                assert_eq!(left.len(), right.len());
                assert_eq!(
                    left.iter().zip(&right).position(|(x, y)| x != y),
                    None,
                    "{name} at {rows} rows, {heads} query and {kv_heads} key heads"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn qwen_packing_requires_a_complete_projection_and_full_rotary_pairs() -> Result<()> {
        let device = crate::Device::new()?;
        let norm = Array::zeros(&device, 1, HEAD_DIM)?;
        let angles = Array::zeros(&device, 2, HEAD_DIM / 2)?;
        let qkv = Array::zeros(&device, 2, 4 * HEAD_DIM)?;
        let supported = |input: &Array, w: &Array, a: &Array, q, kv| {
            qwen_attention_inputs(input, w, &norm, a, q, kv).map(|p| p.is_some())
        };
        assert!(!supported(&qkv, &norm, &angles, 1, 1)?);
        assert!(!supported(&qkv, &norm, &angles, 0, 2)?);
        assert!(!supported(&qkv, &norm, &angles, 4, 0)?);
        let uneven = Array::zeros(&device, 2, 7 * HEAD_DIM)?;
        assert!(!supported(&uneven, &norm, &angles, 3, 2)?);
        assert!(!supported(&qkv, &norm, &angles, usize::MAX, 1)?);
        assert!(!supported(&qkv, &norm, &angles, 2, usize::MAX)?);
        let small = Array::zeros(&device, 2, HEAD_DIM / 4)?;
        assert!(!supported(&qkv, &norm, &small, 2, 1)?);
        assert!(!supported(&qkv, &small, &angles, 2, 1)?);
        Ok(())
    }

    #[test]
    fn embedding_gather_restores_every_token_in_prompt_order() {
        for (ids, rows) in [
            (vec![9, 8, 2], vec![9, 8, 2]),
            (vec![7, 0, 7, 7, 2, 0], vec![7, 0, 2]),
            (vec![42; 4096], vec![42]),
        ] {
            let (unique, order) = embedding_rows(&ids);
            assert_eq!(unique, rows);
            let gathered: Vec<_> = order.into_iter().map(|i| unique[i as usize]).collect();
            assert_eq!(gathered, ids);
        }
    }

    #[test]
    fn interleaves_the_axes_of_the_rotary_positions() {
        assert!(MetalTextEncoder::rope_angles(&[]).is_empty());
        let positions = [[3; 3], [7, 30, 48], [8191, 46, 17]];
        let angles = MetalTextEncoder::rope_angles(&positions);
        assert_eq!(angles.len(), positions.len() * 64);
        for (position, row) in positions.iter().zip(angles.as_chunks::<64>().0) {
            for (i, angle) in row.iter().enumerate() {
                // Past the first 60 frequencies every one takes the time.
                let axis = if i < 60 { i % 3 } else { 0 };
                let expected = position[axis] as f32 / 5_000_000f32.powf(i as f32 / 64.0);
                assert_eq!(
                    angle.to_bits(),
                    expected.to_bits(),
                    "{position:?}, band {i}"
                );
            }
        }
    }
}

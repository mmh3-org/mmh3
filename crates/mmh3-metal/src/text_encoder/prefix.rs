//! A causal language layer cannot see the text that follows the pictures.
use super::{HEAD_DIM, MetalTextEncoder, VisionEmbeddings, VisionPrompt, fits};
use crate::{
    AttentionPrecision, Buffer, Error, LinearPrecision, Result,
    ops::{Array, TENSOR_ATTENTION_QUERIES, half_attention},
};
use mmh3_core::tensor::Tensor;

const LIMIT: usize = 256 << 20;

/// The language states of the pictures and their labels, before the instruction.
pub struct PicturePrefix {
    encoder: u64,
    attention: AttentionPrecision,
    ids: Vec<u32>,
    positions: Vec<[usize; 3]>,
    starts: Vec<usize>,
    deepstack: usize,
    size: Footprint,
    layers: Vec<Layer>,
    states: Vec<f32>,
}

struct Footprint {
    resume: usize,
    total: usize,
}

impl Footprint {
    fn new(
        rows: usize,
        hidden: usize,
        layers: usize,
        heads: usize,
        kv_heads: usize,
    ) -> Option<Self> {
        let tail = rows % TENSOR_ATTENTION_QUERIES;
        let queries = tail.checked_mul(heads)?;
        let kv = rows.checked_mul(kv_heads)?.checked_mul(2)?;
        let layer = queries.checked_add(kv)?.checked_mul(HEAD_DIM * 2)?;
        let states = rows.checked_mul(hidden)?.checked_mul(4)?;
        let total = layer.checked_mul(layers)?.checked_add(states)?;
        // Replaying the partial tile also writes an FP32 result for its old queries.
        let resume = layer.checked_add(queries.checked_mul(HEAD_DIM * 4)?)?;
        (rows != 0 && total <= LIMIT).then_some(Self { resume, total })
    }
}

struct Layer {
    // Keep the end of a partial query tile so each new query occupies the same
    // matrix lane and visits exactly the same key tiles as in a complete pass.
    queries: Option<Buffer>,
    keys: Buffer,
    values: Buffer,
}

impl PicturePrefix {
    pub fn rows(&self) -> usize {
        self.ids.len()
    }

    /// The caller also checks the fitted pictures themselves, in input order.
    pub fn matches(
        &self,
        encoder: u64,
        attention: AttentionPrecision,
        prompt: &VisionPrompt,
    ) -> bool {
        self.encoder == encoder
            && self.attention == attention
            && prompt.picture_starts == self.starts
            && prompt.ids.starts_with(&self.ids)
            && prompt.positions.starts_with(&self.positions)
            && prompt.ids.len() == prompt.positions.len()
    }
}

pub(super) enum Pass<'a> {
    Full,
    Keep(&'a mut PicturePrefix),
    Resume(&'a PicturePrefix),
}

impl Pass<'_> {
    pub(super) fn workspace(&self) -> usize {
        match self {
            Self::Full => 0,
            Self::Keep(prefix) => prefix.size.total,
            Self::Resume(prefix) => prefix.size.resume,
        }
    }

    pub(super) fn adds_zeros(&self, layer: usize) -> bool {
        matches!(self, Self::Resume(prefix) if layer < prefix.deepstack)
    }

    pub(super) fn attend(
        &mut self,
        encoder: &MetalTextEncoder,
        layer: usize,
        q: &Array,
        k: &Array,
        v: &Array,
    ) -> Result<Array> {
        let w = &encoder.weights;
        let heads = encoder.heads;
        let kv_heads = encoder.kv_heads;
        if matches!(self, Self::Full) {
            return q.attention_at(k, v, heads, kv_heads, true, w.attention_precision);
        }

        let (mut query, mut key, mut value) = (q.to_half()?, k.to_half()?, v.to_half()?);
        let (mut extra, mut rows) = (0, 0);
        let q_bytes = heads * HEAD_DIM * 2;
        let kv_bytes = kv_heads * HEAD_DIM * 2;
        match self {
            Self::Keep(prefix) => {
                let take = |src: &Buffer, offset, bytes| -> Result<Buffer> {
                    let kept = w.device.alloc(bytes, None)?;
                    kept.copy_range(src, offset, 0, bytes)?;
                    Ok(kept)
                };
                let n = prefix.rows();
                let tail = n % TENSOR_ATTENTION_QUERIES;
                prefix.layers.push(Layer {
                    queries: (tail > 0)
                        .then(|| take(&query, (n - tail) * q_bytes, tail * q_bytes))
                        .transpose()?,
                    keys: take(&key, 0, n * kv_bytes)?,
                    values: take(&value, 0, n * kv_bytes)?,
                });
            }
            Self::Resume(prefix) => {
                let prepend =
                    |src: &Buffer, first: usize, suffix: &Buffer, width: usize| -> Result<Buffer> {
                        let joined = w.device.scratch((first + q.rows) * width)?;
                        joined.copy_range(src, 0, 0, first * width)?;
                        joined.copy_range(suffix, 0, first * width, q.rows * width)?;
                        Ok(joined)
                    };
                let saved = &prefix.layers[layer];
                rows = prefix.rows();
                if let Some(tail) = &saved.queries {
                    extra = rows % TENSOR_ATTENTION_QUERIES;
                    query = prepend(tail, extra, &query, q_bytes)?;
                }
                key = prepend(&saved.keys, rows, &key, kv_bytes)?;
                value = prepend(&saved.values, rows, &value, kv_bytes)?;
            }
            Self::Full => unreachable!(),
        }
        let output = half_attention(
            &w.device,
            [&query, &key, &value],
            [extra + q.rows, rows + q.rows, 1],
            heads,
            kv_heads,
            HEAD_DIM,
            true,
        )?;
        if extra == 0 {
            Ok(output)
        } else {
            output.slice(extra, q.rows, 0, q.cols)
        }
    }
}

impl MetalTextEncoder {
    fn supports_prefix(&self, tokens: usize) -> bool {
        // Floating point products may change their reduction order when the
        // suffix alone selects a different matrix multiplication tile.
        self.weights.linear_precision == LinearPrecision::Int8
            && self.weights.attention_precision.on_matrix_units()
            && self.weights.device.supports_tensor_ops()
            && (0..self.layers).all(|i| {
                [
                    "self_attn.qkv_proj",
                    "self_attn.o_proj",
                    "mlp.gate_up_proj",
                    "mlp.down_proj",
                ]
                .iter()
                .all(|part| {
                    self.weights
                        .can_stack_rows(&format!("layers.{i}.{part}"), tokens)
                })
            })
    }

    /// Encode a prompt and retain its initial picture blocks when they fit.
    pub fn encode_picture_prefix(
        &self,
        prompt: &VisionPrompt,
        pictures: &[VisionEmbeddings],
    ) -> Result<(Tensor, Option<PicturePrefix>)> {
        let full = || Ok((self.encode_prompt(prompt, pictures, &[])?.context, None));
        let Some((&last, picture)) = prompt.picture_starts.last().zip(pictures.last()) else {
            return full();
        };
        let Some(rows) = last
            .checked_add(picture.tokens)
            .and_then(|n| n.checked_add(1))
        else {
            return full();
        };
        let Some(size) = Footprint::new(rows, self.hidden, self.layers, self.heads, self.kv_heads)
        else {
            return full();
        };
        if rows > prompt.ids.len()
            || prompt.positions.len() != prompt.ids.len()
            || !self.supports_prefix(prompt.ids.len())
            || !fits(size.total)?
        {
            return full();
        }
        let mut kept = PicturePrefix {
            size,
            encoder: self.identity,
            attention: self.weights.attention_precision,
            ids: prompt.ids[..rows].to_vec(),
            positions: prompt.positions[..rows].to_vec(),
            starts: prompt.picture_starts.clone(),
            deepstack: pictures
                .iter()
                .map(|p| p.deepstack.len())
                .max()
                .unwrap_or(0),
            layers: Vec::with_capacity(self.layers),
            states: Vec::new(),
        };
        let context = self
            .encode_pictures(prompt, pictures, &[], Pass::Keep(&mut kept))?
            .context;
        kept.states = context.data[..rows * self.hidden].to_vec();
        Ok((context, Some(kept)))
    }

    /// Encode only the new instruction. The prefix supplies the picture embeddings.
    /// Returns None when the new length requires a different projection path.
    pub fn continue_prompt(
        &self,
        prompt: &VisionPrompt,
        prefix: &PicturePrefix,
    ) -> Result<Option<Tensor>> {
        if !prefix.matches(self.identity, self.weights.attention_precision, prompt) {
            return Err(Error::new(
                "picture prefix does not match this prompt and encoder".into(),
            ));
        }
        if !self.supports_prefix(prompt.ids.len()) {
            return Ok(None);
        }
        let start = prefix.rows();
        let mut data = Vec::with_capacity(prompt.ids.len() * self.hidden);
        data.extend_from_slice(&prefix.states);
        if start < prompt.ids.len() {
            let text = self.encode_positions(
                &prompt.ids[start..],
                &prompt.positions[start..],
                &[],
                &[],
                Pass::Resume(prefix),
            )?;
            data.extend_from_slice(&text.context.data);
        }
        Ok(Some(Tensor::new(vec![prompt.ids.len(), self.hidden], data)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn storage_counts_partial_query_tiles_and_fp32_states() {
        let bytes = |rows| Footprint::new(rows, 5120, 50, 64, 8);
        for rows in [248, 256, 1031] {
            let size = bytes(rows).unwrap();
            let expected = rows * 4096 + (rows % 64) * 16384;
            assert_eq!(size.resume, expected + (rows % 64) * 32768);
            assert_eq!(size.total, expected * 50 + rows * 5120 * 4);
        }
        assert!(bytes(0).is_none());
        assert!(bytes(2048).is_none());
        assert!(bytes(usize::MAX).is_none());
        assert!(Footprint::new(1, 1, usize::MAX, 1, 1).is_none());
        assert!(Footprint::new(2, 1, 1, usize::MAX, 1).is_none());
    }

    #[test]
    fn only_the_instruction_can_change() {
        let attention = AttentionPrecision::Fp16;
        let saved = PicturePrefix {
            encoder: 3,
            attention,
            ids: vec![1, 2, 3],
            positions: vec![[0; 3], [1; 3], [2; 3]],
            starts: vec![1],
            deepstack: 0,
            layers: vec![],
            states: vec![],
            size: Footprint::new(3, 256, 1, 2, 1).unwrap(),
        };
        let mut prompt = VisionPrompt {
            ids: vec![1, 2, 3, 5],
            picture_starts: vec![1],
            modalities: vec![],
            positions: vec![[0; 3], [1; 3], [2; 3], [3; 3]],
        };
        let matches = |p: &VisionPrompt| saved.matches(3, attention, p);
        assert!(matches(&prompt));
        assert!(!saved.matches(2, attention, &prompt));
        assert!(!saved.matches(3, AttentionPrecision::Fp32, &prompt));
        prompt.ids[3] = 10;
        assert!(matches(&prompt));
        prompt.positions.pop();
        assert!(!matches(&prompt));
        prompt.ids.pop();
        assert!(matches(&prompt));
        prompt.picture_starts[0] += 1;
        assert!(!matches(&prompt));
        prompt.picture_starts[0] -= 1;
        prompt.positions[1][2] += 1;
        assert!(!matches(&prompt));
        prompt.positions[1][2] -= 1;
        prompt.ids[0] += 1;
        assert!(!matches(&prompt));
    }
}

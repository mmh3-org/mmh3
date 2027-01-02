//! DiT on Metal, with dense or block-sparse attention, including the shared keyframe and reference
//! token layouts.
use crate::{
    AttentionPrecision, Device, Error, Result,
    model::Weights,
    ops::{Array, AttentionInputs, PackedRows, QkvLayout, RowMap, attends_in_half},
    shard::ShardContext,
    sparse::SparsePass,
    streaming::{Pass, RankShare, Stream, fits},
    vae::dwd::DwdFeatures,
    veda::{VedaPass, VedaWeights},
};
use mmh3_core::{
    dit::{
        config::DitConfig,
        draft::TemporalDraft,
        inputs::{DitInputs, VideoPass},
        latent::{pack_audio, patchify_video, unpack_audio, unpatchify_video},
        layout::{PackedLayout, SegmentKind},
        sparse::{SparseAttention, SparseMethod, SparseSinks},
        timestep::StepTimesteps,
        veda::VedaPredictor,
        vsa::VsaPlan,
    },
    safetensors::{SafeTensors, TensorInfo},
    shard::{ExchangeError, Region, VelocityRows, regions as shard_regions},
    streaming::{Arrangement, Files, Unit, give_up_order},
    tensor::Tensor,
};
use std::cell::RefCell;
use std::ops::Range;
use std::time::Instant;

/// A transport's failure in this backend's terms, since a block reports one error type.
fn shard_error(error: ExchangeError) -> Error {
    Error::new(error.0)
}

fn joint_projection_rows(
    method: Option<SparseMethod>,
    rows: usize,
    seeds: usize,
    limit: usize,
) -> Option<usize> {
    // At larger sizes Veda still attends one seed at a time. On M5 Max the
    // extra live activations then cost memory without a consistent speed-up.
    let limit = match method {
        Some(SparseMethod::Veda { .. }) => limit.min(4096),
        _ => limit,
    };
    rows.checked_mul(seeds).filter(|&total| total <= limit)
}

/// The DiT's blocks, the refiner's first and then the main ones, are its units, which a Mac without
/// the room for all of them reads on the way. The refiner's go first, since they run only for a new
/// prompt.
pub struct MetalDit {
    weights: Weights,
    config: DitConfig,
    time_table: Tensor,
    inv_freq: Vec<f32>,
    /// The blocks read on the way, when some are.
    stream: Option<RefCell<Stream>>,
    /// Veda's predictor, which `--attention veda` needs.
    veda: Option<VedaWeights>,
    /// The sigmas a run samples on, which decide the output heads of a DiT with one per step.
    sample_sigmas: Vec<f32>,
}

#[derive(Clone, Copy)]
enum BlockAttention<'a> {
    Windows(usize),
    Pass(&'a SparsePass),
    /// Veda, with the block's index.
    Veda(&'a VedaPass<'a>, usize),
}

/// Refined prompt states retained on the GPU for an entire sampling run.
/// Borrowing the model prevents changing adapters while these states are in use.
pub struct PreparedText<'a> {
    model: &'a MetalDit,
    source: &'a Tensor,
    text: Array,
}

impl PreparedText<'_> {
    /// Sampling path: block captures are optional; text states are not read back.
    pub fn forward(
        &self,
        inputs: &DitInputs,
        capture: &[usize],
        sparse: Option<&mmh3_core::dit::sparse::SparseAttention>,
    ) -> Result<DitOutput> {
        self.check_context(inputs)?;
        let (output, _) = self.model.forward_inner(
            inputs,
            capture,
            sparse,
            &self.text,
            None,
            VideoPass::Velocity,
        )?;
        Ok(output)
    }

    pub fn forward_temporal_draft(
        &self,
        inputs: &DitInputs,
        sparse: Option<&mmh3_core::dit::sparse::SparseAttention>,
        draft: TemporalDraft,
    ) -> Result<DitOutput> {
        self.check_context(inputs)?;
        let (output, _) = self.model.forward_inner(
            inputs,
            &[],
            sparse,
            &self.text,
            None,
            VideoPass::TemporalDraft(draft),
        )?;
        Ok(output)
    }

    /// The final pi-H3 step returns the audio velocity and the refiner's video features.
    pub fn forward_dwd(
        &self,
        inputs: &DitInputs,
        sparse: Option<&mmh3_core::dit::sparse::SparseAttention>,
    ) -> Result<(DitOutput, DwdFeatures)> {
        self.check_context(inputs)?;
        let (output, features) =
            self.model
                .forward_inner(inputs, &[], sparse, &self.text, None, VideoPass::Dwd)?;
        Ok((output, features.expect("a DWD step returns video features")))
    }

    /// Runs one sampling step for independent seeds of the same text, shape and schedule.
    /// Packed projections share rows across seeds. Each seed retains its own attention and routes.
    pub fn forward_batch(
        &self,
        batch: &[DitInputs],
        sparse: Option<&mmh3_core::dit::sparse::SparseAttention>,
        dwd: bool,
    ) -> Result<Vec<(DitOutput, Option<DwdFeatures>)>> {
        let pass = if dwd {
            VideoPass::Dwd
        } else {
            VideoPass::Velocity
        };
        self.forward_batch_pass(batch, sparse, pass)
    }

    /// Uses the same time coordinates for every seed, including a reduced timeline.
    pub fn forward_batch_pass(
        &self,
        batch: &[DitInputs],
        sparse: Option<&mmh3_core::dit::sparse::SparseAttention>,
        pass: VideoPass,
    ) -> Result<Vec<(DitOutput, Option<DwdFeatures>)>> {
        let first = batch
            .first()
            .ok_or_else(|| Error::new("empty DiT batch".into()))?;
        for item in batch {
            self.check_context(item)?;
            if item.video.shape != first.video.shape
                || item.audio.shape != first.audio.shape
                || item.sigma != first.sigma
                || item.shift_video != first.shift_video
                || item.shift_audio != first.shift_audio
                || item.context_modalities != first.context_modalities
                || !item.keyframes.is_empty()
                || !item.references.is_empty()
            {
                return Err(Error::new(
                    "a DiT batch needs the same shape and schedule and no references".into(),
                ));
            }
        }
        self.model
            .forward_steps(batch, &[], sparse, &self.text, None, pass)
    }

    /// Return the rank's packed projections for the leader to assemble.
    pub fn forward_shard(
        &self,
        inputs: &DitInputs,
        sparse: Option<&mmh3_core::dit::sparse::SparseAttention>,
        context: &mut ShardContext,
    ) -> Result<VelocityRows> {
        self.check_context(inputs)?;
        let (out, _) = self.model.forward_inner(
            inputs,
            &[],
            sparse,
            &self.text,
            Some(context),
            VideoPass::Velocity,
        )?;
        Ok(VelocityRows {
            rows: context.shard.own_tokens(),
            video: out.video,
            audio: out.audio,
        })
    }

    fn check_context(&self, inputs: &DitInputs) -> Result<()> {
        if inputs.context != *self.source {
            return Err(Error::new(
                "prepared text does not match the context".into(),
            ));
        }
        Ok(())
    }
}

pub struct DitOutput {
    pub text_states: Vec<f32>,
    pub blocks: Vec<(usize, Vec<f32>)>,
    pub video: Vec<f32>,
    pub audio: Vec<f32>,
    /// The mean fraction of key blocks Sol-Attn routed exactly, or of the video tile pairs Veda
    /// kept, over the blocks, when either ran.
    pub routed_fraction: Option<f64>,
}

impl MetalDit {
    fn check_room(file: &SafeTensors, prefix: &str) -> Result<()> {
        let bytes = file
            .tensors()
            .iter()
            .filter(|info| info.name.starts_with(prefix))
            .map(|info| info.byte_count())
            .sum();
        if !fits(bytes)? {
            return Err(Error::out_of_memory(format!(
                "the DiT's {bytes} bytes do not fit in the GPU's share of memory"
            )));
        }
        Ok(())
    }

    /// Loads the whole DiT, or fails as out of memory when it does not fit in the GPU's share,
    /// which Metal would fill past by paging rather than refuse.
    pub fn load(file: &SafeTensors, prefix: &str) -> Result<Self> {
        Self::check_room(file, prefix)?;
        let config = DitConfig::of(file, prefix)?;
        Self::from_weights(Weights::load(file, prefix)?, config, None)
    }

    /// Checks room for the whole checkpoint so a worker can evict idle models first.
    /// Reads blocks as in `load_fitting`, once patches have selected their tensors.
    pub fn load_resident(file: &SafeTensors, prefix: &str) -> Result<Self> {
        Self::check_room(file, prefix)?;
        Self::load_fitting(file, prefix)
    }

    /// Reads blocks as the first step runs, keeping those that fit beside its working memory.
    /// Keep the checkpoint and patches available for later reads. Use `load` to read up front.
    pub fn load_fitting(file: &SafeTensors, prefix: &str) -> Result<Self> {
        let config = DitConfig::of(file, prefix)?;
        let mut files = Files::default();
        let mut units: Vec<Unit> = (0..config.refiner_layers)
            .map(|layer| crate::streaming::unit(&format!("token_refiner.blocks.{layer}")))
            .chain(
                (0..config.layers).map(|layer| crate::streaming::unit(&format!("blocks.{layer}"))),
            )
            .collect();
        for info in file.tensors() {
            let Some(name) = info.name.strip_prefix(prefix) else {
                continue;
            };
            if name.ends_with(".comfy_quant") || name.ends_with(".comfy_attention.config") {
                continue;
            }
            if let Some(unit) = Self::unit_index(&config, name) {
                units[unit].insert(
                    name,
                    info.dtype,
                    info.shape.clone(),
                    vec![files.piece(file, info)],
                    Arrangement::Contiguous,
                );
            }
        }
        let weights = Weights::load_leaving(
            file,
            prefix,
            |_| true,
            |name| Self::unit_index(&config, name).is_some(),
        )?;
        let refiner = config.refiner_layers;
        let give_up = (0..refiner)
            .chain(
                give_up_order(config.layers)
                    .into_iter()
                    .map(|layer| refiner + layer),
            )
            .collect();
        let stream = Stream::new("DiT blocks", files, units, give_up);
        Self::from_weights(weights, config, Some(stream))
    }

    /// Keeps all main blocks resident, rounding groups of 32 ConvRot weights to four bits.
    pub fn load_int4(file: &SafeTensors, prefix: &str) -> Result<Self> {
        let config = DitConfig::of(file, prefix)?;
        Self::from_weights(Weights::load_int4(file, prefix)?, config, None)
    }

    fn from_weights(
        mut weights: Weights,
        config: DitConfig,
        stream: Option<Stream>,
    ) -> Result<Self> {
        Self::split_output_heads(&config, &mut weights)?;
        let time_table = weights.host("adaln_t_table")?;
        let inv_freq = weights.host("rope.inv_freq")?.data;
        Ok(Self {
            weights,
            config,
            time_table,
            inv_freq,
            stream: stream.map(RefCell::new),
            veda: None,
            sample_sigmas: Vec::new(),
        })
    }

    /// Splits a `final_layer.video_out` that stacks one head per sampling step into
    /// `final_layer.video_out.{head}`, the layer a step at that head's sigma projects through, in
    /// FP32. The stack is ComfyUI's PDD head bank: the first head whole and every later one as its
    /// offset from the first.
    fn split_output_heads(config: &DitConfig, weights: &mut Weights) -> Result<()> {
        let heads = config.step_sigmas.len();
        if heads < 2 {
            return Ok(());
        }
        for suffix in ["weight", "bias"] {
            let name = format!("final_layer.video_out.{suffix}");
            if !weights.contains(&name) {
                continue;
            }
            let stacked = weights.host(&name)?;
            weights.remove(&name);
            let each = stacked.data.len() / heads;
            let mut shape = stacked.shape.clone();
            shape[0] /= heads;
            let first = &stacked.data[..each];
            for head in 0..heads {
                let rows = &stacked.data[head * each..(head + 1) * each];
                let values: Vec<f32> = match head {
                    0 => rows.to_vec(),
                    _ => rows
                        .iter()
                        .zip(first)
                        .map(|(offset, base)| base + offset)
                        .collect(),
                };
                weights.insert_f32(
                    &format!("final_layer.video_out.{head}.{suffix}"),
                    shape.clone(),
                    &values,
                )?;
            }
        }
        Ok(())
    }

    /// Refuses a patch's `final_layer.video_out` that is not a whole bank of output heads when the
    /// DiT has one. The bank is split once it is read, so `replace` finds no tensor to compare.
    fn check_output_heads(&self, name: &str, info: &TensorInfo) -> Result<()> {
        let heads = self.config.step_sigmas.len();
        let Some(suffix @ ("weight" | "bias")) = name.strip_prefix("final_layer.video_out.") else {
            return Ok(());
        };
        if heads < 2 {
            return Ok(());
        }
        let mut shape = self
            .weights
            .shape(&format!("final_layer.video_out.0.{suffix}"))?;
        shape[0] *= heads;
        if info.shape != shape {
            return Err(Error::new(format!(
                "{name} in the patch is not a bank of {heads} output heads"
            )));
        }
        Ok(())
    }

    /// Takes the sigmas a run samples on, ending at 0. A DiT with an output head per step blends
    /// the heads each step spans, as `DitConfig::step_heads` says.
    pub fn set_sample_sigmas(&mut self, sigmas: &[f32]) {
        self.sample_sigmas = sigmas.to_vec();
    }

    /// The video output layers of a step at `sigma`, each with its weight.
    fn video_outputs(&self, sigma: f32) -> Vec<(String, f32)> {
        match self.config.step_sigmas.is_empty() {
            true => vec![("final_layer.video_out".to_owned(), 1.0)],
            false => self
                .config
                .step_heads(&self.sample_sigmas, sigma)
                .into_iter()
                .map(|(head, weight)| (format!("final_layer.video_out.{head}"), weight))
                .collect(),
        }
    }

    /// Takes Veda's predictor, which picks the tiles of `--attention veda`.
    pub fn set_veda_predictor(&mut self, predictor: &VedaPredictor) -> Result<()> {
        self.check_veda(predictor)?;
        self.veda = Some(VedaWeights::new(self.device(), predictor)?);
        Ok(())
    }

    /// Reads the FP8 weights directly into Metal storage and returns the trained keep ratio.
    /// The file is reopened for direct reads and must stay at the same path and version until
    /// loading finishes. A failed load leaves the current predictor in place.
    pub fn load_veda_predictor(&mut self, file: &SafeTensors) -> Result<f64> {
        let mut files = Files::default();
        file.check_open_version()
            .map_err(|error| error.to_string())?;
        let predictor = VedaPredictor::read_with(file, |info| files.piece(file, info))
            .map_err(|error| format!("{}: {error}", file.path().display()))?;
        self.check_veda(&predictor)?;
        let weights = VedaWeights::read(self.device(), &files, &predictor)?;
        file.check_open_version()
            .map_err(|error| error.to_string())?;
        self.veda = Some(weights);
        Ok(predictor.keep_ratio)
    }

    fn check_veda<W>(&self, predictor: &VedaPredictor<W>) -> Result<()> {
        let c = &self.config;
        if predictor.layers != c.layers
            || predictor.heads != c.heads
            || predictor.head_dim != c.head_dim
        {
            return Err(Error::new(format!(
                "the Veda predictor scores {} blocks of {} heads of {}, and the DiT has {} of {} of {}",
                predictor.layers,
                predictor.heads,
                predictor.head_dim,
                c.layers,
                c.heads,
                c.head_dim
            )));
        }
        Ok(())
    }

    /// The unit a tensor belongs to.
    fn unit_index(config: &DitConfig, name: &str) -> Option<usize> {
        let block = |rest: &str| rest.split_once('.')?.0.parse::<usize>().ok();
        if let Some(rest) = name.strip_prefix("token_refiner.blocks.") {
            block(rest).filter(|&layer| layer < config.refiner_layers)
        } else if let Some(rest) = name.strip_prefix("blocks.") {
            block(rest)
                .filter(|&layer| layer < config.layers)
                .map(|layer| config.refiner_layers + layer)
        } else {
            None
        }
    }

    /// Memory a call over `tokens` rows computes in: FP32 rows of the residual, the attention and
    /// the MLP, several of each alive at once, and the FP16 copies of the query, key and value
    /// that attention on the matrix units reads.
    fn work_bytes(&self, tokens: usize) -> usize {
        let c = &self.config;
        tokens * (c.hidden * 32 + c.inner() * 30 + c.ffn * 16)
    }

    fn max_projection_rows(&self) -> usize {
        let c = &self.config;
        i32::MAX as usize / (2 * c.ffn).max(3 * c.inner()).max(c.hidden)
    }

    /// Estimate how many copies of a layout fit together, allowing the model to stream.
    pub fn batch_capacity(&self, layout: &PackedLayout) -> Result<usize> {
        let rows = (crate::free_bytes()? / self.work_bytes(1)).min(self.max_projection_rows());
        Ok((rows / layout.len().max(1)).max(1))
    }

    /// Select the precision of attention over the DiT's heads.
    pub fn set_attention_precision(&mut self, precision: crate::AttentionPrecision) -> Result<()> {
        self.weights.set_attention_precision(precision)
    }

    /// Select computation for INT8 ConvRot layers before preparing the prompt.
    pub fn set_linear_precision(&mut self, precision: crate::LinearPrecision) -> Result<()> {
        if matches!(
            precision,
            crate::LinearPrecision::Fp16 | crate::LinearPrecision::Int8
        ) && !self.device().supports_tensor_ops()
        {
            return Err(crate::Error::new(
                "low-precision Metal products require macOS 26 and Apple silicon".into(),
            ));
        }

        self.weights.linear_precision = precision;
        Ok(())
    }

    pub fn config(&self) -> &DitConfig {
        &self.config
    }

    pub fn device(&self) -> &Device {
        &self.weights.device
    }

    pub fn has_vsa_gates(&self) -> bool {
        self.weights
            .contains("blocks.0.attn.to_gate_compress.weight")
    }

    /// Adds the LoRA layers of `file` as adapters. Its other tensors replace the checkpoint's of
    /// the same name, or add new ones, as they are, whatever the strength: that is a patch, such as
    /// FastH3's, which brings the VSA gates. Returns the number of layers with an adapter and of
    /// tensors replaced or added.
    pub fn add_lora(&mut self, file: &SafeTensors, strength: f32) -> Result<usize> {
        const PREFIX: &str = "diffusion_model.";
        if let Some(stream) = &mut self.stream {
            stream.get_mut().before_adapter(&self.weights);
        }
        let mut replaced = 0;
        for info in file.tensors() {
            // A DWD adapter shares a checkpoint with its pixel refiner, loaded after sampling.
            if info.name.starts_with(mmh3_core::dwd::PREFIX) {
                continue;
            }
            let Some(name) = info.name.strip_prefix(PREFIX) else {
                return Err(Error::new(format!("unsupported LoRA tensor {}", info.name)));
            };
            if [".lora_A.weight", ".lora_B.weight", ".alpha"]
                .iter()
                .any(|suffix| name.ends_with(suffix))
            {
                continue;
            }
            self.check_output_heads(name, info)?;
            match (&mut self.stream, Self::unit_index(&self.config, name)) {
                (Some(stream), Some(unit)) => {
                    self.weights.replace_absent(name, info)?;
                    stream.get_mut().insert(unit, name, file, info);
                }
                _ => self.weights.replace(name, file, info)?,
            }
            replaced += 1;
        }
        if replaced > 0 {
            self.time_table = self.weights.host("adaln_t_table")?;
            Self::split_output_heads(&self.config, &mut self.weights)?;
        }
        let added = self.weights.add_lora(file, strength)? + replaced;
        if added == 0 {
            return Err(Error::new("no LoRA layers or tensors found".into()));
        }
        Ok(added)
    }

    fn output_prefix(&self, layout: &PackedLayout, layer: usize) -> usize {
        let audio = layout.segment(SegmentKind::Audio);
        let video = layout.segment(SegmentKind::Video);
        let first = if audio.is_empty() {
            video.start
        } else {
            audio.start.min(video.start)
        };
        let skip = PackedRows::discardable(first, layout.len());
        if skip > 0
            && ["attn.out_proj", "mlp.fc1", "mlp.fc2"]
                .into_iter()
                .all(|part| {
                    self.weights
                        .can_stack_rows(&format!("blocks.{layer}.{part}"), layout.len())
                })
        {
            skip
        } else {
            0
        }
    }

    fn prepare_attention(
        &self,
        project: impl FnOnce(&str) -> Result<Array>,
        prepacked: Option<(&PackedRows, Option<&Array>)>,
        prefix: &str,
        angles: Option<&Array>,
        heads: usize,
    ) -> Result<AttentionInputs> {
        let c = &self.config;
        let norm = |name: &str| -> Result<Array> {
            let name = format!("{prefix}.attn.{name}_norm");
            if self.weights.contains(&format!("{name}.bias")) {
                return Err(Error::new(format!("{name}: expected an RMS norm")));
            }
            self.weights.vector(&format!("{name}.weight"))
        };
        let (q_norm, k_norm) = (norm("q")?, norm("k")?);
        let half = attends_in_half(self.device(), self.weights.attention_precision, c.head_dim);
        let int8 = half
            && self.weights.attention_precision == AttentionPrecision::Int8
            && c.head_dim == 128;
        let qkv_name = format!("{prefix}.attn.qkv_proj");
        if let (Some((packed, normed)), true, false, 128) = (prepacked, half, int8, c.head_dim)
            && let Some(inputs) = self.weights.qkv_prepacked(
                packed,
                normed,
                &qkv_name,
                QkvLayout::Planar128(heads),
                (&q_norm, &k_norm),
                c.norm_eps,
                angles,
            )?
        {
            return Ok(inputs);
        }
        project(&qkv_name)?.attention_inputs(
            heads,
            (&q_norm, &k_norm),
            c.norm_eps,
            angles,
            half,
            false,
            int8,
        )
    }

    /// A block's attention, block-sparse with `sparse`. `project` is a layer of the block's own
    /// applied to the block's input, which is either rows as they are or rows already packed for
    /// its products.
    fn attention(
        &self,
        project: &dyn Fn(&str) -> Result<Array>,
        prepacked: Option<(&PackedRows, Option<&Array>)>,
        prefix: &str,
        angles: Option<&Array>,
        attention: Option<BlockAttention>,
        skip: usize,
    ) -> Result<Array> {
        let inputs =
            self.prepare_attention(project, prepacked, prefix, angles, self.config.heads)?;
        let attended = match attention {
            Some(BlockAttention::Pass(sparse)) => {
                self.attend_sparse(sparse, &inputs, prefix, project)?
            }
            Some(BlockAttention::Veda(veda, layer)) => veda.attend(&inputs, layer)?,
            Some(BlockAttention::Windows(count)) => inputs.attend_separately(count)?,
            None => inputs.attend()?,
        };
        let attended = if skip == 0 {
            attended
        } else {
            attended.slice(skip, attended.rows - skip, 0, attended.cols)?
        };
        self.weights
            .linear(&attended, &format!("{prefix}.attn.out_proj"))
    }

    fn attend_sparse(
        &self,
        pass: &SparsePass,
        inputs: &AttentionInputs,
        prefix: &str,
        project: impl FnOnce(&str) -> Result<Array>,
    ) -> Result<Array> {
        let gate = format!("{prefix}.attn.to_gate_compress");
        let gate = (pass.is_vsa() && self.weights.contains(&format!("{gate}.weight")))
            .then(|| project(&gate))
            .transpose()?;
        pass.attend(inputs, gate.as_ref())
    }

    fn projection_rows(&self, heads: Range<usize>) -> Result<[Range<usize>; 3]> {
        let c = &self.config;
        if heads.is_empty() || heads.end > c.heads {
            return Err(Error::new("invalid attention head range".into()));
        }
        // Q, K and V are stacked, so each rank needs the same span in three runs.
        Ok(std::array::from_fn(|tensor| {
            let offset = tensor * c.inner();
            offset + heads.start * c.head_dim..offset + heads.end * c.head_dim
        }))
    }

    fn partial_rows(&self, heads: Range<usize>) -> Result<Option<[Range<usize>; 3]>> {
        let full = heads == (0..self.config.heads);
        let rows = self.projection_rows(heads)?;
        Ok((!full).then_some(rows))
    }

    fn select_heads(&self, stream: &mut Stream, rows: Option<[Range<usize>; 3]>) -> Result<()> {
        let c = &self.config;
        stream.select_rows(&self.weights, c.refiner_layers, rows, |t| {
            (t.name.ends_with(".attn.qkv_proj.weight")
                || t.name.ends_with(".attn.qkv_proj.weight_scale")
                || t.name.ends_with(".attn.qkv_proj.bias"))
                && t.shape.first() == Some(&(3 * c.inner()))
        })
    }

    /// This rank's heads of a block's attention inputs, projected from the rotated INT8 rows the
    /// exchange delivered rather than from the FP32 a whole block would have had. The rows are
    /// every token's: a rank attends its own heads over the whole sequence, which is what the
    /// exchange is for.
    pub fn project_exchanged_inputs(
        &self,
        prefix: &str,
        input: &crate::shard::Memory,
        scales: &Array,
        tokens: usize,
        own_heads: Range<usize>,
    ) -> Result<Array> {
        let keep = self.projection_rows(own_heads)?;
        self.weights.linear_quantized(
            input.buffer(),
            scales,
            tokens,
            &format!("{prefix}.attn.qkv_proj"),
            &keep,
        )
    }

    /// One rank's share of a block's attention.
    ///
    /// A rank carries its own run of the sequence through everything else in a block, but a query
    /// has to see every key. So the rows are exchanged as the INT8 layers consume them, this rank
    /// projects the whole sequence for its own heads alone, attends them, and the shares come back
    /// to the rows it carries. `normalized` is this rank's rows, as the block's first
    /// normalization leaves them.
    pub fn sharded_attention(
        &self,
        normalized: &Array,
        prefix: &str,
        angles: Option<&Array>,
        context: &mut ShardContext,
    ) -> Result<Array> {
        self.attend_rank(normalized, prefix, angles, context, None)
    }

    fn attend_rank(
        &self,
        normalized: &Array,
        prefix: &str,
        angles: Option<&Array>,
        context: &mut ShardContext,
        sparse: Option<&SparsePass>,
    ) -> Result<Array> {
        let c = &self.config;
        let shard = context.shard.clone();
        let tokens: usize = shard.tokens.iter().map(|rows| rows.len()).sum();
        let (rows, own) = (shard.own_tokens(), shard.own_heads());
        let own_inner = own.len() * c.head_dim;
        if normalized.shape() != [rows.len(), c.hidden] {
            return Err(Error::new(format!(
                "this rank carries {:?}, not [{}, {}]",
                normalized.shape(),
                rows.len(),
                c.hidden
            )));
        }

        // NOTE: every region a peer writes into has to exist before the barrier that carries the
        // write, since a transport has nowhere to put what arrives for a region that was never
        // made. That is why a rank makes them all up front rather than as it reaches them.
        for (region, bytes) in shard_regions(&shard, tokens, c.hidden, false) {
            // QKV and the optional VSA gate are projected locally from the same exchanged
            // rows. No peer ever writes to their regions.
            if !matches!(region, Region::Inputs | Region::Gate) {
                context
                    .exchange
                    .region(region, bytes)
                    .map_err(shard_error)?;
            }
        }

        // This rank's rows go where its peers can read them, quantized as the projections take
        // them, which is an eighth of the bytes the projections would produce.
        let started = Instant::now();
        let input = context
            .exchange
            .region(Region::Normalized, tokens * c.hidden)
            .map_err(shard_error)?;
        let scales = context
            .exchange
            .region(Region::Scales, tokens * 4)
            .map_err(shard_error)?;
        let mine = input.write_quantized(rows.start * c.hidden, normalized)?;
        scales.write_f32(rows.start * 4, &mine)?;
        context
            .exchange
            .publish(
                Region::Normalized,
                rows.start * c.hidden,
                rows.len() * c.hidden,
            )
            .map_err(shard_error)?;
        context
            .exchange
            .publish(Region::Scales, rows.start * 4, rows.len() * 4)
            .map_err(shard_error)?;
        // NOTE: this backend queues its work and answers before the device has done it, so a span
        // measured without waiting is charged to whichever later call happens to read a buffer
        // back. The waits below are what make the four numbers mean what they say. They add no
        // work, since every one of them is a wait the step would take anyway.
        self.weights.device.synchronize()?;
        context.timing.gather += started.elapsed();

        self.exchange_rows(context, &rows)?;

        // Every token, this rank's heads. The projection runs over the whole sequence because the
        // attention that follows does.
        let started = Instant::now();
        let scales = scales.read_f32(0, tokens, 1)?;
        let qkv = self.project_exchanged_inputs(prefix, &input, &scales, tokens, own.clone())?;
        let attended = if let Some(pass) = sparse {
            let inputs = self.prepare_attention(|_| Ok(qkv), None, prefix, angles, own.len())?;
            self.attend_sparse(pass, &inputs, prefix, |gate| {
                // Gate columns have the same head order as Q, without the K and V runs.
                let columns = self.projection_rows(own.clone())?;
                self.weights
                    .linear_quantized(input.buffer(), &scales, tokens, gate, &columns[..1])
            })?
        } else {
            let part = |offset: usize, name: &str| -> Result<Array> {
                let x = qkv
                    .slice(0, tokens, offset, own_inner)?
                    .reshape(tokens * own.len(), c.head_dim)?;
                let x = self
                    .weights
                    .norm(&x, &format!("{prefix}.attn.{name}_norm"), c.norm_eps)?
                    .reshape(tokens, own_inner)?;
                match angles {
                    Some(angles) => x.rope(own.len(), angles),
                    None => Ok(x),
                }
            };
            let (q, k) = (part(0, "q")?, part(own_inner, "k")?);
            let v = qkv.slice(0, tokens, 2 * own_inner, own_inner)?;
            q.attention_at(
                &k,
                &v,
                own.len(),
                own.len(),
                false,
                self.weights.attention_precision,
            )?
        };
        self.weights.device.synchronize()?;
        context.timing.attend += started.elapsed();

        // Back to "my tokens, every head". A rank's own share is scattered straight into place and
        // the peers' shares land beside it.
        let whole = Array::zeros(&self.weights.device, rows.len(), c.inner())?;
        self.exchange_attended(context, &rows, &attended, &whole)?;
        self.weights
            .linear(&whole, &format!("{prefix}.attn.out_proj"))
    }

    /// Pushes this rank's rows of a block's input to every peer and waits for theirs.
    fn exchange_rows(
        &self,
        context: &mut ShardContext,
        rows: &std::ops::Range<usize>,
    ) -> Result<()> {
        let hidden = self.config.hidden;
        let shard = context.shard.clone();
        let started = Instant::now();
        for peer in 0..shard.ranks() {
            if peer == shard.rank {
                continue;
            }
            for (region, width) in [(Region::Normalized, hidden), (Region::Scales, 4)] {
                context
                    .exchange
                    .write(
                        peer,
                        region,
                        rows.start * width,
                        region,
                        rows.start * width,
                        rows.len() * width,
                    )
                    .map_err(shard_error)?;
            }
        }
        context.timing.read += started.elapsed();

        let started = Instant::now();
        context.exchange.barrier().map_err(shard_error)?;
        context.timing.barrier += started.elapsed();

        let started = Instant::now();
        for peer in 0..shard.ranks() {
            if peer == shard.rank {
                continue;
            }
            let taken = shard.tokens[peer].clone();
            for (region, width) in [(Region::Normalized, hidden), (Region::Scales, 4)] {
                context
                    .exchange
                    .receive(region, taken.start * width, taken.len() * width)
                    .map_err(shard_error)?;
            }
        }
        self.weights.device.synchronize()?;
        context.timing.read += started.elapsed();

        // Nothing may be overwritten until every rank has read it.
        let started = Instant::now();
        context.exchange.barrier().map_err(shard_error)?;
        context.timing.barrier += started.elapsed();
        Ok(())
    }

    /// Turns "every token, my heads" back into "my tokens, every head".
    fn exchange_attended(
        &self,
        context: &mut ShardContext,
        rows: &std::ops::Range<usize>,
        attended: &Array,
        whole: &Array,
    ) -> Result<()> {
        let c = &self.config;
        let shard = context.shard.clone();
        let tokens: usize = shard.tokens.iter().map(|taken| taken.len()).sum();
        let own = shard.own_heads();
        let own_inner = own.len() * c.head_dim;

        let started = Instant::now();
        let mine = context
            .exchange
            .region(Region::Attended, tokens * own_inner * 2)
            .map_err(shard_error)?;
        mine.write_bf16(0, attended)?;
        self.weights.device.synchronize()?;
        context.timing.gather += started.elapsed();

        let started = Instant::now();
        for peer in 0..shard.ranks() {
            if peer == shard.rank {
                continue;
            }
            let taken = shard.tokens[peer].clone();
            context
                .exchange
                .publish(
                    Region::Attended,
                    taken.start * own_inner * 2,
                    taken.len() * own_inner * 2,
                )
                .map_err(shard_error)?;
            context
                .exchange
                .write(
                    peer,
                    Region::Attended,
                    taken.start * own_inner * 2,
                    Region::Received(shard.rank),
                    0,
                    taken.len() * own_inner * 2,
                )
                .map_err(shard_error)?;
        }
        context.timing.read += started.elapsed();

        let started = Instant::now();
        context.exchange.barrier().map_err(shard_error)?;
        context.timing.barrier += started.elapsed();

        let started = Instant::now();
        for peer in 0..shard.ranks() {
            let span = shard.heads[peer].clone();
            let inner = span.len() * c.head_dim;
            let part = if peer == shard.rank {
                // NOTE: this rank's own rows never cross a wire, so they are taken from the array
                // as they are. Reading them back out of the region would put them through the
                // bf16 the exchange carries for nothing, and on a backend whose blocks run in
                // FP32 that rounding compounds: one block loses about 1%, fifty lose most of the
                // answer. Only what a peer sends is worth that.
                attended.slice(rows.start, rows.len(), 0, own_inner)?
            } else {
                let from = context
                    .exchange
                    .region(Region::Received(peer), rows.len() * inner * 2)
                    .map_err(shard_error)?;
                context
                    .exchange
                    .receive(Region::Received(peer), 0, rows.len() * inner * 2)
                    .map_err(shard_error)?;
                from.read_bf16(0, rows.len(), inner)?
            };
            crate::shard::unpack(&part, whole, c.heads, span, c.head_dim)?;
        }
        self.weights.device.synchronize()?;
        context.timing.gather += started.elapsed();

        let started = Instant::now();
        context.exchange.barrier().map_err(shard_error)?;
        context.timing.barrier += started.elapsed();
        Ok(())
    }

    fn mlp(&self, x: &Array, prefix: &str) -> Result<Array> {
        self.weights.linear_gated(
            &self.weights.linear(x, &format!("{prefix}.mlp.fc1"))?,
            &format!("{prefix}.mlp.fc2"),
        )
    }

    /// Check every step the leader may ask for before committing to the exchange.
    pub fn check_shared_session(
        &self,
        sparse: Option<&SparseAttention>,
        steps: usize,
        layout: &PackedLayout,
    ) -> Result<()> {
        if steps == 0 {
            return Err(Error::new(
                "a shared session needs at least one step".into(),
            ));
        }
        let tokens = layout.len();
        let method = match sparse {
            Some(settings) => {
                if !(0.0..=1.0).contains(&settings.start_fraction) {
                    return Err(Error::new("invalid sparse start fraction".into()));
                }
                match settings.method {
                    SparseMethod::Sol { tau } if !tau.is_finite() => {
                        return Err(Error::new("invalid Sol threshold".into()));
                    }
                    SparseMethod::Vsa { sparsity } if !(0.0..=1.0).contains(&sparsity) => {
                        return Err(Error::new("invalid VSA sparsity".into()));
                    }
                    SparseMethod::Veda { .. } => Some(settings.method),
                    // The last step is sparse whenever any earlier step is sparse.
                    _ if tokens < settings.min_tokens
                        || !settings.applies_to_step(steps - 1, steps) =>
                    {
                        None
                    }
                    _ => Some(settings.method),
                }
            }
            None => None,
        };
        if matches!(method, Some(SparseMethod::Vsa { .. })) {
            // Partially filled cubes and prefix segments can take more tiles than a flat sequence.
            SparsePass::check_tiles(VsaPlan::for_layout(layout).tile_starts.len())?;
        }
        self.check_shared_attention(method, tokens)
    }

    fn check_shared_attention(&self, method: Option<SparseMethod>, tokens: usize) -> Result<()> {
        // Exchange regions are sized by the protocol, not by the checkpoint.
        if self.config.head_dim != mmh3_core::shard::HEAD_DIM {
            return Err(Error::new(
                "multiple Metal ranks require 128-wide attention heads".into(),
            ));
        }
        match method {
            None | Some(SparseMethod::Vsa { .. }) => {}
            Some(SparseMethod::Sol { .. }) => {
                SparsePass::check_sol_tokens(tokens)?;
            }
            Some(SparseMethod::Veda { .. }) => {
                return Err(Error::new(
                    "multiple Metal ranks do not support Veda".into(),
                ));
            }
        }
        let c = &self.config;
        for layer in 0..c.layers {
            self.weights.check_rank_projection(
                &format!("blocks.{layer}.attn.qkv_proj"),
                c.hidden,
                3 * c.inner(),
            )?;
            if matches!(method, Some(SparseMethod::Vsa { .. })) {
                let gate = format!("blocks.{layer}.attn.to_gate_compress");
                if self.weights.contains(&format!("{gate}.weight")) {
                    self.weights
                        .check_rank_projection(&gate, c.hidden, c.inner())?;
                }
            }
        }
        Ok(())
    }

    /// Plans the patched model with the session's working memory and reads it
    /// before accepting the first step when all blocks fit.
    pub fn prepare_worker(&self, tokens: usize, release: &mut dyn FnMut() -> bool) -> Result<()> {
        self.prepare_rank(tokens, 0..self.config.heads, release)
    }

    /// Prepares a worker for its assigned attention heads. A later session may
    /// assign a different range without changing the checkpoint or adapters.
    pub fn prepare_rank(
        &self,
        tokens: usize,
        heads: Range<usize>,
        release: &mut dyn FnMut() -> bool,
    ) -> Result<()> {
        self.prepare_shared_rank(tokens, heads, 1, release)
    }

    /// Shares this process's working set among the ranks that will run the step together.
    pub fn prepare_shared_rank(
        &self,
        tokens: usize,
        heads: Range<usize>,
        local_ranks: usize,
        release: &mut dyn FnMut() -> bool,
    ) -> Result<()> {
        let rows = self.partial_rows(heads)?;
        if let Some(stream) = &self.stream {
            let mut stream = stream.borrow_mut();
            self.select_heads(&mut stream, rows)?;
            let rank = (local_ranks > 1).then(|| RankShare {
                slots: local_ranks,
                fixed: self.weights.fixed_bytes()
                    + self.veda.as_ref().map_or(0, VedaWeights::allocated_bytes),
            });
            stream.prepare_worker(&self.weights, self.work_bytes(tokens), rank, release)?;
        }
        Ok(())
    }

    pub fn prepare_text<'a>(&'a self, context: &'a Tensor) -> Result<PreparedText<'a>> {
        let c = &self.config;
        let w = &self.weights;
        if context.shape.len() != 2 || context.shape[0] == 0 || context.shape[1] != c.text_dim {
            return Err(Error::new("context does not match the model".into()));
        }

        let uploaded = Array::from_f32(&w.device, context.shape[0], c.text_dim, &context.data)?;
        let mut text = w.linear(&uploaded, "condition_proj")?;
        let mut stream = self.stream.as_ref().map(RefCell::borrow_mut);
        let mut pass = stream
            .as_mut()
            .map(|stream| stream.pass(w, 0..c.refiner_layers))
            .transpose()?;
        for layer in 0..c.refiner_layers {
            let p = format!("token_refiner.blocks.{layer}");
            if let Some(pass) = &mut pass {
                pass.enter(layer)?;
            }
            let normed = w.norm(&text, &format!("{p}.norm1"), c.norm_eps)?;
            text = text.add(&self.attention(
                &|name| w.linear(&normed, name),
                None,
                &p,
                None,
                None,
                0,
            )?)?;
            text = text.add(&self.mlp(&w.norm(&text, &format!("{p}.norm2"), c.norm_eps)?, &p)?)?;
            if let Some(pass) = &mut pass {
                pass.leave();
            }
        }
        drop(pass);

        text = w.norm(&text, "token_refiner.final_norm", c.norm_eps)?;
        Ok(PreparedText {
            model: self,
            source: context,
            text,
        })
    }

    pub fn forward(
        &self,
        inputs: &DitInputs,
        capture: &[usize],
        sparse: Option<&mmh3_core::dit::sparse::SparseAttention>,
    ) -> Result<DitOutput> {
        let prepared = self.prepare_text(&inputs.context)?;
        let (mut output, _) = self.forward_inner(
            inputs,
            capture,
            sparse,
            &prepared.text,
            None,
            VideoPass::Velocity,
        )?;
        output.text_states = prepared.text.to_f32()?;
        Ok(output)
    }

    /// One rank's share of a step. It carries the rows the shard gives it through every block and
    /// answers with the part of each segment those rows cover, still patchified and packed as the
    /// final projections leave it, since the rows of one rank cannot be unpatchified on their own.
    /// A leader puts the parts together; one rank's part is the whole.
    pub fn forward_shard(
        &self,
        inputs: &DitInputs,
        sparse: Option<&mmh3_core::dit::sparse::SparseAttention>,
        context: &mut ShardContext,
    ) -> Result<VelocityRows> {
        self.prepare_text(&inputs.context)?
            .forward_shard(inputs, sparse, context)
    }

    /// Puts the parts of a shared-out step back together, which only the rank that answers to the
    /// caller needs to do. It runs on the config alone, so mmh3-core holds it and this is where a
    /// backend's own output type goes round it.
    pub fn assemble_velocity(
        &self,
        inputs: &DitInputs,
        sparse: Option<&mmh3_core::dit::sparse::SparseAttention>,
        parts: &[VelocityRows],
    ) -> Result<DitOutput> {
        let velocity = mmh3_core::shard::assemble_velocity(&self.config, inputs, sparse, parts)
            .map_err(|error| Error::new(error.0))?;
        Ok(DitOutput {
            text_states: Vec::new(),
            blocks: Vec::new(),
            video: velocity.video,
            audio: velocity.audio,
            routed_fraction: None,
        })
    }

    fn forward_inner(
        &self,
        inputs: &DitInputs,
        capture: &[usize],
        sparse: Option<&mmh3_core::dit::sparse::SparseAttention>,
        text: &Array,
        shard: Option<&mut ShardContext>,
        pass: VideoPass,
    ) -> Result<(DitOutput, Option<DwdFeatures>)> {
        let mut steps = self.forward_steps(
            std::slice::from_ref(inputs),
            capture,
            sparse,
            text,
            shard,
            pass,
        )?;
        Ok(steps.pop().expect("one input"))
    }

    fn forward_steps(
        &self,
        batch: &[DitInputs],
        capture: &[usize],
        sparse: Option<&mmh3_core::dit::sparse::SparseAttention>,
        text: &Array,
        shard: Option<&mut ShardContext>,
        pass: VideoPass,
    ) -> Result<Vec<(DitOutput, Option<DwdFeatures>)>> {
        let inputs = &batch[0];
        let count = batch.len();
        debug_assert!(capture.is_empty() || count == 1);
        let c = &self.config;
        if inputs.context.shape.len() != 2
            || inputs.context.shape[1] != c.text_dim
            || inputs.video.shape.len() != 4
            || inputs.video.shape[0] != c.video_channels
            || inputs.video.shape[2..]
                .iter()
                .any(|&n| n == 0 || n % 2 != 0)
            || inputs.video.shape[1] == 0
            || inputs.audio.shape.len() != 3
            || inputs.audio.shape[0] != c.audio_channels
            || inputs.audio.shape[1] != 2
            // A DiT without audio layers takes no audio frames, and one with them some.
            || (inputs.audio.shape[2] == 0) == c.has_audio()
            || !inputs.sigma.is_finite()
            || !(0.0..=1.0).contains(&inputs.sigma)
        {
            return Err(Error::new("DiT inputs do not match the model".into()));
        }

        let w = &self.weights;
        let width = c.hidden;
        let dwd = pass == VideoPass::Dwd;
        if dwd
            && (width != mmh3_core::dwd::INPUT
                || w.shape("dwd_norm_out.linear.weight")? != [2 * width, c.adaln_rank]
                || w.shape("dwd_norm_out.linear.bias")? != [2 * width])
        {
            return Err(Error::new("DWD AdaLN does not match the DiT".into()));
        }
        let d = &w.device;
        let upload = |values: &[f32], cols| Array::from_f32(d, values.len() / cols, cols, values);
        let mut layout = PackedLayout::for_inputs(inputs);
        if let VideoPass::TemporalDraft(draft) = pass {
            draft.position(&mut layout).map_err(Error::new)?;
        }
        let method = sparse
            .filter(|settings| layout.len() >= settings.min_tokens)
            .map(|settings| settings.method);
        // MPS may change the reduction order with the number of rows. Keep each
        // seed's original product shape unless every joint projection is packed.
        let packed = |rows| {
            (0..c.layers).all(|layer| {
                let packed = |part: &str| w.can_stack_rows(&format!("blocks.{layer}.{part}"), rows);
                ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"]
                    .into_iter()
                    .all(packed)
                    && (!matches!(method, Some(SparseMethod::Vsa { .. }))
                        || !w.contains(&format!("blocks.{layer}.attn.to_gate_compress.weight"))
                        || packed("attn.to_gate_compress"))
            })
        };
        if count > 1
            && !joint_projection_rows(method, layout.len(), count, self.max_projection_rows())
                .is_some_and(packed)
        {
            return batch
                .iter()
                .map(|item| self.forward_inner(item, capture, sparse, text, None, pass))
                .collect();
        }
        // A sole worker still owes the leader packed rows. It has no peers, so
        // sending activations through the exchange would only change rounding.
        let return_rows = shard.is_some();
        let mut shard = match shard {
            Some(ctx) if ctx.shard.ranks() == 1 => {
                if !ctx.shard.covers(layout.len(), c.heads) {
                    return Err(Error::new(
                        "a single rank must cover every token and head".into(),
                    ));
                }
                None
            }
            other => other,
        };
        let heads = if let Some(context) = &shard {
            if !context.shard.covers(layout.len(), c.heads) {
                return Err(Error::new("a shard that does not cover the step".into()));
            }
            self.check_shared_attention(method, layout.len())?;
            context.shard.own_heads().len()
        } else {
            c.heads
        };
        // VSA runs the blocks on the sequence with the video in cube order.
        let plan =
            matches!(method, Some(SparseMethod::Vsa { .. })).then(|| VsaPlan::for_layout(&layout));
        if dwd && (plan.is_some() || return_rows) {
            return Err(Error::new(
                "DWD requires local video rows in canvas order".into(),
            ));
        }
        let sparse = match (method, &plan) {
            (Some(SparseMethod::Sol { tau }), _) => Some(SparsePass::sol_windows(
                d,
                layout.len(),
                heads,
                tau,
                SparseSinks::for_layout(&layout),
                count,
            )?),
            (Some(SparseMethod::Vsa { sparsity }), Some(plan)) => Some(SparsePass::vsa_windows(
                d,
                plan,
                heads,
                plan.kept_video_tiles(sparsity),
                count,
            )?),
            _ => None,
        };
        let veda = match method {
            Some(SparseMethod::Veda {
                sparsity,
                reference_sparsity,
            }) => {
                let weights = self.veda.as_ref().ok_or_else(|| {
                    Error::new(
                        "Veda attention needs a predictor, which the DiT does not have".into(),
                    )
                })?;
                Some(VedaPass::windows(
                    weights,
                    &layout,
                    sparsity,
                    reference_sparsity,
                    count,
                )?)
            }
            _ => None,
        };
        let block_attention = |layer: usize| {
            if count > 1 && sparse.is_none() && veda.is_none() {
                return Some(BlockAttention::Windows(count));
            }
            sparse
                .as_ref()
                .map(BlockAttention::Pass)
                .or(veda.as_ref().map(|veda| BlockAttention::Veda(veda, layer)))
        };
        let video_rows = layout.segment(SegmentKind::Video);
        // The rows this rank carries. Without a shard that is every row, and nothing below knows
        // the difference.
        let mut carried = match &shard {
            Some(context) => {
                let shard = &context.shard;
                if !capture.is_empty() {
                    return Err(Error::new("a sharded step cannot capture blocks".into()));
                }
                let rows = shard.own_tokens();
                let first = shard.tokens.iter().position(|taken| !taken.is_empty());
                if !rows.is_empty()
                    && Some(shard.rank) != first
                    && rows.start < layout.segment(SegmentKind::Text).end
                {
                    return Err(Error::new(
                        "the text rows must fall to the first rank that carries any".into(),
                    ));
                }
                rows
            }
            None => 0..layout.len(),
        };
        let timesteps = StepTimesteps::for_layout(
            &layout,
            inputs.sigma,
            inputs.shift_video,
            inputs.shift_audio,
        );
        let modulation_rows = layout.modulation_rows(&timesteps);
        let indices = &modulation_rows[carried.clone()];
        let mut rows = if count == 1 {
            RowMap::new(d, indices)?
        } else {
            RowMap::new(d, &indices.repeat(count))?
        };
        let mut parts = Vec::new();
        for inputs in batch {
            for segment in &layout.segments {
                // The audio rows of a DiT without audio layers.
                if segment.is_empty() {
                    continue;
                }
                let (latent, video) = match segment.kind {
                    SegmentKind::Text => {
                        parts.push(text.clone());
                        continue;
                    }

                    SegmentKind::Video => (&inputs.video, true),
                    SegmentKind::Audio => (&inputs.audio, false),
                    SegmentKind::KeyframeVideo(i) => {
                        (inputs.keyframes[i].video.as_ref().unwrap(), true)
                    }

                    SegmentKind::KeyframeAudio(i) => {
                        (inputs.keyframes[i].audio.as_ref().unwrap(), false)
                    }

                    SegmentKind::ReferenceVideo(i) => (inputs.references[i].video().unwrap(), true),
                    SegmentKind::ReferenceAudio(i) => {
                        (inputs.references[i].audio().unwrap(), false)
                    }
                };

                let (values, features, name) = if video {
                    (
                        patchify_video(latent),
                        c.video_patch_features(),
                        "video_patch_proj",
                    )
                } else {
                    (pack_audio(latent), c.audio_channels, "audio_patch_proj")
                };
                let values = match &plan {
                    Some(plan) if segment.kind == SegmentKind::Video => {
                        plan.reorder_video(&values, features)
                    }
                    _ => values,
                };

                parts.push(w.linear(&upload(&values, features)?, name)?);
            }
        }
        let mut hidden = Array::concat(&parts, false)?;
        drop(parts);
        if shard.is_some() && carried.len() != hidden.shape()[0] {
            hidden = hidden.slice(carried.start, carried.len(), 0, width)?;
        }
        let time = upload(&timesteps.time_embedding(&self.time_table), c.adaln_rank)?;
        let mut angles = layout.rope_angles(&self.inv_freq);
        if let Some(plan) = &plan {
            let width = c.rope_dims() / 2;
            let video = video_rows.start * width..video_rows.end * width;
            let reordered = plan.reorder_video(&angles[video.clone()], width);
            angles[video].copy_from_slice(&reordered);
        }
        if count > 1 {
            angles = angles.repeat(count);
        }
        let angles = upload(&angles, c.rope_dims() / 2)?;
        let modulation = |name: &str, chunks: usize| -> Result<Array> {
            // The table has one row per timestep. Projections concatenate each modality's chunks.
            let a = w.linear(&time, name)?;
            let values = a.len();
            a.reshape(values / (chunks * width), chunks * width)
        };

        let mut stream = self.stream.as_ref().map(RefCell::borrow_mut);
        if let Some(stream) = &mut stream {
            let heads = shard
                .as_ref()
                .map_or(0..c.heads, |ctx| ctx.shard.own_heads());
            self.select_heads(stream, self.partial_rows(heads)?)?;
            stream.settle(w, self.work_bytes(layout.len() * count))?;
        }
        let refiner = c.refiner_layers;
        let mut pass: Option<Pass> = stream
            .as_mut()
            .map(|stream| stream.pass(w, (0..c.layers).map(|layer| refiner + layer)))
            .transpose()?;
        let mut blocks = Vec::new();
        // One pass takes the residual's update, the norm and the packing of the next product's
        // input, for INT8 projections after RMS norms of rows that fit in registers.
        let fused = shard.is_none()
            && PackedRows::fit(width, w.linear_precision)
            && (0..c.layers).all(|layer| {
                let p = format!("blocks.{layer}");
                w.is_int8(&format!("{p}.attn.qkv_proj"))
                    && w.is_int8(&format!("{p}.mlp.fc1"))
                    && !w.contains(&format!("{p}.norm1.bias"))
                    && !w.contains(&format!("{p}.norm2.bias"))
            });
        let mut pending: Option<(Array, Array)> = None;
        for layer in 0..c.layers {
            let p = format!("blocks.{layer}");
            if let Some(pass) = &mut pass {
                pass.enter(refiner + layer)?;
            }
            let m = modulation(&format!("{p}.adaln_proj.linear"), 6)?;
            if fused {
                let keep = |parts: &[&str]| {
                    parts
                        .iter()
                        .any(|part| w.adapter_reads_rows(&format!("{p}.{part}")))
                };
                let (updated, normed, packed) = hidden.add_norm_pack(
                    pending.as_ref().map(|(delta, gates)| (delta, gates, 5)),
                    &w.vector(&format!("{p}.norm1.weight"))?,
                    c.norm_eps,
                    (&m, &rows, 0, 1),
                    w.linear_precision,
                    keep(&["attn.qkv_proj", "attn.to_gate_compress"]),
                )?;
                if let Some(updated) = updated {
                    hidden = updated;
                }
                // After the last attention no target can read a conditioning
                // row again. A block capture still needs the full sequence.
                let skip = if layer + 1 == c.layers && count == 1 && !capture.contains(&layer) {
                    self.output_prefix(&layout, layer)
                } else {
                    0
                };
                let attended = self.attention(
                    &|name| w.linear_prepacked(&packed, normed.as_ref(), name),
                    Some((&packed, normed.as_ref())),
                    &p,
                    Some(&angles),
                    block_attention(layer),
                    skip,
                )?;
                if skip > 0 {
                    carried.start = skip;
                    hidden = hidden.slice(skip, carried.len(), 0, width)?;
                    rows = RowMap::new(d, &indices[skip..])?;
                }
                let (updated, normed, packed) = hidden.add_norm_pack(
                    Some((&attended, &m, 2)),
                    &w.vector(&format!("{p}.norm2.weight"))?,
                    c.norm_eps,
                    (&m, &rows, 3, 4),
                    w.linear_precision,
                    keep(&["mlp.fc1"]),
                )?;
                hidden = updated.expect("a pass given a delta updates the residual");
                pending = Some((w.mlp_prepacked(&packed, normed.as_ref(), &p)?, m));
            } else {
                let norm = w.norm_modulate(
                    &hidden,
                    &format!("{p}.norm1"),
                    c.norm_eps,
                    (&m, &rows),
                    0,
                    1,
                )?;
                let attended = match &mut shard {
                    Some(context) => {
                        self.attend_rank(&norm, &p, Some(&angles), context, sparse.as_ref())?
                    }
                    None => self.attention(
                        &|name| w.linear(&norm, name),
                        None,
                        &p,
                        Some(&angles),
                        block_attention(layer),
                        0,
                    )?,
                };
                hidden = hidden.add_gated(&attended, &m, &rows, 2)?;
                let norm = w.norm_modulate(
                    &hidden,
                    &format!("{p}.norm2"),
                    c.norm_eps,
                    (&m, &rows),
                    3,
                    4,
                )?;
                hidden = hidden.add_gated(&self.mlp(&norm, &p)?, &m, &rows, 5)?;
            }
            if let Some(pass) = &mut pass {
                pass.leave();
            }

            if capture.contains(&layer) {
                if let Some((delta, gates)) = pending.take() {
                    hidden = hidden.add_gated(&delta, &gates, &rows, 5)?;
                }
                let mut states = hidden.to_f32()?;
                if let Some(plan) = &plan {
                    let video = video_rows.start * width..video_rows.end * width;
                    let restored = plan.restore_video(&states[video.clone()], width);
                    states[video].copy_from_slice(&restored);
                }
                blocks.push((layer, states));
            }
        }

        if let Some((delta, gates)) = pending.take() {
            hidden = hidden.add_gated(&delta, &gates, &rows, 5)?;
        }

        let mut outputs = Vec::with_capacity(count);
        let m = modulation("final_layer.adaln_proj.linear", 2)?;
        let normalisation = if dwd {
            let time = time
                .slice(timesteps.video, 1, 0, c.adaln_rank)?
                .unary(1, 1.0)?;
            Some((
                w.linear(&time, "dwd_norm_out.linear")?,
                Array::from_f32(d, 1, width, &vec![1.0; width])?,
                RowMap::new(d, &vec![0; video_rows.len()])?,
            ))
        } else {
            None
        };
        for index in 0..count {
            let offset = index * layout.len();
            let features = if let Some((table, scale, rows)) = &normalisation {
                let target = hidden.slice(
                    offset + video_rows.start - carried.start,
                    video_rows.len(),
                    0,
                    width,
                )?;
                let values = target
                    .norm(scale, 1e-5, true)?
                    .modulate(table, rows, 1, 0)?;
                let shape = &inputs.video.shape;
                Some(DwdFeatures {
                    values,
                    grid: [shape[1], shape[2] / 2, shape[3] / 2],
                })
            } else {
                None
            };

            let project = |kind, name: &str| -> Result<Vec<f32>> {
                let s = layout.segment(kind);
                let (first, last) = (s.start.max(carried.start), s.end.min(carried.end));
                if first >= last {
                    return Ok(Vec::new());
                }

                let x = w.norm(
                    &hidden.slice(offset + first - carried.start, last - first, 0, width)?,
                    "final_layer.norm",
                    c.norm_eps,
                )?;
                let m = m.slice(timesteps.index_of(kind), 1, 0, 2 * width)?;
                let rows = RowMap::new(d, &vec![0; x.shape()[0]])?;
                w.linear(&x.modulate(&m, &rows, 0, 1)?, name)?.to_f32()
            };

            let mut video = Vec::new();
            if features.is_none() {
                for (layer, weight) in self.video_outputs(inputs.sigma) {
                    let projected = project(SegmentKind::Video, &layer)?;
                    match video.is_empty() {
                        true if weight == 1.0 => video = projected,
                        true => video = projected.iter().map(|value| weight * value).collect(),
                        false => {
                            for (sum, value) in video.iter_mut().zip(projected) {
                                *sum += weight * value;
                            }
                        }
                    }
                }
                if !return_rows {
                    if let Some(plan) = &plan {
                        video = plan.restore_video(&video, c.video_patch_features());
                    }
                    video = unpatchify_video(&video, &inputs.video.shape)
                        .into_iter()
                        .map(|v| -v)
                        .collect();
                }
            }
            let audio = project(SegmentKind::Audio, "final_layer.audio_out")?;
            // The rows of one rank cannot be unpatchified on their own, so a share answers with the
            // parts as the projections left them and a leader puts them together.
            //
            // NOTE: a share is NOT negated. A whole step answers with the velocity, which is the
            // negated projection, but `assemble_velocity` negates what the parts carry once it has
            // gathered them. Negating here as well would send this rank's rows the wrong way, and a
            // rank driven away from the data looks like a rank that never moved.
            let audio = if return_rows {
                audio
            } else {
                unpack_audio(&audio, &inputs.audio.shape)
                    .into_iter()
                    .map(|v| -v)
                    .collect()
            };
            outputs.push((
                DitOutput {
                    text_states: Vec::new(),
                    blocks: std::mem::take(&mut blocks),
                    video,
                    audio,
                    routed_fraction: match &veda {
                        Some(veda) => veda.window_kept_fraction(index)?,
                        None => sparse
                            .as_ref()
                            .map(|pass| pass.window_routed_fraction(index))
                            .transpose()?
                            .flatten(),
                    },
                },
                features,
            ));
        }
        Ok(outputs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shard::WholeExchange;
    use mmh3_core::shard::Shard;
    use std::path::Path;

    #[test]
    fn veda_limits_the_total_rows_across_seeds() {
        let veda = Some(SparseAttention::veda(0.7, 0.0).method);
        assert_eq!(joint_projection_rows(veda, 2048, 2, 8192), Some(4096));
        assert_eq!(joint_projection_rows(veda, 2049, 2, 8192), None);
        assert_eq!(joint_projection_rows(veda, 1365, 3, 8192), Some(4095));
        assert_eq!(joint_projection_rows(veda, 1366, 3, 8192), None);
        assert_eq!(joint_projection_rows(veda, 1024, 2, 2047), None);
        let sol = Some(SparseAttention::default().method);
        let vsa = Some(SparseAttention::vsa(0.7).method);
        for method in [None, sol, vsa] {
            let joint = |rows| joint_projection_rows(method, rows, 2, 8192);
            assert_eq!(joint(4096), Some(8192));
            assert_eq!(joint(4097), None);
            assert_eq!(joint(usize::MAX / 2 + 1), None);
        }
    }

    /// The real checkpoint, with the turbo LoRA on it when `with_lora`, or nothing when the models
    /// are not here or the GPU's share of memory cannot hold the whole DiT, as on a 24 GB Mac.
    /// The tiny fixture cannot stand in: ConvRot wants a multiple of 256 features and its weights
    /// are FP32 rather than INT8, so it fails the sharded path on both counts.
    fn checkpoint(with_lora: bool) -> Option<MetalDit> {
        read_checkpoint(with_lora, MetalDit::load)
    }

    fn read_checkpoint(
        with_lora: bool,
        load: fn(&SafeTensors, &str) -> Result<MetalDit>,
    ) -> Option<MetalDit> {
        let models = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models"));
        let path = models.join("diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors");
        if !path.exists() {
            eprintln!("no checkpoint at {}, skipping", path.display());
            return None;
        }

        let started = std::time::Instant::now();
        let mut dit = match load(&SafeTensors::open(&path).unwrap(), "") {
            Ok(dit) => dit,
            Err(error) if error.is_out_of_memory() => {
                eprintln!("{error}, skipping");
                return None;
            }
            Err(error) => panic!("{error}"),
        };
        eprintln!("loaded in {:.1} s", started.elapsed().as_secs_f64());

        // The turbo LoRA is in every real run here, so a rank that cannot take an adapted layer
        // cannot take a share of a real step.
        let lora =
            models.join("loras/minimax_h3_fl2v_turbo_4step_v1.2_768p_comfyui_bf16.safetensors");
        if with_lora && lora.exists() {
            let added = dit
                .add_lora(&SafeTensors::open(&lora).unwrap(), 1.0)
                .unwrap();
            eprintln!("{added} adapted layers");
        }
        Some(dit)
    }

    /// The one layer an exchanged input reaches, with an adapter on it, against the same layer
    /// given the rows a block would have had. This is where the adapted path can be checked
    /// honestly: one layer, with no fifty blocks of amplification behind it.
    #[test]
    #[ignore = "loads a 20 GB checkpoint; run with --ignored when the models are present"]
    fn an_exchanged_input_projects_to_what_the_block_would_have() {
        let Some(mut dit) = checkpoint(true) else {
            return;
        };
        dit.set_linear_precision(crate::LinearPrecision::Int8)
            .unwrap();
        let (c, device) = (dit.config.clone(), dit.weights.device.clone());
        let tokens = 8;
        let x = Array::from_f32(
            &device,
            tokens,
            c.hidden,
            &(0..tokens * c.hidden)
                .map(|i| ((i * 31) % 251) as f32 / 251.0 - 0.5)
                .collect::<Vec<_>>(),
        )
        .unwrap();

        let name = "blocks.0.attn.qkv_proj";
        let here = dit.weights.linear(&x, name).unwrap().to_f32().unwrap();

        let mut exchange = crate::shard::WholeExchange::new(&device);
        use mmh3_core::shard::Exchange as _;
        let region = exchange
            .region(Region::Normalized, tokens * c.hidden)
            .unwrap();
        let scales = region.write_quantized(0, &x).unwrap();
        let there = dit
            .weights
            .linear_quantized(region.buffer(), &scales, tokens, name, &[])
            .unwrap()
            .to_f32()
            .unwrap();

        let largest = here.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let worst = there
            .iter()
            .zip(here.iter())
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        eprintln!(
            "qkv_proj: worst {worst:.6} of {largest:.6}, {:.4}%",
            100.0 * worst / largest
        );
        assert!(
            worst <= largest * 1e-5,
            "worst {worst} of a largest of {largest}"
        );
    }

    /// The smallest latent the layout accepts, to keep a fifty-block step short.
    fn sample_inputs(c: &DitConfig) -> DitInputs {
        let ramp = |count: usize, step: usize, modulus: usize| -> Vec<f32> {
            (0..count)
                .map(|i| ((i * step) % modulus) as f32 / modulus as f32 - 0.5)
                .collect()
        };
        let video_shape = vec![c.video_channels, 1, 2, 2];
        let audio_shape = vec![c.audio_channels, 2, 4];
        DitInputs {
            video: Tensor::new(
                video_shape.clone(),
                ramp(video_shape.iter().product(), 31, 251),
            ),
            audio: Tensor::new(
                audio_shape.clone(),
                ramp(audio_shape.iter().product(), 17, 173),
            ),
            context: Tensor::new(vec![8, c.text_dim], ramp(8 * c.text_dim, 11, 97)),
            context_modalities: Vec::new(),
            keyframes: Vec::new(),
            references: Vec::new(),
            sigma: 0.5,
            shift_video: 6.0,
            shift_audio: 3.0,
        }
    }

    #[test]
    #[ignore = "loads a 20 GB checkpoint on Metal"]
    fn output_rows_match_a_complete_last_block() {
        let Some(mut dit) = checkpoint(true) else {
            return;
        };
        let c = dit.config();
        let mut inputs = sample_inputs(c);
        inputs.context.data = inputs.context.data.repeat(33);
        inputs.context.shape[0] *= 33;
        let layout = PackedLayout::for_inputs(&inputs);
        let last = c.layers - 1;
        let elements = layout.len() * c.hidden;
        for precision in [crate::LinearPrecision::Int8, crate::LinearPrecision::Fp16] {
            dit.set_linear_precision(precision).unwrap();
            assert!(dit.output_prefix(&layout, last) > 0);
            let full = dit.forward(&inputs, &[last], None).unwrap();
            assert_eq!(full.blocks[0].1.len(), elements);
            let result = dit.forward(&inputs, &[], None).unwrap();
            assert_eq!(result.video, full.video);
            assert_eq!(result.audio, full.audio);
        }
    }

    /// A step can amplify one rounding change enough to conceal a much smaller error in a block.
    #[test]
    #[ignore = "loads a 20 GB checkpoint; run with --ignored when the models are present"]
    fn a_rounding_boundary_can_move_a_whole_step() {
        let Some(mut dit) = checkpoint(true) else {
            return;
        };
        dit.set_linear_precision(crate::LinearPrecision::Int8)
            .unwrap();
        let mut inputs = sample_inputs(&dit.config);
        let mut lo = inputs.video.data[0];
        let mut hi = lo + 1e-4 * lo.abs();
        let mut at = |value: f32| {
            inputs.video.data[0] = value;
            let video = dit.forward(&inputs, &[], None).unwrap().video;
            assert!(video.iter().all(|x| x.is_finite()));
            video
        };
        let distance = |a: &[f32], b: &[f32]| {
            assert_eq!(a.len(), b.len());
            a.iter()
                .zip(b)
                .fold(0.0f32, |m, (x, y)| m.max((x - y).abs()))
        };

        // The exact location of an INT8 rounding edge depends on the checkpoint and device.
        // Narrow the original interval by following the larger change at each split.
        let (mut left, mut right) = (at(lo), at(hi));
        for _ in 0..7 {
            let mid = lo.midpoint(hi);
            let centre = at(mid);
            if distance(&left, &centre) >= distance(&centre, &right) {
                (hi, right) = (mid, centre);
            } else {
                (lo, left) = (mid, centre);
            }
        }
        let delta = hi - lo;
        assert!(delta > 0.0 && delta <= lo.abs() * 1e-6);
        let far = lo + 100.0 * delta;
        let wide = at(far);
        for (value, expected) in [(lo, &left), (hi, &right), (far, &wide)] {
            assert!(at(value) == *expected, "step at {value} was not repeatable");
        }
        let largest = left.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let small = distance(&left, &right);
        let large = distance(&left, &wide);
        eprintln!("input {lo} to {hi}, peak {largest}, changes {small} and {large}");
        assert!(
            small > largest * 0.1,
            "a change of at most one part per million moved the output by only {small} of {largest}"
        );
        // Smooth amplification would also scale the response to the larger nudge.
        assert!(
            large < small * 10.0,
            "the response scales with the nudge: {small} against {large}"
        );
    }

    #[test]
    fn sol_routes_uneven_head_shares_over_the_whole_sequence() {
        let file = SafeTensors::open(Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/dit_tiny.safetensors"
        )))
        .unwrap();
        let mut dit = MetalDit::load(&file, "weight.").unwrap();
        let device = dit.device().clone();
        let (tokens, heads, dim) = (193, 5, 128);
        let rows = |cols| {
            let values = (0..tokens * cols)
                .map(|i| ((i * 71 + i / 19) % 1009) as f32 / 1009.0 - 0.5)
                .collect::<Vec<_>>();
            Array::from_f32(&device, tokens, cols, &values).unwrap()
        };
        let qkv = rows(3 * heads * dim);
        let angles = rows(48);
        let sinks = SparseSinks {
            key_blocks: (0, 1),
            query_blocks: (1, 2),
        };
        let layout = PackedLayout::new(tokens - 1, 1, 2, 2, 0, &[], &[]);
        dit.config.head_dim = 64;
        let error = dit.check_shared_session(None, 2, &layout).unwrap_err();
        assert!(error.to_string().contains("128-wide"), "{error}");
        dit.config.head_dim = dim;
        // Synthetic QKV below bypasses the tiny checkpoint's floating-point projection.
        let sol = SparseAttention {
            min_tokens: 0,
            ..Default::default()
        };
        let error = dit
            .check_shared_session(Some(&sol), 2, &layout)
            .unwrap_err();
        assert!(
            error.to_string().contains("INT8 attention projections"),
            "{error}"
        );
        let error = dit
            .check_shared_session(
                Some(&sol),
                2,
                &PackedLayout::new(4096 * 64, 1, 2, 2, 0, &[], &[]),
            )
            .unwrap_err();
        assert!(error.to_string().contains("too many tokens"), "{error}");
        let vsa = SparseAttention::vsa(0.5);
        let error = dit
            .check_shared_session(
                Some(&vsa),
                2,
                &PackedLayout::new(1, 16384, 2, 2, 0, &[], &[]),
            )
            .unwrap_err();
        assert!(error.to_string().contains("tiles"), "{error}");
        let error = dit
            .check_shared_session(Some(&SparseAttention::vsa(f64::NAN)), 2, &layout)
            .unwrap_err();
        assert!(error.to_string().contains("VSA sparsity"), "{error}");
        for precision in [
            AttentionPrecision::Fp32,
            AttentionPrecision::Fp16,
            AttentionPrecision::Int8,
        ] {
            if precision != AttentionPrecision::Fp32 && !device.supports_tensor_ops() {
                continue;
            }
            dit.set_attention_precision(precision).unwrap();
            let attend = |own: Range<usize>| {
                let part = crate::shard::pack(&qkv, 3, heads, own.clone(), dim).unwrap();
                let inputs = dit
                    .prepare_attention(|_| Ok(part), None, "blocks.0", Some(&angles), own.len())
                    .unwrap();
                let pass = SparsePass::sol(&device, tokens, own.len(), 1.3, sinks).unwrap();
                let out = pass.attend(&inputs, None).unwrap();
                let fraction = pass.routed_fraction().unwrap().unwrap();
                assert!(fraction > 0.0 && fraction < 1.0);
                out
            };
            let all = attend(0..heads);
            for own in [0..2, 2..heads] {
                let want = crate::shard::pack(&all, 1, heads, own.clone(), dim).unwrap();
                assert_eq!(attend(own).to_f32().unwrap(), want.to_f32().unwrap());
            }
        }
    }

    /// Exercise peer writes and offsets on one thread. Sweep until both ranks see
    /// the other's published data. This cannot detect transport deadlocks.
    #[test]
    #[ignore = "loads a 20 GB checkpoint; run with --ignored when the models are present"]
    fn two_ranks_attend_a_block_as_one_rank_does() {
        let Some(mut dit) = checkpoint(true) else {
            return;
        };
        dit.set_linear_precision(crate::LinearPrecision::Int8)
            .unwrap();

        let mut sol = SparseAttention::default();
        let limit = 4096 * 64;
        let exact = PackedLayout::new(limit - 1, 1, 2, 2, 0, &[], &[]);
        let over = PackedLayout::new(limit, 1, 2, 2, 0, &[], &[]);
        dit.check_shared_session(Some(&sol), 2, &exact).unwrap();
        assert!(dit.check_shared_session(Some(&sol), 2, &over).is_err());
        dit.check_shared_session(Some(&sol), 1, &over).unwrap();
        sol.min_tokens = limit + 2;
        dit.check_shared_session(Some(&sol), 2, &over).unwrap();

        check_rank_block(&dit, 64, |_| None);
        check_rank_block(&dit, 193, |heads| {
            Some(SparsePass::sol(dit.device(), 193, heads, 1.3, SparseSinks::default()).unwrap())
        });
    }

    #[test]
    #[ignore = "loads the video checkpoint and FastH3 patch when present"]
    fn two_ranks_project_the_fasth3_gate_for_their_own_heads() {
        let patch = Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../models/patches/minimax_h3_fasth3_vsa_datafree_patch_rank64.safetensors"
        ));
        if !patch.exists() {
            eprintln!("no FastH3 patch, skipping");
            return;
        }
        let Some(mut dit) = checkpoint(false) else {
            return;
        };
        dit.add_lora(&SafeTensors::open(patch).unwrap(), 1.0)
            .unwrap();
        assert!(dit.has_vsa_gates());
        dit.set_linear_precision(crate::LinearPrecision::Int8)
            .unwrap();
        let layout = PackedLayout::new(1, 3, 16, 16, 0, &[], &[]);
        let plan = VsaPlan::for_layout(&layout);
        dit.check_shared_session(Some(&SparseAttention::vsa(0.5)), 4, &layout)
            .unwrap();
        check_rank_block(&dit, layout.len(), |heads| {
            Some(SparsePass::vsa(dit.device(), &plan, heads, plan.kept_video_tiles(0.5)).unwrap())
        });
    }

    fn check_rank_block(dit: &MetalDit, tokens: usize, pass: impl Fn(usize) -> Option<SparsePass>) {
        let (c, device) = (dit.config.clone(), dit.weights.device.clone());
        let x = Array::from_f32(
            &device,
            tokens,
            c.hidden,
            &(0..tokens * c.hidden)
                .map(|i| ((i * 31) % 251) as f32 / 251.0 - 0.5)
                .collect::<Vec<_>>(),
        )
        .unwrap();

        let mut one = crate::shard::WholeExchange::new(&device);
        let mut alone = ShardContext {
            shard: Shard::even(0, 1, tokens, c.heads, 1),
            exchange: &mut one,
            timing: Default::default(),
        };
        let single = pass(c.heads);
        let whole = dit
            .attend_rank(&x, "blocks.0", None, &mut alone, single.as_ref())
            .unwrap()
            .to_f32()
            .unwrap();

        if let Some(gated) = single.as_ref().filter(|p| p.is_vsa()) {
            let input = alone
                .exchange
                .region(Region::Normalized, tokens * c.hidden)
                .unwrap();
            let scales = alone
                .exchange
                .region(Region::Scales, tokens * 4)
                .unwrap()
                .read_f32(0, tokens, 1)
                .unwrap();
            let project = |name: &str| {
                dit.weights
                    .linear_quantized(input.buffer(), &scales, tokens, name, &[])
            };
            let reference = dit
                .attention(
                    &project,
                    None,
                    "blocks.0",
                    None,
                    Some(BlockAttention::Pass(gated)),
                    0,
                )
                .unwrap()
                .to_f32()
                .unwrap();
            assert_eq!(whole, reference);
            let inputs = dit
                .prepare_attention(project, None, "blocks.0", None, c.heads)
                .unwrap();
            let bare = gated.attend(&inputs, None).unwrap();
            let bare = dit
                .weights
                .linear(&bare, "blocks.0.attn.out_proj")
                .unwrap()
                .to_f32()
                .unwrap();
            assert_ne!(whole, bare, "the gate must affect the block output");
        }
        let shards: Vec<Shard> = (0..2)
            .map(|r| Shard::even(r, 2, tokens, c.heads, 1))
            .collect();
        let passes: Vec<_> = shards
            .iter()
            .map(|shard| pass(shard.own_heads().len()))
            .collect();
        let mut exchanges = crate::shard::PairExchange::pair(&device, 2);
        let mut parts = vec![Vec::new(), Vec::new()];
        // Driven until it stops moving rather than a fixed number of times. How many sweeps it
        // takes is a property of the order one thread happens to call the ranks in, not of the
        // code under test, and a number here would be one nobody could justify. Three is what it
        // takes today; the assertion is that it settles at all.
        let mut sweeps = 0;
        loop {
            let previous = parts.clone();
            for rank in 0..2 {
                let rows = shards[rank].own_tokens();
                let mine = x.slice(rows.start, rows.len(), 0, c.hidden).unwrap();
                let mut context = ShardContext {
                    shard: shards[rank].clone(),
                    exchange: &mut exchanges[rank],
                    timing: Default::default(),
                };
                parts[rank] = dit
                    .attend_rank(&mine, "blocks.0", None, &mut context, passes[rank].as_ref())
                    .unwrap()
                    .to_f32()
                    .unwrap();
            }
            sweeps += 1;
            if sweeps > 1 && parts == previous {
                break;
            }
            assert!(sweeps < 8, "the ranks never settled");
        }
        eprintln!("settled after {sweeps} sweeps");

        let together: Vec<f32> = parts.concat();
        assert_eq!(together.len(), whole.len());
        let largest = whole.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        for rank in 0..2 {
            let rows = shards[rank].own_tokens();
            let want = &whole[rows.start * c.hidden..rows.end * c.hidden];
            let found = &parts[rank];
            let bad = found
                .iter()
                .zip(want.iter())
                .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
            eprintln!(
                "rank {rank}: worst {bad:.6} of {largest:.6}, {:.3}%",
                100.0 * bad / largest
            );
        }
        let worst = together
            .iter()
            .zip(whole.iter())
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        eprintln!(
            "two ranks against one: worst {worst:.6} of {largest:.6}, {:.3}%",
            100.0 * worst / largest
        );
        // Two ranks put each other's shares through the bf16 the exchange carries them in, where
        // one rank keeps its own in FP32. That rounding is the whole of the difference.
        assert!(
            worst <= largest * 0.02,
            "worst {worst} of a largest of {largest}"
        );
    }

    /// The gather, the order and the sign, with no model behind them. The tiny fixture serves
    /// here where it cannot serve the sharded step, because assembling reads the config and the
    /// layout and never touches a weight.
    #[test]
    fn assembling_parts_rebuilds_a_whole_step() {
        let file = SafeTensors::open(Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/dit_tiny.safetensors"
        )))
        .unwrap();
        let dit = MetalDit::load(&file, "weight.").unwrap();
        let c = dit.config.clone();
        let inputs = sample_inputs(&c);
        let layout = PackedLayout::for_inputs(&inputs);
        let (video, audio) = (
            layout.segment(SegmentKind::Video),
            layout.segment(SegmentKind::Audio),
        );
        let (video_width, audio_width) = (c.video_patch_features(), c.audio_channels);

        // A projection nobody computed, but one every row of which is distinguishable, so a row
        // put in the wrong place shows up as a wrong value rather than as a plausible one.
        let whole_video: Vec<f32> = (0..video.len() * video_width)
            .map(|i| i as f32 + 0.5)
            .collect();
        let whole_audio: Vec<f32> = (0..audio.len() * audio_width)
            .map(|i| -(i as f32) - 0.25)
            .collect();
        let slice = |whole: &[f32],
                     segment: &mmh3_core::dit::layout::Segment,
                     width,
                     rows: &std::ops::Range<usize>| {
            let first = segment.start.max(rows.start);
            let last = segment.end.min(rows.end);
            if first >= last {
                return Vec::new();
            }
            whole[(first - segment.start) * width..(last - segment.start) * width].to_vec()
        };
        let part = |rows: std::ops::Range<usize>| VelocityRows {
            video: slice(&whole_video, &video, video_width, &rows),
            audio: slice(&whole_audio, &audio, audio_width, &rows),
            rows,
        };

        // Cut anywhere, hand them over in any order: the answer is the whole step negated once.
        let tokens = layout.len();
        let cut = tokens / 3;
        let out = dit
            .assemble_velocity(&inputs, None, &[part(cut..tokens), part(0..cut)])
            .unwrap();
        let want_video: Vec<f32> = unpatchify_video(&whole_video, &inputs.video.shape)
            .into_iter()
            .map(|v| -v)
            .collect();
        let want_audio: Vec<f32> = unpack_audio(&whole_audio, &inputs.audio.shape)
            .into_iter()
            .map(|v| -v)
            .collect();
        assert_eq!(out.video, want_video, "video");
        assert_eq!(out.audio, want_audio, "audio");

        // A gap is refused rather than assembled as zeros, which would read as a patch of the
        // picture that simply did not diffuse.
        assert!(
            dit.assemble_velocity(&inputs, None, &[part(0..cut)])
                .is_err(),
            "parts that cover only part of the sequence should be refused"
        );
        // So is a part whose values do not match the rows it claims.
        let mut short = part(0..tokens);
        short.video.pop();
        assert!(
            dit.assemble_velocity(&inputs, None, &[short]).is_err(),
            "a part of the wrong length should be refused"
        );
    }

    /// The text is refined once and lives at the front, so the rank that carries the front of the
    /// sequence is the one that may hold it. That is rank 0 while every rank takes a share, and
    /// stops being rank 0 the moment a rank keeps its number and takes none — which is what a
    /// leader that orchestrates rather than computes does.
    #[test]
    #[ignore = "loads a 20 GB checkpoint; run with --ignored when the models are present"]
    fn the_text_rows_fall_to_the_first_rank_that_carries_any() {
        let Some(dit) = checkpoint(false) else {
            return;
        };
        let c = dit.config.clone();
        let inputs = sample_inputs(&c);
        let tokens = PackedLayout::for_inputs(&inputs).len();
        let text = PackedLayout::for_inputs(&inputs).segment(SegmentKind::Text);
        let cut = |ranks: Vec<std::ops::Range<usize>>, rank: usize| Shard {
            rank,
            tokens: ranks,
            heads: (0..2)
                .map(|r| r * c.heads / 2..(r + 1) * c.heads / 2)
                .collect(),
        };
        let run = |shard: &Shard| {
            let device = dit.weights.device.clone();
            let mut exchange = crate::shard::WholeExchange::new(&device);
            let mut context = ShardContext {
                shard: shard.clone(),
                exchange: &mut exchange,
                timing: Default::default(),
            };
            dit.forward_shard(&inputs, None, &mut context)
                .err()
                .map(|error| error.message)
        };

        // NOTE: these shards are refused for other reasons too — one exchange cannot serve two
        // ranks — so what is asserted is whether THIS rule fired, not whether the step ran.
        const REFUSED: &str = "the text rows must fall to the first rank that carries any";
        let refused_for_text = |shard: &Shard| run(shard).as_deref() == Some(REFUSED);

        // Two ranks, both carrying. The text is at the front, so it is rank 0's alone.
        assert!(
            !refused_for_text(&cut(vec![0..text.end + 1, text.end + 1..tokens], 1)),
            "rank 1 starts past the text and should not be refused for holding it"
        );
        assert!(
            refused_for_text(&cut(vec![0..1, 1..tokens], 1)),
            "rank 1 reaching into the text should be refused"
        );

        // A rank that keeps its number and carries nothing. The front moves to rank 1, and rank 1
        // holding the text becomes correct rather than an error.
        assert!(
            !refused_for_text(&cut(vec![0..0, 0..tokens], 1)),
            "rank 1 is the first rank that carries anything, so the text is its own"
        );
        // And rank 0 is no longer privileged by its number: carrying nothing, it carries no text.
        assert!(
            !refused_for_text(&cut(vec![0..0, 0..tokens], 0)),
            "a rank with no rows holds no text rows"
        );
    }

    /// An adapted checkpoint exposes any extra quantisation between a local
    /// step and a step sent to a single worker.
    #[test]
    #[ignore = "loads a 20 GB checkpoint; run with --ignored when the models are present"]
    fn one_rank_runs_a_whole_step_as_a_whole_one_does() {
        for with_lora in [false, true] {
            check_single_rank(with_lora);
        }
    }

    fn check_single_rank(with_lora: bool) {
        let Some(mut dit) = checkpoint(with_lora) else {
            return;
        };
        dit.set_linear_precision(crate::LinearPrecision::Int8)
            .unwrap();

        let c = dit.config.clone();
        let inputs = sample_inputs(&c);

        let whole = dit.forward(&inputs, &[], None).unwrap();
        let tokens = PackedLayout::for_inputs(&inputs).len();
        let mut exchange = crate::shard::WholeExchange::new(&dit.weights.device);
        let mut context = ShardContext {
            shard: Shard::even(0, 1, tokens, c.heads, 1),
            exchange: &mut exchange,
            timing: Default::default(),
        };
        let part = dit.forward_shard(&inputs, None, &mut context).unwrap();
        assert_eq!(part.rows, 0..tokens, "one rank carries the whole sequence");

        // NOTE: assembled by the function a leader assembles with, not by a copy of it written
        // here. A test that spells out the convention itself agrees with whatever the code says,
        // which is how a negated share passed this comparison for a day.
        let assembled = dit.assemble_velocity(&inputs, None, &[part]).unwrap();

        for (name, found, want) in [
            ("video", &assembled.video, &whole.video),
            ("audio", &assembled.audio, &whole.audio),
        ] {
            assert_eq!(found.len(), want.len(), "{name} length");
            let largest = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let worst = found
                .iter()
                .zip(want.iter())
                .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
            eprintln!(
                "{name}: worst {worst:.6} of {largest:.6}, {:.3}%",
                100.0 * worst / largest.max(f32::MIN_POSITIVE)
            );
            assert_eq!(worst, 0.0, "{name}: {worst} of a largest of {largest}");
        }
    }

    /// The narrow projection has to agree with taking the whole one apart, because that is what it
    /// replaced. A rank reading the wrong rows of the weight would still produce numbers of the
    /// right shape, and only a comparison against the old answer says they are the right ones.
    #[test]
    fn a_rank_projects_the_heads_it_attends_and_no_others() {
        let Some(dit) = checkpoint(false) else {
            return;
        };
        let c = dit.config.clone();
        let device = dit.weights.device.clone();
        let tokens = 64;
        let values: Vec<f32> = (0..tokens * c.hidden)
            .map(|i| ((i * 29) % 197) as f32 / 197.0 - 0.5)
            .collect();
        let x = Array::from_f32(&device, tokens, c.hidden, &values).unwrap();
        let input = crate::shard::Memory::zeroed(&device, tokens * c.hidden).unwrap();
        let scales = input.write_quantized(0, &x).unwrap();

        let whole = dit
            .weights
            .linear_quantized(
                input.buffer(),
                &scales,
                tokens,
                "blocks.0.attn.qkv_proj",
                &[],
            )
            .unwrap();

        for own in [0..1, 3..7, 0..c.heads] {
            let want = crate::shard::pack(&whole, 3, c.heads, own.clone(), c.head_dim)
                .unwrap()
                .to_f32()
                .unwrap();
            let got = dit
                .project_exchanged_inputs("blocks.0", &input, &scales, tokens, own.clone())
                .unwrap()
                .to_f32()
                .unwrap();

            assert_eq!(got.len(), want.len(), "heads {own:?}");
            let largest = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let worst = got
                .iter()
                .zip(want.iter())
                .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
            assert!(
                worst <= largest * 1e-5,
                "heads {own:?}: off by {worst} against {largest}"
            );
        }
    }

    #[test]
    #[ignore = "loads a 20 GB checkpoint and the turbo adapter"]
    fn streaming_uneven_heads_matches_gathering_from_the_complete_weight() {
        let Some(mut full) = checkpoint(true) else {
            return;
        };
        let mut split = read_checkpoint(true, MetalDit::load_fitting).unwrap();
        split.stream.as_mut().unwrap().get_mut().keep_none();
        let tokens = 19;
        let cols = full.config.hidden;
        let device = full.device().clone();
        let input = crate::shard::Memory::zeroed(&device, tokens * cols).unwrap();
        let x = Array::from_f32(
            &device,
            tokens,
            cols,
            &(0..tokens * cols)
                .map(|i| ((i * 29) % 197) as f32 / 197.0 - 0.5)
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let scales = input.write_quantized(0, &x).unwrap();
        for precision in [
            crate::LinearPrecision::Int8,
            crate::LinearPrecision::Fp16,
            crate::LinearPrecision::Fp32,
        ] {
            if !device.supports_tensor_ops() && precision != crate::LinearPrecision::Fp32 {
                continue;
            }
            full.set_linear_precision(precision).unwrap();
            split.set_linear_precision(precision).unwrap();
            let layer = split.config.refiner_layers;
            for heads in [
                3..20,
                3..20,
                20..split.config.heads,
                0..split.config.heads,
                0..3,
            ] {
                split
                    .prepare_rank(tokens, heads.clone(), &mut || false)
                    .unwrap();
                let mut stream = split.stream.as_ref().unwrap().borrow_mut();
                let mut pass = stream.pass(&split.weights, [layer]).unwrap();
                pass.enter(layer).unwrap();
                let project = |model: &MetalDit| {
                    model
                        .project_exchanged_inputs(
                            "blocks.0",
                            &input,
                            &scales,
                            tokens,
                            heads.clone(),
                        )
                        .unwrap()
                        .to_f32()
                        .unwrap()
                };
                let expected = project(&full);
                let found = project(&split);
                assert!(
                    found == expected,
                    "{precision:?} projection differs for heads {heads:?}"
                );
                pass.leave();
            }
        }
    }

    /// One rank sharing a step with nobody has to come out as a block that never went near a
    /// shard. It is not an equality: the exchange carries a block's attention output in bf16 and
    /// an ordinary block keeps it in FP32, so the two differ by that rounding and nothing else.
    ///
    /// The tiny fixture cannot reach this path — ConvRot wants a multiple of 256 features and its
    /// weights are FP32, not INT8 — so this runs against a real checkpoint when one is there.
    #[test]
    #[ignore = "loads a 20 GB checkpoint; run with --ignored when the models are present"]
    fn one_rank_attends_a_block_as_a_whole_one_does() {
        let Some(dit) = checkpoint(true) else {
            return;
        };

        let (c, device) = (dit.config.clone(), dit.weights.device.clone());
        let tokens = 64;
        let values: Vec<f32> = (0..tokens * c.hidden)
            .map(|i| ((i * 31) % 251) as f32 / 251.0 - 0.5)
            .collect();
        let x = Array::from_f32(&device, tokens, c.hidden, &values).unwrap();

        let whole = dit
            .attention(
                &|name| dit.weights.linear(&x, name),
                None,
                "blocks.0",
                None,
                None,
                0,
            )
            .unwrap()
            .to_f32()
            .unwrap();
        let mut exchange = WholeExchange::new(&device);
        let mut context = ShardContext {
            shard: Shard::even(0, 1, tokens, c.heads, 1),
            exchange: &mut exchange,
            timing: Default::default(),
        };
        let shared = dit
            .sharded_attention(&x, "blocks.0", None, &mut context)
            .unwrap()
            .to_f32()
            .unwrap();

        assert_eq!(shared.len(), whole.len());
        let largest = whole.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let mut worst = 0.0f32;
        for (index, (&found, &want)) in shared.iter().zip(whole.iter()).enumerate() {
            let error = (found - want).abs();
            worst = worst.max(error);
            assert!(
                error <= largest * 0.02,
                "value {index}: {found} against {want}, largest {largest}"
            );
        }
        eprintln!(
            "worst {worst:.6} against a largest of {largest:.6}, {:.3}%",
            100.0 * worst / largest
        );
    }
}

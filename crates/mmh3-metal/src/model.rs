mod int4;

use crate::{
    AttentionPrecision, Buffer, Device, Error, LinearPrecision, MappedFileBuffer, Region, Result,
    ops::{Array, Finish, Lora, PackedRows, Packing, QkvLayout, SwiGlu, convert, dtype_code},
};
use int4::Int4;
use mmh3_core::{
    numeric::f32_to_f16,
    safetensors::{DType, SafeTensors, TensorInfo, check_int8_convrot},
    streaming::{Arrangement, Files, UnitReader},
    tensor::Tensor,
};
use std::cell::RefCell;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

#[derive(Clone)]
pub(crate) struct Weight {
    pub(crate) buffer: Buffer,
    pub(crate) shape: Vec<usize>,
    pub(crate) dtype: DType,
}

impl Weight {
    pub(crate) fn floating(device: &Device, file: &SafeTensors, info: &TensorInfo) -> Result<Self> {
        if !matches!(info.dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(Error::new(format!(
                "tensor {} has unsupported dtype {}",
                info.name, info.dtype
            )));
        }
        Self::load(device, file, info)
    }

    fn load(device: &Device, file: &SafeTensors, info: &TensorInfo) -> Result<Self> {
        Ok(Self {
            buffer: device.read_weight(file, info)?,
            shape: info.shape.clone(),
            dtype: info.dtype,
        })
    }

    fn array(&self, device: &Device) -> Result<Array> {
        let rows = if self.shape.len() >= 2 {
            self.shape[0]
        } else {
            1
        };
        let count = self.shape.iter().product::<usize>();
        convert(device, &self.buffer, rows, count / rows, self.dtype)
    }

    fn scaled_half(&self, device: &Device, scale: f32) -> Result<Buffer> {
        if self.dtype == DType::F16 && scale == 1.0 {
            return Ok(self.buffer.clone());
        }
        self.half_copy(device, scale)
    }

    fn half_copy(&self, device: &Device, scale: f32) -> Result<Buffer> {
        let count = self
            .shape
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .filter(|&n| n > 0 && n <= u32::MAX as usize)
            .ok_or_else(|| Error::new("Metal array shape is empty or too large".into()))?;
        if count.checked_mul(self.dtype.size_in_bytes()) != Some(self.buffer.0.bytes) {
            return Err(Error::new(
                "weight shape does not match its allocation".into(),
            ));
        }
        let out = device.alloc(count * 2, None)?;
        device.run(
            "scaled_half_weight",
            &[&self.buffer, &out],
            &[count as u32, dtype_code(self.dtype)?, scale.to_bits()],
            count,
            false,
        )?;
        Ok(out)
    }
}

/// A LoRA's two projections: FP16 on a Mac with matrix units to read them, FP32 on one without.
/// Never both, since the adapters of a real LoRA take gigabytes.
enum Adapter {
    Fp32 {
        down: Array,
        up: Array,
        scale: f32,
    },
    /// `down` is `rank × inputs` halves and `up` is `outputs × rank`, with the scale in it. For a
    /// ConvRot layer, `rotated` is `down` rotated as the layer's input is and packed at INT8, so
    /// that the down projection runs on the rows the layer's own product reads.
    Fp16 {
        down: Buffer,
        up: Buffer,
        rank: usize,
        outputs: usize,
        rotated: Option<PackedRows>,
    },
}

struct AdapterPlan<'a> {
    down: &'a TensorInfo,
    up: &'a TensorInfo,
    convrot: bool,
    half: bool,
    rank: usize,
    outputs: usize,
    output_bytes: usize,
    rotation_scratch: usize,
    staging_bytes: usize,
    stageable: bool,
}

impl Adapter {
    fn plan<'a>(
        down: &'a TensorInfo,
        up: &'a TensorInfo,
        half: bool,
        convrot: bool,
    ) -> Result<AdapterPlan<'a>> {
        let [rank, inputs] = down.shape[..] else {
            return Err(Error::new("LoRA projections must be matrices".into()));
        };
        let [outputs, up_rank] = up.shape[..] else {
            return Err(Error::new("LoRA projections must be matrices".into()));
        };
        if up_rank != rank {
            return Err(Error::new("LoRA projections have mismatched shapes".into()));
        }
        let oversized = || Error::new("empty or oversized LoRA projection".into());
        let d = crate::streaming::checked_elements(&down.shape).ok_or_else(oversized)?;
        let u = crate::streaming::checked_elements(&up.shape).ok_or_else(oversized)?;
        Self::check_sizes(d, u, half)?;
        let rotation_scratch = if convrot && !PackedRows::direct_rotation(rank, inputs) {
            8usize.checked_mul(d).ok_or_else(oversized)?
        } else {
            0
        };
        let rotated = if convrot {
            d.checked_add(4usize.checked_mul(rank).ok_or_else(oversized)?)
                .ok_or_else(oversized)?
        } else {
            0
        };
        let output_bytes = d
            .checked_add(u)
            .and_then(|bytes| bytes.checked_mul(2))
            .and_then(|bytes| bytes.checked_add(rotated))
            .ok_or_else(oversized)?;
        let staging_bytes = down
            .byte_count()
            .checked_add(up.byte_count())
            .and_then(|bytes| bytes.checked_add(output_bytes))
            .and_then(|bytes| bytes.checked_add(rotation_scratch))
            .ok_or_else(oversized)?;
        Ok(AdapterPlan {
            down,
            up,
            convrot,
            half,
            rank,
            outputs,
            output_bytes,
            rotation_scratch,
            staging_bytes,
            stageable: half
                && matches!(down.dtype, DType::F32 | DType::F16 | DType::BF16)
                && matches!(up.dtype, DType::F32 | DType::F16 | DType::BF16),
        })
    }

    fn load_staged(
        device: &Device,
        file: &SafeTensors,
        scale: f32,
        plan: &AdapterPlan<'_>,
        batch: Option<&crate::streaming::Batch>,
    ) -> Result<Self> {
        let (down, up, convrot) = (plan.down, plan.up, plan.convrot);
        if plan.stageable
            && let Some(batch) = batch
        {
            let rank = plan.rank;
            let raw_down = Weight {
                buffer: batch.wrap(device, down)?,
                shape: down.shape.clone(),
                dtype: down.dtype,
            };
            let rotated = convrot
                .then(|| {
                    PackedRows::from_down(
                        device,
                        &raw_down.buffer,
                        raw_down.dtype,
                        [rank, down.shape[1]],
                    )
                })
                .transpose()?;
            // Always write into a standalone FP16 buffer so the shared staging region drops.
            let down = raw_down.half_copy(device, 1.0)?;
            drop(raw_down);
            let raw_up = Weight {
                buffer: batch.wrap(device, up)?,
                shape: up.shape.clone(),
                dtype: up.dtype,
            };
            let up = raw_up.half_copy(device, scale)?;
            return Ok(Self::Fp16 {
                down,
                up,
                rank,
                outputs: plan.outputs,
                rotated,
            });
        }

        Self::load_planned(device, file, scale, plan)
    }

    #[cfg(test)]
    fn load(
        device: &Device,
        file: &SafeTensors,
        down: &TensorInfo,
        up: &TensorInfo,
        scale: f32,
        convrot: bool,
    ) -> Result<Self> {
        let plan = Self::plan(down, up, device.supports_tensor_ops(), convrot)?;
        Self::load_planned(device, file, scale, &plan)
    }

    fn load_planned(
        device: &Device,
        file: &SafeTensors,
        scale: f32,
        plan: &AdapterPlan<'_>,
    ) -> Result<Self> {
        let (down, up, convrot) = (plan.down, plan.up, plan.convrot);
        let rank = plan.rank;
        let outputs = plan.outputs;
        let half = plan.half;
        // Direct rotation reads the checkpoint in place. Only the split path
        // also holds FP32 rows before and after the Hadamard transform.
        if half && crate::streaming::fits(plan.staging_bytes)? {
            let (down, rotated) = {
                let raw = Weight::floating(device, file, down)?;
                let rotated = convrot
                    .then(|| {
                        PackedRows::from_down(device, &raw.buffer, raw.dtype, [rank, down.shape[1]])
                    })
                    .transpose()?;
                (raw.scaled_half(device, 1.0)?, rotated)
            };
            let up = Weight::floating(device, file, up)?.scaled_half(device, scale)?;
            return Ok(Self::Fp16 {
                down,
                up,
                rank,
                outputs,
                rotated,
            });
        }

        let down = Tensor::load(file, down).map_err(Error::new)?;
        let up = Tensor::load(file, up).map_err(Error::new)?;
        Self::new(
            device,
            (&down.data, rank, down.shape[1]),
            (&up.data, outputs, rank),
            scale,
            half,
            convrot,
        )
    }

    fn check_sizes(down: usize, up: usize, half: bool) -> Result<()> {
        // The fused up projection uses signed offsets, even when its FP16 weights
        // need no conversion.
        let limit = if half {
            i32::MAX as usize
        } else {
            u32::MAX as usize
        };
        if down == 0 || up == 0 || down > limit || up > limit {
            return Err(Error::new("empty or oversized LoRA projection".into()));
        }
        Ok(())
    }

    /// `down` is `rank × inputs` and `up` is `outputs × rank`, row-major.
    fn new(
        device: &Device,
        down: (&[f32], usize, usize),
        up: (&[f32], usize, usize),
        scale: f32,
        half: bool,
        convrot: bool,
    ) -> Result<Self> {
        if !half {
            return Ok(Self::Fp32 {
                down: Array::from_f32(device, down.1, down.2, down.0)?,
                up: Array::from_f32(device, up.1, up.2, up.0)?,
                scale,
            });
        }

        let halves = |values: &mut dyn Iterator<Item = f32>| -> Vec<u8> {
            values.flat_map(|v| f32_to_f16(v).to_le_bytes()).collect()
        };
        let down_bytes = halves(&mut down.0.iter().copied());
        let up_bytes = halves(&mut up.0.iter().map(|&v| v * scale));
        let rotated = convrot
            .then(|| {
                let input = Array::from_f32(device, down.1, down.2, down.0)?;
                PackedRows::from_down(device, &input.buffer, DType::F32, input.shape())
            })
            .transpose()?;
        Ok(Self::Fp16 {
            down: device.alloc(down_bytes.len(), Some(&down_bytes))?,
            up: device.alloc(up_bytes.len(), Some(&up_bytes))?,
            rank: down.1,
            outputs: up.1,
            rotated,
        })
    }

    /// What the adapter adds to the product of `x`. On the matrix units the FP16 weights read the
    /// FP32 rows as they are.
    fn apply(&self, x: &Array) -> Result<Array> {
        match self {
            Self::Fp32 { down, up, scale } => x.linear(down)?.linear(up)?.unary(0, *scale),
            Self::Fp16 {
                down,
                up,
                rank,
                outputs,
                ..
            } => x.linear_half(down, *rank)?.linear_half(up, *outputs),
        }
    }
}

/// Layers of one input whose weights are read as one layer `name`, with the outputs of `parts` in
/// order: one product and one packing of the input in place of one each a part. Per-output INT8
/// scales concatenate the same way, so the product's values are the parts' own.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Concatenated {
    pub name: String,
    pub parts: Vec<String>,
}

/// One tensor of a concatenated layer: its name, the parts' tensors it is made of and its shape.
pub(crate) type ConcatenatedTensor<'a> = (String, Vec<&'a TensorInfo>, Vec<usize>);

impl Concatenated {
    /// The tensors of the one layer, each with the parts' tensors it is made of, in order, and its
    /// shape: one for each tensor the parts have, such as the weights, the scales when the parts
    /// are INT8 and the biases when they have them. Parts that do not have the same tensors are an
    /// error, so that none of theirs is left behind.
    pub(crate) fn tensors<'a>(
        &self,
        file: &'a SafeTensors,
        prefix: &str,
    ) -> Result<Vec<ConcatenatedTensor<'a>>> {
        let infos = |suffix: &str| -> Result<Vec<&'a TensorInfo>> {
            self.parts
                .iter()
                .map(|part| {
                    let name = format!("{prefix}{part}.{suffix}");
                    file.get(&name)
                        .ok_or_else(|| Error::new(format!("missing tensor {name}")))
                })
                .collect()
        };
        // The ConvRot metadata is checked for each part where the weights are read, and is no
        // tensor of the layer.
        let suffixes = |part: &str| -> Vec<&'a str> {
            let stem = format!("{prefix}{part}.");
            let mut suffixes: Vec<&'a str> = file
                .tensors()
                .iter()
                .filter_map(|info| info.name.strip_prefix(stem.as_str()))
                .filter(|suffix| *suffix != "comfy_quant")
                .collect();
            suffixes.sort_unstable();
            suffixes
        };
        let suffixes_of_first = suffixes(&self.parts[0]);
        if !suffixes_of_first.contains(&"weight") {
            return Err(Error::new(format!(
                "missing tensor {prefix}{}.weight",
                self.parts[0]
            )));
        }
        if let Some(part) = self.parts[1..]
            .iter()
            .find(|part| suffixes(part) != suffixes_of_first)
        {
            return Err(Error::new(format!(
                "{}: {part} does not have the tensors {} has",
                self.name, self.parts[0]
            )));
        }
        suffixes_of_first
            .into_iter()
            .map(|suffix| {
                let name = format!("{}.{suffix}", self.name);
                let infos = infos(suffix)?;
                // End to end: the first axis is the parts' summed, the rest are shared, and so is
                // the type.
                let first = infos[0];
                if infos.iter().any(|info| {
                    info.dtype != first.dtype
                        || info.shape.is_empty()
                        || info.shape[1..] != first.shape[1..]
                }) {
                    return Err(Error::new(format!(
                        "{name}: its parts do not share their type and input width"
                    )));
                }
                let mut shape = first.shape.clone();
                shape[0] = infos.iter().map(|info| info.shape[0]).sum();
                Ok((name, infos, shape))
            })
            .collect()
    }
}

pub(crate) struct Loaded {
    pub(crate) weight: Weight,
    pub(crate) rows: Option<[Range<usize>; 3]>,
}

pub(crate) struct Weights {
    pub device: Device,
    pub linear_precision: LinearPrecision,
    pub attention_precision: AttentionPrecision,
    tensors: HashMap<String, Weight>,
    int4: HashMap<String, Int4>,
    /// Tensors of the units read on the way, while their units are on the device.
    loaded: RefCell<HashMap<String, Loaded>>,
    /// The type and shape of every tensor left on the disk, which a caller may ask about while its
    /// unit is not on the device.
    absent: HashMap<String, (DType, Vec<usize>)>,
    adapters: HashMap<String, Adapter>,
    mapped: Vec<Arc<MappedFileBuffer>>,
}

impl Weights {
    pub(crate) fn check_mapped_versions(&self) -> Result<()> {
        for mapped in &self.mapped {
            mapped.check_open_version()?;
        }
        Ok(())
    }
    /// The base tensors and adapters stay on the device even when no streamed block does.
    pub(crate) fn fixed_bytes(&self) -> usize {
        let weights = self.tensors.values().map(|weight| weight.buffer.0.reserved);
        let adapters = self.adapters.values().map(|adapter| match adapter {
            Adapter::Fp32 { down, up, .. } => down.buffer.0.reserved + up.buffer.0.reserved,
            Adapter::Fp16 {
                down, up, rotated, ..
            } => {
                down.0.reserved
                    + up.0.reserved
                    + rotated.as_ref().map_or(0, PackedRows::allocated_bytes)
            }
        });
        let packed = self.int4.values().map(Int4::allocated_bytes);
        weights.chain(adapters).chain(packed).sum()
    }

    pub fn load(file: &SafeTensors, prefix: &str) -> Result<Self> {
        Self::load_selected(file, prefix, |_| true)
    }

    pub fn load_selected(
        file: &SafeTensors,
        prefix: &str,
        keep: impl Fn(&str) -> bool,
    ) -> Result<Self> {
        Self::load_leaving(file, prefix, keep, |_| false)
    }

    /// `load_selected`, leaving the tensors `leave` names on the disk. Their units bring them to the
    /// device with `load_unit` when they run.
    pub fn load_leaving(
        file: &SafeTensors,
        prefix: &str,
        keep: impl Fn(&str) -> bool,
        leave: impl Fn(&str) -> bool,
    ) -> Result<Self> {
        Self::load_concatenating(file, prefix, keep, leave, &[])
    }

    /// `load_leaving`, with the layers of each of `concatenated` read as one layer whose outputs
    /// are theirs in order, which `keep` and `leave` are asked about by the one name.
    pub(crate) fn load_concatenating(
        file: &SafeTensors,
        prefix: &str,
        keep: impl Fn(&str) -> bool,
        leave: impl Fn(&str) -> bool,
        concatenated: &[Concatenated],
    ) -> Result<Self> {
        Self::load_concatenating_with_options(
            file,
            prefix,
            keep,
            leave,
            concatenated,
            crate::mapped::mmap_enabled().then_some(crate::mapped::MIN_MAPPED_FILE_BYTES),
        )
    }

    fn load_concatenating_with_options(
        file: &SafeTensors,
        prefix: &str,
        keep: impl Fn(&str) -> bool,
        leave: impl Fn(&str) -> bool,
        concatenated: &[Concatenated],
        mapping_threshold: Option<usize>,
    ) -> Result<Self> {
        let device = Device::shared()?;
        let mut tensors = HashMap::new();
        let mut absent = HashMap::new();
        let mut mapped_files = Vec::new();
        let parts: HashMap<&str, &Concatenated> = concatenated
            .iter()
            .flat_map(|layer| layer.parts.iter().map(move |part| (part.as_str(), layer)))
            .collect();
        // Large checkpoints that fit whole are wrapped zero-copy from their read-only mmap;
        // fallback tensors and small or partial loads are read into a host Region in one pass.
        let mut files = Files::default();
        let mut kept = crate::streaming::unit("weights");
        for info in file.tensors() {
            let Some(name) = info.name.strip_prefix(prefix) else {
                continue;
            };

            if !keep(name) {
                continue;
            }

            if name.ends_with(".comfy_quant") {
                check_int8_convrot(name, file.data(info)).map_err(Error::new)?;
                continue;
            }

            // ComfyUI's choice of attention kernel, which MiniMax H3 Image's DiT carries in each
            // block, is no weight.
            if name.ends_with(".comfy_attention.config") {
                continue;
            }

            dtype_code(info.dtype)?;
            if info.element_count() == 0 {
                return Err(Error::new(format!("empty weight {name}")));
            }

            // A part of a concatenated layer is read with the layer, below.
            if name
                .rsplit_once('.')
                .is_some_and(|(layer, _)| parts.contains_key(layer))
            {
                continue;
            }

            if leave(name) {
                absent.insert(name.to_owned(), (info.dtype, info.shape.clone()));
                continue;
            }

            kept.insert(
                name,
                info.dtype,
                info.shape.clone(),
                vec![files.piece(file, info)],
                Arrangement::Contiguous,
            );
        }
        for layer in concatenated {
            for (name, infos, shape) in layer.tensors(file, prefix)? {
                if !keep(&name) {
                    continue;
                }
                if leave(&name) {
                    absent.insert(name, (infos[0].dtype, shape));
                    continue;
                }
                kept.insert(
                    &name,
                    infos[0].dtype,
                    shape,
                    infos.iter().map(|info| files.piece(file, info)).collect(),
                    Arrangement::Contiguous,
                );
            }
        }
        if !kept.tensors().is_empty() {
            let file_len = file.mapped_bytes().len();
            let (eligible_bytes, fallback_unit) = if absent.is_empty() && files.paths().len() == 1 {
                let mut eligible = 0usize;
                let mut fallback = crate::streaming::unit("weights");
                for t in kept.tensors() {
                    if crate::mapped::tensor_can_map(t.dtype, t.arrangement, &t.pieces, 0, file_len)
                        .is_some()
                    {
                        eligible = eligible.saturating_add(t.bytes());
                    } else {
                        fallback.insert(
                            &t.name,
                            t.dtype,
                            t.shape.clone(),
                            t.pieces.clone(),
                            t.arrangement,
                        );
                    }
                }
                (eligible, fallback)
            } else {
                (0, crate::streaming::unit("weights"))
            };
            let fallback_bytes = if fallback_unit.tensors().is_empty() {
                0
            } else {
                fallback_unit.bytes().next_multiple_of(crate::PAGE)
            };
            let mapped = if absent.is_empty()
                && files.paths().len() == 1
                && crate::mapped::should_map_file(crate::mapped::MappingDecisionInput {
                    enabled: mapping_threshold.is_some(),
                    file_len,
                    min_file_bytes: mapping_threshold.unwrap_or_default(),
                    mapped_tensor_bytes: eligible_bytes,
                    non_mapped_bytes: fallback_bytes,
                    max_buffer_length: device.max_buffer_length(),
                    available_room: crate::free_bytes()?,
                    page_size: crate::PAGE,
                }) {
                device.wrap_mapped(file).ok()
            } else {
                None
            };
            if let Some(mapped) = mapped {
                crate::streaming::advise_mapping(file, 0..mapped.bytes());
                for tensor in kept.tensors() {
                    if let Some((offset, bytes)) = crate::mapped::tensor_can_map(
                        tensor.dtype,
                        tensor.arrangement,
                        &tensor.pieces,
                        0,
                        mapped.bytes(),
                    ) {
                        tensors.insert(
                            tensor.name.clone(),
                            Weight {
                                buffer: device.slice(&mapped, offset, bytes)?,
                                shape: tensor.shape.clone(),
                                dtype: tensor.dtype,
                            },
                        );
                    }
                }
                if !fallback_unit.tensors().is_empty() {
                    let mut region = Region::new(fallback_unit.bytes())?;
                    UnitReader::new(&files)?.read_uninit(
                        &fallback_unit,
                        Region::spare_mut(&mut region).expect("nothing else holds a new region"),
                    )?;
                    for tensor in fallback_unit.tensors() {
                        tensors.insert(
                            tensor.name.clone(),
                            Weight {
                                buffer: device.wrap(&region, tensor.offset, tensor.bytes())?,
                                shape: tensor.shape.clone(),
                                dtype: tensor.dtype,
                            },
                        );
                    }
                }
                mapped.check_open_version()?;
                mapped_files.push(mapped);
            } else {
                let mut region = Region::new(kept.bytes())?;
                UnitReader::new(&files)?.read_uninit(
                    &kept,
                    Region::spare_mut(&mut region).expect("nothing else holds a new region"),
                )?;
                for tensor in kept.tensors() {
                    tensors.insert(
                        tensor.name.clone(),
                        Weight {
                            buffer: device.wrap(&region, tensor.offset, tensor.bytes())?,
                            shape: tensor.shape.clone(),
                            dtype: tensor.dtype,
                        },
                    );
                }
            }
        }

        let described: HashMap<&str, (DType, &[usize])> = tensors
            .iter()
            .map(|(name, weight)| (name.as_str(), (weight.dtype, weight.shape.as_slice())))
            .chain(
                absent
                    .iter()
                    .map(|(name, (dtype, shape))| (name.as_str(), (*dtype, shape.as_slice()))),
            )
            .collect();
        // A concatenated layer's metadata is its parts'.
        let quantized = |layer: &str| -> bool {
            let has_metadata =
                |layer: &str| file.get(&format!("{prefix}{layer}.comfy_quant")).is_some();
            match concatenated.iter().find(|whole| whole.name == layer) {
                Some(whole) => whole.parts.iter().all(|part| has_metadata(part)),
                None => has_metadata(layer),
            }
        };
        for (name, &(dtype, shape)) in &described {
            if dtype == DType::I8 {
                let layer = name
                    .strip_suffix(".weight")
                    .ok_or_else(|| Error::new(format!("unexpected INT8 tensor {name}")))?;
                if !quantized(layer)
                    || shape.len() != 2
                    || !shape[1].is_multiple_of(256)
                    || described
                        .get(format!("{layer}.weight_scale").as_str())
                        .is_none_or(|&(scale_dtype, scale_shape)| {
                            scale_dtype != DType::F32
                                || scale_shape.iter().product::<usize>() != shape[0]
                        })
                {
                    return Err(Error::new(format!(
                        "{name}: expected per-output INT8 ConvRot scales and metadata"
                    )));
                }
            }
        }

        drop(described);
        Ok(Self {
            device,
            tensors,
            int4: HashMap::new(),
            loaded: RefCell::default(),
            absent,
            adapters: HashMap::new(),
            mapped: mapped_files,
            linear_precision: LinearPrecision::Fp32,
            attention_precision: AttentionPrecision::Fp32,
        })
    }

    /// A tensor on the device, whether it stays there or its unit was brought for this call.
    fn weight(&self, name: &str) -> Result<Weight> {
        self.weight_rows(name, &[]).map(|(weight, _)| weight)
    }

    fn weight_rows(&self, name: &str, keep: &[Range<usize>]) -> Result<(Weight, bool)> {
        if let Some(weight) = self.tensors.get(name) {
            return Ok((weight.clone(), false));
        }
        if let Some(matrix) = self.int4.get(name) {
            let weight = Weight {
                buffer: matrix.unpack(&self.device)?,
                shape: self.shape(name)?,
                dtype: DType::I8,
            };
            return Ok((weight, false));
        }
        if let Some(loaded) = self.loaded.borrow().get(name) {
            let selected = loaded.rows.is_some();
            if loaded.rows.as_ref().is_some_and(|rows| rows != keep) {
                return Err(Error::new(format!(
                    "{name}: the loaded rows belong to a different shard"
                )));
            }
            return Ok((loaded.weight.clone(), selected));
        }
        Err(Error::new(match self.absent.contains_key(name) {
            true => format!("{name} is on the disk, and its unit is not on the device"),
            false => format!("missing tensor {name}"),
        }))
    }

    /// The type and shape of a tensor, wherever it is.
    fn describe(&self, name: &str) -> Option<(DType, Vec<usize>)> {
        self.tensors
            .get(name)
            .map(|weight| (weight.dtype, weight.shape.clone()))
            .or_else(|| self.absent.get(name).cloned())
    }

    /// Brings tensors of a unit read on the way to the device, until `unload_unit` takes them.
    pub(crate) fn load_unit(&self, tensors: Vec<(String, Loaded)>) {
        self.loaded.borrow_mut().extend(tensors);
    }

    /// A mapped slice is already counted in the whole file. A region view owns
    /// its prefix as well as its values, even when only the values are visible.
    pub(crate) fn region_reservation(&self, name: &str) -> Option<usize> {
        let loaded = self.loaded.borrow();
        let allocation = &loaded.get(name)?.weight.buffer.0;
        allocation.mapped.is_none().then_some(allocation.reserved)
    }

    pub(crate) fn unload_unit<'a>(&self, names: impl IntoIterator<Item = &'a str>) {
        let mut loaded = self.loaded.borrow_mut();
        for name in names {
            loaded.remove(name);
        }
    }

    /// Whether a layer's weights are INT8, which is what an exchanged block input reaches.
    pub fn is_int8(&self, name: &str) -> bool {
        self.describe(&format!("{name}.weight"))
            .is_some_and(|(dtype, _)| dtype == DType::I8)
    }

    pub(crate) fn check_rank_projection(
        &self,
        name: &str,
        inputs: usize,
        outputs: usize,
    ) -> Result<()> {
        // The exchanged buffer has the model's stride. A newly added patch can
        // introduce a gate with no base weight against which to check it.
        if !self
            .describe(&format!("{name}.weight"))
            .is_some_and(|(dtype, shape)| {
                dtype == DType::I8 && shape == [outputs, inputs] && inputs.is_multiple_of(256)
            })
        {
            return Err(Error::new(format!(
                "{name}: shared INT8 attention projections require a [{outputs}, {inputs}] weight"
            )));
        }
        for field in ["weight_scale", "bias"] {
            let key = format!("{name}.{field}");
            let Some((dtype, shape)) = self.describe(&key) else {
                if field == "bias" {
                    continue;
                }
                return Err(Error::new(format!("missing tensor {key}")));
            };
            let valid = match field {
                "weight_scale" => dtype == DType::F32,
                _ => matches!(dtype, DType::F32 | DType::F16 | DType::BF16),
            };
            if !valid || shape.first() != Some(&outputs) || !shape[1..].iter().all(|&n| n == 1) {
                return Err(Error::new(format!(
                    "{key}: expected one value per output row"
                )));
            }
        }
        Ok(())
    }

    pub(crate) fn can_stack_rows(&self, name: &str, rows: usize) -> bool {
        if !matches!(
            self.linear_precision,
            LinearPrecision::Int8 | LinearPrecision::Fp16
        ) {
            return false;
        }
        let Some((DType::I8, shape)) = self.describe(&format!("{name}.weight")) else {
            return false;
        };
        let [outputs, cols] = shape.as_slice() else {
            return false;
        };
        if !crate::ops::product_fits(rows, *outputs, *cols, self.linear_precision) {
            return false;
        }
        match self.adapters.get(name) {
            None => true,
            Some(Adapter::Fp32 { .. }) => false,
            Some(Adapter::Fp16 { rank, .. }) => *rank <= i32::MAX as usize / rows,
        }
    }

    /// Whether a layer's weights are FP16, which `linear_fp16` reads as they are.
    pub(crate) fn is_half(&self, name: &str) -> bool {
        self.describe(&format!("{name}.weight"))
            .is_some_and(|(dtype, _)| dtype == DType::F16)
    }

    /// `linear` of a layer with FP16 weights on the matrix units, its input rounded to FP16.
    pub(crate) fn linear_fp16(&self, x: &Array, name: &str) -> Result<Array> {
        let (w, bias) = self.fp16_projection(name, x.cols)?;
        x.pack(Packing::Plain, LinearPrecision::Fp16)?.product_half(
            &w.buffer,
            w.shape[0],
            bias.as_ref(),
        )
    }

    /// `linear_fp16` of rows already packed plain for FP16 by `add_norm_pack_fp16`.
    pub(crate) fn linear_fp16_prepacked(&self, packed: &PackedRows, name: &str) -> Result<Array> {
        let (w, bias) = self.fp16_projection(name, packed.cols())?;
        packed.product_half(&w.buffer, w.shape[0], bias.as_ref())
    }

    /// The picture VAE's fused QKV projection on plain FP16 rows, or None when the device,
    /// weights or shapes need the separate projection and attention pass.
    pub(crate) fn picture_qkv(
        &self,
        packed: &PackedRows,
        name: &str,
        angles: &Array,
        tiles: usize,
        epsilon: f32,
    ) -> Result<Option<crate::ops::AttentionInputs>> {
        let (w, bias) = self.fp16_projection(name, packed.cols())?;
        packed.picture_qkv(&w.buffer, w.shape[0], bias.as_ref(), angles, tiles, epsilon)
    }

    fn fp16_projection(&self, name: &str, inputs: usize) -> Result<(Weight, Option<Array>)> {
        let w = self.weight(&format!("{name}.weight"))?;
        if w.dtype != DType::F16 || w.shape.len() != 2 || w.shape[1] != inputs {
            return Err(Error::new(format!(
                "{name}: an FP16 product needs FP16 weights of the input's width"
            )));
        }
        let bias = format!("{name}.bias");
        let bias = if self.contains(&bias) {
            Some(self.vector(&bias)?)
        } else {
            None
        };
        Ok((w, bias))
    }

    /// `linear_fp16` of SwiGLU of `x`'s two halves, fusing the gate into `pack_linear_input`.
    pub(crate) fn linear_fp16_gated(&self, x: &Array, name: &str) -> Result<Array> {
        let w = self.weight(&format!("{name}.weight"))?;
        if w.dtype != DType::F16 || w.shape.len() != 2 || w.shape[1].checked_mul(2) != Some(x.cols)
        {
            return Err(Error::new(format!(
                "{name}: a gated FP16 product needs FP16 weights of half the input's width"
            )));
        }
        let bias = format!("{name}.bias");
        let bias = if self.contains(&bias) {
            Some(self.vector(&bias)?)
        } else {
            None
        };
        x.pack(Packing::GatedPlain, LinearPrecision::Fp16)?
            .product_half(&w.buffer, w.shape[0], bias.as_ref())
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name) || self.absent.contains_key(name)
    }

    /// Prepack audio convolution matrices once, directly on the GPU, replacing their originals.
    pub fn prepare_audio_convolutions(&mut self) -> Result<()> {
        for (name, weight) in &mut self.tensors {
            if !name.ends_with(".weight") || weight.shape.len() != 3 {
                continue;
            }

            let transpose = name.starts_with("decoder.ups.");
            let (inputs, outputs, kernel) = if transpose {
                (weight.shape[0], weight.shape[1], weight.shape[2])
            } else {
                (weight.shape[1], weight.shape[0], weight.shape[2])
            };

            let packed = Array::empty(&self.device, outputs * kernel, inputs)?;
            self.device.run(
                "audio_reorder_weight",
                &[&weight.buffer, &packed.buffer],
                &[
                    packed.len() as u32,
                    inputs as u32,
                    outputs as u32,
                    kernel as u32,
                    transpose as u32,
                    dtype_code(weight.dtype)?,
                ],
                packed.len(),
                false,
            )?;
            weight.buffer = packed.buffer;
            weight.dtype = DType::F32;
        }

        Ok(())
    }

    /// The rows `ids` of an embedding table.
    pub(crate) fn embedding_of(&self, w: &Weight, ids: &[u32]) -> Result<Array> {
        if w.shape.len() != 2 || ids.is_empty() || ids.iter().any(|&i| i as usize >= w.shape[0]) {
            return Err(Error::new("invalid embedding indices".into()));
        }

        let bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_ne_bytes()).collect();
        let indices = self.device.alloc(bytes.len(), Some(&bytes))?;
        let out = Array::empty(&self.device, ids.len(), w.shape[1])?;
        self.device.run(
            "embedding",
            &[&w.buffer, &indices, &out.buffer],
            &[out.len() as u32, out.cols as u32, dtype_code(w.dtype)?],
            out.len(),
            false,
        )?;
        Ok(out)
    }

    pub fn shape(&self, name: &str) -> Result<Vec<usize>> {
        self.describe(name)
            .map(|(_, shape)| shape)
            .ok_or_else(|| Error::new(format!("missing tensor {name}")))
    }

    pub fn array(&self, name: &str) -> Result<Array> {
        self.weight(name)?.array(&self.device)
    }

    pub(crate) fn half_weight(&self, layer: &str) -> Result<(Buffer, usize)> {
        let weight = self.weight(&format!("{layer}.weight"))?;
        let [outputs, _, ..] = weight.shape.as_slice() else {
            return Err(Error::new(format!("{layer}: expected a matrix weight")));
        };
        // Even an FP16 view would keep the vision tower's entire source region alive.
        Ok((weight.half_copy(&self.device, 1.0)?, *outputs))
    }

    /// Both precisions at once, refused as the two setters refuse them.
    pub(crate) fn set_precision(
        &mut self,
        (linear, attention): (LinearPrecision, AttentionPrecision),
    ) -> Result<()> {
        if matches!(linear, LinearPrecision::Fp16 | LinearPrecision::Int8)
            && !self.device.supports_tensor_ops()
        {
            return Err(Error::new(
                "low-precision Metal products require macOS 26 and Apple silicon".into(),
            ));
        }
        self.set_attention_precision(attention)?;
        self.linear_precision = linear;
        Ok(())
    }

    /// FP16 attention runs on the matrix units, so a device without them refuses it here rather
    /// than quietly running FP32.
    pub fn set_attention_precision(&mut self, precision: AttentionPrecision) -> Result<()> {
        if precision.on_matrix_units() && !self.device.supports_tensor_ops() {
            return Err(Error::new(
                "FP16 Metal attention requires macOS 26 and Apple silicon".into(),
            ));
        }
        self.attention_precision = precision;
        Ok(())
    }

    pub fn vector(&self, name: &str) -> Result<Array> {
        let a = self.array(name)?;
        a.reshape(1, a.len())
    }

    pub fn host(&self, name: &str) -> Result<Tensor> {
        Ok(Tensor::new(self.shape(name)?, self.array(name)?.to_f32()?))
    }

    pub fn linear(&self, x: &Array, name: &str) -> Result<Array> {
        if self.linear_precision != LinearPrecision::Fp32
            && self.is_int8(name)
            && matches!(
                self.adapters.get(name),
                Some(Adapter::Fp16 {
                    rotated: Some(_),
                    ..
                })
            )
        {
            return self.linear_prepacked(
                &x.pack(Packing::Rotate, self.linear_precision)?,
                None,
                name,
            );
        }
        let key = format!("{name}.weight");
        let w = self.weight(&key)?;
        if w.shape.len() < 2 || w.shape[1..].iter().product::<usize>() != x.cols {
            return Err(Error::new(format!("{name}: linear input shape mismatch")));
        }

        let bias = format!("{name}.bias");
        let bias = if self.contains(&bias) {
            Some(self.vector(&bias)?)
        } else {
            None
        };
        // An FP16 adapter's up projection is left to the product, which runs it a tile at a time.
        let (addend, lora) = match self.adapters.get(name) {
            None => (None, None),
            Some(Adapter::Fp16 { down, up, rank, .. }) => (
                None,
                Some(Lora {
                    mid: x.linear_half(down, *rank)?,
                    up,
                }),
            ),
            Some(adapter) => (Some(adapter.apply(x)?), None),
        };

        if w.dtype == DType::I8 {
            let scales = self.vector(&format!("{name}.weight_scale"))?;
            let finish = Finish {
                scales: Some(&scales),
                bias: bias.as_ref(),
                addend,
                lora,
                swiglu: None,
            };
            return if self.linear_precision == LinearPrecision::Fp32 {
                finish.apply(x.rotate()?.linear_packed(&w.buffer, w.shape[0], w.dtype)?)
            } else {
                x.rotate_linear_int8(&w.buffer, w.shape[0], self.linear_precision, finish)
            };
        }

        let result = if w.dtype != DType::F32 {
            x.linear_packed(&w.buffer, w.shape[0], w.dtype)?
        } else {
            x.linear(&self.array(&key)?)?
        };
        Finish {
            scales: None,
            bias: bias.as_ref(),
            addend,
            lora,
            swiglu: None,
        }
        .apply(result)
    }

    /// Whether a layer carries an adapter whose down projection reads the layer's input as it
    /// is, rather than the rows its product reads.
    pub fn adapter_reads_rows(&self, name: &str) -> bool {
        matches!(
            self.adapters.get(name),
            Some(Adapter::Fp32 { .. } | Adapter::Fp16 { rotated: None, .. })
        )
    }

    /// `linear` of rows `add_norm_pack` packed for a ConvRot layer. An adapter's down projection
    /// reads `normed`, the same rows before their rotation.
    pub(crate) fn linear_prepacked(
        &self,
        packed: &crate::ops::PackedRows,
        normed: Option<&Array>,
        name: &str,
    ) -> Result<Array> {
        self.project_prepacked(packed, normed, name, None)
    }

    /// Returns None when the input or weights need a separate projection and attention pass.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qkv_prepacked(
        &self,
        packed: &PackedRows,
        normed: Option<&Array>,
        name: &str,
        layout: QkvLayout,
        norms: (&Array, &Array),
        epsilon: f32,
        angles: Option<&Array>,
    ) -> Result<Option<crate::ops::AttentionInputs>> {
        let Some(inner) = packed.fused_qkv_width(layout) else {
            return Ok(None);
        };
        if self.linear_precision != LinearPrecision::Int8
            || matches!(self.adapters.get(name), Some(Adapter::Fp32 { .. }))
        {
            return Ok(None);
        }
        let w = self.weight(&format!("{name}.weight"))?;
        if w.dtype != DType::I8 || w.shape != [3 * inner, packed.cols()] {
            return Ok(None);
        }
        let bias = format!("{name}.bias");
        let bias = if self.contains(&bias) {
            Some(self.vector(&bias)?)
        } else {
            None
        };
        let lora = match (self.adapters.get(name), normed) {
            (None, _) => None,
            (
                Some(Adapter::Fp16 {
                    up,
                    rank,
                    rotated: Some(rotated),
                    ..
                }),
                _,
            ) => {
                let (down, scales) = rotated.as_weight()?;
                let finish = Finish {
                    scales: Some(&scales),
                    ..Finish::default()
                };
                Some(Lora {
                    mid: packed.product(down, *rank, finish)?,
                    up,
                })
            }
            (Some(Adapter::Fp16 { down, up, rank, .. }), Some(x)) => Some(Lora {
                mid: x.linear_half(down, *rank)?,
                up,
            }),
            (Some(Adapter::Fp16 { .. }), None) => {
                return Err(Error::new(format!(
                    "{name}: an adapter needs the rows before their rotation"
                )));
            }
            (Some(Adapter::Fp32 { .. }), _) => return Ok(None),
        };
        let scales = self.vector(&format!("{name}.weight_scale"))?;
        packed
            .qkv_attention_inputs(
                &w.buffer,
                layout,
                norms,
                epsilon,
                angles,
                Finish {
                    scales: Some(&scales),
                    bias: bias.as_ref(),
                    addend: None,
                    lora,
                    swiglu: None,
                },
            )
            .map(Some)
    }

    pub(crate) fn mlp_prepacked(
        &self,
        packed: &PackedRows,
        normed: Option<&Array>,
        prefix: &str,
    ) -> Result<Array> {
        let first = format!("{prefix}.mlp.fc1");
        let second = format!("{prefix}.mlp.fc2");
        if self.linear_precision == LinearPrecision::Int8
            && !matches!(self.adapters.get(&first), Some(Adapter::Fp32 { .. }))
            && SwiGlu::fits(self.shape(&format!("{first}.weight"))?[0])
        {
            let gated = self.project_prepacked(packed, normed, &first, Some(SwiGlu::Halves))?;
            self.linear(&gated, &second)
        } else {
            let expanded = self.linear_prepacked(packed, normed, &first)?;
            self.linear_gated(&expanded, &second)
        }
    }

    fn project_prepacked(
        &self,
        packed: &PackedRows,
        normed: Option<&Array>,
        name: &str,
        swiglu: Option<SwiGlu>,
    ) -> Result<Array> {
        let w = self.weight(&format!("{name}.weight"))?;
        if w.dtype != DType::I8 {
            return Err(Error::new(format!(
                "{name}: packed rows reach INT8 layers only"
            )));
        }
        let bias = format!("{name}.bias");
        let bias = if self.contains(&bias) {
            Some(self.vector(&bias)?)
        } else {
            None
        };
        let (addend, lora) = match (self.adapters.get(name), normed) {
            (None, _) => (None, None),
            (
                Some(Adapter::Fp16 {
                    up,
                    rank,
                    rotated: Some(rotated),
                    ..
                }),
                _,
            ) => {
                let (down, scales) = rotated.as_weight()?;
                let finish = Finish {
                    scales: Some(&scales),
                    ..Finish::default()
                };
                (
                    None,
                    Some(Lora {
                        mid: packed.product(down, *rank, finish)?,
                        up,
                    }),
                )
            }
            (Some(Adapter::Fp16 { down, up, rank, .. }), Some(x)) => (
                None,
                Some(Lora {
                    mid: x.linear_half(down, *rank)?,
                    up,
                }),
            ),
            (Some(adapter), Some(x)) => (Some(adapter.apply(x)?), None),
            (Some(_), None) => {
                return Err(Error::new(format!(
                    "{name}: an adapter needs the rows before their rotation"
                )));
            }
        };
        let scales = self.vector(&format!("{name}.weight_scale"))?;
        packed.product(
            &w.buffer,
            w.shape[0],
            Finish {
                scales: Some(&scales),
                bias: bias.as_ref(),
                addend,
                lora,
                swiglu,
            },
        )
    }

    /// SwiGLU of checkpoint-ordered layer `name` applied to `x`, pairing gate and up halves inside
    /// the INT8 product when supported rather than reordering the weights on load.
    pub(crate) fn linear_swiglu(&self, x: &Array, name: &str) -> Result<Array> {
        match self.fused_swiglu(x, name)? {
            Some(gated) => Ok(gated),
            None => self.linear(x, name)?.swiglu(),
        }
    }

    pub(crate) fn fused_swiglu(&self, x: &Array, name: &str) -> Result<Option<Array>> {
        if !self.can_fuse_swiglu(name, x.rows, x.cols) {
            return Ok(None);
        }
        let packed = x.pack(Packing::Rotate, self.linear_precision)?;
        self.project_prepacked(&packed, None, name, Some(SwiGlu::Halves))
            .map(Some)
    }

    fn can_fuse_swiglu(&self, name: &str, rows: usize, cols: usize) -> bool {
        self.linear_precision == LinearPrecision::Int8
            && self.can_stack_rows(name, rows)
            && !self.adapter_reads_rows(name)
            && cols.is_multiple_of(256)
            && self
                .describe(&format!("{name}.weight"))
                .is_some_and(|(_, shape)| {
                    shape.len() == 2 && shape[1] == cols && SwiGlu::fits(shape[0])
                })
    }

    /// `linear_swiglu` of rows packed for the layer, pairing gate and up halves inside the INT8
    /// product when supported.
    pub(crate) fn linear_swiglu_prepacked(
        &self,
        packed: &crate::ops::PackedRows,
        normed: Option<&Array>,
        name: &str,
    ) -> Result<Array> {
        if self.linear_precision == LinearPrecision::Int8
            && !matches!(self.adapters.get(name), Some(Adapter::Fp32 { .. }))
            && SwiGlu::fits(self.shape(&format!("{name}.weight"))?[0])
        {
            self.project_prepacked(packed, normed, name, Some(SwiGlu::Halves))
        } else {
            self.linear_prepacked(packed, normed, name)?.swiglu()
        }
    }

    /// `linear` of SwiGLU of `x`, an MLP's gate and up halves side by side. A ConvRot layer
    /// without an adapter takes SwiGLU as it packs its input, so the gated rows are never written
    /// out; an adapter needs them, and takes the separate passes.
    pub fn linear_gated(&self, x: &Array, name: &str) -> Result<Array> {
        if !self.is_int8(name)
            || self.adapter_reads_rows(name)
            || self.linear_precision == LinearPrecision::Fp32
        {
            return self.linear(&x.swiglu()?, name);
        }
        if self.adapters.contains_key(name) {
            return self.linear_prepacked(
                &x.pack(Packing::GatedRotate, self.linear_precision)?,
                None,
                name,
            );
        }
        let w = self.weight(&format!("{name}.weight"))?;
        if w.shape.len() < 2 || 2 * w.shape[1..].iter().product::<usize>() != x.cols {
            return Err(Error::new(format!("{name}: linear input shape mismatch")));
        }

        let bias = format!("{name}.bias");
        let bias = if self.contains(&bias) {
            Some(self.vector(&bias)?)
        } else {
            None
        };
        let scales = self.vector(&format!("{name}.weight_scale"))?;
        x.swiglu_rotate_linear_int8(
            &w.buffer,
            w.shape[0],
            self.linear_precision,
            Finish {
                scales: Some(&scales),
                bias: bias.as_ref(),
                addend: None,
                lora: None,
                swiglu: None,
            },
        )
    }

    /// `linear` for an input another rank has already rotated and quantized, which is how a
    /// block's input crosses the wire. Neither is done again: the rotation is in the bytes, and
    /// quantizing a second time would not give them back.
    ///
    /// `keep` names ranges of the weight's output rows, laid out in the order given, and an empty
    /// one is the whole weight. A rank that attends a few of a block's heads needs a few of its
    /// projection's outputs, and the rest would be computed and then dropped. That waste does not
    /// shrink as a rank's share shrinks, so at one head out of fifty-six it is nearly the whole
    /// product.
    pub fn linear_quantized(
        &self,
        input: &crate::Buffer,
        scales: &Array,
        rows: usize,
        name: &str,
        keep: &[Range<usize>],
    ) -> Result<Array> {
        let key = format!("{name}.weight");
        let (w, selected) = self.weight_rows(&key, keep)?;
        if w.dtype != DType::I8 {
            return Err(Error::new(format!(
                "{name}: an exchanged input reaches INT8 layers only"
            )));
        }
        let cols = w.shape[1..].iter().product::<usize>();
        let outputs = w.shape[0];
        let kept: usize = keep.iter().map(|range| range.len()).sum();
        if !selected
            && keep
                .iter()
                .any(|range| range.start > range.end || range.end > outputs)
        {
            return Err(Error::new(format!("{name}: outputs outside the weight")));
        }

        let taken = if selected || keep.is_empty() {
            None
        } else {
            Some(gather_rows(&self.device, &w.buffer, cols, keep)?)
        };
        let (weight, outputs) = match &taken {
            Some(buffer) => (buffer, kept),
            None => (&w.buffer, outputs),
        };
        // A LoRA's down projection runs on the rows this rank was handed, so the rows suffice. The
        // up projection answers one column per output, so it is cut the way the weight was.
        let cut_up;
        let (addend, lora) = match self.adapters.get(name) {
            None => (None, None),
            // FP32 weights are rotated to meet the rows: the product of two rotated sides is the
            // product of the unrotated pair.
            Some(Adapter::Fp32 { down, up, scale }) => (
                Some(
                    Array::from_quantized(&self.device, input, scales, rows, cols)?
                        .linear(&down.rotate()?)?
                        .linear(&self.kept_up(up, keep)?)?
                        .unary(0, *scale)?,
                ),
                None,
            ),
            // FP16 weights stay as they are and the rows are rotated back instead: ConvRot's
            // Hadamard transform is symmetric and orthogonal, so it undoes itself. The up
            // projection is left to the product, which runs it a tile at a time.
            Some(Adapter::Fp16 { down, up, rank, .. }) => {
                let up = if keep.is_empty() {
                    up
                } else {
                    cut_up = gather_rows(&self.device, up, rank * 2, keep)?;
                    &cut_up
                };
                let mid = Array::from_quantized(&self.device, input, scales, rows, cols)?
                    .rotate()?
                    .linear_half(down, *rank)?;
                (None, Some(Lora { mid, up }))
            }
        };
        let bias = format!("{name}.bias");
        let bias = if self.contains(&bias) {
            Some(self.kept_vector(&bias, keep)?)
        } else {
            None
        };
        let weight_scales = self.kept_vector(&format!("{name}.weight_scale"), keep)?;
        Array::linear_quantized(
            &self.device,
            input,
            scales,
            weight,
            rows,
            cols,
            outputs,
            self.linear_precision,
            Finish {
                scales: Some(&weight_scales),
                bias: bias.as_ref(),
                addend,
                lora,
                swiglu: None,
            },
        )
    }

    /// `vector`, cut to `keep` the way the weight beside it was. An empty `keep` is the whole of
    /// it, which is the answer `vector` gives.
    fn kept_vector(&self, name: &str, keep: &[Range<usize>]) -> Result<Array> {
        let (weight, selected) = self.weight_rows(name, keep)?;
        let array = weight.array(&self.device)?;
        let whole = array.reshape(1, array.len())?;
        if selected || keep.is_empty() {
            return Ok(whole);
        }
        let kept: usize = keep.iter().map(|range| range.len()).sum();
        let out = Array::empty(&self.device, 1, kept)?;
        let mut written = 0;
        for range in keep {
            out.buffer
                .copy_range(&whole.buffer, range.start * 4, written * 4, range.len() * 4)?;
            written += range.len();
        }
        Ok(out)
    }

    /// An adapter's up projection cut to `keep`. It answers one row per output, the same way the
    /// weight does, so the same contiguous gather serves.
    fn kept_up(&self, up: &Array, keep: &[Range<usize>]) -> Result<Array> {
        if keep.is_empty() {
            return Ok(up.clone());
        }
        let kept: usize = keep.iter().map(|range| range.len()).sum();
        let buffer = gather_rows(&self.device, &up.buffer, up.cols * 4, keep)?;
        Ok(Array {
            buffer,
            rows: kept,
            cols: up.cols,
        })
    }

    pub fn norm(&self, x: &Array, name: &str, epsilon: f32) -> Result<Array> {
        let bias = format!("{name}.bias");
        let mut y = x.norm(
            &self.vector(&format!("{name}.weight"))?,
            epsilon,
            self.contains(&bias),
        )?;
        if self.contains(&bias) {
            y = y.add(&self.vector(&bias)?)?;
        }

        Ok(y)
    }

    /// Replaces a tensor with `file`'s of the same name, or adds it, which is how a patch changes
    /// a model.
    pub(crate) fn replace(
        &mut self,
        name: &str,
        file: &SafeTensors,
        info: &TensorInfo,
    ) -> Result<()> {
        self.check_replacement(name, info)?;
        let weight = Weight::load(&self.device, file, info)?;
        self.int4.remove(name);
        self.tensors.insert(name.to_owned(), weight);
        Ok(())
    }

    /// Adds `values` as an FP32 tensor of `shape`, or replaces the one of that name.
    pub(crate) fn insert_f32(
        &mut self,
        name: &str,
        shape: Vec<usize>,
        values: &[f32],
    ) -> Result<()> {
        let rows = if shape.len() >= 2 { shape[0] } else { 1 };
        let array = Array::from_f32(&self.device, rows, values.len() / rows, values)?;
        self.tensors.insert(
            name.to_owned(),
            Weight {
                buffer: array.buffer,
                shape,
                dtype: DType::F32,
            },
        );
        Ok(())
    }

    /// Lets go of a tensor kept on the device.
    pub(crate) fn remove(&mut self, name: &str) {
        self.tensors.remove(name);
    }

    /// `replace` for a tensor of a unit read on the way, which reads the new one from then on.
    pub(crate) fn replace_absent(&mut self, name: &str, info: &TensorInfo) -> Result<()> {
        self.check_replacement(name, info)?;
        self.tensors.remove(name);
        self.absent
            .insert(name.to_owned(), (info.dtype, info.shape.clone()));
        Ok(())
    }

    fn check_replacement(&self, name: &str, info: &TensorInfo) -> Result<()> {
        dtype_code(info.dtype)?;
        if let Some((dtype, shape)) = self.describe(name)
            && (dtype != info.dtype || shape != info.shape)
        {
            return Err(Error::new(format!(
                "{name} in the patch does not match the checkpoint's"
            )));
        }
        if info.dtype == DType::I8 && (info.shape.len() != 2 || !info.shape[1].is_multiple_of(256))
        {
            return Err(Error::new(format!(
                "{name}: expected an INT8 ConvRot weight"
            )));
        }
        Ok(())
    }

    /// `norm` followed by `modulate`, in one pass for an RMS norm.
    pub(crate) fn norm_modulate(
        &self,
        x: &Array,
        name: &str,
        epsilon: f32,
        (m, rows): (&Array, &crate::ops::RowMap),
        shift: usize,
        scale: usize,
    ) -> Result<Array> {
        if self.contains(&format!("{name}.bias")) {
            return self.norm(x, name, epsilon)?.modulate(m, rows, shift, scale);
        }
        x.norm_modulate(
            &self.vector(&format!("{name}.weight"))?,
            epsilon,
            m,
            rows,
            shift,
            scale,
        )
    }

    /// Adds the LoRA layers of `file` as adapters and returns how many there are.
    pub fn add_lora(&mut self, file: &SafeTensors, strength: f32) -> Result<usize> {
        if !strength.is_finite() {
            return Err(Error::new("LoRA strength must be finite".into()));
        }

        let tensor_ops = self.device.supports_tensor_ops();
        let mut pending = Vec::new();
        const PREFIX: &str = "diffusion_model.";
        for info in file.tensors() {
            let Some(layer) = info
                .name
                .strip_prefix(PREFIX)
                .and_then(|name| name.strip_suffix(".lora_A.weight"))
            else {
                continue;
            };

            let get = |name: &str| {
                file.get(name)
                    .ok_or_else(|| Error::new(format!("missing LoRA tensor {name}")))
            };
            let down = info;
            let up = get(&format!("{PREFIX}{layer}.lora_B.weight"))?;
            let alpha_info = get(&format!("{PREFIX}{layer}.alpha"))?;
            let shape = self.shape(&format!("{layer}.weight"))?;
            if down.shape.len() != 2
                || up.shape.len() != 2
                || shape.len() != 2
                || down.shape[0] == 0
                || down.shape[1] != shape[1]
                || up.shape != [shape[0], down.shape[0]]
                || crate::streaming::checked_elements(&alpha_info.shape) != Some(1)
            {
                return Err(Error::new(format!("LoRA does not fit {layer}")));
            }

            if self.adapters.contains_key(layer) {
                return Err(Error::new(format!("{layer} already has a LoRA")));
            }

            let convrot = self.is_int8(layer) && shape[1].is_multiple_of(256);
            let plan = Adapter::plan(down, up, tensor_ops, convrot)?;
            pending.push((layer, alpha_info, plan));
        }

        let mut specs = Vec::with_capacity(pending.len());
        for (layer, alpha_info, plan) in pending {
            let alpha = Tensor::load(file, alpha_info).map_err(Error::new)?;
            if alpha.data.len() != 1 || !alpha.data[0].is_finite() {
                return Err(Error::new(format!("LoRA does not fit {layer}")));
            }
            let scale = strength * alpha.data[0] / plan.rank as f32;
            specs.push((layer, scale, plan));
        }

        let adapters = crate::streaming::read_chunks(
            &self.device,
            file,
            &specs,
            |(_, _, plan)| {
                if plan.stageable {
                    vec![plan.down, plan.up]
                } else {
                    Vec::new()
                }
            },
            |(_, _, plan)| plan.output_bytes,
            |(_, _, plan)| plan.rotation_scratch,
            |(layer, scale, plan), batch| {
                Ok((
                    (*layer).to_owned(),
                    Adapter::load_staged(&self.device, file, *scale, plan, batch)?,
                ))
            },
        )?;

        let count = adapters.len();
        self.adapters.extend(adapters);
        Ok(count)
    }
}

/// `keep`, ranges of `source`'s rows of `row_bytes` each, copied out end to end. The rows of one
/// range are contiguous, so this is one copy per range rather than one per row.
fn gather_rows(
    device: &crate::Device,
    source: &crate::Buffer,
    row_bytes: usize,
    keep: &[Range<usize>],
) -> Result<crate::Buffer> {
    let kept: usize = keep.iter().map(|range| range.len()).sum();
    let out = device.alloc(kept * row_bytes, None)?;
    let mut written = 0;
    for range in keep {
        out.copy_range(
            source,
            range.start * row_bytes,
            written * row_bytes,
            range.len() * row_bytes,
        )?;
        written += range.len();
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unloaded_gate(inputs: usize, outputs: usize) -> Weights {
        Weights {
            device: Device::new().unwrap(),
            tensors: HashMap::new(),
            int4: HashMap::new(),
            loaded: RefCell::default(),
            absent: HashMap::from([
                ("gate.weight".into(), (DType::I8, vec![outputs, inputs])),
                ("gate.weight_scale".into(), (DType::F32, vec![outputs, 1])),
            ]),
            adapters: HashMap::new(),
            mapped: Vec::new(),
            linear_precision: LinearPrecision::Fp32,
            attention_precision: AttentionPrecision::Fp32,
        }
    }

    #[test]
    fn swiglu_fusion_requires_both_ungated_halves_to_fit() {
        let mut w = unloaded_gate(5120, 51200);
        assert!(!w.can_fuse_swiglu("gate", 47, 5120));
        w.linear_precision = LinearPrecision::Int8;
        assert!(w.can_fuse_swiglu("gate", 41943, 5120));
        assert!(!w.can_fuse_swiglu("gate", 41944, 5120));
        assert!(!w.can_fuse_swiglu("gate", 47, 256));
    }

    #[test]
    fn rank_projection_checks_unloaded_patch_shapes_before_exchange() {
        let mut w = unloaded_gate(512, 384);
        w.check_rank_projection("gate", 512, 384).unwrap();
        assert!(w.check_rank_projection("gate", 768, 384).is_err());
        assert!(w.check_rank_projection("gate", 512, 256).is_err());
        w.absent.insert("gate.bias".into(), (DType::F16, vec![384]));
        w.check_rank_projection("gate", 512, 384).unwrap();
        for key in ["gate.bias", "gate.weight_scale"] {
            for shape in [vec![383], vec![384, 2], vec![1, 384], vec![]] {
                w.absent.insert(key.into(), (DType::F32, shape));
                assert!(w.check_rank_projection("gate", 512, 384).is_err(), "{key}");
            }
            w.absent.remove(key);
        }
        assert!(w.check_rank_projection("gate", 512, 384).is_err());
    }

    #[test]
    fn projection_sizes_fit_the_indices_used_by_the_product() {
        let long = 33_024 * 65_536;
        let short = 256 * 65_536;
        assert!(Adapter::check_sizes(short, long, true).is_err());
        assert!(Adapter::check_sizes(long, short, true).is_err());
        assert!(Adapter::check_sizes(short, long, false).is_ok());
        assert!(Adapter::check_sizes(i32::MAX as usize, short, true).is_ok());
    }

    #[test]
    fn reads_standalone_weights_into_shared_storage() {
        let device = Device::new().unwrap();
        let path = std::env::temp_dir().join(format!("mmh3-upload-{}", std::process::id()));
        let values = (0..crate::PAGE / 4 + 1)
            .map(|n| n as f32 - 17.5)
            .collect::<Vec<_>>();
        mmh3_core::safetensors::write_f32(
            &path,
            &[("a", &[values.len()], &values), ("b", &[1], &[-0.0])],
            &[],
        )
        .unwrap();
        let file = SafeTensors::open(&path).unwrap();
        for info in file.tensors() {
            let weight = Weight::floating(&device, &file, info).unwrap();
            assert_eq!(weight.shape, info.shape);
            assert_eq!(weight.dtype, info.dtype);
            assert_eq!(weight.buffer.to_bytes().unwrap(), file.data(info));
        }
        let mut info = file.get("a").unwrap().clone();
        info.dtype = DType::I8;
        assert!(Weight::floating(&device, &file, &info).is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn half_copies_release_the_source_and_match_expansion() {
        let device = Device::new().unwrap();
        for dtype in [DType::F16, DType::BF16, DType::F32, DType::I8] {
            let data = [0x00, 0x80, 0x3f, 0x3f, 0xc1, 0x81, 0x21, 0x40];
            let weight = Weight {
                dtype,
                shape: vec![2, 4 / dtype.size_in_bytes()],
                buffer: device.alloc(data.len(), Some(&data)).unwrap(),
            };
            let expected = weight.array(&device).unwrap().to_half().unwrap();
            let copy = weight.half_copy(&device, 1.0).unwrap();
            assert!(!std::sync::Arc::ptr_eq(&weight.buffer.0, &copy.0));
            assert_eq!(
                copy.to_bytes().unwrap(),
                expected.to_bytes().unwrap(),
                "{dtype}"
            );
        }
    }

    #[test]
    fn adapter_weights_round_once_after_scaling() {
        use mmh3_core::numeric::{bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16};
        let device = Device::new().unwrap();
        let values = [
            -0.0f32,
            1.000_488_3,
            -0.000_000_119_209_29,
            -5.125,
            0.333_333_34,
            1.002_6,
        ];
        for dtype in [DType::F32, DType::BF16, DType::F16] {
            let mut data = Vec::new();
            let floats = values.map(|value| match dtype {
                DType::F32 => {
                    data.extend(value.to_le_bytes());
                    value
                }
                DType::F16 => {
                    let bits = f32_to_f16(value);
                    data.extend(bits.to_le_bytes());
                    f16_to_f32(bits)
                }
                DType::BF16 => {
                    let bits = f32_to_bf16(value);
                    data.extend(bits.to_le_bytes());
                    bf16_to_f32(bits)
                }
                _ => unreachable!(),
            });
            let weight = Weight {
                dtype,
                buffer: device.alloc(data.len(), Some(&data)).unwrap(),
                shape: vec![2, 3],
            };
            for scale in [1.0, -0.75, 0.3125] {
                let expected: Vec<u8> = floats
                    .iter()
                    .flat_map(|v| f32_to_f16(v * scale).to_le_bytes())
                    .collect();
                let got = weight
                    .scaled_half(&device, scale)
                    .unwrap()
                    .to_bytes()
                    .unwrap();
                assert_eq!(got, expected, "{dtype} with scale {scale}");
            }
        }
    }

    #[test]
    fn a_concatenated_layer_takes_every_tensor_of_its_parts() {
        let path = std::env::temp_dir().join(format!("mmh3-concatenated-{}", std::process::id()));
        let weight = [0.0; 6];
        let bias = [0.0; 2];
        mmh3_core::safetensors::write_f32(
            &path,
            &[
                ("model.a.weight", &[2, 3], &weight),
                ("model.a.bias", &[2], &bias),
                ("model.b.weight", &[2, 3], &weight),
                ("model.b.bias", &[2], &bias),
                ("model.c.weight", &[2, 3], &weight),
            ],
            &[],
        )
        .unwrap();
        let file = SafeTensors::open(&path).unwrap();
        let layer = |parts: &[&str]| Concatenated {
            name: "ab".into(),
            parts: parts.iter().map(|&part| part.into()).collect(),
        };

        let tensors = layer(&["a", "b"]).tensors(&file, "model.").unwrap();
        let shapes: Vec<(&str, &[usize])> = tensors
            .iter()
            .map(|(name, _, shape)| (name.as_str(), shape.as_slice()))
            .collect();
        assert_eq!(shapes, [("ab.bias", &[4][..]), ("ab.weight", &[4, 3][..])]);
        assert!(layer(&["a", "c"]).tensors(&file, "model.").is_err());
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn int8_convrot_matches_explicit_regular_hadamard_product() {
        let device = Device::new().unwrap();
        let rows = 3;
        let inputs = 512;
        let outputs = 5;
        let x: Vec<f32> = (0..rows * inputs)
            .map(|i| ((i * 13 % 97) as f32 - 48.0) / 31.0)
            .collect();
        let weight: Vec<i8> = (0..inputs * outputs)
            .map(|i| ((i * 7 % 255) as i32 - 127) as i8)
            .collect();
        let scales = [0.001, 0.02, 0.0, 0.003, 0.004];
        let mut tensors = HashMap::new();
        tensors.insert(
            "linear.weight".into(),
            Weight {
                buffer: device
                    .alloc(
                        weight.len(),
                        Some(&weight.iter().map(|&v| v as u8).collect::<Vec<_>>()),
                    )
                    .unwrap(),
                shape: vec![outputs, inputs],
                dtype: DType::I8,
            },
        );
        tensors.insert(
            "linear.weight_scale".into(),
            Weight {
                buffer: Array::from_f32(&device, 1, outputs, &scales)
                    .unwrap()
                    .buffer,
                shape: vec![outputs],
                dtype: DType::F32,
            },
        );
        let mut w = Weights {
            device: device.clone(),
            tensors,
            int4: HashMap::new(),
            loaded: RefCell::default(),
            absent: HashMap::new(),
            adapters: HashMap::new(),
            mapped: Vec::new(),
            linear_precision: LinearPrecision::Fp32,
            attention_precision: AttentionPrecision::Fp32,
        };

        let actual = w
            .linear(
                &Array::from_f32(&device, rows, inputs, &x).unwrap(),
                "linear",
            )
            .unwrap()
            .to_f32()
            .unwrap();
        // Independent dense H256 matrix: a radix-4 digit of row XOR column equal to 3
        // contributes a minus sign. Two groups exercise the transform boundary.
        for row in 0..rows {
            let rotated: Vec<f64> = (0..inputs)
                .map(|out| {
                    (0..256)
                        .map(|col| {
                            let bits = (out % 256) ^ col;
                            let negatives = (0..4)
                                .filter(|shift| (bits >> (2 * shift)) & 3 == 3)
                                .count();
                            x[row * inputs + out / 256 * 256 + col] as f64
                                * if negatives % 2 == 0 { 1.0 } else { -1.0 }
                        })
                        .sum::<f64>()
                        / 16.0
                })
                .collect();
            for out in 0..outputs {
                let expected = rotated
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| v * weight[out * inputs + i] as f64)
                    .sum::<f64>()
                    * scales[out] as f64;
                let got = actual[row * outputs + out] as f64;
                assert!(
                    (got - expected).abs() < 2e-4,
                    "{row}/{out}: {got} != {expected}"
                );
            }
        }

        if device.supports_tensor_ops() {
            // LoRA must still use the original (unrotated, unquantized) activation.
            // Both roads of the adapter: FP32, and FP16 weights on the matrix units.
            let down: Vec<f32> = (0..inputs).map(|i| (i % 7) as f32 / 100.0).collect();
            let up = [0.5, -0.2, 0.1, 0.0, 1.0];
            let cases = [
                (LinearPrecision::Fp16, true),
                (LinearPrecision::Int8, true),
                (LinearPrecision::MpsFp16, true),
                (LinearPrecision::Int8, false),
            ];
            for (precision, half) in cases {
                w.adapters.insert(
                    "linear".into(),
                    Adapter::new(
                        &device,
                        (&down, 1, inputs),
                        (&up, outputs, 1),
                        0.7,
                        half,
                        false,
                    )
                    .unwrap(),
                );
                w.linear_precision = precision;
                assert_eq!(
                    w.can_stack_rows("linear", rows * 2),
                    half && precision != LinearPrecision::MpsFp16
                );
                assert!(!w.can_stack_rows("linear", i32::MAX as usize / inputs + 1));
                let got = w
                    .linear(
                        &Array::from_f32(&device, rows, inputs, &x).unwrap(),
                        "linear",
                    )
                    .unwrap()
                    .to_f32()
                    .unwrap();
                let mut error = 0.0;
                let mut norm = 0.0;

                for r in 0..rows {
                    let hidden: f64 = (0..inputs)
                        .map(|k| x[r * inputs + k] as f64 * down[k] as f64)
                        .sum();
                    for n in 0..outputs {
                        let expected = actual[r * outputs + n] as f64 + hidden * up[n] as f64 * 0.7;
                        error += (got[r * outputs + n] as f64 - expected).powi(2);
                        norm += expected.powi(2);
                        assert!(got[r * outputs + n].is_finite());
                    }
                }

                let relative = (error / norm).sqrt();
                assert!(
                    relative
                        < if precision == LinearPrecision::Int8 {
                            0.03
                        } else {
                            0.002
                        },
                    "{precision:?} ConvRot + LoRA (FP16 adapter {half}) relative L2 {relative}"
                );
            }

            // An exchanged input arrives rotated and quantized, and a rank may want a few of the
            // outputs. The FP16 adapter rotates the rows back where the FP32 one rotates its
            // weights, and the two must agree, whole or cut.
            use crate::shard::WholeExchange;
            use mmh3_core::shard::{Exchange, Region};
            let mut exchange = WholeExchange::new(&device);
            let region = exchange.region(Region::Normalized, rows * inputs).unwrap();
            let scales = region
                .write_quantized(0, &Array::from_f32(&device, rows, inputs, &x).unwrap())
                .unwrap();
            w.linear_precision = LinearPrecision::Int8;
            for keep in [vec![], vec![1..2, 3..5]] {
                let mut answers = Vec::new();
                for half in [false, true] {
                    w.adapters.insert(
                        "linear".into(),
                        Adapter::new(
                            &device,
                            (&down, 1, inputs),
                            (&up, outputs, 1),
                            0.7,
                            half,
                            false,
                        )
                        .unwrap(),
                    );
                    answers.push(
                        w.linear_quantized(region.buffer(), &scales, rows, "linear", &keep)
                            .unwrap()
                            .to_f32()
                            .unwrap(),
                    );
                }
                let largest = answers[0].iter().fold(0.0f32, |m, v| m.max(v.abs()));
                for (a, b) in answers[0].iter().zip(&answers[1]) {
                    assert!(
                        (a - b).abs() <= largest * 2e-3,
                        "exchanged LoRA, keep {keep:?}: FP32 {a} against FP16 {b}"
                    );
                }
            }
        }
    }

    #[test]
    fn adapter_weights_round_after_scaling() {
        use mmh3_core::numeric::{f16_to_f32, f32_to_f16};
        let device = Device::new().unwrap();
        let values: Vec<_> = (0..=u16::MAX)
            .map(f16_to_f32)
            .map(|v| if v.is_finite() { v } else { 1.0004883 })
            .collect();
        let weights = (values.as_slice(), 256, 256);
        for scale in [1.0, -0.375, 1.125] {
            let Adapter::Fp16 { down, up, .. } =
                Adapter::new(&device, weights, weights, scale, true, false).unwrap()
            else {
                unreachable!()
            };
            for (buffer, factor) in [(down, 1.0), (up, scale)] {
                let bytes = buffer.to_bytes().unwrap();
                assert_eq!(bytes.len(), 2 * values.len());
                for (&pair, &value) in bytes.as_chunks::<2>().0.iter().zip(&values) {
                    assert_eq!(
                        u16::from_le_bytes(pair),
                        f32_to_f16(value * factor),
                        "{value} at scale {factor}",
                    );
                }
            }
        }
    }

    /// What an adapter adds, alone: the layer with it less the layer without it, over several
    /// tiles of the product and a rank that is not a whole tile, on every road.
    #[test]
    fn a_lora_adds_what_its_two_products_make() {
        let tensor_ops = Device::new().unwrap().supports_tensor_ops();
        // The down projection on the packed rows, rotated INT8 weights and all, is further from
        // the FP64 product than the one on the rows as they are.
        check_lora(
            1.0,
            &[
                (LinearPrecision::Fp32, false, false, 3e-3),
                (LinearPrecision::MpsFp16, false, false, 3e-3),
                (LinearPrecision::MpsFp16, tensor_ops, false, 3e-3),
                (LinearPrecision::Fp16, tensor_ops, false, 3e-3),
                (LinearPrecision::Int8, tensor_ops, false, 3e-3),
                (LinearPrecision::Fp16, tensor_ops, tensor_ops, 1e-2),
                (LinearPrecision::Int8, tensor_ops, tensor_ops, 2e-2),
            ],
        );
    }

    /// A LoRA whose down projection and whose additions pass FP16's largest value, as the rows of
    /// a late block's MLP can make them, still adds what it makes when the product takes it in.
    #[test]
    fn a_lora_adds_down_projections_past_the_range_of_fp16() {
        let tensor_ops = Device::new().unwrap().supports_tensor_ops();
        check_lora(
            1e5,
            &[
                (LinearPrecision::Fp16, tensor_ops, tensor_ops, 1e-2),
                (LinearPrecision::Int8, tensor_ops, tensor_ops, 2e-2),
            ],
        );
    }

    /// Checks each road's LoRA against the FP64 products, on rows `magnitude` times the size of
    /// a block's.
    fn check_lora(magnitude: f32, roads: &[(LinearPrecision, bool, bool, f64)]) {
        let device = Device::new().unwrap();
        let (rows, inputs, outputs, rank) = (200, 512, 130, 24);
        let x: Vec<f32> = (0..rows * inputs)
            .map(|i| ((i * 13 % 97) as f32 - 48.0) / 31.0 * magnitude)
            .collect();
        let weight: Vec<u8> = (0..inputs * outputs)
            .map(|i| ((i * 7 % 255) as i32 - 127) as i8 as u8)
            .collect();
        let scales: Vec<f32> = (0..outputs).map(|i| 0.001 + i as f32 * 1e-5).collect();
        // Weights with no period, as a trained LoRA's have: rotating a periodic row gathers it
        // into a few large values, which INT8 then rounds coarsely.
        let noise = |i: usize, seed: u64| {
            let mut z = (i as u64 + seed).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            z = (z ^ (z >> 31)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            ((z >> 40) % 2001) as f32 / 1000.0 - 1.0
        };
        let down: Vec<f32> = (0..rank * inputs).map(|i| noise(i, 1) / 4.0).collect();
        let up: Vec<f32> = (0..outputs * rank).map(|i| noise(i, 2) / 4.0).collect();
        let mut tensors = HashMap::new();
        tensors.insert(
            "linear.weight".into(),
            Weight {
                buffer: device.alloc(weight.len(), Some(&weight)).unwrap(),
                shape: vec![outputs, inputs],
                dtype: DType::I8,
            },
        );
        tensors.insert(
            "linear.weight_scale".into(),
            Weight {
                buffer: Array::from_f32(&device, 1, outputs, &scales)
                    .unwrap()
                    .buffer,
                shape: vec![outputs],
                dtype: DType::F32,
            },
        );
        let mut w = Weights {
            device: device.clone(),
            tensors,
            int4: HashMap::new(),
            loaded: RefCell::default(),
            absent: HashMap::new(),
            adapters: HashMap::new(),
            mapped: Vec::new(),
            linear_precision: LinearPrecision::Fp32,
            attention_precision: AttentionPrecision::Fp32,
        };
        let input = Array::from_f32(&device, rows, inputs, &x).unwrap();
        let expected: Vec<f64> = (0..rows)
            .flat_map(|r| {
                let hidden: Vec<f64> = (0..rank)
                    .map(|k| {
                        (0..inputs)
                            .map(|i| x[r * inputs + i] as f64 * down[k * inputs + i] as f64)
                            .sum()
                    })
                    .collect();
                let up = &up;
                (0..outputs).map(move |n| {
                    (0..rank)
                        .map(|k| hidden[k] * up[n * rank + k] as f64 * 0.5)
                        .sum::<f64>()
                })
            })
            .collect();
        let largest = expected.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let largest_mid = (0..rows * rank).fold(0.0f64, |m, i| {
            let (r, k) = (i / rank, i % rank);
            let mid: f64 = (0..inputs)
                .map(|j| x[r * inputs + j] as f64 * down[k * inputs + j] as f64)
                .sum();
            m.max(mid.abs())
        });
        if magnitude > 1.0 {
            assert!(
                largest_mid > 65504.0,
                "a down projection of {largest_mid} fits in FP16"
            );
        }

        let tensor_ops = device.supports_tensor_ops();
        for &(precision, half, rotated, tolerance) in roads {
            if matches!(precision, LinearPrecision::Fp16 | LinearPrecision::Int8) && !tensor_ops {
                continue;
            }
            w.linear_precision = precision;
            w.adapters.clear();
            let without = w.linear(&input, "linear").unwrap().to_f32().unwrap();
            w.adapters.insert(
                "linear".into(),
                Adapter::new(
                    &device,
                    (&down, rank, inputs),
                    (&up, outputs, rank),
                    0.5,
                    half,
                    rotated,
                )
                .unwrap(),
            );
            let with = w.linear(&input, "linear").unwrap().to_f32().unwrap();
            for (index, want) in expected.iter().enumerate() {
                let got = (with[index] - without[index]) as f64;
                assert!(
                    (got - want).abs() <= largest * tolerance,
                    "{precision:?}, FP16 adapter {half}, rotated {rotated}: at {index} the LoRA \
                     added {got}, not {want}"
                );
            }
        }
    }

    /// ConvRot's Hadamard transform is symmetric as well as orthogonal, so it undoes itself. An
    /// FP16 LoRA leans on that to take back the rows an exchange delivers rotated.
    #[test]
    fn convrot_undoes_itself() {
        let device = Device::new().unwrap();
        let values: Vec<f32> = (0..3 * 512)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 7.0)
            .collect();
        let twice = Array::from_f32(&device, 3, 512, &values)
            .unwrap()
            .rotate()
            .unwrap()
            .rotate()
            .unwrap()
            .to_f32()
            .unwrap();
        for (a, b) in values.iter().zip(&twice) {
            assert!((a - b).abs() < 1e-5, "{a} came back as {b}");
        }
    }

    #[test]
    fn batched_add_lora_matches_single_adapter_load() {
        let device = Device::new().unwrap();
        let rank = 64;
        let inputs = 256;
        let outputs = 32;
        let down: Vec<f32> = (0..rank * inputs)
            .map(|i| ((i * 19 % 89) as f32 - 44.0) / 37.0)
            .collect();
        let up: Vec<f32> = (0..outputs * rank)
            .map(|i| ((i * 23 % 83) as f32 - 41.0) / 41.0)
            .collect();
        let path = std::env::temp_dir().join(format!("mmh3-lora-batch-{}", std::process::id()));
        mmh3_core::safetensors::write_f32(
            &path,
            &[
                ("diffusion_model.a.lora_A.weight", &[rank, inputs], &down),
                ("diffusion_model.a.lora_B.weight", &[outputs, rank], &up),
                ("diffusion_model.a.alpha", &[], &[rank as f32]),
                ("diffusion_model.b.lora_A.weight", &[rank, inputs], &down),
                ("diffusion_model.b.lora_B.weight", &[outputs, rank], &up),
                ("diffusion_model.b.alpha", &[], &[rank as f32 * 0.5]),
            ],
            &[],
        )
        .unwrap();
        let file = SafeTensors::open(&path).unwrap();
        let weight_a = vec![1u8; outputs * inputs];
        let scales_a = vec![0.01f32; outputs];
        let weight_b = vec![0.02f32; outputs * inputs];
        let mut tensors = HashMap::new();
        tensors.insert(
            "a.weight".into(),
            Weight {
                buffer: device.alloc(weight_a.len(), Some(&weight_a)).unwrap(),
                shape: vec![outputs, inputs],
                dtype: DType::I8,
            },
        );
        tensors.insert(
            "a.weight_scale".into(),
            Weight {
                buffer: Array::from_f32(&device, 1, outputs, &scales_a)
                    .unwrap()
                    .buffer,
                shape: vec![outputs],
                dtype: DType::F32,
            },
        );
        tensors.insert(
            "b.weight".into(),
            Weight {
                buffer: Array::from_f32(&device, outputs, inputs, &weight_b)
                    .unwrap()
                    .buffer,
                shape: vec![outputs, inputs],
                dtype: DType::F32,
            },
        );
        let mut weights = Weights {
            device: device.clone(),
            tensors,
            int4: HashMap::new(),
            loaded: RefCell::default(),
            absent: HashMap::new(),
            adapters: HashMap::new(),
            mapped: Vec::new(),
            linear_precision: if device.supports_tensor_ops() {
                LinearPrecision::Int8
            } else {
                LinearPrecision::Fp32
            },
            attention_precision: AttentionPrecision::Fp32,
        };
        assert_eq!(weights.add_lora(&file, 1.0).unwrap(), 2);

        let x_data: Vec<f32> = (0..4 * inputs).map(|i| (i % 17) as f32 * 0.05).collect();
        let x = Array::from_f32(&device, 4, inputs, &x_data).unwrap();
        let got_a = weights.linear(&x, "a").unwrap().buffer.to_bytes().unwrap();
        let got_b = weights.linear(&x, "b").unwrap().buffer.to_bytes().unwrap();

        for (layer, scale, convrot) in [("a", 1.0, true), ("b", 0.5, false)] {
            let down_info = file
                .get(&format!("diffusion_model.{layer}.lora_A.weight"))
                .unwrap();
            let up_info = file
                .get(&format!("diffusion_model.{layer}.lora_B.weight"))
                .unwrap();
            let expected =
                Adapter::load(&device, &file, down_info, up_info, scale, convrot).unwrap();
            weights.adapters.insert(layer.to_owned(), expected);
        }
        assert_eq!(
            got_a,
            weights.linear(&x, "a").unwrap().buffer.to_bytes().unwrap()
        );
        assert_eq!(
            got_b,
            weights.linear(&x, "b").unwrap().buffer.to_bytes().unwrap()
        );

        // Also verify unlinked-file fallback succeeds identically.
        std::fs::remove_file(&path).unwrap();
        weights.adapters.clear();
        assert_eq!(weights.add_lora(&file, 1.0).unwrap(), 2);
        assert_eq!(
            got_a,
            weights.linear(&x, "a").unwrap().buffer.to_bytes().unwrap()
        );
        assert_eq!(
            got_b,
            weights.linear(&x, "b").unwrap().buffer.to_bytes().unwrap()
        );
    }

    #[test]
    fn staged_f16_adapter_with_unit_scale_releases_staging_region() {
        let device = Device::new().unwrap();
        if !device.supports_tensor_ops() {
            return;
        }
        let rank = 64;
        let inputs = 256;
        let outputs = 32;
        let down: Vec<u8> = (0..rank * inputs)
            .flat_map(|i| f32_to_f16(((i * 19 % 89) as f32 - 44.0) / 37.0).to_le_bytes())
            .collect();
        let up: Vec<u8> = (0..outputs * rank)
            .flat_map(|i| f32_to_f16(((i * 23 % 83) as f32 - 41.0) / 41.0).to_le_bytes())
            .collect();
        let header = format!(
            "{{\"down\":{{\"dtype\":\"F16\",\"shape\":[{rank},{inputs}],\"data_offsets\":[0,{d}]}},\
              \"up\":{{\"dtype\":\"F16\",\"shape\":[{outputs},{rank}],\"data_offsets\":[{d},{end}]}}}}",
            d = down.len(),
            end = down.len() + up.len()
        );
        let path = std::env::temp_dir().join(format!("mmh3-lora-f16-{}", std::process::id()));
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(&down);
        bytes.extend_from_slice(&up);
        std::fs::write(&path, &bytes).unwrap();

        let file = SafeTensors::open(&path).unwrap();
        let down_info = file.get("down").unwrap();
        let up_info = file.get("up").unwrap();
        let plan = Adapter::plan(down_info, up_info, true, true).unwrap();
        let mut region = None;
        let staged = crate::streaming::read_chunks(
            &device,
            &file,
            &[()],
            |_| vec![down_info, up_info],
            |_| plan.output_bytes,
            |_| plan.rotation_scratch,
            |_, batch| {
                let batch = batch.expect("small F16 LoRA should stage");
                region = Some(batch.region());
                Adapter::load_staged(&device, &file, 1.0, &plan, Some(batch))
            },
        )
        .unwrap()
        .pop()
        .unwrap();
        device.synchronize().unwrap();
        assert!(
            crate::streaming::wait_region_unused(region.as_ref().unwrap()),
            "F16 scale=1.0 adapter must not pin the shared staging region"
        );

        let expected = Adapter::load(&device, &file, down_info, up_info, 1.0, true).unwrap();
        match (&staged, &expected) {
            (
                Adapter::Fp16 {
                    down: gd, up: gu, ..
                },
                Adapter::Fp16 {
                    down: ed, up: eu, ..
                },
            ) => {
                assert_eq!(gd.to_bytes().unwrap(), ed.to_bytes().unwrap());
                assert_eq!(gu.to_bytes().unwrap(), eu.to_bytes().unwrap());
            }
            _ => panic!("expected FP16 adapters on tensor-ops device"),
        }
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn mapped_int8_weight_loads_read_only_and_matches_region() {
        use std::io::Write;

        let path = std::env::temp_dir().join(format!(
            "mmh3-metal-mapped-readonly-{}.safetensors",
            std::process::id()
        ));
        struct TempFile(std::path::PathBuf);
        impl Drop for TempFile {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let mut output = std::fs::File::create_new(&path).unwrap();
        let _guard = TempFile(path.clone());
        let meta = br#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}"#;
        let mut header = format!(
            r#"{{"ff.w1.weight":{{"dtype":"I8","shape":[64,256],"data_offsets":[0,16384]}},
                "ff.w1.weight_scale":{{"dtype":"F32","shape":[64],"data_offsets":[16384,16640]}},
                "ff.w1.comfy_quant":{{"dtype":"U8","shape":[{}],"data_offsets":[16640,{}]}}}}"#,
            meta.len(),
            16640 + meta.len()
        );
        while !header.len().is_multiple_of(8) {
            header.push(' ');
        }
        output
            .write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        output.write_all(header.as_bytes()).unwrap();
        let weights: Vec<_> = (0..16384).map(|i| ((i * 13) % 251) as u8).collect();
        output.write_all(&weights).unwrap();
        for i in 1..=64 {
            output.write_all(&(i as f32 * 0.01).to_le_bytes()).unwrap();
        }
        output.write_all(meta).unwrap();
        drop(output);
        let original_file = std::fs::read(&path).unwrap();
        let file = SafeTensors::open(&path).unwrap();

        let mapped =
            Weights::load_concatenating_with_options(&file, "", |_| true, |_| false, &[], Some(0))
                .unwrap();
        assert_eq!(mapped.mapped.len(), 1);
        mapped.check_mapped_versions().unwrap();
        assert!(
            mapped.tensors["ff.w1.weight"]
                .buffer
                .copy_range(&mapped.tensors["ff.w1.weight_scale"].buffer, 0, 0, 4)
                .is_err(),
            "mapped weights must be read-only"
        );

        let region =
            Weights::load_concatenating_with_options(&file, "", |_| true, |_| false, &[], None)
                .unwrap();
        assert!(region.mapped.is_empty());
        assert_eq!(
            mapped.tensors["ff.w1.weight"].buffer.to_bytes().unwrap(),
            region.tensors["ff.w1.weight"].buffer.to_bytes().unwrap()
        );
        assert_eq!(
            mapped.tensors["ff.w1.weight_scale"]
                .buffer
                .to_f32()
                .unwrap(),
            region.tensors["ff.w1.weight_scale"]
                .buffer
                .to_f32()
                .unwrap()
        );
        assert_eq!(std::fs::read(&path).unwrap(), original_file);
    }

    fn tensor_info(name: &str, dtype: DType, shape: &[usize]) -> TensorInfo {
        TensorInfo {
            name: name.to_owned(),
            dtype,
            shape: shape.to_vec(),
            data_range: 0..0,
        }
    }

    #[test]
    fn adapter_plans_validate_headers_and_preserve_staging_formats() {
        let down = tensor_info("down", DType::F16, &[64, 512]);
        let up = tensor_info("up", DType::F16, &[32, 64]);
        let plan = Adapter::plan(&down, &up, true, true).unwrap();
        assert_eq!(plan.rank, 64);
        assert_eq!(plan.outputs, 32);
        assert_eq!(
            plan.output_bytes,
            (64 * 512 + 32 * 64) * 2 + 64 * 512 + 4 * 64
        );
        assert_eq!(plan.rotation_scratch, 0);
        assert_eq!(plan.staging_bytes, plan.output_bytes);
        assert!(plan.stageable);

        let split_down = tensor_info("split", DType::F32, &[16, 256]);
        let split_up = tensor_info("split_up", DType::F32, &[8, 16]);
        let split = Adapter::plan(&split_down, &split_up, true, true).unwrap();
        assert_eq!(split.rotation_scratch, 16 * 256 * 8);
        assert_eq!(
            split.staging_bytes,
            split.output_bytes + split.rotation_scratch
        );

        let unpaged = Adapter::plan(&down, &up, false, true).unwrap();
        assert!(!unpaged.stageable);
        assert_eq!(unpaged.output_bytes, plan.output_bytes);

        let unsupported_down = tensor_info("down", DType::I8, &[64, 512]);
        let unsupported_up = tensor_info("up", DType::I8, &[32, 64]);
        let plan = Adapter::plan(&unsupported_down, &unsupported_up, true, false).unwrap();
        assert!(!plan.stageable);

        // Past i32::MAX is too large for FP16 staging but valid for FP32.
        let big_down = tensor_info("down", DType::F16, &[32768, 65536]);
        let big_up = tensor_info("up", DType::F16, &[1, 32768]);
        assert!(Adapter::plan(&big_down, &big_up, true, false).is_err());
        let plan = Adapter::plan(&big_down, &big_up, false, false).unwrap();
        assert_eq!(plan.output_bytes, (32768 * 65536 + 32768) * 2);
        assert!(!plan.stageable);

        let huge_down = tensor_info("down", DType::F16, &[65536, 65536]);
        let huge_up = tensor_info("up", DType::F16, &[1, 65536]);
        assert!(Adapter::plan(&huge_down, &huge_up, false, false).is_err());
        let overflow_down = tensor_info("down", DType::F16, &[usize::MAX, 2]);
        let overflow_up = tensor_info("up", DType::F16, &[1, usize::MAX]);
        assert!(Adapter::plan(&overflow_down, &overflow_up, true, false).is_err());
        let zero_down = tensor_info("down", DType::F16, &[0, 512]);
        let zero_up = tensor_info("up", DType::F16, &[32, 0]);
        assert!(Adapter::plan(&zero_down, &zero_up, true, false).is_err());
        let not_matrix = tensor_info("down", DType::F16, &[64]);
        assert!(Adapter::plan(&not_matrix, &up, true, false).is_err());
    }

    fn write_lora_file(
        label: &str,
        entries: &[(&str, DType, &[usize], &[u8])],
    ) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!("mmh3-lora-{label}-{}", std::process::id()));
        let mut header = String::from("{");
        let mut data = Vec::new();
        for (index, &(name, dtype, shape, bytes)) in entries.iter().enumerate() {
            if index > 0 {
                header.push(',');
            }
            let start = data.len();
            data.extend_from_slice(bytes);
            let end = data.len();
            let dimensions = shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            header.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"{}\",\"shape\":[{dimensions}],\"data_offsets\":[{start},{end}]}}",
                dtype.name(),
            ));
        }
        header.push('}');
        let mut file = Vec::new();
        file.extend_from_slice(&(header.len() as u64).to_le_bytes());
        file.extend_from_slice(header.as_bytes());
        file.extend_from_slice(&data);
        std::fs::write(&path, &file).unwrap();
        path
    }

    #[test]
    fn add_lora_checks_alpha_shape_before_loading_and_preserves_dtype_errors() {
        let device = Device::new().unwrap();
        let values = vec![0.0f32; 12];
        let mut tensors = HashMap::new();
        tensors.insert(
            "a.weight".into(),
            Weight {
                buffer: Array::from_f32(&device, 3, 4, &values).unwrap().buffer,
                shape: vec![3, 4],
                dtype: DType::F32,
            },
        );
        let mut weights = Weights {
            device: device.clone(),
            tensors,
            int4: HashMap::new(),
            loaded: RefCell::default(),
            absent: HashMap::new(),
            adapters: HashMap::new(),
            mapped: Vec::new(),
            linear_precision: LinearPrecision::Fp32,
            attention_precision: AttentionPrecision::Fp32,
        };

        // Wrong alpha shape and unsupported alpha dtype: the header shape must be
        // rejected before Tensor::load would report the dtype.
        let wrong_alpha = write_lora_file(
            "alpha-shape",
            &[
                (
                    "diffusion_model.a.lora_A.weight",
                    DType::F32,
                    &[2, 4],
                    &[0u8; 32],
                ),
                (
                    "diffusion_model.a.lora_B.weight",
                    DType::F32,
                    &[3, 2],
                    &[0u8; 24],
                ),
                ("diffusion_model.a.alpha", DType::I8, &[2], &[0u8; 2]),
            ],
        );
        let file = SafeTensors::open(&wrong_alpha).unwrap();
        let error = weights.add_lora(&file, 1.0).unwrap_err();
        assert!(error.to_string().contains("LoRA does not fit a"), "{error}");
        std::fs::remove_file(&wrong_alpha).unwrap();

        // A valid unsupported matrix format reaches the single loader rather than
        // being rejected as a shape or planned into staging.
        let unsupported = write_lora_file(
            "unsupported-matrix",
            &[
                (
                    "diffusion_model.a.lora_A.weight",
                    DType::I8,
                    &[2, 4],
                    &[0u8; 8],
                ),
                (
                    "diffusion_model.a.lora_B.weight",
                    DType::I8,
                    &[3, 2],
                    &[0u8; 6],
                ),
                (
                    "diffusion_model.a.alpha",
                    DType::F32,
                    &[],
                    &1.0f32.to_le_bytes(),
                ),
            ],
        );
        let file = SafeTensors::open(&unsupported).unwrap();
        let error = weights.add_lora(&file, 1.0).unwrap_err();
        assert!(error.to_string().contains("unsupported dtype"), "{error}");
        std::fs::remove_file(&unsupported).unwrap();
    }
}

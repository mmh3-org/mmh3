//! The product layout shared by the video encoder and the latent upscaler.

use crate::{
    Buffer, Device, Error, Result,
    model::Weight,
    ops::{Array, dtype_code},
    streaming::{Batch, read_chunks},
};
use mmh3_core::numeric::f32_to_f16;
use mmh3_core::safetensors::{DType, SafeTensors, TensorInfo};
use mmh3_core::tensor::Tensor;

pub(crate) const CHANNEL_CHUNK: usize = 16;
pub(crate) const PRODUCT_TILE: usize = 128;

pub(crate) struct Convolution {
    pub weight: Buffer,
    pub bias: Buffer,
    pub inputs: usize,
    pub outputs: usize,
    pub kernel: usize,
    pub taps: usize,
}

impl Convolution {
    pub fn centred(device: &Device, file: &SafeTensors, name: &str) -> Result<Self> {
        let plan = Self::plan(file, name, None)?;
        Self::load_planned(device, file, &plan, None)
    }

    #[cfg(test)]
    pub fn causal(device: &Device, file: &SafeTensors, name: &str, taps: usize) -> Result<Self> {
        let plan = Self::plan(file, name, Some(taps))?;
        Self::load_planned(device, file, &plan, None)
    }

    /// Loads `names` in parallel chunks from `file` into packed FP16 convolution weights,
    /// falling back to per-tensor loading when the staging region does not fit in memory.
    pub fn load_many(
        device: &Device,
        file: &SafeTensors,
        names: &[String],
        causal_taps: Option<usize>,
    ) -> Result<Vec<Self>> {
        let plans = names
            .iter()
            .map(|name| Self::plan(file, name, causal_taps))
            .collect::<Result<Vec<_>>>()?;
        read_chunks(
            device,
            file,
            &plans,
            |plan| {
                if plan.stageable {
                    vec![plan.weight]
                } else {
                    Vec::new()
                }
            },
            |plan| plan.output_bytes,
            |_| 0,
            |plan, batch| Self::load_planned(device, file, plan, batch),
        )
    }

    fn plan<'a>(
        file: &'a SafeTensors,
        name: &str,
        causal_taps: Option<usize>,
    ) -> Result<ConvolutionPlan<'a>> {
        let weight = file
            .get(&format!("{name}.weight"))
            .ok_or_else(|| Error::new(format!("missing tensor {name}.weight")))?;
        let bias = file.get(&format!("{name}.bias"));
        Self::plan_tensors(name, weight, bias, causal_taps)
    }

    fn plan_tensors<'a>(
        name: &str,
        weight: &'a TensorInfo,
        bias: Option<&'a TensorInfo>,
        causal_taps: Option<usize>,
    ) -> Result<ConvolutionPlan<'a>> {
        let [outputs, sources, frames, kernel, width] = weight.shape[..] else {
            return Err(Error::new(format!("{name} is not a Conv3d")));
        };
        let bias = bias.ok_or_else(|| Error::new(format!("missing tensor {name}.bias")))?;
        if kernel != width
            || !matches!(kernel, 1 | 3)
            || crate::streaming::checked_elements(&bias.shape) != Some(outputs)
            || (causal_taps.is_none() && frames != kernel)
        {
            return Err(Error::new(format!("{name}: unsupported convolution shape")));
        }

        // An encoder of still images only reads the last temporal plane. A pointwise
        // shortcut has just one plane even when the encoder keeps all the taps of a clip.
        let taps = causal_taps.unwrap_or(frames).min(frames);
        if crate::streaming::checked_elements(&weight.shape)
            .is_none_or(|count| count == 0 || count > u32::MAX as usize)
            || taps == 0
        {
            return Err(Error::new(format!(
                "{name}: empty or oversized convolution"
            )));
        }
        let too_large = || Error::new(format!("{name}: convolution too large for Metal"));
        let inputs = sources
            .checked_next_multiple_of(CHANNEL_CHUNK)
            .ok_or_else(too_large)?;
        let kernel_area = kernel.checked_mul(kernel).ok_or_else(too_large)?;
        let columns = taps.checked_mul(kernel_area).ok_or_else(too_large)?;
        let count = outputs
            .checked_mul(inputs)
            .and_then(|count| count.checked_mul(columns))
            .ok_or_else(too_large)?;
        if count > i32::MAX as usize {
            return Err(too_large());
        }
        let output_bytes = count.checked_mul(2).ok_or_else(too_large)?;
        let taps_per_channel = frames.checked_mul(kernel_area).ok_or_else(too_large)?;
        Ok(ConvolutionPlan {
            weight,
            bias,
            outputs,
            sources,
            inputs,
            kernel,
            taps,
            taps_per_channel,
            columns,
            count,
            output_bytes,
            stageable: matches!(weight.dtype, DType::F32 | DType::F16 | DType::BF16),
        })
    }

    fn load_planned(
        device: &Device,
        file: &SafeTensors,
        plan: &ConvolutionPlan<'_>,
        batch: Option<&Batch>,
    ) -> Result<Self> {
        let info = plan.weight;
        let bias = plan.bias;
        let raw = match batch {
            Some(batch) if plan.stageable => Some(batch.wrap(device, info)?),
            _ if crate::streaming::fits(info.byte_count().saturating_add(plan.output_bytes))? => {
                Some(Weight::floating(device, file, info)?.buffer)
            }
            _ => None,
        };
        let weight = if let Some(raw) = raw {
            let weight = device.alloc(plan.output_bytes, None)?;
            device.run(
                "pack_convolution_weight",
                &[&raw, &weight],
                &[
                    plan.count as u32,
                    dtype_code(info.dtype)?,
                    plan.sources as u32,
                    plan.inputs as u32,
                    plan.taps_per_channel as u32,
                    plan.columns as u32,
                ],
                plan.count,
                false,
            )?;
            weight
        } else {
            // When only the packed weights fit, transpose directly into their
            // final FP16 layout on the host, leaving padded channels zero.
            let raw = Tensor::load(file, info).map_err(Error::new)?;
            let mut data = vec![0u8; plan.output_bytes];
            for (row, taps) in raw.data.chunks_exact(plan.taps_per_channel).enumerate() {
                let output = row / plan.sources;
                let channel = row % plan.sources;
                for (tap, &value) in taps[plan.taps_per_channel - plan.columns..]
                    .iter()
                    .enumerate()
                {
                    let index = ((output * plan.columns + tap) * plan.inputs + channel) * 2;
                    data[index..index + 2].copy_from_slice(&f32_to_f16(value).to_le_bytes());
                }
            }
            device.alloc(data.len(), Some(&data))?
        };
        let bias = Tensor::load(file, bias).map_err(Error::new)?;
        Ok(Self {
            weight,
            bias: Array::from_f32(device, 1, plan.outputs, &bias.data)?.buffer,
            inputs: plan.inputs,
            outputs: plan.outputs,
            kernel: plan.kernel,
            taps: plan.taps,
        })
    }
}

struct ConvolutionPlan<'a> {
    weight: &'a TensorInfo,
    bias: &'a TensorInfo,
    outputs: usize,
    sources: usize,
    inputs: usize,
    kernel: usize,
    taps: usize,
    taps_per_channel: usize,
    columns: usize,
    count: usize,
    output_bytes: usize,
    stageable: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use mmh3_core::safetensors::write_f32;

    #[test]
    fn one_frame_uses_the_correct_temporal_plane_for_each_padding() {
        let device = Device::new().unwrap();
        if !device.supports_tensor_ops() {
            return;
        }
        let mut weights = vec![0.0f32; 27 * CHANNEL_CHUNK];
        for t in 0..3 {
            weights[(t * 9 + 4) * CHANNEL_CHUNK] = (1 << t) as f32;
        }
        let w = Array::from_f32(&device, 1, weights.len(), &weights)
            .unwrap()
            .to_half()
            .unwrap();
        let bias = Array::from_f32(&device, 1, 1, &[0.5]).unwrap();
        for frames in [1, 3] {
            let rows = 2 * frames * 9;
            let mut values = vec![0.0; rows * CHANNEL_CHUNK];
            for r in 0..rows {
                values[r * CHANNEL_CHUNK] = (r / 9 + 1) as f32;
            }
            let x = Array::from_f32(&device, rows, CHANNEL_CHUNK, &values)
                .unwrap()
                .to_half()
                .unwrap();
            let y = device.alloc(rows * 2, None).unwrap();
            for centred in [false, true] {
                let f = frames as u32;
                device
                    .run(
                        "mpp_video_convolution",
                        &[&x, &w, &bias.buffer, &x, &y],
                        &[
                            rows as u32,
                            1,
                            CHANNEL_CHUNK as u32,
                            f,
                            3,
                            3,
                            f,
                            3,
                            3,
                            3,
                            3,
                            1,
                            1,
                            0,
                            u32::from(centred),
                        ],
                        1,
                        true,
                    )
                    .unwrap();
                let mut expected = Vec::new();
                for r in 0..rows {
                    let time = r / 9 % frames;
                    let mut value = 0.5;
                    for t in 0..3 {
                        let pos = (time + t) as isize - if centred { 1 } else { 2 };
                        if (0..frames as isize).contains(&pos) {
                            value += (r / 9 - time + pos as usize + 1) as f32 * (1 << t) as f32;
                        }
                    }
                    expected.extend(f32_to_f16(value).to_le_bytes());
                }
                assert_eq!(y.to_bytes().unwrap(), expected);
            }
        }
    }

    #[test]
    fn products_take_padded_channels_in_tap_order() {
        let path = std::env::temp_dir().join(format!("mmh3-convolution-{}", std::process::id()));
        let values: Vec<f32> = (0..2 * 3 * 27).map(|i| (i as f32 - 80.0) / 91.0).collect();
        write_f32(
            &path,
            &[
                ("layer.weight", &[2, 3, 3, 3, 3], &values),
                ("layer.bias", &[2], &[1.25, -0.5]),
                ("skip.weight", &[2, 3, 1, 1, 1], &values[..6]),
                ("skip.bias", &[2], &[0.0, 0.0]),
            ],
            &[],
        )
        .unwrap();
        let file = SafeTensors::open(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let device = Device::new().unwrap();
        for (layer, taps) in [
            (Convolution::centred(&device, &file, "layer").unwrap(), 3),
            (Convolution::causal(&device, &file, "layer", 1).unwrap(), 1),
            (Convolution::causal(&device, &file, "layer", 3).unwrap(), 3),
        ] {
            assert_eq!(layer.taps, taps);
            assert_eq!(layer.inputs, 16);
            assert_eq!(layer.bias.to_f32().unwrap(), [1.25, -0.5]);
            let mut expected = Vec::new();
            for out in 0..2 {
                for tap in (3 - taps) * 9..27 {
                    for channel in 0..16 {
                        let value = if channel < 3 {
                            values[(out * 3 + channel) * 27 + tap]
                        } else {
                            0.0
                        };
                        expected.extend(f32_to_f16(value).to_le_bytes());
                    }
                }
            }
            assert_eq!(layer.weight.to_bytes().unwrap(), expected);
        }
        let skip = Convolution::causal(&device, &file, "skip", 3).unwrap();
        assert_eq!(skip.taps, 1);
        assert_eq!(skip.weight.to_bytes().unwrap().len(), 2 * 16 * 2);
    }

    #[test]
    fn batched_convolutions_match_single_loads_on_disk() {
        let path =
            std::env::temp_dir().join(format!("mmh3-convolution-batch-{}", std::process::id()));
        let values: Vec<f32> = (0..2 * 3 * 27).map(|i| (i as f32 - 80.0) / 91.0).collect();
        write_f32(
            &path,
            &[
                ("layer.weight", &[2, 3, 3, 3, 3], &values),
                ("layer.bias", &[2], &[1.25, -0.5]),
                ("skip.weight", &[2, 3, 1, 1, 1], &values[..6]),
                ("skip.bias", &[2], &[0.25, -0.75]),
            ],
            &[],
        )
        .unwrap();
        let file = SafeTensors::open(&path).unwrap();
        let device = Device::new().unwrap();
        let names = vec!["layer".to_owned(), "skip".to_owned()];
        let batched = Convolution::load_many(&device, &file, &names, None).unwrap();
        let single_layer = Convolution::centred(&device, &file, "layer").unwrap();
        let single_skip = Convolution::centred(&device, &file, "skip").unwrap();
        assert_eq!(
            batched[0].weight.to_bytes().unwrap(),
            single_layer.weight.to_bytes().unwrap()
        );
        assert_eq!(
            batched[0].bias.to_bytes().unwrap(),
            single_layer.bias.to_bytes().unwrap()
        );
        assert_eq!(
            batched[1].weight.to_bytes().unwrap(),
            single_skip.weight.to_bytes().unwrap()
        );
        assert_eq!(
            batched[1].bias.to_bytes().unwrap(),
            single_skip.bias.to_bytes().unwrap()
        );
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn split_video_convolution_matches_across_partial_tiles() {
        let device = Device::new().unwrap();
        if !device.supports_tensor_ops() {
            return;
        }
        // Small exact integer inputs in FP16 so the CPU reference matches bit-for-bit across
        // all four 64x64 split quadrants, partial row/output tiles (72/143 rows, 19/65/131 cols),
        // residual addition, and both zero and reflect spatial padding.
        for (h, w, outputs, add_residual, zero_padding) in [
            (9usize, 8usize, 19usize, false, true),
            (13, 11, 65, true, false),
            (13, 11, 131, true, true),
        ] {
            let rows = h * w;
            let c = CHANNEL_CHUNK;
            let k = 9 * c;
            let x_vals: Vec<f32> = (0..rows * c)
                .map(|i| ((i * 5 + 3) % 7) as f32 - 3.0)
                .collect();
            let w_vals: Vec<f32> = (0..outputs * k)
                .map(|i| ((i * 7 + 1) % 5) as f32 - 2.0)
                .collect();
            let b_vals: Vec<f32> = (0..outputs).map(|i| (i % 9) as f32 - 4.0).collect();
            let r_vals: Vec<f32> = (0..rows * outputs)
                .map(|i| ((i * 3 + 2) % 7) as f32 - 3.0)
                .collect();
            let x = Array::from_f32(&device, rows, c, &x_vals)
                .unwrap()
                .to_half()
                .unwrap();
            let wt = Array::from_f32(&device, outputs, k, &w_vals)
                .unwrap()
                .to_half()
                .unwrap();
            let bias = Array::from_f32(&device, 1, outputs, &b_vals).unwrap();
            let res = Array::from_f32(&device, rows, outputs, &r_vals)
                .unwrap()
                .to_half()
                .unwrap();
            let y0 = device.alloc(rows * outputs * 2, None).unwrap();
            let y1 = device.alloc(rows * outputs * 2, None).unwrap();
            let tiles = rows.div_ceil(PRODUCT_TILE) * outputs.div_ceil(PRODUCT_TILE);
            let params = [
                rows as u32,
                outputs as u32,
                c as u32,
                1,
                h as u32,
                w as u32,
                1,
                h as u32,
                w as u32,
                3,
                1,
                1,
                1,
                u32::from(add_residual),
                u32::from(zero_padding),
            ];
            device
                .run(
                    "mpp_video_convolution",
                    &[&x, &wt, &bias.buffer, &res, &y0],
                    &params,
                    tiles,
                    true,
                )
                .unwrap();
            let mut expected = Vec::with_capacity(rows * outputs * 2);
            for py in 0..h {
                for px in 0..w {
                    let r = py * w + px;
                    for o in 0..outputs {
                        let mut acc = 0.0f32;
                        for ky in 0..3isize {
                            for kx in 0..3isize {
                                let sy = py as isize + ky - 1;
                                let sx = px as isize + kx - 1;
                                let (sy, sx, inside) = if zero_padding {
                                    let inside =
                                        sy >= 0 && sy < h as isize && sx >= 0 && sx < w as isize;
                                    (
                                        sy.clamp(0, h as isize - 1) as usize,
                                        sx.clamp(0, w as isize - 1) as usize,
                                        inside,
                                    )
                                } else {
                                    let reflect = |p: isize, n: isize| -> usize {
                                        if p < 0 {
                                            (-p) as usize
                                        } else if p >= n {
                                            (2 * n - 2 - p) as usize
                                        } else {
                                            p as usize
                                        }
                                    };
                                    (reflect(sy, h as isize), reflect(sx, w as isize), true)
                                };
                                if inside {
                                    let tap = (ky * 3 + kx) as usize;
                                    let x_off = (sy * w + sx) * c;
                                    let w_off = o * k + tap * c;
                                    for ch in 0..c {
                                        acc += x_vals[x_off + ch] * w_vals[w_off + ch];
                                    }
                                }
                            }
                        }
                        let mut value = acc + b_vals[o];
                        if add_residual {
                            value += r_vals[r * outputs + o];
                        }
                        expected.extend(f32_to_f16(value).to_le_bytes());
                    }
                }
            }
            let got0 = y0.to_bytes().unwrap();
            assert_eq!(got0, expected, "public {h}x{w} o={outputs}");
            // When mpp_video_convolution_split is compiled (consecutive-fragment GPUs), verify it
            // matches bit-for-bit; skip only its deliberate absence under FRAGMENT_PAIRS=1.
            match device.run(
                "mpp_video_convolution_split",
                &[&x, &wt, &bias.buffer, &res, &y1],
                &params,
                tiles * 4,
                true,
            ) {
                Ok(()) => assert_eq!(
                    y1.to_bytes().unwrap(),
                    expected,
                    "split {h}x{w} o={outputs}"
                ),
                Err(err)
                    if err
                        .to_string()
                        .contains("Missing Metal kernel: mpp_video_convolution_split") => {}
                Err(err) => panic!("unexpected mpp_video_convolution_split error: {err}"),
            }
        }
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
    fn convolution_plans_validate_headers_before_loading() {
        let bias = tensor_info("w.bias", DType::F32, &[2]);
        let weight = tensor_info("w.weight", DType::F32, &[2, 3, 3, 3, 3]);
        let plan = Convolution::plan_tensors("w", &weight, Some(&bias), None).unwrap();
        assert_eq!(plan.inputs, 16);
        assert_eq!(plan.taps, 3);
        assert_eq!(plan.output_bytes, 2 * 16 * 27 * 2);
        assert!(plan.stageable);

        let not_conv = tensor_info("w.weight", DType::F32, &[2, 3, 3, 3]);
        let error = Convolution::plan_tensors("w", &not_conv, Some(&bias), None)
            .err()
            .unwrap();
        assert!(error.to_string().contains("not a Conv3d"));

        let wrong_bias = tensor_info("w.bias", DType::F32, &[3]);
        assert!(Convolution::plan_tensors("w", &weight, Some(&wrong_bias), None).is_err());

        let empty = tensor_info("w.weight", DType::F32, &[2, 0, 3, 3, 3]);
        let error = Convolution::plan_tensors("w", &empty, Some(&bias), None)
            .err()
            .unwrap();
        assert!(error.to_string().contains("empty or oversized"));

        // Past 32-bit weight element counts fail on the header alone, including
        // shapes whose element count overflows usize.
        let wide = tensor_info("w.weight", DType::F32, &[8, 20_000_000, 3, 3, 3]);
        let wide_bias = tensor_info("w.bias", DType::F32, &[8]);
        let error = Convolution::plan_tensors("w", &wide, Some(&wide_bias), None)
            .err()
            .unwrap();
        assert!(error.to_string().contains("empty or oversized"));
        let overflow = tensor_info("w.weight", DType::F32, &[2, usize::MAX, 1, 1, 1]);
        let overflow_bias = tensor_info("w.bias", DType::F32, &[2]);
        assert!(Convolution::plan_tensors("w", &overflow, Some(&overflow_bias), None).is_err());

        // Valid element count within u32, but packed count past i32.
        let too_many = tensor_info("w.weight", DType::F32, &[10, 24_000_000, 1, 3, 3]);
        let too_many_bias = tensor_info("w.bias", DType::F32, &[10]);
        let error = Convolution::plan_tensors("w", &too_many, Some(&too_many_bias), Some(1))
            .err()
            .unwrap();
        assert!(error.to_string().contains("too large for Metal"));

        let large = tensor_info("w.weight", DType::F16, &[32767, 65536, 1, 1, 1]);
        let large_bias = tensor_info("w.bias", DType::F16, &[32767]);
        let plan = Convolution::plan_tensors("w", &large, Some(&large_bias), None).unwrap();
        assert_eq!(plan.count, 32767 * 65536);
        assert_eq!(plan.output_bytes, 32767 * 65536 * 2);
        assert!(plan.stageable);

        let unsupported = tensor_info("w.weight", DType::I8, &[2, 3, 3, 3, 3]);
        let plan = Convolution::plan_tensors("w", &unsupported, Some(&bias), None).unwrap();
        assert!(!plan.stageable);
    }
}

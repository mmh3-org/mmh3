//! Decoding with the ViT of the video VAE or of MiniMax H3 Image's picture VAE, unpatchification
//! and spatial/temporal blending on Metal.
use crate::{
    AttentionPrecision, Device, Error, LinearPrecision, Result,
    model::Weights,
    ops::{Array, AttentionInputs, PackedRows, QkvLayout, RowMap, attends_in_half},
};
use mmh3_core::{
    media::Yuv420,
    safetensors::SafeTensors,
    tensor::Tensor,
    vae::{
        PICTURE_LATENTS_MEAN, PICTURE_LATENTS_STD, SPATIAL_RATIO, TEMPORAL_RATIO, TemporalPlan,
        TileAxis, picture_rope_angles, rope_angles, split_tiles,
    },
};
use std::cell::OnceCell;

pub mod dwd;

pub use mmh3_core::vae::{DEFAULT_TILE_OVERLAP_MIN, DEFAULT_TILE_SIZE};

/// Bound the number of rows across spatial tiles. Each tile has its own attention heads.
const BATCH_TOKENS: usize = 16384;
const MAX_VIDEO_TILES: usize = 6;

// Changing the row count can change how MPS rounds a dot product. Only the packed
// transformer products can take all video tiles together.
fn project_tiles(
    x: &Array,
    tiles: usize,
    project: impl Fn(&Array) -> Result<Array>,
) -> Result<Array> {
    if tiles == 1 {
        return project(x);
    }
    let rows = x.rows / tiles;
    let flat = x.reshape(rows, tiles * x.cols)?;
    let parts = (0..tiles)
        .map(|tile| project(&flat.slice(0, rows, tile * x.cols, x.cols)?))
        .collect::<Result<Vec<_>>>()?;
    Array::concat(&parts, true)?.reshape(x.rows, parts[0].cols)
}

fn video_capacity(
    tokens: usize,
    dim: usize,
    expanded: usize,
    channels: usize,
    columns: usize,
    free: usize,
) -> usize {
    // The blend keeps one tile per column while the next row is decoded. A narrow
    // model can spend more on the separate RGB projections and their concatenation
    // than on the transformer itself.
    let rgb = 3 * TEMPORAL_RATIO * SPATIAL_RATIO * SPATIAL_RATIO * size_of::<f32>();
    let held = columns.saturating_mul(tokens).saturating_mul(rgb);
    let per_row =
        (32 * dim + 8 * expanded + 3 * rgb).saturating_add(16usize.saturating_mul(channels));
    let rows = free.saturating_sub(held) / per_row;
    (rows.min(BATCH_TOKENS) / tokens).clamp(1, MAX_VIDEO_TILES)
}

/// What a decode is told when it asks for a chunk: the canvas another machine decoded, nothing
/// when the chunk was never handed out and this machine is to decode it, or why a chunk that was
/// handed out never came back. Only the middle answer is a reason to read the weights.
///
/// This is `std::result::Result` rather than the crate's own alias, since the error crosses from
/// the caller's world rather than from the device.
pub type RemoteCanvas = std::result::Result<Option<Vec<u8>>, String>;
/// A video decoder that reads its configuration from the checkpoint's header and leaves the
/// weights on disk until something asks it to decode.
///
/// Blending canvases another machine decoded needs no weights at all: the geometry, the tiling and
/// the latent statistics come to a few hundred bytes of header. A leader that hands every chunk to
/// a worker therefore holds no model, and one that has to decode a chunk itself pays for the
/// weights at that point.
pub struct MetalVideoDecoder {
    device: Device,
    file: SafeTensors,
    prefix: String,
    weights: OnceCell<Weights>,
    channels: usize,
    dim: usize,
    layers: usize,
    registers: usize,
    /// Frames each latent token decodes into: `TEMPORAL_RATIO` for the video VAE, and 1 for
    /// MiniMax H3 Image's picture VAE, whose rotary embedding also has no time axis.
    patch_frames: usize,
    latents_mean: Vec<f32>,
    latents_std: Vec<f32>,
    tile_size: usize,
    overlap: usize,
    /// The precisions of the transformer's INT8 layers, a picture VAE's FP16 ones and the
    /// attention, FP32 unless set.
    precision: (LinearPrecision, AttentionPrecision),
}

pub struct VideoDecoding {
    pub pixels: Tensor,
    pub first_tile: Option<Tensor>,
}

/// Planar RGB frames retained in a Metal buffer. No CPU pixel copy is made until requested.
pub struct MetalVideoFrames {
    start: usize,
    pixels: Array,
    frames: usize,
    height: usize,
    width: usize,
}

impl MetalVideoFrames {
    /// Global frame indices covered by this full video or streamed chunk.
    pub fn frame_range(&self) -> std::ops::Range<usize> {
        self.start..self.start + self.frames
    }

    pub fn shape(&self) -> [usize; 4] {
        [3, self.frames, self.height, self.width]
    }

    pub fn to_pixels(&self) -> Result<Tensor> {
        Ok(Tensor::new(self.shape().to_vec(), self.pixels.to_f32()?))
    }

    /// Converts a complete clip or a streamed chunk to per-frame Y, Cb and Cr planes.
    pub fn to_yuv420(&self) -> Result<Yuv420> {
        let [_, frames, height, width] = self.shape();
        let count = self.pixels.len() / 3;
        let device = self.pixels.device();
        let output = match device.scratch(count + count / 2) {
            Ok(buffer) => buffer,
            // Decoding can leave no room for a second buffer at a tight device limit.
            Err(error) if error.is_out_of_memory() => {
                return Yuv420::from_pixels(&self.to_pixels()?)
                    .map_err(|e| Error::new(e.to_string()));
            }
            Err(error) => return Err(error),
        };
        device.run(
            "video_yuv420",
            &[&self.pixels.buffer, &output],
            &[width as u32, height as u32, frames as u32],
            count / 4,
            false,
        )?;
        Ok(Yuv420 {
            frames,
            height,
            width,
            data: output.to_bytes()?,
        })
    }

    /// Uploads planar RGB for native-output tests and callers with existing host frames.
    pub fn from_pixels(device: &crate::Device, pixels: &Tensor) -> Result<Self> {
        Self::from_pixels_at(device, pixels, 0)
    }

    /// Upload a chunk whose first frame has the given global output index.
    pub fn from_pixels_at(device: &crate::Device, pixels: &Tensor, start: usize) -> Result<Self> {
        let &[3, frames, height, width] = pixels.shape.as_slice() else {
            return Err(Error::new(
                "pixels must be [3, frames, height, width]".into(),
            ));
        };

        let columns = frames
            .checked_mul(height)
            .and_then(|n| n.checked_mul(width))
            .ok_or_else(|| Error::new("video dimensions overflow".into()))?;
        if start.checked_add(frames).is_none()
            || [frames, height, width].contains(&0)
            || height % 2 != 0
            || width % 2 != 0
            || pixels
                .data
                .iter()
                .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
        {
            return Err(Error::new(
                "video needs positive even dimensions and finite RGB in [0, 1]".into(),
            ));
        }

        Ok(Self {
            start,
            pixels: Array::from_f32(device, 3, columns, &pixels.data)?,
            frames,
            height,
            width,
        })
    }

    /// Borrowed MTLBuffer object for native adapters. The caller must keep these frames alive,
    /// must not release or mutate the object, and must finish GPU reads before dropping them.
    /// Read only the FP32 elements described by [Self::shape]. Extra capacity can contain data
    /// from a previous use of the buffer.
    pub fn as_metal_buffer(&self) -> Result<*mut std::ffi::c_void> {
        self.pixels.device().synchronize()?;
        Ok(self.pixels.buffer.0.pointer.as_ptr())
    }
}

impl MetalVideoDecoder {
    /// A decoder with its weights on the device, which is what a machine that decodes wants: the
    /// time a caller measures around this call is the time the upload took.
    pub fn load(
        file: &SafeTensors,
        prefix: &str,
        tile_size: usize,
        overlap: usize,
    ) -> Result<Self> {
        let decoder = Self::to_assemble(file, prefix, tile_size, overlap)?;
        decoder.weights()?;
        Ok(decoder)
    }

    /// A decoder for assembling canvases other machines decoded, which needs no weights. It reads
    /// them only if it is left to decode a chunk itself, which is what a leader does with the
    /// chunks that never came back.
    pub fn to_assemble(
        file: &SafeTensors,
        prefix: &str,
        tile_size: usize,
        overlap: usize,
    ) -> Result<Self> {
        if tile_size == 0
            || !tile_size.is_multiple_of(16)
            || !overlap.is_multiple_of(16)
            || overlap >= tile_size
        {
            return Err(Error::new(
                "VAE tile size and overlap must be multiples of 16, with overlap below tile size"
                    .into(),
            ));
        }

        let info = |name: &str| {
            file.get(&format!("{prefix}{name}"))
                .ok_or_else(|| Error::new(format!("missing tensor {prefix}{name}")))
        };
        let dimension = |name: &str, index: usize| -> Result<usize> {
            info(name)?
                .shape
                .get(index)
                .copied()
                .ok_or_else(|| Error::new(format!("{prefix}{name} has no axis {index}")))
        };
        let host = |name: &str| -> Result<Vec<f32>> {
            Ok(Tensor::load(file, info(name)?).map_err(Error::new)?.data)
        };

        let dim = dimension("decoder.x_embedder.weight", 0)?;
        let channels = dimension("decoder.x_embedder.weight", 1)?;
        let registers = dimension("decoder.register_tokens", 1)?;
        let layers = (0..)
            .take_while(|i| {
                file.get(&format!("{prefix}decoder.transformer_blocks.{i}.scale1"))
                    .is_some()
            })
            .count();
        let projected = dimension("decoder.proj_out.weight", 0)?;
        let patch_frames = projected / (3 * SPATIAL_RATIO * SPATIAL_RATIO);
        // Comfy-Org's file of the picture VAE lacks the latent statistics of the release.
        let statistics = |name: &str, picture: &[f32]| match info(name) {
            Err(_) if patch_frames == 1 => Ok(picture.to_vec()),
            _ => host(name),
        };
        let latents_mean = statistics("latents_mean", &PICTURE_LATENTS_MEAN)?;
        let latents_std = statistics("latents_std", &PICTURE_LATENTS_STD)?;
        if dim == 0
            || !dim.is_multiple_of(64)
            || layers == 0
            || ![1, TEMPORAL_RATIO].contains(&patch_frames)
            || projected != 3 * patch_frames * SPATIAL_RATIO * SPATIAL_RATIO
            || latents_mean.len() < channels
            || latents_std.len() < channels
        {
            return Err(Error::new("unsupported video decoder configuration".into()));
        }

        Ok(Self {
            device: Device::shared()?,
            file: file.clone(),
            prefix: prefix.to_owned(),
            weights: OnceCell::new(),
            channels,
            dim,
            layers,
            registers,
            patch_frames,
            latents_mean,
            latents_std,
            precision: Default::default(),
            tile_size,
            overlap,
        })
    }

    /// The weights, uploaded on the first ask. A decoder that only assembles canvases never
    /// asks, so it never pays for the upload.
    fn weights(&self) -> Result<&Weights> {
        if let Some(weights) = self.weights.get() {
            return Ok(weights);
        }

        // NOTE: OnceCell::get_or_try_init is unstable, so the upload happens outside the cell and
        // a second caller racing to it would only build weights that are then dropped. Nothing
        // shares a decoder across threads: the table that keeps one holds it behind a lock.
        let mut weights = Weights::load_selected(&self.file, &self.prefix, |name| {
            name.starts_with("decoder.") || name.starts_with("post_quant_conv.")
        })?;
        weights.set_precision(self.precision)?;
        Ok(self.weights.get_or_init(|| weights))
    }

    /// Select the precisions of the transformer's INT8 layers, of a picture VAE's FP16 ones, which
    /// take FP16 inputs at `Fp16` and `Int8`, and of its attention, whether the weights are on the
    /// device yet or not.
    pub fn set_precision(
        &mut self,
        linear: LinearPrecision,
        attention: AttentionPrecision,
    ) -> Result<()> {
        if let Some(weights) = self.weights.get_mut() {
            weights.set_precision((linear, attention))?;
        }
        self.precision = (linear, attention);
        Ok(())
    }

    /// Whether this is MiniMax H3 Image's picture decoder, which decodes one latent frame into one
    /// picture.
    fn is_picture(&self) -> bool {
        self.patch_frames == 1
    }

    fn tile_batch(&self, tokens: usize, count: usize, columns: usize) -> Result<usize> {
        if self.is_picture() {
            return Ok((BATCH_TOKENS / tokens).max(1));
        }
        if count <= 1
            || tokens > BATCH_TOKENS / 2
            || self.precision.0 != LinearPrecision::Int8
            || QkvLayout::Interleaved64(self.dim / 64)
                .fused_width(tokens, self.dim)
                .is_none()
        {
            return Ok(1);
        }
        let w = self.weights()?;
        if !attends_in_half(&w.device, w.attention_precision, 64)
            || !PackedRows::fit(self.dim, w.linear_precision)
        {
            return Ok(1);
        }
        let mut limit = count.min(MAX_VIDEO_TILES).min(BATCH_TOKENS / tokens);
        let mut expanded = 0;
        for i in 0..self.layers {
            let p = format!("decoder.transformer_blocks.{i}");
            if w.contains(&format!("{p}.norm1.bias")) || w.contains(&format!("{p}.norm2.bias")) {
                return Ok(1);
            }
            for part in ["attn.to_qkv", "attn.to_out", "ff.w1", "ff.w2"] {
                let name = format!("{p}.{part}");
                while !w.can_stack_rows(&name, tokens * limit) {
                    limit -= 1;
                    if limit == 1 {
                        return Ok(1);
                    }
                }
            }
            expanded = expanded.max(w.shape(&format!("{p}.ff.w1.weight"))?[0]);
        }
        Ok(video_capacity(
            tokens,
            self.dim,
            expanded,
            self.channels,
            columns,
            crate::free_bytes()?,
        )
        .min(limit))
    }

    /// Decodes `tiles` tiles of `frames × height × width` latent tokens together. `latent_rows`
    /// holds each token's channels for every tile in turn, `[token][tile][channel]`, which is how
    /// the transformer keeps them. Its projections take rows from every tile. Attention treats
    /// the tiles as independent groups of heads at each token. Returns the pixels
    /// `[tile][3][frames × height × 16 × width × 16]`.
    fn tiles(
        &self,
        latent_rows: &[f32],
        tiles: usize,
        frames: usize,
        height: usize,
        width: usize,
    ) -> Result<Array> {
        let w = self.weights()?;
        let patches = frames * height * width;
        let rows = Array::from_f32(&w.device, patches * tiles, self.channels, latent_rows)?;
        let separate = if self.is_picture() { 1 } else { tiles };
        let rows = project_tiles(&rows, separate, |rows| {
            w.linear(&w.linear(rows, "post_quant_conv")?, "decoder.x_embedder")
        })?;
        let registers = w
            .array("decoder.register_tokens")?
            .reshape(self.registers, self.dim)?;
        let registers = Array::concat(&vec![registers; tiles], true)?
            .reshape(self.registers * tiles, self.dim)?;
        let mut x = Array::concat(
            &[rows, registers, Array::zeros(&w.device, tiles, self.dim)?],
            false,
        )?;
        let tokens = x.rows / tiles;
        let heads = self.dim / 64;
        let angles = match self.is_picture() {
            true => picture_rope_angles(height, width, self.registers + 1, 8, 100.0),
            false => rope_angles(frames, height, width, self.registers + 1, 8, 100.0),
        };
        let angles = Array::from_f32(&w.device, tokens, angles.len() / tokens, &angles)?;
        let ones = Array::from_f32(&w.device, 1, 64, &[1.0; 64])?;
        // The FP16 and INT8 precisions put the products on the matrix units, where a picture VAE's
        // FP16 weights go as they are, with FP16 inputs and FP32 sums; the residual and the norms
        // stay FP32. A video VAE's FP16 file keeps the FP32 products its decode was checked with.
        let fp16 = self.is_picture()
            && matches!(
                w.linear_precision,
                LinearPrecision::Fp16 | LinearPrecision::Int8
            );
        let linear = |x: &Array, name: &str| -> Result<Array> {
            if fp16 && w.is_half(name) {
                w.linear_fp16(x, name)
            } else {
                w.linear(x, name)
            }
        };
        // Each head's query, key and value lie side by side, and the query and key norms have no
        // weights of their own.
        let half = attends_in_half(&w.device, w.attention_precision, 64);
        let inputs = |qkv: &Array| -> Result<AttentionInputs> {
            qkv.reshape(tokens, tiles * 3 * self.dim)?.attention_inputs(
                tiles * heads,
                (&ones, &ones),
                1e-5,
                Some(&angles),
                half,
                true,
                false,
            )
        };
        let attend = |inputs: AttentionInputs, p: &str| -> Result<Array> {
            let attended = inputs.attend()?.reshape(tokens * tiles, self.dim)?;
            drop(inputs);
            linear(&attended, &format!("{p}.attn.to_out"))
        };

        // One pass takes the residual's update, the norm and the packing of the next product's
        // input, as in the DiT, where the rows fit in registers and the products are INT8. The
        // norms modulate nothing, so every row reads a table of zeros, and a residual's scale
        // is its gate.
        let fused = PackedRows::fit(self.dim, w.linear_precision)
            && (0..self.layers).all(|i| {
                let p = format!("decoder.transformer_blocks.{i}");
                w.is_int8(&format!("{p}.attn.to_qkv"))
                    && w.is_int8(&format!("{p}.ff.w1"))
                    && !w.contains(&format!("{p}.norm1.bias"))
                    && !w.contains(&format!("{p}.norm2.bias"))
            });
        if fused {
            let layout = QkvLayout::Interleaved64(heads);
            let packed_angles = if !self.is_picture()
                && half
                && w.linear_precision == LinearPrecision::Int8
                && layout.fused_width(x.rows, x.cols).is_some()
            {
                // The product sees one row per (token, tile), while attention sees one
                // row per token with all tiles' heads side by side.
                Some(if tiles == 1 {
                    angles.clone()
                } else {
                    Array::concat(&vec![angles.clone(); tiles], true)?
                        .reshape(x.rows, angles.cols)?
                })
            } else {
                None
            };
            let zeros = Array::zeros(&w.device, 1, self.dim)?;
            let rows = RowMap::new(&w.device, &vec![0; x.rows])?;
            let mut pending: Option<(Array, Array)> = None;
            for i in 0..self.layers {
                let p = format!("decoder.transformer_blocks.{i}");
                let (updated, normed, packed) = x.add_norm_pack(
                    pending
                        .take()
                        .as_ref()
                        .map(|(delta, scale)| (delta, scale, 0)),
                    &w.vector(&format!("{p}.norm1.weight"))?,
                    1e-5,
                    (&zeros, &rows, 0, 0),
                    w.linear_precision,
                    w.adapter_reads_rows(&format!("{p}.attn.to_qkv")),
                )?;
                if let Some(updated) = updated {
                    x = updated;
                }
                let name = format!("{p}.attn.to_qkv");
                let prepared = if let Some(rotation) = &packed_angles {
                    w.qkv_prepacked(
                        &packed,
                        normed.as_ref(),
                        &name,
                        layout,
                        (&ones, &ones),
                        1e-5,
                        Some(rotation),
                    )?
                } else {
                    None
                };
                let qkv = match prepared {
                    Some(parts) => AttentionInputs {
                        rows: tokens,
                        heads: tiles * heads,
                        ..parts
                    },
                    None => inputs(&w.linear_prepacked(&packed, normed.as_ref(), &name)?)?,
                };
                drop((packed, normed));
                let attended = attend(qkv, &p)?;
                let (updated, normed, packed) = x.add_norm_pack(
                    Some((&attended, &w.vector(&format!("{p}.scale1"))?, 0)),
                    &w.vector(&format!("{p}.norm2.weight"))?,
                    1e-5,
                    (&zeros, &rows, 0, 0),
                    w.linear_precision,
                    w.adapter_reads_rows(&format!("{p}.ff.w1")),
                )?;
                drop(attended);
                x = updated.expect("a pass given a delta updates the residual");
                let gated =
                    w.linear_swiglu_prepacked(&packed, normed.as_ref(), &format!("{p}.ff.w1"))?;
                pending = Some((
                    w.linear(&gated, &format!("{p}.ff.w2"))?,
                    w.vector(&format!("{p}.scale2"))?,
                ));
            }
            if let Some((delta, scale)) = pending {
                x = x.add_scaled(&delta, &scale)?;
            }
        } else {
            // Keep the feed-forward update until the next norm can consume it.
            let prepare = |x: &mut Array,
                           update: Option<(Array, Array)>,
                           norm: &str,
                           name: &str|
             -> Result<Option<PackedRows>> {
                if let Some((delta, scale)) = update {
                    if fp16
                        && x.cols == PackedRows::PLAIN_NORM_WIDTH
                        && w.is_half(name)
                        && !w.contains(&format!("{norm}.bias"))
                    {
                        let (updated, packed) = x.add_norm_pack_fp16(
                            &delta,
                            &scale,
                            &w.vector(&format!("{norm}.weight"))?,
                            1e-5,
                        )?;
                        *x = updated;
                        return Ok(Some(packed));
                    }
                    *x = x.add_scaled(&delta, &scale)?;
                }
                Ok(None)
            };
            let project =
                |x: &Array, packed: Option<PackedRows>, norm: &str, name: &str| match packed {
                    Some(rows) => w.linear_fp16_prepacked(&rows, name),
                    None => linear(&w.norm(x, norm, 1e-5)?, name),
                };
            let mut pending = None;
            for i in 0..self.layers {
                let p = format!("decoder.transformer_blocks.{i}");
                let qkv = {
                    let name = format!("{p}.attn.to_qkv");
                    let norm = format!("{p}.norm1");
                    let packed = prepare(&mut x, pending, &norm, &name)?;
                    if half
                        && let Some(rows) = &packed
                        && let Some(parts) = w.picture_qkv(rows, &name, &angles, tiles, 1e-5)?
                    {
                        parts
                    } else {
                        inputs(&project(&x, packed, &norm, &name)?)?
                    }
                };
                let attended = attend(qkv, &p)?;
                let scale1 = w.vector(&format!("{p}.scale1"))?;
                let (w1, w2) = (format!("{p}.ff.w1"), format!("{p}.ff.w2"));
                let delta = if w.is_int8(&w1) {
                    x = x.add_scaled(&attended, &scale1)?;
                    let normed = w.norm(&x, &format!("{p}.norm2"), 1e-5)?;
                    w.linear(&w.linear_swiglu(&normed, &w1)?, &w2)?
                } else {
                    let norm = format!("{p}.norm2");
                    let packed = prepare(&mut x, Some((attended, scale1)), &norm, &w1)?;
                    let hidden = project(&x, packed, &norm, &w1)?;
                    if fp16 && w.is_half(&w2) {
                        w.linear_fp16_gated(&hidden, &w2)?
                    } else {
                        w.linear_gated(&hidden, &w2)?
                    }
                };
                pending = Some((delta, w.vector(&format!("{p}.scale2"))?));
            }
            if let Some((delta, scale)) = pending {
                x = x.add_scaled(&delta, &scale)?;
            }
        }

        let features = 3 * self.patch_frames * SPATIAL_RATIO * SPATIAL_RATIO;
        let projected = project_tiles(&x, separate, |x| {
            linear(&w.norm(x, "decoder.norm_out", 1e-5)?, "decoder.proj_out")
        })?
        .slice(0, patches * tiles, 0, features)?;
        let (f, h, wp) = (frames * self.patch_frames, height * 16, width * 16);
        let pixels = Array::empty(&w.device, tiles * 3, f * h * wp)?;
        w.device.run(
            "video_unpatch",
            &[&projected.buffer, &pixels.buffer],
            &[
                pixels.len() as u32,
                f as u32,
                h as u32,
                wp as u32,
                self.patch_frames as u32,
                tiles as u32,
            ],
            pixels.len(),
            false,
        )?;
        Ok(pixels)
    }

    pub fn decode(&self, latent: &Tensor, capture_first_tile: bool) -> Result<VideoDecoding> {
        let (frames, first_tile) =
            self.decode_inner(latent, capture_first_tile, &mut |_| Ok(None))?;
        Ok(VideoDecoding {
            pixels: frames.to_pixels()?,
            first_tile,
        })
    }

    /// The whole video as YUV 4:2:0, which is what a machine with no device of its own asks for.
    /// It cannot blend the chunks, so the blending happens here, where they already are.
    pub fn decode_yuv420(&self, latent: &Tensor) -> Result<Yuv420> {
        self.decode_device(latent)?.to_yuv420()
    }

    pub fn decode_device(&self, latent: &Tensor) -> Result<MetalVideoFrames> {
        self.decode_device_with(latent, &mut |_| Ok(None))
    }

    /// `decode_device` where `remote` may answer with a canvas another machine decoded. It is
    /// asked for the chunks in order and answers with nothing for the ones this machine decodes,
    /// so the temporal tail carries from one chunk to the next as it does without it. It answers
    /// with an error for a chunk it handed out and did not get back, which ends the decode: a
    /// machine that gave its chunks away has no weights to decode them with.
    pub fn decode_device_with(
        &self,
        latent: &Tensor,
        remote: &mut dyn FnMut(usize) -> RemoteCanvas,
    ) -> Result<MetalVideoFrames> {
        Ok(self.decode_inner(latent, false, remote)?.0)
    }

    /// How a latent divides across machines: what a leader needs to hand the chunks round.
    pub fn plan(&self, latent: &Tensor) -> Result<DecodePlan> {
        let geometry = self.geometry(latent)?;
        Ok(DecodePlan {
            chunks: geometry.chunks,
            canvas_frames: geometry.canvas_frames,
            height: geometry.height,
            width: geometry.width,
            tiles: geometry.rows.starts.len() * geometry.columns.starts.len(),
        })
    }

    /// Emit consecutive GPU-resident chunks, without retaining a full RGB video.
    /// A callback error stops decoding immediately.
    pub fn decode_stream(
        &self,
        latent: &Tensor,
        emit: impl FnMut(&MetalVideoFrames) -> Result<()>,
    ) -> Result<()> {
        self.decode_stream_with(latent, &mut |_| Ok(None), emit)
    }

    /// `decode_stream` where `remote` may answer with a canvas another machine decoded, or with
    /// an error for one it handed out and did not get back.
    pub fn decode_stream_with(
        &self,
        latent: &Tensor,
        remote: &mut dyn FnMut(usize) -> RemoteCanvas,
        mut emit: impl FnMut(&MetalVideoFrames) -> Result<()>,
    ) -> Result<()> {
        self.decode_chunks(latent, false, remote, WriteTarget::Stream(&mut emit))?;
        Ok(())
    }

    /// One chunk's canvas, `[3, canvas frames, height, width]` FP32 as little-endian bytes, before
    /// any blending with its neighbours, which the caller does. Bytes rather than values because
    /// they travel to another machine. Matches the CUDA `decode_chunk` in size and layout, though
    /// not in value: the arithmetic is this backend's own.
    pub fn decode_chunk(&self, latent: &Tensor, chunk: usize) -> Result<Vec<u8>> {
        let geometry = self.geometry(latent)?;
        if chunk >= geometry.chunks {
            return Err(Error::new(format!(
                "chunk {chunk} of a latent with {} chunks",
                geometry.chunks
            )));
        }

        let (canvas, _) = self.fill_canvas(latent, &geometry, chunk, false)?;
        Ok(canvas
            .to_f32()?
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect())
    }

    fn decode_inner(
        &self,
        latent: &Tensor,
        capture_first_tile: bool,
        remote: &mut dyn FnMut(usize) -> RemoteCanvas,
    ) -> Result<(MetalVideoFrames, Option<Tensor>)> {
        let mut output: Option<MetalVideoFrames> = None;
        let first = self.decode_chunks(
            latent,
            capture_first_tile,
            remote,
            WriteTarget::Whole(&mut output),
        )?;
        Ok((
            output.ok_or_else(|| Error::new("decoder produced no frames".into()))?,
            first,
        ))
    }

    fn geometry(&self, latent: &Tensor) -> Result<Geometry> {
        let &[channels, latent_frames, lh, lw] = latent.shape.as_slice() else {
            return Err(Error::new(
                "video latent must be [channels, frames, height, width]".into(),
            ));
        };

        if channels != self.channels
            || [latent_frames, lh, lw].contains(&0)
            || (self.is_picture() && latent_frames != 1)
        {
            return Err(Error::new("invalid video latent dimensions".into()));
        }

        let (height, width) = (lh * 16, lw * 16);
        let rows = split_tiles(height, self.tile_size, self.overlap);
        let columns = split_tiles(width, self.tile_size, self.overlap);
        let (th, tw) = (rows.length, columns.length);
        let (chunks, cf, output_frames) = if latent_frames == 1 {
            (1, 1, 1)
        } else {
            let plan = TemporalPlan::new(latent_frames);
            (plan.chunks, 7, plan.frames)
        };

        Ok(Geometry {
            channels,
            latent_frames,
            lh,
            lw,
            height,
            width,
            plane: height * width,
            rows,
            columns,
            th,
            tw,
            chunks,
            cf,
            canvas_frames: cf * self.patch_frames,
            output_frames,
        })
    }

    /// One chunk's canvas, tiled and blended across rows and columns. The temporal tail of the
    /// chunk before it is not blended in: a whole decode does that as it writes frames out, and a
    /// leader handing chunks round does it once the canvases have arrived.
    fn fill_canvas(
        &self,
        latent: &Tensor,
        geometry: &Geometry,
        chunk: usize,
        capture_first_tile: bool,
    ) -> Result<(Array, Option<Tensor>)> {
        let &Geometry {
            channels,
            latent_frames,
            lh,
            lw,
            height,
            width,
            plane,
            th,
            tw,
            cf,
            canvas_frames,
            ..
        } = geometry;
        let (rows, columns) = (&geometry.rows, &geometry.columns);
        let (mean, std) = (&self.latents_mean, &self.latents_std);
        let device = &self.device;
        let canvas = Array::empty(device, 3, canvas_frames * plane)?;
        let mut first_tile = None;
        let mut previous: Vec<Option<Array>> = vec![None; columns.starts.len()];
        let mut left_tile: Option<Array> = None;

        let tokens = cf * (th / 16) * (tw / 16) + self.registers + 1;
        let per_batch = self.tile_batch(
            tokens,
            rows.starts.len() * columns.starts.len(),
            columns.starts.len(),
        )?;
        let places: Vec<(usize, usize)> = (0..rows.starts.len())
            .flat_map(|row| (0..columns.starts.len()).map(move |column| (row, column)))
            .collect();
        for batch in places.chunks(per_batch) {
            let mut values =
                Vec::with_capacity(cf * (th / 16) * (tw / 16) * batch.len() * channels);
            for t in 0..cf {
                for y in 0..th / 16 {
                    for x in 0..tw / 16 {
                        for &(row, column) in batch {
                            for c in 0..channels {
                                let index = ((c * latent_frames
                                    + (chunk * 5 + t).min(latent_frames - 1))
                                    * lh
                                    + rows.starts[row] / 16
                                    + y)
                                    * lw
                                    + columns.starts[column] / 16
                                    + x;
                                values.push(latent.data[index] * std[c] + mean[c]);
                            }
                        }
                    }
                }
            }
            let decoded = self.tiles(&values, batch.len(), cf, th / 16, tw / 16)?;

            for (index, &(row, column)) in batch.iter().enumerate() {
                let (top, left) = (rows.starts[row], columns.starts[column]);
                if column == 0 {
                    left_tile = None;
                }
                let tile = match batch.len() {
                    1 => decoded.clone(),
                    _ => decoded.slice(3 * index, 3, 0, decoded.cols)?,
                };
                if capture_first_tile && row == 0 && column == 0 {
                    first_tile = Some(Tensor::new(vec![3, canvas_frames, th, tw], tile.to_f32()?));
                }

                let kept_h = rows
                    .starts
                    .get(row + 1)
                    .map_or(height - top, |next| next - top);
                let kept_w = columns
                    .starts
                    .get(column + 1)
                    .map_or(width - left, |next| next - left);
                let overlap_y = if row == 0 { 0 } else { rows.overlaps[row - 1] };
                let overlap_x = if column == 0 {
                    0
                } else {
                    columns.overlaps[column - 1]
                };

                let above = previous[column].as_ref().unwrap_or(&tile);
                let beside = left_tile.as_ref().unwrap_or(&tile);
                let n = 3 * canvas_frames * kept_h * kept_w;
                device.run(
                    "video_blend_tile",
                    &[&tile.buffer, &above.buffer, &beside.buffer, &canvas.buffer],
                    &[
                        n as u32,
                        width as u32,
                        height as u32,
                        th as u32,
                        tw as u32,
                        top as u32,
                        left as u32,
                        kept_h as u32,
                        kept_w as u32,
                        overlap_y as u32,
                        overlap_x as u32,
                    ],
                    n,
                    false,
                )?;
                previous[column] = Some(tile.clone());
                left_tile = Some(tile);
            }
        }

        self.weights()?.check_mapped_versions()?;
        Ok((canvas, first_tile))
    }

    /// A canvas another machine decoded, uploaded as it stands. One of the wrong size did not
    /// come from this latent, so it is refused and the caller decodes that chunk here rather than
    /// blending bytes it cannot account for.
    fn upload_canvas(&self, geometry: &Geometry, bytes: &[u8]) -> Option<Array> {
        let columns = geometry.canvas_frames * geometry.plane;
        let expected = 3 * columns * 4;
        if bytes.len() != expected {
            eprintln!(
                "warning: a canvas of {} bytes, not {expected}, so its chunk decodes here",
                bytes.len()
            );
            return None;
        }

        let values: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|value| f32::from_le_bytes(*value))
            .collect();
        Array::from_f32(&self.device, 3, columns, &values).ok()
    }

    fn decode_chunks(
        &self,
        latent: &Tensor,
        capture_first_tile: bool,
        remote: &mut dyn FnMut(usize) -> RemoteCanvas,
        mut target: WriteTarget<'_>,
    ) -> Result<Option<Tensor>> {
        let geometry = self.geometry(latent)?;
        let (height, width, plane) = (geometry.height, geometry.width, geometry.plane);
        let (chunks, canvas_frames) = (geometry.chunks, geometry.canvas_frames);
        let (latent_frames, output_frames) = (geometry.latent_frames, geometry.output_frames);
        let device = &self.device;
        let mut first_tile = None;
        let mut tail = Array::zeros(device, 3, 5 * plane)?;
        let mut position = 0;

        for chunk in 0..chunks {
            // A canvas that arrived but does not fit this latent is refused by the upload, which
            // leaves the chunk to be decoded here. Only a chunk that was handed out and never came
            // back is an error.
            let arrived = remote(chunk)
                .map_err(Error::new)?
                .and_then(|bytes| self.upload_canvas(&geometry, &bytes));
            let canvas = match arrived {
                Some(canvas) => canvas,
                None => {
                    let (canvas, tile) = self.fill_canvas(
                        latent,
                        &geometry,
                        chunk,
                        capture_first_tile && chunk == 0,
                    )?;
                    if tile.is_some() {
                        first_tile = tile;
                    }
                    canvas
                }
            };

            let mut write =
                |first: usize, count: usize, blend: bool, position: usize| -> Result<()> {
                    let count = count.min(output_frames.saturating_sub(position));
                    if count == 0 {
                        return Ok(());
                    }

                    let n = 3 * count * plane;
                    let (out_frames, out_offset, streamed) = match &mut target {
                        WriteTarget::Whole(slot) => {
                            if slot.is_none() {
                                **slot = Some(MetalVideoFrames {
                                    start: 0,
                                    pixels: Array::empty(device, 3, output_frames * plane)?,
                                    frames: output_frames,
                                    height,
                                    width,
                                });
                            }
                            (output_frames, position, None)
                        }
                        WriteTarget::Stream(_) => {
                            (count, 0, Some(Array::empty(device, 3, count * plane)?))
                        }
                    };
                    let out_buffer = match (&target, &streamed) {
                        (WriteTarget::Whole(slot), _) => &slot.as_ref().unwrap().pixels.buffer,
                        (WriteTarget::Stream(_), Some(output)) => &output.buffer,
                        _ => unreachable!(),
                    };
                    device.run(
                        "video_write_frames",
                        &[&canvas.buffer, &tail.buffer, out_buffer],
                        &[
                            n as u32,
                            plane as u32,
                            canvas_frames as u32,
                            out_frames as u32,
                            first as u32,
                            count as u32,
                            blend as u32,
                            out_offset as u32,
                        ],
                        n,
                        false,
                    )?;
                    if let (WriteTarget::Stream(emit), Some(pixels)) = (&mut target, streamed) {
                        emit(&MetalVideoFrames {
                            start: position,
                            pixels,
                            frames: count,
                            height,
                            width,
                        })?;
                    }
                    Ok(())
                };
            // A single latent frame keeps the last frame it decodes into.
            if latent_frames == 1 {
                write(canvas_frames - 1, 1, false, 0)?;
            } else {
                write(3, 17, chunk > 0, position)?;
                position += 17;
                if chunk + 1 == chunks {
                    write(23, 5, false, position)?;
                } else {
                    tail = canvas.slice(0, 3, 23 * plane, 5 * plane)?;
                }
            }
        }

        Ok(first_tile)
    }
}

/// Where `decode_chunks` writes each decoded frame range.
enum WriteTarget<'a> {
    Whole(&'a mut Option<MetalVideoFrames>),
    Stream(&'a mut dyn FnMut(&MetalVideoFrames) -> Result<()>),
}

/// How a latent divides across machines: the chunks and the canvas each one leaves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodePlan {
    pub chunks: usize,
    pub canvas_frames: usize,
    pub height: usize,
    pub width: usize,
    pub tiles: usize,
}

impl DecodePlan {
    /// Values in one chunk's canvas, `[3, canvas frames, height, width]`.
    pub fn canvas_values(&self) -> usize {
        3 * self.canvas_frames * self.height * self.width
    }
}

/// How a latent decodes: the tile and chunk geometry that a whole video and a single chunk share.
struct Geometry {
    channels: usize,
    latent_frames: usize,
    lh: usize,
    lw: usize,
    height: usize,
    width: usize,
    plane: usize,
    rows: TileAxis,
    columns: TileAxis,
    th: usize,
    tw: usize,
    chunks: usize,
    cf: usize,
    canvas_frames: usize,
    output_frames: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_planes_match_the_host_across_frames_and_rounding_boundaries() {
        let device = Device::new().unwrap();
        for (rgb, byte, value) in [
            ([0.484_289, 0.39858466, 0.67268753], 4, 157),
            ([0.58291304, 0.3579136, 0.23132306], 5, 154),
        ] {
            let data = rgb.into_iter().flat_map(|v| [v; 4]).collect();
            let pixels = Tensor::new(vec![3, 1, 2, 2], data);
            let clip = MetalVideoFrames::from_pixels(&device, &pixels).unwrap();
            let expected = Yuv420::from_pixels(&pixels).unwrap();
            assert_eq!(expected.data[byte], value);
            assert_eq!(clip.to_yuv420().unwrap(), expected);
        }
        for (frames, height, width) in [(1, 2, 2), (3, 18, 34), (4, 144, 256)] {
            let mut seed = 0x37fa2b13u32;
            let n = frames * height * width;
            let mut data: Vec<_> = (0..3 * n)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 8) as f32 / 16777216.0
                })
                .collect();
            // Contracting a multiply and add moves these samples across a half-integer.
            data[..2].copy_from_slice(&[0.22483397, 0.95890087]);
            data[n..n + 2].copy_from_slice(&[0.24240828, 0.24037594]);
            data[2 * n..2 * n + 2].copy_from_slice(&[0.5099826, 0.771851]);
            let pixels = Tensor::new(vec![3, frames, height, width], data);
            let clip = MetalVideoFrames::from_pixels_at(&device, &pixels, 17).unwrap();
            let expected = Yuv420::from_pixels(&pixels).unwrap();
            assert_eq!(&expected.data[..2], &[72, 111]);
            let actual = clip.to_yuv420().unwrap();
            assert_eq!(actual.data.len(), expected.data.len());
            for (i, (got, want)) in actual.data.iter().zip(&expected.data).enumerate() {
                assert_eq!(got, want, "{width} x {height} x {frames}, byte {i}");
            }
        }
    }

    #[test]
    fn output_projections_and_the_previous_tile_row_share_the_budget() {
        let tokens = 7 * 8 * 8 + 5;
        let projected = tokens * 3 * TEMPORAL_RATIO * SPATIAL_RATIO * SPATIAL_RATIO * 4;
        let room = 4 * projected;
        assert_eq!(video_capacity(tokens, 256, 2048, 24, 0, room), 1);
        let room = 14 * projected;
        assert!(video_capacity(tokens, 256, 2048, 24, 2, room) >= 2);
        assert_eq!(video_capacity(tokens, 256, 2048, 24, 12, room), 1);
    }

    #[test]
    fn video_batches_fit_the_rows_and_the_available_working_set() {
        let tokens = 7 * 16 * 16 + 5;
        let bytes = tokens * (32 * 2048 + 8 * 16384 + 3 * 3072 * 4 + 16 * 24);
        assert_eq!(video_capacity(tokens, 2048, 16384, 24, 0, 0), 1);
        assert_eq!(video_capacity(tokens, 2048, 16384, 24, 0, 2 * bytes - 1), 1);
        assert_eq!(video_capacity(tokens, 2048, 16384, 24, 0, 2 * bytes), 2);
        assert_eq!(
            video_capacity(tokens, 2048, 16384, 24, 0, usize::MAX),
            MAX_VIDEO_TILES
        );
        assert_eq!(video_capacity(4096, 2048, 16384, 24, 0, usize::MAX), 4);
        assert_eq!(
            video_capacity(BATCH_TOKENS + 1, 2048, 16384, 24, 0, usize::MAX),
            1
        );
    }

    #[test]
    fn edge_projections_see_one_tile_and_reassemble_interleaved_rows() {
        let device = Device::new().unwrap();
        for tiles in [1, 2, 3, 6] {
            let values: Vec<_> = (0..17 * tiles * 8).map(|i| i as f32).collect();
            let x = Array::from_f32(&device, 17 * tiles, 8, &values).unwrap();
            let y = project_tiles(&x, tiles, |one| {
                assert_eq!(one.shape(), [17, 8]);
                one.slice(0, 17, 2, 4)
            })
            .unwrap();
            let expected: Vec<_> = values
                .as_chunks::<8>()
                .0
                .iter()
                .flat_map(|r| &r[2..6])
                .copied()
                .collect();
            assert_eq!(y.shape(), [17 * tiles, 4]);
            assert_eq!(y.to_f32().unwrap(), expected);
        }
    }

    #[test]
    #[ignore = "requires the INT8 video VAE and a Metal device with tensor operations"]
    fn packed_video_tiles_match_separate_decodes() {
        let path = std::env::var("MMH3_VIDEO_VAE").unwrap();
        let file = SafeTensors::open(std::path::Path::new(&path)).unwrap();
        let mut decoder =
            MetalVideoDecoder::load(&file, "", DEFAULT_TILE_SIZE, DEFAULT_TILE_OVERLAP_MIN)
                .unwrap();
        decoder
            .set_precision(LinearPrecision::Int8, AttentionPrecision::Fp16)
            .unwrap();
        let (frames, h, w) = (7, 16, 16);
        let patches = frames * h * w;
        let channels = decoder.channels;
        let n = decoder
            .tile_batch(patches + decoder.registers + 1, 3, 3)
            .unwrap();
        assert!(n > 1);
        let rows = (0..n * patches * channels)
            .map(|i| ((i * 137 + i / 17) % 1741) as f32 / 512.0 - 1.7)
            .collect::<Vec<_>>();
        let together = decoder
            .tiles(&rows, n, frames, h, w)
            .unwrap()
            .to_f32()
            .unwrap();
        for tile in 0..n {
            let offset = tile * channels;
            let values = rows
                .chunks_exact(n * channels)
                .flat_map(|row| &row[offset..offset + channels])
                .copied()
                .collect::<Vec<_>>();
            let single = decoder
                .tiles(&values, 1, frames, h, w)
                .unwrap()
                .to_f32()
                .unwrap();
            let start = tile * single.len();
            for (i, expected) in single.iter().enumerate() {
                assert_eq!(
                    together[start + i].to_bits(),
                    expected.to_bits(),
                    "tile {tile} at {i}"
                );
            }
        }
    }
}

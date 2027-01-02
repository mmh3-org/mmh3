//! Block-sparse attention over the DiT's heads of 128: Sol-Attn and VSA, as mmh3-core's
//! `dit::sparse` and `dit::vsa` describe them. ops.metal says what each kernel does.

use crate::{
    Buffer, Device, Error, Result,
    ops::{Array, AttentionInputs},
};
use mmh3_core::dit::{
    sparse::{SPARSE_BLOCK, SparseSinks},
    vsa::VsaPlan,
};

const HEAD: usize = 128;
/// A query tile's tail row: 128 values, and for Sol-Attn the tail's maximum and sum.
const TAIL: usize = HEAD + 2;
/// The most tiles a routing kernel scores in threadgroup memory, `SPARSE_MAX_TILES` in ops.metal.
const MAX_TILES: usize = 4096;

/// How a query tile picks the tiles it attends token by token.
#[derive(Clone, Copy, Debug)]
enum Routing {
    /// Sol-Attn over 64-token blocks, with its threshold in standard deviations.
    Sol { tau: f32, sinks: SparseSinks },
    /// VSA: every tile before the video, and the `kept` best video tiles for a video query tile.
    Vsa { prefix_tiles: usize, kept: usize },
}

// The matrix-unit kernels form signed offsets. The FP32 kernel indexes with uint.
pub(crate) fn fits_rows(tokens: usize, heads: usize, windows: usize, half: bool) -> bool {
    let limit = if half {
        i32::MAX as usize
    } else {
        u32::MAX as usize
    };
    heads != 0 && windows != 0 && tokens != 0 && tokens <= limit / HEAD / heads / windows
}

struct Window {
    starts: Buffer,
    routed: Buffer,
}

/// The tiles of one call's sequence and the memory its blocks route them in, which every block of
/// the call reuses.
pub struct SparsePass {
    routing: Routing,
    tokens: usize,
    heads: usize,
    tiles: usize,
    windows: Vec<Window>,
    lengths: Buffer,
    pooled_queries: Buffer,
    pooled_keys: Buffer,
    pooled_values: Buffer,
    key_mean: Buffer,
    key_variance: Buffer,
    routes: Buffer,
    counts: Buffer,
    tails: Buffer,
    blocks: std::cell::Cell<usize>,
}

impl SparsePass {
    /// Sol-Attn over `tokens` rows of `heads` heads, in 64-token blocks.
    pub fn sol(
        device: &Device,
        tokens: usize,
        heads: usize,
        tau: f32,
        sinks: SparseSinks,
    ) -> Result<Self> {
        Self::sol_windows(device, tokens, heads, tau, sinks, 1)
    }

    pub(crate) fn check_tiles(tiles: usize) -> Result<()> {
        if tiles > MAX_TILES {
            return Err(Error::new(format!(
                "sparse attention takes up to {MAX_TILES} tiles of 64 tokens, not {tiles}"
            )));
        }
        Ok(())
    }

    pub(crate) fn check_sol_tokens(tokens: usize) -> Result<()> {
        if tokens > MAX_TILES * SPARSE_BLOCK {
            return Err(Error::new("too many tokens for Sol-Attn".into()));
        }
        Ok(())
    }

    pub(crate) fn sol_windows(
        device: &Device,
        tokens: usize,
        heads: usize,
        tau: f32,
        sinks: SparseSinks,
        windows: usize,
    ) -> Result<Self> {
        Self::check_sol_tokens(tokens)?;
        let starts: Vec<usize> = (0..tokens).step_by(SPARSE_BLOCK).collect();
        let lengths: Vec<usize> = starts
            .iter()
            .map(|&start| (tokens - start).min(SPARSE_BLOCK))
            .collect();
        Self::new(
            device,
            Routing::Sol { tau, sinks },
            tokens,
            heads,
            &starts,
            &lengths,
            windows,
        )
    }

    /// VSA over a sequence of `heads` heads already in `plan`'s order, keeping `kept` video tiles.
    pub fn vsa(device: &Device, plan: &VsaPlan, heads: usize, kept: usize) -> Result<Self> {
        Self::vsa_windows(device, plan, heads, kept, 1)
    }

    pub(crate) fn vsa_windows(
        device: &Device,
        plan: &VsaPlan,
        heads: usize,
        kept: usize,
        windows: usize,
    ) -> Result<Self> {
        let tokens = plan
            .tile_starts
            .iter()
            .zip(&plan.tile_lengths)
            .map(|(start, length)| start + length)
            .max()
            .unwrap_or(0);
        Self::new(
            device,
            Routing::Vsa {
                prefix_tiles: plan.prefix_tiles,
                kept,
            },
            tokens,
            heads,
            &plan.tile_starts,
            &plan.tile_lengths,
            windows,
        )
    }

    fn new(
        device: &Device,
        routing: Routing,
        tokens: usize,
        heads: usize,
        starts: &[usize],
        lengths: &[usize],
        windows: usize,
    ) -> Result<Self> {
        let tiles = starts.len();
        if tiles == 0 || !fits_rows(tokens, heads, windows, false) {
            return Err(Error::new("invalid sparse attention dimensions".into()));
        }
        Self::check_tiles(tiles)?;
        let table = |values: &[usize], offset: usize| -> Result<Buffer> {
            let bytes: Vec<u8> = values
                .iter()
                .flat_map(|&value| ((offset + value) as u32).to_ne_bytes())
                .collect();
            device.alloc(bytes.len(), Some(&bytes))
        };
        let floats = |count: usize| device.alloc(count * 4, None);
        Ok(Self {
            routing,
            tokens,
            heads,
            tiles,
            // Only row addresses are absolute. Routes, sinks and tile lengths stay local to
            // one seed, so all windows can reuse the same quadratic routing workspace.
            windows: (0..windows)
                .map(|i| {
                    Ok(Window {
                        starts: table(starts, i * tokens)?,
                        routed: device.alloc(4, Some(&[0; 4]))?,
                    })
                })
                .collect::<Result<_>>()?,
            lengths: table(lengths, 0)?,
            pooled_queries: floats(heads * tiles * HEAD)?,
            pooled_keys: floats(heads * tiles * HEAD)?,
            pooled_values: floats(heads * tiles * HEAD)?,
            key_mean: floats(heads * HEAD)?,
            key_variance: floats(heads * HEAD)?,
            routes: device.alloc(heads * tiles * tiles * 2, None)?,
            counts: device.alloc(heads * tiles * 4, None)?,
            tails: floats(heads * tiles * TAIL)?,
            blocks: std::cell::Cell::new(0),
        })
    }

    pub fn is_vsa(&self) -> bool {
        matches!(self.routing, Routing::Vsa { .. })
    }

    /// Attention of `inputs`, in the sequence's order and in their precision: FP16 on the matrix
    /// units or FP32. VSA adds `gate`, `[tokens, heads × 128]`, times its coarse output.
    pub fn attend(&self, inputs: &AttentionInputs, gate: Option<&Array>) -> Result<Array> {
        let width = self.heads * HEAD;
        if inputs.rows != self.tokens * self.windows.len()
            || !fits_rows(self.tokens, self.heads, self.windows.len(), inputs.half)
            || inputs.heads != self.heads
            || inputs.dim != HEAD
            || gate.is_some_and(|gate| gate.shape() != [inputs.rows, width])
        {
            return Err(Error::new(
                "sparse attention inputs do not match its sequence".into(),
            ));
        }
        if gate.is_some() && !self.is_vsa() {
            return Err(Error::new("only VSA takes a gate".into()));
        }
        let out = Array::empty(&inputs.query.0.device, inputs.rows, width)?;
        for window in &self.windows {
            self.attend_window(inputs, gate, &out, window)?;
        }
        self.blocks.set(self.blocks.get() + 1);
        Ok(out)
    }

    fn attend_window(
        &self,
        inputs: &AttentionInputs,
        gate: Option<&Array>,
        out: &Array,
        window: &Window,
    ) -> Result<()> {
        let device = &inputs.query.0.device;
        let (tiles, heads) = (self.tiles as u32, self.heads as u32);
        let pairs = self.tiles * self.heads.div_ceil(2);
        device.run(
            "sparse_pool",
            &[
                &inputs.query,
                &inputs.key,
                &inputs.value,
                &window.starts,
                &self.lengths,
                &self.pooled_queries,
                &self.pooled_keys,
                &self.pooled_values,
            ],
            &[tiles, heads, inputs.half as u32],
            pairs,
            true,
        )?;
        let scale = (HEAD as f32).sqrt().recip();
        let scale_log2 = scale * std::f32::consts::LOG2_E;
        match self.routing {
            Routing::Sol { tau, sinks } => {
                device.run(
                    "sparse_center_keys",
                    &[&self.pooled_keys, &self.key_mean, &self.key_variance],
                    &[tiles, heads],
                    self.heads.div_ceil(2),
                    true,
                )?;
                device.run(
                    "sol_route",
                    &[
                        &self.pooled_queries,
                        &self.pooled_keys,
                        &self.pooled_values,
                        &self.key_variance,
                        &self.lengths,
                        &self.routes,
                        &self.counts,
                        &self.tails,
                        &window.routed,
                    ],
                    &[
                        tiles,
                        heads,
                        tau.to_bits(),
                        scale_log2.to_bits(),
                        sinks.key_blocks.0 as u32,
                        sinks.key_blocks.1 as u32,
                        sinks.query_blocks.0 as u32,
                        sinks.query_blocks.1 as u32,
                    ],
                    self.tiles * self.heads,
                    true,
                )?;
            }
            Routing::Vsa { prefix_tiles, kept } => device.run(
                "vsa_select",
                &[
                    &self.pooled_queries,
                    &self.pooled_keys,
                    &self.pooled_values,
                    &self.lengths,
                    &self.routes,
                    &self.counts,
                    &self.tails,
                ],
                &[
                    tiles,
                    heads,
                    prefix_tiles as u32,
                    kept as u32,
                    scale.to_bits(),
                    gate.is_some() as u32,
                ],
                self.tiles * self.heads,
                true,
            )?,
        }

        let parameters = [
            tiles,
            heads,
            self.is_vsa() as u32,
            gate.is_some() as u32,
            scale_log2.to_bits(),
        ];
        let gate = gate.map_or(&window.starts, |gate| &gate.buffer);
        if let Some(quantized) = &inputs.quantized {
            let mut parameters = parameters.to_vec();
            // The key scales follow the query scales for the entire batch.
            parameters.push(inputs.rows as u32);
            device.run(
                "mpp_sparse_attention_int8_128",
                &[
                    &inputs.query,
                    &inputs.key,
                    &inputs.value,
                    &out.buffer,
                    &window.starts,
                    &self.lengths,
                    &self.routes,
                    &self.counts,
                    &self.tails,
                    &self.key_mean,
                    gate,
                    &quantized.query,
                    &quantized.key,
                    &quantized.scales,
                ],
                &parameters,
                self.tiles * self.heads,
                true,
            )?;
        } else if inputs.half {
            device.run(
                "mpp_sparse_attention_128",
                &[
                    &inputs.query,
                    &inputs.key,
                    &inputs.value,
                    &out.buffer,
                    &window.starts,
                    &self.lengths,
                    &self.routes,
                    &self.counts,
                    &self.tails,
                    &self.key_mean,
                    gate,
                ],
                &parameters,
                self.tiles * self.heads,
                true,
            )?;
        } else {
            device.run(
                "attention_sparse_128",
                &[
                    &inputs.query,
                    &inputs.key,
                    &inputs.value,
                    &out.buffer,
                    &window.starts,
                    &self.lengths,
                    &self.routes,
                    &self.counts,
                    &self.tails,
                    &self.key_mean,
                    gate,
                ],
                &parameters,
                self.tiles * self.heads * SPARSE_BLOCK.div_ceil(8),
                true,
            )?;
        }
        Ok(())
    }

    /// The mean fraction of (head, query block, key block) triples Sol-Attn routed exactly over
    /// the blocks attended so far, or None for VSA or before any block.
    pub fn routed_fraction(&self) -> Result<Option<f64>> {
        self.window_routed_fraction(0)
    }

    pub(crate) fn window_routed_fraction(&self, index: usize) -> Result<Option<f64>> {
        let blocks = self.blocks.get();
        if !matches!(self.routing, Routing::Sol { .. }) || blocks == 0 {
            return Ok(None);
        }
        let bytes = self.windows[index].routed.to_bytes()?;
        let routed = u32::from_ne_bytes(bytes[..4].try_into().expect("four bytes"));
        Ok(Some(
            routed as f64 / (blocks * self.heads * self.tiles * self.tiles) as f64,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mmh3_core::dit::layout::PackedLayout;

    /// Values of a head's rows that spread their scores, so that routing has something to decide.
    fn inputs(tokens: usize, heads: usize, seed: usize) -> Vec<f32> {
        (0..tokens * heads * HEAD)
            .map(|index| {
                let token = index / (heads * HEAD);
                let wave = ((index * 7919 + seed * 104_729) % 1009) as f32 / 1009.0 - 0.5;
                wave * 2.5 + (token as f32 / 97.0).sin()
            })
            .collect()
    }

    fn largest_difference(left: &[f32], right: &[f32]) -> f32 {
        left.iter()
            .zip(right)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max)
    }

    /// Whether the inputs are FP16, and how far from the reference the output may be.
    fn precisions(device: &Device) -> Vec<(bool, f32)> {
        let mut precisions = vec![(false, 1e-4)];
        if device.supports_tensor_ops() {
            precisions.push((true, 5e-3));
        }
        precisions
    }

    /// Queries, keys and values as a block's qkv projection yields them, with INT8 queries and
    /// keys for the scores, and the FP32 values of what the attention reads, for a reference.
    fn quantized_inputs(
        device: &Device,
        tokens: usize,
        heads: usize,
        seeds: [usize; 3],
    ) -> (AttentionInputs, [Vec<f32>; 3]) {
        let inner = heads * HEAD;
        let [q, k, v] = seeds.map(|seed| inputs(tokens, heads, seed));
        let qkv: Vec<f32> = (0..tokens)
            .flat_map(|t| {
                [&q, &k, &v]
                    .into_iter()
                    .flat_map(move |x| x[t * inner..(t + 1) * inner].iter().copied())
            })
            .collect();
        let qkv = Array::from_f32(device, tokens, 3 * inner, &qkv).unwrap();
        let ones = Array::from_f32(device, 1, HEAD, &[1.0; HEAD]).unwrap();
        let inputs = qkv
            .attention_inputs(heads, (&ones, &ones), 1e-5, None, true, false, true)
            .unwrap();
        let read = |buffer: &Buffer| -> Vec<f32> {
            buffer
                .to_bytes()
                .unwrap()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|bytes| mmh3_core::numeric::f16_to_f32(u16::from_le_bytes(*bytes)))
                .collect()
        };
        let values = [read(&inputs.query), read(&inputs.key), read(&inputs.value)];
        (inputs, values)
    }

    #[test]
    fn sparse_windows_use_their_own_rows_scales_gates_and_counts() {
        let device = Device::new().unwrap();
        let layout = PackedLayout::text_to_video(71, 5, 12, 24, 40);
        let plan = VsaPlan::for_layout(&layout);
        let sinks = SparseSinks::for_layout(&layout);
        let (rows, heads, windows) = (layout.len(), 3, 3);
        assert!(!rows.is_multiple_of(SPARSE_BLOCK));
        let width = heads * HEAD;
        let ones = Array::from_f32(&device, 1, HEAD, &[1.0; HEAD]).unwrap();
        let mut data = inputs(rows * windows, heads * 3, 17);
        data[rows * 3 * width..rows * 6 * width].fill(0.0);
        let qkv = Array::from_f32(&device, rows * windows, 3 * width, &data).unwrap();
        let gates = Array::from_f32(
            &device,
            rows * windows,
            width,
            &inputs(rows * windows, heads, 19),
        )
        .unwrap();
        for (half, int8) in [(false, false), (true, false), (true, true)] {
            if half && !device.supports_tensor_ops() {
                continue;
            }
            let prepare = |x: &Array| {
                x.attention_inputs(heads, (&ones, &ones), 1e-5, None, half, false, int8)
                    .unwrap()
            };
            let all = prepare(&qkv);
            for (vsa, gated) in [(false, false), (true, false), (true, true)] {
                let pass = |count| {
                    if vsa {
                        SparsePass::vsa_windows(
                            &device,
                            &plan,
                            heads,
                            plan.kept_video_tiles(0.5),
                            count,
                        )
                    } else {
                        SparsePass::sol_windows(&device, rows, heads, 1.3, sinks, count)
                    }
                    .unwrap()
                };
                let joint = pass(windows);
                let gate = gated.then_some(&gates);
                let actual = joint.attend(&all, gate).unwrap().to_f32().unwrap();
                for window in 0..windows {
                    let start = window * rows;
                    let x = prepare(&qkv.slice(start, rows, 0, 3 * width).unwrap());
                    let gate = gate.map(|g| g.slice(start, rows, 0, width).unwrap());
                    let one = pass(1);
                    let expected = one.attend(&x, gate.as_ref()).unwrap().to_f32().unwrap();
                    assert_eq!(
                        one.routed_fraction().unwrap(),
                        joint.window_routed_fraction(window).unwrap()
                    );
                    assert!(
                        expected
                            .iter()
                            .zip(&actual[start * width..])
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "window {window}, VSA {vsa}, gate {gated}, FP16 {half}, INT8 {int8}"
                    );
                }
                if !vsa {
                    assert_ne!(
                        joint.window_routed_fraction(0).unwrap(),
                        joint.window_routed_fraction(1).unwrap()
                    );
                }
            }
        }
    }

    #[test]
    fn sparse_row_bounds_follow_the_kernel_precision() {
        let tokens = 1 << 17;
        assert!(fits_rows(tokens, 128, 1, false));
        assert!(!fits_rows(tokens, 128, 1, true));
        assert!(fits_rows(tokens - 1, 64, 2, true));
        assert!(!fits_rows(tokens, 64, 2, true));
        assert!(!fits_rows(tokens, 128, 2, false));
    }

    #[test]
    fn sparse_windows_reject_empty_and_out_of_range_batches() {
        let device = Device::new().unwrap();
        let layout = PackedLayout::text_to_video(71, 5, 12, 24, 40);
        let sol = |n| {
            SparsePass::sol_windows(
                &device,
                layout.len(),
                3,
                1.3,
                SparseSinks::for_layout(&layout),
                n,
            )
        };
        assert!(sol(0).is_err());
        assert!(sol(usize::MAX).is_err());
        let q =
            Array::from_f32(&device, layout.len(), 3 * HEAD, &inputs(layout.len(), 3, 1)).unwrap();
        let single = AttentionInputs::from_arrays(&q, &q, &q, 3, false).unwrap();
        assert!(sol(2).unwrap().attend(&single, None).is_err());
    }

    #[test]
    fn int8_scores_stay_near_the_references() {
        let device = Device::new().unwrap();
        if !device.supports_tensor_ops() {
            return;
        }
        let scale = (HEAD as f32).sqrt().recip();
        let heads = 2;

        let layout = PackedLayout::text_to_video(100, 3, 16, 24, 20);
        let tokens = layout.len();
        let sinks = SparseSinks::for_layout(&layout);
        let (inputs, [q, k, v]) = quantized_inputs(&device, tokens, heads, [1, 2, 3]);
        let (expected, _) =
            mmh3_core::dit::sparse::reference(&q, &k, &v, tokens, heads, HEAD, 1.3, scale, sinks);
        let out = SparsePass::sol(&device, tokens, heads, 1.3, sinks)
            .unwrap()
            .attend(&inputs, None)
            .unwrap()
            .to_f32()
            .unwrap();
        let difference = largest_difference(&out, &expected);
        assert!(
            difference < 3e-2,
            "Sol-Attn: {difference} from the reference"
        );

        let layout = PackedLayout::text_to_video(70, 5, 12, 24, 40);
        let plan = VsaPlan::for_layout(&layout);
        let tokens = layout.len();
        let kept = plan.kept_video_tiles(0.5);
        let (inputs, [q, k, v]) = quantized_inputs(&device, tokens, heads, [4, 5, 6]);
        let expected =
            mmh3_core::dit::vsa::reference(&q, &k, &v, None, &plan, heads, HEAD, scale, kept);
        let out = SparsePass::vsa(&device, &plan, heads, kept)
            .unwrap()
            .attend(&inputs, None)
            .unwrap()
            .to_f32()
            .unwrap();
        let difference = largest_difference(&out, &expected);
        assert!(difference < 3e-2, "VSA: {difference} from the reference");
    }

    #[test]
    #[ignore = "run alone on an idle GPU in release mode"]
    fn profile_sol_threshold() {
        let device = Device::new().unwrap();
        let half = device.supports_tensor_ops();
        let heads = 8;
        for frames in [7, 12, 22, 32, 52] {
            let layout = PackedLayout::text_to_video(48, frames, 24, 42, 80);
            let tokens = layout.len();
            let [q, k, v] = [1, 2, 3].map(|seed| {
                Array::from_f32(&device, tokens, heads * HEAD, &inputs(tokens, heads, seed))
                    .unwrap()
            });
            let input = AttentionInputs::from_arrays(&q, &k, &v, heads, half).unwrap();
            let sol = SparsePass::sol(
                &device,
                tokens,
                heads,
                1.3,
                SparseSinks::for_layout(&layout),
            )
            .unwrap();
            let mut times = [Vec::new(), Vec::new()];
            for i in 0..12 {
                let index = i % 2;
                let start = std::time::Instant::now();
                let result = if index == 0 {
                    input.attend()
                } else {
                    sol.attend(&input, None)
                }
                .unwrap();
                device.synchronize().unwrap();
                let ms = start.elapsed().as_secs_f64() * 1e3;
                if i < 2 {
                    assert!(result.to_f32().unwrap().iter().all(|v| v.is_finite()));
                } else {
                    times[index].push(ms);
                }
            }
            let [dense, sparse] = times.map(|mut samples| {
                samples.sort_by(f64::total_cmp);
                samples[2]
            });
            let routed = sol.routed_fraction().unwrap().unwrap() * 100.0;
            println!(
                "{tokens} tokens, {heads} heads, half={half}: dense {dense:.2} ms, Sol {sparse:.2} ms ({routed:.1}% routed)"
            );
        }
    }

    #[test]
    fn sol_attn_matches_the_reference() {
        let device = Device::new().unwrap();
        for tail in [31, 32, 33, 44] {
            check_sol_tail(&device, tail);
        }
    }

    fn check_sol_tail(device: &Device, tail: usize) {
        let layout = PackedLayout::text_to_video(56 + tail, 3, 16, 24, 20);
        let (tokens, heads) = (layout.len(), 2);
        assert_eq!(tokens % SPARSE_BLOCK, tail);
        let sinks = SparseSinks::for_layout(&layout);
        let (q, k, v) = (
            inputs(tokens, heads, 1),
            inputs(tokens, heads, 2),
            inputs(tokens, heads, 3),
        );
        let scale = (HEAD as f32).sqrt().recip();
        let (expected, routed) =
            mmh3_core::dit::sparse::reference(&q, &k, &v, tokens, heads, HEAD, 1.3, scale, sinks);
        assert!(routed < 1.0, "every block routed, which tests nothing");
        let upload = |x: &[f32]| Array::from_f32(device, tokens, heads * HEAD, x).unwrap();
        for (half, tolerance) in precisions(device) {
            let sparse = SparsePass::sol(device, tokens, heads, 1.3, sinks).unwrap();
            let inputs =
                AttentionInputs::from_arrays(&upload(&q), &upload(&k), &upload(&v), heads, half)
                    .unwrap();
            let out = sparse.attend(&inputs, None).unwrap().to_f32().unwrap();
            assert!(out.iter().all(|value| value.is_finite()));
            let difference = largest_difference(&out, &expected);
            assert!(
                difference < tolerance,
                "FP16 {half}: {difference} from the reference"
            );
            let fraction = sparse.routed_fraction().unwrap().unwrap();
            assert!(
                (fraction - routed).abs() < 1e-9,
                "{fraction} against {routed}"
            );
        }
    }

    #[test]
    fn vsa_keeps_every_tile_when_a_score_bucket_exactly_fills_the_quota() {
        let device = Device::new().unwrap();
        let query = Array::from_f32(&device, 1, HEAD, &[1.; HEAD]).unwrap();
        let coarse = device.alloc(HEAD * 4, None).unwrap();
        for tiles in [
            127, 128, 129, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025, MAX_TILES,
        ] {
            let lengths = 1u32.to_ne_bytes().repeat(tiles);
            let lengths = device.alloc(lengths.len(), Some(&lengths)).unwrap();
            // The sign bit selects both positives and both zeros in the first case. In
            // the second, only the next bit fills the remaining two places.
            for scores in [[3., 0., 0., 1.], [3., -1., -0.5, 1.]] {
                let wanted = [7, 31, 32, tiles - 1];
                let mut keys = vec![0.; tiles * HEAD];
                for key in keys.as_chunks_mut::<HEAD>().0 {
                    key[0] = -4.;
                }
                for (tile, score) in wanted.into_iter().zip(scores) {
                    keys[tile * HEAD] = score;
                }
                let keys = Array::from_f32(&device, tiles, HEAD, &keys).unwrap();
                let counts = device.alloc(4, Some(&[0xff; 4])).unwrap();
                let routes = device
                    .alloc(2 * tiles, Some(&vec![0xff; 2 * tiles]))
                    .unwrap();
                device
                    .run(
                        "vsa_select",
                        &[
                            &query.buffer,
                            &keys.buffer,
                            &keys.buffer,
                            &lengths,
                            &routes,
                            &counts,
                            &coarse,
                        ],
                        &[tiles as u32, 1, 0, 4, 1f32.to_bits(), 0],
                        1,
                        true,
                    )
                    .unwrap();
                let mut expected = vec![0xff; 2 * tiles];
                for (slot, tile) in expected.as_chunks_mut::<2>().0.iter_mut().zip(wanted) {
                    *slot = (tile as u16).to_ne_bytes();
                }
                assert_eq!(counts.to_bytes().unwrap(), 4u32.to_ne_bytes());
                assert_eq!(routes.to_bytes().unwrap(), expected, "tiles={tiles}");
            }
        }
    }

    #[test]
    fn vsa_breaks_ties_in_tile_order_across_the_simd_cutoffs() {
        let device = Device::new().unwrap();
        let prefix_tiles = 3;
        let kept = 35;
        for (video_tiles, offset) in [128, 256, 512, 1024]
            .into_iter()
            .flat_map(|n| [n - 1, n, n + 1])
            .flat_map(|tiles| [(tiles, 0.), (tiles, -1.)])
        {
            let tiles = prefix_tiles + video_tiles;
            let pass = SparsePass::new(
                &device,
                Routing::Vsa { prefix_tiles, kept },
                tiles,
                1,
                &(0..tiles).collect::<Vec<_>>(),
                &vec![1; tiles],
                1,
            )
            .unwrap();
            // The last video tile wins outright. The tie for the remaining places spans lanes.
            let q = Array::from_f32(&device, tiles, HEAD, &vec![1.; tiles * HEAD]).unwrap();
            let mut data = vec![0.; tiles * HEAD];
            data[(tiles - 1) * HEAD] = 1.;
            let v = Array::from_f32(&device, tiles, HEAD, &data).unwrap();
            // Shifting every score equally keeps both softmaxes unchanged while
            // moving the tie to the negative part of the ordered key space.
            for key in data.as_chunks_mut::<HEAD>().0 {
                key[0] += offset;
            }
            let k = Array::from_f32(&device, tiles, HEAD, &data).unwrap();
            let inputs = AttentionInputs::from_arrays(&q, &k, &v, 1, false).unwrap();
            let out = pass.attend(&inputs, Some(&q)).unwrap().to_f32().unwrap();

            let counts = pass.counts.to_bytes().unwrap();
            let routes = pass.routes.to_bytes().unwrap();
            let count = prefix_tiles + kept;
            // Only the last tile contributes a value, once in each softmax.
            let weight = (HEAD as f32).sqrt().recip().exp();
            let last = |n: usize| weight / ((n - 1) as f32 + weight);
            let expected: Vec<u8> = (0..count - 1)
                .chain([tiles - 1])
                .flat_map(|tile| (tile as u16).to_ne_bytes())
                .collect();
            for row in prefix_tiles..tiles {
                assert!((out[row * HEAD] - (last(count) + last(tiles))).abs() < 1e-5);
                assert_eq!(&counts[row * 4..][..4], &(count as u32).to_ne_bytes());
                assert_eq!(
                    &routes[row * tiles * 2..][..expected.len()],
                    expected.as_slice()
                );
            }
        }
    }

    #[test]
    fn vsa_matches_the_reference_with_and_without_a_gate() {
        let device = Device::new().unwrap();
        // 70 text tokens, 2 × 40 audio rows and a video grid of 5 × 6 × 12 patches, which cuts
        // tiles shorter than 64 at the edges of the grid.
        let layout = PackedLayout::text_to_video(70, 5, 12, 24, 40);
        let plan = VsaPlan::for_layout(&layout);
        let (tokens, heads) = (layout.len(), 2);
        let kept = plan.kept_video_tiles(0.5);
        assert!(
            kept < plan.video_tiles(),
            "every tile kept, which tests nothing"
        );
        let (q, k, v, g) = (
            inputs(tokens, heads, 4),
            inputs(tokens, heads, 5),
            inputs(tokens, heads, 6),
            inputs(tokens, heads, 7),
        );
        let scale = (HEAD as f32).sqrt().recip();
        let upload = |x: &[f32]| Array::from_f32(&device, tokens, heads * HEAD, x).unwrap();
        for gate in [None, Some(&g)] {
            let expected = mmh3_core::dit::vsa::reference(
                &q,
                &k,
                &v,
                gate.map(Vec::as_slice),
                &plan,
                heads,
                HEAD,
                scale,
                kept,
            );
            for (half, tolerance) in precisions(&device) {
                let sparse = SparsePass::vsa(&device, &plan, heads, kept).unwrap();
                let inputs = AttentionInputs::from_arrays(
                    &upload(&q),
                    &upload(&k),
                    &upload(&v),
                    heads,
                    half,
                )
                .unwrap();
                let out = sparse
                    .attend(&inputs, gate.map(|g| upload(g)).as_ref())
                    .unwrap()
                    .to_f32()
                    .unwrap();
                let difference = largest_difference(&out, &expected);
                assert!(
                    difference < tolerance,
                    "FP16 {half} with a gate {}: {difference} from the reference",
                    gate.is_some()
                );
            }
        }
    }
}

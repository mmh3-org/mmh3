//! Veda's block-sparse attention over the DiT's heads of 128, as mmh3-core's `dit::veda`
//! describes it, on the attention kernels of `sparse`. ops.metal says what each kernel does.

use crate::{
    Buffer, Device, Error, Region, Result,
    ops::{Array, AttentionInputs},
};
use mmh3_core::dit::{
    layout::PackedLayout,
    veda::{self, TilePlan, VEDA_TILE, VedaPredictor, VedaTiling},
};
use mmh3_core::{
    safetensors::DType,
    streaming::{Arrangement, Files, Piece},
};

const HEAD: usize = 128;
/// The most tiles of 128 a selection scores in threadgroup memory, `SPARSE_MAX_TILES` in ops.metal.
const MAX_TILES: usize = 4096;
/// Video tiles one threadgroup of veda_project projects, `VEDA_PROJECT_TILES` in ops.metal.
const PROJECT_TILES: usize = 8;

/// A predictor on the device: every layer's projections and the plans they were trained with.
pub struct VedaWeights {
    layers: usize,
    heads: usize,
    plans: Vec<TilePlan>,
    query: Buffer,
    key: Buffer,
    query_scales: Buffer,
    key_scales: Buffer,
    /// The target grid whose plan was last announced.
    announced: std::cell::Cell<Option<[usize; 3]>>,
}

impl VedaWeights {
    pub(crate) fn allocated_bytes(&self) -> usize {
        self.query.0.reserved
            + self.key.0.reserved
            + self.query_scales.0.reserved
            + self.key_scales.0.reserved
    }

    pub fn new(device: &Device, predictor: &VedaPredictor) -> Result<Self> {
        let bytes = Self::projection_bytes(predictor, Vec::len)?;
        let upload = |which: usize| -> Result<Buffer> {
            let mut region = Region::new(bytes)?;
            let target = Region::spare_mut(&mut region).expect("a new region has one owner");
            for (block, layer) in target[..bytes]
                .chunks_exact_mut(bytes / predictor.layers)
                .zip(&predictor.projections)
            {
                block.write_copy_of_slice(&layer[which].fp8);
            }
            device.wrap(&region, 0, bytes)
        };
        Self::assemble(device, predictor, upload(0)?, upload(1)?)
    }

    pub(crate) fn read(
        device: &Device,
        files: &Files,
        predictor: &VedaPredictor<Piece>,
    ) -> Result<Self> {
        let bytes = Self::projection_bytes(predictor, |piece| piece.bytes)?;
        let mut unit = crate::streaming::unit("Veda");
        for (which, name) in ["query", "key"].into_iter().enumerate() {
            let pieces = predictor
                .projections
                .iter()
                .map(|pair| pair[which].fp8.clone())
                .collect();
            unit.insert(
                name,
                DType::F8E4M3,
                vec![predictor.layers, predictor.heads, 3 * HEAD, HEAD],
                pieces,
                Arrangement::Contiguous,
            );
        }
        let region = crate::streaming::read_unit(files, &unit)?;
        let projection = |i: usize| device.wrap(&region, unit.tensors()[i].offset, bytes);
        Self::assemble(device, predictor, projection(0)?, projection(1)?)
    }

    fn projection_bytes<W>(
        predictor: &VedaPredictor<W>,
        len: impl Fn(&W) -> usize,
    ) -> Result<usize> {
        if predictor.head_dim != HEAD {
            return Err(Error::new(format!(
                "Veda on Metal takes heads of {HEAD}, not {}",
                predictor.head_dim
            )));
        }
        let bytes = predictor
            .heads
            .checked_mul(3 * HEAD * HEAD)
            .filter(|&n| n != 0)
            .ok_or_else(|| Error::new("invalid Veda head count".into()))?;
        if predictor.layers != predictor.projections.len()
            || predictor
                .projections
                .iter()
                .flatten()
                .any(|p| len(&p.fp8) != bytes || p.scales.len() != predictor.heads)
        {
            return Err(Error::new(
                "Veda projections do not match the layer and head counts".into(),
            ));
        }
        // veda_project addresses the whole projection with a uint offset.
        predictor
            .layers
            .checked_mul(bytes)
            .filter(|&n| n != 0 && u32::try_from(n).is_ok() && n <= isize::MAX as usize / 2)
            .ok_or_else(|| Error::new("invalid Veda projection size".into()))
    }

    fn assemble<W>(
        device: &Device,
        predictor: &VedaPredictor<W>,
        query: Buffer,
        key: Buffer,
    ) -> Result<Self> {
        let scales = |which: usize| -> Result<Buffer> {
            let scales: Vec<u8> = predictor
                .projections
                .iter()
                .flat_map(|layer| layer[which].scales.iter().flat_map(|s| s.to_ne_bytes()))
                .collect();
            device.alloc(scales.len(), Some(&scales))
        };
        Ok(Self {
            layers: predictor.layers,
            heads: predictor.heads,
            plans: predictor.plans.clone(),
            query,
            key,
            query_scales: scales(0)?,
            key_scales: scales(1)?,
            announced: std::cell::Cell::new(None),
        })
    }

    pub fn layers(&self) -> usize {
        self.layers
    }

    pub fn heads(&self) -> usize {
        self.heads
    }
}

/// The tables of one tile shape of the target: the sequence's order, its tiles of 128 and the
/// tiles of 64 the attention runs on, and each video query tile's budgets.
struct Shape {
    tiles: usize,
    video: usize,
    reference: usize,
    orders: Vec<Buffer>,
    starts: Buffer,
    lengths: Buffer,
    small_starts: Buffer,
    small_lengths: Buffer,
    allowed: Buffer,
}

impl Shape {
    fn new(
        device: &Device,
        tiling: &VedaTiling,
        windows: usize,
        sparsity: f64,
        reference_sparsity: f64,
    ) -> Result<Self> {
        let tiles = tiling.tiles();
        if tiling.video_tiles > MAX_TILES || 2 * tiles > u16::MAX as usize {
            return Err(Error::new(format!(
                "Veda takes up to {MAX_TILES} video tiles of {VEDA_TILE} tokens, not {}",
                tiling.video_tiles
            )));
        }
        let table = |values: &mut dyn Iterator<Item = usize>| -> Result<Buffer> {
            let bytes: Vec<u8> = values
                .flat_map(|value| (value as u32).to_ne_bytes())
                .collect();
            device.alloc(
                bytes.len().max(4),
                (!bytes.is_empty()).then_some(&bytes[..]),
            )
        };
        let blocks = veda::column_blocks(tiling, sparsity, reference_sparsity);
        // The reference block's count, then the generated block's, for each video query tile.
        let allowed = (0..tiling.video_tiles).flat_map(|row| {
            let generated = blocks.last().expect("a generated block");
            let reference = if blocks.len() == 2 {
                blocks[0].allowed(row)
            } else {
                0
            };
            [reference, generated.allowed(row)]
        });
        Ok(Self {
            tiles,
            video: tiling.video_tiles,
            reference: tiling.reference_tiles,
            // Gather and scatter address the whole batch. The predictor and attention
            // see a single sequence in tile order and reuse the same scratch buffers.
            orders: (0..windows)
                .map(|index| {
                    let base = index * tiling.order.len();
                    table(&mut tiling.order.iter().map(|&row| base + row))
                })
                .collect::<Result<_>>()?,
            starts: table(&mut tiling.tile_starts.iter().copied())?,
            lengths: table(&mut tiling.tile_lengths.iter().copied())?,
            small_starts: table(
                &mut tiling
                    .tile_starts
                    .iter()
                    .flat_map(|&start| [start, start + VEDA_TILE / 2]),
            )?,
            small_lengths: table(&mut tiling.tile_lengths.iter().flat_map(|&length| {
                [
                    length.min(VEDA_TILE / 2),
                    length.saturating_sub(VEDA_TILE / 2),
                ]
            }))?,
            allowed: table(&mut allowed.into_iter())?,
        })
    }
}

/// A head group of a layer: its shape and its heads.
struct Group {
    shape: usize,
    members: usize,
    heads: Buffer,
}

/// A head group's copies of a block's attention inputs in tile order and its attention's output,
/// FP16 or FP32 as the inputs are, and the INT8 queries and keys with their scales when the inputs
/// have them.
struct Copies {
    half: bool,
    query: Buffer,
    key: Buffer,
    value: Buffer,
    attended: Buffer,
    quantized: Option<[Buffer; 3]>,
}

struct Window {
    kept: Buffer,
    pairs: std::cell::Cell<usize>,
}

/// Veda over independent sequences with one target grid. Its scratch memory serves every block
/// and head group of a call in turn, since fresh memory for each would stay taken until the GPU had
/// run the blocks.
pub struct VedaPass<'a> {
    weights: &'a VedaWeights,
    rows: usize,
    shapes: Vec<Option<Shape>>,
    groups: Vec<Vec<Group>>,
    pooled_queries: Buffer,
    pooled_keys: Buffer,
    projected_queries: Buffer,
    projected_keys: Buffer,
    routes: Buffer,
    counts: Buffer,
    windows: Vec<Window>,
    /// The most heads a group has.
    members: usize,
    copies: std::cell::RefCell<Option<Copies>>,
}

impl<'a> VedaPass<'a> {
    pub fn new(
        weights: &'a VedaWeights,
        layout: &PackedLayout,
        sparsity: f64,
        reference_sparsity: f64,
    ) -> Result<Self> {
        Self::windows(weights, layout, sparsity, reference_sparsity, 1)
    }

    pub(crate) fn windows(
        weights: &'a VedaWeights,
        layout: &PackedLayout,
        sparsity: f64,
        reference_sparsity: f64,
        windows: usize,
    ) -> Result<Self> {
        if !crate::sparse::fits_rows(layout.len(), weights.heads, windows, false) {
            return Err(Error::new(
                "Veda batch exceeds the supported row range".into(),
            ));
        }
        let device = &weights.query.0.device;
        let grid = veda::target_grid(layout);
        let (plan, exact) = veda::select_plan(&weights.plans, grid)
            .ok_or_else(|| Error::new("a Veda predictor without tile plans".into()))?;
        if weights.announced.replace(Some(grid)) != Some(grid) {
            let trained = if exact {
                "which the predictor was trained for"
            } else {
                "the nearest the predictor was trained for"
            };
            println!(
                "Veda tiles the {}×{}×{} video grid with plan {}, {trained}",
                grid[0], grid[1], grid[2], plan.name
            );
        }
        let tile_references = reference_sparsity > 0.0;
        let mut shapes: Vec<Option<Shape>> = (0..plan.shapes.len()).map(|_| None).collect();
        let mut groups = Vec::with_capacity(weights.layers);
        for layer in 0..weights.layers {
            let mut layer_groups = Vec::new();
            for (shape, heads) in plan.head_groups(layer) {
                if shapes[shape].is_none() {
                    let tiling = VedaTiling::new(layout, plan.shapes[shape], tile_references);
                    shapes[shape] = Some(Shape::new(
                        device,
                        &tiling,
                        windows,
                        sparsity,
                        reference_sparsity,
                    )?);
                }
                let bytes: Vec<u8> = heads
                    .iter()
                    .flat_map(|&head| (head as u32).to_ne_bytes())
                    .collect();
                layer_groups.push(Group {
                    shape,
                    members: heads.len(),
                    heads: device.alloc(bytes.len(), Some(&bytes))?,
                });
            }
            groups.push(layer_groups);
        }

        let built = || shapes.iter().flatten();
        let members = groups
            .iter()
            .flatten()
            .map(|group| group.members)
            .max()
            .unwrap_or(1);
        let video = built().map(|shape| shape.video).max().unwrap_or(1).max(1);
        let small = built().map(|shape| 2 * shape.tiles).max().unwrap_or(1);
        let floats = |count: usize| device.alloc(count * 4, None);
        Ok(Self {
            weights,
            rows: layout.len(),
            pooled_queries: floats(members * video * 3 * HEAD)?,
            pooled_keys: floats(members * video * 3 * HEAD)?,
            projected_queries: floats(members * video * HEAD)?,
            projected_keys: floats(members * video * HEAD)?,
            routes: device.alloc(members * small * small * 2, None)?,
            counts: device.alloc(members * small * 4, None)?,
            windows: (0..windows)
                .map(|_| {
                    Ok(Window {
                        kept: device.alloc(4, Some(&[0; 4]))?,
                        pairs: std::cell::Cell::new(0),
                    })
                })
                .collect::<Result<_>>()?,
            members,
            copies: std::cell::RefCell::new(None),
            shapes,
            groups,
        })
    }

    /// Block `layer`'s attention of `inputs`, in the packed order and in their precision: FP16 on
    /// the matrix units or FP32.
    pub fn attend(&self, inputs: &AttentionInputs, layer: usize) -> Result<Array> {
        let heads = self.weights.heads;
        if inputs.rows != self.rows * self.windows.len()
            || !crate::sparse::fits_rows(self.rows, heads, 1, inputs.half)
            || inputs.heads != heads
            || inputs.dim != HEAD
            || layer >= self.groups.len()
        {
            return Err(Error::new(
                "Veda attention inputs do not match its sequence".into(),
            ));
        }
        let device = &inputs.query.0.device;
        let rows = self.rows;
        let out = Array::empty(device, inputs.rows, heads * HEAD)?;
        let mut copies = self.copies.borrow_mut();
        if copies.as_ref().is_none_or(|c| {
            c.half != inputs.half || c.quantized.is_some() != inputs.quantized.is_some()
        }) {
            let element = if inputs.half { 2 } else { 4 };
            let copy = |element: usize| device.alloc(rows * self.members * HEAD * element, None);
            *copies = Some(Copies {
                half: inputs.half,
                query: copy(element)?,
                key: copy(element)?,
                value: copy(element)?,
                attended: copy(4)?,
                quantized: inputs
                    .quantized
                    .as_ref()
                    .map(|_| -> Result<[Buffer; 3]> {
                        Ok([
                            copy(1)?,
                            copy(1)?,
                            device.alloc(2 * rows * self.members * 4, None)?,
                        ])
                    })
                    .transpose()?,
            });
        }
        let copies = copies.as_ref().expect("copies for these inputs");
        for index in 0..self.windows.len() {
            self.attend_window(inputs, layer, index, copies, &out)?;
        }
        Ok(out)
    }

    fn attend_window(
        &self,
        inputs: &AttentionInputs,
        layer: usize,
        index: usize,
        copies: &Copies,
        out: &Array,
    ) -> Result<()> {
        let device = &inputs.query.0.device;
        let (heads, rows) = (self.weights.heads, self.rows);
        let scale = (HEAD as f32).sqrt().recip();
        let Copies {
            query,
            key,
            value,
            attended,
            quantized: quantized_copies,
            ..
        } = copies;
        for group in &self.groups[layer] {
            let shape = self.shapes[group.shape]
                .as_ref()
                .expect("a shape for every group");
            let members = group.members;
            let order = &shape.orders[index];
            let gather = |source: &Buffer, words: usize, offsets: [usize; 2], copy: &Buffer| {
                device.run(
                    "veda_gather",
                    &[source, copy, order, &group.heads],
                    &[
                        rows as u32,
                        heads as u32,
                        members as u32,
                        words as u32,
                        offsets[0] as u32,
                        offsets[1] as u32,
                    ],
                    rows * members * words,
                    false,
                )
            };
            let words = HEAD * if inputs.half { 2 } else { 4 } / 4;
            gather(&inputs.query, words, [0, 0], query)?;
            gather(&inputs.key, words, [0, 0], key)?;
            gather(&inputs.value, words, [0, 0], value)?;

            let (tiles, video) = (shape.tiles as u32, shape.video as u32);
            device.run(
                "veda_pool",
                &[
                    query,
                    key,
                    &shape.starts,
                    &shape.lengths,
                    &self.pooled_queries,
                    &self.pooled_keys,
                ],
                &[video, members as u32, inputs.half as u32],
                shape.video * members.div_ceil(2),
                true,
            )?;
            for (pooled, weights, scales, projected) in [
                (
                    &self.pooled_queries,
                    &self.weights.query,
                    &self.weights.query_scales,
                    &self.projected_queries,
                ),
                (
                    &self.pooled_keys,
                    &self.weights.key,
                    &self.weights.key_scales,
                    &self.projected_keys,
                ),
            ] {
                device.run(
                    "veda_project",
                    &[pooled, weights, scales, &group.heads, projected],
                    &[video, members as u32, layer as u32, heads as u32],
                    members * shape.video.div_ceil(PROJECT_TILES),
                    true,
                )?;
            }
            let window = &self.windows[index];
            device.run(
                "veda_select",
                &[
                    &self.projected_queries,
                    &self.projected_keys,
                    &shape.lengths,
                    &shape.allowed,
                    &self.routes,
                    &self.counts,
                    &window.kept,
                ],
                &[tiles, video, shape.reference as u32, scale.to_bits()],
                shape.tiles * members,
                true,
            )?;
            // Selection will count the kept pairs even if the next dispatch fails.
            window
                .pairs
                .set(window.pairs.get() + members * shape.video * shape.video);

            let parameters = [
                2 * tiles,
                members as u32,
                1,
                0,
                (scale * std::f32::consts::LOG2_E).to_bits(),
            ];
            let tables = [
                &shape.small_starts,
                &shape.small_lengths,
                &self.routes,
                &self.counts,
            ];
            // VSA without a gate reads neither the tails nor the key means nor the gate.
            let unused = &self.counts;
            if let (Some(quantized), Some([query8, key8, scales])) =
                (&inputs.quantized, quantized_copies)
            {
                gather(&quantized.query, HEAD / 4, [0, 0], query8)?;
                gather(&quantized.key, HEAD / 4, [0, 0], key8)?;
                gather(&quantized.scales, 1, [0, 0], scales)?;
                // All query scales precede all key scales, including the other seeds.
                gather(&quantized.scales, 1, [inputs.rows, rows], scales)?;
                let mut parameters = parameters.to_vec();
                parameters.push(rows as u32);
                device.run(
                    "mpp_sparse_attention_int8_128",
                    &[
                        query, key, value, attended, tables[0], tables[1], tables[2], tables[3],
                        unused, unused, unused, query8, key8, scales,
                    ],
                    &parameters,
                    2 * shape.tiles * members,
                    true,
                )?;
            } else {
                let (name, threadgroups) = if inputs.half {
                    ("mpp_sparse_attention_128", 2 * shape.tiles * members)
                } else {
                    ("attention_sparse_128", 2 * shape.tiles * members * 8)
                };
                device.run(
                    name,
                    &[
                        query, key, value, attended, tables[0], tables[1], tables[2], tables[3],
                        unused, unused, unused,
                    ],
                    &parameters,
                    threadgroups,
                    true,
                )?;
            }
            device.run(
                "veda_scatter",
                &[attended, &out.buffer, order, &group.heads],
                &[rows as u32, heads as u32, members as u32],
                rows * members * HEAD,
                false,
            )?;
        }
        Ok(())
    }

    /// The fraction of the video tile pairs the query tiles kept, over the blocks attended so far,
    /// or None before any.
    pub fn kept_fraction(&self) -> Result<Option<f64>> {
        self.window_kept_fraction(0)
    }

    pub(crate) fn window_kept_fraction(&self, index: usize) -> Result<Option<f64>> {
        let window = &self.windows[index];
        let pairs = window.pairs.get();
        if pairs == 0 {
            return Ok(None);
        }
        let bytes = window.kept.to_bytes()?;
        let kept = u32::from_ne_bytes(bytes[..4].try_into().expect("four bytes"));
        Ok(Some(kept as f64 / pairs as f64))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mmh3_core::dit::{
        layout::KeyframeShape,
        veda::{Projection, TileShape},
    };
    use mmh3_core::numeric::{f16_to_f32, f32_to_f16};

    /// Values that spread the scores, rounded to FP16 so that both precisions read the same ones.
    fn inputs(tokens: usize, heads: usize, seed: usize) -> Vec<f32> {
        (0..tokens * heads * HEAD)
            .map(|index| {
                let token = index / (heads * HEAD);
                let wave = ((index * 7919 + seed * 104_729) % 1009) as f32 / 1009.0 - 0.5;
                f16_to_f32(f32_to_f16(
                    wave * 2.5 + (token as f32 / 37.0 + seed as f32).sin(),
                ))
            })
            .collect()
    }

    /// A predictor of two blocks of three heads, which share a shape in the first block and not in
    /// the second, with FP8 projections of no infinities or NaNs.
    fn predictor() -> VedaPredictor {
        let (layers, heads) = (2, 3);
        let projection = |seed: usize| Projection {
            fp8: (0..heads * 3 * HEAD * HEAD)
                .map(|index| {
                    let bits = (index * 2_654_435_761 + seed * 40_503) >> 7;
                    (bits % 0x60) as u8 | if bits & 0x100 != 0 { 0x80 } else { 0 }
                })
                .collect(),
            scales: (0..heads).map(|head| 0.002 + 0.001 * head as f32).collect(),
        };
        VedaPredictor {
            layers,
            heads,
            head_dim: HEAD,
            keep_ratio: 0.5,
            plans: vec![TilePlan {
                name: "test".into(),
                grid: [5, 8, 12],
                shapes: vec![
                    TileShape::new(4, 4, 8).unwrap(),
                    TileShape::new(2, 8, 8).unwrap(),
                ],
                head_shape: vec![vec![1, 1, 1], vec![0, 1, 0]],
            }],
            projections: (0..layers)
                .map(|layer| [projection(2 * layer), projection(2 * layer + 1)])
                .collect(),
        }
    }

    #[test]
    fn projections_keep_their_layers_and_head_scales() {
        let device = Device::new().unwrap();
        let mut expected = predictor();
        for (i, p) in expected.projections.iter_mut().flatten().enumerate() {
            for scale in &mut p.scales {
                *scale += i as f32;
            }
        }
        let weights = VedaWeights::new(&device, &expected).unwrap();
        let mut bytes = 0;
        for (i, (matrix, scales)) in [
            (&weights.query, &weights.query_scales),
            (&weights.key, &weights.key_scales),
        ]
        .into_iter()
        .enumerate()
        {
            let data = matrix.to_bytes().unwrap();
            let factors = scales.to_bytes().unwrap();
            for (layer, pair) in expected.projections.iter().enumerate() {
                let projection = &pair[i];
                let start = layer * projection.fp8.len();
                assert!(data[start..start + projection.fp8.len()] == projection.fp8);
                for (head, scale) in projection.scales.iter().enumerate() {
                    let at = (layer * expected.heads + head) * 4;
                    assert_eq!(factors[at..at + 4], scale.to_ne_bytes());
                }
                bytes += projection.fp8.len() + projection.scales.len() * 4;
            }
        }
        assert_eq!(weights.allocated_bytes(), bytes);
    }

    #[test]
    fn rejects_incomplete_veda_projections() {
        let device = Device::new().unwrap();
        let reject = |change: fn(&mut VedaPredictor)| {
            let mut p = predictor();
            change(&mut p);
            assert!(VedaWeights::new(&device, &p).is_err());
        };
        reject(|p| {
            p.projections[1][1].fp8.pop();
        });
        reject(|p| {
            p.projections[0][1].scales.pop();
        });
        reject(|p| {
            p.projections.pop();
        });
        reject(|p| {
            p.heads = usize::MAX;
        });
        reject(|p| {
            p.layers = 0;
            p.projections.clear();
        });
    }

    #[test]
    fn veda_scores_the_full_video_limit_with_a_global_tile() {
        let device = Device::new().unwrap();
        let video = MAX_TILES;
        let tiles = video + 1;
        let upload = |bytes: &[u8]| device.alloc(bytes.len(), Some(bytes)).unwrap();
        let query = upload(&[0; HEAD * 4]);
        let keys = upload(&vec![0; video * HEAD * 4]);
        let lengths = upload(&(VEDA_TILE as u32).to_ne_bytes().repeat(tiles));
        let allowed = upload(&[0u32, 1].map(u32::to_ne_bytes).concat());
        let row_bytes = 2 * tiles * size_of::<u16>();
        let routes = upload(&vec![0; 2 * row_bytes]);
        let counts = upload(&[0; 8]);
        let kept = upload(&[0; 4]);
        // One query produces two route rows and avoids a quadratic table at the limit.
        device
            .run(
                "veda_select",
                &[&query, &keys, &lengths, &allowed, &routes, &counts, &kept],
                &[tiles as u32, video as u32, 0, 1f32.to_bits()],
                1,
                true,
            )
            .unwrap();
        assert_eq!(kept.to_bytes().unwrap(), 1u32.to_ne_bytes());
        assert_eq!(counts.to_bytes().unwrap(), 4u32.to_ne_bytes().repeat(2));
        let global = (2 * video) as u16;
        let expected = [0, 1, global, global + 1].map(u16::to_ne_bytes).concat();
        for row in routes.to_bytes().unwrap().chunks_exact(row_bytes) {
            assert_eq!(&row[..expected.len()], expected);
        }
    }

    #[test]
    fn veda_preserves_empty_self_and_partial_tiles_across_blocks() {
        let device = Device::new().unwrap();
        let upload = |bytes: &[u8]| device.alloc(bytes.len(), Some(bytes)).unwrap();
        let query = upload(&[0; HEAD * 4]);
        let reference = 33;
        for generated in [32, 128, 256, 512, 1024]
            .into_iter()
            .flat_map(|n| [n - 1, n, n + 1])
            .chain([MAX_TILES - reference])
        {
            let video = reference + generated;
            let tiles = video + 3;
            let keys = upload(&vec![0; video * HEAD * 4]);
            let mut lengths = vec![0u32; tiles];
            for (tile, rows) in [
                (1, 1),
                (31, 65),
                (32, 128),
                (reference, 64),
                (video - 1, 127),
                (video, 65),
                (video + 2, 1),
            ] {
                lengths[tile] = rows;
            }
            let lengths = upload(
                &lengths
                    .into_iter()
                    .flat_map(u32::to_ne_bytes)
                    .collect::<Vec<_>>(),
            );
            // The empty query consumes one reference place. Only two generated tiles
            // are non-empty, so the larger quota must never admit a padding tile.
            let allowed = upload(&[3u32, 7].map(u32::to_ne_bytes).concat());
            let mut expected = vec![0xff; 2 * tiles * size_of::<u16>()];
            let global = 2 * video;
            let selected = [
                2,
                62,
                63,
                2 * reference,
                global - 2,
                global - 1,
                global,
                global + 1,
                global + 4,
            ];
            let routes = upload(&expected.repeat(2));
            let counts = upload(&[0xff; 8]);
            let kept = upload(&[0; 4]);
            device
                .run(
                    "veda_select",
                    &[&query, &keys, &lengths, &allowed, &routes, &counts, &kept],
                    &[tiles as u32, video as u32, reference as u32, 1f32.to_bits()],
                    1,
                    true,
                )
                .unwrap();
            for (slot, tile) in expected.as_chunks_mut::<2>().0.iter_mut().zip(selected) {
                *slot = (tile as u16).to_ne_bytes();
            }
            assert_eq!(kept.to_bytes().unwrap(), 5u32.to_ne_bytes());
            assert_eq!(
                counts.to_bytes().unwrap(),
                (selected.len() as u32).to_ne_bytes().repeat(2)
            );
            assert_eq!(
                routes.to_bytes().unwrap(),
                expected.repeat(2),
                "video={video}"
            );
        }
    }

    #[test]
    fn veda_keeps_each_seeds_rows_scales_and_counts_separate() {
        let device = Device::new().unwrap();
        let predictor = predictor();
        let weights = VedaWeights::new(&device, &predictor).unwrap();
        let layout = PackedLayout::text_to_video(71, 5, 16, 24, 40);
        let (rows, heads, windows) = (layout.len(), predictor.heads, 3);
        let width = heads * HEAD;
        let ones = Array::from_f32(&device, 1, HEAD, &[1.0; HEAD]).unwrap();
        let mut data = inputs(rows * windows, heads * 3, 17);
        for row in data.chunks_exact_mut(3 * width).skip(rows).take(rows) {
            row[..width].fill(0.0);
            for k in &mut row[width..2 * width] {
                *k *= 0.125;
            }
        }
        let qkv = Array::from_f32(&device, rows * windows, 3 * width, &data).unwrap();
        let pass = |count| VedaPass::windows(&weights, &layout, 0.5, 0.0, count);
        assert!(pass(0).is_err());
        assert!(pass(usize::MAX).is_err());
        for (half, int8) in [(false, false), (true, false), (true, true)] {
            if half && !device.supports_tensor_ops() {
                continue;
            }
            let prepare = |x: &Array| {
                x.attention_inputs(heads, (&ones, &ones), 1e-5, None, half, false, int8)
                    .unwrap()
            };
            let all = prepare(&qkv);
            let joint = pass(windows).unwrap();
            let cases: Vec<_> = (0..windows)
                .map(|index| {
                    let x = prepare(&qkv.slice(index * rows, rows, 0, 3 * width).unwrap());
                    (pass(1).unwrap(), x)
                })
                .collect();
            assert!(joint.attend(&cases[0].1, 0).is_err());
            for index in 0..windows {
                assert_eq!(joint.window_kept_fraction(index).unwrap(), None);
            }
            if int8 {
                let mut mixed = prepare(&qkv);
                // A scale on a second device makes the scale gather fail after selection.
                let scales = &mut mixed.quantized.as_mut().unwrap().scales;
                let data = scales.to_bytes().unwrap();
                *scales = Device::new()
                    .unwrap()
                    .alloc(data.len(), Some(&data))
                    .unwrap();
                let partial = pass(windows).unwrap();
                assert!(matches!(
                    partial.attend(&mixed, 0),
                    Err(error) if error.to_string().contains("different devices")
                ));
                let selected = partial.kept_fraction().unwrap();
                assert!(selected.is_some());
                assert_eq!(partial.window_kept_fraction(1).unwrap(), None);
                partial.attend(&all, 0).unwrap();
                assert_eq!(partial.kept_fraction().unwrap(), selected);
            }
            for layer in 0..predictor.layers {
                let actual = joint.attend(&all, layer).unwrap().to_f32().unwrap();
                assert_eq!(actual.len(), windows * rows * width);
                for (index, (one, inputs)) in cases.iter().enumerate() {
                    let expected = one.attend(inputs, layer).unwrap().to_f32().unwrap();
                    let start = index * rows * width;
                    let part = &actual[start..start + rows * width];
                    assert_eq!(part.len(), expected.len());
                    assert!(
                        expected
                            .iter()
                            .zip(part)
                            .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits()),
                        "window {index}, layer {layer}, FP16 {half}, INT8 {int8}"
                    );
                    let fraction = one.kept_fraction().unwrap().unwrap();
                    assert!(fraction > 0.0 && fraction <= 1.0);
                    assert_eq!(joint.window_kept_fraction(index).unwrap(), Some(fraction));
                }
            }
        }
    }

    #[test]
    fn veda_matches_the_reference() {
        let device = Device::new().unwrap();
        let predictor = predictor();
        let weights = VedaWeights::new(&device, &predictor).unwrap();
        // 70 text tokens, 2 × 40 audio rows and a video grid of 5 × 8 × 12 patches, alone and
        // after a keyframe, whose tiles the reference block keeps.
        let keyframe = [KeyframeShape {
            frame_index: 0,
            latent_frames: 1,
            audio_frames: 0,
        }];
        for keyframes in [&[][..], &keyframe[..]] {
            let layout = PackedLayout::new(70, 5, 16, 24, 40, keyframes, &[]);
            let (tokens, heads) = (layout.len(), predictor.heads);
            let (q, k, v) = (
                inputs(tokens, heads, 1),
                inputs(tokens, heads, 2),
                inputs(tokens, heads, 3),
            );
            let upload = |x: &[f32]| Array::from_f32(&device, tokens, heads * HEAD, x).unwrap();
            let plan = &predictor.plans[0];
            let tilings: Vec<Option<VedaTiling>> = plan
                .shapes
                .iter()
                .map(|&shape| Some(VedaTiling::new(&layout, shape, true)))
                .collect();
            let mut precisions = vec![(false, 1e-4)];
            if device.supports_tensor_ops() {
                precisions.push((true, 5e-3));
            }
            for (half, tolerance) in precisions {
                let pass = VedaPass::new(&weights, &layout, 0.5, 0.5).unwrap();
                let mut kept = 0;
                for layer in 0..predictor.layers {
                    let (expected, kept_here) = veda::reference(
                        &q,
                        &k,
                        &v,
                        heads,
                        HEAD,
                        &plan.head_shape[layer],
                        &tilings,
                        &predictor.projections[layer],
                        0.5,
                        0.5,
                    );
                    kept += kept_here;
                    let inputs = AttentionInputs::from_arrays(
                        &upload(&q),
                        &upload(&k),
                        &upload(&v),
                        heads,
                        half,
                    )
                    .unwrap();
                    let out = pass.attend(&inputs, layer).unwrap().to_f32().unwrap();
                    let difference = out
                        .iter()
                        .zip(&expected)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0, f32::max);
                    assert!(
                        difference < tolerance,
                        "FP16 {half}, {} keyframes, block {layer}: {difference} from the reference",
                        keyframes.len()
                    );
                }
                let pairs: usize = plan
                    .head_shape
                    .iter()
                    .flatten()
                    .map(|&shape| tilings[shape].as_ref().unwrap().video_tiles.pow(2))
                    .sum();
                let fraction = pass.kept_fraction().unwrap().unwrap();
                assert_eq!(fraction, kept as f64 / pairs as f64);
                assert!(
                    fraction < 0.9,
                    "kept {fraction} of the tiles, which tests little"
                );
            }
        }
    }
}

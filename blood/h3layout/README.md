# H3 layout

Use the [workspace compiler](../README.md#build-and-run) in a workspace containing both h3layout and h3sampler. The latter supplies the shared sigma shift. All dimensions and segment offsets are u64. Pixel constructors fail with std.Malformed on an invalid canvas or unrepresentable frame count.

```blood
let shape = h3layout.GenerationShape.new(640, 384, 73)?
let layout = shape.layout(47)
let image = h3layout.GenerationShape.image(2048, 2048)?
let still = image.layout(66)
let steps = h3layout.StepTimesteps.for_layout(layout, 0.7, 12.0, 3.0)
let ids = layout.modulation_rows(steps)
let time_ids = layout.timestep_ids(steps)
let angles = layout.rope_angles([1.0, 0.5])
let sinks = h3layout.SparseSinks.for_layout(layout)
let plan = h3layout.VsaPlan.for_layout(layout)
let cube_angles = plan.rope_angles(layout, [1.0, 0.5])
```

For latent sizes use PackedLayout.text_to_video(text_tokens, latent_frames, latent_height, latent_width, audio_frames) or PackedLayout.new with two additional slices of KeyframeShape and ReferenceShape. Use layout.set_text_modalities with one Modality per context token for vision blocks. Latent grids must have positive even spatial dimensions. Keyframe indices count pixel frames. Segment ends and sparse block ends are exclusive.

Positions are flat f64 triples in time, height, width order. RoPE angles are flat f32 rows with each axis multiplied by every inverse frequency after casting the coordinate to f32. Supply the model's inverse frequencies and call steps.time_embedding(table, grid, rank) with the row-major AdaLN curve. Timestep IDs index steps.values. Modulation rows index triples of video, text and audio projections. Both are flat u32 vectors.

VSA tile starts are absolute. Video order is relative to the video segment. The u32 tables gather rows from packed order into cube order. plan.sequence_order(layout.len()) includes the prefix. The two ID vectors are constant within the target video segment.

SolPlan.for_layout(layout) supplies the contiguous 64-token Metal block tables and sinks. SparseAttention.applies_to_step checks the step threshold only. Check layout.len() against min_tokens separately. VsaPlan.kept_video_tiles uses the Rust f64 ceiling and clamps the result to at least one. select_tiles takes one query's f32 scores and returns ascending u32 indices. Use the same layout to construct the plan and its angles. Tile tables require a sequence length that fits u32.

## Verification

From a workspace containing both packages, run `blood check h3layout`, `blood lint h3layout` and `blood test h3layout` with `BLOOD_JOBS=1`. To test only these two packages from the repository root without altering any existing workspace, use a fresh temporary workspace.

```sh
export BLOOD_JOBS=1
compiler="${BLOOD:-blood}"
mkdir -p target/tenx/layout-work
work=$(mktemp -d "$PWD/target/tenx/layout-work/test.XXXXXX")
cp -R blood/h3layout blood/h3sampler "$work/"
echo 'Workspace { members: ["h3layout", "h3sampler"] }' > "$work/workspace.blood"
(cd "$work" && "$compiler" check h3layout && "$compiler" lint h3layout && "$compiler" test h3layout)
```

The five Rust fixtures compare whole arrays using ordered 64-bit fingerprints of the floating-point bits and integer values. They use synthetic inverse frequencies and an AdaLN table. The optional Rust generator prints the expected words in test order. Regenerate from the repository root with the same scratch directory.

```sh
rustc --edition=2024 --crate-name mmh3_core --crate-type rlib crates/mmh3-core/src/lib.rs -o "$work/libmmh3_core.rlib"
rustc --edition=2024 --extern mmh3_core="$work/libmmh3_core.rlib" blood/h3layout/fixtures/oracle.rs -o "$work/oracle"
"$work/oracle"
```

The Blood tests and runtime use no Rust, Python, model files or GPU.

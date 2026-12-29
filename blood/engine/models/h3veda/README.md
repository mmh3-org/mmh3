# h3veda

Build one pass per packed sequence in the same graph as the DiT blocks.

```blood
let pass = h3veda.setup(mut g, prefix, layers, heads, plans, rows, target, references, sparsity, reference_sparsity)?
let x = h3veda.inputs(mut g, qkv, heads, q_norm, k_norm, epsilon, angles, .Half, per_head)?
let out = h3veda.attend(mut g, pass, x, layer)?
```

## Predictor and layout

The caller reads the safetensors header. Pass the metadata, layer count and head count to
`h3veda.bundle` to validate the bundle format
`miowtion-veda-predictor-v1`, dtype `float8_e4m3fn`, head dimension 128,
layer and head counts. Supply sparsities explicitly as f64 in [0, 1].
The usual target sparsity is 0.9. Register each projection in `g.tensors`
with its file identifier and payload offset. The prefix includes any separator.

* `{prefix}layers.{layer}.proj_q` and `proj_k` use F8_E4M3 or F8_E4M3FN
  with shape [heads, 384, 128].
* Append `.__scale` to each key for the F32 scale vector [heads].

Each projection binds one layer directly. The third parameter of
`veda_project` is therefore zero. The checkpoint reader must preserve raw
FP8 bytes. The Metal kernel decodes and scales them.

Pass plans in metadata order as `Plan { grid, shapes, head_shape }`.
Use `Grid { t, h, w }` in frames, patch rows and patch columns for both
grids and tile shapes. Flatten head_shape to zero-based u64 shape indices
in layer-major order. The pass exposes the chosen plan_index and transposed flag.

Use `Span { start, grid }` for the target and each rectangular keyframe or
reference video in packed order. Omit non-grid segments. Untiled rows stay
global. Zero reference sparsity keeps all references global.

## Execution and limits

Use .Float for FP32, .Half for matrix-unit FP16 or .Int8 for matrix-unit
FP16 with quantised Q/K. Output is packed FP32 [rows, heads × 128].
The wrapper calls `h3attn.inputs` once and retains its result as `x.original`.
It reads the prepared buffers through the typed accessors on h3attn.Inputs.

Use the existing Veda and sparse Metal kernels with 256 threads per grouped
dispatch. Retain `pass.kept` as a graph output if reading the cumulative
u32 kept count after execution. Divide by `pass.pairs` when non-zero, subject
to counter overflow. Tables support up to 4096 video tiles and 32767 total
tiles, subject to graph allocation limits.

Tests use synthetic descriptors and inspect graph operations and tables.
No model payload, device execution, numerical parity or peak memory was tested.

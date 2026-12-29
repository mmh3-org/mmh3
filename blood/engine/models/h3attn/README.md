# H3 attention graphs

All calls append operations to one `h3graph.Graph` and can fail with
`h3graph.Problem`. Inputs and outputs at the model boundary are FP32.
The caller sets `half` only when the device supports matrix units.

- `attention(mut g, q, k, v, heads, kv_heads, causal, half)?` accepts
  [queries, heads × dim] and two [keys, kv_heads × dim] matrices.
  Query heads must be a multiple of KV heads. Causal attention requires
  equal row counts. FP16 pads to 64, 96 or 128 and restores the original
  width. Wider heads up to 256 use FP32.
- `fused(mut g, qkv, heads, q_norm, k_norm, epsilon, angles, half, per_head, int8, windows)?`
  normalises and rotates Q and K, then attends within equal contiguous
  windows. Each row is [3, heads, dim] or [heads, 3, dim] with `per_head`.
  Norms each hold dim values. Optional angles have one row per token and
  at most dim / 2 columns. FP16 requires dim 64, 96 or 128. INT8 scores
  require FP16 and dim 128.
- `dense_bf16(mut g, qkv, heads, q, k, epsilon, angles, windows)?` takes fused
  FP32 rows in [tokens, 3, heads, 128] order and two 128-element norm weights.
  The CUDA kernels normalise and optionally rotate the packed BF16 rows in
  place, then attend within each window. Each window is a separate batch item.
  Only the final attention output converts back to FP32.
- `inputs` takes the arguments of `fused` through `int8` and returns
  reusable prepared inputs. For DWD, allocate one [tokens, heads × dim]
  output and call `attend_windows(mut g, x, nq, queries, nk, keys, output)?`
  per batch. The two u32 slices contain flattened row indices, nq and
  nk per window. Queries across batches must cover each output row once.
  Keys can repeat. Indexed windows require a 16-byte aligned row stride
  and do not support INT8.
- `attend_inputs(mut g, x, windows)?` runs the dense attention of `fused`
  over prepared inputs. `Inputs.from_half(q, k, v, heads, dim)?` prepares
  them from FP16 matrices that are already normalised and rotated.

## Sparse DiT blocks

Construct one pass per sequence and reuse it across blocks in this graph.
SOL takes half-open sink ranges in units of 64-token blocks. Use the
layout's sink ranges directly. The caller chooses whether to enable sparse
attention for a given step and token count.

```blood
let pass = h3attn.sol(mut g, tokens, heads, tau, sinks.key_blocks, sinks.query_blocks)?
let x = h3attn.inputs(mut g, qkv, heads, q_norm, k_norm, epsilon, angles, half, false, int8)?
let result = h3attn.sparse(mut g, pass, x, .None)?
```

On CUDA, `sparse_bf16(mut g, pass, qkv, heads, q, k, epsilon, angles, windows, gate)?`
normalises and rotates the packed BF16 rows as in `dense_bf16`. Pass one
window per seed. Each launch reuses the same scratch on a single stream.
The launcher advances the packed rows, output and optional gate together,
so VSA tile offsets stay relative to one window. CUDA VSA requires at
least one retained video tile. Sol requires a finite threshold and no gate.

For INT8 QK and FP8 PV, call `sparse_cuda` with the same arguments and a
final `true`. Sol quantises normalised rows in 64-token blocks. VSA fuses
normalisation, rotation, pooling and QK quantisation over the plan tiles.
Each window reuses storage for two INT8 matrices, 64 FP8 value columns
per tile, three FP32 statistics per head and tile, and one scale per head.

For VSA put QKV, angles and the optional gate in the plan's sequence
order before preparing inputs. Restore the original order downstream.
Tile starts and lengths must partition the sequence, with 1–64 rows per
tile. Prefix tiles can include segments located after the video.

```blood
let kept = plan.kept_video_tiles(sparsity)
let pass = h3attn.vsa(mut g, heads, plan.tile_starts, plan.tile_lengths, plan.prefix_tiles, kept)?
let result = h3attn.sparse(mut g, pass, x, gate)?
```

Both methods take up to 4096 tiles and heads of width 128. The result
and any VSA gate have shape [tokens, heads × 128]. The graph records
the SOL routing counter for the kernel. It does not read it back.

`sol_windows` and `vsa_windows` take a final window count. Pass the tile
layout of **one** seed. Each window offsets the tile starts into the full QKV
and output buffers. The routing workspace is shared across windows and each
seed has its own SOL counter. When using INT8 scores, the key scales follow
the query scales of the entire batch.

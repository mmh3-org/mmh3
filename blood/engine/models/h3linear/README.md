# H3 projections

The functions below append operations to a single h3graph.Graph. Each projection returns an FP32 h3graph.Buffer or fails with h3graph.Problem. Pass an FP32 matrix as `x` and the layer name without a checkpoint prefix or the `.weight` suffix. The first weight dimension gives the output width. The remaining dimensions flatten to the input width.

| Call | Result |
| --- | --- |
| `linear(mut g, x, name)` | Product with optional per-output bias and adapter |
| `swiglu(mut g, x, name)` | Projection followed by SwiGLU of equal gate and up halves |
| `gate(mut g, x)` | SwiGLU of rows already containing both halves |
| `linear_gated(mut g, x, name)` | SwiGLU before projection, fused with input packing when possible |
| `project(mut g, x, name, precision, gated)` | Explicit precision, with output SwiGLU when gated |
| `linear_fp16(mut g, x, name)` | MPP product for plain rank-two F16 weights with optional bias and no adapter |
| `max_stack_rows(g, name)` | Largest row count within the signed offsets of an INT8 projection and its adapter, or zero if ineligible |
| `can_stack_rows(g, name, rows)` | Whether a non-empty stack of this size fits the projection |
| `pack(mut g, x, precision)` | Reusable Packed rows for ConvRot projections in the same graph |
| `prepacked(mut g, p, name, gated)` | Project Packed rows with an I8 weight and optional output SwiGLU |
| `prepacked_qkv(mut g, p, name, heads, q_norm, k_norm, epsilon, angles)` | Normalised, rotated FP16 Q, K and V from Int8 rows in one dispatch, or `.None` |
| `project_qkv(mut g, x, name, heads, q_norm, k_norm, epsilon, angles)` | `prepacked_qkv` for unpacked rows |

For fewer than 64 rows, whole-depth INT8 products with at least 32 outputs split all eight SIMD groups across 256 columns. Both ordinary and split SwiGLU projections use this layout. Casts to FP16 apply any adapter scale in FP32 before rounding once. Use the Metal library from the same revision as the graph.

The QKV calls need the `mpp_int8_qkv_inside` kernel, which the caller checks for. They take at least 64 rows, a plain rank-two I8 weight of 3 × heads × 128 outputs and 128-wide norms. A `.None` result appends nothing.

I8 weights require ConvRot in blocks of 256 features and one `.weight_scale` value per output. The caller validates checkpoint metadata and selects a supported Precision. The default is Int8 on MPP. Fp16 uses MPP with half activations, MpsFp16 uses MPS with half operands, and Fp32 uses separate rotation, conversion and MPS products. Fp32 has no packed representation. Oversized automatic products use the FP32 path when signed indexing or accumulation would overflow. Plain F16 and BF16 weights use FP32 conversion in 32 MiB slabs by default.

Register one adapter pair as `lora.{layer}.down` of shape [rank, inputs] and `lora.{layer}.up` of shape [outputs, rank]. Map the checkpoint's A and B matrices respectively. Set the up tensor's scale to strength × alpha / rank and keep the original down values. MPS applies the coefficient after the FP32 products. MPP applies it to each up weight in FP32 before conversion to half.

A rank exchanges the input rows once and shares a single down product across Q, K and V. For Metal, reconstruct the exchanged rows and multiply by the unrotated FP16 down weights to match Rust. CUDA keeps the packed INT8 down product. Each rank binds only its own rows of the up weight, including the original coefficient.

Header examples include DiT `blocks.0.mlp.fc1` [28672, 5376] with scales [28672, 1], Qwen's separate gate and up matrices [25600, 5120], and audio `dec_in_proj` [2048, 32, 1]. Use separate projections and concatenate gate then up for split weights. The caller selects the head range. Interleaved checkpoint rows are outside this API.

Tests inspect graph shapes, buffer order, flags, offsets and dispatch sizes. Numerical and bitwise parity require executing the graph on compatible hardware.

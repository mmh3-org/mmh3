# pi-H3 DWD pixel refiner

Populate `g.tensors` with the patch entries after removing `dwd_pixel_refiner.`. Keep the original offsets, file IDs and gate/up halves. Validate every I8 layer's `.comfy_quant` payload with `h3file.check_int8_convrot` in the loader. The pure graph sees only metadata. `h3dwd.validate(g)?` checks the architecture before sampling and runs again inside `decode`.

The input is the final DiT's target video after DWD AdaLN, an FP32 matrix with one row per (time, y, x) and 5376 columns. Pass positive coarse grid dimensions. For an existing graph with those weights, the package tests exercise both calls on separate graphs.

```blood
let features = g.input("features", 14, 5376)?
let rgb = h3dwd.decode(mut g, features, 7, 1, 2, .Int8, true)?
```

```blood
let features = g.input("features", 14, 5376)?
let rgb = h3dwd.decode(mut g, features, 7, 1, 2, .MpsFp16, false)?
```

Select linear precision and 64-wide half attention according to device support. The first call targets tensor-capable hardware. The second uses MPS and float attention. Buffer element counts must fit u32.

On Metal, `decode_using` accepts `h3dwd.Precision { linear: .Int8, half_attention: true, fused_qkv: true }` when the device provides `mpp_int8_qkv_per_head_64`. This lets the projection write the three FP16 attention inputs directly. Short sequences and shapes that need an FP32 projection keep the separate path. The portable `decode` entry point leaves this optimisation disabled.

Output is clamped FP32 RGB in [channel, frame, y, x] order, stored as three rows with x varying fastest. Each spatial dimension grows by 32. Each group of up to five time steps emits one frame for its first step and four per remaining step, giving `4 * time - 3 * ceil(time / 5)` frames. Both examples produce [3, 22, 32, 64].

The tests use shapes, dtypes and byte counts from the 169 DWD entries in the pi-H3 two-step patch header. They inspect graph construction without loading weights or running Metal. GPU numerical parity requires a separate reference run.

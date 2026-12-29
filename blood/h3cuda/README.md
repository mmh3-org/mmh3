# h3cuda

Blood 0.0.25 bindings to a subset of the existing 64-bit Linux CUDA kernels.
There is no Rust dependency. Run these commands from the repository root.

## Host checks

```sh
export BLOOD="$PWD/target/tenx/blood/blood" BLOOD_JOBS=1
python3 blood/h3cuda/abi.py
bash blood/h3cuda/test-host.sh
```

The script copies the package into ignored scratch space and links a C fixture
there. It tests allocation failures, device and size checks, byte copies, BF16
conversion and a small FP32 product. Other kernels only check argument transport.
The production package never selects the fixture. A plain GPU test run needs
the native library.

The ABI check parses the 23 selected flat definitions in the kernel sources
and compares their normalised C parameter lists and generated Blood declarations
with the checked-in file. Review source changes before using `abi.py --write`.
Device pointers and streams are opaque addresses. This does not preprocess CUDA,
inspect compiled binaries, check kernel semantics or cover unselected exports.

## Linux GPU smoke tests

Use a Linux Blood installation, CUDA with cuBLASLt, a C++17 compiler and Python
3.9+. The script compiles every .cu independently with the build.rs flags and
machine-code targets, producing a static archive and a shared library for Blood.
It rebuilds serially. Set MMH3_CUDA_ARCH to a comma-separated subset of the
default sm_120f,sm_89 if required.

```sh
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" BLOOD_JOBS=1
bash blood/h3cuda/build-linux.sh
lib="$PWD/target/tenx/cuda-work/linux"
export LIBRARY_PATH="$lib:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="$lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
(cd blood/h3cuda && blood test)
```

The two GPU cases upload little-endian bytes, run BF16 conversion for
[1, −2, 0.5] and FP32 X Wᵀ for [1, 2] and [[3, 4], [2, −2]], then compare
the downloaded bytes with the expected results. They require a compatible GPU.
The standalone bindings passed the host fixture. The kernel archive and shared
library compiled and linked for `sm_89` on Linux ARM64 with CUDA 12.8. Runtime
library discovery and results on NVIDIA hardware remain unverified.

## Calling from a model

Declare the model and h3cuda as workspace members and add
`Dep { name: "h3cuda", allow_ffi: true }` to the model package.
Use `provide { h3cuda.Native }` in main or tests. For example:

```blood
pub fn project(input: [u8], weights: [u8], mut result: [u8]) needs { h3cuda.Native } fails { h3cuda.Error } {
    if input.len() != 8 || weights.len() != 16 || result.len() != 8 {
        fail h3cuda.Error.InvalidShape
    }
    let s = h3cuda.stream()?
    defer h3cuda.destroy(move s)?
    let x = h3cuda.allocate(input.len())?
    defer h3cuda.free(move x)?
    let w = h3cuda.allocate(weights.len())?
    defer h3cuda.free(move w)?
    let y = h3cuda.allocate(result.len())?
    defer h3cuda.free(move y)?
    h3cuda.upload(mut x, input)?
    h3cuda.upload(mut w, weights)?
    h3cuda.matmul(s, h3cuda.Product { m: 1, n: 2, k: 2 }, .F32, x, w, mut y)?
    h3cuda.download(y, mut result)?
}
```

For repeated layers keep weights and intermediate buffers on the selected
device. Use `device_count`, `current` and `select_device` on the calling thread.
The checked API synchronises each operation, including default-stream uploads
and device copies. It prioritises predictable lifetimes over overlap.
Use linear buffers and streams with deferred cleanup as above. NativeStatus
preserves the kernel return code. Calling Native directly bypasses all checks.

- Buffer sizes and copy lengths are bytes. Upload and download operate on a
  prefix. The caller owns initialisation, element types and layout.
- Product uses contiguous X[m,k], W[n,k], Y[m,n]. Matmul supports F32, F16
  and Bf16 without bias. Matrix extents are positive with at most 2³¹−1
  elements per checked matrix.
- `attention_bf16` takes separate [tokens, heads, 128] tensors, one batch,
  scale 1/√128. `swiglu` halves the last BF16 dimension.
- `rotate_int8` takes BF16 rows with width divisible by 256 up to 32768.
  `int8_matmul` uses config 0, group 1, n and k divisible by 128, one FP32
  scale per input and weight row, and BF16 output.
- `nvfp4_sizes` returns packed and tiled scale byte counts for k divisible by
  256. Use `nvfp4_weights` on ConvRot INT8 weights with FP32 row scales and
  a positive tensor scale. Use `nvfp4_activations` on BF16 with separate
  four-byte tensor scale and maximum buffers. Pass both sets of packed data
  and scales, the same tensor scales and eight bytes of alpha/beta scratch
  to `nvfp4_matmul` for BF16 output. Hardware and cuBLASLt support still apply.

This package does not implement model scheduling, tuning, adapters, sparse
attention, multi-device transfers or the full H3 inference pipeline.

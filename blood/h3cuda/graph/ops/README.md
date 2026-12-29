# Blood graph operations on CUDA

Run from the repository root with Make, Python 3 and a C++17 compiler. The generator resolves its inputs relative to its own location and uses only the standard library.

```sh
make -C blood ops-host-test
```

Keep Metal-only kernels in separate source files, such as `int4.metal`. Everything in `ops.metal` must also compile through the CUDA translator.

For a CUDA build, compile the generated file with the target architecture and link the object with the graph runtime and CUDA runtime. Keep the fixture include directory off the CUDA include path.

```sh
nvcc -std=c++17 -arch=sm_89 -c blood/build/host-ops/ops.cu -o blood/build/host-ops/ops.o
```

Regenerate after changes to the generator, either adjacent CUDA template, `crates/mmh3-metal/kernels/ops.metal`, or the Blood model sources `h3audio/prepare.metal`, `h3reference/prepare.metal` and `h3upscale/layout.metal`. The translator recognises the declarations, literal parameter indices and attention macro used by those files. New Metal syntax may require extending it. Matrix operations from `matmul.metal` have a separate implementation. There is no runtime Python, Rust or CPU execution path.

## Launch contract

The translation unit exports one global C++ function.

```cpp
cudaError_t launch_ops(const char *name, void *const *b, size_t n, const uint32_t *p,
                       size_t np, uint64_t count, unsigned group, bool groups, cudaStream_t stream);
```

Pass a NUL-terminated name, a host array of device pointers in Metal buffer order and a host array of 32-bit words. The last Metal buffer is supplied by the words. The launcher copies both arrays into a by-value kernel argument and returns the asynchronous launch status. Keep device allocations live through stream completion. The ABI cases in `tests/cases.inc` list each name, pointer count, word count and grouping mode, including the placeholder word for `hadamard`.

Grouped calls use one 256-thread block per group with eight full warps. Flat calls count individual threads, round up to whole blocks and guard the excess threads. Blood omits zero-count calls. The launcher rejects unknown names, inconsistent arity or mode, null pointers, invalid launch geometry, zero divisors in the dimension table and selected shape violations including shared storage limits. The graph remains responsible for valid layouts, aligned allocations, matching counts, in-range indices, offsets and dimension products that fit the source arithmetic. The ABI carries no allocation sizes or device-side index data.

The host fixture compiles the generated bodies, checks every dispatch and runs a scalar kernel against local arrays. Warp operations and barriers abort in the fixture. CUDA compilation, device resource limits, synchronisation and numerical agreement require separate device tests. Warp reduction order, fused arithmetic and transcendental functions can affect rounding.

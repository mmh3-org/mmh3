# Blood and Rust on the same Metal device

This experiment builds separately from mmh3. Use an Apple silicon Mac with Metal tensor
operations, Rust and the [Blood compiler used by mmh3](../../blood/README.md#build-and-run).
Set `BLOOD` to the compiler's absolute path or put `blood` on your PATH.
Run these commands from the repository root.

```sh
compiler="${BLOOD:-blood}"
"$compiler" version
cargo build --release --locked --manifest-path tools/blood-metal/Cargo.toml
probe=tools/blood-metal/target/release/mmh3-blood-metal
"$probe" cpu > cpu.csv
"$probe" gpu > attention.csv
```

If you set `CARGO_TARGET_DIR`, use its `release/mmh3-blood-metal` instead. To run Blood's
checks, run `"$compiler" check`, `"$compiler" lint` and `"$compiler" test` in
`tools/blood-metal/blood` from the same shell.

## What the timings include

- `cpu` rearranges video or image latents into the spatial patches the DiT reads. Each
  implementation must reproduce `mmh3_core::dit::latent::patchify_video` element for element.
  The core call allocates its output. The other calls use a destination supplied by the caller.
  The three implementations use Blood's task pool, a Rayon pool of the same width, or scoped
  Rust threads. The `lanes` column gives the requested number of chunks. The pool schedules
  those chunks on its own workers. A single chunk runs inline. More chunks than cores can
  show scheduling overhead. The program prints the pool width on stderr.
  To vary the actual number of pool threads, set `BLOOD_THREADS` before starting the
  program. For example, `BLOOD_THREADS=4 "$probe" cpu > cpu-4.csv` uses four pool
  threads in both languages. Scoped Rust threads are created per chunk independently.
- `gpu` runs the same FP16 attention kernel with 56 heads of width 128 over 4,162 image
  rows and 5,571 video rows. The inputs are deterministic synthetic tensors. Each time is
  the mean of seven submissions between device synchronisations.
- `image-step` checks the complete forward pass on a real image checkpoint. It uses the
  first sigma of its native schedule, the noise of seed 1 at 2048 × 2048, and a saved
  text context. Each timed call includes the prompt refiner and the video velocity readback.
  The checkpoint stays open. Sampling a whole picture also needs the other steps, a text
  encoder on a cache miss and the image decoder.
- `video-step` runs the first step of the two-step pi-H3 schedule on 640 × 384 video
  with 73 frames, seed 1 and the DWD patch. It checks both video and audio velocities.
  The second step, pixel refiner, audio decoder and file writer are outside this timing.

Blood drives the submission loop through its C interface. Both hosts call the same Rust Metal
implementation on the same thread. This comparison measures the effect of changing the host
loop. A new kernel or another inference engine would need its own comparison.

```sh
target/release/mmh3 image --models models --width 2048 --height 2048 \
  --prompt 'A red boat at a wooden jetty.' --seed 1 \
  --save-context context.safetensors --out boat.png
"$probe" image-step \
  models/diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors \
  context.safetensors > step.csv
"$probe" video-step \
  models/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  context.safetensors models/patches/minimax_h3_pih3_2step_dwd.safetensors > video.csv
```

Use rows starting with the workload name from stdout. The inference library can also
print model residency information. Times are in nanoseconds. Drop sample zero for both
hosts to exclude initialisation and compilation. The order alternates within each pair
for the GPU runs. Each returned tensor must be finite and match the first result.
Keep the machine load comparable across runs and report the number of pairs.

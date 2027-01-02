# Metal on macOS

The `metal` backend runs video generation on Apple silicon, and image generation with
[MiniMax H3 Image](image.md), using the same model checkpoints as the CUDA backend. MP4 output uses
VideoToolbox for H.264 video and AAC audio. External encoding through ffmpeg is optional.
For [pi-H3](pih3.md) video on Metal, use `LORA=pih3` for video VAE output or `LORA=pih3-dwd` for
the local DWD pixel refiner.

## Requirements

- An Apple silicon Mac with macOS 15 or later.
- Xcode 26 or later command-line tools, for the Swift bridge.
- Rust with edition 2024 support.
- About 55 GB of disk for the models. A run loads one model at a time. The largest is the DiT, with
  21 GB of weights plus activations. See [Models](models.md) for the checkpoints.

For a single `image` or `generate` run, Metal reads the next layers while the GPU computes the
preceding ones. The GPU uses the weights where they land, without another copy. The text encoder
reads only the prompt's rows of the embedding table and releases each layer after use, since it
encodes just one prompt.

The first denoising step reads the DiT blocks and keeps as many as fit alongside the working
memory for that sample. Later steps read only the rest. A line such as `keeping 25 of 52 DiT
blocks on the device and reading the rest as they run` reports that choice. The time to prepare
the DiT excludes the block reads during sampling. A 24 GB Mac generates the clip of `make generate`
this way within 18 GB.

Metal workers apply the session's patches before reading the blocks. This avoids
reading tensors that a patch replaces. If the patched blocks fit beside the
session's working memory, the worker reads them before accepting the first step.
Otherwise it reads blocks as it runs. Keep the checkpoint and its patches
available while the worker is running.

When several ranks share a step, a worker can read just its range of rows from
each of the three stacked attention projections. Those weights live separately
from the rest of the block, so assigning a different range on the next request
only replaces the projection. A complete block kept from a previous request
can supply any range on the device. Once evicted, it too reads only the rows
the current rank needs.

A worker or [server](server.md) can keep several models for subsequent runs. It lets go of
the model used least recently when the device needs more memory. `--vram-budget GB` holds it to
less than the device would give, and `--idle-unload SECONDS` gives the memory back when nothing
is asking.

The budget limits live buffers. Before allocating a different size, Metal releases
idle buffers and can wait for queued work to return more space. Driver allocations,
page rounding and buffers held by other contexts can still raise the reported peak
above the budget.

When several Metal processes share one Mac, each sees its own working-set allowance.
Together the text encoders and DiTs can force macOS to compress or swap memory.
Start a Rust worker or server with `MMH3_STREAM_TEXT_ENCODER=1` to release each
encoder layer after use. A [cached prompt](server.md) skips those reads even if
the seed changes. Set `MMH3_PROMPT_CACHE_ENTRIES=2` to alternate two prompts.
Leave `MMH3_STREAM_TEXT_ENCODER` unset
when the models fit together and prompts change frequently. One-off `image` and
`generate` commands already stream the encoder.

MP4 output needs nothing further, since VideoToolbox is part of the system. ffmpeg is optional and
only for the explicit `--ffmpeg` path. A machine that only hands work out to others needs none of
this. See [Distributed generation](distributed.md).

## Build and run

On macOS, the Makefile selects Metal automatically:

```sh
make download-models
make generate
```

This downloads the base models and the [FastH3](fasth3.md) patch, then generates a 672×384,
73-frame clip in four steps with FastH3's video sparse attention. Change the prompt and output path with:

```sh
make generate PROMPT="A rainy street." OUT=rain.mp4
```

To build and run directly:

```sh
cargo build --release --features metal --bins
target/release/mmh3-tools device

target/release/mmh3 generate \
  --models models --prompt "A rainy street." \
  --width 672 --height 384 --frames 73 --steps 4 \
  --patch minimax_h3_fasth3_vsa_datafree_patch_rank64.safetensors \
  --out rain.mp4
```

Select either `metal` or `cuda`. Metal includes native MP4 output. The separate `mp4` Cargo
feature selects CUDA/NVENC. Use `--ffmpeg` for an external encoder override. See [Output](output.md).

## Options and current limits

On macOS 26 and later, the DiT, the text encoder and the video VAE's transformer run on the GPU's
matrix units by default, the Neural Accelerators on an M5 or later. Their INT8-weight layers take
INT8 activations, rotated and quantized a row at a time as on CUDA, and their dense attention
takes FP16 products with FP32 softmax and accumulation. A LoRA adapter's two products read FP16
copies of its weights. On an older macOS the defaults are FP16 products through MPS and FP32
attention.

For video VAE decoding with packed INT8 layers and FP16 attention, several spatial
tiles can share each transformer projection. Each tile attends only to itself. The
decoder keeps the input and output projections separate to preserve MPS rounding.
It reduces the group size to fit the available working memory. This does not affect
DWD or the picture VAE.

`--linear-precision` selects the product of the DiT's INT8-weight layers:

| Value | Mode |
| --- | --- |
| `int8` | INT8 through MPP (default on macOS 26+) |
| `fp16` | FP16 through MPP (macOS 26+) |
| `mps-fp16` | FP16 through MPS (default before macOS 26) |
| `fp32` | FP32 reference mode |

`--attention-precision` selects the attention of the DiT, the text encoder and the video VAE:

| Value | Mode |
| --- | --- |
| `fp16` | FP16 products through MPP (default on macOS 26+) |
| `int8-fp16` | `fp16`, with the DiT's scores from INT8 queries and keys (macOS 26+) |
| `fp32` | FP32 reference mode (default before macOS 26) |

Changing precision can change the generated sample even with the same seed. The other layers
compute in FP32.

`int8-fp16` quantizes the DiT's queries and keys to INT8 with one scale a token and head, and
keeps the values and the probabilities in FP16, since Metal's matrix units take FP8 only from
memory. The text encoder and the video VAE attend in FP16. The scores are a small share of a step,
so it gains little. It is this machine's setting: workers asked for a step take their own default.

Text prompts, precomputed `--context` tensors, adapter LoRAs, patches such as
[FastH3](fasth3.md)'s, and Sol-Attn, VSA and Veda sparse attention are supported, and so are
[first and last frames](fl2va.md) and [reference images, sounds and clips](ref2va.md)
(`--first-frame`, `--last-frame`, `--reference`, `--reference-audio`, `--reference-video`). Their
video VAE encoder runs its convolutions in FP16 on the matrix units, so they need macOS 26, and
VideoToolbox decodes the frames of a reference clip. Images from text and edits of reference
images with [MiniMax H3 Image](image.md) run with `mmh3 image`, whose edits need macOS 26 for
the same encoder. INT8/FP8 attention, NVFP4 and LoRA merge mode are not yet supported.
The Metal CLI supports `generate`, `image`, `latent`, `device` and checkpoint inspection. The
`bench` and `check` are not yet available. See [Usage](usage.md) for general command options.

## Checkpoint reads

When a checkpoint of at least 16 MiB fits in Metal's working set and eligible tensors cover at
least half of the file, the Rust Metal backend slices aligned tensors directly from a read-only
`MAP_SHARED` mapping. For models read block by block, Metal receives separate buffers at tensor
boundaries so that the first block can run before every page is resident. Each buffer is charged
in whole pages, including any page shared by neighbouring buffers. A tight budget can keep more
blocks together. Set `MMH3_METAL_MMAP=0` (or `false`) to disable zero-copy
mapping and force `Region` reads. Replace live checkpoints by atomic rename. Do not modify or
truncate them in place.

For non-mapped reads (streaming blocks, unaligned/multi-piece fallback tensors, small checkpoints,
or `MMH3_METAL_MMAP=0`), the Rust loader uses up to eight threads per reader, including the
calling thread. Set `MMH3_READ_WORKERS` to a number from 1 to 64 to change that limit. The loader
also caps it at the available CPU parallelism and the number of read requests. Use
`MMH3_READ_WORKERS=1` to read on the calling thread alone when other jobs are busy. This setting
applies to weights read straight into place. Aligned reads through a staging buffer still run in
sequence.

By default, non-mapped Rust reads ask macOS to bypass the page cache. Set `MMH3_USE_PAGE_CACHE=1`
to use it. Neither `MMH3_READ_WORKERS` nor `MMH3_USE_PAGE_CACHE` affects zero-copy mapped tensors.
The [Blood host](../blood/README.md) defaults to eight readers without a CPU cap
(multi-device workers read serially) and uses the page cache unless `MMH3_NOCACHE=1` is set.

## Multiple seeds

Generate several candidates for one text prompt with a single model load. Give each output
its own filename by including `{seed}` in the last component of `--out`.

```sh
target/release/mmh3 image --models models --prompt 'A red boat on the river.' \
  --width 2048 --height 2048 --seeds 1,2,3 --batch-size 2 --out 'boat-{seed}.png'

target/release/mmh3 generate --models models --prompt 'A boat drifts past a jetty.' \
  --width 640 --height 384 --frames 73 --steps 2 --schedule pih3 \
  --dwd minimax_h3_pih3_2step_dwd.safetensors --seeds 1,2 --out 'boat-{seed}.mp4'
```

`--batch-size` defaults to 2. Each seed has its own random stream, including the fresh
noise after a draft. The group shares one refined prompt. With packed INT8 weights the
linear layers can process several seeds together for dense attention, Sol-Attn, VSA and Veda.
Each seed routes and attends only to its own rows. Veda combines projections on steps
with at most 4,096 packed rows across the group, counting text, video and audio. It
reuses the predictor and attention scratch space across seeds. On larger steps it
processes one seed at a time to limit memory use. Products that use MPS stay separate
because changing matrix sizes can change how MPS rounds a sum.
A final group may be smaller. The model can also reduce a group to fit the estimated
working memory for the full canvas. Other applications can still cause paging. Use
`--batch-size 1` to process one seed at a time while still reusing the prompt and weights.

This mode takes distinct unsigned seeds, a text prompt or a saved context, and a local
device. Leave out `--seed`, references, first and last frames, workers and `--save-latent`.
The server accepts one seed per request.

### Comparing runs

With two release binaries, the same models, uv and ffmpeg, use a new directory for each run.

```sh
uv run tools/benchmark_seeds.py image ./baseline ./candidate target/seeds-image --single
uv run tools/benchmark_seeds.py video ./baseline ./candidate target/seeds-video --single
```

Size 0 runs the baseline in one process per seed. With `--single`, size -1 runs the
candidate in the same way. Positive sizes use `--seeds`. Each trial reverses the previous
order. The times include startup through writing the last file. Read them as the total for
the group. The script checks decoded RGB or raw YUV and PCM per seed. Use `--native-mp4`
for VideoToolbox timing. Its choice of keyframes can change decoded hashes between identical
runs. The default video check avoids that variation by storing the raw streams in NUT files.

`results.jsonl` records the time, stream hashes and host load for each arm. Other CPU load
is the share of total CPU time used outside the measured command and its children.
`rounds.jsonl` records excluded trials. By default the script excludes a whole trial when
another mmh3 process is seen, swap traffic exceeds 64 MiB in one invocation, other CPU
load varies by over 10 percentage points or other GPU client time exceeds 10% of the
elapsed time. It reports matched rounds above 50% other CPU load separately.

On Apple GPUs where `ioreg` exposes per-client counters, the script samples them once a
second and at the end of the run. The sum of other clients’ GPU time can include concurrent
work and miss clients that exit between samples. A null value means counters were unavailable.
With `--idle-wait SECONDS` the script also waits before each invocation for no other mmh3
process and a sample within `--max-other-cpu` and `--max-other-gpu`. This wait is untimed.

## Sparse attention

`--attention sol`, `--attention vsa` and `--attention veda` ([Veda](veda.md)) run as on CUDA, with
the options in [Usage](usage.md), over the DiT's heads of 128. The routing runs in FP32 and the
attention over the routed tiles in the precision of `--attention-precision`, FP16 on the matrix
units or FP32. A share of a step handed out by a [distributed](distributed.md) run still attends
densely.

They attend over a fraction of the tiles, so a step at a large size takes much less time than with
dense attention. From the same context and noise, a step's video latent stays close to CUDA's BF16
one with Sol-Attn, whose routing follows a threshold. With VSA it moves as far as CUDA's own moves
when its attention changes to INT8/FP8: VSA keeps a tenth of the video tiles by their pooled scores,
so a small difference in the scores keeps a different tenth.

The default 672×384, 73-frame clip has 5,544 video tokens. With a short prompt and no
references it falls below Sol-Attn's 12,288-token threshold, even with `--sparse-start 0`.
Compare `make generate LORA=pih3-dwd` with the same command and
`OUTPUT_OPTIONS="--sparse-min-tokens 0"`. A step that ran Sol-Attn reports its routed fraction.
For a model-free comparison of dense and sparse attention alone, run
`cargo test -p mmh3-metal --release --lib profile_sol_threshold -- --ignored --nocapture`.
The synthetic inputs have eight heads and their routing can differ from a real generation.

## Approximate speed

These times for a 672×384, 73-frame clip include loading, generation and MP4 output. The FastH3,
PDMD and DMAD runs used warm model files.

| Mac | Model | Each step | Whole generation |
| --- | --- | ---: | ---: |
| M4 Max | [FastH3](fasth3.md), `make generate` | 27 s | 153 s |
| M6 | [FastH3](fasth3.md), `make generate` | 12 s | 67 s |
| M6 | [PDMD](pdmd.md), 2 steps | | 45 s |
| M6 | [DMAD](dmad.md), 4 steps | | 76 s |
| M6 | [pi-H3 DWD](pih3.md#speed-on-metal), 2 steps | | 54.5–61.8 s |

The DWD range comes from two runs in a later comparison with PDMD. The second PDMD run in that
comparison took 65.9 s.

Loading uncached models takes longer, and larger clips require more time and memory.
These figures are a starting point for this configuration, not a comparison across GPUs.

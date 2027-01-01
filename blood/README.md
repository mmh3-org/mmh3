# mmh3 in Blood

An experimental port of the mmh3 host program to Blood. It covers the image and video
commands, the HTTP server, workers and the model tools. The Rust program remains the reference.

The Metal kernels in `crates/mmh3-metal/kernels` and the Swift runtime beside them are shared with
the Rust build. The port adds a few kernels of its own for audio, reference and upscaling layouts.
The shared matrix kernels let us compare how the two hosts load weights, schedule work and
build the graph.

## Build and run

Use [Blood 0.0.30](https://github.com/anomalyco/blood/releases/tag/v0.0.30), as pinned in
[workspace.blood](workspace.blood). Run from the repository root on an Apple silicon Mac
with Metal tensor operations and Xcode. For Arm64 builds on macOS and Linux, use
Apple Clang 17 or later, or upstream Clang 18 or later.

```sh
export BLOOD=/path/to/blood-0.0.30/blood
make -C blood app tools
blood/build/mmh3-blood image --models models --prompt 'A red boat at a jetty.' --seed 1 --out boat.png
blood/build/mmh3-blood generate --models models --schedule pih3 \
  --dwd minimax_h3_pih3_2step_dwd.safetensors --width 640 --height 384 --frames 73 \
  --prompt 'A red boat drifts down a river.' --seed 1 --out boat.mp4
blood/build/mmh3-blood server --models models
```

Set `MMH3_ROOT` to the repository to start the program from another directory. `MMH3_READ_WORKERS`
sets the number of checkpoint readers from 1 to 64 (defaulting to 8 without capping at CPU
parallelism; the [Rust loader](../docs/metal.md#checkpoint-reads) caps at available CPU
parallelism, and multi-device workers always read serially). Set `MMH3_READ_WORKERS=1` for the
serial path. On macOS, set
`MMH3_NOCACHE=1` to keep checkpoint reads out of the page cache. See the [CLI](h3cli/README.md)
and [HTTP server](h3server/README.md) for differences from the [Rust program](../docs/README.md).

For `--seeds`, `--batch-size` is an upper bound. Before each denoising step the host
checks the projection shapes and available device memory, including on dense steps
before sparse attention starts. It reduces the group size if the scheduled graph
would exceed the budget. Each seed keeps its own random stream and attention window.

With two or more readers, the host can read one upcoming weight larger than 8 MiB
while the graph runs. It skips resident weights and uses only space left after budgeting
for the graph and retained weights. Small reads share the same concurrency limit.
A single reader keeps the original synchronous path.

For FFmpeg and whole video replies, Metal packs the decoded pixels into limited-range
BT.709 YUV420. A separate status word lets the host reject non-finite pixels before
sending any frames. On CUDA, or when a second buffer does not fit or cannot be allocated,
the host converts the same decoded RGB frames. VideoToolbox still receives a Metal buffer.
Unblended worker chunks stay in FP32.

The Metal video decoder can run the packed INT8 projections of up to six spatial
tiles together. Each tile keeps its own attention heads and separate input and
output products. The host checks the peak live bytes of the full graph, including
any previous canvases, before accepting a group size. Distributed workers apply
the same check to a single requested chunk.

On Metal, the text encoder reuses transient weight buffers after the GPU has finished reading
them. Evicting a retained weight returns its storage to Metal. The cache limit accounts for
the live graph, other allocations reported by the device and any explicit memory budget.

GPU operations on the same Metal queue can reuse a temporary after its last consumer
has been encoded. Checkpoint reads, host inputs, exchange destinations and exported
outputs retain exact lengths. With a device budget, temporaries also use exact lengths.
On a miss, the Metal runtime reclaims idle storage against the device budget even
when a resident model has left a smaller allowance for the current graph.
If the current graph cannot keep all its weights, it estimates how much space
the Metal pool can use for idle buffers of matching lengths. It also leaves
space for one overlapping transfer when there are multiple checkpoint reads.
This can reduce the number of resident weights and increase disk traffic. The live graph
still determines whether the operation fits. The budget is a target for this
working set. Driver allocations, other contexts and live buffers can exceed it.

With automatic sizing, a large temporary can reuse up to twice its logical size
if the working set has space for the extra capacity after all retained and
incoming weights.

## Save a preview and finish it later

The [draft workflow](../docs/draft-steps.md#preview-and-resume) lets you inspect a
preview before committing to the remaining steps. Both CLIs use the same
`mmh3-draft-v1` file. For example, with the video VAE and the two-step DWD patch
installed, you can save in Blood and finish with either Blood or Rust.

```sh
set -- --models models --width 640 --height 384 --frames 73 --seed 17 \
  --schedule pih3 --steps 2 --dwd minimax_h3_pih3_2step_dwd.safetensors \
  --attention sol --sparse-start 0 --sparse-min-tokens 0 --draft-steps 1 --draft-mode both
blood/build/mmh3-blood generate "$@" --prompt 'A red boat drifts down a river.' \
  --save-draft boat.safetensors --out preview.mp4
blood/build/mmh3-blood generate "$@" --resume-draft boat.safetensors --out final.mp4
```

The preview shows all 73 frames at 320 × 192 and may contain artefacts.
Resuming skips the text encoder and the first step. It enlarges the clean
prediction and finishes at 640 × 384. Keep the same precision, attention
settings and models to reproduce an uninterrupted run **with the same draft**.
Draft steps can change the result compared with running every step at full size.

Keep the checkpoint private. It contains the prompt embeddings, clean video
prediction, noisy audio, audio velocity and random state. Saving requires a new
path and publishes the file before decoding the preview. If decoding fails
or the two paths turn out to name the same file after publication, the CLI
stops and keeps the checkpoint. Resume with a different output path.
The CLI checks the seed,
dimensions, schedule, sampler, draft settings and sampled model identifiers.
It reads model paths from your command. File options are unavailable over HTTP.

## CUDA attention

Use `--attention-precision bf16` to run the denoiser and its token
refiner with the BF16 CUDA kernels used by Rust. The refiner always uses
dense attention. For video, the denoiser supports `--attention dense`,
`--attention sol` and `--attention vsa`. With no explicit method it uses
VSA for a checkpoint with gates and dense attention otherwise. Images
default to dense attention. Switching methods or precision can change the output.

For a CUDA build targeting compute capability 8.9 or later, you can also try
`--attention-precision int8-fp8` with the same choice of dense, Sol or VSA
attention, including automatic selection. It quantises the denoiser's
queries and keys to INT8 and values to FP8. The refiner stays in BF16. This
option can change the result. The executable checks the device against the
build target before loading the model.

For distributed video, both leaders can send either setting to CUDA step
workers. A Metal leader can still encode the prompt and decode the result
locally. Each selected step worker must support the chosen precision.
Each explicit setting requires a separate capability in the protocol 5
handshake. Upgrade older workers before requesting either one. A CUDA
worker built without FP8 support can still accept BF16. Multiple Blood
ranks support dense attention, Sol and VSA with 128-wide heads and INT8
QKV projections throughout. Any gates used by VSA must also be INT8.
The whole sequence can have up to 4,096 tiles on an active sparse step.
Sol packs 64 tokens per tile. VSA counts partial video cubes and separate
prefix segments as distinct tiles. If no step worker accepts
a request, the Blood leader reports the error. Rust can fall back to a
compatible local GPU.

Without an explicit setting, each rank keeps its own default. CUDA workers
use FP16 in Blood and BF16 in Rust. For mixed hosts, request BF16 explicitly
to use the same attention precision. Prompt encoding and media decoding
retain their own settings.

Build for the target GPU, for example `make -C blood CUDA_ARCH=sm_89 app tools`
on Linux with the CUDA toolkit. The native attention code needs a machine target.
For INT8/FP8 builds use a toolkit with `cuda_fp8.h`. The attention kernels
do not require the NVFP4 headers. We tested compilation with CUDA 12.8.
The graph and launch arguments have host tests. Numerical parity and speed on
NVIDIA hardware remain unverified.

## Run a leader without a GPU

A separate executable can coordinate video generation on a machine with no device
runtime. Build it from the repository root with the [same compiler](#build-and-run).
The `lead` target builds `h3lead.cli.main`. The tests serve a tiny model on loopback
and require no model download.

```sh
make -C blood lead lead-test
blood/build/mmh3-lead-blood generate --worker 127.0.0.1:7833 \
  --models models --schedule pih3 --patch minimax_h3_pih3_2step_dwd.safetensors \
  --steps 2 --attention dense --width 640 --height 384 --frames 73 \
  --prompt 'A red boat drifts down a river.' --seed 1 --out boat.mp4 --ffmpeg
```

Start a [worker](../docs/distributed.md) separately. Use the same `--token FILE`
on both ends when the worker requires a token. The leader speaks protocol 5 over TCP
to Rust and Blood workers. Repeat `--worker` to add machines. Use `--worker-units`
after an address to assign any subset of `prompt,steps,video,audio`.

The standalone leader can skip an unreachable machine when another one offers
the same stage. A rejected handshake, an invalid reply or losing an advertised
slot after the first connection stops the run. The GPU application treats an
unreachable machine as an error when it tries to contact it. Selection can stop
as soon as a worker accepts a stage. A connection and each direction of the
handshake have separate ten-second limits. Subsequent messages have a 30-minute limit per
read or write, including the body. These limits cover the leader's sockets to
workers. They do not cover DNS lookup or traffic between ranks.

The leader reads the DiT and any patch or LoRA to plan the steps and identify the
weights. Keep those files available to the leader and the workers running the steps.
The leader tokenises the prompt using the repository under `MMH3_ROOT` (the current
directory by default). A worker runs the text encoder. A saved `--context` replaces
both operations. The leader updates the latents and can resize a draft on the CPU.
For a spatial draft, the leader can save a preview before enlargement or resume
from a checkpoint without a text worker. Use the default bilinear enlargement
when resuming on the CPU. Temporal drafts require local diffusion steps.
Workers return the decoded frames and stereo samples. The leader needs FFmpeg on
`PATH` to write the video. Put `--ffmpeg` last, followed by any encoder options.

The worker protocol used here needs an INT8 video decoder and an FP32 audio decoder.
Use the GPU application for images, reference media, DWD, VEDA, a learned upscaler,
a local rank or native video encoding. The patch in the example selects the two-step
weights. The workers decode the video with the standard VAE.

## Worker placement

Use `--devices 1` with `image`, `generate` or `server` to select the second visible CUDA
card. Local generation requires one card. On a multi-card host select one explicitly.
When the GPU application delegates all steps, it still uses card zero for local
supporting stages. Metal exposes the system default device as card zero.

A worker serves every visible card by default. With `worker --devices 2,0`, protocol
slots 0 and 1 report cards 2 and 0 respectively. The six connection handlers allow
up to six slots. Each slot owns its context, model and prompt caches, memory budget
and idle timer. Multi-slot workers read checkpoints serially within each slot.

Repeating an index creates independent ranks on the same physical GPU. Blood applies
`--vram-budget` to each slot. For example, `--devices 0,0 --vram-budget 5` gives each
graph up to 5 GiB. Metal compares allocations across the process with the combined
10 GiB when deciding whether to reclaim idle buffers. A slot can only release its
own buffers. For the same total allowance in Rust, use `--devices 0,0 --vram-budget 10`.
Rust divides the process budget when planning shared diffusion steps.

On Linux, `make -C blood app RDMA=verbs` builds a worker that can use RoCE
between diffusion ranks and for video chunks requested by a leader with a
compatible port. This requires the libibverbs development files.
The default build and macOS use sockets. With the verbs build, the default
`worker --transport auto` tries registered memory when both peers offer a link.
The same setting on `worker --probe HOST:PORT` selects the bandwidth test.
Use `--transport socket` to skip device discovery. Control messages and
rank barriers always use TCP. See [worker transport](h3rdma/README.md) for
network assumptions and tests.

A worker with INT8 tensor operations and a diffusion checkpoint directory reports product
and attention throughput in its protocol v5 handshake. On Metal, both hosts can read the
matching entry from the Rust speed cache under `$XDG_CACHE_HOME/mmh3` or `~/.cache/mmh3`. Without a suitable entry,
Blood measures the card at startup and keeps the result in memory for that process.
Calibration skips cards with less than 512 MiB available. A GPU error during measurement
stops startup before the worker advertises a device that cannot run requests.

The coordinator splits tokens by product throughput and heads by attention throughput.
It keeps the entire prompt on the first rank for text refinement.
When only some workers supply measurements, those workers share the diffusion steps.
If none supplies a measurement the split is even. Text encoding and decoding remain
separately assignable. Background load during calibration can change the split.

The server and worker slots keep one prompt each by default. Set
`MMH3_PROMPT_CACHE_ENTRIES` to a single digit from 1 to 8 on the process that encodes
the prompt. Other values keep the default. The least recently used entries go first
when their count or the total of 4096 tokens would be exceeded. Only enable extra
history where it is appropriate to keep earlier inputs across requests.

The server keys local encodings by command, precision, digests of the prompt text
and reference input, and the tokeniser and encoder files. A longer local prompt can stay as the sole entry.
Explicit context input, context saving and requests to remote encoders skip this cache.
`--idle-unload` clears all entries.

By default the server streams the text encoder weights. On Metal, set
`MMH3_STREAM_TEXT_ENCODER=0` to reuse the language layers across different
local prompts. The INT8 encoder can add about 23 GiB per server slot.
Sharing memory with other applications can make generation slower even
when the server reads fewer bytes.

The server reserves room for the denoiser, its patches and existing decoders
first. It streams the layers if the complete set would exceed the estimated
working set. It never retains individual token rows or vision weights.
A checkpoint change, idle unload or memory pressure can release the layers.
A non-zero `--vram-budget`, remote generation and CUDA always stream them.

On Metal, the server can reuse the part of a local prompt through its last picture
when the instruction changes. This skips the vision tower and the corresponding
language tokens. It checks the fitted pictures in order, their token spans, IDs and
positions, the command, precision and both input files. Only picture references,
INT8 language projections and FP16 matrix attention qualify. Sound, clips and a
non-zero `--vram-budget` disable this path.

Each slot keeps at most one such prefix, separately from the prompt history.
The language states and attention buffers together are capped at 256 MiB.
If the graph with those buffers would exceed the working set, the server
discards it before dispatch and uses the ordinary graph. If a device
allocation fails after that check, it drains submitted work and frees the
prefix before the ordinary pass. Idle unload also releases the prefix.

A worker keeps text encodings across connections. It checks the requested
role, checkpoint digest, local file version and ordered token IDs on each use. A change of
seed alone can reuse the encoded prompt. The worker retains at most 4096 tokens and 80 MiB
of encoded states. Longer prompts are served without caching.

A diffusion worker slot keeps one set of weights across sessions. Changing the prompt, seed,
shard layout or resolution starts a fresh session with the same model. The worker closes
peer connections and discards the prompt projection, reference inputs and sampling schedule
at the end of each session. Changing the checkpoint, patch, LoRA or its strength loads a
new model. A failed step discards the old weights when the session closes.

A full model can occupy about 20 GiB per slot. Use `--vram-budget GIB` to limit the
working set. The worker reserves room for live buffers before each graph. It keeps
weights needed on every diffusion step ahead of weights used only to project the prompt.
The server and workers use spare capacity for video, image, DWD and audio decoder
weights. They read each decoder header and its weights from the same open file
and check the version before reuse and after decoding. The draft upscaler shares
the same memory budget. Replacing a decoder leaves the diffusion weights intact.
A worker still requires a restart to advertise a different checkpoint.
If an allocation fails, the running graph
can release weights from inactive caches. Each worker reports diffusion bytes
read, bytes retained and weights reused after a successful session.

Use `worker --idle-unload SECONDS` to release prompts and model weights after a quiet period. Zero
(the default) disables expiry. Probes and checkpoint hints leave the timeout unchanged.
Expiry waits for an active shard session to finish.

## Tests

```sh
make -C blood check
make -C blood test
make -C blood metal-test
make -C blood host-test
```

`test` needs ffmpeg on the `PATH`. `h3proof` explores every buffer schedule of up to five
operations over three buffers, varying whether each binding is a host input or a temporary.
It checks that each buffer is released once after its last use and that no input or requested
output is marked as scratch. These traces cover bindings and kernel consumers. Separate tests
cover exchange destinations. The model does not verify longer graphs, GPU execution or accuracy.

## What has been compared with Rust

Measured on an Apple M5 Max with the INT8 checkpoints. Equality means identical decoded RGB, raw
video frames and floating-point PCM.

| Workload | Result |
| --- | --- |
| Three individual seeds each for 2048 × 2048 images, PDMD upscaling and 640 × 384 video with 73 frames | Equal to Rust and the upstream `63594b5` build |
| Local 512 × 512 single-step images with FP32, FP16 and INT8-FP16 attention | Equal to Rust, including the saved text context and latent |
| Two seeds at 2048 × 2048 in one batch | Equal |
| Text and keyframe video, drafts | Equal |
| FP32 reference image editing at 512 × 512 | Equal, including the latent |
| Reference pictures, a first frame, a silent H.264 clip, 32 kHz stereo WAV or H.264 with uncompressed stereo audio at 320 × 192 | Equal in the tested cases |
| AAC reference input | Differs. On macOS, AVFoundation and Symphonia can decode different PCM samples from the same file before inference. |
| One worker, either language on either side | Equal |
| Two workers with measured rates | Equal with the same split across all eight language combinations, including a 1∶16 product ratio and 3∶1 attention ratio. Splitting attention can change rounding relative to one worker. |
| AAC in the final MP4 | Differs, since the encoders differ. The PCM before encoding is equal. |

The two-worker runs used processes on one Mac. Speed across several machines, and speed and
accuracy on NVIDIA hardware, have not been measured. The CUDA host code compiles on Linux ARM64
and passes its tests without a GPU.

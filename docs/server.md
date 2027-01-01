# Server

`mmh3 server` takes a generation over HTTP and keeps its models loaded between the generations it
runs, so a machine asked for one video after another reads the checkpoints once. It also generates
images with [Image](image.md), see [Asking for an image](#asking-for-an-image).

```sh
export MMH3_MODELS=$PWD/models

target/release/mmh3 server
```

It waits on `127.0.0.1:8833` and writes each generation into a directory of its own under
`$XDG_CACHE_HOME/mmh3/jobs`. `--listen ADDR` and `--jobs DIR` change either.

Each video is MP4, written the way `mmh3 generate --out FILE.mp4` writes it, which on CUDA takes
NVENC. `--format webm` writes WebM instead, from a build with the `webm` feature. A GPU without
NVENC hands every video to ffmpeg with `--ffmpeg`, which comes last and takes the rest of the line
as ffmpeg's arguments, as it does for a generation. See [Output](output.md).

```sh
target/release/mmh3 server --ffmpeg
```

The rest of the server's line is what `mmh3 generate` takes about the machine: `--models`, `--dit`,
`--text-encoder`, `--video-vae`, `--audio-vae`, `--devices`, `--worker`, `--worker-units`,
`--local-worker`, `--token`, `--vram-budget` and `--consistent`. Every generation is told them, and
a request may not give them. What to generate is a request's, and the server refuses it on its own
line.

There is no authentication. A machine that should answer anybody but itself wants something in
front of this that decides who may ask, which is why the default is loopback.

## Asking for a generation

A form field is the option of the same name, so what `mmh3 generate` takes on the command line about
what to generate this takes as a field. A field that carries a file is written beside the generation
and stands for the path it was written to. `first-frame`, `last-frame`, the references,
`prompt-file` and `context` take only such a file. `lora`, `patch`, `dwd` and `latent-upscaler` take
the name of a file in the models directory, looked for where `mmh3 generate` looks for it.

Spatial drafts can use workers. For `draft-mode=temporal` or `both`, use `dwd` on a
single local device without worker options. Other server runs pass the DiT through a
worker session, even on one GPU, and the session cannot carry a draft's frame times.

```sh
curl -X POST http://localhost:8833/v1/generations \
  -F prompt="A red panda sips tea on a sunny wooden porch while birds chirp in the garden." \
  -F steps=4 -F seed=2
```

```json
{
  "id": "6ab1cf3b0000",
  "state": "queued",
  "queued": 1790037819,
  "seconds": null,
  "step": null,
  "steps": null,
  "error": null
}
```

`state` is `queued`, `running`, `done` or `failed`, `seconds` is how long it took once it is one of
the last two, and `error` says why it is `failed`.

The answer is the generation rather than the video, which is not there yet. There is one generation
at a time, which takes every GPU the machine has, and the rest wait their turn.

Reference images, sounds and clips go the same way, as repeated fields in the order the prompt
refers to them:

```sh
curl -X POST http://localhost:8833/v1/generations \
  -F prompt="<Picture 1> walks past <Picture 2>." \
  -F reference=@cat.png -F reference=@street.jpg
```

A field that is not an option of a generation or that is the machine's is refused by name, and so
is a file longer than the server takes. See [Usage](usage.md) for what the options mean.

## Asking for an image

`POST /v1/images` takes an image to generate with [Image](image.md) the same way. Its fields are the
options of `mmh3 image` about what to generate: `prompt`, `prompt-file`, `reference`, `width`,
`height`, `min-generation-area`, `seed`, `attention-precision`, `attention`, `sparse-tau`, `sparse-min-tokens`,
`sparse-start`, `draft-steps`, `latent-upscaler`, `renoise-sigma`, `steps`, `shift`, `patch`,
`lora`, `lora-strength` and `lora-mode`. `latent-upscaler`, `patch` and `lora` take the name of a
file in the models directory as a video's do. A field that starts with `<`, as a prompt that refers
to `<Picture 1>` does, goes to curl with `--form-string`, since curl reads `-F name=<file` from a
file.

```sh
curl -X POST http://localhost:8833/v1/images \
  --form-string prompt="<Picture 1> at night, the street lamps lit." \
  -F reference=@street.jpg -F width=4096 -F height=4096
```

The answer is a generation like any other, which waits its turn with the videos and is watched the
same way, and its image is a PNG at `GET /v1/generations/{id}/image`.

An image runs on this machine's card even when the server has workers. It keeps its text
encoder, DiT and image VAE in the local model table. The server takes the DiT and image VAE
from the models directory or from `--image-dit FILE` and `--image-vae FILE`.

A device keeps one encoded prompt by default. Changing the seed, size or step count can reuse the
states of the same text. The key includes the encoder, token IDs and encoder attention
precision. Images and plain-text videos can share an entry when these match. For image
edits, keyframes and picture references, the prompt also depends on the picture type,
dimensions and pixels in input order. Video prompts with sound or clips skip this cache.

To alternate prompts, start the server with `MMH3_PROMPT_CACHE_ENTRIES=2`. It accepts a
single digit from 1 to 8. Other settings keep the default. Each hit moves an entry to
the front. The device drops the least recently used entries to fit the count and a
shared budget of 4096 tokens (80 MiB of FP32 states). A longer prompt can still occupy
the cache alone. Prompt entries are shared across requests on that device, so only
increase the limit where keeping earlier inputs in memory is appropriate.

On Metal, changing just the instruction can reuse the language states and attention
inputs through the last picture. This skips the vision tower and the language layers
for those tokens. It requires matching fitted pictures in order, picture positions,
token IDs, encoder and attention precision. The server keeps one such prefix with
a 256 MiB limit for its states and attention buffers, separate from the complete
prompt cache. It uses this path only with INT8 language projections and FP16
attention on the matrix units. It drops the prefix before evicting a model.

The device also keeps the last set of picture distributions by VAE and fitted pixels.
Changing the prompt can reuse these distributions. Each seed still samples its own noise
and runs every generation step. `--idle-unload` clears these caches.

On a DGX Spark, two 1024×1024 images against a server just started took 16.2 s and then 9.5 s.
Two 4096×4096 images with the [faster settings](image.md#faster) took 34.0 s and then 26.1 s:

```sh
curl -X POST http://localhost:8833/v1/images \
  -F prompt="A red panda in a knitted scarf sits on a mossy log in a misty pine forest at dawn." \
  -F width=4096 -F height=4096 -F draft-steps=2 \
  -F latent-upscaler=minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors \
  -F attention=sol -F attention-precision=int8-fp8
```

## Watching one

```sh
curl -N http://localhost:8833/v1/generations/6ab1cf3b0000/events
```

One event a step, then one for the end, and then the stream closes.

```
data: {"error":null,"id":"6ab1cf3b0000","queued":1790037819,"seconds":null,"state":"running","step":3,"steps":4}

data: {"error":null,"id":"6ab1cf3b0000","queued":1790037819,"seconds":10.9,"state":"done","step":null,"steps":null}
```

Asking again works as well, at `GET /v1/generations/{id}`, and says the same thing.

## Taking the video

```sh
curl http://localhost:8833/v1/generations/6ab1cf3b0000/video -o out.mp4
```

The video is `video/webm` rather than `video/mp4` from a server started with `--format webm`. Until
the generation is done this answers 409 rather than a video.

## What a server holds

```sh
curl http://localhost:8833/v1/status
```

```json
{
  "generating": "6ab1cf3b0000",
  "generations": 7,
  "memory": {"free": 57481990144, "total": 130660909056},
  "models": ["text_encoder", "video_vae", "image_vae", "audio_vae", "dit"],
  "queued": 1
}
```

`models` is `null` rather than a list while a generation has them, since a machine that is busy is
not a machine holding nothing. `memory` is what the GPUs have between them, and `models` is what
any of them holds.

For ordinary videos the server lends its cards through an in-process worker, even on
one card. The [latent upscaler](draft-steps.md) uses the same device table. On Metal,
pi-H3 DWD requests use the table directly and can keep their DiT with its adapters,
audio VAE and pixel refiner across requests. An incompatible adapter list or a change of
checkpoint replaces the DiT. The refiner depends on the patch and selected precisions.
On Metal, Veda also runs its steps locally. With the standard DiT weights the
server can keep the DiT and its predictor together. Replacing the predictor,
switching attention methods or changing the checkpoint requires a fresh DiT.
The same adapter rules apply. INT4 DiTs still load per request. Workers can
still encode the prompt and decode the output.

With `--worker`, the server lends local cards only when given `--local-worker`. The
[distributed generation](distributed.md) options `--vram-budget GB`, `--idle-unload SECONDS`
and `--consistent` also apply to the server. The idle timer starts when the server finishes
a job and waits for the next one. A running job can still release models to make room.

On a DGX Spark, reading the models is what the first generation pays and the ones after it do not,
whatever they generate. Three generations of the same request against a server just started:

| Request | First | Then |
| --- | ---: | ---: |
| 448×256, one step | 12.3 s | 5.3 s, 5.0 s |
| 1344×768, four steps, [FastH3](fasth3.md) | 88.3 s | 77.0 s, 80.5 s |

So it is the short generation that gains most: reading the models is more than half of the first
one and less than a tenth of the second. The rest of the second takes as long however the models
arrived:

| Stage of the 1344×768 FastH3 generation | Time |
| --- | ---: |
| Reading the models, the first time only | 6.4 s |
| The four steps | 58 s |
| The video VAE | 19 to 22 s |

## Every request

| | |
| --- | --- |
| `POST /v1/generations` | Take a generation, as `multipart/form-data`. Answers 202 and the generation. |
| `GET /v1/generations` | Every generation this server was asked for, the most recent first. |
| `GET /v1/generations/{id}` | What one is doing, with the step it is on while it runs. |
| `GET /v1/generations/{id}/events` | The same as it happens, as server-sent events. |
| `POST /v1/images` | Take an image, as `multipart/form-data`. Answers 202 and the generation. |
| `GET /v1/generations/{id}/video` | The video, once there is one. |
| `GET /v1/generations/{id}/image` | The image, once there is one. |
| `DELETE /v1/generations/{id}` | Take one away with whatever it wrote. |
| `GET /v1/status` | What this machine is doing and what it is holding. |

A generation that is running is not taken away: `DELETE` answers 409 and leaves it. Stopping one
half way is not something this does yet.

## Building it

The server is the `server` Cargo feature, which `make` includes. A build that leaves it out has no
`mmh3 server` and none of the crates behind it. See [Build](build.md).

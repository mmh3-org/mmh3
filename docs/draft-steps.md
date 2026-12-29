# Draft steps

By default, `--draft-steps N` runs the first N steps of a generation on a canvas of half the width and height,
a quarter of the video tokens, and the rest at full size. The early steps of a few-step model settle
the layout and the motion, and a smaller canvas is enough for that.

## How it works

The draft steps start from noise of the half-size latent. After the last of them, mmh3 takes the
clean latent that step predicts, enlarges it to the full canvas with the
[latent upscaler](#latent-upscaler), and noises it again to the next sigma with fresh noise from the
seed. The steps after it run at full size and draw the details. The audio latent does not depend on
the canvas and goes through every step as it is.

With `--attention sol`, draft steps use a minimum of zero tokens by default, so even a
small draft can use Sol-Attn after `--sparse-start`. An explicit `--sparse-min-tokens`
applies to the draft and full-size steps alike.

A spatial draft with [workers](distributed.md), and so the [server](server.md), opens one session for the
draft steps and another for the steps at full size, on the same connections.

## Generate

```sh
target/release/mmh3 generate --prompt-file prompt.txt --out out.mp4 \
  --steps 4 --shift-video 6 --shift-audio 3 --attention sol \
  --attention-precision int8-fp8 --sparse-start 0 \
  --lora models/loras/minimax_h3_fl2v_turbo_4step_v1.2_768p_comfyui_bf16.safetensors \
  --draft-steps 2 \
  --latent-upscaler minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors
```

For spatial drafts the width and height must be multiples of 64, so that the half-size canvas stays on the
32-pixel grid. Draft steps do not run with keyframes or references.

`mmh3 image` takes `--draft-steps` and `--latent-upscaler` too, as [Image](image.md#faster) shows.

## Temporal drafts

Try a two-step pi-H3 DWD run on Metal with the first step at the usual resolution and
about half the video tokens. The DWD refiner only sees the final, full-size step.

```sh
make generate LORA=pih3-dwd OUTPUT_OPTIONS="--draft-steps 1 --draft-mode temporal"
```

The 73-frame clip has 22 latent frames. A temporal draft keeps frames 0, 2, …, 20 and 21
at their original positions relative to the audio. It interpolates the missing clean
latents according to the time each latent covers, then adds noise for the next step.
The draft needs more than two latent frames. The DiT steps run locally because worker
sessions do not carry the selected frame times. The server uses such a session even
on one GPU unless the request uses `dwd`. For temporal drafts without DWD, use
`mmh3 generate` with local steps.

Use `--draft-mode both` to reduce time and space together, for example at 640×384.
The temporal interpolation runs before the spatial upscaler. Only `spatial` and `both`
accept `--latent-upscaler`. These modes change the sample. Check motion, especially fast
actions, and audio synchronisation before using temporal drafts for a final clip.

## Preview and resume

Use the same generation settings for the two commands. For example, with the two-step
[pi-H3 DWD](pih3.md) patch **and** a video VAE in the models directory:

```sh
set -- --models models --width 640 --height 384 --frames 73 --seed 1 \
  --schedule pih3 --steps 2 --dwd minimax_h3_pih3_2step_dwd.safetensors \
  --attention sol --sparse-start 0 --draft-steps 1 --draft-mode both
target/release/mmh3 generate "$@" --prompt "A small red boat drifts under a stone bridge." \
  --save-draft boat.safetensors --out preview.mp4
target/release/mmh3 generate "$@" --resume-draft boat.safetensors --out final.mp4 \
  --latent-upscaler minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors
```

The preview shows the clean prediction at 320×192 over the full 73 frames. It can show
strong artefacts at this early step. Use it to judge composition and motion. It needs the
video VAE even with DWD, since the refiner needs the features of the final step.
The draft checkpoint keeps the prompt embeddings, video, audio, audio velocity and random
stream. Treat it as private. Saving refuses to overwrite a draft. These file options belong
to `mmh3 generate` only.

Resuming skips the text encoder and the draft steps. The dimensions, schedule, seed,
draft settings, DiT and adapters must agree. The checkpoint compares models by the same
sampled digests as workers. It never supplies a file path. For a repeatable comparison
keep the same precision and attention options. Spatial enlargement runs only when
finishing the video, so the choice of upscaler can wait until then.

## Latent upscaler

[LBH-123-AI's latent upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler) is a 3D
CNN trained to double the width and height of a MiniMax H3 latent. `--latent-upscaler FILE` enlarges
the draft with it, from a path or from a file name in `latent_upscale_models` of the models
directory, where `tools/download-models.sh --latent-upscaler` downloads it. It runs on the GPU in
FP16, on CUDA and on Metal, and takes about 1.3 s to load and 1.3 s to run at 1344×768 on a DGX
Spark. A [server](server.md) keeps it loaded between generations, like its other models.

Without `--latent-upscaler`, mmh3 enlarges the latent bilinearly. A latent mixed that way is not one
the VAE expects, and the steps at full size leave marks of it: specks and letter-like shapes on
faces, and with fewer steps left, a dotted grid over the lights and the background.

## How many

With a 4-step model, about 2 is the limit. At 3, only the last step runs at full size, and the
half-size canvas settles the layout and the motion, so the video changes noticeably.

The same seed gives a different composition with draft steps than without them. With the Turbo
LoRA, the videos with draft steps came out sharper, with less background blur. So far draft steps
have been compared visually on one prompt and a few seeds only.

## Performance

With the settings of each LoRA's page and seed 1, a complete generation took:

| Machine | Clip | Model | Without | With 2 draft steps |
| --- | --- | --- | ---: | ---: |
| DGX Spark | 1344×768, 124 frames | [lightx2v Turbo LoRA](lightx2v-turbo.md) | 83.2 s | 61.5 s |
| DGX Spark | 1344×768, 124 frames | [DMAD](dmad.md) | 83.5 s | 62.0 s |
| M6 | 768×448, 56 frames | [lightx2v Turbo LoRA](lightx2v-turbo.md) | 72.9 s | 58.0 s |
| M6 | 768×448, 56 frames | [DMAD](dmad.md) | 73.1 s | 57.5 s |

On the DGX Spark, a draft step took about 3.5 s, against about 14.5 s at full size, and the latent
upscaler 2.6 s. On the M6 the upscaler took 2.5 s, 1.7 s of it loading.

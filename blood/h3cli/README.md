# h3cli

Standalone Blood 0.0.25 library for the mmh3 image and video command lines. The namespace is `h3cli`. It has no package dependencies, executable, GPU calls or model loading.

## Calling the parser

`pub fn parse(command: str, args: [str]) -> Options fails { Error }` is pure. Pass `"image"` or `"generate"` and the remaining arguments, excluding the executable and command. On failure, display `Error.message`. The parser does no shell splitting. Scalar options use their last value. Each value must immediately follow its option and cannot begin with `--`. Repeated references and workers retain order. The `raw` map stores the last value per name without the leading dashes, including empty strings for switches. Use it to distinguish absence from explicit zero or empty text. The ffmpeg tail is separate.

```blood
let image = h3cli.parse("image", [
    "--prompt", "a red boat", "--models", "models",
    "--seeds", "1,2", "--out", "result/{seed}.png"
])?
assert h3cli.output_path(image, image.seeds[1]) == "result/2.png"

let video = h3cli.parse("generate", [
    "--width", "640", "--height", "384", "--frames", "73",
    "--steps", "2", "--schedule", "pih3", "--attention", "sol",
    "--sparse-start", "0", "--dwd", "minimax_h3_pih3_2step_dwd.safetensors",
    "--prompt", "a red boat", "--models", "models", "--seed", "1",
    "--out", "1.nut", "--ffmpeg", "-c:v", "rawvideo", "-c:a", "pcm_f32le"
])?
assert video.use_ffmpeg && video.ffmpeg.len() == 4
```

## Options

Public fields use underscores in place of hyphens. See [the complete field list and flag allowlist](src/options.blood). Paths start as supplied. Missing strings are empty. Counts, dimensions and seeds are u64. Scalar integers allow underscores. Real values must be finite and use f32 except the three f64 sparsities.

* Both commands require `--out`. Give one of `--prompt`, `--prompt-file` and `--context`, or use `--resume-draft` for video. A context excludes all reference media and keyframes. `--consistent` is a switch.
* `--seed` defaults to zero. In batch mode, iterate `seeds` instead, including for the first seed. `--seeds` takes distinct comma-separated unsigned integers without signs, spaces or underscores. It requires one local device and excludes `--seed`, workers, media and latent saving. `--batch-size` requires a batch and defaults to 2 there, otherwise the field is 0. Each batch filename must contain `{seed}`. `seed_path(template, seed)` replaces every occurrence in the final POSIX component. `output_path(options, seed)` leaves single outputs literal. Call `check_destinations(options)?` with `std.sys.Fs` before rendering and again after saving context. It checks existing file identities and compares new names within their actual parent directories. Dangling links and missing parents fail the check.
* Image output is PNG. Width and height default to 2048, minimum 32. `min_generation_area` defaults to 4194304, range 1024–16777216. The scaled canvas rounds each side to the nearest 32 with ties to even. Use `canvas_width` and `canvas_height` for sampling and `width` and `height` for output. `frames` is 0. `steps` is 0 for the checkpoint schedule, otherwise a positive uniform count. `--shift` requires explicit steps and defaults to 12. `--save-context` excludes references. `--save-latent` takes a single output. Up to 16 `--reference` pictures are allowed.
* Video defaults to 1344 × 768, with positive sides divisible by 32. Frames default to 124 and round up to the next count of the form 17n + 5, including 5. With keyframes and neither dimension specified, both sides and canvas fields are 0. Use `keyframe_canvas(width, height)` on the decoded first frame, or last frame when only that is present. Keyframes exclude references. `references`, `reference_audio` and `reference_video` accept up to 9, 3 and 3 paths respectively. Output is MP4 or WebM unless `--ffmpeg` occurs. It sets `use_ffmpeg` and copies all remaining arguments verbatim to `ffmpeg`, including an empty tail for the default recipe.
* Video schedules are `uniform` (default 20 positive steps), `taomate` (3 fixed, omit steps) or `pih3` (2 by default, also accepts 4). Sampler defaults to `euler` and also accepts `renoise`. Video and audio shifts default to 12 and 3. DWD requires pi-H3 Euler, no references, VSA, patch or workers, and one local device.
* For a single video with draft steps, `--save-draft FILE` writes a new private checkpoint and a preview. Use `--resume-draft FILE` with the same generation settings to finish a [saved draft](../README.md#save-a-preview-and-finish-it-later). The checkpoint supplies its own prompt context. Keep it separate from `--out`. Both flags exclude `--seeds` and reference media.
* Draft steps default to 0. Drafts exclude media. A spatial draft needs canvas sides divisible by 64. Video also accepts `--draft-mode temporal` to thin only the video timeline or `--draft-mode both` to thin it and halve both sides. These two modes require more than two latent frames and local diffusion steps. Only drafts that halve both sides accept `--latent-upscaler`. Leave at least one full-size step unless using image `--renoise-sigma`, which requires a draft and a positive sigma below the last draft sigma. With checkpoint steps the parser checks only the open interval (0,1). The runtime must check draft length and the actual upper bound against the loaded schedule.
* Attention accepts dense, sol, vsa and veda. Images default to dense. For video an empty field defers to `attention_method(options, vsa_gates)`, which selects VSA with gates and dense otherwise. Sol defaults to tau 1.3 and start 0.2. With `--attention sol`, `--sparse-min-tokens N` sets the minimum number of packed tokens for both draft and full steps. Omit it for 0 on drafts and 12,288 on full steps. Zero removes the size limit and keeps the start fraction in effect. The worker protocol accepts values up to 4,294,967,295. Other starts default to 0. VSA and both Veda sparsities default to 0.9 in [0,1). LoRA strength defaults to 1 and mode to adapter, also accepting merge. VRAM budget defaults to 0 GB and must be non-negative. Supplied numeric and enum settings are validated even when an inactive method would ignore them.
* `workers` lists explicit machines in rank order. Local machines have `local = true` and an empty address. One `--worker-units` may follow each machine. The u32 mask uses prompt 1, video 2, audio 4 and steps 8, default 15. A named worker with `--devices` requires `--local-worker`. Device order and duplicates are preserved. `device_ids(options, count)` expands an omitted list to all devices and validates indices. Starting workers and deciding whether to lend implicit local devices belong to the caller.

## Resolving inputs

```blood
provide { std.sys.Host } {
    let prompt = h3cli.read_prompt(video)?
    h3cli.check_media(video)?
    let local = h3cli.resolve_models(move video)?
    assert local.dwd == local.patch
}
```

This example requires the named DWD file. Filesystem helpers fail with `Error`. `read_prompt` preserves UTF-8 file contents, returning inline text or an empty string for context. `read_token` reads and trims `token_file` or returns empty. `check_media` checks context, keyframe and reference paths are regular files. None decodes media or validates tensors.

`models_directory` prefers `--models` over `MMH3_MODELS`. `model_path(options, name)` resolves one model by flag name without dashes. `model_path_in(options, name, root: Option<str>)` uses a caller-supplied root instead. Main checkpoints honour explicit paths verbatim, otherwise join the root with the exported file constants. `dit_file` selects image, FL2VA for text or keyframes, or REF2VA for any video reference. The default video VAE prefers an existing INT8 file over FP16. Adapters require an existing path or a match under the root. Patch and DWD search patches then loras, LoRA searches loras, and the upscaler searches latent_upscale_models. Missing optional flags return empty strings.

`resolve_models(move options)` returns options populated for local execution, skips the encoder for context, resolves Veda when selected and sets the effective patch to DWD when present. The raw map stays unchanged. For distributed execution resolve individual models only when required locally. Main checkpoint existence, checkpoint contents, available codecs and hardware features remain runtime checks.

`local_precision(options, backend, tensor_ops)` returns attention and linear strings for local steps. Metal defaults to fp16 and int8 with tensor operations, fp32 and mps-fp16 otherwise. It accepts fp32, fp16 or int8-fp16 attention, fp32, fp16, int8 or mps-fp16 linear precision and adapter mode. CUDA defaults to bf16 and int8, also accepts int8-fp8 and nvfp4 respectively, requires bf16 for Veda and rejects seed batches. Parse accepts the union so a worker can supply another backend.

`graph_precision(options, backend, tensor_ops)` selects the portable graph's
precision. It defaults to FP16 attention and INT8 linear layers. Explicit
`bf16` and `int8-fp8` require the local CUDA graph. Both accept dense,
Sol and VSA attention, including automatic selection for video. The token refiner uses dense BF16 in either
case. Workers cannot use these two precision settings.

Run `blood check`, `blood lint` and `blood test` in this package with `BLOOD_JOBS=1`. Tests include the argument layouts from `tools/benchmark_seeds.py` for image, native MP4 and raw video with PCM.

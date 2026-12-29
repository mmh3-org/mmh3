# h3picture

Pure Blood 0.0.25 CPU preparation for H3 conditioning, Qwen vision and PNG output.
Workspace dependencies are `h3media`, `h3tokens` and `h3layout`.

## Pictures

All picture arguments and results are `h3media.Picture` with planar RGB
`[3,height,width]` FP32 samples in [0,1]. Sizes use positive `u64` dimensions,
with products that fit in memory and in `u64`. Callers validate dimensions and
buffer lengths before passing untrusted input. Shape violations can trap.

- `from_rgb8(bytes,w,h)` divides interleaved RGB bytes by 255.
  `rgb8(p)` multiplies by 255, clamps and truncates to interleaved bytes.
  `to_tensor(p)` returns interleaved FP32 `[height,width,3]`.
- `canvas_for(w,h)`, `canvas_size(w,h,min_area)`, `reference_size(w,h,cw,ch)`,
  `bound_short_edge(w,h,low,high,step)` and `vision_size(w,h,factor,min_pixels,max_pixels)`
  return `(width,height)`. Use positive steps and ordered bounds.
- `resize(p,w,h)` uses Pillow's horizontal then vertical 22-bit fixed-point
  Lanczos passes. `fit(p,w,h,stretch)` stretches when true and otherwise
  centres a covering crop. `crop(p,w,h)` takes the top left.
  `edit_reference(p)` returns `.None` below 32 pixels on either side or
  `.Some(EditReference)` containing `encoded` for the VAE and `vision` for Qwen.
- `png_pixels(p,w,h)` quantises first, then uses image 0.25.10 Lanczos3
  with a vertical FP32 intermediate. Pass the result's `pixels`, `width`
  and `height` to `h3media.image`. Every byte survives this second conversion.
  The sine approximation covers the filter's limited argument range and
  targets Apple Silicon Darwin's `sinf`. Other Rust libm implementations
  may round differently.

## Vision

`VisionGrid.for_picture(height,width)` takes pixel dimensions in **height first**
order, both divisible by 32. Grid fields count 16-pixel patches. Methods
`patches()`, `tokens()` and `patch_order()` give the patch count, merged count
and coordinates in 2×2 merge order.

`patchify_picture(p)` duplicates a still. `patchify_frames(a,b)` takes two
equally sized frames. Both return `(grid,values)` with FP32 rows of 1536
normalised values in channel, temporal, row, column order.
`position_embeddings(table,grid)` infers the hidden width from the flattened
FP32 table of 2304 rows and rounds weights, products and additions to BF16.
Upload both vectors as matrices with `grid.patches()` rows for `h3qwen.vision`,
passing `grid.width` and the corresponding `picture_starts` entry.
`rotary_angles(grid)` returns 36 FP32 angles per patch.

`vision_prompt(tokenizer,text,references)` accepts `PromptReference.Picture(grid)`,
`.Sound` and `.Clip { grid, timestamps }`. Give one finite FP32 timestamp in
seconds per frame pair, with absolute tenths fitting in `u64`.
`picture_prompt(tokenizer,text,grids,max_tokens)` truncates each edit label
and the text independently. Both return `VisionPrompt` with `ids`,
`picture_starts`, `modalities` (`h3layout.Modality`) and `positions`.
Copy each position's `time`, `height` and `width` fields into `h3qwen.Position`.

## Checks

From the repository workspace run `BLOOD_JOBS=1 blood test blood/h3picture --release`.
The prompt test reads the repository's tokenizer merges. The Rust fixture
generator in `fixtures/oracle.rs` links against `mmh3_core` and `image` 0.25.10.
It hashes every output byte or FP32 bit pattern, and each prompt's IDs,
modality codes and three axes. Tests use synthetic RGB at real reference
and canvas sizes. They cover CPU data preparation through the pixels sent
to the encoder. They do not run a model, GPU kernel or PNG codec.

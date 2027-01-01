"""Generate one CUDA translation unit from the graph's Metal operations."""

import argparse
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
MODELS = ROOT / "blood/engine/models"
SOURCES = (
    ROOT / "crates/mmh3-metal/kernels/ops.metal",
    MODELS / "h3audio/prepare.metal",
    MODELS / "h3reference/prepare.metal",
    MODELS / "h3upscale/layout.metal",
)
INDICES = {
    "thread_position_in_grid": "blockIdx.x * blockDim.x + threadIdx.x",
    "threadgroup_position_in_grid": "blockIdx.x",
    "thread_index_in_threadgroup": "threadIdx.x",
    "thread_index_in_simdgroup": "threadIdx.x % 32",
    "simdgroup_index_in_threadgroup": "threadIdx.x / 32",
}
KERNEL = re.compile(r"kernel void\s+(\w+)\((.*?)\)\s*\{(.*?)^}", re.M | re.S)
# Parameter positions used as dimensions or divisors, excluding optional flags and offsets.
DIMENSIONS = {
    "binary_op": (1,), "modulation": (1,), "add_scaled": (1,),
    "slice_rows": (2,), "copy_rows": (1,), "gather_indexed_rows": (1,),
    "scatter_indexed_rows": (1,), "dwd_expand_rows": (0, 1, 4, 5),
    "dwd_pixels": (3, 4, 5, 6), "embedding": (1,), "transpose": (1,),
    "rotary": (1, 2), "audio_columns": (2, 3, 7), "audio_reorder_weight": (1, 2, 3),
    "audio_transpose": (2, 3, 5), "audio_snake": (1, 2), "audio_encoder_snake": (1,),
    "audio_pool_heads": (1, 2, 3), "video_unpatch": (1, 2, 3, 4),
    "video_blend_tile": (7, 8), "video_write_frames": (1, 5),
    "swiglu": (1,), "swiglu_interleaved": (1,), "interleave_swiglu_rows": (1,),
    "attention_unmasked_128": (0, 1, 2, 3, 5),
    "attention_inputs": (0, 4), "pad_heads_to_half": (1, 2), "unpad_heads": (1, 2),
    "finish_linear": (1,), "shard_pack": (1, 2, 3), "shard_unpack": (1, 2),
    "dequantize_rows": (1,), "veda_gather": (2, 3), "veda_scatter": (2,),
    "video_encoder_tile_input": (1, 4, 5, 6, 7), "video_encoder_norm_partials": (0, 1, 2),
    "video_encoder_norm_statistics": (1, 2, 3), "video_encoder_norm_silu": (1, 2),
    "latent_upscaler_temporal": (1, 2), "latent_upscaler_resize": (1, 2, 3, 4, 5),
    "h3_audio_normalise": (1,), "pack_convolution_weight": (3, 5), "h3_reference_blend": (1, 2),
    "hadamard": (),
}




def expand_attention(match):
    body, calls = match.groups()
    body = re.sub(r"[ \t]*\\\n", "\n", body).replace("attention_##D", "attention_D")
    body = body.strip()[:-1].rstrip() + "\n}"
    kernels = []
    for call in calls.strip().splitlines():
        dim = re.fullmatch(r"ATTENTION\((\d+)\)", call).group(1)
        kernels.append(re.sub(r"\bD\b", dim, body.replace("attention_D", "attention_" + dim)))
    return "\n".join(kernels)


def translate(source):
    source = re.sub(r"//[^\n]*", "", source)
    source = source.replace("#include <metal_stdlib>", "").replace("using namespace metal;", "")
    source = re.sub(r"#define ATTENTION\(D\)(.*?\n\s*})(.*?)#undef ATTENTION",
                    expand_attention, source, flags=re.S)
    source = re.sub(r"^(float|void|uint|uint2) ", r"__device__ \1 ", source, flags=re.M)
    source = re.sub(r"\bchar\b", "i8", source)
    source = re.sub(r"\bthreadgroup (?=(?:const )?float \*)", "", source)
    source = re.sub(r"\bthreadgroup ", "__shared__ ", source)
    source = re.sub(r"\b(device|thread) ", "", source)
    source = re.sub(r"\b(exp|exp2|sqrt|rsqrt|sin|cos|tanh|rint|ldexp|fma)\(", r"\1f(", source)
    for old, new in {
        "constant constexpr": "constexpr",
        "constant uint *": "const uint *",
        "threadgroup_barrier(mem_flags::mem_threadgroup)": "__syncthreads()",
        "simdgroup_barrier(mem_flags::mem_threadgroup)": "__syncwarp()",
        "atomic_uint": "uint",
        "atomic_fetch_add_explicit(": "atomicAdd(",
        ", memory_order_relaxed)": ")",
        "as_type<float>": "__uint_as_float",
        "as_type<uint>": "__float_as_uint",
        ' _Pragma("clang loop unroll(full)")': "",
        ' _Pragma("clang loop unroll_count(4)")': "",
        "precise::": "",
        "abs(": "fabsf(",
        "float2(": "make_float2(",
        "uint2(": "make_uint2(",
        "popcount(": "__popc(",
    }.items():
        source = source.replace(old, new)
    return source


def word_count(body):
    if re.search(r"\bp\b(?!\[\d+\])", body):
        raise ValueError("Expected literal parameter indices")
    indices = [int(i) for i in re.findall(r"\bp\[(\d+)\]", body)]
    return max(indices, default=0) + 1


def kernel(match, specs, attention_words):
    name, signature, body = match.groups()
    declarations = []
    buffers = 0
    params = False
    grouped = None
    for arg in signature.split(","):
        field = re.fullmatch(r"(.+?)(\w+)\s*\[\[(\w+)(?:\((\d+)\))?\]\]", arg.strip())
        if not field:
            raise ValueError((name, arg))
        kind, var, attr, slot = field.groups()
        if attr == "threadgroup" and (kind, var, slot) == ("float *", "scores", "0"):
            # CUDA launches reserve the full tile limit in static shared memory.
            declarations.append("    __shared__ float scores[SPARSE_MAX_TILES];")
            continue
        if attr == "buffer":
            if params or int(slot) != buffers:
                raise ValueError((name, slot))
            if var == "p" and kind == "const uint *":
                params = True
                expr = "args.words"
            else:
                expr = f"static_cast<{kind}>(args.buffers[{buffers}])"
                buffers += 1
        else:
            expr = INDICES[attr]
            if attr in ("thread_position_in_grid", "threadgroup_position_in_grid"):
                grouped = attr == "threadgroup_position_in_grid"
        declarations.append(f"    {kind}{var} = {expr};")
        if attr == "thread_position_in_grid":
            declarations.append(f"    if ({var} >= args.count) return;")

    words = attention_words if re.fullmatch(r"attention_\d+", name) else word_count(body)
    if name == "pack_linear_input":
        # Blood shares the gated flag with rotate_pack_linear_input.
        words = max(words, 3)
    if not params or grouped is None or buffers > 11 or words > 11 or name in specs:
        raise ValueError(name)
    specs[name] = (buffers, words, grouped)
    return (f"__global__ void op_{name}(Arguments args) {{\n" +
            "\n".join(declarations) + body + "}")


def generate():
    specs = {}
    source = translate("\n".join(path.read_text() for path in SOURCES))
    attention = re.search(r"void tiled_attention\(.*?\{(.*?)^}", source, re.M | re.S)
    attention_words = word_count(attention.group(1))
    source = KERNEL.sub(lambda m: kernel(m, specs, attention_words), source)
    if re.search(r"\[\[|\bkernel\b|\bthreadgroup\b|_Pragma|#define", source):
        raise ValueError("Untranslated Metal syntax")
    if DIMENSIONS.keys() - specs.keys():
        raise ValueError("Unknown operation in dimension checks")
    entries = []
    for name, (n, np, groups) in specs.items():
        dims = DIMENSIONS.get(name, (0,) if groups else ())
        if re.fullmatch(r"attention_\d+", name):
            dims = (0, 1, 2, 3, 5)
        if any(i >= np for i in dims):
            raise ValueError(name)
        mask = sum(1 << i for i in dims)
        entries.append(f'    {{"{name}", (const void *)op_{name}, {n}, {np}, {str(groups).lower()}, {mask}}},')
    launch = (HERE / "launch.cuh").read_text()
    marker = "MMH3_GENERATED_OPERATIONS"
    if launch.count(marker) != 1:
        raise ValueError("Expected one operation table in launch.cuh")
    return "\n".join([(HERE / "prelude.cuh").read_text(), source,
                      launch.replace(marker, "\n".join(entries))])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.parse_args().output.write_text(generate())

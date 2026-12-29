# CUDA attention

Native CUDA Sol and VSA use the shared BF16 and INT8/FP8 kernels. Sol
receives normalised rows. Quantised VSA calls `mmh3_attention_inputs`
on each window before selection, with local tile starts and the window's
rotary angles. Its scales and padded values use the plan's tile count.
The graph owns one quantised workspace per dispatch. The stream processes
windows in order and releases scratch after the last window.

## Portable attention

Each graph group describes up to 64 queries for one head. Eight CUDA blocks
split those queries across warps. Dense groups run in window, head, block
order. Sparse groups run in head, tile order and consume precomputed routes.
The graph must supply valid device offsets, lengths (at most 64 per sparse
tile), route indices and counts, and a non-empty softmax domain per query.
INT8 inputs require four-byte alignment and store all query scales before
all key scales.

The kernels evaluate the same scaled softmax as Metal. Sol-Attn subtracts
the half query's dot product with the key mean in log2 units before merging
the pooled tail. Gated VSA adds the gated coarse result after normalisation.
Expect numerical agreement within tolerance, not bitwise parity. CUDA uses
four-key updates and FP32 weights for the value products. Metal uses larger
tiles and rounds the weights to half. GPU parity and throughput still need
measurement.

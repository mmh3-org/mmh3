# H3 shard planning

Blood 0.0.25 library for a workspace with `h3wire`, `h3layout` and its dependency `h3sampler`. All ranges are half-open. Invalid inputs fail with `std.Malformed`.

## Session

The leader calls `Shard.even(rank, ranks, tokens, heads, alignment)?` or `Shard.weighted(rank, rows_by, heads_by, tokens, heads, alignment)?`. Send `s.spans` as the session shard table. Each worker calls `Shard.from_wire(open.rank, open.ranks, open.shard, layout.len(), heads)?`. An empty table selects alignment 1. Use `s.own()` for local token and head bounds. Keep the validated table unchanged.

Ranks and wire bounds are u32, dimensions are u64 and weights are f64. The 4096-rank limit matches h3net. Empty shares fail. Alignment rounds the initial shares down. Rust assigns the weighted remainder to the last maximum, so an unaligned total can shift subsequent boundaries.

## Exchange

Create `Exchange.new(s, hidden, gated)?` and allocate `e.regions()?` once. `e.local_rows(area, owner)?` locates an owner's rows in a local compute buffer. All offsets and sizes are bytes. Region names use Rust spelling, including `Normalized`.

For each other rank, iterate `e.writes(peer, phase)?` in order. Use `.Projection` for normalised INT8 rows and FP32 scales, or `.Qkv` for packed QKV and optional gate. The latter requires separate send buffers sized by each source window. After attention use `.Attention`. Call `window.check_size(buffer_bytes)?` before slicing. Pass the transfer's `write` and source slice to `h3net.send_write`.

On receipt, call `e.receive(sender, phase, index, reply.value, reply.body.len() - reply.position)?` for the destination window. Count from zero per sender and phase until `last == 1`. Synchronisation, transport, empty barriers and device copies belong to the caller.

## Step results

Return raw final-layer `VelocityRows { first, end, video, audio }` with only the target segments' intersections. Send `part.descriptor()?` and `part.payload()?`. On the leader use `VelocityRows.decode(s.spans[i], reply.value, reply.body[reply.position..])?` and then `assemble_velocity(layout, video_channels, audio_channels, sparse, parts)?`. Supply the sparse settings active for this step. Every packed row, including conditioning, must occur once. The fused scatter restores VSA order and negates once into channel-major video and stereo audio. Image-only runs may use zero audio channels.

## Checks

Run `blood check h3shard`, `blood lint h3shard` and `blood test h3shard` in a scratch workspace. The tests use fixed Rust results. To regenerate them from the repository root with an existing scratch directory in `$work` run

```sh
rustc --edition=2024 --crate-name mmh3_core --crate-type rlib crates/mmh3-core/src/lib.rs -o "$work/libmmh3_core.rlib"
rustc --edition=2024 --extern mmh3_core="$work/libmmh3_core.rlib" blood/engine/models/h3shard/fixtures/oracle.rs -o "$work/oracle"
"$work/oracle"
```

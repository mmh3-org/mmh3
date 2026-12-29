# h3wire

Pure Blood worker protocol 5, frame version 2. Add a path dependency on this package and use namespace `h3wire`.

```blood
let body = h3wire.encode_hello(h3wire.Hello {
    leader: "local", token: "", rdma: [], protocol: h3wire.PROTOCOL,
    consistent: true, device: 0,
})?
let header = h3wire.encode_header(h3wire.Header {
    kind: h3wire.Kind.Hello, request: 1, length: body.len(),
})
// Send header then body. Read exactly HEADER_BYTES bytes into reply.
let response = h3wire.decode_header(reply, 1048576)?
assert response.kind == h3wire.Kind.Welcome
assert response.request == 1
// Read response.length bytes into payload.
let welcome = h3wire.decode_welcome(payload)?.value
assert welcome.protocol == h3wire.PROTOCOL
```

- `encode_header(value: Header) -> Vec<u8>`, `decode_header(data: [u8], limit: u64) -> Header fails { std.Malformed }`. The limit applies to the body before allocation. Header has kind: Kind, request: u64, length: u64.
- For each descriptor T use snake case, e.g. `encode_decode_video(value: DecodeVideo) -> Vec<u8> fails { std.Malformed }` and `decode_decode_video(data: [u8]) -> Decoded<DecodeVideo> fails { std.Malformed }`. The result has `value: T` and `position: u64`. Append raw tensor bytes after the encoded descriptor. Decode leaves them in `data[result.position..]`.
- Types follow worker.rs field names. Strings are str, sizes u64, shapes fixed arrays except Samples, RDMA addresses Vec<[u8; 26]> (empty for none). Descriptors are Hello, Welcome, Checkpoint, EncodeText, TextStates, DecodeVideo (also DecodeWhole), DecodeAudio, Samples, Frames, Canvas, OpenSession, SessionReady, SessionTable (SessionLinks), JoinShard, ShardWrite, StepShard and VelocityPart. Also use suffixes peer_links and remote_regions for Vec<PeerLink> and Vec<RemoteRegion>.
- `digest(tensors: [Tensor]) -> u64` takes name: str, dtype: str, shape: Vec<u64>, start: u64 and end: u64 in checkpoint order.
- Fixed-size encoders `encode_text_states`, `encode_frames`, `encode_shard_write`, `encode_step_shard` and `encode_velocity_part` return Vec<u8> directly. Omit the trailing `?` for these five.
- `kind_code(kind: Kind) -> u16` and `decode_kind(code: u16) -> Kind fails { std.Malformed }` cover codes 1–26.
- `elements(shape: [u32])` and `condition_values(value: Condition)` return u64 and fail with std.Malformed on overflow.

## Boundaries

Read exactly 32 header bytes, set a per-message body limit, and enforce the expected payload size before allocating tensors. Decoders validate each collection count against the remaining bytes and minimum item size. Memory for decoded metadata scales with supplied bytes. Shape fields alone never allocate tensor storage. A zero extent makes the element count zero.

Missing trailing handshake fields use legacy defaults. Partial fields and path counts above four fail with std.Malformed. Rust can silently default partial fields or clamp path counts. Check the negotiated protocol before using a peer. The caller owns transport, authentication, tensor semantics and any rejection of trailing bytes.

The tests in `src/vectors.blood` use descriptors emitted by the Rust worker codecs. The header test uses a hand-checked byte sequence. Run `blood check`, `blood lint` and `blood test` from this package with BLOOD_JOBS=1.

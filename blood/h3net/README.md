# h3net

Blood 0.0.25 transport for mmh3 protocol 5. Include h3wire, h3rdma and h3net in the workspace. A worker provides h3rdma.Native at its entry point. Allow FFI on the h3net and h3rdma dependencies and link the [platform bridge](../h3rdma/README.md). The socket effect in this release is `std.sys.Net`.

## Leader

Inside a function with `needs { std.sys.Net, std.sys.Clock } fails { std.sys.IoError, std.Malformed, h3net.Remote }`, pass a resolved `std.sys.SocketAddr` and the configured token.

```blood
let hello = h3wire.Hello {
    leader: "leader", token: token.clone(), rdma: [],
    protocol: h3wire.PROTOCOL, consistent: true, device: 0,
}
let worker = h3net.connect(address, hello, 268435456)?
defer h3net.disconnect(move worker)?
let latency_ns = h3net.ping(mut worker)?
let gb_per_second = h3net.bandwidth(mut worker, 4194304)?
```

Choose a checkpoint from `worker.welcome.checkpoints` by role and digest. Check `worker.welcome.capabilities` before scheduling work. `prepare(mut worker, checkpoint)?` sends a one-way DiT preload hint. `encode_text(mut worker, request)?` takes an EncodeText descriptor. `decode_audio`, `decode_video` and `decode_whole` also take a final latent byte slice. Use DecodeVideo for both video calls with hand_over false. For a reply `r`, read `r.value` and borrow `r.body[r.position..]`. Tensors use little-endian f32, canvases carry opaque bytes and whole video uses planar YUV420.

For registered chunk reads and bandwidth probes provide `h3rdma.Native` as well.
Connect with `let client = h3net.BulkWorker.connect(address, move hello, 268435456, true)?`
and close with `defer h3net.BulkWorker.close(move client) ?? ()`. The last
argument enables discovery. Use `false` to keep the connection on TCP.
Check `client.registered()` after the handshake. Call `client.bandwidth(size)?`
or `client.decode_video(request, latent)?` and read the reply at its
reported position, including when an individual chunk arrives inline.
Close the connection on any transfer error. See the
[trusted network requirements](../h3rdma/README.md) before enabling discovery.

## Worker

Supply blocking sockets and both `std.sys.Net` and `std.sys.Poll` through `std.sys.Host`. Provide a connection-local layer implementing [Model](src/server.blood). The package supplies no default model. The private test layer and a complete executable client example live in [loopback.blood](src/loopback.blood).

```blood
let listener = h3net.listen(address)?
defer std.sys.Net.close(move listener)?
provide { h3rdma.Native, MyModel } {
    h3net.serve_one(listener, token, 268435456)?
}
```

For a single resident model, provide `std.tasks.PoolTasks` and call `serve_many(listener, token, limit)?`. Six socket handlers share one dispatcher. Every model callback runs on the calling thread. Each handler waits for its own reply before reading another request. Budget for up to six simultaneous bodies and owned copies of model inputs. The accept loop closes excess connections. The caller retains the listener. Cancelling the scope or an accept failure stops the server. Individual protocol and socket errors close only the affected connection.

To expire cached state between requests, call `serve_resident(listener, token, limit, idle_ns)?` with a `Residency` layer. Supply a monotonic nanosecond clock in `now()`. The dispatcher calls `unload()` once on its own thread after the configured quiet period. A zero interval disables expiry. Successful inference calls and shard operations reset the interval. Handshakes, checkpoint hints, failed calls, pings and bandwidth probes leave it unchanged. While a shard session is open, expiry is suspended until the owning connection closes the session or disconnects.

Use a model whose selection remains valid across clients. Calls from different connections can interleave between shard steps. Only one connection can own a shard session. A second open fails until the owner closes or disconnects.

For independent models, accept in the application and call `serve(fd, token, limit)?` in each handler with its own model layer. The handler owns and closes the accepted descriptor. Handle per-connection failures at that boundary. `serve_one` accepts and closes one connection itself.

- `select` runs after token and protocol checks. Bind the requested slot, apply consistent mode and return its Welcome with TCP and empty addresses. Include TRANSPORT_RDMA to allow the handler to pair with the leader. The socket handler owns the link and registration for its connection and advertises the bit only after pairing. Reject unavailable slots. Return only safe public messages in Remote errors.
- `prepare` handles best-effort preloading. The inference callbacks must check authorised checkpoint identities and model-specific dimensions, tile settings, device capacity and output budgets before allocating. Return descriptor and bytes in Output, or just bytes for a canvas.
- `open` receives context floats, modality bytes and condition floats in wire order. Return `h3wire.SessionReady` with the peer listener port and every region this rank receives into, or port zero and no regions for a single rank. Each region names this rank as its owner, address zero and no keys. The server refuses any other offer. Clean up partial acquisitions on failure. After successful open, `close` runs on normal close, disconnect or failure. `join` receives the leader's table. `step` takes video then audio latents and returns velocity rows with video then audio floats.

## Shard coordination

Call `open_session` for each worker in rank order. Call `relay_links` and then `relay_regions` once each with the whole group. TCP workers offer no RDMA addresses. The leader forwards offers between RDMA workers and sends every worker the same region table.

Provide `h3net.Route` to resolve the local address of a connected socket. See [SocketRoute](../h3/src/coordinator.blood). Workers reached over loopback keep each other's original addresses, including IPv6 and distinct IPv4 loopback aliases. A remote worker sees the leader's address on its own connection for each local listener it must dial. Use `listener_flags` in the welcome capabilities to distinguish a loopback-only binding from a wildcard listener reached over loopback. The leader refuses unreachable calls before broadcasting the table. For a multi-host session, bind each worker to an interface reachable by its peers. Use `ready` and `send_table` directly if the application supplies its own routing.

Send all `step_shard` requests before collecting any `velocity` responses. Assemble the returned rows and finish with `close_session` on each idle rank. Session frames use request zero.

For TCP peers accept lower ranks first, authenticate each accepted descriptor with `identify_peer`, reject duplicates and dial higher ranks with `dial_peer`. Close all peer descriptors in the layer. Use `send_write` and `receive_write` for ShardWrite frames including the empty final marker. When the layout is known, `receive_write_into` checks the descriptor against the expected write and appends only its payload to the destination. Call it in ascending token order with a buffer whose length equals the planned offset. A failed read ends the session. Discard the incomplete buffer.

The model layer owns region lookup, destination bounds, exchange ordering and barriers.

## Limits and tests

The configured body limit covers descriptor and payload together, up to 4 GiB. Handshake, error and rendezvous frames have a separate 1 MiB cap. Reads grow in chunks up to 4 MiB. Budget for full messages and any model allocations. Connect waits up to 60 seconds. Apply application deadlines or task cancellation to blocking exchanges. Use a trusted private network or an encrypted tunnel. The protocol sends the shared token in clear text.

Discard the connection on transport or malformed-frame failure and on any session failure. An ordinary Remote model error consumes its reply and allows another call.

Run `blood check`, `blood lint` and `blood test` with BLOOD_JOBS=1. Tests require ephemeral IPv4 loopback sockets. They exercise framing and callbacks without a GPU or checkpoint.

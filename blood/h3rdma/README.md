# h3rdma

Blood 0.0.25 host bindings for the existing mmh3 RoCE transport. The package
uses C and Blood only. Run the commands below from the repository root.

## Worker transport

On 64-bit little-endian Linux with libibverbs headers and library, run

```sh
make -C blood RDMA=verbs app test
```

The worker links the bridge into the executable. The system loader must
be able to find libibverbs on the deployment host. With the default build
or on macOS, the worker uses TCP and needs no verbs installation.

Only use registered memory with trusted workers and a trusted coordinator
on a private network. The coordinator relays queue pair addresses and
remote keys for the duration of the session. The socket token does not
encrypt this exchange. The buffers live in host memory. Transfers include
copies between the host and GPU.

In auto mode, ranks in different processes offer links before registering
their buffers. Unavailable devices and one-sided offers leave the pair on
TCP. A rank can use both transports in the same exchange. After pairing,
a connection, registration or write failure ends the session. Falling back
on one side would send unexpected data to the other rank. A connected
pair exchanges two TCP barriers per phase, one before consuming the
received bytes and another before reusing that memory.

`worker --transport socket` disables the offers. The leader can run on a
machine without RDMA. If a leader offers addresses in its greeting, an
automatic worker can establish a separate link for this connection.
The reply advertises only a completed connection with matching path counts.

The leader writes a bandwidth probe into the worker's registered memory
and reads decoded video chunks from it. Both operations use the byte count
in the descriptor. The worker keeps this memory until the leader sends an
empty Release message. Sending the descriptor and receiving the complete
release header share a 60-second deadline, twice the transfer timeout.
An empty chunk always travels inline. The worker reuses the registration for smaller requests and
replaces it before larger ones. A registration failure sends the chunk
inline or reports the failed probe. Other replies, including whole video
frames and audio, still use TCP.

The Blood command `worker --probe HOST:PORT` offers ports in auto mode. It
reports either a one-way RDMA write after one warm-up or a TCP round trip.
A probe includes the socket request and response. The two rates measure
different work. The library also supports chunk reads through
[`BulkWorker`](../h3net/README.md). The generation command requests whole
frames and does not negotiate a chunk link.

## Hardware-free tests

```sh
export BLOOD="$PWD/target/tenx/blood/blood" BLOOD_TOOLCHAIN=local BLOOD_JOBS=1
bash blood/h3rdma/test-host.sh
make -C blood test
```

The script builds isolated copies in `target/tenx/rdma-work`. One exercises
the unavailable backend. The other substitutes fixture verbs symbols with
two paths and copies between registered buffers in the same process. Tests
cover path ordering, partial registration cleanup, wire bytes, keys, offsets,
page splitting, ownership, range checks and transfer failure. They do not
exercise libibverbs, network communication, DMA or real completion timing.

The make target also builds an isolated copy with simulated registered
buffers. Two or three concurrent ranks exchange uneven token and head
ranges over real loopback sockets and the memory fixture. This covers
symmetric, asymmetric and mixed offers, bad regions, connection failures,
partial registration and failed writes. A separate leader exercises probes,
resizing, inline fallback, early disconnects and the release handshake.
Two machines with RDMA hardware
are still needed to verify actual DMA and measure throughput.

## Building the shared library separately

macOS builds the unavailable backend directly. On 64-bit little-endian Linux
with libibverbs headers and library, a standalone consumer of `h3rdma` can
also build a shared library.

```sh
bash blood/h3rdma/build-linux.sh --verbs
lib="$PWD/target/tenx/rdma-work/lib"
export LIBRARY_PATH="$lib:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="$lib:${LD_LIBRARY_PATH:-}"
```

Use `--unavailable` in place of `--verbs` for a Linux build without libibverbs.
Both variants write the same library path. Rebuild after changing the bridge
or `crates/mmh3-rdma/src/rdma.c`. The verbs build includes that file directly.
The fixture is only enabled by the test script.

## Using the host

Provide `h3rdma.Native` and use the typed functions in `src/rdma.blood`.
The raw service assumes trusted pointers, lengths and indices. Each worker rank owns its links and registered regions. Keep access to a
rank exclusive even when the service is shared by several tasks. Use a
separate link for each peer and reuse regions on the same device.

1. `devices()` returns sorted device names as byte vectors. Use
   `open([], DEFAULT_GLOBAL_ID)` for up to four active paths or pass a single
   name without a trailing NUL. The default GID index is 3. With no usable
   ports, `open` fails with `Error.Unavailable`. Keep the socket transport
   available for this case.
2. Create a link with `link(d)`. Exchange `addresses(l)` over the control
   socket and call `connect(mut l, peers)` on both ends. Each h3wire address
   is exactly 26 bytes, with little-endian queue pair, sequence and local ID
   followed by the 16 global ID bytes. Peer path counts must match.
3. `register(d, size)` owns a zeroed, stable native allocation. Use `put` and
   `get` to copy byte slices. Share `address(r)`, `bytes(r)` and
   `remote_keys(r)` with trusted peers only. The address and keys match
   h3wire's u64 and Vec<u32> fields.
4. Use `write_out` or `read_into` with a local offset and the exact remote
   start address. `read_from` uses local offset zero. The last path carries
   the remainder after splitting on 4 KiB boundaries. The caller checks
   remote capacity and coordinates access over the socket. Non-positive
   timeouts disable the native deadline. Values above 2,147,483 ms would
   overflow the native microsecond conversion and are rejected.
5. Schedule `defer close(move d)`, `defer unlink(move l)` and
   `defer unregister(move r)` immediately after each acquisition. Stop peer
   access before unregistering. Links and regions retain their device.
   After a native connect or transfer failure the bridge destroys the queue
   pairs. Release the failed link and negotiate a new one before reuse.

The `h3` worker manages negotiation, synchronisation and socket fallback.
The `h3rdma` package owns the device, link and registration interfaces.

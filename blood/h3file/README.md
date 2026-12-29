# h3file

Blood 0.0.25 library. Call `h3file.parse(json, base, size)?` with UTF-8 header text, absolute data start and total file size in bytes. It returns an owned `Index` and fails with `std.Malformed { at }`. Alternatively `h3file.open(path)?` needs `std.sys.Fs` and can also fail with `std.sys.IoError`. It reads the length prefix and at most 100,000,000 header bytes.

`index.lookup(name)` returns `Option<Tensor>` using a hash index. Each tensor has `name: str`, `dtype: str`, `shape: Vec<u64>`, `offset: u64` (absolute) and `length: u64` (bytes). Iterate `index.tensors` in stable data order. `index.metadata: Vec<(str, str)>` preserves document order. Duplicate handling follows mmh3. Lookup selects the last tensor in data order, tensor fields use their first occurrence and the last metadata object wins, retaining repeated pairs.

`write_f32(path, tensors, metadata)?` takes `Vec<F32Tensor>` (name, shape, values as `Vec<f32>`) and `Vec<(str, str)>`. It needs the same service and failures as open.

`check_int8_convrot(json: str)` validates decoded ComfyUI quantisation metadata and fails with `std.Malformed` for unsupported settings.

Run `blood check`, `blood lint` and `blood test` from this directory. The parser uses Blood's strict JSON pull reader, whose container depth limit is 128. Rust allows 512. The file reader and writer cap header length to bound I/O. The direct parser trusts the caller to supply the header slice and its absolute base.

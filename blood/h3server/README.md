# Blood generation server

Blood package with no external dependencies. Two entry points serve the same HTTP API:

- `h3server.run_resident(args)?` calls the caller's `Generate` layer and starts no processes.
- `h3server.run(args, executable)?` starts a trusted executable for each job.

Both take the options after `server`. The standalone package wraps `run` and takes the
executable as its first argument. Run these commands from the `blood/` workspace
with the [workspace compiler](../README.md#build-and-run) on your PATH.

```sh
BLOOD_JOBS=1 blood check h3server
BLOOD_JOBS=1 blood lint h3server
BLOOD_JOBS=1 blood test h3server --timeout 240
BLOOD_JOBS=1 blood build h3server.standalone.main -o /tmp/h3server
/tmp/h3server /absolute/path/to/blood-mmh3 --models /absolute/path/to/models
```

The [server API](../../docs/server.md) applies to both image and video jobs. One worker
runs queued jobs in order. A job succeeds when the generator reports no error and leaves a
non-empty regular file at the output path. Only the server supplies output paths, machine
options and the final ffmpeg arguments. The generator is responsible for generation-specific
numeric, model and media validation.

## Resident generator

```blood
pub service Generate {
    fn render(args: [str]) -> Option<str>
    fn unload()
}
```

`args[0]` is `image` or `generate` and the rest are its options, including `--out`. `render`
returns `.None` on success. `.Some(message)` fails that job and HTTP clients see the message
unchanged, so leave out paths and secrets. The worker then continues with the next job.

`run_resident` runs the worker on the calling thread and the HTTP handlers on other tasks.
Calls to `Generate` never overlap or change thread, so the service need not be `shareable`.
A layer keeps its state in a `Shared<Mutex<T>>`, which can hold `linear` values:

```blood
layer Resident(root: str): h3server.Generate needs { h3server.Status, std.sys.Fs, h3gpu.Gpu, h3gpu.Disk } {
    let state: std.sync.Shared<std.sync.Mutex<Option<Loaded>>> = std.sync.Shared.new_mutex<Option<Loaded>>(.None)
    defer close(move state)
    fn render(args: [str]) -> Option<str> {
        std.sync.Shared.with_mutex(state, { mut held => attempt(mut held, root, args) })
    }
    fn unload() {
        std.sync.Shared.with_mutex(state, { mut held => drop_loaded(std.mem.replace(mut held, .None)) })
    }
}

fn serve(args: [str], root: str) needs { std.sys.Env, std.sys.Net, std.sys.Fs, std.sys.Clock, std.sys.Stdio, std.tasks.Tasks, h3gpu.Gpu, h3gpu.Disk }
    fails { h3server.Error, std.sys.IoError } {
    provide { h3server.Status.Live, Resident(root) } { h3server.run_resident(args)? }
}
```

`close` calls `Shared.release_mutex_with` to consume the state. A helper that provides a layer
over an FFI service needs an `ffi` entry in its `package.blood`.

Blood 0.0.26 refuses some layers with `unsupported construct: unsigned_dep` when they call
`Status` and a `let` builds a struct with a shorthand `.None` field. Write `Option<T>.None` or
build the state in a function.

`--idle-unload SECONDS` takes a whole number, which may contain underscores. Zero, the default,
keeps the models. The timer covers only the wait for another job. `unload` runs once when it
expires, and not again until another `render`. It also runs when the server returns after a
`render` with no later `unload`. A trap or a signal that ends the process skips it.

## Progress and status

```blood
pub shareable service Status default Status.Silent {
    fn progress(value: Option<Progress>)
    fn models(loaded: Option<Vec<Model>>)
    fn memory(value: Option<Memory>)
    fn report() -> Report
}
```

Generation code calls `Status` from the thread that owns the GPU. `Status.Live` keeps the latest
values behind a mutex and the HTTP handlers read them, so no handler touches the GPU. Provide it
around both the `Generate` layer and `run_resident`, as above. `Status.Silent` discards every
value. A `main` with `needs { h3server.Status }` gets it by default, for generation without a server.

```blood
h3server.Status.memory(.Some(h3server.Memory { free, total }))
h3server.Status.progress(.Some(h3server.Progress { step: i + 1, steps }))
h3server.Status.models(.Some([.TextEncoder, .Dit]))
```

- Call `memory` when a job starts, and again when loading or releasing models changes it. Sum the
  devices in use. Clients see the last reading, not a live one. The server clears it before
  `unload`, so report it again there.
- Call `progress` after each completed step. The server clears it before each job, and only the
  running job shows it.
- Call `models` before `render` returns, also on failure, with every model still loaded. The server
  clears it before `render` and `unload`. Clients see null while a job runs. Between jobs they see
  the reported list, or null if nothing was reported after a `render`. Before the first job and
  after `unload` an unreported list is empty.

`Model` has the names the Rust server uses: `text_encoder`, `video_vae`, `image_vae`, `audio_vae`,
`dwd`, `latent_upscaler` and `dit`.

## Local operation

The default is 127.0.0.1:8833. Only a port on 127.0.0.1 is accepted. Send a Host header
for 127.0.0.1 or localhost with that port. Requests with Origin are refused.
Set MMH3_SERVER_TOKEN to a non-empty value to require an Authorization header
with the Bearer scheme. Other requests get 401 with WWW-Authenticate. The worker option
--token does not authenticate HTTP clients. With no bearer token any local process can
submit and delete jobs. Use trusted private jobs and model directories and trusted clients.
Processes started by `run` inherit the environment.
There is no TLS, disk quota, job expiry or limit on the number of queued jobs.
New job directories have mode 0700. Restarting loses the index and leaves files on disk.

## Differences from the in-process server

- The bearer token, the Host and Origin checks and the loopback-only address are additions.
- With `run`, step counts and memory are always null, models are null while a job runs and empty
  otherwise, and `--idle-unload` has no effect.
- IDs are decimal. I/O errors are reported without their details.
- Three HTTP handlers each serve one request per connection. Up to two can stream events.
  A further subscription returns HTTP 503 so clients can still check or cancel jobs.
  Each request ends after five minutes. Use polling for many clients.
- Send Content-Length and ordinary multipart/form-data with simple field names and
  filenames. No chunked requests, repeated headers, escaped parameter syntax or
  semicolons in filenames. Headers are limited to 16 KiB, part headers to 8 KiB,
  text fields to 1 MiB and the whole request to 64 MiB. Uploads are buffered in memory.
  Downloads use a 64 KiB buffer. The OS can impose a smaller limit on child arguments.
- Supply exactly one prompt source. Both endpoints accept `prompt` or an uploaded
  `prompt-file`. Video also accepts a saved `context` file. The server refuses text values
  starting with two hyphens and unsafe filenames. Uploaded filenames receive unique
  prefixes. The Veda predictor must be a basename in the models directory. Other model
  fields use their documented subdirectories.
- With `run`, generator errors are summarised without exposing its stderr over HTTP.
  A successful HTTP submission only confirms that the job was queued.

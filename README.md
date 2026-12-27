# blood-cuda

Launch PTX from Blood 0.0.25 on Linux x86-64. The library opens
`libcuda.so.1` at runtime through Blood's indirect FFI. You can build and
test on a CPU-only machine. Running kernels requires the NVIDIA driver.

## Quickstart

Install [Blood 0.0.25](https://github.com/anomalyco/blood/releases/tag/v0.0.25)
and Clang 16 or newer. From the repository root run

```sh
blood check
blood lint
blood test
blood build parity.main -o parity
sh tests/cpu.sh
```

The CPU script builds a temporary C test driver, checks both launch paths
and injects a synchronization failure to exercise cleanup. It needs `cc`.

Run **`./parity`** directly on an NVIDIA GPU with compute capability 7.5+
and a driver supporting PTX 7.0. The [example](examples/parity/main.blood)
doubles four floats using a packed pointer argument, negates them through
a 56-byte module global and compares the result with the CPU. Exit codes
are 0 for a match, 77 for a missing driver library and 1 for failure.

For a full transformer workload, see the [Qwen3-0.6B benchmark](tests/qwen/README.md)
with cached decoding and a Transformers reference.

## Use in your app

The package lives in [pkg/cuda](pkg/cuda). Allow FFI on the dependency
and provide `cuda.Driver` inside `std.Unsafe`, as in the
[example manifest](examples/parity/package.blood) and entry point.

```blood
let ctx = cuda.open(0)?
defer { let _ = cuda.close(move ctx) }
let buffer = cuda.allocate(mut ctx, 16)?
cuda.upload_f32(ctx, buffer, 0, [1.0, 2.0, 3.0, 4.0])?
```

- Keep the context current on its creating thread. Close nested contexts
  in reverse order. Closing consumes the context, releases its modules
  and buffers and returns the CUDA destroy status.
- Sizes and offsets are bytes. Transfers check the entire slice.
  `cuda.free` releases a buffer early and invalidates its handles.
  Use `cuda.slice(buffer, offset, bytes)` for nested views. Only the root
  can be freed. `cuda.copy(ctx, dst, src)` copies a non-overlapping source,
  `cuda.zero(ctx, dst)` clears a view and `cuda.memory(ctx)` reports free and total bytes.
- Load trusted, NUL-terminated PTX. Pack arguments with their PTX alignment
  and padding. Raw device addresses from `cuda.address` are valid only for
  live allocations. Keep them live until `cuda.sync` completes.
- `cuda.dispatch` packs `.Device(buffer)`, `.U64`, `.U32` and `.F32` in PTX
  parameter order with natural alignment. Match the entry signature exactly.
  Create reusable context-owned markers with `cuda.event`, call `cuda.record`
  before and after the work, then use `cuda.elapsed_ms` to wait and time it.
- `cuda.launch` and `cuda.dispatch` use the default stream. Driver failures carry the CUDA status
  in `cuda.Error.Cuda`. A missing library yields `cuda.Error.NoDriver`.

## Overlap copies and compute

Create a nonblocking stream with `cuda.stream(ctx)`. Allocate reusable pinned
staging memory with `cuda.pin(mut ctx, queue, bytes)`. Fill it with
`cuda.stage`, then queue `cuda.upload_async`, `cuda.dispatch_on` and
`cuda.download_async`. Each pinned buffer uses its original stream.
`cuda.stage`, `cuda.read_staged` and `cuda.unpin` wait for that stream before
touching host memory. Host slices must match the staging size exactly.

Use `cuda.record_on` and `cuda.wait_on` for cross-stream dependencies.
Call `cuda.finish(ctx, queue)` before reusing or freeing device memory.
Closing the context releases outstanding streams, events and pinned memory.
See the [two-stream GPU test](tests/gpu/main.blood).

## incantation.ptx

Use [Projection.new](https://github.com/thevilledev/blood-incantation/tree/main/pkg/ptx)
to plan the dimensions. Allocate four bytes per element using the plan's
lengths. Upload the input and `plan.pack(weights)?` to buffers `x` and
`weights`. With an output buffer `dest`, submit the bias-free projection as follows.

```blood
let code = incantation.ptx.projection_ptx()
let module = cuda.load(ctx, code.view_of())?
let entry = cuda.kernel(ctx, module, c"project")?
let words = plan.params(cuda.address(ctx, x)?, cuda.address(ctx, weights)?, 0, cuda.address(ctx, dest)?)
cuda.write_global(ctx, module, c"params", words)?
let shape = cuda.Launch { grid_x: plan.grid_x, grid_y: plan.grid_y, block_x: plan.threads }
cuda.launch(ctx, entry, shape, [])?
cuda.sync(ctx)?
```

Replace the zero with a bias buffer address for biased projections.
`write_global` checks the full symbol size against the seven u64 words.
The caller owns shape and address validity. Synchronize before reusing
the module's shared `params` storage.

To check the generated kernel on a GPU, point the optional test at a local
checkout of blood-incantation containing `pkg/ptx`.

```sh
sh tests/gpu.sh ../blood-incantation
```

This builds a temporary workspace, checks byte offsets and context ownership,
then compares every output against a CPU dot product for 1, 32 and 33 rows,
with and without bias.

## Related libraries

| Project | Focus | Difference here |
| --- | --- | --- |
| [atbender/blood-kernels](https://github.com/atbender/blood-kernels/blob/main/cuda/package.blood) | Links CUDA on Linux, generates PTX and [checks typed arguments](https://github.com/atbender/blood-kernels/blob/main/cuda/launch.blood) using driver parameter metadata. | Runtime loading, caller-packed argument bytes and whole u64 module globals. |
| [Blood gpu](https://github.com/anomalyco/blood/tree/dev/pkg/gpu) | Portable GPU host primitives, resource tracking and a simulated backend. | Direct NVIDIA driver execution with a private context. |
| [BML bml.gpu](https://github.com/mozayed007/BML/tree/main/packages/gpu) | CPU-default ML backend with optional CUDA through a runtime-loaded C shim. | Direct Blood FFI for user-supplied PTX. The application chooses fallback behavior. |

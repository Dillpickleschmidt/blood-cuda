# Add CUDA to a Blood app

Copy [pkg/cuda](../pkg/cuda) into your workspace at `pkg/cuda` and add
`"pkg/cuda"` to the `members` list in your workspace manifest.
See the [parity workspace](../workspace.blood) for the layout.

In your app's [package manifest](../examples/parity/package.blood), merge
these fields into `Package`. The dependency needs permission to use FFI.

```blood
ffi: Ffi {}
deps: [Dep { name: "cuda", caps: [], allow_ffi: true }]
```

## Open device 0

This entry point uploads four floats and releases the context on return,
including when an operation fails. Replace `myapp` with your app's namespace.

```blood
namespace myapp

pub fn main() fails { cuda.Error } {
    provide { std.Unsafe } {
        provide { cuda.Driver } {
            let ctx = cuda.open(0)?
            defer { let _ = cuda.close(move ctx) }
            let buffer = cuda.allocate(mut ctx, 16)?
            cuda.upload_f32(ctx, buffer, 0, [1.0, 2.0, 3.0, 4.0])?
        }
    }
}
```

Keep the context current on the thread that opened it. Close nested contexts
in reverse order. `cuda.close` consumes the context, releases its resources
and returns the CUDA destroy status. The example discards that status.

## Work with buffers

Raw buffer sizes and offsets are in **bytes**, including offsets for `upload_f32` and
`download_f32`. Transfers check that the entire slice fits. For example,
`cuda.slice(buffer, 4, 8)?` selects the middle two floats in the buffer above.

- Use `cuda.slice` again to narrow a view. Only the root allocation can be
  freed. `cuda.free(mut ctx, buffer)?` invalidates all its views.
- `cuda.copy(ctx, dst, src)?` copies a non-overlapping source.
  `cuda.zero(ctx, dst)?` clears the destination view.
- `cuda.memory(ctx)?` reports `available` and `total` device bytes.

## Typed views and scoped resources

Use `cuda.allocate_typed<T>` or `cuda.device_view<T>` to count elements in
`len()` and `slice(start, count)`. Call `data.raw()` for kernel arguments,
asynchronous copies, or `cuda.free`. Free only the root allocation.
[Typed FFTs](../tests/interop/scopes.blood) use two scalars per complex value.

The helpers wait on return, early exit, or failure. For the three helpers below, a callback error takes
precedence over a cleanup error.

- `cuda.with_context` waits for all context work before closing.
- `cuda.with_stream` waits for its stream and destroys it. Copied handles expire.
- Use `cuda.with_pinned` for host buffers on a scoped stream. It waits for
  that stream before freeing the buffer.

## Load PTX and choose an argument format

Pass trusted PTX bytes with a single trailing NUL to `cuda.load`.
Look up the entry by name with `cuda.kernel`. The
[parity example](../examples/parity/main.blood) includes the PTX source,
both launches and the download.

| Kernel interface  | How to pass arguments                                                                                                                |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| Typed parameters  | `cuda.dispatch` packs `.Device(buffer)`, `.U64`, `.U32` and `.F32` in order with natural alignment. Match the PTX signature exactly. |
| Packed parameters | Pass bytes to `cuda.launch` with the alignment and padding required by the entry.                                                    |
| Module global     | Write the entire symbol with `cuda.write_global` before launching. See the [projection example](projections.md).                     |

Both `cuda.launch` and `cuda.dispatch` use the default stream.
Keep allocations alive until `cuda.sync(ctx)?` completes. Raw addresses from
`cuda.address` become invalid when the allocation is freed. For work on
other streams, see [stream ordering](streams.md).

## Launch a kernel in Blood

For the [parity example](../examples/parity/main.blood)'s `double_values` entry, you can replace the manual argument
packing and first `cuda.launch` call with a typed dispatch. Each thread handles
one float, so the block must match the four-element buffer.

```blood
let shape = cuda.Launch { grid_x: 1, block_x: 4 }
cuda.dispatch(ctx, twice, shape, [.Device(buffer)])?
```

Keep `ptr` for the second kernel's `cuda.write_global` call and synchronize
before reading the result.

### Check a kernel layout

Bind the parameter types once before a loop. For the same `double_values`
entry, use the bound kernel for each launch.

```blood
let checked = cuda.bind(ctx, twice, [.Device])?
checked.dispatch(ctx, shape, [.Device(buffer)])?
```

`cuda.bind` checks the parameter count, offsets and sizes against the driver.
CUDA cannot distinguish `U32` from `F32` or `Device` from `U64`. Use the
types in the kernel declaration. Each call to `checked.dispatch` or
`checked.dispatch_on` checks the arguments against your declaration without
another layout query. A mismatch returns `BadLaunch`.

If the driver lacks `cuFuncGetParamCount` or `cuFuncGetParamInfo`, binding
returns `MissingSymbol`. You can still use `cuda.dispatch` and
`cuda.dispatch_on` without layout checks, or pass raw bytes to `cuda.launch`.

Run `blood run layout.main` on a GPU with both driver functions to
[test the layout checks](../tests/layout/main.blood).

## Handle errors

Catch `cuda.Error.NoDriver` if your app can fall back to the CPU when
the library is missing. `cuda.Error.Cuda(status)` carries the numeric
driver status. A synchronization call can report a failure from earlier
work. See the [parity entry point](../examples/parity/main.blood) for
an example that maps errors to process exit codes.

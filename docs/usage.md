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

Use `cuda.device_count()` and `cuda.device_info(ordinal)` to check the
[available devices and launch limits](../pkg/cuda/device.blood) before you open a context.
Use `cuda.device_uuid(ordinal)?` for the 16-byte device or MIG instance UUID.
Match devices by UUID across APIs because device order can differ.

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
`len()` and `slice(start, count)`. Use `upload` and `download` for `u8` slices.
For `f32`, `f64`, `i32`, `u32`, and `u64`, add the type suffix to each method name.
For example, use `labels.download_u32(ctx, mut values)?` to read a `DeviceView<u32>`.
Call `data.raw()` for kernel arguments,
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

### Compile CUDA C++ with NVRTC

Add [pkg/nvrtc](../pkg/nvrtc) to the workspace and give it the same FFI permission as `cuda`.
Add the CUDA Toolkit's `lib64` directory to `LIBRARY_PATH` and `LD_LIBRARY_PATH`.
Provide `nvrtc.Library` with `cuda.Driver`.

```blood
let source = """
    extern "C" __global__ void double_values(float *out) {
        out[threadIdx.x] *= 2.0f;
    }
    """
let compiled = nvrtc.compile(source, "double.cu")?
let module = cuda.load(ctx, compiled.ptx())?
let twice = cuda.kernel(ctx, module, c"double_values")?
```

The [NVRTC test](../tests/nvrtc/main.blood) selects the GPU architecture and supplies a header in memory.
Read warnings from `compiled.log`. On failure, `nvrtc.Error.Compile` includes the status and compiler log.

### Compile a CUBIN

`nvrtc.supported_archs()` returns the target codes that the compiler accepts
in ascending order. It does not inspect the installed GPUs. To build for the
device 0 context above, check its compute capability and pass a real `sm_` target.
Provide `std.Unsafe` to load a trusted CUBIN.

```blood
let capability = cuda.device_info(0)?.compute_capability
let arch = (capability.major * 10 + capability.minor).to_i32()
let supported = nvrtc.supported_archs()?
if supported.contains(arch) {
    let image = nvrtc.compile_cubin(source, "double.cu", ["-arch=sm_$arch"])?
    let module = cuda.load_cubin(ctx, image.bytes)?
    let twice = cuda.kernel(ctx, module, c"double_values")?
}
```

Reuse the loaded kernel for later launches. `compile_cubin` accepts the same
headers and options as `compile`. Read warnings from `image.log`.
A virtual `compute_` target or `-dlto` produces no CUBIN. In that case
`nvrtc.Error.InvalidCubin` carries the compiler log.

### Link device code

Add [pkg/nvjitlink](../pkg/nvjitlink) and provide `nvjitlink.Library`.
Use the same CUDA major version for all LTO IR inputs. Use a [linker](https://docs.nvidia.com/cuda/nvjitlink/index.html)
at least as new as the compilers. Select the target device before compilation.

```blood
let target = cuda.device_info(0)?.compute_capability
let options = ["-arch=compute_${target.major}${target.minor}"]
let caller = nvrtc.compile_lto(source, "caller.cu", options)?
let function = nvrtc.compile_lto(device_source, "device.cu", options)?
let inputs = [
    nvjitlink.Input { name: "caller", ir: caller.ir },
    nvjitlink.Input { name: "device", ir: function.ir }
]
let image = nvjitlink.link(target, inputs)?
let module = image.load(ctx)?
```

`compile_lto` adds `-dlto`. The linker borrows the inputs and returns an owned CUBIN.
Pass `.Ptx` as the third argument to get PTX. Read `image.log` for messages.

To link a device library, add its complete version 1 fatbin to a program.
The linker checks the fatbin header and payload length. Use only trusted code.

```blood
let libraries = [nvjitlink.Fatbin { name: "device.fatbin", data: bytes }]
let program = nvjitlink.Program { ir: inputs, libraries }
let linked = program.link(target)?
```

`nvjitlink.link` and `Program.link` reject options with the prefixes `-arch`, `-lto`, `-ptx`, or `-r`,
as well as `-Xptxas=-c` and `-Xptxas=--compile-only`.
For example, nvJitLink 13.5 treats `-rdc=false` as a request for relocatable output.
On failure, `nvjitlink.Error.Link` contains the status and the available error log.
The linker can leave external calls in PTX. The driver rejects unresolved calls when it loads the image.

`Image.load` and `cuda.load_cubin` require `std.Unsafe`. Load only trusted images.
For a saved CUBIN, call `cuda.load_cubin(ctx, bytes)`.
It checks the CUDA ELF header, and the driver takes no length. Supply the complete file.
See the [link test](../tests/nvjitlink/main.blood), the [cuFFTDx guide](cufftdx.md), and the [device math example](mathdx.md).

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

Bound and unbound dispatch use the stack for up to 256 bytes of arguments,
including padding. Larger argument blocks use the Blood heap.

Use `cuda.max_active_blocks_per_multiprocessor(ctx, entry, block_size, dynamic_shared_bytes)`
to check how many blocks can run together on one multiprocessor.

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
driver status. `cuda.describe_status(status)` gives the driver message when available.
A synchronization call can report a failure from earlier
work. See the [parity entry point](../examples/parity/main.blood) for
an example that maps errors to process exit codes.

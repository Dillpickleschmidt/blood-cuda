# Use native code, cuFFT, cuBLAS, and cuSOLVER

Start with [the CUDA package](usage.md). Keep the same context current on the calling thread.
Use `cuda.on(ctx, queue)` to pass the context and stream together.

- [Load a fatbin](#load-a-cuda-c-kernel) or [submit work to a native library](#submit-native-work).
- For pinned memory, [borrow a slice](#borrow-pinned-bytes), [write through a pointer](#fill-pinned-memory-from-native-code), or [register your own allocation](#register-existing-host-memory).
- For math operations, [add the required package](#add-a-math-package).

## Load a CUDA C++ kernel

Compile a kernel for the local GPU. Use `extern "C"` for a stable entry name.

```sh
nvcc --fatbin -arch=native tests/interop/increment.cu -o increment.fatbin
```

Read the binary file without a trailing NUL. The example needs
`std.sys.Fs` and a device buffer with one initialized unsigned 32-bit word.

```blood
let code = std.sys.Fs.read("increment.fatbin")?
let module = cuda.load_fatbin(ctx, code)?
let entry = cuda.kernel(ctx, module, c"increment")?
let shape = cuda.Launch { grid_x: 1, block_x: 1 }
cuda.dispatch_on(cuda.on(ctx, queue), entry, shape, [.Device(data), .U32(2)])?
cuda.finish(ctx, queue)?
```

Use only trusted images. The loader checks the version 1 fatbin header
and the length of its payload. It returns `BadFatbin` if either is invalid.
The driver reads the contents without a separate length argument.
For NUL-terminated PTX, use `cuda.load`.

## Borrow pinned bytes

Use `cuda.write_pinned` and `cuda.read_pinned` to work directly on a
`cuda.Pinned` allocation. Each call waits for the buffer's stream and
calls one function synchronously. The writer gets `mut [u8]`. The reader
gets `[u8]`. Each function also receives one `u64` argument.
During a callback, access through the same handle or a copy returns
`InvalidBuffer`.

Use `@export` and `@c_symbol` with matching names and signatures.
Include both names in the package's `ffi.symbols`. The
[GPU test](../tests/pinned/main.blood) uses these declarations.

```blood
extern service Native {
    @c_symbol("pinned_write") fn writer() -> std.ffi.CFn<fn(mut [u8], u64) -> u64>
    @c_symbol("pinned_check") fn reader() -> std.ffi.CFn<fn([u8], u64) -> u64>
}
```

Provide `Native` and `cuda.Driver` inside `provide { std.Unsafe }`.
Only pass trusted callbacks. Blood checks the declared callback type.
It cannot verify the signature of a native symbol or prevent native code
from keeping an address. Finish all access before returning.

```blood
cuda.write_pinned(ctx, input, Native.writer(), seed)?
cuda.upload_async(ctx, gpu, input)?
cuda.download_async(ctx, output, gpu)?
let matched = cuda.read_pinned(ctx, output, Native.reader(), seed)?
```

The writer must return the allocation size in bytes. Any other count
clears the allocation and returns `Bounds`. A read returns the callback's
value unchanged. A result of zero does not clear the data. A null
callback returns `BadCallback`. The callbacks cannot propagate Blood
failures across the C ABI. Handle errors inside the callback.

## Read pinned memory in Blood

Use `cuda.inspect_pinned` for a synchronous Blood callback. It waits for the
stream and lends the host address and byte count. Read within that range.
Keep the data unchanged and discard the address before the callback returns.
The callback can return an owned value or fail. Both paths restore access.

```blood
let first = cuda.inspect_pinned(ctx, host) { ptr, bytes =>
    if bytes < 8 { fail cuda.Error.Bounds }
    std.ffi.Ptr.from_raw<u64>(ptr).read()
}?
```

Use a buffer aligned for the type you read. Provide `std.Unsafe` and `cuda.Driver`.

## Fill pinned memory from native code

Use `cuda.fill_pinned` to let a native function write directly into a
`cuda.Pinned` allocation. The [file read test](../tests/interop/main.blood)
uses the Linux `read` function.

```blood
cuda.fill_pinned(ctx, host) { ptr, bytes => read_value(fd, ptr, bytes)? }?
cuda.upload_async(ctx, data, host)?
```

The call waits for the host buffer's stream before it gives the writer
the address and capacity. The writer has exclusive access to the buffer.
Finish all writes before returning. Return the
number of bytes written. A count other than the capacity causes `Bounds`.
On a writer error or a count mismatch, the library clears the allocation.
You can reuse it for the next fill.

## Register existing host memory

Use `cuda.with_registered` for transfers to or from an existing writable
host allocation. Supply its base as a `std.ffi.MutPtr<u8>` and its size
in bytes. This requires `std.Unsafe` and `cuda.Driver`. The caller owns
the allocation. CUDA support depends on the device and the mapping.

```blood
cuda.with_registered(cuda.on(ctx, queue), base, bytes) { host =>
    try host.upload(gpu)
}?
```

The callback returns `Result<(), cuda.Error>`. Use `try { ... }` to group
several calls. Each `host.upload(gpu)` or `host.download(gpu)` queues a
copy of the entire host range on the selected stream. The scope waits
for the stream and unregisters the range, including on callback failure.
A cleanup error takes priority over the callback result.

Keep the range mapped, at a stable address and under exclusive control.
Prevent other threads and processes from reading, writing, resizing or
unmapping it during the call. Registration cannot enforce exclusivity,
so this interface exposes no host slice. Do not register an allocation
that is already pinned. Do not change the current CUDA context.

Only release the range after successful cleanup. If synchronization or
unregistration fails, `RegistrationPending(code)` gives the driver error.
Keep the memory reserved and inaccessible until CUDA has released it.
A Blood trap skips cleanup. The [shared memory test](../tests/pinned/run.sh)
uses a Linux `memfd` and an idle parent process.

## Submit native work

Use `cuda.with_native_stream` to queue one or more native operations.
For example, `Native.set` in the file read test calls `cuMemsetD32Async`.

```blood
cuda.with_native_stream(ctx, queue) { stream =>
    let ptr = stream.device(data, 8)?
    if Native.set(ptr, 42, 2, stream.raw()) != 0 { fail .Mismatch }
}?
```

Use `stream.device_ordinal()` to read the device number without a driver query.
Call `stream.info()?` before a batch to read the device properties and the `cuStreamGetFlags` bitmask.
If a callback can switch contexts, call `stream.check_current()?` before each native call.
Both methods fail with `cuda.Error.WrongContext` if the stream's context is not current on this thread.

The callback can return a result, such as the [CUB scratch size](cub.md#run-a-batch).
It cannot return a plan that borrows the stream.
The scope borrows the context. This prevents `free` and `close` during
the call. `stream.device` checks the allocation and the requested byte
count. The scope waits for the stream on success and on ordinary failure.
Group calls in one scope to avoid waits between them. To read a result
inside the scope, use `stream.download(buffer, offset, mut dst)?`. It waits
for the stream before it copies bytes to the host.

The native interfaces require `std.Unsafe` and `cuda.Driver`. Never
retain a raw address or stream handle. Stay within the checked range.
Use only the supplied stream. Order work on other streams with
[events](streams.md). The library cannot enforce these rules in native code.
A Blood trap skips deferred cleanup.

## Build a native adapter

For [CUB](cub.md), set `CUDA_HOME` to the CUDA Toolkit directory and run the following commands from the repository root.
The default target is the local GPU. To build for a different GPU, set `CUDA_ARCH` to its `nvcc` target, such as `sm_90`.

```sh
sh tools/build-native.sh cub build
export LIBRARY_PATH="$PWD/build:$CUDA_HOME/lib64${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
blood build test_cub.main --release -o build/test_cub
./build/test_cub
```

Build each adapter once for the Toolkit and target you use. Only packages that import the binding link the adapter.
See [NVTX](nvtx.md) for the header-only tracing library.

## Add a math package

Add `pkg/cuda` and the package you need to your workspace. Grant both dependencies FFI access.
Inside `provide { std.Unsafe }`, provide `cuda.Driver` and the service in the table.

| Operation                                                                         | Package                         | Service            | Example manifest                          |
| --------------------------------------------------------------------------------- | ------------------------------- | ------------------ | ----------------------------------------- |
| [Fourier transforms](#run-cufft)                                                  | [pkg/cufft](../pkg/cufft)       | `cufft.Library`    | [cuFFT](../tests/interop/package.blood)   |
| [Matrix and vector operations](#run-cublas-operations)                            | [pkg/cublas](../pkg/cublas)     | `cublas.Library`   | [cuBLAS](../tests/blas/package.blood)     |
| [Dense factorizations and solves](#factor-and-solve-dense-matrices-with-cusolver) | [pkg/cusolver](../pkg/cusolver) | `cusolver.Library` | [cuSOLVER](../tests/solver/package.blood) |

Each package links its own NVIDIA library. See [library paths and tests](#run-the-gpu-tests).

## Run cuFFT

Use matching versions of cuFFT, nvJitLink, NVRTC, and nvcc.

```blood
let spec = cufft.Spec { shape: .D1(8), batch: 2, input: .Interleaved, output: .Interleaved }
cufft.with_plan(cuda.on(ctx, queue), spec, []) { plan =>
    cufft.forward(plan, points)?
}?
```

Set `shape` to `.D1(n)`, `.D2(rows, columns)`, or `.D3(depth, rows, columns)`.
The last axis changes fastest. Each batch is contiguous by default.
For interleaved batches, adjacent samples belong to different transforms.
For padding or other strides, use `.Strided(cufft.Strides { stride, distance, embed })`.
Strides and batch distances count elements on that side of the transform.
Write batches must be disjoint. The overlap check includes gaps in embedded rows.

Use `cufft.extents(spec)?` or `plan.extents()` to size each buffer.
Each side can span up to 2,147,483,647 elements. Use `cuda.Buffer` or a
`cuda.DeviceView` of the matching scalar type. Store real and imaginary
components in that order. Align all pointers, including real data and
workspace, to 8 bytes for `.Single` (`f32`, default) or 16 for `.Double` (`f64`).

| Transform            | In place                                   | Separate buffers             |
| -------------------- | ------------------------------------------ | ---------------------------- |
| `.Complex` (default) | `forward`, `inverse` with matching layouts | `forward_out`, `inverse_out` |
| `.RealToComplex`     | —                                          | `real_to_complex`            |
| `.ComplexToReal`     | —                                          | `complex_to_real`            |

For a real transform, the complex side has `n / 2 + 1` elements along
the last axis of length `n`. Supply a Hermitian spectrum for the inverse.
**cuFFT can overwrite this spectrum.** Refill it before reuse or graph replay.
After a forward and inverse transform, divide by the product of the logical dimensions.

The scope waits for the stream before it destroys the plan.
To [reuse a plan](../tests/interop/reuse.blood), pin the host buffers before
`with_plan` and repeat transfers and transforms inside its scope.

cuFFT allocates workspace by default. To supply your own, query the size with
`cufft.workspace_bytes(ctx, spec, callbacks)?` and set `workspace: .Some(work)`.
The query ignores `spec.workspace` and builds a temporary plan without allocating
workspace. Run it once per configuration, outside loops and graph capture.
If the result is zero, omit `workspace` or pass a live empty slice.
A short live buffer returns `cufft.Error.Workspace(bytes)`. A valid plan reports
`plan.work_bytes`. Keep the workspace separate from input, output, callback
data, and workspaces of concurrent plans.

For [JIT callbacks](../tests/interop/transforms.blood), compile with
`nvcc --fatbin -dc -dlto -arch=native`. Pass at most one `.Load` and one
`.Store` callback. Use the NVIDIA [LTO signatures](https://docs.nvidia.com/cuda/cufft/index.html)
with an unsigned 64-bit offset and the element type for that side of the plan.
Keep callback data valid through the scope. The plan cannot check its type or alignment.
Plans without callbacks request patient JIT. Allow extra time for the first plan.
`cufft.Error.Status` carries the native error code.

## View matrices and vectors

Use `cuda.real_matrix` or `cuda.complex_matrix` with a `DeviceView<f32>` or
`DeviceView<f64>`. Store columns in order. For complex elements, store the
real component first. Align the first address to the width of one element.

```blood
let shape = cuda.Shape { rows: 2, columns: 2, leading: 3 }
let a = cuda.real_matrix(ctx, data, shape)?
let first_row = cuda.real_vector(ctx, data, 2, 3)?
```

Both views borrow `data`. Use `a.scalars()` for typed transfers or cuFFT.
After the last stream finishes, free the original allocation. For example,
if `allocate_typed` returned `data`, call `cuda.free(mut ctx, data.raw())?`.
`cuda.free(mut ctx, a.raw())` returns `InvalidBuffer`.

- `leading` is the distance between columns. It defaults to `rows` and must be at least that large.
- `count` is the batch size. `stride` is the distance between matrices. Zero selects `leading * columns`. The matrices must occupy disjoint ranges.
- `real_vector` and `complex_vector` take an element count and a positive increment. The default increment is one.

All distances count elements, including complex pairs as one element.

## Run cuBLAS operations

Reuse one handle inside `with_blas`. The scope waits for the stream before
it destroys the handle. Order uploads before the first operation. Keep
outputs separate from inputs. Initialize the output when `beta` is nonzero.

```blood
cublas.with_blas(cuda.on(ctx, queue)) { blas =>
    blas.with_scale(2.5f32, -0.5f32).gemm(
        cublas.Operand { matrix: a }, cublas.Operand { matrix: b }, c)?
}?
```

`cublas.gemm` and `cublas.gemv` use `alpha = 1` and `beta = 0` by default.
For complex scaling, use `cuda.Complex` values with the same precision as
the elements. Only `gemm` accepts strided batches. All three counts must match.

- Use `.Transpose` or `.Adjoint` on an operand. The default is `.Normal`.
- `herk` updates one Hermitian triangle with real coefficients and rejects `.Transpose`. Complex `syrk` rejects `.Adjoint`.
- `trsm` solves a triangular system in place on the right-hand side. Supply a nonsingular factor.
- For [vectors](../tests/blas/vector.blood), use `axpy`, `scal`, or `scal_real`. The last accepts a real coefficient for a complex vector.
- `dot` and `nrm2` wait for host results. Keep them outside graph capture. Complex `dot` conjugates the first vector unless you pass `.Unconjugated`.

### Keep vector results on the GPU

Use `with_device_blas` for a handle in
[device pointer mode](https://docs.nvidia.com/cuda/cublas/index.html#scalar-parameters).
The operations queue work on the handle's stream. The scope waits for the stream
before destroying the handle. Create the handle before graph capture and finish
all replays inside the scope.

```blood
cublas.with_device_blas(cuda.on(ctx, queue)) { blas =>
    cublas.dot_into(blas, cublas.Dot { x, y }, product)?
    cublas.nrm2_into(blas, x, norm)?
}?
```

Give `x` and `y` the same length and type. For a complex dot product, the default
conjugates `x`. Use `cublas.Dot { x, y, mode: .Unconjugated }` to multiply directly.
Use separate one-element [vectors](#view-matrices-and-vectors) for the results.
`product` has the type of `x`. `norm` is real at the same precision.
Keep both outputs separate from the input ranges.

## Factor and solve dense matrices with cuSOLVER

Use one matrix per view and unit increments for vectors. Order uploads
before the first operation. Inputs, outputs, and workspace need separate
ranges on the same stream. Each operation waits for its device status.
Keep solver calls outside graph capture.

Query the workspace size in bytes. Reuse the largest size for sequential
operations. Align the workspace to the matrix element width. A short buffer
returns `cusolver.Error.Workspace(bytes)`. The size includes device status,
LU pivots, and any auxiliary storage. For a temporary workspace, use
`cuda.with_scratch` on devices with memory pools.

```blood
let bytes = 0u64
cusolver.with_solver(cuda.on(ctx, queue)) { solver =>
    bytes = cusolver.lu_workspace(solver, a)?
}?
cuda.with_scratch<u8>(mut ctx, queue, bytes) { target, work =>
    cusolver.with_solver(target) { solver =>
        cusolver.with_lu(solver, a, work.raw()) { factor =>
            cusolver.lu_solve(factor, rhs)?
        }?
    }?
}?
```

To [reuse a handle](../tests/solver/main.blood), put several operations in
one `with_solver` scope. Keep the factors and workspace intact across solves.

| Operation                                              | Storage and results                                                                                                                                                                      |
| ------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `with_cholesky`, `cholesky_solve`                      | Supply the lower triangle of a symmetric or Hermitian positive-definite matrix. The factor replaces that triangle. `NotPositiveDefinite(k)` identifies the failing minor.                |
| `with_lu`, `lu_solve`                                  | LU replaces the input. Use a square matrix for solves. Read `factor.pivots()` as one-based `i32` indices before workspace reuse. `Singular(k)` identifies a zero pivot.                  |
| `eigh`                                                 | Supply the lower triangle. Eigenvalues are real and ascending. `.Vectors` puts eigenvectors in the input. `.Values` can discard the input.                                               |
| `qr`, `form_q`                                         | QR stores R and the reflectors in the matrix. Reserve `min(rows, columns)` values for `tau`. Form Q in place when `rows >= columns >= tau.len()`.                                        |
| `svd`                                                  | Thin SVD overwrites an m-by-n input with m ≥ n. It returns n descending singular values, m-by-n U, and n-by-n V transpose (adjoint for complex input).                                   |
| [`least_squares`](../tests/solver/least_squares.blood) | Pass `LeastSquares { matrix, rhs, solution }` for a full-rank m-by-n matrix with m ≥ n. The solver can overwrite `matrix`. It preserves `rhs` and writes the n-row result to `solution`. |

## Run the GPU tests

The shared memory test uses Python with `os.memfd_create` on Linux.
Run it with Compute Sanitizer to check for leaks.

```sh
sh tests/pinned/run.sh compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1
```

Set `CUDA_HOME` to the toolkit directory or put `nvcc` on `PATH`.
For a separate build, add the toolkit's `lib64` directory to
`LIBRARY_PATH` and `LD_LIBRARY_PATH`. `tests/toolkit.sh` sets these paths.

```sh
sh tests/toolkit.sh interop
sh tests/toolkit.sh blas
sh tests/toolkit.sh solver
sh tests/toolkit.sh joint
sh tests/toolkit.sh rtc
sh tests/toolkit.sh jit
sh tests/toolkit.sh cub
sh tests/toolkit.sh npp
```

For [nvCOMP](nvcomp.md#verify), set `NVCOMP_ROOT` and run `sh tests/toolkit.sh nvcomp`.
The `jit` suite links and runs both CUBIN and PTX images. For [cuFFTDx](cufftdx.md), run `sh tests/cufftdx/run.sh`.
The `interop` suite checks graph replay with kernels, pinned transfers, and cuFFT.
The [joint test](../tests/joint/main.blood) captures a matrix product and a real
2D transform in one graph. Create the handle and plan before capture. Each
replay uses the captured scale factors and the current device data.
To check device memory, pass Compute Sanitizer to the test script.

```sh
sh tests/toolkit.sh interop compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1
```

### Known cuFFT diagnostic

With cuFFT 12.5.0.65 on an RTX 3080 Laptop GPU and an RTX 5070 Ti, the full leak check reports
6,967,984 bytes for single precision and 4,335,936 bytes for double precision.
Native C programs report the same two allocations after they create and destroy
49 plan configurations on the laptop GPU or 78 on the RTX 5070 Ti.
The total stays the same after 20 repetitions.

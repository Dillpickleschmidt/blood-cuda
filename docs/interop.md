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

## Add a math package

Add `pkg/cuda` and the package you need to your workspace. Grant both dependencies FFI access.
Inside `provide { std.Unsafe }`, provide `cuda.Driver` and the service in the table.

| Operation                                                                                                | Package                         | Service            | Example manifest                          |
| -------------------------------------------------------------------------------------------------------- | ------------------------------- | ------------------ | ----------------------------------------- |
| [Fourier transforms](#run-cufft)                                                                         | [pkg/cufft](../pkg/cufft)       | `cufft.Library`    | [cuFFT](../tests/interop/package.blood)   |
| [Matrix products and triangular solves](#queue-complex-products-and-triangular-solves)                   | [pkg/cublas](../pkg/cublas)     | `cublas.Library`   | [cuBLAS](../tests/blas/package.blood)     |
| [Cholesky solves](#solve-a-complex-hermitian-system) and [eigenvalues](#compute-a-hermitian-eigensystem) | [pkg/cusolver](../pkg/cusolver) | `cusolver.Library` | [cuSOLVER](../tests/solver/package.blood) |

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
cuFFT allocates workspace by default. For external workspace, set
`workspace: .Some(work)`. A short buffer returns `cufft.Error.Workspace(bytes)`.
A valid plan reports `plan.work_bytes`. Keep the workspace separate from
input, output, callback data, and workspaces of concurrent plans.

For [JIT callbacks](../tests/interop/transforms.blood), compile with
`nvcc --fatbin -dc -dlto -arch=native`. Pass at most one `.Load` and one
`.Store` callback. Use the NVIDIA [LTO signatures](https://docs.nvidia.com/cuda/cufft/index.html)
with an unsigned 64-bit offset and the element type for that side of the plan.
Keep callback data valid through the scope. The plan cannot check its type or alignment.
Plans without callbacks request patient JIT. Allow extra time for the first plan.
`cufft.Error.Status` carries the native error code.

## View complex matrices

Store columns contiguously. Each complex element has two scalars, real part first.
Use `cuda.complex_matrix_f32` for 8-byte aligned pairs or
`cuda.complex_matrix_f64` for 16-byte aligned pairs.

```blood
let data = cuda.allocate_typed<f32>(mut ctx, 24)?
let first = cuda.complex_matrix_f32(ctx, data, 2, 3)?
let second = cuda.complex_matrix_f32(ctx, data.slice(12, 12)?, 2, 3)?
```

Each view covers six complex elements in the same allocation.
Use `first.scalars()` for typed transfers or a cuFFT transform on those 12 scalars.
Keep it live until all streams that use it finish. Release the allocation with
`cuda.free(mut ctx, data.raw())?`. For a linear allocation, use the owner's
`get_view()` and `cuda.release_owned` instead. A copied matrix view does
not extend the allocation's lifetime. After release, operations that resolve
its device address return `cuda.Error.InvalidBuffer`.

## Queue complex products and triangular solves

Wrap each input in `cublas.Operand`. The default operation is `.Normal`.
Use `.Adjoint` for a conjugate transpose. For two column vectors with the same
length, this product writes their conjugate dot product to a 1 × 1 matrix.

```blood
cublas.with_blas(cuda.on(ctx, queue)) { blas =>
    cublas.gemm(blas, cublas.Operand { matrix: x, op: .Adjoint },
        cublas.Operand { matrix: y }, result)?
}?
```

Reuse the handle for several operations on the same stream.
Use one scalar type throughout each operation. Keep the output separate
from the inputs. Order uploads before the first operation. The scope waits
for queued work on exit. After an error, confirm completion before reuse.

- `gemm` overwrites the output with the matrix product. Use a one-column
  right operand for a matrix-vector product.
- `herk` updates only the lower triangle of `C`. For the selected operand
  `X`, it computes `alpha * X * Xᴴ + beta * C`. The default `cublas.Scale {}`
  uses 1 and 0. For single precision, cuBLAS receives both factors rounded to
  `f32`. Initialize the lower triangle before using a nonzero `beta`.
- `trsm` solves `L X = B` or `Lᴴ X = B` in place in `B`. Supply the lower
  triangle of a nonsingular matrix `L`, including its diagonal. cuBLAS does
  not test for singularity.

## Solve a complex Hermitian system

For the raw buffer API, use a positive-definite Hermitian matrix with `n` rows and `n` columns.
Store each column contiguously. Use pairs of `f64` values (real first)
and align each buffer to 16 bytes. Initialize the lower triangle.
The factorization replaces it with the lower Cholesky factor. Treat
the whole matrix as modified, even on a numerical failure.

```blood
let system = cusolver.Matrix { order: n, data: matrix }
cusolver.with_cholesky(cuda.on(ctx, queue), system, work) { factor =>
    cusolver.solve(factor, rhs, 2)?
    cusolver.solve(factor, more, 1)?
}?
```

Each solve replaces the right-hand sides with their solutions. Each
column has `n` complex values. Keep the matrix, workspace and right-hand
sides in separate ranges. Do not change the matrix or workspace during
the scope. Order all input transfers before the first use on the stream.

If a live workspace is too small, `cusolver.Error.Workspace(bytes)` gives the
required size before the matrix changes. This includes the device status
word. To get the size, pass a zero-length slice as in the
[GPU test](../tests/solver/main.blood). Allocate that many bytes and reuse
the buffer across sequential calls.

The factorization and each solve wait for the stream to read solver status.
Group columns in one solve to reduce waits. If the leading minor of order
`k` fails, the call returns `NotPositiveDefinite(k)` and skips the callback.
`Info(code)` gives other nonzero
device results. `Status(code)` gives a cuSOLVER API error.

For typed single or double precision, pass a square `cuda.ComplexMatrix`
to `with_factor`. Use the same scalar type for the right-hand sides.
The factor and solver handle are valid only in the callback.

```blood
cusolver.with_factor(cuda.on(ctx, queue), a, work) { factor =>
    cusolver.solve_typed(factor, b)?
}?
```

## Compute a Hermitian eigensystem

Use the same cuSOLVER setup and workspace rules as for Cholesky.
Supply the lower triangle of a square complex matrix `a`. The matrix
need not be positive definite. Reserve a separate real `cuda.DeviceView`
named `values` with at least one scalar per row and the same precision as `a`.

```blood
let output = cusolver.Eigen { values, mode: .Vectors }
cusolver.eigh(cuda.on(ctx, queue), a, output, work)?
```

The eigenvalues are in ascending order. Column `j` of `a` contains the
normalized eigenvector for eigenvalue `j`. Use `.Values` to omit eigenvectors.
Both modes overwrite the input. Query the workspace for the selected mode.
The call waits for the device status. A positive `Info` indicates that
the solver did not converge.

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
```

The `interop` suite checks graph replay with kernels, pinned transfers, and cuFFT.
To check device memory, pass Compute Sanitizer to the test script.

```sh
sh tests/toolkit.sh interop compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1
```

### Known cuFFT diagnostic

With cuFFT 12.5.0.65 on an RTX 3080 Laptop GPU, the full leak check reports
6,967,984 bytes for single precision and 4,335,936 bytes for double precision.
A native C program reports the same two allocations after it creates and
destroys the same 49 plan configurations once or 20 times each.

# Use native code, cuFFT and cuSOLVER

The `cuda` package loads the driver at runtime. You can use it without
the CUDA Toolkit. The two math packages are independent.
Keep the same CUDA context current on the calling thread for each scope.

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
cuda.dispatch_on(ctx, queue, entry, shape, [.Device(data), .U32(2)])?
cuda.finish(ctx, queue)?
```

Use only trusted images. The loader checks the version 1 fatbin header
and the length of its payload. It returns `BadFatbin` if either is invalid.
The driver reads the contents without a separate length argument.
For NUL-terminated PTX, use `cuda.load`.

## Fill pinned memory

Use `cuda.fill_pinned` to let a native function write directly into a
`cuda.Pinned` allocation. The [file read test](../tests/interop/main.blood)
uses the Linux `read` function.

```blood
cuda.fill_pinned(mut ctx, host) { ptr, bytes => read_value(fd, ptr, bytes)? }?
cuda.upload_async(ctx, data, host)?
```

The call waits for the host buffer's stream before it gives the writer
the address and capacity. The writer has exclusive access to the buffer.
Finish all writes before returning. Return the
number of bytes written. A count other than the capacity causes `Bounds`.
On a writer error or a count mismatch, the library clears the allocation.
You can reuse it for the next fill.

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

Both native interfaces require `std.Unsafe` and `cuda.Driver`. Never
retain a raw address or stream handle. Stay within the checked range.
Use only the supplied stream. Order work on other streams with
[events](streams.md). The library cannot enforce these rules in native code.
A Blood trap skips deferred cleanup.

## Run cuFFT

Add [pkg/cufft](../pkg/cufft) to your workspace alongside `pkg/cuda`.
Give both dependencies FFI access as in the [test manifest](../tests/interop/package.blood).
Provide `cufft.Library` with `cuda.Driver` inside `provide { std.Unsafe }`.
The optional package links `libcufft`. Use matching cuFFT, nvJitLink,
NVRTC and nvcc versions. The tests use CUDA Toolkit 13.5.

```blood
let spec = cufft.Spec { length: 8, batch: 2, layout: .Interleaved }
cufft.with_plan(ctx, queue, spec, []) { plan =>
    cufft.forward(plan, points)?
}?
```

Both directions run in place. Use `cufft.inverse(plan, points)?` for the
inverse. cuFFT does not normalize either direction. A forward transform
and its inverse multiply each sample by `length`. Divide by `length` to
recover the original values.

Use real and imaginary components in that order. The default precision
is `.Single` (two `f32` values per sample, aligned to 8 bytes). For
`precision: .Double`, use two `f64` values per sample and 16-byte alignment.
Use `cuda.upload_f64` and `cuda.download_f64` with byte offsets.

The default layout stores each transform in consecutive samples.
For interleaved batches, adjacent samples belong to different transforms.
Use positive dimensions with at most 2,147,483,647 samples in total.

Reuse the plan inside the scope. Both `forward` and `inverse` queue work.
The scope waits for the stream before it destroys the plan.
cuFFT allocates its own workspace by default. To reuse device memory,
set `workspace: .Some(work)` in the spec. Align the workspace like the
samples. An undersized buffer returns `cufft.Error.Workspace(bytes)`
with the required size. A valid plan reports `plan.work_bytes`.
Keep the workspace, input and callback data in separate ranges.
Do not reuse a workspace across concurrent plans.

For a JIT load or store callback, compile device code with
`nvcc --fatbin -dc -dlto -arch=native`. Pass a `cufft.Callback` with
the symbol name, kind, LTO fatbin bytes and optional device data.
Use the NVIDIA [LTO callback signatures](https://docs.nvidia.com/cuda/cufft/index.html)
with an unsigned 64-bit offset. Use `cufftComplex` for single precision
and `cufftDoubleComplex` for double precision. The plan selects the
callback kind. It cannot check the type or alignment of user data.
Supply enough memory for the callback and any pointers it uses.
Keep that memory valid until the scope ends.
See the [two-callback transform](../tests/interop/transforms.blood).
Plans without callbacks request LTO with `NVFFT_PLAN_PROPERTY_INT64_PATIENT_JIT`.
Allow extra time for the first plan. `cufft.Error.Status` carries the native error code.

On an RTX 3080 Laptop GPU with cuFFT 12.5.0.65, Compute Sanitizer
reported one 4,335,936-byte allocation after destruction of a contiguous
8,192-point double plan. A native cuFFT program gave the same result
after one or three plans. The interleaved two-transform case passed
the leak check with patient JIT enabled.

## Solve a complex Hermitian system

Add [pkg/cusolver](../pkg/cusolver) and `pkg/cuda` to the workspace.
Give both packages FFI access as in the [solver test](../tests/solver/package.blood).
Provide `cusolver.Library` and `cuda.Driver` inside `provide { std.Unsafe }`.
Only the solver package links `libcusolver`.

Use a positive-definite Hermitian matrix with `n` rows and `n` columns.
Store each column contiguously. Use pairs of `f64` values (real first)
and align each buffer to 16 bytes. Initialize the lower triangle.
The factorization replaces it with the lower Cholesky factor. Treat
the whole matrix as modified, even on a numerical failure.

```blood
cusolver.with_cholesky(ctx, queue, n, matrix, work) { factor =>
    cusolver.solve(factor, rhs, 2)?
    cusolver.solve(factor, more, 1)?
}?
```

Each solve replaces the right-hand sides with their solutions. Each
column has `n` complex values. Keep the matrix, workspace and right-hand
sides in separate ranges. Do not change the matrix or workspace during
the scope. Order all input transfers before the first use on the stream.

If the workspace is too small, `cusolver.Error.Workspace(bytes)` gives the
required size before the matrix changes. This includes the device status
word. To get the size, pass a zero-length slice as in the
[GPU test](../tests/solver/main.blood). Allocate that many bytes and reuse
the buffer across sequential calls.

The factorization and each solve wait for the stream to read solver status.
Group columns in one solve to reduce waits. If the leading minor of order
`k` fails, the call returns `NotPositiveDefinite(k)` and skips the callback.
`Info(code)` gives other nonzero
device results. `Status(code)` gives a cuSOLVER API error.

## Run the GPU tests

Set `CUDA_HOME` to the toolkit directory or put `nvcc` on `PATH`.
For a separate build, add the toolkit's `lib64` directory to
`LIBRARY_PATH` and `LD_LIBRARY_PATH`. Both scripts set these paths.

```sh
sh tests/interop.sh
sh tests/solver.sh
sh tests/interop.sh compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1
sh tests/solver.sh compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1
```

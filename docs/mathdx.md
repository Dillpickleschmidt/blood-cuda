# Call device math functions in a CUDA kernel

Use [`mathdx`](../pkg/mathdx) to generate Philox samples, multiply matrices, or solve positive definite systems inside your kernel.
The [block solve example](../examples/block_solve/main.blood) uses all three functions.
Each block draws a matrix `X`, forms `A = XᵀX + I`, and solves `Ax = b` for a known solution.
Only the solution and the factorization status leave the GPU.

## Run the example

Install the CUDA Toolkit and [libmathdx 0.5.0](https://developer.nvidia.com/libmathdx-downloads).
Set `CUDA_HOME` and `MATHDX_LIB_ROOT` to their installation directories.

```sh
sh tests/device_math.sh block_solve
```

The [C interface](https://docs.nvidia.com/cuda/libmathdx/c_api_guide.html) is in alpha.
The package loads `libmathdx.so.0` on demand and checks for version 0.5.0.
The [FFT package](cufftdx.md) also accepts version 0.3.2.
See the [package dependencies](../examples/block_solve/package.blood) and [link instructions](usage.md#link-device-code).
Provide `mathdx.Library`, `nvrtc.Library`, `nvjitlink.Library`, and `cuda.Driver` with `std.Unsafe`.

## Prepare once

```blood
let target = mathdx.BlockTarget.from_device(cuda.device_info(0)?)
let spec = mathdx.Gemm { target, rows: 8, columns: 8, inner: 8 }
let code = spec.generate()?
let req = code.requirements()
let headers = [nvrtc.Header { name: "gemm.cuh", source: req.cuda_header()? }]
let launch = req.launch(batch)?
```

1. Use `spec.query()?` to check a layout without code generation. If you need the code, call `generate` directly.
   The result owns the requirements and the LTO IR after the native descriptors close.
2. Include the header in your kernel and pass `headers` to `nvrtc.compile_lto`.
   Use a distinct CUDA C++ type name, such as `req.cuda_header("SecondGemm")?`, for each additional layout.
   The generator rejects invalid ASCII identifiers, C++17 keywords, and alternative operator tokens.
   Avoid names that conflict with macros, types, or additional keywords in your source.
3. Pass the caller IR and each `code.lto_ir()` to nvJitLink for the same device.
   For Cholesky, also put `nvjitlink.Fatbin { name: "cusolverdx", data: code.fatbin() }` in `nvjitlink.Program.libraries`.
   Keep the code alive until linking finishes.
4. Load and bind the kernel once. Use the same kernel for [direct dispatch](usage.md#launch-a-kernel-in-blood) and graph replay.

### Philox

[`mathdx.Philox`](https://docs.nvidia.com/cuda/libmathdx/curanddx.html) takes a compute capability and a distribution.
Each thread creates a local `Philox rng(seed, subsequence, offset)`. Each offset counts four outputs.
Assign the counter from the logical sample index to keep results stable when block sizes change.
The header reserves the state with the size and alignment from cuRANDDx and destroys it on scope exit.

| Distribution        | CUDA C++ call                    | Result                                 |
| ------------------- | -------------------------------- | -------------------------------------- |
| `.Bits`             | `rng.next()`                     | `uint4`                                |
| `.Uniform`          | `rng.next(min_value, max_value)` | `float4`                               |
| `.Normal` (default) | `rng.next(mean, stddev)`         | `float4` with the Box-Muller transform |

Use a finite increasing range or a positive standard deviation. Floating-point results can vary across targets.

### Block matrices

Both operations use column-major matrices with real or complex FP32 or FP64 entries.
The default is real FP32. Set `threads: .Some(n)` for a specific one-dimensional block.
Otherwise, use `req.threads()` to read the selected dimensions.
`req.launch(batch)?` reserves `req.shared_bytes()` of dynamic shared memory for one problem per block.

Place each `Storage` object in 16-byte aligned dynamic shared memory.
For multiple operations, check that block dimensions match and that the combined storage fits.
Set the kernel limit with `cuda.set_max_dynamic_shared_bytes` when you need the device's opt-in capacity.
Every thread must enter each block operation. Synchronize the block before and after each call.

- [`mathdx.Gemm`](https://docs.nvidia.com/cuda/libmathdx/cublasdx.html) computes `C = alpha * A * B + beta * C`.
  Fill `s.a` (rows × inner), `s.b` (inner × columns), and `s.c` (rows × columns).
  Call `Gemm::execute(alpha, s, beta)` and read `s.c`.
- [`mathdx.Cholesky`](https://docs.nvidia.com/cuda/libmathdx/cusolverdx.html) generates POTRF and POTRS together.
  Fill the lower triangle of `s.a` and the right-hand sides in `s.b`.
  Call `Cholesky::factor(s)`. After the barrier, call `Cholesky::solve(s)` only if `s.info == 0` across the block.
  Read the solutions from `s.b`. A positive status identifies the first leading minor that failed, starting at 1.

## Check support and results

`InvalidSpec` indicates invalid dimensions, thread count, or compute capability.
`Unsupported` covers storage limits and external solver workspace.
`Status` includes the NVIDIA operation, status code, and available diagnostic.
An unsupported device or layout can fail during the query or code generation.

Run `sh tests/mathdx/run.sh` without CUDA to check library detection, failures, and cleanup.
For GPU checks, run `sh tests/device_math.sh` with [`philox`](../tests/philox), [`gemm`](../tests/gemm), or [`cholesky`](../tests/cholesky).
Each test checks direct dispatch and graph replay against CPU results.

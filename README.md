# blood-cuda

Run NVIDIA CUDA kernels and GPU math from [Blood](https://github.com/anomalyco/blood) on Linux x86-64.
The core `cuda` package loads the NVIDIA driver at runtime. The other packages link to CUDA Toolkit libraries.

[Run a kernel](#run-a-kernel) · [Performance](#performance) · [Tests](#tests)

## Package coverage

Select a Blood package to see its operations. ❌ means this repository has no binding for that API.

| NVIDIA API                                                             | Blood package              | Purpose                                                 |
| ---------------------------------------------------------------------- | -------------------------- | ------------------------------------------------------- |
| [CUDA Driver](https://docs.nvidia.com/cuda/cuda-driver-api/index.html) | ✅ [`cuda`](#cuda-driver)  | Devices, memory, kernels, streams, events, and graphs   |
| [NVRTC](https://docs.nvidia.com/cuda/nvrtc/index.html)                 | ✅ [`nvrtc`](#nvrtc)       | Compile CUDA C++ at runtime                             |
| [cuFFT](https://docs.nvidia.com/cuda/cufft/index.html)                 | ✅ [`cufft`](#cufft)       | Fourier transforms                                      |
| [cuBLAS](https://docs.nvidia.com/cuda/cublas/index.html)               | ✅ [`cublas`](#cublas)     | Matrix and vector operations                            |
| [cuSOLVER](https://docs.nvidia.com/cuda/cusolver/index.html)           | ✅ [`cusolver`](#cusolver) | Dense matrix factorizations and solves                  |
| CUDA Runtime (`cudart`)                                                | ❌                         | Runtime calls such as `cudaMalloc`                      |
| nvJitLink                                                              | ❌                         | Link device code at runtime                             |
| nvFatbin                                                               | ❌                         | Build fatbins at runtime                                |
| NVBLAS                                                                 | ❌                         | Run CPU BLAS calls on the GPU                           |
| cuRAND                                                                 | ❌                         | Random number generation                                |
| cuBLASLt                                                               | ❌                         | Matrix multiplication with custom layouts and epilogues |
| cuSPARSE                                                               | ❌                         | Sparse matrix operations                                |
| cuSPARSELt                                                             | ❌                         | Structured sparse matrix multiplication                 |
| cuDSS                                                                  | ❌                         | Sparse direct solves                                    |
| cuTENSOR                                                               | ❌                         | Tensor contractions and reductions                      |
| NCCL                                                                   | ❌                         | Communication between GPUs                              |
| cuDNN                                                                  | ❌                         | Neural network operations                               |
| NPP                                                                    | ❌                         | Image and signal processing                             |
| nvJPEG                                                                 | ❌                         | JPEG encoding and decoding                              |
| cuFile                                                                 | ❌                         | Direct transfers between storage and GPU memory         |
| CUPTI                                                                  | ❌                         | Profiling and tracing                                   |

## Operation coverage

✅ Available · 🟡 Limited to the cases shown · ❌ Unavailable

### CUDA driver

| Operation                                                                       | Support | Scope                                                             |
| ------------------------------------------------------------------------------- | :-----: | ----------------------------------------------------------------- |
| [Device discovery](docs/usage.md#open-device-0)                                 |   ✅    | Device count, name, compute capability, memory, and launch limits |
| Contexts                                                                        |   ✅    | Keep the context current on the calling thread.                   |
| [Driver errors](docs/usage.md#handle-errors)                                    |   ✅    | Error names and descriptions                                      |
| [Device buffers](docs/usage.md#work-with-buffers)                               |   ✅    | Raw and typed buffers, slices, copies, and zero fill              |
| [Pinned host memory](docs/interop.md#borrow-pinned-bytes)                       |   ✅    | Direct host access and asynchronous transfers                     |
| [Host memory registration](docs/interop.md#register-existing-host-memory)       |   ✅    | Transfer a caller-owned buffer on one stream.                     |
| [Owned allocations](docs/streams.md#own-a-device-allocation)                    |   ✅    | Release after all listed streams finish.                          |
| [Stream-ordered allocation](docs/streams.md#use-temporary-memory-on-one-stream) |   🟡    | `with_scratch` uses one stream and requires memory pool support.  |
| Unified memory and custom memory pools                                          |   ❌    |                                                                   |
| Peer access and copies between GPUs                                             |   ❌    |                                                                   |
| CUDA memory and event sharing between processes                                 |   ❌    |                                                                   |
| [Kernel modules](docs/usage.md#load-ptx-and-choose-an-argument-format)          |   ✅    | PTX and version 1 fatbins                                         |
| [Kernel launches](docs/usage.md#launch-a-kernel-in-blood)                       |   ✅    | 1D, 2D, or 3D grids and blocks with dynamic shared memory         |
| [Kernel arguments](docs/usage.md#check-a-kernel-layout)                         |   ✅    | Raw bytes or checked layouts for buffers, `u32`, `u64`, and `f32` |
| Module globals                                                                  |   🟡    | Write a complete global as `u64` words.                           |
| Occupancy                                                                       |   🟡    | Maximum active blocks per multiprocessor for a given launch       |
| [Streams and events](docs/streams.md)                                           |   ✅    | Nonblocking queries, waits between streams, and elapsed time      |
| [Native code](docs/interop.md#submit-native-work)                               |   ✅    | Borrow stream handles and device pointers.                        |
| [CUDA graphs](docs/streams.md#replay-a-cuda-graph)                              |   🟡    | Capture, upload, and replay on one nonblocking stream             |
| Multi-stream capture, explicit graph nodes, and graph updates                   |   ❌    |                                                                   |
| Cooperative launches, textures, and surfaces                                    |   ❌    |                                                                   |

### NVRTC

| Operation                                                          | Support |
| ------------------------------------------------------------------ | :-----: |
| [Compile CUDA C++ to PTX](docs/usage.md#compile-cuda-c-with-nvrtc) |   ✅    |
| Compiler options and in-memory headers                             |   ✅    |
| Compiler version, logs, and error descriptions                     |   ✅    |
| CUBIN and LTO IR output                                            |   ❌    |
| Name expressions and lookup of lowered names                       |   ❌    |
| Query the architectures that NVRTC supports                        |   ❌    |

### cuFFT

[FFT plans](docs/interop.md#run-cufft) support 1D, 2D, and 3D transforms in FP32 and FP64.
In-place transforms require matching layouts.

| Transform       | In place     | Separate buffers     |
| --------------- | ------------ | -------------------- |
| Complex forward | ✅ `forward` | ✅ `forward_out`     |
| Complex inverse | ✅ `inverse` | ✅ `inverse_out`     |
| Real to complex | ❌           | ✅ `real_to_complex` |
| Complex to real | ❌           | ✅ `complex_to_real` |

| Plan feature                                          | Support |
| ----------------------------------------------------- | :-----: |
| Contiguous, interleaved, and strided batches          |   ✅    |
| Workspace size queries and caller-supplied workspaces |   ✅    |
| One load and one store JIT callback per plan          |   ✅    |
| Graph capture with an existing plan                   |   ✅    |
| FP16 and BF16 transforms                              |   ❌    |
| 64-bit plan sizes and multi-GPU plans                 |   ❌    |

Each input and output span can contain up to 2,147,483,647 elements.
`complex_to_real` can overwrite its input. Refill the input before replay.

### cuBLAS

[Matrix and vector operations](docs/interop.md#run-cublas-operations) use FP32 or FP64.
Matrices use column-major storage. Create the handle before graph capture.

| Operation               | Blood call          | Real | Complex | Strided batches | Graph capture |
| ----------------------- | ------------------- | :--: | :-----: | :-------------: | :-----------: |
| Matrix product          | `gemm`              |  ✅  |   ✅    |       ✅        |      ✅       |
| Matrix-vector product   | `gemv`              |  ✅  |   ✅    |       ❌        |      ✅       |
| Symmetric rank-k update | `syrk`              |  ✅  |   ✅    |       ❌        |      ✅       |
| Hermitian rank-k update | `herk`              |  ❌  |   ✅    |       ❌        |      ✅       |
| Triangular solve        | `trsm`              |  ✅  |   ✅    |       ❌        |      ✅       |
| Scaled vector addition  | `axpy`              |  ✅  |   ✅    |       ❌        |      ✅       |
| Vector scaling          | `scal`, `scal_real` |  ✅  |   ✅    |       ❌        |      ✅       |
| Dot product             | `dot`               |  ✅  |   ✅    |       ❌        |      ❌       |
| Euclidean norm          | `nrm2`              |  ✅  |   ✅    |       ❌        |      ❌       |

`dot` and `nrm2` wait for a result on the host. Complex `dot` supports both conjugated and unconjugated products.

- ❌ Pointer-array batches and grouped batches
- ❌ FP16, BF16, and mixed-precision `GemmEx`
- ❌ Other BLAS routines, including `asum`, `iamax`, `trsv`, `trmm`, `symm`, and `hemm`

### cuSOLVER

[Dense solvers](docs/interop.md#factor-and-solve-dense-matrices-with-cusolver) accept real and complex FP32 and FP64 matrices.
Each factorization or solve processes one matrix and waits for GPU status.

| Operation                                          | Support | Scope                                                  |
| -------------------------------------------------- | :-----: | ------------------------------------------------------ |
| Cholesky factorization and solve                   |   🟡    | Lower triangle of a positive-definite matrix           |
| LU factorization and solve                         |   ✅    | Pivoted LU. Solves require a square matrix.            |
| QR factorization and explicit Q                    |   🟡    | `form_q` requires at least as many rows as columns.    |
| Eigenvalues and eigenvectors                       |   🟡    | Lower triangle of a symmetric or Hermitian matrix      |
| Singular value decomposition                       |   🟡    | Thin SVD with at least as many rows as columns         |
| Least squares                                      |   🟡    | Full column rank with at least as many rows as columns |
| Upper-triangle input for Cholesky and `eigh`       |   ❌    |                                                        |
| General and generalized eigenproblems              |   ❌    |                                                        |
| Full SVD of tall matrices and SVD of wide matrices |   ❌    |                                                        |
| Underdetermined least squares                      |   ❌    |                                                        |
| Batched solves and sparse solves                   |   ❌    |                                                        |
| Graph capture                                      |   ❌    |                                                        |

## Run a kernel

Install [Blood 0.0.28](https://github.com/anomalyco/blood/releases/tag/v0.0.28), Clang 16 or later, and a C compiler named `cc`.
The [example](examples/parity/main.blood) needs compute capability 7.5 or later and a driver that supports PTX 7.0.

```sh
git clone https://github.com/Dillpickleschmidt/blood-cuda.git
cd blood-cuda
blood build parity.main -o parity
./parity
```

The example compares the GPU result with a CPU calculation.
[Add CUDA to your project](docs/usage.md) or [use existing native code and host memory](docs/interop.md).

## Performance

One step multiplies two 256 × 256 FP32 matrices, adds the result to an accumulator, and runs a real 2D FFT.
Each run has 1,024 steps. **Graph × 8** puts eight steps in each replay.
Times are medians in **µs per step** with data on the GPU. Lower is faster.

| RTX GPU     | Submission | Blood | Rust (cudarc) | CUDA C++ |
| ----------- | ---------- | ----: | ------------: | -------: |
| 3080 Laptop | Direct     | 16.50 |         16.50 |    16.50 |
| 3080 Laptop | Graph × 1  | 15.20 |         15.20 |    15.21 |
| 3080 Laptop | Graph × 8  | 14.49 |         14.48 |    14.48 |
| 3080 Laptop | Graph × 32 | 14.41 |         14.41 |    14.41 |
| 5070 Ti     | Direct     |  9.48 |          9.48 |     9.48 |
| 5070 Ti     | Graph × 1  | 10.41 |         10.41 |    10.41 |
| 5070 Ti     | Graph × 8  |  9.22 |          9.22 |     9.22 |
| 5070 Ti     | Graph × 32 |  8.96 |          8.96 |     8.96 |

On the 5070 Ti, a one-step graph took longer than direct calls. Grouping eight steps made replay faster.
[Compare batches of FFTs](bench/README.md#independent-ffts) or
[include host transfers](bench/README.md#one-request-with-transfers).
The [benchmark guide](bench/README.md) gives the ranges, hardware, and run command.

## Tests

- Without a GPU, run `blood test --engine vm` for buffer and FFT layout checks. After you build `parity`, run `sh tests/cpu.sh` to simulate driver failures.
- Run `blood test --fuzz 1024` to explore more buffer ranges, FFT sizes, and batch layouts.
- With an NVIDIA GPU, the CUDA Toolkit, and Python 3.8 or later, run `sh tests/check.sh` for the full suite. See [individual GPU checks](docs/interop.md#run-the-gpu-tests).

[Apache License 2.0](LICENSE)

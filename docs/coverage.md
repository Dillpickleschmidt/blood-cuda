# CUDA API coverage

## Package coverage

Select a Blood package to see its operations. ❌ means this repository has no binding for that API.

| NVIDIA API                                                             | Blood package                           | Purpose                                                 |
| ---------------------------------------------------------------------- | --------------------------------------- | ------------------------------------------------------- |
| [CUDA Driver](https://docs.nvidia.com/cuda/cuda-driver-api/index.html) | ✅ [`cuda`](#cuda-driver)               | Devices, memory, kernels, streams, events, and graphs   |
| [NVRTC](https://docs.nvidia.com/cuda/nvrtc/index.html)                 | ✅ [`nvrtc`](#nvrtc)                    | Compile CUDA C++ at runtime                             |
| [nvJitLink](https://docs.nvidia.com/cuda/nvjitlink/index.html)         | ✅ [`nvjitlink`](#nvjitlink)            | Link LTO IR and fatbins at runtime                      |
| [cuFFTDx](https://docs.nvidia.com/cuda/libmathdx/cufftdx.html)         | 🟡 [`cufftdx`](#cufftdx)                | Generate an FFT device function for a caller kernel     |
| [cuRANDDx](https://docs.nvidia.com/cuda/libmathdx/curanddx.html)       | 🟡 [`mathdx`](mathdx.md#philox)         | Philox4x32-10 bits, uniform and normal samples          |
| [cuBLASDx](https://docs.nvidia.com/cuda/libmathdx/cublasdx.html)       | 🟡 [`mathdx`](mathdx.md#block-matrices) | Block matrix multiplication                             |
| [cuSolverDx](https://docs.nvidia.com/cuda/libmathdx/cusolverdx.html)   | 🟡 [`mathdx`](mathdx.md#block-matrices) | Block Cholesky factorization and solve                  |
| [cuFFT](https://docs.nvidia.com/cuda/cufft/index.html)                 | ✅ [`cufft`](#cufft)                    | Fourier transforms                                      |
| [cuBLAS](https://docs.nvidia.com/cuda/cublas/index.html)               | ✅ [`cublas`](#cublas)                  | Matrix and vector operations                            |
| [cuSOLVER](https://docs.nvidia.com/cuda/cusolver/index.html)           | ✅ [`cusolver`](#cusolver)              | Dense matrix factorizations and solves                  |
| [CUB](https://nvidia.github.io/cccl/unstable/cub/)                     | 🟡 [`cub`](cub.md)                      | Device sums, prefix scans, and flagged selection        |
| [NPP](https://docs.nvidia.com/cuda/npp/index.html)                     | 🟡 [`npp`](npp.md)                      | Signals, image masks, resize, and region labels         |
| [nvCOMP](https://docs.nvidia.com/cuda/nvcomp/index.html)               | 🟡 [`nvcomp`](nvcomp.md)                | Batch compression and decompression of raw LZ4 blocks   |
| [NVML](https://docs.nvidia.com/deploy/nvml-api/)                       | 🟡 [`nvml`](nvml.md)                    | Identity and read-only GPU telemetry                    |
| [NVTX](https://nvidia.github.io/NVTX/)                                 | 🟡 [`nvtx`](nvtx.md)                    | Markers and nested thread ranges                        |
| CUDA Runtime (`cudart`)                                                | ❌                                      | Runtime calls such as `cudaMalloc`                      |
| nvFatbin                                                               | ❌                                      | Build fatbins at runtime                                |
| NVBLAS                                                                 | ❌                                      | Run CPU BLAS calls on the GPU                           |
| cuRAND                                                                 | ❌                                      | Random number generation                                |
| cuBLASLt                                                               | ❌                                      | Matrix multiplication with custom layouts and epilogues |
| cuSPARSE                                                               | ❌                                      | Sparse matrix operations                                |
| cuSPARSELt                                                             | ❌                                      | Structured sparse matrix multiplication                 |
| cuDSS                                                                  | ❌                                      | Sparse direct solves                                    |
| cuTENSOR                                                               | ❌                                      | Tensor contractions and reductions                      |
| NCCL                                                                   | ❌                                      | Communication between GPUs                              |
| cuDNN                                                                  | ❌                                      | Neural network operations                               |
| nvJPEG                                                                 | ❌                                      | JPEG encoding and decoding                              |
| cuFile                                                                 | ❌                                      | Direct transfers between storage and GPU memory         |
| CUPTI                                                                  | ❌                                      | Profiling and tracing                                   |

## Operation coverage

✅ Available · 🟡 Limited to the cases shown · ❌ Unavailable

### CUDA driver

| Operation                                                                  | Support | Scope                                                             |
| -------------------------------------------------------------------------- | :-----: | ----------------------------------------------------------------- |
| [Device discovery](usage.md#open-device-0)                                 |   ✅    | Count, name, UUID, compute capability, memory, and launch limits  |
| Contexts                                                                   |   ✅    | Keep the context current on the calling thread.                   |
| [Driver errors](usage.md#handle-errors)                                    |   ✅    | Error names and descriptions                                      |
| [Device buffers](usage.md#work-with-buffers)                               |   ✅    | Raw and typed buffers, slices, copies, and zero fill              |
| [Pinned host memory](interop.md#borrow-pinned-bytes)                       |   ✅    | Direct host access and asynchronous transfers                     |
| [Host memory registration](interop.md#register-existing-host-memory)       |   ✅    | Transfer a caller-owned buffer on one stream.                     |
| [Owned allocations](streams.md#own-a-device-allocation)                    |   ✅    | Release after all listed streams finish.                          |
| [Stream-ordered allocation](streams.md#use-temporary-memory-on-one-stream) |   🟡    | `with_scratch` uses one stream and requires memory pool support.  |
| Unified memory and custom memory pools                                     |   ❌    |                                                                   |
| Peer access and copies between GPUs                                        |   ❌    |                                                                   |
| CUDA memory and event sharing between processes                            |   ❌    |                                                                   |
| [Kernel modules](usage.md#load-ptx-and-choose-an-argument-format)          |   ✅    | PTX, CUDA CUBINs, and version 1 fatbins                           |
| [Kernel launches](usage.md#launch-a-kernel-in-blood)                       |   ✅    | 1D, 2D, or 3D grids and blocks with dynamic shared memory         |
| [Kernel arguments](usage.md#check-a-kernel-layout)                         |   ✅    | Raw bytes or checked layouts for buffers, `u32`, `u64`, and `f32` |
| Module globals                                                             |   🟡    | Write a complete global as `u64` words.                           |
| Occupancy                                                                  |   🟡    | Maximum active blocks per multiprocessor for a given launch       |
| [Streams and events](streams.md)                                           |   ✅    | Nonblocking queries, waits between streams, and elapsed time      |
| [Native code](interop.md#submit-native-work)                               |   ✅    | Borrowed handles and pointers, stream flags, and context checks   |
| [CUDA graphs](streams.md#replay-a-cuda-graph)                              |   🟡    | Capture, upload, and replay on one nonblocking stream             |
| Multi-stream capture, explicit graph nodes, and graph updates              |   ❌    |                                                                   |
| Cooperative launches, textures, and surfaces                               |   ❌    |                                                                   |

### NVRTC

| Operation                                                     | Support |
| ------------------------------------------------------------- | :-----: |
| [Compile CUDA C++ to PTX](usage.md#compile-cuda-c-with-nvrtc) |   ✅    |
| Compiler options and in-memory headers                        |   ✅    |
| Compiler version, logs, and error descriptions                |   ✅    |
| [Compile CUDA C++ to LTO IR](usage.md#link-device-code)       |   ✅    |
| CUBIN output                                                  |   ❌    |
| Name expressions and lookup of lowered names                  |   ❌    |
| Query the architectures that NVRTC supports                   |   ❌    |

### nvJitLink

[Link named LTO IR inputs and fatbins](usage.md#link-device-code) to a CUBIN or PTX image.
The package exposes the linker version, options, and logs.

### cuFFTDx

[Generate a device function](cufftdx.md) for a 1D block complex FFT in FP32 or FP64.
Select forward or inverse direction. Query the block dimensions, thread storage, shared memory, and symbol.
Only the native register API with a regular thread layout is available.

### cuFFT

[FFT plans](interop.md#run-cufft) support 1D, 2D, and 3D transforms in FP32 and FP64.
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

[Matrix and vector operations](interop.md#run-cublas-operations) use FP32 or FP64.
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
| Device dot product      | `dot_into`          |  ✅  |   ✅    |       ❌        |      ✅       |
| Device norm             | `nrm2_into`         |  ✅  |   ✅    |       ❌        |      ✅       |

`dot` and `nrm2` wait for host results. [`dot_into` and `nrm2_into`](interop.md#keep-vector-results-on-the-gpu)
write one element on the GPU. Both dot products support conjugation of the first vector.

- ❌ Pointer-array batches and grouped batches
- ❌ FP16, BF16, and mixed-precision `GemmEx`
- ❌ Other BLAS routines, including `asum`, `iamax`, `trsv`, `trmm`, `symm`, and `hemm`

### cuSOLVER

[Dense solvers](interop.md#factor-and-solve-dense-matrices-with-cusolver) accept real and complex FP32 and FP64 matrices.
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

# blood-cuda

Run NVIDIA CUDA kernels and GPU math from [Blood](https://github.com/anomalyco/blood) on Linux x86-64.
The core `cuda` package loads the NVIDIA driver at runtime. The other packages link to CUDA Toolkit libraries.

## Packages

| Package                                                                     | What you can do                                                                                                                                            | Limits                                                                                          |
| --------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| [`cuda`](docs/usage.md)                                                     | Query devices, manage typed and raw buffers, transfer pinned memory, and launch PTX or fatbin kernels. Use [streams, events, and graphs](docs/streams.md). | Graph capture uses one nonblocking stream. Keep the context current on the calling thread.      |
| [`nvrtc`](docs/usage.md#compile-cuda-c-with-nvrtc)                          | Compile CUDA C++ at runtime with compiler options and in-memory headers. Read warnings and errors.                                                         | PTX output only.                                                                                |
| [`cufft`](docs/interop.md#run-cufft)                                        | Run 1D to 3D real and complex FFTs in single or double precision. Use strided batches and JIT callbacks.                                                   | Real transforms need separate buffers. Each buffer span must fit a signed 32-bit element count. |
| [`cublas`](docs/interop.md#run-cublas-operations)                           | Multiply matrices and vectors, update symmetric or Hermitian matrices, solve triangular systems, and compute dot products and norms.                       | Column-major matrices. Only GEMM supports strided batches.                                      |
| [`cusolver`](docs/interop.md#factor-and-solve-dense-matrices-with-cusolver) | Solve dense systems and least squares problems. Compute Cholesky, LU, QR, eigenvalues, eigenvectors, and thin SVD.                                         | One matrix at a time. Solver calls wait for GPU status and cannot run in graph capture.         |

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

One step multiplies two 256 × 256 FP32 matrices and runs a real 2D FFT.
Each cell shows **direct calls / graph replay** in microseconds per step. Lower is faster.

| GPU             | Measurement                |           Blood | Rust (`cudarc`) |        CUDA C++ |
| --------------- | -------------------------- | --------------: | --------------: | --------------: |
| RTX 3080 Laptop | 1,024 steps on the GPU     |   16.40 / 15.19 |   16.40 / 15.19 |   16.40 / 15.19 |
| RTX 5070 Ti     | 1,024 steps on the GPU     |    9.44 / 10.39 |    9.45 / 10.40 |    9.44 / 10.39 |
| RTX 3080 Laptop | One request with transfers | 351.72 / 354.41 | 351.97 / 354.66 | 357.94 / 354.20 |
| RTX 5070 Ti     | One request with transfers |   59.50 / 64.79 |   62.31 / 63.51 |   61.84 / 63.13 |

Replay reduced batch time on the RTX 3080 Laptop and increased it on the RTX 5070 Ti.
Single requests showed no consistent benefit from replay.
[See the ranges, 64 × 64 results, and instructions to run the comparison](bench/README.md).

## Tests

- Without a GPU, run `blood test --engine vm` for buffer and FFT layout checks. After you build `parity`, run `sh tests/cpu.sh` to simulate driver failures.
- Run `blood test --fuzz 1024` to explore more buffer ranges, FFT sizes, and batch layouts.
- With an NVIDIA GPU, the CUDA Toolkit, and Python 3.8 or later, run `sh tests/check.sh` for the full suite. See [individual GPU checks](docs/interop.md#run-the-gpu-tests).

[Apache License 2.0](LICENSE)

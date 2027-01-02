# blood-cuda

Launch CUDA kernels and call NVIDIA libraries from [Blood 0.0.28](https://github.com/anomalyco/blood/releases/tag/v0.0.28) on Linux x86-64.
The `cuda` and [`nvml`](docs/nvml.md) packages load driver libraries on demand.
The `cufftdx` and `mathdx` packages load libmathdx on demand. The [`nvcomp`](docs/nvcomp.md) package loads nvCOMP 6.1 on demand.
The [NVTX](docs/nvtx.md) and [CUB](docs/cub.md) packages use static adapters. The other packages link to CUDA Toolkit libraries.

[Run a kernel](#run-a-kernel) · [Usage](docs/usage.md) · [Coverage](docs/coverage.md) · [Benchmarks](bench/README.md)

With data on the GPU, median times for a [matrix product and 2D FFT](bench/README.md#dependent-steps) differed by **less than 0.5%**
across Blood, [Rust with cudarc](https://docs.rs/cudarc/0.19.10/cudarc/), and CUDA C++ on both [test GPUs](bench/README.md#test-systems).
Times varied more for independent FFTs and requests with transfers.

<details>
<summary>Compare Blood with Rust and CUDA C++</summary>

![Blood compared with Rust and CUDA C++ on two GPUs. Median times were closest for the matrix product and 2D FFT. Requests with transfers varied the most.](bench/client-comparison.png)

[Times and ranges](bench/README.md#dependent-steps) · [CUDA graph replay](bench/README.md#cuda-graph-replay) · [Run the benchmarks](bench/README.md#run-the-comparison)

</details>

| Package                                   | ✓ Available                                 | ✕ Missing                         |
| ----------------------------------------- | ------------------------------------------- | --------------------------------- |
| [`cuda`](docs/coverage.md#cuda-driver)    | PTX, fatbins, CUBINs, graph replay          | Unified memory, peer copies       |
| [`nvrtc`](docs/coverage.md#nvrtc)         | Compile CUDA C++ to PTX or LTO IR           | CUBIN output                      |
| [`nvjitlink`](docs/coverage.md#nvjitlink) | Link LTO IR and fatbins to CUBIN or PTX     | Archive and object inputs         |
| [`cufftdx`](docs/cufftdx.md)              | Call a complex FFT in a CUDA kernel         | Real FFTs, FP16, thread FFTs      |
| [`mathdx`](docs/mathdx.md)                | Philox, GEMM and Cholesky in a kernel       | Other generators, mixed precision |
| [`cufft`](docs/coverage.md#cufft)         | Real and complex FFTs, 1D to 3D             | In-place real FFTs, FP16, BF16    |
| [`cublas`](docs/coverage.md#cublas)       | Matrix and vector math                      | FP16, BF16, mixed precision       |
| [`cusolver`](docs/coverage.md#cusolver)   | Dense solves, QR, thin SVD                  | Sparse and batched solves         |
| [`cub`](docs/cub.md)                      | Sums, prefix scans, flagged selection       | Sort, segmented operations        |
| [`npp`](docs/npp.md)                      | Signal math, masks, resize, regional labels | Multichannel images, filters      |
| [`nvcomp`](docs/nvcomp.md)                | Batched raw LZ4 on trusted data             | LZ4 frames, other codecs          |
| [`nvml`](docs/nvml.md)                    | GPU identity and read-only telemetry        | Device controls                   |
| [`nvtx`](docs/nvtx.md)                    | Markers and nested thread ranges            | Custom domains and colors         |
| [`curand`](docs/curand.md)                | Philox words, uniform and normal samples    | Other generators, host output     |

**✕ Missing bindings** include CUDA Runtime, cuBLASLt, cuSPARSE, cuDNN, and NCCL.
[cudarc 0.19.10](https://github.com/chelsea0x3b/cudarc/blob/ec1cac71dab29498240704a9e4a264fbbec19495/src/lib.rs#L127-L194) exposes all five. [Full package list](docs/coverage.md#package-coverage)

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

## Tests

- Without CUDA, run `blood test --engine vm` for host checks. Run `blood test --engine vm --fuzz 1024` for more cases.
- For the same host checks with `blood test --engine native`, add the CUDA Toolkit's `lib64` directory to `LIBRARY_PATH` and `LD_LIBRARY_PATH`.
- After you build `parity`, run `sh tests/cpu.sh` to simulate driver failures.
- With an NVIDIA GPU, the CUDA Toolkit, and Python 3.8 or later, run `sh tests/check.sh` for the full suite. See [individual GPU checks](docs/interop.md#run-the-gpu-tests).
- Set `NVCOMP_ROOT` to include the [nvCOMP GPU tests](docs/nvcomp.md#verify). They also use the CPU LZ4 development library.
- Run `sh tests/mathdx/run.sh` without CUDA to check libmathdx error handling. For [cuFFTDx](docs/cufftdx.md) GPU tests, install NumPy and set `MATHDX_LIB_ROOT`. With libmathdx 0.5.0, `sh tests/check.sh` also runs the [device math checks](docs/mathdx.md).

[Apache License 2.0](LICENSE)

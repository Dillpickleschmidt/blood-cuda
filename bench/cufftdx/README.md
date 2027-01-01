# FFT and normalized bin power

On an RTX 5070 Ti, the tuned [device FFT](../../docs/cufftdx.md) and the CUDA C++ template
had similar graph replay times for 256 transforms. The ranges were 4.586 to 4.594 µs and
4.591 to 4.598 µs per batch. The cuFFT callback took 4.869 to 4.872 µs.
With host transfers, the request times for all five methods overlapped.

## Reproduce the test

Use an idle GPU on device 0. Install [Blood](../../README.md#run-a-kernel), Python, NumPy,
the CUDA Toolkit, [libmathdx](https://developer.nvidia.com/libmathdx-downloads),
and the [CUDA C++ headers](https://developer.nvidia.com/cufftdx-downloads).
Set `CUDA_HOME` to the toolkit directory, `MATHDX_LIB_ROOT` to the directory with
`lib/libmathdx.so.0`, and `MATHDX_ROOT` to the directory with `include/cufftdx.hpp`.
Run this command from the repository root.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 bench/cufftdx/run.py --runs 10 --csv results.csv
```

Each batch contains 16 or 256 forward 1,024-point complex FP32 transforms.
All methods compute `(real² + imag²) / 1024²` for each bin. They use the same random input
and [power function](power.cuh). The generated and template versions use the same
[caller kernel](transform.cu). The tuned versions request eight elements per thread
and one FFT per block. The benchmark requires full blocks and no padding.
The [cuFFT plan](../../pkg/cufft/plan.blood) uses patient JIT with a separate power kernel.
The other plan uses a [store callback](magnitude.cu).

## Warm timings

The table below lists microseconds per batch with libmathdx 0.5.0 and cuFFTDx 1.8.0.
Each value is the median of ten process medians. The [raw results](../results/cufftdx-0.5.0-rtx-5070-ti.csv)
include all process medians in nanoseconds. Lower is faster.

| Method               | 16 direct | 16 graph | 16 request | 256 direct | 256 graph | 256 request |
| -------------------- | --------: | -------: | ---------: | ---------: | --------: | ----------: |
| Generated, default   |     1.688 |    1.600 |     23.267 |      4.801 |     4.810 |     131.424 |
| Generated, tuned     |     1.475 |    1.408 |     23.407 |      4.725 |     4.590 |     132.496 |
| C++ template, tuned  |     1.649 |    1.416 |     23.454 |      4.866 |     4.596 |     130.808 |
| cuFFT + power kernel |     2.616 |    2.255 |     23.552 |      6.660 |     6.469 |     132.647 |
| cuFFT store callback |     1.707 |    1.536 |     23.361 |      4.978 |     4.870 |     130.981 |

The [second run](../results/cufftdx-0.3.2-rtx-5070-ti.csv) used libmathdx 0.3.2 and cuFFTDx 1.7.0
from MathDx 26.03. For 256 transforms, graph replay took 4.477 µs with the tuned device function
and 4.481 µs with the matching template. The default layout required 8,192 bytes of shared memory on this version.

The [runner](run.py) rotates the order of the methods and starts a new process with a fresh CUDA cache for each.
The [client](timing.blood) reuses each kernel or plan on one nonblocking stream.
After at least 100 ms of warmup, it alternates direct calls and graph replay for ten samples each.
CUDA events time 32 passes over 32 distinct batches. One graph contains all 32 batches.
These times measure throughput with data on the device.

A request measures host time for one upload from pinned memory, one direct batch, one download
to pinned memory, and a stream wait. It excludes file I/O and CPU staging.
Separate CUDA event measurements gave median upload and download times of 5.39 and 2.56 µs for 16 transforms,
and 73.72 and 36.58 µs for 256. The tuned direct GPU time was about 4% of the 256-transform request time.

## Setup and memory

For 256 transforms, the tuned kernel took 2,212 ms to generate the FFT, 12.3 ms to compile the
caller with NVRTC, 405 ms to link with the nvJitLink cache disabled, and 0.25 ms to load the CUBIN.
The cuFFT plan took 100 ms to create, or 111 ms with the callback. These are medians after context creation.
The separate `nvcc` builds took 4.29 s for the template, 187 ms for the power kernel, and 176 ms for the callback.
Graph capture and instantiation took 0.25 to 0.34 ms across the five medians. The warm timings exclude setup.

For 16 and 256 transforms, the 32 batches use 6 and 96 MiB of device I/O buffers.
The callback uses 8 and 128 MiB because the Blood plan requires the full complex output extent.
The separate power kernel also needs a 128 KiB or 2 MiB intermediate buffer.
Both cuFFT plans reported zero workspace bytes. Each method uses 192 KiB or 3 MiB of pinned memory.
The tuned link read 2,559,652 bytes of LTO IR and produced a 17,822-byte CUBIN.
These counts exclude driver, compiler, and graph allocations.

A separate Nsight Systems trace showed one transform kernel for each generated method,
the template, and the callback. The other plan launched two kernels.
The default layout used 32 threads and 4,224 bytes of shared memory per block. Both tuned kernels used
128 threads, 8,192 bytes of shared memory per block, and 47 registers per thread.

## Checks and versions

The runner checks every output against a NumPy complex128 FFT for direct calls, graph replay, and one request.
Limits are `1e-5` for relative L2 error and `5e-8` for maximum absolute error.
All 200 processes passed. Relative L2 error stayed below `2.55e-7` and maximum absolute error below `5.06e-11`.

Tests used Linux x86-64, an AMD Ryzen 9 7900, an RTX 5070 Ti (SM 120), driver 620.85.02,
Blood 0.0.28, CUDA 13.5 (NVRTC, nvJitLink, and nvcc 13.5.79), cuFFT 12.5.0.65,
MathDx 26.10, Python 3.14.4, and NumPy 2.3.5. Results apply to this workload and device.

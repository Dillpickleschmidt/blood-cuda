# Compare Blood, Rust, and CUDA C++

Run the same FP32 matrix product and real 2D FFT with [Blood](compute.blood),
[Rust with cudarc 0.19.10](cudarc.rs), and [the CUDA C++ runtime](cuda.cpp).
All three call cuBLAS and cuFFT. These timings apply to this workload on one GPU.

## Run the comparison

Use [the Blood build tools](../README.md#run-a-kernel), the CUDA Toolkit, Python 3.10 or later,
G++ with C++17 support, and Rust 1.88 or later with Cargo.
Set `CUDA_HOME` to the toolkit directory or put `nvcc` on `PATH`.
Run this command from the repository root with device 0 idle.

```sh
python3 bench/run.py
```

The [runner](run.py) builds optimized clients in a temporary directory.
It runs all six client orders. Each client starts a new process in each order.
The tables show the **median of six process medians (minimum–maximum)** in microseconds per step.
Lower is faster. Small differences within the ranges can vary between runs.

## Repeated work on the GPU

[CUDA events](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#timing)
measure 4,096 steps at N = 64 or 1,024 at N = 256. The runner divides the elapsed time by the step count.
The events exclude transfers. Each mode has four warm-up batches and four measured batches per size.

| RTX GPU     |   N | Mode   |               Blood |     Rust (`cudarc`) |            CUDA C++ |
| ----------- | --: | ------ | ------------------: | ------------------: | ------------------: |
| 3080 Laptop |  64 | Direct | 10.85 (10.85–10.85) | 10.85 (10.85–10.86) | 10.85 (10.85–10.85) |
| 3080 Laptop |  64 | Graph  |    9.67 (9.64–9.67) |    9.67 (9.64–9.67) |    9.67 (9.64–9.67) |
| 3080 Laptop | 256 | Direct | 16.40 (16.40–16.41) | 16.40 (16.40–16.41) | 16.40 (16.39–16.40) |
| 3080 Laptop | 256 | Graph  | 15.19 (15.19–15.19) | 15.19 (15.17–15.19) | 15.19 (15.17–15.19) |
| 5070 Ti     |  64 | Direct |    7.12 (7.12–7.12) |    7.13 (7.13–7.13) |    7.13 (7.13–7.13) |
| 5070 Ti     |  64 | Graph  |    8.25 (8.24–8.25) |    8.25 (8.24–8.25) |    8.25 (8.24–8.25) |
| 5070 Ti     | 256 | Direct |    9.44 (9.44–9.45) |    9.45 (9.45–9.46) |    9.44 (9.44–9.44) |
| 5070 Ti     | 256 | Graph  | 10.39 (10.38–10.40) | 10.40 (10.39–10.41) | 10.39 (10.39–10.41) |

## One request with transfers

A monotonic host clock measures three uploads from pinned memory, one step, a download to pinned memory,
and a stream wait. Each mode has two warm-up requests and 30 measured requests per size.

| RTX GPU     |   N | Mode   |                  Blood |        Rust (`cudarc`) |               CUDA C++ |
| ----------- | --: | ------ | ---------------------: | ---------------------: | ---------------------: |
| 3080 Laptop |  64 | Direct |    55.66 (52.98–56.96) |    51.12 (50.64–54.20) |    56.35 (56.22–56.57) |
| 3080 Laptop |  64 | Graph  |    60.94 (60.55–61.18) |    58.56 (54.09–61.04) |    59.85 (53.39–60.06) |
| 3080 Laptop | 256 | Direct | 351.72 (351.10–352.21) | 351.97 (351.58–353.30) | 357.94 (351.41–358.74) |
| 3080 Laptop | 256 | Graph  | 354.41 (354.03–354.66) | 354.66 (354.06–355.01) | 354.20 (353.61–354.48) |
| 5070 Ti     |  64 | Direct |    26.40 (24.98–26.51) |    26.31 (20.04–26.37) |    26.21 (26.13–26.27) |
| 5070 Ti     |  64 | Graph  |    30.14 (26.00–33.80) |    30.48 (27.35–33.94) |    30.40 (26.43–34.39) |
| 5070 Ti     | 256 | Direct |    59.50 (59.18–67.27) |    62.31 (61.15–67.62) |    61.84 (60.92–65.88) |
| 5070 Ti     | 256 | Graph  |    64.79 (63.87–66.08) |    63.51 (63.47–64.06) |    63.13 (62.93–63.41) |

## What the clients check

Each client uses one nonblocking stream. It alternates direct calls with replays of the same two
operations in a CUDA graph. All clients enable [cuFFT patient JIT](https://docs.nvidia.com/cuda/cufft/index.html)
before they finalize the plan. Allocation, plan setup, graph capture, host preparation, and validation
are outside both timers.

Each step computes `C += A × B`, then transforms C. A and B contain ones except for a 3 in the
first cell. C starts at zero except for a trial-specific value in the first cell.
This value changes every frequency bin, so a stale result fails the check.
Each client checks every real and imaginary component after each batch or request.

## Test systems

Both systems ran Linux x86-64, driver 620.85.02, CUDA Toolkit 13.5.79, Blood 0.0.28, and Clang 21.1.8.

| GPU                     | CPU            | Rust   | G++    |
| ----------------------- | -------------- | ------ | ------ |
| GeForce RTX 3080 Laptop | Ryzen 9 5900HX | 1.96.0 | 16.2.1 |
| GeForce RTX 5070 Ti     | Ryzen 9 7900   | 1.93.1 | 15.2.0 |

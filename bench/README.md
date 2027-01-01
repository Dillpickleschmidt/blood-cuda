# Compare Blood, Rust, and CUDA C++

Run the same FP32 matrix product and real 2D FFT with [Blood](compute.blood),
[Rust with cudarc 0.19.10](cudarc.rs), and [the CUDA C++ runtime](cuda.cpp).
All three call cuBLAS and cuFFT. Each run uses one GPU. The timings apply to this workload.

## Run the comparison

Use [the Blood build tools](../README.md#run-a-kernel), the CUDA Toolkit, Python 3.10 or later,
G++ with C++17 support, and Rust 1.88 or later with Cargo.
Set `CUDA_HOME` to the toolkit directory or put `nvcc` on `PATH`.
Run this command from the repository root with device 0 idle.

```sh
python3 bench/run.py
```

The [runner](run.py) builds optimized clients in a temporary directory.
It runs all six client orders twice. Each client starts a new process in each order.
The tables show the **median of 12 process medians (minimum–maximum)** in microseconds per step.
Lower is faster. Small differences within the ranges can vary between runs.

## Repeated work on the GPU

[CUDA events](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#timing)
measure 4,096 steps at N = 64 or 1,024 at N = 256. The runner divides the elapsed time by the step count.
The events exclude transfers. Each mode has four warm-up batches and four measured batches per size.

| RTX GPU     |   N | Mode   |               Blood |     Rust (`cudarc`) |            CUDA C++ |
| ----------- | --: | ------ | ------------------: | ------------------: | ------------------: |
| 3080 Laptop |  64 | Direct | 10.84 (10.84–11.02) | 10.85 (10.84–10.85) | 10.84 (10.84–10.85) |
| 3080 Laptop |  64 | Graph  |    9.67 (9.64–9.77) |    9.66 (9.64–9.67) |    9.67 (9.64–9.67) |
| 3080 Laptop | 256 | Direct | 16.39 (16.38–16.40) | 16.40 (16.38–16.41) | 16.39 (16.38–16.40) |
| 3080 Laptop | 256 | Graph  | 15.19 (15.18–15.19) | 15.17 (15.17–15.18) | 15.18 (15.17–15.19) |
| 5070 Ti     |  64 | Direct |    7.12 (7.12–7.12) |    7.13 (7.13–7.13) |    7.13 (7.13–7.13) |
| 5070 Ti     |  64 | Graph  |    8.25 (8.24–8.25) |    8.25 (8.24–8.25) |    8.25 (8.24–8.25) |
| 5070 Ti     | 256 | Direct |    9.44 (9.44–9.45) |    9.45 (9.45–9.46) |    9.44 (9.44–9.44) |
| 5070 Ti     | 256 | Graph  | 10.40 (10.38–10.41) | 10.40 (10.38–10.41) | 10.39 (10.39–10.40) |

## One request with transfers

A monotonic host clock measures three uploads from pinned memory, one step, a download to pinned memory,
and a stream wait. Each mode has two warm-up requests and 30 measured requests per size.
Between requests, all three clients update the input and check the output directly in pinned memory.

| RTX GPU     |   N | Mode   |                  Blood |        Rust (`cudarc`) |               CUDA C++ |
| ----------- | --: | ------ | ---------------------: | ---------------------: | ---------------------: |
| 3080 Laptop |  64 | Direct |    57.06 (53.67–57.66) |    57.51 (53.50–58.18) |    56.55 (50.71–56.78) |
| 3080 Laptop |  64 | Graph  |    60.81 (57.17–61.04) |    56.64 (54.20–61.25) |    55.17 (52.83–60.06) |
| 3080 Laptop | 256 | Direct | 354.59 (350.99–359.09) | 352.16 (351.58–357.73) | 351.57 (350.81–355.70) |
| 3080 Laptop | 256 | Graph  | 354.06 (350.88–354.38) | 354.60 (351.51–355.07) | 354.32 (353.96–354.45) |
| 5070 Ti     |  64 | Direct |    25.87 (19.56–26.55) |    26.19 (19.99–26.36) |    26.19 (25.91–26.26) |
| 5070 Ti     |  64 | Graph  |    26.82 (26.05–31.38) |    27.03 (24.05–31.23) |    30.37 (26.23–34.38) |
| 5070 Ti     | 256 | Direct |    64.64 (61.21–66.60) |    65.03 (59.84–66.42) |    61.93 (61.40–72.41) |
| 5070 Ti     | 256 | Graph  |    63.30 (63.05–64.05) |    63.56 (63.34–64.16) |    63.31 (62.09–69.56) |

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

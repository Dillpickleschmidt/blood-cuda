# CUDA benchmarks

Compare direct calls and graph replay in Blood ([matrix steps](compute.blood) and [FFT groups](fft_groups.blood)),
[Rust with cudarc 0.19.10](cudarc.rs), and [CUDA C++](cuda.cpp). All three use cuBLAS and cuFFT.

- [Dependent steps](#dependent-steps) measure the effect of more work per replay.
- [Independent FFTs](#independent-ffts) compare batching and one or two streams.
- [One request with transfers](#one-request-with-transfers) measures the time until the host has the result.

See the [FFT kernel comparison](cufftdx/README.md) for cuFFTDx, cuFFT plans, and store callbacks.

## Blood, Rust, and CUDA C++

Each mark compares Blood with Rust or CUDA C++ for the same workload, GPU, and mode.
The percentage is `100 × (Blood median / other client median − 1)`.

![Blood compared with Rust and CUDA C++ on two GPUs. Median times were closest for the matrix product and 2D FFT. Requests with transfers varied the most.](client-comparison.png)

## CUDA graph replay

Each cell compares graph replay with direct calls in Blood. Negative values mean replay took less time.
An asterisk marks overlapping time ranges.

![Blood CUDA graph replay compared with direct calls. Replays with 8 or 32 steps and FFTs on two streams took less time on both GPUs. A single step and batched FFTs on one stream took more time on the RTX 5070 Ti.](graph-replay.png)

## Run the comparison

Install the [Blood build tools](../README.md#run-a-kernel), CUDA Toolkit, Python 3.10 or later,
G++ with C++17 support, and Rust 1.88 or later with Cargo.
Set `CUDA_HOME` to the toolkit directory or put `nvcc` on `PATH`.
Run this command from the repository root with device 0 idle.

```sh
python3 bench/run.py
```

The [runner](run.py) builds optimized clients and runs all six client orders twice.
The tables show the median and range of 12 process medians. Lower is faster.
Small differences can come from variation between runs.

Each client alternates direct calls and graph replay. It enables [cuFFT patient JIT](https://docs.nvidia.com/cuda/cufft/index.html).
The reported times exclude allocation, plan setup, capture, the first launch, and result checks.
For graph setup and launch costs with empty kernels, use NVIDIA's [cudaGraphsPerfScaling](https://github.com/NVIDIA/cuda-samples/tree/master/cpp/6_Performance/cudaGraphsPerfScaling).

## Dependent steps

A step computes `C += A × B` in FP32 and transforms C with a real 2D FFT. The next step uses the updated C.
Each trial runs 4,096 steps at 64 × 64 or 1,024 at 256 × 256 on one stream.
**Graph × 8** runs eight steps per replay. The total work stays the same.

[CUDA events](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#timing) measure the stream interval in **µs per step**.
This includes gaps between kernels and excludes transfers.
At each graph depth, each mode has four warm-up trials and four measured trials.
The direct row combines the 12 measured direct trials per process and size.
Each graph row uses four measured trials per process and size.

<details id="steps">
<summary>Show Blood, Rust, and CUDA C++ times in µs per step</summary>

| RTX GPU     | Matrix size | Mode       |               Blood |       Rust (cudarc) |            CUDA C++ |
| ----------- | ----------- | ---------- | ------------------: | ------------------: | ------------------: |
| 3080 Laptop | 64 × 64     | Direct     | 10.91 (10.84–10.93) | 10.91 (10.85–10.93) | 10.91 (10.83–10.93) |
| 3080 Laptop | 64 × 64     | Graph × 1  |    9.69 (9.65–9.70) |    9.69 (9.66–9.71) |    9.69 (9.64–9.70) |
| 3080 Laptop | 64 × 64     | Graph × 8  |    8.90 (8.88–8.91) |    8.90 (8.89–8.92) |    8.90 (8.87–8.97) |
| 3080 Laptop | 64 × 64     | Graph × 32 |    8.83 (8.81–8.84) |    8.84 (8.82–8.85) |    8.83 (8.81–8.84) |
| 3080 Laptop | 256 × 256   | Direct     | 16.50 (16.40–16.51) | 16.50 (16.39–16.53) | 16.50 (16.38–16.53) |
| 3080 Laptop | 256 × 256   | Graph × 1  | 15.20 (15.18–15.28) | 15.20 (15.17–15.28) | 15.21 (15.16–15.27) |
| 3080 Laptop | 256 × 256   | Graph × 8  | 14.49 (14.44–14.55) | 14.48 (14.44–14.56) | 14.48 (14.44–14.55) |
| 3080 Laptop | 256 × 256   | Graph × 32 | 14.41 (14.39–14.49) | 14.41 (14.38–14.49) | 14.41 (14.37–14.48) |
| 5070 Ti     | 64 × 64     | Direct     |    7.15 (7.13–7.16) |    7.16 (7.14–7.17) |    7.15 (7.15–7.16) |
| 5070 Ti     | 64 × 64     | Graph × 1  |    8.25 (8.24–8.25) |    8.25 (8.24–8.25) |    8.25 (8.24–8.25) |
| 5070 Ti     | 64 × 64     | Graph × 8  |    6.67 (6.66–6.68) |    6.70 (6.66–6.71) |    6.68 (6.68–6.69) |
| 5070 Ti     | 64 × 64     | Graph × 32 |    6.56 (6.53–6.56) |    6.58 (6.53–6.59) |    6.57 (6.56–6.58) |
| 5070 Ti     | 256 × 256   | Direct     |    9.48 (9.47–9.48) |    9.48 (9.48–9.49) |    9.48 (9.48–9.48) |
| 5070 Ti     | 256 × 256   | Graph × 1  | 10.41 (10.40–10.43) | 10.41 (10.40–10.42) | 10.41 (10.40–10.43) |
| 5070 Ti     | 256 × 256   | Graph × 8  |    9.22 (9.21–9.22) |    9.22 (9.21–9.22) |    9.22 (9.21–9.22) |
| 5070 Ti     | 256 × 256   | Graph × 32 |    8.96 (8.96–8.96) |    8.96 (8.96–8.96) |    8.96 (8.96–8.96) |

</details>

## Independent FFTs

Times are **µs per 16 real 1,024-point FFTs**. Two independent groups each have eight inputs, a plan, and a graph.
Each graph uses one stream. The two groups share a stream or run on separate streams.
Each graph contains eight single FFT calls or one
[batched cuFFT call](https://docs.nvidia.com/cuda/cufft/index.html).
The direct mode issues the same calls without capture.

Each trial processes the pair of groups 512 times with the same buffers.
With two streams, the second waits for the start event. The first waits for the second before it records the stop event.
Each mode has four warm-up trials and four measured trials. Transfers are outside the events.

<details id="ffts">
<summary>Show Blood, Rust, and CUDA C++ times in µs per 16 FFTs</summary>

| RTX GPU     | Streams and FFTs per call | Mode   |               Blood |       Rust (cudarc) |            CUDA C++ |
| ----------- | ------------------------- | ------ | ------------------: | ------------------: | ------------------: |
| 3080 Laptop | 1 stream, 1 per call      | Direct | 43.11 (42.82–43.16) | 43.02 (42.83–43.14) | 43.13 (42.83–43.18) |
| 3080 Laptop | 1 stream, 1 per call      | Graph  | 32.98 (32.89–33.03) | 33.06 (32.96–33.11) | 32.98 (32.89–33.03) |
| 3080 Laptop | 1 stream, 8 per call      | Direct |    5.39 (5.35–5.40) |    5.40 (5.36–5.42) |    5.39 (5.35–5.42) |
| 3080 Laptop | 1 stream, 8 per call      | Graph  |    5.16 (5.13–5.17) |    5.17 (5.13–5.38) |    5.16 (5.13–5.18) |
| 3080 Laptop | 2 streams, 1 per call     | Direct | 28.32 (28.00–29.67) | 27.62 (27.31–28.15) | 27.74 (27.12–28.89) |
| 3080 Laptop | 2 streams, 1 per call     | Graph  | 16.45 (16.42–16.55) | 16.48 (16.44–16.60) | 16.43 (16.42–16.55) |
| 3080 Laptop | 2 streams, 8 per call     | Direct |    3.63 (3.56–3.76) |    3.58 (3.53–3.66) |    3.56 (3.49–3.64) |
| 3080 Laptop | 2 streams, 8 per call     | Graph  |    3.06 (3.03–3.19) |    3.08 (3.03–3.15) |    3.19 (3.16–3.23) |
| 5070 Ti     | 1 stream, 1 per call      | Direct | 25.87 (25.84–25.88) | 25.99 (25.96–25.99) | 25.87 (25.84–25.88) |
| 5070 Ti     | 1 stream, 1 per call      | Graph  | 24.59 (24.59–24.59) | 24.59 (24.59–24.59) | 24.59 (24.59–24.59) |
| 5070 Ti     | 1 stream, 8 per call      | Direct |    3.25 (3.25–3.26) |    3.26 (3.25–3.27) |    3.25 (3.25–3.26) |
| 5070 Ti     | 1 stream, 8 per call      | Graph  |    4.11 (4.11–4.12) |    4.11 (4.10–4.11) |    4.11 (4.11–4.11) |
| 5070 Ti     | 2 streams, 1 per call     | Direct | 21.84 (21.71–22.38) | 21.46 (21.32–21.67) | 21.36 (21.26–21.64) |
| 5070 Ti     | 2 streams, 1 per call     | Graph  | 12.32 (12.32–12.32) | 12.32 (12.31–12.32) | 12.32 (12.31–12.32) |
| 5070 Ti     | 2 streams, 8 per call     | Direct |    2.78 (2.76–2.87) |    2.76 (2.73–2.78) |    2.72 (2.70–2.75) |
| 5070 Ti     | 2 streams, 8 per call     | Graph  |    2.35 (2.34–2.52) |    2.36 (2.34–2.40) |    2.43 (2.40–2.48) |

</details>

On one stream, batching cut the time more than graph replay on both GPUs.
On the 5070 Ti, graph replay slowed the batched calls on one stream and sped them up on two.

## One request with transfers

Times are **µs per request**. A monotonic host clock measures three uploads from pinned memory, one matrix step,
a download to pinned memory, and the stream wait. The graph contains only the matrix product and FFT.
Each mode has two warm-up requests and 30 measured requests per size.

<details id="requests">
<summary>Show Blood, Rust, and CUDA C++ times in µs per request</summary>

| RTX GPU     | Matrix size | Mode   |                  Blood |          Rust (cudarc) |               CUDA C++ |
| ----------- | ----------- | ------ | ---------------------: | ---------------------: | ---------------------: |
| 3080 Laptop | 64 × 64     | Direct |    57.23 (53.43–58.18) |    56.62 (51.16–58.35) |    56.54 (50.15–57.27) |
| 3080 Laptop | 64 × 64     | Graph  |    60.83 (56.64–61.08) |    56.48 (54.20–61.25) |    58.07 (53.11–60.20) |
| 3080 Laptop | 256 × 256   | Direct | 352.25 (350.99–359.09) | 352.18 (351.58–359.20) | 351.95 (351.09–358.60) |
| 3080 Laptop | 256 × 256   | Graph  | 354.27 (350.88–354.48) | 354.71 (354.13–355.14) | 354.41 (354.13–354.87) |
| 5070 Ti     | 64 × 64     | Direct |    25.84 (19.47–25.91) |    26.24 (19.97–26.41) |    26.19 (26.11–26.29) |
| 5070 Ti     | 64 × 64     | Graph  |    29.78 (26.20–33.48) |    28.37 (25.47–30.29) |    30.39 (26.38–34.45) |
| 5070 Ti     | 256 × 256   | Direct |    63.09 (61.19–66.76) |    61.98 (61.03–66.42) |    64.15 (60.71–66.67) |
| 5070 Ti     | 256 × 256   | Graph  |    63.23 (62.90–64.20) |    63.42 (63.23–64.19) |    63.44 (62.97–63.84) |

</details>

## What the clients check

Each client checks every real and imaginary component after each trial, including warm-ups.
For the matrix tests, A and B contain ones except for a 3 in the first cell.
C starts at zero with a trial-specific bias in the first cell. This bias changes every output bin.
For the independent FFTs, each frame has two impulses. Their amplitudes and positions give a known
spectrum that varies by frame and trial.

## Update the results

On the RTX 3080 Laptop, run `python3 bench/run.py --save bench/results/rtx-3080-laptop.csv`.
On the RTX 5070 Ti, use `bench/results/rtx-5070-ti.csv` instead.
With both CSV files in [results](results), run `python3 bench/report.py` to update both charts and the tables.
Check the [README comparison](../README.md) against the new results.
Only [report.py](report.py) requires Pillow and the DejaVu Sans fonts.

## Test systems

Both systems ran Linux x86-64, driver 620.85.02, CUDA Toolkit 13.5.79, Blood 0.0.28, and Clang 21.1.8.

| GeForce RTX GPU | CPU            | PCIe link | Rust   | G++    |
| --------------- | -------------- | --------- | ------ | ------ |
| 3080 Laptop     | Ryzen 9 5900HX | Gen 3 ×4  | 1.96.0 | 16.2.1 |
| 5070 Ti         | Ryzen 9 7900   | Gen 4 ×16 | 1.93.1 | 15.2.0 |

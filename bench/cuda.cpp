// Measure a matrix product and a real FFT on one stream with the CUDA runtime.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cufft.h>

#define CHECK(expr)                                                            \
  do {                                                                         \
    int code = (expr);                                                         \
    if (code != 0) {                                                           \
      std::fprintf(stderr, "%s failed with %d\n", #expr, code);                \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

using Clock = std::chrono::steady_clock;

void check_spectrum(const cufftComplex *result, int n, int trial, int steps) {
  for (int i = 0; i < n * (n / 2 + 1); ++i) {
    auto value = 4 + 2 * n * ((i < n / 2 + 1) + (i % (n / 2 + 1) == 0)) +
                 (i == 0 ? n * n * n : 0);
    if (result[i].x != float(steps) * (value + 4 * trial) || result[i].y != 0) {
      std::fprintf(stderr, "Mismatch at size %d, trial %d, bin %d\n", n, trial,
                   i);
      std::exit(1);
    }
  }
}

template <typename Step>
cudaGraphExec_t capture(cudaStream_t stream, Step step) {
  step();
  CHECK(cudaStreamSynchronize(stream));
  cudaGraph_t capture;
  cudaGraphExec_t graph;
  CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  step();
  CHECK(cudaStreamEndCapture(stream, &capture));
  CHECK(cudaGraphInstantiate(&graph, capture, 0));
  CHECK(cudaGraphDestroy(capture));
  CHECK(cudaGraphLaunch(graph, stream));
  CHECK(cudaStreamSynchronize(stream));
  return graph;
}

double elapsed_ns(Clock::time_point before, cudaEvent_t start, cudaEvent_t end,
                  int steps) {
  if (steps == 1)
    return std::chrono::duration<double, std::nano>(Clock::now() - before)
        .count();
  float ms;
  CHECK(cudaEventElapsedTime(&ms, start, end));
  return ms * 1e6;
}

template <typename Step, typename Replay>
void dispatch(int trial, int steps, Step step, Replay replay) {
  for (int i = 0; i < steps; ++i) {
    if (trial % 2 == 0)
      step();
    else
      replay();
  }
}

cufftHandle make_fft(cudaStream_t stream, int n) {
  cufftHandle fft;
  size_t workspace;
  CHECK(cufftCreate(&fft));
  CHECK(
      cufftSetPlanPropertyInt64(fft, NVFFT_PLAN_PROPERTY_INT64_PATIENT_JIT, 1));
  CHECK(cufftMakePlan2d(fft, n, n, CUFFT_R2C, &workspace));
  CHECK(cufftSetStream(fft, stream));
  return fft;
}

void measure(cudaStream_t stream, int n, int batch) {
  int bytes = n * n * sizeof(float);
  int output_bytes = n * (n / 2 + 1) * sizeof(cufftComplex);
  float *input, *initial;
  cufftComplex *result;
  CHECK(cudaMallocHost(&input, bytes));
  CHECK(cudaMallocHost(&initial, bytes));
  CHECK(cudaMallocHost(&result, output_bytes));
  std::fill_n(input, n * n, 1);
  input[0] = 3;
  std::fill_n(initial, n * n, 0);
  float *a, *b, *c;
  cufftComplex *output;
  CHECK(cudaMalloc(&a, bytes));
  CHECK(cudaMalloc(&b, bytes));
  CHECK(cudaMalloc(&c, bytes));
  CHECK(cudaMalloc(&output, output_bytes));
  auto upload = [&] {
    CHECK(cudaMemcpyAsync(a, input, bytes, cudaMemcpyHostToDevice, stream));
    CHECK(cudaMemcpyAsync(b, input, bytes, cudaMemcpyHostToDevice, stream));
    CHECK(cudaMemcpyAsync(c, initial, bytes, cudaMemcpyHostToDevice, stream));
  };
  cublasHandle_t blas;
  cudaEvent_t start, end;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&end));
  CHECK(cublasCreate(&blas));
  CHECK(cublasSetStream(blas, stream));
  auto fft = make_fft(stream, n);
  const float one = 1;
  auto step = [&] {
    CHECK(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, a, n, b, n,
                      &one, c, n));
    CHECK(cufftExecR2C(fft, c, output));
  };
  upload();
  auto graph = capture(stream, step);
  for (int trial = 0; trial < 80; ++trial) {
    int steps = trial < 16 ? batch : 1;
    initial[0] = 4 * trial * steps;
    auto before = Clock::now();
    upload();
    if (steps > 1)
      CHECK(cudaEventRecord(start, stream));
    dispatch(trial, steps, step,
             [&] { CHECK(cudaGraphLaunch(graph, stream)); });
    if (steps > 1)
      CHECK(cudaEventRecord(end, stream));
    CHECK(cudaMemcpyAsync(result, output, output_bytes, cudaMemcpyDeviceToHost,
                          stream));
    CHECK(cudaStreamSynchronize(stream));
    auto time = elapsed_ns(before, start, end, steps);
    check_spectrum(result, n, trial, steps);
    std::printf("%d %d %d %.9f\n", n, trial, steps, time);
  }
  CHECK(cudaGraphExecDestroy(graph));
  CHECK(cufftDestroy(fft));
  CHECK(cublasDestroy(blas));
  CHECK(cudaEventDestroy(end));
  CHECK(cudaEventDestroy(start));
  CHECK(cudaFree(output));
  CHECK(cudaFree(c));
  CHECK(cudaFree(b));
  CHECK(cudaFree(a));
  CHECK(cudaFreeHost(result));
  CHECK(cudaFreeHost(initial));
  CHECK(cudaFreeHost(input));
}

int main() {
  cudaStream_t stream;
  CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  measure(stream, 64, 4096);
  measure(stream, 256, 1024);
  CHECK(cudaStreamDestroy(stream));
}

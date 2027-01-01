// Compare direct calls and graph replay with the CUDA runtime.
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
  cudaGraph_t capture;
  cudaGraphExec_t graph;
  CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  step();
  CHECK(cudaStreamEndCapture(stream, &capture));
  CHECK(cudaGraphInstantiate(&graph, capture, 0));
  CHECK(cudaGraphDestroy(capture));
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
void dispatch(int trial, int count, Step step, Replay replay) {
  for (int i = 0; i < count; ++i) {
    if (trial % 2 == 0)
      step();
    else
      replay();
  }
}

cufftHandle make_fft(cudaStream_t stream, int n, int batch = 0) {
  cufftHandle fft;
  size_t workspace;
  CHECK(cufftCreate(&fft));
  CHECK(
      cufftSetPlanPropertyInt64(fft, NVFFT_PLAN_PROPERTY_INT64_PATIENT_JIT, 1));
  if (batch)
    CHECK(cufftMakePlan1d(fft, n, CUFFT_R2C, batch, &workspace));
  else
    CHECK(cufftMakePlan2d(fft, n, n, CUFFT_R2C, &workspace));
  CHECK(cufftSetStream(fft, stream));
  return fft;
}

struct Chain {
  int side;
  int steps;
  int depth;
};

struct Product {
  int n;
  float *a, *b, *c;
  cufftComplex *output;
  cublasHandle_t blas;
  cufftHandle fft;

  Product(cudaStream_t stream, int n) : n(n) {
    CHECK(cudaMalloc(&a, n * n * sizeof(float)));
    CHECK(cudaMalloc(&b, n * n * sizeof(float)));
    CHECK(cudaMalloc(&c, n * n * sizeof(float)));
    CHECK(cudaMalloc(&output, n * (n / 2 + 1) * sizeof(cufftComplex)));
    CHECK(cublasCreate(&blas));
    CHECK(cublasSetStream(blas, stream));
    fft = make_fft(stream, n);
  }

  Product(const Product &) = delete;
  Product &operator=(const Product &) = delete;

  ~Product() {
    CHECK(cufftDestroy(fft));
    CHECK(cublasDestroy(blas));
    CHECK(cudaFree(output));
    CHECK(cudaFree(c));
    CHECK(cudaFree(b));
    CHECK(cudaFree(a));
  }

  void step() const {
    const float one = 1;
    CHECK(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, a, n, b, n,
                      &one, c, n));
    CHECK(cufftExecR2C(fft, c, output));
  }
};

void measure(cudaStream_t stream, Chain chain) {
  const int n = chain.side;
  const int depth = chain.depth;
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
  Product product(stream, n);
  auto upload = [&] {
    CHECK(cudaMemcpyAsync(product.a, input, bytes, cudaMemcpyHostToDevice,
                          stream));
    CHECK(cudaMemcpyAsync(product.b, input, bytes, cudaMemcpyHostToDevice,
                          stream));
    CHECK(cudaMemcpyAsync(product.c, initial, bytes, cudaMemcpyHostToDevice,
                          stream));
  };
  cudaEvent_t start, end;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&end));
  upload();
  product.step();
  CHECK(cudaStreamSynchronize(stream));
  auto group = [&] {
    for (int i = 0; i < depth; ++i)
      product.step();
  };
  auto graph = capture(stream, group);
  CHECK(cudaGraphLaunch(graph, stream));
  CHECK(cudaStreamSynchronize(stream));
  int trials = depth == 1 ? 80 : 16;
  for (int trial = 0; trial < trials; ++trial) {
    int steps = trial < 16 ? chain.steps : 1;
    initial[0] = 4 * trial * steps;
    auto before = Clock::now();
    upload();
    if (steps > 1)
      CHECK(cudaEventRecord(start, stream));
    dispatch(trial, steps / depth, group,
             [&] { CHECK(cudaGraphLaunch(graph, stream)); });
    if (steps > 1)
      CHECK(cudaEventRecord(end, stream));
    CHECK(cudaMemcpyAsync(result, product.output, output_bytes,
                          cudaMemcpyDeviceToHost, stream));
    CHECK(cudaStreamSynchronize(stream));
    auto time = elapsed_ns(before, start, end, steps);
    check_spectrum(result, n, trial, steps);
    std::printf("chain %d %d %d %d %.9f\n", n, depth, trial, steps, time);
  }
  CHECK(cudaGraphExecDestroy(graph));
  CHECK(cudaEventDestroy(end));
  CHECK(cudaEventDestroy(start));
  CHECK(cudaFreeHost(result));
  CHECK(cudaFreeHost(initial));
  CHECK(cudaFreeHost(input));
}

constexpr int frames = 8, samples = 1024, bins = samples / 2 + 1, pairs = 512;

void check_frames(const cufftComplex *result, int trial) {
  constexpr cufftComplex phase[] = {{1, 0}, {0, -1}, {-1, 0}, {0, 1}};
  for (int frame = 0; frame < 2 * frames; ++frame) {
    float amplitude = trial * 2 * frames + frame + 1;
    for (int bin = 0; bin < bins; ++bin) {
      auto v = result[frame * bins + bin];
      if (v.x != amplitude + phase[bin % 4].x || v.y != phase[bin % 4].y) {
        std::fprintf(stderr, "Mismatch at trial %d, frame %d, bin %d\n", trial,
                     frame, bin);
        std::exit(1);
      }
    }
  }
}

void fft_groups(cudaStream_t first, cudaStream_t second, int batch) {
  float input[2 * frames * samples]{};
  cufftComplex result[2 * frames * bins];
  float *src;
  cufftComplex *dst;
  CHECK(cudaMalloc(&src, sizeof(input)));
  CHECK(cudaMalloc(&dst, sizeof(result)));
  auto left = make_fft(first, samples, batch);
  auto right = make_fft(second, samples, batch);
  auto transform = [&](cufftHandle fft, int offset) {
    for (int i = offset; i < offset + frames; i += batch)
      CHECK(cufftExecR2C(fft, src + i * samples, dst + i * bins));
  };
  auto a = capture(first, [&] { transform(left, 0); });
  auto b = capture(second, [&] { transform(right, frames); });
  cudaEvent_t start, done, end;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&done));
  CHECK(cudaEventCreate(&end));
  for (int trial = 0; trial < 16; ++trial) {
    for (int frame = 0; frame < 2 * frames; ++frame) {
      input[frame * samples] = trial * 2 * frames + frame + 1;
      input[frame * samples + samples / 4] = 1;
    }
    CHECK(cudaMemcpyAsync(src, input, sizeof(input), cudaMemcpyHostToDevice,
                          first));
    CHECK(cudaStreamSynchronize(first));
    CHECK(cudaEventRecord(start, first));
    CHECK(cudaStreamWaitEvent(second, start));
    dispatch(
        trial, pairs,
        [&] {
          transform(left, 0);
          transform(right, frames);
        },
        [&] {
          CHECK(cudaGraphLaunch(a, first));
          CHECK(cudaGraphLaunch(b, second));
        });
    CHECK(cudaEventRecord(done, second));
    CHECK(cudaStreamWaitEvent(first, done));
    CHECK(cudaEventRecord(end, first));
    CHECK(cudaStreamSynchronize(first));
    float ms;
    CHECK(cudaEventElapsedTime(&ms, start, end));
    CHECK(cudaMemcpy(result, dst, sizeof(result), cudaMemcpyDeviceToHost));
    check_frames(result, trial);
    std::printf("fft %d %d %d %d %.9f\n", first == second ? 1 : 2, batch, trial,
                pairs, ms * 1e6);
  }
  CHECK(cudaEventDestroy(end));
  CHECK(cudaEventDestroy(done));
  CHECK(cudaEventDestroy(start));
  CHECK(cudaGraphExecDestroy(b));
  CHECK(cudaGraphExecDestroy(a));
  CHECK(cufftDestroy(right));
  CHECK(cufftDestroy(left));
  CHECK(cudaFree(dst));
  CHECK(cudaFree(src));
}

int main() {
  cudaStream_t stream;
  CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  for (auto chain : {Chain{64, 4096, 1}, Chain{256, 1024, 1}}) {
    for (int depth : {1, 8, 32}) {
      chain.depth = depth;
      measure(stream, chain);
    }
  }
  cudaStream_t other;
  CHECK(cudaStreamCreateWithFlags(&other, cudaStreamNonBlocking));
  for (auto second : {stream, other})
    for (int batch : {1, frames})
      fft_groups(stream, second, batch);
  CHECK(cudaStreamDestroy(other));
  CHECK(cudaStreamDestroy(stream));
}

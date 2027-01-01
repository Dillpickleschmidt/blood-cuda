// Use the same kernel for the template and the generated device function.
#include "fft.cuh"
#include "power.cuh"

static_assert(FFT::elements_per_thread * FFT::stride == 1024);
static_assert(16 % FFT::ffts_per_block == 0);

extern "C" __global__ void transform(const float2* input, float* output) {
    extern __shared__ __align__(16) char scratch[];
    FFT::value_type data[FFT::storage_size];
    unsigned row = FFT::ffts_per_block == 1 ? blockIdx.x
                                           : blockIdx.x * FFT::ffts_per_block + threadIdx.y;
    unsigned base = row * 1024 + threadIdx.x;
    #pragma unroll
    for (unsigned i = 0; i < FFT::elements_per_thread; ++i) {
        float2 value = input[base + i * FFT::stride];
        data[i] = FFT::value_type{value.x, value.y};
    }
    FFT().execute(data, scratch);
    #pragma unroll
    for (unsigned i = 0; i < FFT::elements_per_thread; ++i) {
        output[base + i * FFT::stride] = power(data[i].x, data[i].y);
    }
}

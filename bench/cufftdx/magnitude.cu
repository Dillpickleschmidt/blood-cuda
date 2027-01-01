// Compute normalized bin power after cuFFT or in its store callback.
#include "power.cuh"

#ifdef STORE_CALLBACK
#include <cufft.h>

__device__ void store_power(void* output, unsigned long long offset, cufftComplex value, void*, void*) {
    static_cast<float*>(output)[offset] = power(value.x, value.y);
}
#else
extern "C" __global__ void magnitude(const float2* input, float* output) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    float2 value = input[i];
    output[i] = power(value.x, value.y);
}
#endif

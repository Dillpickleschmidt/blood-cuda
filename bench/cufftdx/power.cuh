// Compute normalized power for one 1024-point FFT bin.
__device__ __forceinline__ float power(float x, float y) {
    return (x * x + y * y) / (1024.f * 1024.f);
}

/** Scale the complex input by the factor in the callback data. */
#include <cufft.h>

__device__ cufftComplex scale(void *input, unsigned long long offset, void *info, void *) {
    const auto point = static_cast<cufftComplex *>(input)[offset];
    const float factor = *static_cast<float *>(info);
    return make_cuFloatComplex(point.x * factor, point.y * factor);
}

__device__ cufftDoubleComplex scale64(void *input, unsigned long long offset, void *info, void *) {
    const auto point = static_cast<cufftDoubleComplex *>(input)[offset];
    const double factor = *static_cast<double *>(info);
    return make_cuDoubleComplex(point.x * factor, point.y * factor);
}

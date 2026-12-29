// Multiply the output of each transform by two.
#include <cufft.h>

__device__ void twice(void *output, unsigned long long offset, cufftComplex point, void *, void *) {
    static_cast<cufftComplex *>(output)[offset] = make_cuFloatComplex(2 * point.x, 2 * point.y);
}

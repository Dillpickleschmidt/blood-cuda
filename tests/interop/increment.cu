/** Exercise the device pointer and scalar parameters in an nvcc fatbin. */
extern "C" __global__ void increment(unsigned *value, unsigned delta) {
    *value += delta;
}

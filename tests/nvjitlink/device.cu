/** Supply the device function in a relocatable fatbin. */
extern "C" __device__ float transform(unsigned index) {
    return 3 * index + 2;
}

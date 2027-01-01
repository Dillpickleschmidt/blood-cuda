// Supply the template FFT and its launch requirements for the C++ reference.
#include <cufftdx.hpp>

using FFT = decltype(cufftdx::Block() + cufftdx::Size<1024>() +
                     cufftdx::Type<cufftdx::fft_type::c2c>() +
                     cufftdx::Direction<cufftdx::fft_direction::forward>() +
                     cufftdx::Precision<float>() + cufftdx::SM<TARGET_SM>() +
                     cufftdx::ElementsPerThread<8>() + cufftdx::FFTsPerBlock<1>());
static_assert(!FFT::requires_workspace);

extern "C" __global__ void describe(unsigned* out) {
    out[0] = FFT::block_dim.x;
    out[1] = FFT::block_dim.y;
    out[2] = FFT::block_dim.z;
    out[3] = FFT::shared_memory_size;
}

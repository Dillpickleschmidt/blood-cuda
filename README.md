# blood-cuda

Run PTX and nvcc fatbin kernels from [Blood](https://github.com/anomalyco/blood) on Linux x86-64.
The core package loads the NVIDIA driver at runtime. The optional NVRTC and math packages link to their CUDA Toolkit libraries.

## Build the example

Install [Blood 0.0.28](https://github.com/anomalyco/blood/releases/tag/v0.0.28),
Clang 16 or later, and a C compiler available as `cc`.
If your default Clang is older, set `BLOOD_CC` to the newer compiler.

```sh
git clone https://github.com/Dillpickleschmidt/blood-cuda.git
cd blood-cuda
blood build parity.main -o parity
sh tests/cpu.sh
```

The [CPU test](tests/cpu.sh) uses a simulated driver to check calls and cleanup after errors.
You can run it without a GPU.

## Run on an NVIDIA GPU

Use a GPU with compute capability 7.5 or later and a driver that supports PTX 7.0.
Run [`./parity`](examples/parity/main.blood) to compare GPU and CPU results.
Exit code `77` means the process cannot load `libcuda.so.1`. For exit code `1`, check the error on stderr.

## Use CUDA in your project

- [Add the package, allocate buffers, and launch a kernel](docs/usage.md).
- [Compile CUDA C++ at runtime with NVRTC](docs/usage.md#compile-cuda-c-with-nvrtc).
- [Coordinate streams, replay CUDA graphs, and release memory safely](docs/streams.md).
- [Use pinned memory, native code, cuFFT, cuBLAS, and cuSOLVER](docs/interop.md).
- [Run a generated projection](docs/projections.md) with `incantation.ptx`.

## Run the tests

Run `sh tests/check.sh` for the compiler checks and GPU tests, including graph replay.
You need the CUDA Toolkit and Python 3.8 or later on Linux.
See [GPU tests](docs/interop.md#run-the-gpu-tests) to run one suite with Compute Sanitizer.

[Apache License 2.0](LICENSE)

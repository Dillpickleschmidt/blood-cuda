# blood-cuda

Run PTX and nvcc fatbin kernels from [Blood](https://github.com/anomalyco/blood) on Linux x86-64.
The core package loads the NVIDIA driver at runtime. Only the optional math packages require their NVIDIA libraries.

## Try the example without a GPU

Install [Blood 0.0.28](https://github.com/anomalyco/blood/releases/tag/v0.0.28),
Clang 16 or later, and a C compiler available as `cc`.
If your default Clang is older, set `BLOOD_CC` to the newer compiler.

```sh
git clone https://github.com/Dillpickleschmidt/blood-cuda.git
cd blood-cuda
blood build parity.main -o parity
sh tests/cpu.sh
```

The [CPU test](tests/cpu.sh) runs the [same example](examples/parity/main.blood) twice with a test driver.
Both lines below indicate success. The second run simulates a synchronization failure.

```text
CUDA results match CPU
CUDA driver status 700
```

## Run on an NVIDIA GPU

Use a GPU with compute capability 7.5 or later and a driver that supports PTX 7.0.
Run `./parity` to compare two GPU kernels with the CPU result.
Exit code `77` means the process cannot load `libcuda.so.1`. For exit code `1`, check the error on stderr.

## Use CUDA in your project

- [Add the package, allocate buffers, and launch a kernel](docs/usage.md).
- [Coordinate streams and release memory safely](docs/streams.md).
- [Use pinned memory, native code, cuFFT, cuBLAS, and cuSOLVER](docs/interop.md).
- [Run a generated projection](docs/projections.md) with `incantation.ptx`.
- [Benchmark Qwen3-0.6B](tests/qwen/README.md) against Transformers.

Run `blood check && blood lint && blood test` for the offline workspace checks.
See [GPU tests](docs/interop.md#run-the-gpu-tests) for the optional packages.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).

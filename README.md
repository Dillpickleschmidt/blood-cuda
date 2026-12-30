# blood-cuda

Run PTX and nvcc fatbin kernels from [Blood](https://github.com/anomalyco/blood) on Linux x86-64.
The `cuda` package loads the NVIDIA driver (`libcuda.so.1`) at runtime.
You can build and test without a GPU or the CUDA Toolkit.

## Try it on a CPU

Install [Blood 0.0.27](https://github.com/anomalyco/blood/releases/tag/v0.0.27),
Clang 16+ and a C compiler available as `cc`. If your default Clang is older,
set `BLOOD_CC` to the path of the newer compiler.

```sh
git clone https://github.com/Dillpickleschmidt/blood-cuda.git
cd blood-cuda
blood build parity.main -o parity
sh tests/cpu.sh
```

The script runs the [parity example](examples/parity/main.blood) twice
against a temporary C test driver. A passing run exits with 0 and prints both lines.

```text
CUDA results match CPU
CUDA driver status 700
```

The second run deliberately fails synchronization to check error handling.
To run the rest of the checks from the repository root, use
`blood check && blood lint && blood test`.

## Run on an NVIDIA GPU

With compute capability 7.5+ and a driver supporting PTX 7.0, run the same
binary directly from the repository root.

```sh
./parity
```

The first kernel doubles four floats using a packed pointer argument.
The second reads that pointer from a module global and negates the results.
The example compares every value with the CPU calculation.

| Exit | Meaning                                                                                |
| ---- | -------------------------------------------------------------------------------------- |
| 0    | `CUDA results match CPU`                                                               |
| 77   | `libcuda.so.1` is unavailable. Check that the NVIDIA driver is visible to the process. |
| 1    | Setup, launch or comparison failed. Check the error printed to stderr.                 |

## Launch a kernel in Blood

For the example's `double_values` entry, you can replace the manual argument
packing and first `cuda.launch` call with a typed dispatch. Each thread handles
one float, so the block must match the four-element buffer.

```blood
let shape = cuda.Launch { grid_x: 1, block_x: 4 }
cuda.dispatch(ctx, twice, shape, [.Device(buffer)])?
```

Keep `ptr` for the second kernel's `cuda.write_global` call and synchronize
before reading the result.

## Check a kernel layout

Bind the parameter types once before a loop. For the same `double_values`
entry, use the bound kernel for each launch.

```blood
let checked = cuda.bind(ctx, twice, [.Device])?
checked.dispatch(ctx, shape, [.Device(buffer)])?
```

`cuda.bind` checks the parameter count, offsets and sizes against the driver.
CUDA cannot distinguish `U32` from `F32` or `Device` from `U64`. Use the
types in the kernel declaration. Each call to `checked.dispatch` or
`checked.dispatch_on` checks the arguments against your declaration without
another layout query. A mismatch returns `BadLaunch`.

If the driver lacks `cuFuncGetParamCount` or `cuFuncGetParamInfo`, binding
returns `MissingSymbol`. You can still use `cuda.dispatch` and
`cuda.dispatch_on` without layout checks, or pass raw bytes to `cuda.launch`.

Run `blood run layout.main` on a GPU with both driver functions to
[test the layout checks](tests/layout/main.blood).

## Guides

- [Add CUDA to a Blood app](docs/usage.md) and manage contexts, buffers and kernel arguments.
- [Coordinate streams](docs/streams.md) with pinned transfers and events.
- [Use native code, cuFFT, cuBLAS, and cuSOLVER](docs/interop.md) with scoped memory access.
- [Run a generated projection](docs/projections.md) with `incantation.ptx`.
- [Benchmark Qwen3-0.6B](tests/qwen/README.md) against Transformers.
- [Compare related libraries](docs/usage.md#related-libraries).

## License

Licensed under the [Apache License, Version 2.0](LICENSE).

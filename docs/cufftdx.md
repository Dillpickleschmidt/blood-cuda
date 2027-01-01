# Call an FFT inside a CUDA kernel

Use [`cufftdx`](../pkg/cufftdx) for a 1D complex FFT in a kernel that you supply.
The [example](../examples/device_fft/main.blood) scales each bin before it writes the output.
For a host plan, a real transform, or a load or store callback, use [cuFFT](interop.md#run-cufft).

## Run the example

Install the CUDA Toolkit and the [libmathdx shared library](https://developer.nvidia.com/libmathdx-downloads).
Set `CUDA_HOME` and `MATHDX_LIB_ROOT` to their installation directories.
The package loads `libmathdx.so.0` only when you use it. It accepts versions 0.3.2 and 0.5.0.
The [C API](https://docs.nvidia.com/cuda/libmathdx/c_api_guide.html) is in alpha.
The shared memory parameter type is `char*` in 0.3.2 and `void*` in 0.5.0.

```sh
export LIBRARY_PATH="$CUDA_HOME/lib64${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$MATHDX_LIB_ROOT/lib:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
blood build device_fft.main --release -o device_fft
./device_fft
```

The example uses [NVRTC and nvJitLink](usage.md#link-device-code). It needs no C++ MathDx headers.
See the [package dependencies](../examples/device_fft/kernel/package.blood).

## Choose a transform

Provide `cufftdx.Library` with the other services. Get the target from the device that will run the kernel.

```blood
let target = cufftdx.Target.from_device(cuda.device_info(0)?)
let spec = cufftdx.Spec { size: 1024, target }
let req = cufftdx.query(spec)?
let traits = req.traits()
let shape = req.launch(batch)?
```

The target includes the device limit for shared memory after opt-in. If the caller uses additional
shared memory, reduce `target.max_shared_bytes`. The default is a forward FP32 transform.
Use `direction: .Inverse` for the inverse and `precision: .Double` for FP64.
Both directions return unscaled values.
To select a layout, set `elements_per_thread: .Some(8)`, `ffts_per_block: .Some(1)`, or both.
Query each layout. A size that works on one device or library version can fail on another.

`query` returns the requirements without code generation. If you already know the transform,
call `cufftdx.generate(spec)` directly. Its `requirements()` and `lto_ir()` refer to the same device function.
The result owns the code. It has no live native descriptor.

## Link and launch

1. Use `let req = code.requirements()` after `let code = cufftdx.generate(spec)?`. Pass `req.cuda_header()?` as an NVRTC header.
   It declares the symbol from `req.symbol()` and defines the CUDA C++ type `FFT`.
   For multiple transforms, pass a distinct C++ type name to `req.cuda_header("MyFFT")?`.
   The header reserves the namespace `blood_cufftdx_detail`.
2. In the [caller kernel](../examples/device_fft/kernel/kernel.blood), allocate
   `FFT::value_type data[FFT::storage_size]` per thread. `FFT::value_type` is `float2` for FP32 and `double2` for FP64.
   Reserve `traits.shared_bytes` per block in dynamic shared memory with 16-byte alignment.
   The caller needs no global workspace. [libmathdx embeds the Bluestein workspace](https://docs.nvidia.com/cuda/libmathdx/cufftdx.html)
   for supported sizes that need one.
3. Use `threadIdx.y` for the FFT within the block. Each thread processes
   `FFT::elements_per_thread` values at indices `threadIdx.x + i * FFT::stride`.
   Zero the unused inputs. Guard loads and stores against the transform size and the batch count.
   **Every thread in the block must call `FFT::execute(data, scratch)`.**
   Synchronize the block before you reuse the shared memory.
4. Compile the caller with `nvrtc.compile_lto`. Link the two IR inputs with `nvjitlink.link`.
   Load the image in the current context. Look up and bind the caller kernel.
   If a kernel needs extra dynamic shared memory, call `cuda.set_max_dynamic_shared_bytes` before launch or graph capture.
   Include any extra dynamic shared memory in the launch size. The device must support the total.
5. Reuse the bound kernel for [stream dispatch and graph replay](streams.md#replay-a-cuda-graph).
   Keep the same context current. Keep the buffers live until the stream finishes, including on error.

`Unavailable`, `MissingSymbol`, and `IncompatibleVersion` identify library setup errors.
`Unsupported` means the library has no implementation or the block exceeds its thread or shared memory limit.
`Status` carries the failed operation, native status, and available message.

## Verify the result

Run `sh tests/mathdx/run.sh` to check failures and cleanup without a GPU or toolkit.
The [GPU test](../tests/cufftdx/main.blood) requires Python and NumPy.
It checks one direct launch and two graph replays with different data against a complex128 reference.
The [round-trip test](../tests/cufftdx/round_trip.blood) calls a forward and an inverse FFT in one kernel.
It checks that each output equals the input times the transform size.
Both the relative L2 error and the peak error divided by the largest reference magnitude
must be at most `1e-5` for FP32 and `1e-12` for FP64.
On the RTX 5070 Ti, libmathdx 0.3.2 rejected a 1,019-point FFT. Version 0.5.0 supported it
with 2,048 storage slots per FFT. Use the queried size and stride to guard the padded entries.

```sh
sh tests/cufftdx/run.sh
sh tests/cufftdx/run.sh compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1
```

See [measured configurations and timings](../bench/cufftdx/README.md).

# Mark work with NVTX

Use [NVTX3](https://nvidia.github.io/NVTX/) to show CPU work on the [Nsight Systems timeline](https://docs.nvidia.com/nsight-systems/UserGuide/index.html).
A range around a CUDA launch measures the host call. Use the GPU timeline for kernel times.

Add `Dep { name: "nvtx", caps: [], allow_ffi: true }` to your package.
Build the adapter with the CUDA Toolkit headers. The program needs no CUDA context or NVTX shared library.

```sh
sh tools/build-native.sh nvtx build
export LIBRARY_PATH="$PWD/build${LIBRARY_PATH:+:$LIBRARY_PATH}"
blood build app.main --release -o build/app
```

Use a C string literal for a fixed label. For a dynamic label, use `std.ffi.CStr.from_str` within a `std.mem.Arena` scope.

```blood
pub fn main() {
	provide { nvtx.Library } {
		nvtx.with_range(c"batch") {
			nvtx.mark(c"start")
		}
	}
}
```

Keep the callback on one thread. The range closes before the callback result or failure reaches the caller.
Each thread has its own stack of ranges in the default NVTX domain.

Run `sh tests/nvtx/run.sh` without a profiler.
Set `NVTX_CHECK_NSYS=1` to check the [nested ranges](../tests/nvtx/main.blood) in a recorded trace.

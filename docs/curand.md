# Generate random samples on a CUDA stream

Use the [cuRAND host interface](https://docs.nvidia.com/cuda/curand/host-api-overview.html)
to fill device buffers with Philox4x32-10. For random numbers inside a kernel,
see [cuRANDDx](mathdx.md#philox).

Add [`cuda` and `curand`](../tests/curand/package.blood) to the client.
Grant both packages FFI access. Only clients that use `curand` link `libcurand`.
Provide `std.Unsafe`, `cuda.Driver`, and `curand.Library`.

```blood
let words = cuda.allocate_typed<u32>(mut ctx, 1024)?
defer cuda.free(mut ctx, words.raw())?
let samples = cuda.allocate_typed<f32>(mut ctx, 1024)?
defer cuda.free(mut ctx, samples.raw())?
curand.with_philox(cuda.on(ctx, queue), 42, 0) { rng =>
    rng.bits(words)?
    rng.uniform(samples.slice(0, 512)?)?
    rng.normal(samples.slice(512, 512)?, 0.0f32, 1.0f32)?
}?
```

`bits` writes `u32` words. `uniform` writes `f32` or `f64` values in `(0, 1]`.
`normal` takes a mean and standard deviation at the output precision.
All views must be nonempty. Normal samples come in pairs. An invalid count
returns `curand.Error.InvalidLength`. Native errors retain the cuRAND status code.

The scope sets the `u64` seed and offset once. Each draw advances the generator.
To reproduce a sequence, use the same cuRAND version, seed, offset, and sequence
of calls with the same sizes. Keep the context current and reserve each output
for this stream. The scope waits for the stream before destroying the generator.

For [graph replay](streams.md#replay-a-cuda-graph), open the generator before
capture on the same nonblocking stream. Finish all replays inside the generator
scope. Each replay advances the sequence.

Run `sh tests/toolkit.sh curand` to check [the example operations](../tests/curand/main.blood).

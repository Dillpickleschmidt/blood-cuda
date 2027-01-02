# Reduce, scan, and select device data

Use [CUB](https://nvidia.github.io/cccl/unstable/cub/) with `cuda.DeviceView<f32>` or `cuda.DeviceView<u32>`.
Add [the dependencies](../tests/cub/package.blood) and provide `std.Unsafe`, `cuda.Driver`, and `cub.Library`.
[Build the adapter](interop.md#build-a-native-adapter) with the CUDA Toolkit CCCL headers.
The package links `blood_cub`, `cudart`, and `stdc++`.

## Run a batch

Each plan queries CUB for the required scratch space on one stream.
If you need to allocate scratch, read the size in a separate scope first.
Use one plan for all calls in the batch. Each call queues work on the stream.

```blood
let bytes = cuda.with_native_stream(ctx, queue) { stream =>
    cub.sum<f32>(stream, .Reduce, count)?.scratch_bytes()
}?
let scratch = cuda.allocate(mut ctx, bytes)?
defer cuda.free(mut ctx, scratch)?

cuda.with_native_stream(ctx, queue) { stream =>
    let sum = cub.sum<f32>(stream, .Reduce, count)?
    sum.run(first, first_total, scratch)?
    sum.run(second, second_total, scratch)?
}?
```

The plans borrow the stream. Open the [native stream scope](interop.md#submit-native-work) outside graph capture.
The scope waits for the stream when it closes. See [direct calls and graph replay](../tests/cub).

## Choose an operation

- [Reduce](https://nvidia.github.io/cccl/unstable/cub/api/structcub_1_1DeviceReduce.html) with `cub.sum<T>(stream, .Reduce, count)`. The result occupies one element on the GPU.
- Use `cub.extremum<T>(stream, .Min, count)` or `.Max` to write one value to a device view. Use `cub.arg_extremum<T>` to get the value and its first zero-based index.
- [Scan](https://nvidia.github.io/cccl/unstable/cub/api/structcub_1_1DeviceScan.html) with `.InclusiveScan` or `.ExclusiveScan`. The first includes the current item. The second starts at zero. The low bits of floating-point scans can vary between runs.
- [Select](https://nvidia.github.io/cccl/unstable/cub/api/structcub_1_1DeviceSelect.html) with `cub.select_flagged<T>(stream, count)`. Each nonzero `u8` flag selects an item. CUB preserves the input order and writes a `u64` count on the GPU. Allow space for all items, even if you expect few matches.

```blood
let select = cub.select_flagged<u32>(stream, count)?
let input = cub.FlaggedInput { values, flags }
let output = cub.SelectOutput { values: matches, count: selected }
select.run(input, output, scratch)?
```

For an indexed maximum, supply a one-element `value` view of the input type
and a separate `cuda.DeviceView<u64>` for `index`. Get the scratch size from
the indexed plan before capture.

```blood
let peak = cub.arg_extremum<f32>(stream, .Max, count)?
peak.run(values, cub.ArgOutput { value, index }, scratch)?
```

For finite inputs, a tie gives the first index. The adapter passes NaNs and
infinities to CUB without filtering. Use a positive count up to
`cub.MAX_SUM_COUNT` for reductions and scans, or `cub.MAX_SELECT_COUNT` for selection.
Allocate at least `plan.scratch_bytes()` bytes, aligned to `cub.SCRATCH_ALIGNMENT` (256 bytes).
The query returns at least one byte. You can share scratch between successive calls on the same stream.

Keep the active output and scratch ranges separate from each other and the inputs.
Scans also permit input and output at the same address.
The package checks the current context, buffer lifetime, capacity, alignment, and overlap before dispatch.
CUDA Runtime errors return `cub.Error.Status(code)`.

Run `sh tests/toolkit.sh cub` to check both types against CPU results.

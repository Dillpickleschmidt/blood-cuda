# Process signals and images on a CUDA stream

Use [NVIDIA Performance Primitives](https://docs.nvidia.com/cuda/npp/index.html) (NPP) 13 with the [package dependencies](../tests/npp/package.blood).
Provide `std.Unsafe`, `cuda.Driver`, and `npp.Library`. The package links directly to the NPP libraries in the [CUDA Toolkit](interop.md#run-the-gpu-tests).

Call `npp.context(stream)` once per batch, before graph capture.
It reads the device properties and stream flags, checks the NPP major version, and borrows the stream.
Each operation uses the NPP `_Ctx` entry point and checks that the CUDA context is current.

```blood
cuda.with_native_stream(ctx, queue) { stream =>
    let batch = npp.context(stream)?
    let rule = npp.Threshold { op: .Less, level: 0.0f32, replacement: 0.0f32 }
    let product = npp.mul_f32(batch, a, b, temp)?
    if product is .Warning(code) { fail .UnexpectedWarning(code) }
    let result = npp.threshold_replace_f32(batch, temp, output, rule)?
    if result is .Warning(code) { fail .UnexpectedWarning(code) }
}?
```

The example treats each warning as an application error.
Operations return `npp.Outcome.Ok` or `.Warning(code)`. A negative code fails with `npp.Error.Status(code)`.
The [stream scope](interop.md#submit-native-work) waits for queued work when it closes.

## Signals

Use nonempty `cuda.DeviceView<f32>` buffers of the same length.
Keep each output separate from the inputs.

- [Multiply](https://docs.nvidia.com/cuda/npp/signal_arithmetic_and_logical_operations.html) two signals with `mul_f32` or apply a scale factor with `mul_const_f32`.
- Use `threshold_replace_f32` to replace samples below or above a level. Samples at the level stay unchanged.

## Images

Use `npp.image(data, spec)?` with a single channel of `u8` pixels or `u32` labels.
Set positive dimensions in `npp.ImageSpec`. The default `stride_bytes` of zero packs the rows together.
An explicit stride must fit a row and contain a whole number of pixels.
The view ends at the last pixel of the last row. The input and output spans must be separate.

- `abs_diff_u8` writes the absolute difference between corresponding pixels.
- `compare_const_u8` writes 255 for each match and zero elsewhere.
- `resize_u8` uses NPP for `.Nearest` and `.Linear` interpolation. Downscaled pixel values can differ between NPP 13 releases.
  The other operations require equal dimensions.

## Label connected regions

[LabelMarkersUF](https://docs.nvidia.com/cuda/npp/image_filtering_functions.html#label-markersuf) labels adjacent pixels of equal value, including zeros.
Marker IDs can have gaps. Use `.FourWay` for shared edges or `.EightWay` to include diagonal neighbors.

```blood
let options = npp.Components { connectivity: .FourWay, scratch }
let outcome = npp.label_markers_uf(batch, image, labels, options)?
```

Use a linear allocation for the `u32` output with a row stride of `width * 4` bytes.
Before the batch, call `npp.label_markers_uf_scratch_bytes(width, height)?`.
Supply at least that many bytes in a `cuda.DeviceView<u8>`. Keep the active scratch range separate from both images.
NPP returns a signed 32-bit byte count. The binding rejects a label image larger than `i32.MAX` bytes and a negative scratch size to prevent overflow.

Run `blood test --engine vm npp` for host checks.
Run `sh tests/toolkit.sh npp` to check the installed headers and [GPU results](../tests/npp) on direct calls and graph replay.

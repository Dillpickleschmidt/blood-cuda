# Compress raw LZ4 blocks with nvCOMP

Use [nvCOMP 6.1](https://docs.nvidia.com/cuda/nvcomp/release_notes.html) for batches of independent raw LZ4 blocks.
The binding uses bytes without bit shuffling. It selects the CUDA decompressor, which supports empty chunks.

**Only decompress trusted input.** Each compressed size must be exact. The full decoded block must fit its slot.
The [nvCOMP LZ4 C API](https://docs.nvidia.com/cuda/nvcomp/c_api.html#lz4) can write past the output slot before it reports `.OutputBufferTooSmall`.
A status check cannot protect against corrupt or unknown data.
The caller must supply block boundaries and sizes. A raw block has no LZ4 frame header or checksum.

Add `Dep { name: "nvcomp", caps: [], allow_ffi: true }` and the `cuda` dependency to your package.
Provide `std.Unsafe`, `cuda.Driver`, and `nvcomp.Library`.
Put `libnvcomp.so.6` on the loader path. Call `nvcomp.version()?` to check availability and version compatibility.

## Prepare the batch

```blood
let spec = nvcomp.Spec { chunk_count: 4, chunk_bytes: 65536 }
let req = nvcomp.query(cuda.on(ctx, queue), spec)?
let work_bytes = std.num.max(req.compress_temp_bytes(), req.decompress_temp_bytes())
```

Use a positive count and a positive slot capacity up to `nvcomp.MAX_CHUNK_BYTES` (16 MiB).
Query before graph capture. The query waits for the stream and returns sizes for its device.

| Device storage          | Bytes                      | Offset of slot `i`            |
| ----------------------- | -------------------------- | ----------------------------- |
| Uncompressed input      | `req.uncompressed_bytes()` | `req.uncompressed_offset(i)?` |
| Compressed blocks       | `req.compressed_bytes()`   | `req.compressed_offset(i)?`   |
| Optional decoded output | `req.uncompressed_bytes()` | `req.uncompressed_offset(i)?` |

Use separate `cuda.DeviceView<u8>` ranges and the alignments in `req.alignments()`.
You can reuse one aligned scratch allocation for consecutive operations on the same stream.
Pass `.Some(work)` for the allocated view or `.None` for zero bytes.
If an operation needs zero scratch bytes, it ignores the argument.

## Run the codec

In this example, `input` contains four populated slots. The last two hold a partial block and an empty block.
The caller handles a failed chunk with its own `.CodecFailure` error.

```blood
let storage = nvcomp.Storage {
    requirements: req,
    uncompressed: input,
    compressed: packed,
    decompressed: .Some(output),
}
nvcomp.with_batch(mut ctx, queue, storage) { _, batch =>
    batch.set_uncompressed_sizes([65536, 65536, 1337, 0])?
    nvcomp.compress(batch, scratch)?
    for status in batch.compress_statuses()? {
        if !status.is_ok() { fail .CodecFailure }
    }
    nvcomp.decompress(batch, scratch)?
    for status in batch.decompress_statuses()? {
        if !status.is_ok() { fail .CodecFailure }
    }
}?
```

The scope owns the pointer tables, size arrays, and per-chunk statuses. It resolves both launch functions at setup.
By default, all input slots are full. Without `decompressed`, decoding overwrites `uncompressed`.
Compression leaves the block lengths on the GPU. For blocks from another source, call `batch.set_compressed_sizes(sizes)?` before decoding.

Capture only the codec calls and other stream operations in the graph. Keep the batch open through replay.
Update sizes outside capture. The size setters wait before they reuse pinned memory.
Read `compressed_sizes()`, `decompressed_sizes()`, and the two status arrays outside capture. Each read waits for the batch stream.
See [direct execution and replay](../tests/nvcomp/main.blood).

## Verify

Run `blood test --engine vm nvcomp` and `sh tests/nvcomp_loader/run.sh` without an SDK.
For the GPU tests, install the CUDA Toolkit, nvCOMP 6.1, and the CPU LZ4 development library (`liblz4-dev` on Ubuntu).
The tests compare both directions with CPU LZ4.

```sh
export NVCOMP_ROOT=/path/to/nvcomp
sh tests/toolkit.sh nvcomp
sh tests/toolkit.sh nvcomp compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1
```

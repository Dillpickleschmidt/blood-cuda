# Order transfers across streams

The [two-stream test](../tests/gpu/main.blood) uploads four bytes on a
producer stream. A consumer stream waits for the upload, increments one
32-bit word and downloads it. The host can queue both streams before
waiting for the result.

## Hand off a device buffer

Inside a function with a mutable context and the `cuda.Driver` capability,
create two nonblocking streams. Each pinned host buffer belongs to the
stream passed to `cuda.pin`.

```blood
let producer = cuda.stream(ctx)?
let consumer = cuda.stream(ctx)?
let ready = cuda.event(ctx)?
let input = cuda.pin(mut ctx, producer, 4)?
let output = cuda.pin(mut ctx, consumer, 4)?
let data = cuda.allocate(mut ctx, 4)?
cuda.stage(ctx, input, [1, 2, 3, 4])?
cuda.upload_async(ctx, data, input)?
cuda.record_on(ctx, producer, ready)?
cuda.wait_on(ctx, consumer, ready)?
```

`record_on` marks the point after the upload. `wait_on` delays subsequent
consumer work until the producer reaches that point. With the test's
`increment` kernel loaded as `entry`, queue the launch and read the result.

```blood
cuda.dispatch_on(ctx, consumer, entry, cuda.Launch { grid_x: 1, block_x: 1 }, [.Device(data)])?
cuda.download_async(ctx, output, data)?
let result: Vec<u8> = Vec.filled(4, 0)
let dst = result.view_of_mut()
cuda.read_staged(ctx, output, mut dst)?
```

The result is `[2, 2, 3, 4]`. The kernel increments the little-endian
word once.

## Reuse memory safely

- `cuda.stage`, `cuda.read_staged` and `cuda.unpin` wait for the pinned
  buffer's stream before accessing host memory. Host slices must match
  the pinned allocation size exactly.
- Before reusing or freeing device memory, wait for all streams using it
  with `cuda.finish(ctx, queue)?`. Here, `read_staged` already waits for
  the consumer, which depends on the producer's upload.
- To avoid a staging copy, [borrow pinned bytes](interop.md#borrow-pinned-bytes)
  with `cuda.write_pinned` or `cuda.read_pinned`. Both wait for the same stream.
- Release pinned buffers early with `cuda.unpin(mut ctx, input)?`.
  Closing the context releases outstanding pinned buffers, events and streams.

## Own a device allocation

Blood requires one release for each `cuda.Allocation<T>`. Keep the context
and all listed streams alive until release. The driver must support
`cuMemFreeAsync`.

```blood
let transfers = cuda.default_stream(ctx)
let owner = cuda.allocate_owned<u8>(mut ctx, 4, [producer, consumer, transfers])?
defer cuda.release_owned(mut ctx, move owner)?
let data = owner.get_view()
```

List every stream that can use the buffer, including on error paths.
Include the default stream for synchronous transfers and default launches.
The library cannot detect work on an omitted stream.

Before recycling a slot, stop new submissions and wait for
`owner.finish(ctx)?` to succeed. Events still order work between streams.
Release consumes the owner and invalidates copied buffer handles. If a
wait or release fails, do not reuse the memory. Close the context to
reclaim outstanding allocations. For a single scope,
[`cuda.with_allocation`](../tests/interop/ownership.blood) releases the
buffer after the callback returns. Return `Result<(), cuda.Error>` from
the callback. If both release and the callback fail, `with_allocation`
returns the release error.

## Time a kernel

Create two reusable events with `cuda.event(ctx)?`. On the default stream,
call `cuda.record(ctx, start)?` before dispatch and `cuda.record(ctx, end)?`
after it. `cuda.elapsed_ms(ctx, start, end)?` waits for completion and returns
milliseconds. Use `cuda.record_on` for a specific stream.

[Run the GPU test and timing loop](projections.md).

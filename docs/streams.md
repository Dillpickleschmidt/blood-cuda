# Work with CUDA streams

Use an event to pass a buffer between streams without a wait on the host.
The [two-stream example](../tests/gpu/main.blood) uploads data on one stream and runs a kernel on the other.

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
cuda.dispatch_on(cuda.on(ctx, consumer), entry, cuda.Launch { grid_x: 1, block_x: 1 }, [.Device(data)])?
cuda.download_async(ctx, output, data)?
let result: [u8; 4] = [0; 4]
cuda.read_staged(ctx, output, mut result)?
```

`read_staged` waits for the download. The result is `[2, 2, 3, 4]`.

## Copy and clear device memory

Use `copy_on` and `zero_on` to queue work on the same stream as a kernel.
For example, copy the input and clear a separate scratch buffer.

```blood
let target = cuda.on(ctx, queue)
cuda.copy_on(target, dst, src)?
cuda.zero_on(target, scratch)?
```

The copy writes all of `src` to the start of `dst`. The source and the
written range must be disjoint. The clear sets each byte of `scratch` to zero.
Both operations support [graph capture](#replay-a-cuda-graph).
Keep the buffers live until the stream finishes the last use.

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

## Use temporary memory on one stream

[`cuda.with_scratch`](../tests/interop/scratch.blood) queues the allocation and
release on the same stream without a host wait. It requires `cuda.Driver`,
`std.Unsafe`, and [device memory pool support](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MALLOC__ASYNC.html).
Submit all access on that stream inside the callback. Do not retain the address.
Copied buffer handles expire when the callback returns.

## Replay a CUDA graph

Use `cuda.with_graph` to submit a fixed sequence many times on one nonblocking stream.
This example records one launch of the `increment` kernel per device buffer.

```blood
let shape = cuda.Launch { grid_x: 1, block_x: 1 }
cuda.with_graph(cuda.on(ctx, queue), { target =>
    for buffer in buffers {
        cuda.dispatch_on(target, entry, shape, [.Device(buffer)])?
    }
}) { graph =>
    for _ in 0u32..100 {
        graph.launch()?
    }
}?
```

Capture and replay require `cuda.Driver` and `std.Unsafe`. Use the same stream for pinned transfers
and library plans. Allocate buffers and run any plan that needs initial setup before capture.
Record only operations that support capture. Each launch queues the sequence without
a host wait. The scope waits when the replay callback exits.

You can change [the data in the same buffers](../tests/interop/reuse.blood).
Capture again if an address, transfer size, launch shape, or scalar argument changes.
Do not launch while a callback holds a captured host buffer. Wait for the stream before
the CPU accesses that buffer. After an error, confirm completion with
`cuda.finish(ctx, queue)?` before you reuse or release the buffers.

To prepare the graph while you do other work, call `graph.upload()?` before the first launch.
To overlap independent work, use a separate graph and stream for each set of buffers.
Compare total time with direct submission. A shorter CPU call can still take longer on the GPU.

## Time a kernel

Create two reusable events with `cuda.event(ctx)?`. On the default stream,
call `cuda.record(ctx, start)?` before dispatch and `cuda.record(ctx, end)?`
after it. `cuda.elapsed_ms(ctx, start, end)?` waits for completion and returns
milliseconds. Use `cuda.record_on` for a specific stream.

[Run the GPU test and timing loop](projections.md).

# Read GPU telemetry with NVML

Add `Dep { name: "nvml", caps: [], allow_ffi: true }` to your package.
The package opens `libnvidia-ml.so.1` on demand. It needs no CUDA Toolkit or CUDA context.

## Select a device

Use `session.devices()?` to list names and UUIDs.
Select a device with `session.device_by_uuid(id.uuid)?`.
If your program also uses CUDA, match the [binary UUID](https://docs.nvidia.com/deploy/nvml-api/latest/api/structnvmlUUID__v1__t.html).
Device order can differ between APIs.

```blood
provide { std.Unsafe, cuda.Driver, nvml.Library } {
	let uuid = cuda.device_uuid(0)?
	nvml.with_session { session =>
		let device = session.device_by_binary_uuid(uuid)?
		let _ = device.memory()?
		let _ = try device.power()
	}?
}
```

A device handle borrows the session. Keep the session open across samples.
The scope calls `nvmlShutdown` on return or failure. A callback failure takes precedence over a shutdown failure.

## Read the results

Check each [device query](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html) independently.
For example, a GPU can report memory use but return `NotSupported` for power.
A missing query returns `MissingSymbol`. Binary lookup requires `nvmlDeviceGetHandleByUUIDV`.

| Method          | Result                                                                   |
| --------------- | ------------------------------------------------------------------------ |
| `memory()`      | NVML byte counts. Only `nvmlDeviceGetMemoryInfo_v2` supplies `reserved`. |
| `power()`       | Board power in milliwatts. The sample interval depends on the GPU.       |
| `temperature()` | GPU temperature in whole degrees Celsius.                                |
| `utilization()` | Kernel and memory activity as percentages of the sample interval.        |

The package uses the older memory and temperature queries only if the new symbols are absent.

Run the [example](../examples/telemetry/main.blood) for CUDA device 0.

```sh
blood build telemetry.main --release -o telemetry
./telemetry 0
```

Run `sh tests/nvml/run.sh` without a GPU. Add `--live` to check the device UUID with `nvidia-smi`.

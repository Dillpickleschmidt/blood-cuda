# Run a generated projection with incantation.ptx

From the blood-cuda root, use the [GPU test](../tests/gpu/main.blood)
with a sibling checkout of [blood-incantation](https://github.com/thevilledev/blood-incantation).
Use the [README toolchain and GPU requirements](../README.md).

```sh
git clone https://github.com/thevilledev/blood-incantation.git ../blood-incantation
sh tests/gpu.sh ../blood-incantation
```

The script builds a temporary workspace with `pkg/ptx`. It checks byte
offsets, context ownership and stream ordering, times kernel launches,
then compares every output against a CPU dot product for 1, 32 and 33
rows, with and without bias.

## Launch without bias

Given `rows`, `inputs` and `outputs`, create a plan and look up the entry.

```blood
let plan = incantation.ptx.Projection.new(rows, inputs, outputs)?
let code = incantation.ptx.projection_ptx()
let module = cuda.load(ctx, code.view_of())?
let entry = cuda.kernel(ctx, module, c"project")?
let shape = cuda.Launch { grid_x: plan.grid_x, grid_y: plan.grid_y, block_x: plan.threads }
```

Allocate four bytes per element. Use `plan.input_len` for `x`,
`plan.weight_len` for `w` and `plan.output_len` for `y`.
Upload the input and `plan.pack(weights)?` to `x` and `w` respectively.

```blood
let words = plan.params(cuda.address(ctx, x)?, cuda.address(ctx, w)?, 0u64, cuda.address(ctx, y)?)
cuda.write_global(ctx, module, c"params", words)?
cuda.launch(ctx, entry, shape, [])?
cuda.sync(ctx)?
```

For bias, upload `plan.bias_len` floats to another buffer and replace
`0u64` with its device address. `write_global` checks that the symbol
holds exactly seven `u64` words (56 bytes). The caller must supply valid
addresses and launch dimensions. Wait for completion before overwriting
the module's shared `params` storage.

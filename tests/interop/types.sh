#!/bin/sh
# Check device ownership and element types without loading CUDA.
set -eu
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
cp -R pkg/cuda pkg/cufft tests/interop "$dir/"
cd "$dir"
echo 'Workspace { members: ["cuda", "cufft", "interop"], toolchain: "0.0.26" }' > workspace.blood
blood check

reject() {
    printf 'namespace interop\n%s\n' "$2" > interop/invalid.blood
    if blood check --no-color > result 2>&1; then
        echo "Blood accepted an invalid operation ($1) in $2" >&2
        exit 1
    fi
    grep -F "rejected $1" result || { cat result >&2; exit 1; }
}

reject type_mismatch '
priv fn upload(ctx: cuda.Context, data: cuda.DeviceView<u16>) needs { cuda.Driver } fails { cuda.Error } {
    data.upload_f32(ctx, [1.0])?
}'
reject type_mismatch '
priv fn transform(plan: cufft.Plan, data: cuda.DeviceView<f64>)
    needs { cufft.Library, std.Unsafe } fails { cuda.Error, cufft.Error } {
    cufft.forward_f32(plan, data)?
}'

reject linear_not_consumed '
priv fn forget(mut ctx: cuda.Context, queue: cuda.Stream) needs { cuda.Driver } fails { cuda.Error } {
    let data = cuda.allocate_owned<f32>(mut ctx, 2, [queue])?
    let _ = data.get_view()
}'
reject use_after_move '
priv fn twice(mut ctx: cuda.Context, move data: cuda.Allocation<f32>) needs { cuda.Driver } fails { cuda.Error } {
    cuda.release_owned(mut ctx, move data)?
    cuda.release_owned(mut ctx, move data)?
}'
reject live_view '
priv fn expired(mut ctx: cuda.Context, move data: cuda.Allocation<f32>) needs { cuda.Driver } fails { cuda.Error } {
    let borrowed = data.get_view()
    cuda.release_owned(mut ctx, move data)?
    let _ = borrowed.raw()
}'
reject privacy_violation '
priv fn discard(move owner: cuda.Allocation<u8>) {
    let cuda.Allocation { .. } = move owner
}'
reject live_view '
priv fn closed() needs { cuda.Driver } fails { cuda.Error } {
    let ctx = cuda.open(0)?
    let target = cuda.on(ctx, cuda.default_stream(ctx))
    let _ = cuda.close(move ctx)
    cuda.finish(target.ctx, target.queue)?
}'

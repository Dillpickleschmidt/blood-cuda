#!/bin/sh
# Check transfer and FFT types without loading CUDA.
set -eu
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
cp -R pkg/cuda pkg/cufft tests/interop "$dir/"
cd "$dir"
echo 'Workspace { members: ["cuda", "cufft", "interop"], toolchain: "0.0.26" }' > workspace.blood
blood check

reject() {
    printf 'namespace interop\n%s\n' "$1" > interop/invalid.blood
    if blood check --no-color > result 2>&1; then
        echo "Blood accepted a mismatched device view in $1" >&2
        exit 1
    fi
    grep -F 'rejected type_mismatch' result || { cat result >&2; exit 1; }
}

reject '
priv fn upload(ctx: cuda.Context, data: cuda.DeviceView<u16>) needs { cuda.Driver } fails { cuda.Error } {
    data.upload_f32(ctx, [1.0])?
}'
reject '
priv fn transform(plan: cufft.Plan, data: cuda.DeviceView<f64>)
    needs { cufft.Library, std.Unsafe } fails { cuda.Error, cufft.Error } {
    cufft.forward_f32(plan, data)?
}'

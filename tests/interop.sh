#!/bin/sh
# Build the optional GPU tests in a separate workspace.
set -eu
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
cp -R pkg/cuda pkg/cufft tests/interop "$dir/"
cd "$dir"
echo 'Workspace { members: ["cuda", "cufft", "interop"], toolchain: "0.0.27" }' > workspace.blood
if [ -n "${CUDA_HOME:-}" ]; then
    nvcc="$CUDA_HOME/bin/nvcc"
else
    nvcc=$(readlink -f "$(command -v nvcc)")
fi
lib="${nvcc%/bin/nvcc}/lib64"
export LIBRARY_PATH="$lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$nvcc" --fatbin -arch=native interop/increment.cu -o increment.fatbin
for name in scale store; do
    "$nvcc" --fatbin -arch=native -dc -dlto "interop/$name.cu" -o "$name.fatbin"
done
printf '\005\000\000\000\011\000\000\000\007' > input.bin
blood check
blood lint
blood build interop.main --opt 1 -o interop-test
"$@" ./interop-test

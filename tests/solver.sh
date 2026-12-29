#!/bin/sh
# Build the cuSOLVER tests without a dependency on cuFFT.
set -eu
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
cp -R pkg/cuda pkg/cusolver tests/solver "$dir/"
cd "$dir"
echo 'Workspace { members: ["cuda", "cusolver", "solver"], toolchain: "0.0.25" }' > workspace.blood
if [ -n "${CUDA_HOME:-}" ]; then
    lib="$CUDA_HOME/lib64"
else
    nvcc=$(readlink -f "$(command -v nvcc)")
    lib="${nvcc%/bin/nvcc}/lib64"
fi
export LIBRARY_PATH="$lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
blood check
blood lint
blood build solver.main --opt 1 -o solver-test
"$@" ./solver-test

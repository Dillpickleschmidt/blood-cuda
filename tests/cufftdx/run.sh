#!/bin/sh
# Run the device checks with a compatible libmathdx on the loader path.
set -eu
cd "$(dirname "$0")/../.."
root=$PWD
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
if [ -z "${CUDA_HOME:-}" ]; then
    nvcc=$(readlink -f "$(command -v nvcc)")
    CUDA_HOME=${nvcc%/bin/nvcc}
fi
export LIBRARY_PATH="$CUDA_HOME/lib64${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="${MATHDX_LIB_ROOT:+$MATHDX_LIB_ROOT/lib:}$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
blood build device_fft.main --release -o "$dir/device_fft"
blood build dx.main --release -o "$dir/dx"
cd "$dir"
"$@" ./device_fft
python3 "$root/tests/cufftdx/verify.py" "$@" ./dx

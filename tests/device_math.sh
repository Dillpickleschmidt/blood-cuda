#!/bin/sh
# Run a device function test with libmathdx 0.5.0 and the CUDA Toolkit.
set -eu
cd "$(dirname "$0")/.."
case "$1" in
    philox|gemm|cholesky) entry="test_$1.main" ;;
    block_solve) entry="block_solve.main" ;;
    *) exit 2 ;;
esac
shift
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
if [ -z "${CUDA_HOME:-}" ]; then
    nvcc=$(readlink -f "$(command -v nvcc)")
    CUDA_HOME=${nvcc%/bin/nvcc}
fi
export LIBRARY_PATH="$CUDA_HOME/lib64${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="${MATHDX_LIB_ROOT:+$MATHDX_LIB_ROOT/lib:}$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
blood build "$entry" --release -o "$dir/client"
"$@" "$dir/client"

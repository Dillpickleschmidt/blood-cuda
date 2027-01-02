#!/bin/sh
# Test the driver interface and run the CUDA workloads on device 0.
set -eu
cd "$(dirname "$0")/.."
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT

blood lint
# A seed range skips ordinary tests. The first run includes seeds 0 through 7.
blood test --engine vm
blood test --engine vm --seeds 8:248
sh tests/reject.sh

blood build parity.main -o "$dir/parity"
sh tests/cpu.sh "$dir/parity"
sh tests/mathdx/run.sh
sh tests/nvtx/run.sh
sh tests/nvml/run.sh
sh tests/nvcomp_loader/run.sh
"$dir/parity"

blood build layout.main -o "$dir/layout"
"$dir/layout"

sh tests/pinned/run.sh
for suite in interop blas solver joint rtc jit cub curand npp; do
    sh tests/toolkit.sh "$suite"
done
if [ -n "${NVCOMP_ROOT:-}" ]; then
    sh tests/toolkit.sh nvcomp
fi
if [ -n "${MATHDX_LIB_ROOT:-}" ]; then
    sh tests/cufftdx/run.sh
    blood build test_mathdx.main -o "$dir/mathdx"
    version=$(LD_LIBRARY_PATH="$MATHDX_LIB_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$dir/mathdx" --version)
    if [ "$version" = 0.3.2 ]; then
        echo "Skip Philox, GEMM and Cholesky. These tests need libmathdx 0.5.0."
    else
        for suite in philox gemm cholesky block_solve; do
            sh tests/device_math.sh "$suite"
        done
    fi
fi

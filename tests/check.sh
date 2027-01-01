#!/bin/sh
# Test the driver interface and run the CUDA workloads on device 0.
set -eu
cd "$(dirname "$0")/.."
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT

blood lint
blood test
sh tests/reject.sh

blood build parity.main -o "$dir/parity"
sh tests/cpu.sh "$dir/parity"
"$dir/parity"

blood build layout.main -o "$dir/layout"
"$dir/layout"

sh tests/pinned/run.sh
for suite in interop blas solver joint rtc; do
    sh tests/toolkit.sh "$suite"
done

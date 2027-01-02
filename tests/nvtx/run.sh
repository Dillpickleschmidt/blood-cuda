#!/bin/sh
# Check range cleanup with or without an attached profiler.
set -eu
cd "$(dirname "$0")/../.."
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
sh tools/build-native.sh nvtx "$dir"
export LIBRARY_PATH="$dir${LIBRARY_PATH:+:$LIBRARY_PATH}"
blood build test_nvtx.main --release -o "$dir/client"
if ldd "$dir/client" | grep -E 'libcuda|libnvToolsExt'; then
    echo "The NVTX client links an unexpected CUDA or NVTX library" >&2
    exit 1
fi
env -u NVTX_INJECTION64_PATH "$dir/client"

if [ "${NVTX_CHECK_NSYS:-0}" = 1 ]; then
    nsys profile --trace=nvtx --sample=none --cpuctxsw=none -o "$dir/trace" "$dir/client"
    nsys export --type=sqlite -o "$dir/trace.sqlite" "$dir/trace.nsys-rep"
    python3 tests/nvtx/trace.py "$dir/trace.sqlite"
fi

#!/bin/sh
# Verify optional nvCOMP loading and cleanup without CUDA or the LZ4 reference.
set -eu
cd "$(dirname "$0")/../.."
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
blood build test_nvcomp_loader.main --release -o "$dir/client"
if ldd "$dir/client" | grep -E 'libnvcomp|libcuda|liblz4'; then
    echo "The nvCOMP client must start without linked GPU or CPU codecs" >&2
    exit 1
fi

lib="$dir/libnvcomp.so.6"
export LD_LIBRARY_PATH="$dir"
stub() {
    version=$1
    result=$2
    shift 2
    "${CC:-cc}" -std=c11 -Wall -Wextra -Werror -fPIC -shared \
        "-DVERSION=$version" "-DRESULT=$result" "$@" tests/nvcomp_loader/loader_stub.c -o "$lib"
}

: > "$lib"
NVCOMP_TEST=unavailable "$dir/client"
stub 6100 0 -DnvcompGetProperties=missing
NVCOMP_TEST=symbol "$dir/client"
stub 6008 0
NVCOMP_TEST=version "$dir/client"
stub 6100 11
NVCOMP_TEST=status "$dir/client"
stub 6102 0
NVCOMP_TEST=success "$dir/client"
echo "nvCOMP loader and cleanup checks passed"

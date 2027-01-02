#!/bin/sh
# Build one optional adapter against the installed CUDA Toolkit.
set -eu
package=${1:?usage: build-native.sh PACKAGE OUTPUT_DIR}
out=${2:?pass the output directory}
case "$package" in
    nvtx|cub) ;;
    *) echo "Unknown native package: $package" >&2; exit 2 ;;
esac
if [ -z "${CUDA_HOME:-}" ]; then
    nvcc=$(readlink -f "$(command -v nvcc)")
    CUDA_HOME=${nvcc%/bin/nvcc}
fi
mkdir -p "$out"
dir=$(mktemp -d "$out/.build-XXXXXX")
trap 'rm -rf "$dir"' EXIT
src="$(dirname "$0")/../pkg/$package/adapter"
if [ "$package" = cub ]; then
    "$CUDA_HOME/bin/nvcc" -std=c++17 -arch="${CUDA_ARCH:-native}" -O2 -Xcompiler=-fPIC \
        -I"$CUDA_HOME/include/cccl" -c "$src.cu" -o "$dir/adapter.o"
else
    "${CC:-cc}" -std=c11 -O2 -fPIC -I"$CUDA_HOME/include" -c "$src.c" -o "$dir/adapter.o"
fi
ar rcs "$dir/adapter.a" "$dir/adapter.o"
mv "$dir/adapter.a" "$out/libblood_$package.a"

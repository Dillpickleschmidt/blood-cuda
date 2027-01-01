#!/bin/sh
# Exercise the optional API with a test library and no CUDA toolkit.
set -eu
cd "$(dirname "$0")/../.."
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
blood build mathdx.main -o "$dir/client"
if ldd "$dir/client" | grep -E 'libmathdx|libcufft|libnvJitLink|libnvrtc'; then
    echo "The query client must start without the optional libraries" >&2
    exit 1
fi
export LD_LIBRARY_PATH="$dir"
lib="$dir/libmathdx.so.0"
# An empty file shadows any system installation for the missing library test.
: > "$lib"
FAIL_MATHDX=unavailable "$dir/client"
driver() {
    cc -Wall -Wextra -Werror -fPIC -shared "$@" tests/mathdx/mathdx_driver.c -o "$lib"
}
driver -DcufftdxGetTraitStr=missing
FAIL_MATHDX=missing "$dir/client"
driver
for stage in version stride symbol unterminated empty compile destroy compile-and-destroy; do
    FAIL_MATHDX=$stage "$dir/client" || { echo "Unexpected result at $stage" >&2; exit 1; }
done
echo "libmathdx ABI and error checks passed"

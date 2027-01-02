#!/bin/sh
# Exercise the optional API with a test library and no CUDA toolkit.
set -eu
cd "$(dirname "$0")/../.."
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
blood build test_mathdx.main -o "$dir/client"
if ldd "$dir/client" | grep -E 'libmathdx|libcufft|libnvJitLink|libnvrtc'; then
    echo "The query client must start without the optional libraries" >&2
    exit 1
fi
export LD_LIBRARY_PATH="$dir"
lib="$dir/libmathdx.so.0"
# An empty file shadows any system installation for the missing library test.
: > "$lib"
FAIL_MATHDX=unavailable "$dir/client"
PHILOX_MOCK_STAGE=unavailable "$dir/client"
driver() {
    "${CC:-cc}" -Wall -Wextra -Werror -fPIC -shared "$@" -o "$lib"
}
driver tests/mathdx/mathdx_driver.c -DcufftdxGetTraitStr=missing
FAIL_MATHDX=missing "$dir/client"
driver tests/mathdx/mathdx_driver.c
for stage in version stride symbol unterminated empty compile destroy compile-and-destroy; do
    FAIL_MATHDX=$stage "$dir/client" || { echo "Unexpected result at $stage" >&2; exit 1; }
done
driver tests/mathdx/philox_driver.c -DcuranddxGetTraitStr=missing
PHILOX_MOCK_STAGE=missing "$dir/client"
driver tests/mathdx/philox_driver.c
for stage in version unsupported-sm zero-size bad-align duplicate-symbol bad-symbol unterminated \
    empty-ir compile destroy-descriptor destroy-code compile-and-destroy; do
    PHILOX_MOCK_STAGE=$stage "$dir/client" || { echo "Unexpected result at $stage" >&2; exit 1; }
done
echo "libmathdx ABI and error checks passed"

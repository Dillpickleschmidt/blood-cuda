#!/bin/sh
# Use a driver double to check the ABI and driver errors without a GPU.
set -eu
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
parity=${1:-./parity}
blood build graphs.main -o "$dir/graphs"
build_driver() {
    cc -Wall -Wextra -Werror -fPIC -shared "$@" tests/driver.c tests/graphs/graph_driver.c -o "$dir/libcuda.so.1"
}
build_driver
export LD_LIBRARY_PATH="$dir"
"$parity" 2>"$dir/output" || { cat "$dir/output" >&2; exit 1; }
status=0
FAIL_SYNC=1 "$parity" 2>"$dir/error" || status=$?
test "$status" = 1
grep -Fxq 'CUDA driver status 700' "$dir/error"

for stage in begin record record-end end instantiate release launch sync destroy replay replay-sync; do
    FAIL_GRAPH=$stage "$dir/graphs" || { echo "Graph failure check failed at $stage" >&2; exit 1; }
done
for symbol in cuStreamBeginCapture_v2 cuStreamEndCapture cuGraphInstantiateWithFlags \
              cuGraphDestroy cuGraphLaunch cuGraphExecDestroy; do
    build_driver "-D$symbol=unavailable"
    FAIL_GRAPH=missing "$dir/graphs" || { echo "Graph check failed without $symbol" >&2; exit 1; }
done
echo "Driver ABI and error checks passed"

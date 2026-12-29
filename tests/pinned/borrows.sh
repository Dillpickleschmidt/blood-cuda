#!/bin/sh
# Check borrow diagnostics in a copy of the working GPU example.
set -eu
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
cp -R pkg/cuda tests/pinned "$dir/"
cd "$dir"
echo 'Workspace { members: ["cuda", "pinned"], toolchain: "0.0.26" }' > workspace.blood
blood check

reject() {
    printf 'namespace pinned\n%s\n' "$2" > pinned/invalid.blood
    if blood check --no-color > result 2>&1; then
        echo "Blood accepted a forbidden operation ($1) in $2" >&2
        exit 1
    fi
    grep -F "rejected $1" result || { cat result >&2; exit 1; }
}

reject type_argument '
@export("pinned_escape")
pub fn escape(data: [u8], arg: u64) -> u64 {
    let _ = std.hot.try_box_new<[u8]>(move data)
    arg
}'
reject cannot_mutate_immutable_borrow '
@export("pinned_mutate")
pub fn mutate(data: [u8], arg: u64) -> u64 {
    data[0] = 1
    arg
}'
reject type_mismatch '
priv fn wrong_reader(mut ctx: cuda.Context, host: cuda.Pinned)
    needs { cuda.Driver, Native, std.Unsafe } fails { cuda.Error } {
    let _ = cuda.read_pinned(mut ctx, host, Native.writer(), 0)?
}'
reject moved_read_param '
priv fn keep(host: cuda.Registered) -> cuda.Registered { move host }'

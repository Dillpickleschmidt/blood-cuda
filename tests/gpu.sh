#!/bin/sh
set -eu
# Build the optional projection with the local PTX package.
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
cp -R pkg/cuda tests/gpu "${1:?pass the blood-incantation checkout}/pkg/ptx" "$dir/"
cat > "$dir/workspace.blood" <<'BLOOD'
Workspace {
    members: ["cuda", "gpu", "ptx"]
    toolchain: "0.0.28"
}
BLOOD
(cd "$dir" && blood build projection.main -o projection && ./projection)

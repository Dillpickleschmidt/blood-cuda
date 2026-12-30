#!/bin/sh
set -eu
# Keep the optional dependency out of the library and CPU-only CI.
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
cp -R pkg/cuda tests/gpu "${1:?pass the blood-incantation checkout}/pkg/ptx" "$dir/"
cat > "$dir/workspace.blood" <<'BLOOD'
Workspace {
    members: ["cuda", "gpu", "ptx"]
    toolchain: "0.0.27"
}
BLOOD
(cd "$dir" && blood build projection.main -o projection && ./projection)

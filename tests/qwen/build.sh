#!/bin/sh
set -eu
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
cp -R pkg/cuda tests/qwen "${1:?pass the blood-incantation checkout}/pkg/ptx" "$dir/"
cat > "$dir/workspace.blood" <<'BLOOD'
Workspace {
    members: ["cuda", "qwen", "ptx"]
    toolchain: "0.0.26"
}
BLOOD
mkdir -p target
(cd "$dir" && blood check && blood lint && blood build qwen.main -o decode)
cp "$dir/decode" target/decode

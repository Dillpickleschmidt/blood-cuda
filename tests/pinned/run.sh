#!/bin/sh
# Keep the parent mapping idle while CUDA has exclusive use of the shared file.
set -eu
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
blood build pinned.main --opt 1 -o "$dir/pinned"
python3 - "$@" "$dir/pinned" <<'PY'
import mmap
import os
import subprocess
import sys

size = 4 << 20
with os.fdopen(os.memfd_create("pinned"), "w+b") as file:
    file.truncate(size)
    with mmap.mmap(file.fileno(), size) as data:
        subprocess.run(sys.argv[1:], stdin=file, check=True)
        pattern = bytes(range(64, 191))
        if data[:] != (pattern * (size // len(pattern) + 1))[:size]:
            sys.exit("The shared mapping must contain the last GPU download")
PY

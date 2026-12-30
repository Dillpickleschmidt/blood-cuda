#!/bin/sh
set -eu
app=$1
shift
case "$app" in
    blas|solver|joint|interop) ;;
    *) exit 2 ;;
esac

dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
if [ -n "${CUDA_HOME:-}" ]; then
    nvcc="$CUDA_HOME/bin/nvcc"
else
    nvcc=$(readlink -f "$(command -v nvcc)")
fi
lib="${nvcc%/bin/nvcc}/lib64"
export LIBRARY_PATH="$lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

blood check
blood lint
blood build "$app.main" --opt 1 -o "$dir/$app-test"
if [ "$app" = interop ]; then
    "$nvcc" --fatbin -arch=native tests/interop/increment.cu -o "$dir/increment.fatbin"
    for name in scale store; do
        "$nvcc" --fatbin -arch=native -dc -dlto "tests/interop/$name.cu" -o "$dir/$name.fatbin"
    done
    printf '\005\000\000\000\011\000\000\000\007' > "$dir/input.bin"
fi
cd "$dir"
"$@" "./$app-test"

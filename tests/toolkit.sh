#!/bin/sh
set -eu
app=$1
shift
case "$app" in
    blas|solver|joint|interop|rtc|jit) entry="$app.main" ;;
    cub|curand|npp|nvcomp) entry="test_$app.main" ;;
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
if [ "$app" = nvcomp ]; then
    : "${NVCOMP_ROOT:?set NVCOMP_ROOT to the nvCOMP 6.1 directory}"
    lib="$NVCOMP_ROOT/lib:$lib"
    "${CC:-cc}" -std=c11 -I"$NVCOMP_ROOT/include" -I"${nvcc%/bin/nvcc}/include" \
        tests/nvcomp/abi.c -o "$dir/check-nvcomp"
    "$dir/check-nvcomp"
fi
export LIBRARY_PATH="$lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

if [ "$app" = npp ]; then
    "${CC:-cc}" -std=c11 -I"${nvcc%/bin/nvcc}/include" -fsyntax-only tests/npp/abi.c
elif [ "$app" = cub ]; then
    sh tools/build-native.sh "$app" "$dir"
    export LIBRARY_PATH="$dir:$LIBRARY_PATH"
fi
blood build "$entry" --opt 1 -o "$dir/$app-test"
if [ "$app" = interop ]; then
    "$nvcc" --fatbin -arch=native tests/interop/increment.cu -o "$dir/increment.fatbin"
    for name in scale store; do
        "$nvcc" --fatbin -arch=native -dc -dlto "tests/interop/$name.cu" -o "$dir/$name.fatbin"
    done
    printf '\005\000\000\000\011\000\000\000\007' > "$dir/input.bin"
elif [ "$app" = jit ]; then
    "$nvcc" --fatbin -arch=native -dc -dlto tests/nvjitlink/device.cu -o "$dir/device.fatbin"
fi
cd "$dir"
"$@" "./$app-test"

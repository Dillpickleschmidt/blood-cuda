#!/bin/sh
set -eu
app=$1
shift
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
case "$app" in
    blas|solver)
        cp -R "pkg/cu$app" "$dir/"
        libs="\"cu$app\""
        ;;
    joint)
        cp -R pkg/cublas pkg/cusolver "$dir/"
        libs='"cublas", "cusolver"'
        ;;
    *) exit 2 ;;
esac
cp -R pkg/cuda "tests/$app" "$dir/"
cd "$dir"
printf 'Workspace { members: ["cuda", %s, "%s"], toolchain: "0.0.27" }\n' "$libs" "$app" > workspace.blood
if [ -n "${CUDA_HOME:-}" ]; then
    lib="$CUDA_HOME/lib64"
else
    nvcc=$(readlink -f "$(command -v nvcc)")
    lib="${nvcc%/bin/nvcc}/lib64"
fi
export LIBRARY_PATH="$lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
blood check
blood lint
blood build "$app.main" --opt 1 -o "$app-test"
"$@" "./$app-test"

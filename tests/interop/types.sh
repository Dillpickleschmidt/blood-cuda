#!/bin/sh
# Check device ownership and element types without loading CUDA.
set -eu
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
cp -R pkg/cuda pkg/cufft pkg/cublas pkg/cusolver tests/interop tests/blas tests/solver "$dir/"
cd "$dir"
echo 'Workspace { members: ["cuda", "cufft", "cublas", "cusolver", "interop", "blas", "solver"], toolchain: "0.0.27" }' > workspace.blood
blood check

reject() {
    app=${3:-interop}
    printf 'namespace %s\n%s\n' "$app" "$2" > "$app/invalid.blood"
    if blood check --no-color > result 2>&1; then
        echo "Blood accepted an invalid operation ($1) in $2" >&2
        exit 1
    fi
    grep -F "rejected $1" result || { cat result >&2; exit 1; }
    rm "$app/invalid.blood"
}

reject type_mismatch '
priv fn upload(ctx: cuda.Context, data: cuda.DeviceView<u16>) needs { cuda.Driver } fails { cuda.Error } {
    data.upload_f32(ctx, [1.0])?
}'
reject type_mismatch '
priv fn transform(plan: cufft.Plan, data: cuda.DeviceView<f64>)
    needs { cufft.Library, std.Unsafe } fails { cuda.Error, cufft.Error } {
    cufft.forward_f32(plan, data)?
}'

reject linear_not_consumed '
priv fn forget(mut ctx: cuda.Context, queue: cuda.Stream) needs { cuda.Driver } fails { cuda.Error } {
    let data = cuda.allocate_owned<f32>(mut ctx, 2, [queue])?
    let _ = data.get_view()
}'
reject use_after_move '
priv fn twice(mut ctx: cuda.Context, move data: cuda.Allocation<f32>) needs { cuda.Driver } fails { cuda.Error } {
    cuda.release_owned(mut ctx, move data)?
    cuda.release_owned(mut ctx, move data)?
}'
reject live_view '
priv fn expired(mut ctx: cuda.Context, move data: cuda.Allocation<f32>) needs { cuda.Driver } fails { cuda.Error } {
    let borrowed = data.get_view()
    cuda.release_owned(mut ctx, move data)?
    let _ = borrowed.raw()
}'
reject privacy_violation '
priv fn discard(move owner: cuda.Allocation<u8>) {
    let cuda.Allocation { .. } = move owner
}'
reject live_view '
priv fn closed() needs { cuda.Driver } fails { cuda.Error } {
    let ctx = cuda.open(0)?
    let target = cuda.on(ctx, cuda.default_stream(ctx))
    let _ = cuda.close(move ctx)
    cuda.finish(target.ctx, target.queue)?
}'
reject type_mismatch '
priv fn matrix(ctx: cuda.Context, data: cuda.DeviceView<f64>) fails { cuda.Error } {
    let _ = cuda.complex_matrix_f32(ctx, data, 2, 3)?
}'
reject privacy_violation '
priv fn unchecked(data: cuda.DeviceView<u8>) -> cuda.ComplexMatrix<u8> {
    cuda.ComplexMatrix<u8> { data, rows: 2, columns: 3 }
}'

reject type_mismatch '
priv fn mixed(blas: cublas.Blas, a: cublas.Operand<f32>, b: cublas.Operand<f64>, c: cuda.ComplexMatrix<f32>)
    needs { cublas.Library, std.Unsafe } fails { cuda.Error, cublas.Error } {
    cublas.gemm(blas, a, b, c)?
}' blas
reject view_escapes '
priv fn escape(target: cuda.Execution) -> Option<cublas.Blas>
    needs { cuda.Driver, cublas.Library, std.Unsafe } fails { cuda.Error, cublas.Error } {
    let saved: Option<cublas.Blas> = .None
    cublas.with_blas(target) { blas =>
        saved = .Some(blas)
    }?
    saved
}' blas

reject type_mismatch '
priv fn mixed(factor: cusolver.TypedFactor<f32>, rhs: cuda.ComplexMatrix<f64>)
    needs { cuda.Driver, cusolver.Library, std.Unsafe } fails { cuda.Error, cusolver.Error } {
    cusolver.solve_typed(factor, rhs)?
}' solver
reject type_mismatch '
priv fn mixed_eigen(target: cuda.Execution, a: cuda.ComplexMatrix<f64>,
    values: cuda.DeviceView<f32>, work: cuda.Buffer)
    needs { cuda.Driver, cusolver.Library, std.Unsafe } fails { cuda.Error, cusolver.Error } {
    cusolver.eigh(target, a, cusolver.Eigen { values, mode: .Values }, work)?
}' solver
reject view_escapes '
priv fn escape(target: cuda.Execution, a: cuda.ComplexMatrix<f32>, work: cuda.Buffer)
    -> Option<cusolver.TypedFactor<f32>>
    needs { cuda.Driver, cusolver.Library, std.Unsafe } fails { cuda.Error, cusolver.Error } {
    let saved: Option<cusolver.TypedFactor<f32>> = .None
    cusolver.with_factor(target, a, work) { factor =>
        saved = .Some(factor)
    }?
    saved
}' solver

#!/bin/sh
# Check borrow, ownership, privacy, and type diagnostics without loading CUDA.
set -eu
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
cp -R workspace.blood pkg examples tests "$dir/"
mkdir -p "$dir/bench/cufftdx"
cp bench/*.blood "$dir/bench/"
cp bench/cufftdx/*.blood "$dir/bench/cufftdx/"
cd "$dir"
blood check

reject() {
    app=$1
    reason=$2
    code=$3
    file="tests/$app/invalid.blood"
    namespace=$(sed -n '/^namespace /{p;q;}' "tests/$app/main.blood")
    printf '%s\n%s\n' "$namespace" "$code" > "$file"
    if blood check --no-color > result 2>&1; then
        echo "Blood accepted an invalid operation ($reason) in $code" >&2
        exit 1
    fi
    grep -Fq "rejected $reason" result || {
        echo "Blood must reject this operation for $reason in $code" >&2
        cat result >&2
        exit 1
    }
    rm "$file"
}

reject pinned type_argument '
@export("pinned_escape")
pub fn escape(data: [u8], arg: u64) -> u64 {
    let _ = std.hot.try_box_new<[u8]>(move data)
    arg
}'
reject pinned cannot_mutate_immutable_borrow '
@export("pinned_mutate")
pub fn mutate(data: [u8], arg: u64) -> u64 {
    data[0] = 1
    arg
}'
reject pinned type_mismatch '
priv fn wrong_reader(ctx: cuda.Context, host: cuda.Pinned)
    needs { cuda.Driver, Native, std.Unsafe } fails { cuda.Error } {
    let _ = cuda.read_pinned(ctx, host, Native.writer(), 0)?
}'
reject pinned moved_read_param '
priv fn keep(host: cuda.Registered) -> cuda.Registered { move host }'
reject pinned call_aliases '
priv fn release_during_write(mut ctx: cuda.Context, host: cuda.Pinned)
    needs { cuda.Driver, std.Unsafe } fails { cuda.Error } {
    cuda.fill_pinned(ctx, host) { _, n =>
        cuda.unpin(mut ctx, host)?
        n
    }?
}'

reject interop moved_read_param '
priv fn keep_graph(graph: cuda.Graph) -> cuda.Graph { move graph }'
reject interop sealed_field_read '
priv fn raw_graph(graph: cuda.Graph) -> u64 { graph.handle }'
reject interop service_wiring '
priv fn replay(graph: cuda.Graph) needs { cuda.Driver } fails { cuda.Error } { graph.launch()? }'
reject interop view_escapes '
priv fn escape(target: cuda.Execution) -> Option<view cuda.Graph>
    needs { cuda.Driver, std.Unsafe } fails { cuda.Error } {
    let saved: Option<view cuda.Graph> = .None
    cuda.with_graph(target, { _ => }) { graph => saved = .Some(graph) }?
    saved
}'
reject interop live_view '
priv fn free_during_capture(mut ctx: cuda.Context, queue: cuda.Stream, data: cuda.Buffer)
    needs { cuda.Driver, std.Unsafe } fails { cuda.Error } {
    cuda.with_graph(cuda.on(ctx, queue), { _ => cuda.free(mut ctx, data)? }) { _ => }?
}'
reject interop live_view '
priv fn unpin_during_replay(mut ctx: cuda.Context, queue: cuda.Stream, host: cuda.Pinned)
    needs { cuda.Driver, std.Unsafe } fails { cuda.Error } {
    cuda.with_graph(cuda.on(ctx, queue), { _ => }) { graph =>
        cuda.unpin(mut ctx, host)?
        graph.launch()?
    }?
}'

reject interop type_mismatch '
priv fn upload(ctx: cuda.Context, data: cuda.DeviceView<u16>) needs { cuda.Driver } fails { cuda.Error } {
    data.upload_f32(ctx, [1.0])?
}'
reject interop type_mismatch '
priv fn transform(plan: cufft.Plan, data: cuda.DeviceView<f64>, out: cuda.DeviceView<f32>)
    needs { cufft.Library, std.Unsafe } fails { cuda.Error, cufft.Error } {
    cufft.forward_out(plan, data, out)?
}'
reject interop type_mismatch '
priv fn wrong_status(ctx: cuda.Context, data: cuda.DeviceView<u32>) needs { cuda.Driver } fails { cuda.Error } {
    let status = [-1i32]
    data.download_i32(ctx, mut status)?
}'
reject interop trait_impl '
priv fn transform(plan: cufft.Plan, data: cuda.DeviceView<u32>)
    needs { cufft.Library, std.Unsafe } fails { cuda.Error, cufft.Error } {
    cufft.forward(plan, data)?
}'
reject interop linear_not_consumed '
priv fn forget(mut ctx: cuda.Context, queue: cuda.Stream) needs { cuda.Driver } fails { cuda.Error } {
    let data = cuda.allocate_owned<f32>(mut ctx, 2, [queue])?
    let _ = data.get_view()
}'
reject interop use_after_move '
priv fn twice(mut ctx: cuda.Context, move data: cuda.Allocation<f32>) needs { cuda.Driver } fails { cuda.Error } {
    cuda.release_owned(mut ctx, move data)?
    cuda.release_owned(mut ctx, move data)?
}'
reject interop live_view '
priv fn expired(mut ctx: cuda.Context, move data: cuda.Allocation<f32>) needs { cuda.Driver } fails { cuda.Error } {
    let borrowed = data.get_view()
    cuda.release_owned(mut ctx, move data)?
    let _ = borrowed.raw()
}'
reject interop privacy_violation '
priv fn discard(move owner: cuda.Allocation<u8>) {
    let cuda.Allocation { .. } = move owner
}'
reject interop live_view '
priv fn closed() needs { cuda.Driver } fails { cuda.Error } {
    let ctx = cuda.open(0)?
    let target = cuda.on(ctx, cuda.default_stream(ctx))
    let _ = cuda.close(move ctx)
    cuda.finish(target.ctx, target.queue)?
}'
reject interop type_mismatch '
priv fn matrix(ctx: cuda.Context, data: cuda.DeviceView<f64>) fails { cuda.Error } {
    let _: cuda.Matrix<f32, cuda.Complex<f32>> = cuda.complex_matrix(ctx, data, cuda.Shape { rows: 2, columns: 3 })?
}'
reject interop trait_impl '
priv fn integer(ctx: cuda.Context, data: cuda.DeviceView<u32>) fails { cuda.Error } {
    let _ = cuda.real_vector(ctx, data, 2)?
}'
reject interop privacy_violation '
priv fn unchecked(data: cuda.DeviceView<u8>) -> cuda.Matrix<u8, cuda.Complex<u8>> {
    cuda.Matrix<u8, cuda.Complex<u8>> { data, shape: cuda.Shape { rows: 2, columns: 3 } }
}'

reject blas type_mismatch '
priv fn mixed(blas: cublas.Blas, a: cublas.Operand<f32, f32>, b: cublas.Operand<f64, f64>, c: cuda.Matrix<f32, f32>)
    needs { cublas.Library, std.Unsafe } fails { cuda.Error, cublas.Error } {
    cublas.gemm(blas, a, b, c)?
}'
reject blas view_escapes '
priv fn escape(target: cuda.Execution) -> Option<cublas.Blas>
    needs { cuda.Driver, cublas.Library, std.Unsafe } fails { cuda.Error, cublas.Error } {
    let saved: Option<cublas.Blas> = .None
    cublas.with_blas(target) { blas =>
        saved = .Some(blas)
    }?
    saved
}'

reject solver type_mismatch '
priv fn mixed(factor: cusolver.Cholesky<f32, f32>, rhs: cuda.Matrix<f64, f64>)
    needs { cuda.Driver, cusolver.Library, std.Unsafe } fails { cuda.Error, cusolver.Error } {
    cusolver.cholesky_solve(factor, rhs)?
}'
reject solver type_mismatch '
priv fn mixed_eigen(solver: cusolver.Solver, a: cuda.Matrix<f64, f64>,
    values: cuda.Vector<f32, f32>, work: cuda.Buffer)
    needs { cuda.Driver, cusolver.Library, std.Unsafe } fails { cuda.Error, cusolver.Error } {
    cusolver.eigh(solver, a, cusolver.Eigen { values, mode: .Values }, work)?
}'
reject solver view_escapes '
priv fn escape(solver: cusolver.Solver, a: cuda.Matrix<f32, f32>, work: cuda.Buffer)
    -> Option<cusolver.Cholesky<f32, f32>>
    needs { cuda.Driver, cusolver.Library, std.Unsafe } fails { cuda.Error, cusolver.Error } {
    let saved: Option<cusolver.Cholesky<f32, f32>> = .None
    cusolver.with_cholesky(solver, a, work) { factor =>
        saved = .Some(factor)
    }?
    saved
}'

reject interop service_wiring '
priv fn unguarded(mut ctx: cuda.Context, queue: cuda.Stream) needs { cuda.Driver } fails { cuda.Error } {
    cuda.with_scratch<u32>(mut ctx, queue, 1) { _, _ => }?
}'
reject blas type_mismatch '
priv fn real_herk(blas: cublas.Blas, a: cublas.Operand<f32, f32>, c: cuda.Matrix<f32, f32>)
    needs { cublas.Library, std.Unsafe } fails { cuda.Error, cublas.Error } {
    cublas.herk(blas, a, c, cublas.unit_rank<f32>())?
}'
reject blas type_mismatch '
priv fn scaled(blas: cublas.Blas, a: cublas.Operand<f64, f64>, c: cuda.Matrix<f64, f64>)
    needs { cublas.Library, std.Unsafe } fails { cuda.Error, cublas.Error } {
    blas.with_scale(1.0f32, 0.0f32).gemm(a, a, c)?
}'
reject blas type_mismatch '
priv fn vectors(blas: cublas.Blas, x: cuda.Vector<f64, f64>, y: cuda.Vector<f64, cuda.Complex<f64>>)
    needs { cublas.Library, std.Unsafe } fails { cuda.Error, cublas.Error } {
    cublas.axpy(blas, 1.0f64, x, y)?
}'
reject solver view_escapes '
priv fn escape(solver: cusolver.Solver, a: cuda.Matrix<f32, f32>, work: cuda.Buffer)
    -> Option<cusolver.Lu<f32, f32>>
    needs { cuda.Driver, cusolver.Library, std.Unsafe } fails { cuda.Error, cusolver.Error } {
    let saved: Option<cusolver.Lu<f32, f32>> = .None
    cusolver.with_lu(solver, a, work) { factor =>
        saved = .Some(factor)
    }?
    saved
}'
reject solver view_escapes '
priv fn escape(target: cuda.Execution) -> Option<cusolver.Solver>
    needs { cuda.Driver, cusolver.Library, std.Unsafe } fails { cuda.Error, cusolver.Error } {
    let saved: Option<cusolver.Solver> = .None
    cusolver.with_solver(target) { solver =>
        saved = .Some(solver)
    }?
    saved
}'

reject mathdx sealed_field_read '
priv fn forge(code: cufftdx.Generated) -> cufftdx.Requirements {
    code.requirements
}'
reject mathdx live_view '
priv fn stale(move code: cufftdx.Generated) -> u64 {
    let ir = code.lto_ir()
    let _ = code.into_lto_ir()
    ir.len()
}'

reject nvml view_escapes '
priv fn escape_device(uuid: str) -> Option<nvml.Device> needs { nvml.Library } fails { nvml.Error } {
    let saved: Option<nvml.Device> = .None
    nvml.with_session { session => saved = .Some(session.device_by_uuid(uuid)?) }?
    saved
}'
reject nvml sealed_field_read '
priv fn raw_device(device: nvml.Device) -> u64 { device.handle }'

reject mathdx live_view '
priv fn stale_philox(move code: mathdx.Generated<mathdx.PhiloxRequirements>) -> u64 {
    let ir = code.lto_ir()
    let _ = code.into_lto_ir()
    ir.len()
}'

reject curand view_escapes '
priv fn escape_generator(target: cuda.Execution) -> Option<curand.Philox>
    needs { cuda.Driver, curand.Library, std.Unsafe } fails { cuda.Error, curand.Error } {
    let saved: Option<curand.Philox> = .None
    curand.with_philox(target, 2, 0) { rng => saved = .Some(rng) }?
    saved
}'

reject cub trait_impl '
priv fn unsupported(stream: cuda.NativeStream)
    needs { cuda.Driver, std.Unsafe, cub.Library } fails { cuda.Error, cub.Error } {
    let _ = cub.sum<f64>(stream, .Reduce, 8)?
}'
reject cub view_escapes '
priv fn escape_sum(ctx: cuda.Context, queue: cuda.Stream) -> Option<cub.SumPlan<f32>>
    needs { cuda.Driver, std.Unsafe, cub.Library } fails { cuda.Error, cub.Error } {
    cuda.with_native_stream(ctx, queue) { stream =>
        .Some(cub.sum<f32>(stream, .Reduce, 8)?)
    }?
}'

reject npp trait_impl '
priv fn unsupported(data: cuda.DeviceView<f32>, spec: npp.ImageSpec) fails { npp.Error } {
    let _ = npp.image(data, spec)?
}'
reject npp view_escapes '
priv fn escape_context(ctx: cuda.Context, queue: cuda.Stream) -> Option<npp.Context>
    needs { cuda.Driver, std.Unsafe, npp.Library } fails { cuda.Error, npp.Error } {
    let saved: Option<npp.Context> = .None
    cuda.with_native_stream(ctx, queue) { stream => saved = .Some(npp.context(stream)?) }?
    saved
}'

reject nvcomp view_escapes '
priv fn escape_batch(mut ctx: cuda.Context, queue: cuda.Stream, storage: nvcomp.Storage)
    -> Option<nvcomp.Batch> needs { cuda.Driver, nvcomp.Library, std.Unsafe }
    fails { cuda.Error, nvcomp.Error } {
    let saved: Option<nvcomp.Batch> = .None
    nvcomp.with_batch(mut ctx, queue, storage) { _, batch => saved = .Some(batch) }?
    saved
}'
reject nvcomp sealed_field_read '
priv fn raw_table(batch: nvcomp.Batch) -> u64 { batch.meta_ptr }'

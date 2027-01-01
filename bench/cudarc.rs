//! Compare direct calls and graph replay with cudarc.

use cudarc::{
    cublas::{CudaBlas, Gemm, GemmConfig, sys::cublasOperation_t::CUBLAS_OP_N},
    cufft::{
        result as fft,
        sys::{
            self, cufftProperty::NVFFT_PLAN_PROPERTY_INT64_PATIENT_JIT, cufftType::CUFFT_R2C,
            float2,
        },
    },
    driver::{
        CudaContext, CudaGraph, CudaSlice, CudaStream, DevicePtr, DevicePtrMut,
        sys::{CUevent_flags, CUgraphInstantiate_flags, CUstreamCaptureMode},
    },
};
use std::{sync::Arc, time::Instant};

fn gemm_config(n: i32) -> GemmConfig<f32> {
    GemmConfig {
        transa: CUBLAS_OP_N,
        transb: CUBLAS_OP_N,
        m: n,
        n,
        k: n,
        lda: n,
        ldb: n,
        ldc: n,
        alpha: 1.0f32,
        beta: 1.0f32,
    }
}

fn check_spectrum(result: &[float2], side: usize, trial: usize, steps: usize) {
    for (i, v) in result.iter().enumerate() {
        let row = i / (side / 2 + 1);
        let col = i % (side / 2 + 1);
        let value = 4
            + 2 * side * (usize::from(row == 0) + usize::from(col == 0))
            + if i == 0 { side.pow(3) } else { 0 };
        assert_eq!(
            (v.x, v.y),
            ((steps * (value + 4 * trial)) as f32, 0.0),
            "size {side}, trial {trial}, bin {i}"
        );
    }
}

struct Plan(sys::cufftHandle);

impl Plan {
    fn new(stream: &CudaStream, configure: impl FnOnce(sys::cufftHandle)) -> Self {
        let plan = Self(fft::create().unwrap());
        // SAFETY: Configure the new handle before any work enters the stream.
        unsafe {
            sys::cufftSetPlanPropertyInt64(plan.0, NVFFT_PLAN_PROPERTY_INT64_PATIENT_JIT, 1)
                .result()
                .unwrap();
            configure(plan.0);
            fft::set_stream(plan.0, stream.cu_stream().cast()).unwrap();
        }
        plan
    }
}

impl Drop for Plan {
    fn drop(&mut self) {
        // SAFETY: The plan owns the handle and outlives its captured graph.
        unsafe { fft::destroy(self.0) }.unwrap();
    }
}

fn capture(stream: &Arc<CudaStream>, step: impl FnOnce()) -> CudaGraph {
    stream
        .begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
        .unwrap();
    step();
    stream
        .end_capture(CUgraphInstantiate_flags(0))
        .unwrap()
        .unwrap()
}

fn dispatch(trial: usize, count: usize, mut step: impl FnMut(), replay: impl Fn()) {
    for _ in 0..count {
        if trial.is_multiple_of(2) {
            step();
        } else {
            replay();
        }
    }
}

fn timer(stream: &CudaStream) -> cudarc::driver::CudaEvent {
    stream
        .context()
        .new_event(Some(CUevent_flags::CU_EVENT_DEFAULT))
        .unwrap()
}

struct Product {
    a: CudaSlice<f32>,
    b: CudaSlice<f32>,
    c: CudaSlice<f32>,
    output: CudaSlice<float2>,
    blas: CudaBlas,
    cfg: GemmConfig<f32>,
    fft: Plan,
}

impl Product {
    fn new(stream: &Arc<CudaStream>, n: i32) -> Self {
        let side = n as usize;
        Self {
            a: stream.alloc_zeros(side * side).unwrap(),
            b: stream.alloc_zeros(side * side).unwrap(),
            c: stream.alloc_zeros(side * side).unwrap(),
            output: stream.alloc_zeros(side * (side / 2 + 1)).unwrap(),
            blas: CudaBlas::new(stream.clone()).unwrap(),
            cfg: gemm_config(n),
            fft: Plan::new(stream, |handle| {
                // SAFETY: The handle is new and both dimensions are positive.
                unsafe { fft::make_plan_2d(handle, n, n, CUFFT_R2C) }.unwrap();
            }),
        }
    }

    fn step(&mut self) {
        // SAFETY: A, B, and C are separate contiguous n-by-n matrices on one stream.
        unsafe { self.blas.gemm(self.cfg, &self.a, &self.b, &mut self.c) }.unwrap();
        let stream = self.c.stream();
        let (src, _read) = self.c.device_ptr(stream);
        let (dst, _write) = self.output.device_ptr_mut(stream);
        // SAFETY: The n² real inputs and n × (n/2 + 1) complex outputs use separate storage.
        unsafe { fft::exec_r2c(self.fft.0, src as *mut f32, dst as *mut float2) }.unwrap();
    }

    fn group(&mut self, depth: usize) {
        for _ in 0..depth {
            self.step();
        }
    }
}

fn measure(stream: &Arc<CudaStream>, n: i32, batch: usize, depth: usize) {
    let side = n as usize;
    let ctx = stream.context();
    // SAFETY: Fill both inputs before upload. Read the result only after the full download.
    let (mut input, mut initial, mut result) = unsafe {
        (
            ctx.alloc_pinned_with_flags::<f32>(side * side, 0).unwrap(),
            ctx.alloc_pinned_with_flags::<f32>(side * side, 0).unwrap(),
            ctx.alloc_pinned_with_flags::<float2>(side * (side / 2 + 1), 0)
                .unwrap(),
        )
    };
    input.as_mut_slice().unwrap().fill(1.0);
    input.as_mut_slice().unwrap()[0] = 3.0;
    initial.as_mut_slice().unwrap().fill(0.0);
    let mut product = Product::new(stream, n);
    let start = timer(stream);
    let end = timer(stream);
    let upload = |p: &mut Product, initial: &_| {
        stream.memcpy_htod(&input, &mut p.a).unwrap();
        stream.memcpy_htod(&input, &mut p.b).unwrap();
        stream.memcpy_htod(initial, &mut p.c).unwrap();
    };
    upload(&mut product, &initial);
    product.step();
    stream.synchronize().unwrap();
    let graph = capture(stream, || product.group(depth));
    graph.launch().unwrap();
    stream.synchronize().unwrap();
    let trials = if depth == 1 { 80 } else { 16 };
    for trial in 0..trials {
        let steps = if trial < 16 { batch } else { 1 };
        initial.as_mut_slice().unwrap()[0] = (4 * trial * steps) as f32;
        let before = Instant::now();
        upload(&mut product, &initial);
        if steps > 1 {
            start.record(stream).unwrap();
        }
        dispatch(
            trial,
            steps / depth,
            || product.group(depth),
            || graph.launch().unwrap(),
        );
        if steps > 1 {
            end.record(stream).unwrap();
        }
        stream.memcpy_dtoh(&product.output, &mut result).unwrap();
        stream.synchronize().unwrap();
        let ns = before.elapsed().as_nanos() as f64;
        let elapsed = if steps > 1 {
            f64::from(start.elapsed_ms(&end).unwrap()) * 1e6
        } else {
            ns
        };
        check_spectrum(result.as_slice().unwrap(), side, trial, steps);
        println!("chain {n} {depth} {trial} {steps} {elapsed}");
    }
}

const FRAMES: usize = 8;
const SAMPLES: usize = 1024;
const BINS: usize = SAMPLES / 2 + 1;
const PAIRS: usize = 512;

fn check_frames(result: &[float2], trial: usize) {
    let phase = [(1., 0.), (0., -1.), (-1., 0.), (0., 1.)];
    for (frame, bins) in result.chunks_exact(BINS).enumerate() {
        let amplitude = (trial * 2 * FRAMES + frame + 1) as f32;
        for (bin, v) in bins.iter().enumerate() {
            let (re, im) = phase[bin % 4];
            assert_eq!(
                (v.x, v.y),
                (amplitude + re, im),
                "trial {trial}, frame {frame}, bin {bin}"
            );
        }
    }
}

fn fft_groups(first: &Arc<CudaStream>, second: &Arc<CudaStream>, batch: usize) {
    let streams = if Arc::ptr_eq(first, second) { 1 } else { 2 };
    let mut input = vec![0.0f32; 2 * FRAMES * SAMPLES];
    let mut src = first.alloc_zeros::<f32>(input.len()).unwrap();
    let mut result = vec![float2 { x: 0., y: 0. }; 2 * FRAMES * BINS];
    let mut dst = first.alloc_zeros::<float2>(result.len()).unwrap();
    let configure = |handle| {
        // SAFETY: The handle is new and both lengths fit in an i32.
        unsafe { fft::make_plan_1d(handle, SAMPLES as i32, CUFFT_R2C, batch as i32) }.unwrap();
    };
    let left = Plan::new(first, configure);
    let right = Plan::new(second, configure);
    let transform =
        |plan: &Plan, offset: usize, src: &CudaSlice<f32>, dst: &mut CudaSlice<float2>| {
            let stream = if offset == 0 { first } else { second };
            let (x, _read) = src.device_ptr(stream);
            let (y, _write) = dst.device_ptr_mut(stream);
            for i in (offset..offset + FRAMES).step_by(batch) {
                // SAFETY: Each stream uses a disjoint half of both allocations. The events join them before the read.
                unsafe {
                    fft::exec_r2c(
                        plan.0,
                        (x as *mut f32).add(i * SAMPLES),
                        (y as *mut float2).add(i * BINS),
                    )
                }
                .unwrap();
            }
        };
    let a = capture(first, || transform(&left, 0, &src, &mut dst));
    let b = capture(second, || transform(&right, FRAMES, &src, &mut dst));
    let (start, done, end) = (timer(first), timer(second), timer(first));
    for trial in 0..16 {
        for (frame, data) in input.chunks_exact_mut(SAMPLES).enumerate() {
            data[0] = (trial * 2 * FRAMES + frame + 1) as f32;
            data[SAMPLES / 4] = 1.;
        }
        first.memcpy_htod(&input, &mut src).unwrap();
        first.synchronize().unwrap();
        start.record(first).unwrap();
        second.wait(&start).unwrap();
        dispatch(
            trial,
            PAIRS,
            || {
                transform(&left, 0, &src, &mut dst);
                transform(&right, FRAMES, &src, &mut dst);
            },
            || {
                a.launch().unwrap();
                b.launch().unwrap();
            },
        );
        done.record(second).unwrap();
        first.wait(&done).unwrap();
        end.record(first).unwrap();
        first.synchronize().unwrap();
        let ns = f64::from(start.elapsed_ms(&end).unwrap()) * 1e6;
        first.memcpy_dtoh(&dst, &mut result).unwrap();
        first.synchronize().unwrap();
        check_frames(&result, trial);
        println!("fft {streams} {batch} {trial} {PAIRS} {ns}");
    }
}

fn main() {
    let ctx = CudaContext::new(0).unwrap();
    // SAFETY: Event waits order all access to buffers shared by the two streams.
    unsafe {
        ctx.disable_event_tracking();
    }
    let stream = ctx.new_stream().unwrap();
    for (n, steps) in [(64, 4096), (256, 1024)] {
        for depth in [1, 8, 32] {
            measure(&stream, n, steps, depth);
        }
    }
    compare_streams(&ctx, &stream);
    ctx.check_err().unwrap();
}

fn compare_streams(ctx: &Arc<CudaContext>, stream: &Arc<CudaStream>) {
    let other = ctx.new_stream().unwrap();
    for second in [stream, &other] {
        for batch in [1, FRAMES] {
            fft_groups(stream, second, batch);
        }
    }
}

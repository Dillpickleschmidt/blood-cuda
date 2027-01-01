//! Measure a matrix product and a real FFT on one stream with cudarc.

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
    fn new(stream: &CudaStream, n: i32) -> Self {
        let plan = Self(fft::create().unwrap());
        // SAFETY: Configure the new handle before any work enters the stream.
        unsafe {
            sys::cufftSetPlanPropertyInt64(plan.0, NVFFT_PLAN_PROPERTY_INT64_PATIENT_JIT, 1)
                .result()
                .unwrap();
            fft::make_plan_2d(plan.0, n, n, CUFFT_R2C).unwrap();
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

fn capture(stream: &Arc<CudaStream>, mut step: impl FnMut()) -> CudaGraph {
    step();
    stream.synchronize().unwrap();
    stream
        .begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
        .unwrap();
    step();
    stream
        .end_capture(CUgraphInstantiate_flags(0))
        .unwrap()
        .unwrap()
}

fn dispatch(trial: usize, steps: usize, graph: &CudaGraph, mut step: impl FnMut()) {
    for _ in 0..steps {
        if trial.is_multiple_of(2) {
            step();
        } else {
            graph.launch().unwrap();
        }
    }
}

fn measure(stream: &Arc<CudaStream>, n: i32, batch: usize) {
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
    let mut a = stream.clone_htod(&input).unwrap();
    let mut b = stream.clone_htod(&input).unwrap();
    let mut c = stream.clone_htod(&initial).unwrap();
    let mut output = stream.alloc_zeros::<float2>(result.len()).unwrap();
    let event = || {
        stream
            .context()
            .new_event(Some(CUevent_flags::CU_EVENT_DEFAULT))
            .unwrap()
    };
    let start = event();
    let end = event();
    let blas = CudaBlas::new(stream.clone()).unwrap();
    let plan = Plan::new(stream, n);
    let cfg = gemm_config(n);
    let step = |a: &_, b: &_, c: &mut CudaSlice<f32>, output: &mut CudaSlice<float2>| {
        // SAFETY: A, B, and C are separate contiguous n-by-n matrices on one stream.
        unsafe { blas.gemm(cfg, a, b, c) }.unwrap();
        let (src, _read) = c.device_ptr(stream);
        let (dst, _write) = output.device_ptr_mut(stream);
        // SAFETY: The n² real inputs and n × (n/2 + 1) complex outputs use separate storage.
        unsafe { fft::exec_r2c(plan.0, src as *mut f32, dst as *mut float2) }.unwrap();
    };
    let graph = capture(stream, || step(&a, &b, &mut c, &mut output));
    graph.launch().unwrap();
    stream.synchronize().unwrap();
    for trial in 0..80 {
        let steps = if trial < 16 { batch } else { 1 };
        initial.as_mut_slice().unwrap()[0] = (4 * trial * steps) as f32;
        let before = Instant::now();
        stream.memcpy_htod(&input, &mut a).unwrap();
        stream.memcpy_htod(&input, &mut b).unwrap();
        stream.memcpy_htod(&initial, &mut c).unwrap();
        if steps > 1 {
            start.record(stream).unwrap();
        }
        dispatch(trial, steps, &graph, || step(&a, &b, &mut c, &mut output));
        if steps > 1 {
            end.record(stream).unwrap();
        }
        stream.memcpy_dtoh(&output, &mut result).unwrap();
        stream.synchronize().unwrap();
        let ns = before.elapsed().as_nanos() as f64;
        let elapsed = if steps > 1 {
            f64::from(start.elapsed_ms(&end).unwrap()) * 1e6
        } else {
            ns
        };
        check_spectrum(result.as_slice().unwrap(), side, trial, steps);
        println!("{n} {trial} {steps} {elapsed}");
    }
}

fn main() {
    let ctx = CudaContext::new(0).unwrap();
    // SAFETY: All allocation, work, and release use the same stream.
    unsafe {
        ctx.disable_event_tracking();
    }
    let stream = ctx.new_stream().unwrap();
    measure(&stream, 64, 4096);
    measure(&stream, 256, 1024);
    ctx.check_err().unwrap();
}

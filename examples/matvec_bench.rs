//! Per-format Metal matvec bandwidth microbenchmark (decode shapes).
//!
//! `cargo run --release --example matvec_bench [TYPE|deltanet]`
//! `cargo run --release --example matvec_bench gemm [TYPE]` (batched prefill `gemm_*` kernels)
//! `cargo run --release --example matvec_bench verify [TYPE]` (`gemm_*` vs `matvec_*` at the small
//! batch sizes speculative verification uses, Qwen3.8-27B shapes)
//! `cargo run --release --example matvec_bench multivec` (`multivec{2,4,8}_iq2_xxs` vs `gemm_iq2_xxs`)

use std::ffi::c_void;
use std::ptr::NonNull;

use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
    MTLSize,
};
use silicon_infer::gguf::GgmlType;
use silicon_infer::metal::buffers::{alloc_shared, IqGrids};
use silicon_infer::metal::device::{gemm_grid, gemm_t8_grid, MetalDevice, GEMM_TG_THREADS};
use silicon_infer::quant;

#[repr(C)]
struct MatvecParams {
    n_in: u32,
    n_out: u32,
    row_bytes: u32,
    _pad: u32,
}

fn size1d(x: usize) -> MTLSize {
    MTLSize { width: x, height: 1, depth: 1 }
}

fn main() {
    let filter = std::env::args().nth(1);
    let mut dev = MetalDevice::new().expect("metal");
    for name in ["multivec4_iq2_xxs", "multivec8_iq2_xxs"] {
        dev.compile_one(name).expect("multivec pipeline");
    }
    let grids = IqGrids::to_metal_buffer(&dev.device).unwrap();
    if filter.as_deref() == Some("multivec") {
        bench_multivec(&dev, &grids);
        return;
    }
    if let Some(mode @ ("gemm" | "verify")) = filter.as_deref() {
        bench_gemm(&dev, &grids, std::env::args().nth(2), mode == "verify");
        return;
    }
    let types = [
        GgmlType::Q8_0,
        GgmlType::Q2K,
        GgmlType::Q4K,
        GgmlType::Q6K,
        GgmlType::IQ4XS,
        GgmlType::IQ3XXS,
        GgmlType::IQ3S,
        GgmlType::IQ2XXS,
        GgmlType::IQ2XS,
        GgmlType::IQ2S,
        GgmlType::IQ1S,
        GgmlType::IQ1M,
    ];
    // (n_in, n_out): Qwen3.8-27B ffn_gate/up, ffn_down, attn_qkv.
    let shapes = [(5120usize, 17408usize), (17408, 5120), (5120, 10240)];
    let iters = 50;

    println!("{:>8} {:>13} {:>9} {:>9} {:>8}", "type", "shape", "MB", "us", "GB/s");
    for &ty in &types {
        if let Some(ref f) = filter {
            if f == "deltanet" || !ty.name().eq_ignore_ascii_case(f) {
                continue;
            }
        }
        for &(n_in, n_out) in &shapes {
            let row_bytes = quant::row_byte_len(ty, n_in);
            let w_len = row_bytes * n_out;
            let w = alloc_shared(&dev.device, w_len).unwrap();
            let x = alloc_shared(&dev.device, n_in * 4).unwrap();
            let y = alloc_shared(&dev.device, n_out * 4).unwrap();
            unsafe {
                std::ptr::write_bytes(w.contents().as_ptr() as *mut u8, 0x11, w_len);
                let xs = std::slice::from_raw_parts_mut(x.contents().as_ptr() as *mut f32, n_in);
                for (i, v) in xs.iter_mut().enumerate() {
                    *v = ((i % 17) as f32 - 8.0) * 0.01;
                }
            }
            let p = MatvecParams {
                n_in: n_in as u32,
                n_out: n_out as u32,
                row_bytes: row_bytes as u32,
                _pad: 0,
            };
            let rows_per_tg = silicon_infer::metal::device::matvec_rows_per_tg(ty);

            let mut best = f64::MAX;
            for _ in 0..3 {
                let cmd = dev.queue.commandBuffer().unwrap();
                let enc = cmd.computeCommandEncoder().unwrap();
                enc.setComputePipelineState(dev.matvec_pipeline(ty));
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(&*w), 0, 0);
                    enc.setBuffer_offset_atIndex(Some(&*x), 0, 1);
                    enc.setBuffer_offset_atIndex(Some(&*y), 0, 2);
                    enc.setBuffer_offset_atIndex(Some(&*grids), 0, 3);
                    let ptr = NonNull::new_unchecked((&p as *const MatvecParams) as *mut c_void);
                    enc.setBytes_length_atIndex(ptr, std::mem::size_of::<MatvecParams>(), 4);
                }
                for _ in 0..iters {
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        size1d(n_out.div_ceil(rows_per_tg)),
                        size1d(128),
                    );
                }
                enc.endEncoding();
                cmd.commit();
                cmd.waitUntilCompleted();
                let ms = (cmd.GPUEndTime() - cmd.GPUStartTime()) * 1000.0 / iters as f64;
                best = best.min(ms);
            }
            let _: &ProtocolObject<dyn MTLBuffer> = &y;
            println!(
                "{:>8} {:>13} {:>9.1} {:>9.1} {:>8.1}",
                ty.name(),
                format!("{n_in}x{n_out}"),
                w_len as f64 / 1e6,
                best * 1000.0,
                w_len as f64 / (best / 1000.0) / 1e9
            );
        }
    }

    if filter.as_deref().map_or(true, |f| f == "deltanet") {
        bench_deltanet(&dev);
    }
}

#[repr(C)]
struct DeltaParams {
    n_v_heads: u32,
    n_k_heads: u32,
    d_state: u32,
    t_len: u32,
}

/// One decode step of `qwen35_deltanet_f32` at Qwen3.8-27B shapes (48 V-heads, 16 K-heads, S=128).
fn bench_deltanet(dev: &MetalDevice) {
    let (n_v, n_k, s) = (48usize, 16usize, 128usize);
    let f = |n: usize, v: f32| {
        let b = alloc_shared(&dev.device, n * 4).unwrap();
        unsafe {
            std::slice::from_raw_parts_mut(b.contents().as_ptr() as *mut f32, n).fill(v);
        }
        b
    };
    let q = f(n_k * s, 0.05);
    let k = f(n_k * s, 0.05);
    let v = f(n_v * s, 0.1);
    let alpha = f(n_v, 0.0);
    let beta = f(n_v, 0.0);
    let dt = f(n_v, 1.0);
    let a = f(n_v, -0.1);
    let y = f(n_v * s, 0.0);
    // One state per layer so each step misses cache like a real decode.
    let layers = 48;
    let states: Vec<_> = (0..layers).map(|_| f(n_v * s * s, 0.01)).collect();
    let p = DeltaParams { n_v_heads: n_v as u32, n_k_heads: n_k as u32, d_state: s as u32, t_len: 1 };

    let mut best = f64::MAX;
    for _ in 0..3 {
        let cmd = dev.queue.commandBuffer().unwrap();
        let enc = cmd.computeCommandEncoder().unwrap();
        enc.setComputePipelineState(dev.pipeline("qwen35_deltanet_f32"));
        for st in &states {
            unsafe {
                for (i, b) in [&q, &k, &v, &alpha, &beta, &dt, &a].iter().enumerate() {
                    enc.setBuffer_offset_atIndex(Some(&***b), 0, i);
                }
                enc.setBuffer_offset_atIndex(Some(&**st), 0, 7);
                enc.setBuffer_offset_atIndex(Some(&*y), 0, 8);
                let ptr = NonNull::new_unchecked((&p as *const DeltaParams) as *mut c_void);
                enc.setBytes_length_atIndex(ptr, std::mem::size_of::<DeltaParams>(), 9);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize { width: n_v, height: s.div_ceil(16), depth: 1 },
                size1d(128),
            );
        }
        enc.endEncoding();
        cmd.commit();
        cmd.waitUntilCompleted();
        best = best.min((cmd.GPUEndTime() - cmd.GPUStartTime()) * 1000.0);
    }
    let state_mb = (layers * n_v * s * s * 4) as f64 / 1e6;
    println!(
        "\ndeltanet x{layers} layers: {best:.2} ms/token ({state_mb:.0} MB state, {:.1} GB/s for one read+write)",
        2.0 * state_mb / 1e3 / (best / 1000.0)
    );
}

#[repr(C)]
struct GemmParams {
    n_in: u32,
    n_out: u32,
    row_bytes: u32,
    t_len: u32,
}

/// Dense `gemm_*` prefill kernels at the `(n_in, n_out)` shapes of the supported models.
fn bench_gemm(
    dev: &MetalDevice,
    grids: &ProtocolObject<dyn MTLBuffer>,
    only: Option<String>,
    verify: bool,
) {
    use GgmlType::*;
    // Nemotron 8B, Qwen3.8-27B and Inkling-2-Mini (d = 2304 attention) projections.
    const NEMO: &[(usize, usize)] = &[(4096, 14336), (14336, 4096), (4096, 1024)];
    const QWEN: &[(usize, usize)] = &[(5120, 17408), (17408, 5120)];
    const INKL: &[(usize, usize)] = &[(2304, 3072), (3072, 2304)];
    let cases: [(GgmlType, Vec<(usize, usize)>); 12] = [
        (Q5K, [NEMO, INKL].concat()),
        (Q6K, vec![(14336, 4096), (2304, 3072)]),
        (Q4K, vec![(5120, 17408), (2304, 3072)]),
        (Q8_0, vec![(5120, 17408), (5120, 48)]),
        (BF16, vec![(2304, 24)]),
        (IQ1M, QWEN.to_vec()),
        (IQ1S, QWEN.to_vec()),
        (IQ2XXS, QWEN.to_vec()),
        (IQ2XS, QWEN.to_vec()),
        (IQ2S, QWEN.to_vec()),
        (IQ3XXS, [QWEN, INKL].concat()),
        (IQ3S, QWEN.to_vec()),
    ];
    let verify_cases: Vec<(GgmlType, Vec<(usize, usize)>)> = vec![
        (IQ2XXS, QWEN.to_vec()),
        (IQ2S, QWEN.to_vec()),
        (IQ3XXS, QWEN.to_vec()),
        (IQ1S, QWEN.to_vec()),
        (IQ2XS, QWEN.to_vec()),
        (Q4K, vec![(5120, 248320)]),
    ];
    let cases = if verify { verify_cases } else { cases.to_vec() };
    let ts: &[usize] = if verify { &[1, 3, 5, 7, 8, 9, 16] } else { &[8, 18, 32, 64] };
    let max_t = *ts.iter().max().unwrap();
    print!("{:>8} {:>12}", "type", "shape");
    if verify {
        print!(" {:>9}", "matvec ms");
    }
    for &t in ts {
        print!(" {:>14}", format!("T={t} ms/GF"));
    }
    println!();
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut rand = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for (ty, shapes) in cases {
        if only.as_ref().is_some_and(|f| !ty.name().eq_ignore_ascii_case(f)) {
            continue;
        }
        for (n_in, n_out) in shapes {
            let row_bytes = quant::row_byte_len(ty, n_in);
            let w_len = row_bytes * n_out;
            let w = alloc_shared(&dev.device, w_len).unwrap();
            let x = alloc_shared(&dev.device, max_t * n_in * 4).unwrap();
            let y = alloc_shared(&dev.device, max_t * n_out * 4).unwrap();
            unsafe {
                // Random weight bytes so grid lookups do not all hit one cache line.
                let ws = std::slice::from_raw_parts_mut(w.contents().as_ptr() as *mut u8, w_len);
                for c in ws.chunks_mut(8) {
                    c.copy_from_slice(&rand().to_le_bytes()[..c.len()]);
                }
                let xs = std::slice::from_raw_parts_mut(x.contents().as_ptr() as *mut f32, max_t * n_in);
                for (i, v) in xs.iter_mut().enumerate() {
                    *v = ((i % 17) as f32 - 8.0) * 0.01;
                }
            }
            print!("{:>8} {:>12}", ty.name(), format!("{n_in}x{n_out}"));
            if verify {
                print!(" {:>9.1}", time_matvec(dev, grids, ty, (n_in, n_out), [&w, &x, &y]));
            }
            // In `verify` mode a second row times the small-batch `gemm_t8_*` kernels.
            for t8 in [false, true] {
                if t8 && !verify {
                    break;
                }
                if t8 {
                    print!("\n{:>8} {:>12} {:>9}", "", "gemm_t8", "");
                }
            for &t_len in ts {
                let p = GemmParams {
                    n_in: n_in as u32,
                    n_out: n_out as u32,
                    row_bytes: row_bytes as u32,
                    t_len: t_len as u32,
                };
                let flops = 2.0 * (n_in * n_out * t_len) as f64;
                let iters = ((3e10 / flops) as usize).clamp(1, 200);
                let mut best = f64::MAX;
                for _ in 0..3 {
                    let cmd = dev.queue.commandBuffer().unwrap();
                    let enc = cmd.computeCommandEncoder().unwrap();
                    let (pipeline, grid) = if t8 {
                        (dev.gemm_t8_pipeline(ty), gemm_t8_grid(n_out, t_len))
                    } else {
                        (dev.gemm_pipeline(ty), gemm_grid(n_out, t_len))
                    };
                    enc.setComputePipelineState(pipeline);
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(&*w), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(&*x), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(&*y), 0, 2);
                        enc.setBuffer_offset_atIndex(Some(grids), 0, 3);
                        let ptr = NonNull::new_unchecked((&p as *const GemmParams) as *mut c_void);
                        enc.setBytes_length_atIndex(ptr, std::mem::size_of::<GemmParams>(), 4);
                    }
                    for _ in 0..iters {
                        enc.dispatchThreadgroups_threadsPerThreadgroup(grid, size1d(GEMM_TG_THREADS));
                    }
                    enc.endEncoding();
                    cmd.commit();
                    cmd.waitUntilCompleted();
                    best = best.min((cmd.GPUEndTime() - cmd.GPUStartTime()) * 1000.0 / iters as f64);
                }
                print!(" {:>14}", format!("{:.1}/{:.0}", best, flops / best / 1e6));
            }
            }
            println!();
        }
    }
}

/// Best-of-3 GPU milliseconds for one `matvec_*` of `w` against the first row of `x`.
fn time_matvec(
    dev: &MetalDevice,
    grids: &ProtocolObject<dyn MTLBuffer>,
    ty: GgmlType,
    (n_in, n_out): (usize, usize),
    [w, x, y]: [&ProtocolObject<dyn MTLBuffer>; 3],
) -> f64 {
    let p = MatvecParams {
        n_in: n_in as u32,
        n_out: n_out as u32,
        row_bytes: quant::row_byte_len(ty, n_in) as u32,
        _pad: 0,
    };
    let rows_per_tg = silicon_infer::metal::device::matvec_rows_per_tg(ty);
    let mut best = f64::MAX;
    for _ in 0..3 {
        let cmd = dev.queue.commandBuffer().unwrap();
        let enc = cmd.computeCommandEncoder().unwrap();
        enc.setComputePipelineState(dev.matvec_pipeline(ty));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(w), 0, 0);
            enc.setBuffer_offset_atIndex(Some(x), 0, 1);
            enc.setBuffer_offset_atIndex(Some(y), 0, 2);
            enc.setBuffer_offset_atIndex(Some(grids), 0, 3);
            let ptr = NonNull::new_unchecked((&p as *const MatvecParams) as *mut c_void);
            enc.setBytes_length_atIndex(ptr, std::mem::size_of::<MatvecParams>(), 4);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(n_out.div_ceil(rows_per_tg)), size1d(128));
        enc.endEncoding();
        cmd.commit();
        cmd.waitUntilCompleted();
        best = best.min((cmd.GPUEndTime() - cmd.GPUStartTime()) * 1000.0);
    }
    best
}

/// `multivec{2,4,8}_iq2_xxs` against `matvec` and `gemm`, on the 27B's `IQ2_XXS` shapes.
fn bench_multivec(dev: &MetalDevice, grids: &ProtocolObject<dyn MTLBuffer>) {
    let ty = GgmlType::IQ2XXS;
    let ts = [1usize, 2, 3, 4, 5, 7, 8, 9, 16];
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    for (n_in, n_out) in [(5120usize, 17408usize), (17408, 5120), (5120, 10240)] {
        let row_bytes = quant::row_byte_len(ty, n_in);
        let w = alloc_shared(&dev.device, row_bytes * n_out).unwrap();
        let x = alloc_shared(&dev.device, 16 * n_in * 4).unwrap();
        let y = alloc_shared(&dev.device, 16 * n_out * 4).unwrap();
        unsafe {
            for c in std::slice::from_raw_parts_mut(w.contents().as_ptr() as *mut u8, row_bytes * n_out).chunks_mut(8) {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                c.copy_from_slice(&seed.to_le_bytes()[..c.len()]);
            }
            let xs = std::slice::from_raw_parts_mut(x.contents().as_ptr() as *mut f32, 16 * n_in);
            for (i, v) in xs.iter_mut().enumerate() {
                *v = ((i % 17) as f32 - 8.0) * 0.01;
            }
        }
        let matvec = time_matvec(dev, grids, ty, (n_in, n_out), [&w, &x, &y]);
        println!("\nIQ2_XXS {n_in}x{n_out}: matvec {matvec:.2} ms (one token)");
        println!("{:>3} {:>8} {:>8} {:>8} {:>8}", "T", "gemm", "mv2", "mv4", "mv8");
        for t_len in ts {
            let p = GemmParams {
                n_in: n_in as u32,
                n_out: n_out as u32,
                row_bytes: row_bytes as u32,
                t_len: t_len as u32,
            };
            let time = |pso: &ProtocolObject<dyn objc2_metal::MTLComputePipelineState>, grid: MTLSize, tg: usize| {
                (0..5)
                    .map(|_| {
                        let cmd = dev.queue.commandBuffer().unwrap();
                        let enc = cmd.computeCommandEncoder().unwrap();
                        enc.setComputePipelineState(pso);
                        unsafe {
                            for (i, buf) in [&*w, &*x, &*y, grids].into_iter().enumerate() {
                                enc.setBuffer_offset_atIndex(Some(buf), 0, i);
                            }
                            let ptr = NonNull::new_unchecked((&p as *const GemmParams) as *mut c_void);
                            enc.setBytes_length_atIndex(ptr, std::mem::size_of::<GemmParams>(), 4);
                        }
                        enc.dispatchThreadgroups_threadsPerThreadgroup(grid, size1d(tg));
                        enc.endEncoding();
                        cmd.commit();
                        cmd.waitUntilCompleted();
                        (cmd.GPUEndTime() - cmd.GPUStartTime()) * 1000.0
                    })
                    .fold(f64::MAX, f64::min)
            };
            print!("{t_len:>3} {:>8.2}", time(dev.gemm_pipeline(ty), gemm_grid(n_out, t_len), GEMM_TG_THREADS));
            for nt in [2usize, 4, 8] {
                let grid = MTLSize { width: n_out.div_ceil(16), height: t_len.div_ceil(nt), depth: 1 };
                print!(" {:>8.2}", time(dev.pipeline(&format!("multivec{nt}_iq2_xxs")), grid, 128));
            }
            println!();
        }
    }
}

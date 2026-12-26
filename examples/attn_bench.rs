//! Attention kernel benchmark on synthetic Q and F16 KV: the per-position kernels against the
//! block (`fa_*`) kernels, GPU ms and the largest output difference.
//!
//! `cargo run --release --example attn_bench`

use std::ffi::c_void;
use std::ptr::NonNull;

use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
    MTLSize,
};
use silicon_infer::metal::attention::{
    encode_gqa_chunk, encode_gqa_decode, encode_ring, partial_bytes, DecodeBuffers, Heads, RingExtras,
};
use silicon_infer::metal::buffers::alloc_shared;
use silicon_infer::metal::device::MetalDevice;

type Buf = ProtocolObject<dyn MTLBuffer>;
type Enc = ProtocolObject<dyn MTLComputeCommandEncoder>;

const D_REL: usize = 16;
const REL_EXTENT: usize = 1024;

#[repr(C)]
struct LlamaAttnParams {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    start_pos: u32,
    t_len: u32,
    sliding_window: u32,
    scale: f32,
    total_seq_len: u32,
}

#[repr(C)]
struct DecodeAttnParams {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    d_rel: u32,
    rel_extent: u32,
    is_local: u32,
    sliding_window: u32,
    pos: u32,
    n_entries: u32,
    _pad: [u32; 3],
}

fn set_buf(enc: &Enc, buf: &Buf, index: usize) {
    unsafe { enc.setBuffer_offset_atIndex(Some(buf), 0, index) }
}

fn set_bytes<T>(enc: &Enc, val: &T, index: usize) {
    let ptr = NonNull::new(val as *const T as *mut c_void).unwrap();
    unsafe { enc.setBytes_length_atIndex(ptr, std::mem::size_of::<T>(), index) }
}

/// Best-of-3 GPU milliseconds per repetition of `encode`.
fn time(dev: &MetalDevice, iters: usize, encode: &dyn Fn(&Enc)) -> f64 {
    (0..3)
        .map(|_| {
            let cmd = dev.queue.commandBuffer().unwrap();
            let enc = cmd.computeCommandEncoder().unwrap();
            for _ in 0..iters {
                encode(&enc);
            }
            enc.endEncoding();
            cmd.commit();
            cmd.waitUntilCompleted();
            (cmd.GPUEndTime() - cmd.GPUStartTime()) * 1000.0 / iters as f64
        })
        .fold(f64::MAX, f64::min)
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// Uniform in [-scale, scale].
    fn f32(&mut self, scale: f32) -> f32 {
        ((self.next() % 20001) as f32 / 10000.0 - 1.0) * scale
    }
    /// F16 bits with magnitude in [0.125, 1).
    fn f16(&mut self) -> u16 {
        let r = self.next();
        let exp = 12 + (r % 3) as u16;
        (((r >> 8) as u16 & 1) << 15) | (exp << 10) | ((r >> 16) as u16 & 0x3ff)
    }
}

fn f32_buf(dev: &MetalDevice, len: usize, mut f: impl FnMut(usize) -> f32) -> objc2::rc::Retained<Buf> {
    let buf = alloc_shared(&dev.device, len * 4).unwrap();
    let s = unsafe { std::slice::from_raw_parts_mut(buf.contents().as_ptr() as *mut f32, len) };
    s.iter_mut().enumerate().for_each(|(i, v)| *v = f(i));
    buf
}

fn read(buf: &Buf, len: usize) -> Vec<f32> {
    unsafe { std::slice::from_raw_parts(buf.contents().as_ptr() as *const f32, len) }.to_vec()
}

fn max_rel_diff(a: &[f32], b: &[f32]) -> f32 {
    assert!(a.iter().chain(b).all(|v| v.is_finite()), "non-finite attention output");
    let scale = a.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    a.iter().zip(b).fold(0.0f32, |m, (x, y)| m.max((x - y).abs())) / scale.max(1e-30)
}

fn main() {
    let dev = MetalDevice::new().expect("metal");
    // (label, heads, kv heads, head_dim, Inkling ring window: None = llama/qwen kernel)
    let shapes: [(&str, usize, usize, usize, Option<usize>); 4] = [
        ("27B 24/4/256", 24, 4, 256, None),
        ("0.8B 8/2/256", 8, 2, 256, None),
        ("inkl global", 24, 8, 128, Some(0)),
        ("inkl local1k", 24, 8, 128, Some(1024)),
    ];
    println!(
        "{:14} {:>6} | {:>9} {:>9} {:>7} {:>9} | {:>11}",
        "shape", "keys", "old ms", "new ms", "speedup", "max diff", "old T=64 ms"
    );
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for (label, n_heads, n_kv, hd, ring) in shapes {
        for n in [16usize, 128, 512, 2048, 8192, 16384] {
            if ring.is_some_and(|w| w > 0 && n > w) {
                continue;
            }
            let kv_len = n * n_kv * hd;
            let half = |rng: &mut Rng| {
                let buf = alloc_shared(&dev.device, kv_len * 2).unwrap();
                let s = unsafe { std::slice::from_raw_parts_mut(buf.contents().as_ptr() as *mut u16, kv_len) };
                s.iter_mut().for_each(|v| *v = rng.f16());
                buf
            };
            let (kv_k, kv_v) = (half(&mut rng), half(&mut rng));
            let q_dim = n_heads * hd;
            let q = f32_buf(&dev, 64 * q_dim, |_| rng.f32(1.0));
            let out = f32_buf(&dev, 64 * q_dim, |_| 0.0);
            let partial = alloc_shared(&dev.device, partial_bytes(n_heads, hd, 64)).unwrap();
            let r = f32_buf(&dev, 64 * n_heads * D_REL, |_| rng.f32(0.1));
            let rel = f32_buf(&dev, REL_EXTENT * D_REL, |_| rng.f32(1.0));
            let sink = f32_buf(&dev, 64 * n_heads, |_| rng.f32(1.0));
            let gate = f32_buf(&dev, 64 * q_dim, |_| rng.f32(2.0));
            let abs_pos = alloc_shared(&dev.device, n * 4).unwrap();
            let s = unsafe { std::slice::from_raw_parts_mut(abs_pos.contents().as_ptr() as *mut u32, n) };
            s.iter_mut().enumerate().for_each(|(i, v)| *v = i as u32);
            let iters = (100_000 / n).clamp(1, 100);
            let heads = Heads { n_heads, n_kv_heads: n_kv, head_dim: hd };
            let buffers = DecodeBuffers { q: &q, kv_k: &kv_k, kv_v: &kv_v, partial: &partial, out: &out };

            // The old kernel, for `t_len` queries at the end of an `n`-key history.
            let old = |enc: &Enc, t_len: usize| {
                if let Some(window) = ring {
                    let p = DecodeAttnParams {
                        n_heads: n_heads as u32,
                        n_kv_heads: n_kv as u32,
                        head_dim: hd as u32,
                        d_rel: D_REL as u32,
                        rel_extent: REL_EXTENT as u32,
                        is_local: u32::from(window > 0),
                        sliding_window: window as u32,
                        pos: n as u32 - 1,
                        n_entries: n as u32,
                        _pad: [0; 3],
                    };
                    enc.setComputePipelineState(dev.pipeline("decode_attention_f32"));
                    for (i, b) in [&q, &r, &kv_k, &kv_v, &abs_pos, &rel, &sink, &gate, &out].iter().enumerate() {
                        set_buf(enc, b, i);
                    }
                    set_bytes(enc, &p, 9);
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        MTLSize { width: n_heads, height: 1, depth: 1 },
                        MTLSize { width: 128, height: 1, depth: 1 },
                    );
                } else {
                    let p = LlamaAttnParams {
                        n_heads: n_heads as u32,
                        n_kv_heads: n_kv as u32,
                        head_dim: hd as u32,
                        start_pos: (n - t_len) as u32,
                        t_len: t_len as u32,
                        sliding_window: 0,
                        scale: 1.0 / (hd as f32).sqrt(),
                        total_seq_len: 0,
                    };
                    enc.setComputePipelineState(dev.pipeline("llama_gqa_attention_f32"));
                    for (i, b) in [&q, &kv_k, &kv_v, &out].iter().enumerate() {
                        set_buf(enc, b, i);
                    }
                    set_bytes(enc, &p, 4);
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        MTLSize { width: n_heads, height: t_len, depth: 1 },
                        MTLSize { width: 128, height: 1, depth: 1 },
                    );
                }
            };
            let new = |enc: &Enc, t_len: usize| match ring {
                Some(window) => {
                    let extras = RingExtras {
                        r: &r,
                        kv_abs_pos: &abs_pos,
                        rel_bias: (&rel, 0),
                        sink: &sink,
                        gate: &gate,
                        pos: n - t_len,
                        sliding_window: window,
                        d_rel: D_REL,
                        rel_extent: REL_EXTENT,
                    };
                    encode_ring(&dev, enc, &buffers, &extras, heads, n, t_len);
                }
                None => encode_gqa_decode(&dev, enc, &buffers, heads, 0, n),
            };

            let old_ms = time(&dev, iters, &|enc| old(enc, 1));
            let a = read(&out, q_dim);
            let new_ms = time(&dev, iters, &|enc| new(enc, 1));
            let diff = max_rel_diff(&a, &read(&out, q_dim));
            let wide = if ring.is_none() && n >= 64 {
                format!("{:.2}", time(&dev, 1, &|enc| old(enc, 64)))
            } else {
                "-".into()
            };
            if ring.is_some() && n >= 64 {
                let dec = |enc: &Enc| {
                    let p = [n_heads, n_kv, hd, D_REL, REL_EXTENT, usize::from(ring != Some(0)), ring.unwrap(), n - 64, 64, n, 0, 0]
                        .map(|v| v as u32);
                    enc.setComputePipelineState(dev.pipeline("prefill_attention_f32"));
                    for (i, b) in [&q, &r, &kv_k, &kv_v, &abs_pos, &rel, &sink, &gate, &out].iter().enumerate() {
                        set_buf(enc, b, i);
                    }
                    set_bytes(enc, &p, 9);
                    enc.dispatchThreadgroups_threadsPerThreadgroup(
                        MTLSize { width: n_heads, height: 64, depth: 1 },
                        MTLSize { width: 128, height: 1, depth: 1 },
                    );
                };
                let old_ms = time(&dev, 1, &dec);
                let a = read(&out, 64 * q_dim);
                let new_ms = time(&dev, 1, &|enc| new(enc, 64));
                let diff = max_rel_diff(&a, &read(&out, 64 * q_dim));
                println!(
                    "{label:14} {n:>6} | {old_ms:>9.2} {new_ms:>9.2} {:>6.2}x {diff:>9.1e} | T=64 prefill",
                    old_ms / new_ms
                );
            }
            if ring.is_none() && n >= 64 {
                for t_len in [2usize, 8, 64] {
                    let old_ms = time(&dev, 1, &|enc| old(enc, t_len));
                    let a = read(&out, t_len * q_dim);
                    let new_ms = time(&dev, 1, &|enc| {
                        encode_gqa_chunk(&dev, enc, [&q, &kv_k, &kv_v, &out], heads, n - t_len, t_len, 0, 0)
                    });
                    let diff = max_rel_diff(&a, &read(&out, t_len * q_dim));
                    println!(
                        "{label:14} {n:>6} | {old_ms:>9.2} {new_ms:>9.2} {:>6.2}x {diff:>9.1e} | chunk T={t_len}",
                        old_ms / new_ms
                    );
                }
            }
            println!(
                "{label:14} {n:>6} | {old_ms:>9.3} {new_ms:>9.3} {:>6.2}x {diff:>9.1e} | {wide:>11}",
                old_ms / new_ms
            );
        }
    }
}

//! Integer-domain dot products that reproduce `ggml-cpu`'s ARM NEON `vec_dot` kernels bit-exactly.
//!
//! Why this module exists:
//! Dequantize-then-multiply in `f32` (see `dot_row`) is mathematically equivalent to ggml's kernels
//! but rounds differently (~1e-7 relative). On this model that difference is not harmless: every
//! quantized matmul re-quantizes its input to Q8_0/Q8_K, so a 1-ulp difference occasionally flips an
//! int8 rounding, which is amplified 10-40x per layer and finally flips near-tied MoE routing.
//!
//! The ggml kernels compute exact integer sums per block (order-independent) and only enter `f32`
//! at a few well-defined points. We reproduce exactly those points:
//! - which integer partial sums are converted to `f32` (per NEON lane for Q8_0 / Q2_0 / NVFP4,
//!   per super-block for K- and IQ-quants),
//! - the multiply/add sequence and which operations clang contracts into FMA
//!   (`-ffp-contract=on`: `a += b * c` and `vmlaq` become fused multiply-adds),
//! - horizontal reductions (`vaddvq_f32(v) == (v0 + v1) + (v2 + v3)`).
//!
//! Ported from llama.cpp `ggml/src/ggml-cpu/arch/arm/quants.c` @ 1579b0254 (MIT License,
//! Copyright (c) 2023-2024 The ggml authors). Verified bit-exact against the installed
//! `libggml-cpu` via `examples/ggml_oracle.rs`.

use super::fp4::{f16_to_f32, f32_to_f16, read_le_u16, read_le_u32, ue4m3_to_f32_half};
use super::grids::{
    IQ1S_DELTA, IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS, KVALUES_FP4,
    KVALUES_IQ4NL,
};
use crate::gguf::GgmlType;

/// One `block_q8_0`: `f16` scale (kept as the decoded `f32`) and 32 signed bytes.
#[derive(Clone, Copy)]
pub struct BlockQ8_0 {
    pub d: f32,
    pub qs: [i8; 32],
}

/// One `block_q8_K`: `f32` scale, 256 signed bytes, and 16 partial sums of 16 bytes each.
#[derive(Clone, Copy)]
pub struct BlockQ8K {
    pub d: f32,
    pub qs: [i8; 256],
    pub bsums: [i16; 16],
}

/// Activations quantized into a weight type's `vec_dot_type`.
pub enum QuantizedActs {
    Q8_0(Vec<BlockQ8_0>),
    Q8K(Vec<BlockQ8K>),
}

/// `quantize_row_q8_0` NEON path: `vcvtnq_s32_f32` rounds half to even (unlike the scalar
/// reference's `roundf`, which rounds half away from zero).
pub fn quantize_q8_0(x: &[f32]) -> Vec<BlockQ8_0> {
    assert_eq!(x.len() % 32, 0);
    x.chunks_exact(32)
        .map(|xb| {
            let amax = xb.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let d = amax / 127.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            let mut qs = [0i8; 32];
            for (q, &v) in qs.iter_mut().zip(xb) {
                *q = (v * id).round_ties_even() as i32 as i8;
            }
            // The dot kernels read the stored f16 scale, not the f32 `d`.
            BlockQ8_0 { d: f16_to_f32(f32_to_f16(d)), qs }
        })
        .collect()
}

/// Exact port of `ggml-quants.c::nearest_int` (round-half-even via magic add).
#[inline]
fn nearest_int(fval: f32) -> i32 {
    let val = fval + 12_582_912.0f32;
    (val.to_bits() as i32 & 0x007f_ffff) - 0x0040_0000
}

/// `quantize_row_q8_K_ref` (Apple targets call the reference implementation).
pub fn quantize_q8_k(x: &[f32]) -> Vec<BlockQ8K> {
    assert_eq!(x.len() % 256, 0);
    x.chunks_exact(256)
        .map(|xb| {
            let mut blk = BlockQ8K { d: 0.0, qs: [0; 256], bsums: [0; 16] };
            let (mut max, mut amax) = (0.0f32, 0.0f32);
            for &v in xb {
                if v.abs() > amax {
                    amax = v.abs();
                    max = v;
                }
            }
            if amax == 0.0 {
                return blk;
            }
            let iscale = -127.0f32 / max;
            for (q, &v) in blk.qs.iter_mut().zip(xb) {
                *q = nearest_int(iscale * v).min(127) as i8;
            }
            for (g, s) in blk.bsums.iter_mut().enumerate() {
                *s = blk.qs[g * 16..(g + 1) * 16].iter().map(|&q| q as i32).sum::<i32>() as i16;
            }
            blk.d = 1.0 / iscale;
            blk
        })
        .collect()
}

/// Returns the activation format ggml pairs with `ty`, or `None` if no integer kernel exists here.
pub fn quantize_for(ty: GgmlType, x: &[f32]) -> Option<QuantizedActs> {
    match ty {
        GgmlType::Q8_0 | GgmlType::Q2_0 | GgmlType::NVFP4 if x.len() % 32 == 0 => {
            Some(QuantizedActs::Q8_0(quantize_q8_0(x)))
        }
        GgmlType::Q4K
        | GgmlType::Q5K
        | GgmlType::Q6K
        | GgmlType::IQ1S
        | GgmlType::IQ2XXS
        | GgmlType::IQ2XS
        | GgmlType::IQ2S
        | GgmlType::IQ3XXS
        | GgmlType::IQ4XS
            if x.len() % 256 == 0 =>
        {
            Some(QuantizedActs::Q8K(quantize_q8_k(x)))
        }
        _ => None,
    }
}

/// Dispatches one weight row against pre-quantized activations.
pub fn vec_dot(ty: GgmlType, row: &[u8], acts: &QuantizedActs) -> f32 {
    match (ty, acts) {
        (GgmlType::Q8_0, QuantizedActs::Q8_0(y)) => vec_dot_q8_0(row, y),
        (GgmlType::Q2_0, QuantizedActs::Q8_0(y)) => vec_dot_q2_0(row, y),
        (GgmlType::NVFP4, QuantizedActs::Q8_0(y)) => vec_dot_nvfp4(row, y),
        (GgmlType::Q4K, QuantizedActs::Q8K(y)) => vec_dot_q4_k(row, y),
        (GgmlType::Q5K, QuantizedActs::Q8K(y)) => vec_dot_q5_k(row, y),
        (GgmlType::Q6K, QuantizedActs::Q8K(y)) => vec_dot_q6_k(row, y),
        (GgmlType::IQ1S, QuantizedActs::Q8K(y)) => vec_dot_iq1_s(row, y),
        (GgmlType::IQ2XXS, QuantizedActs::Q8K(y)) => vec_dot_iq2_xxs(row, y),
        (GgmlType::IQ2XS, QuantizedActs::Q8K(y)) => vec_dot_iq2_xs(row, y),
        (GgmlType::IQ2S, QuantizedActs::Q8K(y)) => vec_dot_iq2_s(row, y),
        (GgmlType::IQ3XXS, QuantizedActs::Q8K(y)) => vec_dot_iq3_xxs(row, y),
        (GgmlType::IQ4XS, QuantizedActs::Q8K(y)) => vec_dot_iq4_xs(row, y),
        _ => panic!("no integer kernel for {ty:?} with these activations"),
    }
}

// ---------------------------------------------------------------------------------------------
// NEON emulation helpers
// ---------------------------------------------------------------------------------------------

/// `vaddvq_f32`: pairwise `faddp`, i.e. `(v0 + v1) + (v2 + v3)`.
#[inline]
fn vaddvq_f32(v: [f32; 4]) -> f32 {
    (v[0] + v[1]) + (v[2] + v[3])
}

/// `vdotq_s32(0, a, b)`: lane `l` = sum of products of bytes `4l..4l+4`.
#[inline]
fn vdot_lanes(a: &[i8], b: &[i8]) -> [i32; 4] {
    let mut r = [0i32; 4];
    for (l, lane) in r.iter_mut().enumerate() {
        for k in 4 * l..4 * l + 4 {
            *lane += a[k] as i32 * b[k] as i32;
        }
    }
    r
}

#[inline]
fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    a.iter().zip(b).map(|(&x, &y)| x as i32 * y as i32).sum()
}

/// Applies `KSIGNS_IQ2XS[idx]` sign bits (`keven_signs_q2xs`) to 8 grid magnitudes.
#[inline]
fn signed8(grid: u64, signs_idx: usize) -> [i8; 8] {
    let g = grid.to_le_bytes();
    let s = KSIGNS_IQ2XS[signs_idx];
    let mut out = [0i8; 8];
    for j in 0..8 {
        let v = g[j] as i8;
        out[j] = if s & (1 << j) != 0 { -v } else { v };
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Q8_0-paired kernels (per-lane int -> f32 conversion matters)
// ---------------------------------------------------------------------------------------------

/// `ggml_vec_dot_q8_0_q8_0`: two lane accumulators over even/odd block pairs, `vmlaq_n_f32` (FMA).
pub fn vec_dot_q8_0(row: &[u8], y: &[BlockQ8_0]) -> f32 {
    let nb = y.len();
    let blk = |i: usize| -> (f32, &[i8]) {
        let b = &row[i * 34..(i + 1) * 34];
        (f16_to_f32(read_le_u16(b, 0)), bytemuck_i8(&b[2..34]))
    };
    let mut sumv = [[0.0f32; 4]; 2];
    let mut ib = 0;
    while ib + 1 < nb {
        for (k, acc) in sumv.iter_mut().enumerate() {
            let (dx, xq) = blk(ib + k);
            let yb = &y[ib + k];
            let lo = vdot_lanes(&xq[0..16], &yb.qs[0..16]);
            let hi = vdot_lanes(&xq[16..32], &yb.qs[16..32]);
            let scale = dx * yb.d;
            for l in 0..4 {
                acc[l] = ((lo[l] + hi[l]) as f32).mul_add(scale, acc[l]);
            }
        }
        ib += 2;
    }
    let mut sumf = vaddvq_f32(sumv[0]) + vaddvq_f32(sumv[1]);
    while ib < nb {
        let (dx, xq) = blk(ib);
        let sumi = dot_i8(xq, &y[ib].qs);
        sumf = (sumi as f32).mul_add(dx * y[ib].d, sumf);
        ib += 1;
    }
    sumf
}

/// `ggml_vec_dot_q2_0_q8_0`: 64-weight blocks (`f16 d` + 16 bytes of 2-bit codes, value = code - 1).
pub fn vec_dot_q2_0(row: &[u8], y: &[BlockQ8_0]) -> f32 {
    let mut sumv = [0.0f32; 4];
    for i in 0..y.len() / 2 {
        let b = &row[i * 18..(i + 1) * 18];
        let d0 = f16_to_f32(read_le_u16(b, 0));
        let qs = &b[2..18];
        for k in 0..2 {
            let yb = &y[2 * i + k];
            let mut w = [0i8; 32];
            for (e, wv) in w.iter_mut().enumerate() {
                let j = k * 32 + e;
                *wv = ((qs[j / 4] >> (2 * (j % 4))) & 3) as i8 - 1;
            }
            // p1 = vdot(vdot(0, qv0, y0), qv1, y1): both 16-groups land in the same lanes.
            let lo = vdot_lanes(&w[0..16], &yb.qs[0..16]);
            let hi = vdot_lanes(&w[16..32], &yb.qs[16..32]);
            let scale = d0 * yb.d;
            for l in 0..4 {
                sumv[l] = ((lo[l] + hi[l]) as f32).mul_add(scale, sumv[l]);
            }
        }
    }
    vaddvq_f32(sumv)
}

/// `ggml_vec_dot_nvfp4_q8_0` (DOTPROD path): one `f32` lane per 16-weight sub-block, `vfmaq_f32`.
pub fn vec_dot_nvfp4(row: &[u8], y: &[BlockQ8_0]) -> f32 {
    let mut acc = [0.0f32; 4];
    for ib in 0..y.len() / 2 {
        let b = &row[ib * 36..(ib + 1) * 36];
        let (dsub, qs) = (&b[0..4], &b[4..36]);
        let mut sumi = [0i32; 4];
        for (s, si) in sumi.iter_mut().enumerate() {
            let yb = &y[2 * ib + s / 2];
            let off = (s % 2) * 16;
            for j in 0..8 {
                let q = qs[s * 8 + j];
                *si += KVALUES_FP4[(q & 0x0f) as usize] as i32 * yb.qs[off + j] as i32;
                *si += KVALUES_FP4[(q >> 4) as usize] as i32 * yb.qs[off + 8 + j] as i32;
            }
        }
        let (dy0, dy1) = (y[2 * ib].d, y[2 * ib + 1].d);
        let dy = [dy0, dy0, dy1, dy1];
        for s in 0..4 {
            let scale = ue4m3_to_f32_half(dsub[s]) * dy[s];
            acc[s] = (sumi[s] as f32).mul_add(scale, acc[s]);
        }
    }
    vaddvq_f32(acc)
}

// ---------------------------------------------------------------------------------------------
// Q8_K-paired kernels (integer sums per super-block; only the scalar float sequence matters)
// ---------------------------------------------------------------------------------------------

#[inline]
fn scale_min_k4(j: usize, q: &[u8]) -> (i32, i32) {
    if j < 4 {
        ((q[j] & 63) as i32, (q[j + 4] & 63) as i32)
    } else {
        (
            ((q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4)) as i32,
            ((q[j + 4] >> 4) | ((q[j] >> 6) << 4)) as i32,
        )
    }
}

/// Sum of `bsums` over each 32-element group (`vpaddq_s16` of the 16 partial sums).
#[inline]
fn q8sums32(y: &BlockQ8K) -> [i32; 8] {
    let mut s = [0i32; 8];
    for (k, v) in s.iter_mut().enumerate() {
        *v = y.bsums[2 * k] as i32 + y.bsums[2 * k + 1] as i32;
    }
    s
}

/// `ggml_vec_dot_q4_K_q8_K`: `sumf -= dmin * mins` then `sumf += d * sumi` (both FMA).
pub fn vec_dot_q4_k(row: &[u8], y: &[BlockQ8K]) -> f32 {
    let mut sumf = 0.0f32;
    for (i, yb) in y.iter().enumerate() {
        let b = &row[i * 144..(i + 1) * 144];
        let d = yb.d * f16_to_f32(read_le_u16(b, 0));
        let dmin = yb.d * f16_to_f32(read_le_u16(b, 2));
        let (scales, qs) = (&b[4..16], &b[16..144]);
        let q8s = q8sums32(yb);
        let mut mins = 0i32;
        let mut sumi = 0i32;
        let mut w = [0i8; 32];
        for j in 0..4 {
            let q4 = &qs[32 * j..32 * j + 32];
            let (sc0, m0) = scale_min_k4(2 * j, scales);
            let (sc1, m1) = scale_min_k4(2 * j + 1, scales);
            mins += q8s[2 * j] * m0 + q8s[2 * j + 1] * m1;
            for (wv, &q) in w.iter_mut().zip(q4) {
                *wv = (q & 0x0f) as i8;
            }
            sumi += dot_i8(&w, &yb.qs[64 * j..64 * j + 32]) * sc0;
            for (wv, &q) in w.iter_mut().zip(q4) {
                *wv = (q >> 4) as i8;
            }
            sumi += dot_i8(&w, &yb.qs[64 * j + 32..64 * j + 64]) * sc1;
        }
        sumf = (-dmin).mul_add(mins as f32, sumf);
        sumf = d.mul_add(sumi as f32, sumf);
    }
    sumf
}

/// `ggml_vec_dot_q5_K_q8_K`: `sumf += d * sumi - dmin * sumi_mins`.
pub fn vec_dot_q5_k(row: &[u8], y: &[BlockQ8K]) -> f32 {
    let mut sumf = 0.0f32;
    for (i, yb) in y.iter().enumerate() {
        let b = &row[i * 176..(i + 1) * 176];
        let d = yb.d * f16_to_f32(read_le_u16(b, 0));
        let dmin = yb.d * f16_to_f32(read_le_u16(b, 2));
        let (scales, qh, qs) = (&b[4..16], &b[16..48], &b[48..176]);
        let q8s = q8sums32(yb);
        let mut mins = 0i32;
        let mut sumi = 0i32;
        let mut w = [0i8; 32];
        for j in 0..4 {
            let q5 = &qs[32 * j..32 * j + 32];
            let (sc0, m0) = scale_min_k4(2 * j, scales);
            let (sc1, m1) = scale_min_k4(2 * j + 1, scales);
            mins += q8s[2 * j] * m0 + q8s[2 * j + 1] * m1;
            for l in 0..32 {
                w[l] = ((q5[l] & 0x0f) | (((qh[l] >> (2 * j)) & 1) << 4)) as i8;
            }
            sumi += dot_i8(&w, &yb.qs[64 * j..64 * j + 32]) * sc0;
            for l in 0..32 {
                w[l] = ((q5[l] >> 4) | (((qh[l] >> (2 * j + 1)) & 1) << 4)) as i8;
            }
            sumi += dot_i8(&w, &yb.qs[64 * j + 32..64 * j + 64]) * sc1;
        }
        sumf += q5k_combine(d, sumi as f32, dmin, mins as f32);
    }
    sumf
}

/// Contraction of `d * sumi - dmin * sumi_mins` under clang `-ffp-contract=on`: clang fuses the
/// first product (`fma(d, sumi, -(dmin * mins))`); verified bit-exact against libggml-cpu.
#[inline]
fn q5k_combine(d: f32, sumi: f32, dmin: f32, mins: f32) -> f32 {
    d.mul_add(sumi, -(dmin * mins))
}

/// `ggml_vec_dot_q6_K_q8_K`: `sum += d_all * y.d * (isum - 32 * isum_mins)`.
pub fn vec_dot_q6_k(row: &[u8], y: &[BlockQ8K]) -> f32 {
    let mut sum = 0.0f32;
    for (i, yb) in y.iter().enumerate() {
        let b = &row[i * 210..(i + 1) * 210];
        let (ql, qh, sc) = (&b[0..128], &b[128..192], &b[192..208]);
        let d_all = f16_to_f32(read_le_u16(b, 208));
        // (q - 32) folded per 16-group: sum(sc * dot(q - 32, y)) == isum - 32 * isum_mins exactly.
        let mut isum = 0i32;
        let mut w = [0i8; 16];
        for half in 0..2 {
            let (ql_h, qh_h) = (&ql[64 * half..64 * half + 64], &qh[32 * half..32 * half + 32]);
            for g in 0..8 {
                // Element e = 16 * g + t within this 128-element half.
                for t in 0..16 {
                    let e = 16 * g + t;
                    let l = e % 32;
                    let q = match e / 32 {
                        0 => (ql_h[l] & 0x0f) | ((qh_h[l] & 3) << 4),
                        1 => (ql_h[l + 32] & 0x0f) | (((qh_h[l] >> 2) & 3) << 4),
                        2 => (ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4),
                        _ => (ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4),
                    };
                    w[t] = q as i8 - 32;
                }
                let base = 128 * half + 16 * g;
                isum += dot_i8(&w, &yb.qs[base..base + 16]) * (sc[8 * half + g] as i8) as i32;
            }
        }
        sum = (d_all * yb.d).mul_add(isum as f32, sum);
    }
    sum
}

/// `ggml_vec_dot_iq1_s_q8_K`: `sumf += y.d * x.d * (sumi1 + sumi2 + IQ1S_DELTA * sumi3)`.
pub fn vec_dot_iq1_s(row: &[u8], y: &[BlockQ8K]) -> f32 {
    let mut sumf = 0.0f32;
    for (i, yb) in y.iter().enumerate() {
        let b = &row[i * 50..(i + 1) * 50];
        let xd = f16_to_f32(read_le_u16(b, 0));
        let (qs, qh) = (&b[2..34], &b[34..50]);
        let (mut sumi12, mut sumi3) = (0i32, 0i32);
        for ib in 0..8 {
            let h = read_le_u16(qh, 2 * ib);
            let ls = 2 * ((h >> 12) & 7) as i32 + 1;
            let mut dot = 0i32;
            for l in 0..4 {
                let idx = qs[4 * ib + l] as usize | ((((h >> (3 * l)) & 7) as usize) << 8);
                let g = IQ1S_GRID[idx].to_le_bytes();
                let base = 32 * ib + 8 * l;
                for j in 0..8 {
                    dot += (g[j] as i8) as i32 * yb.qs[base + j] as i32;
                }
            }
            sumi12 += dot * ls;
            let sign = if h & 0x8000 != 0 { -1 } else { 1 };
            sumi3 += (yb.bsums[2 * ib] as i32 + yb.bsums[2 * ib + 1] as i32) * ls * sign;
        }
        // IQ1S_DELTA = 0.125 is a power of two, so fusing `+ DELTA * sumi3` cannot change bits.
        let t = IQ1S_DELTA.mul_add(sumi3 as f32, sumi12 as f32);
        sumf = (yb.d * xd).mul_add(t, sumf);
    }
    sumf
}

/// `ggml_vec_dot_iq2_xxs_q8_K`: per-32 `sumf{1,2} += isum * (0.5 + ls)`, then `0.25 * sumf`.
pub fn vec_dot_iq2_xxs(row: &[u8], y: &[BlockQ8K]) -> f32 {
    let mut sumf = 0.0f32;
    for (i, yb) in y.iter().enumerate() {
        let b = &row[i * 66..(i + 1) * 66];
        let d = f16_to_f32(read_le_u16(b, 0)) * yb.d;
        let qs = &b[2..66];
        let mut sf = [0.0f32; 2];
        for ib32 in 0..8 {
            let aux0 = &qs[8 * ib32..8 * ib32 + 4];
            let aux1 = read_le_u32(qs, 8 * ib32 + 4);
            let mut dot = 0i32;
            for l in 0..4 {
                let w = signed8(IQ2XXS_GRID[aux0[l] as usize], ((aux1 >> (7 * l)) & 127) as usize);
                dot += dot_i8(&w, &yb.qs[32 * ib32 + 8 * l..32 * ib32 + 8 * l + 8]);
            }
            let s = &mut sf[ib32 % 2];
            *s = (dot as f32).mul_add(0.5 + (aux1 >> 28) as f32, *s);
        }
        sumf = d.mul_add(sf[0] + sf[1], sumf);
    }
    0.25 * sumf
}

/// `ggml_vec_dot_iq2_xs_q8_K`: fully integer per super-block, then `0.125 * sum(d * isum)`.
pub fn vec_dot_iq2_xs(row: &[u8], y: &[BlockQ8K]) -> f32 {
    let mut sumf = 0.0f32;
    for (i, yb) in y.iter().enumerate() {
        let b = &row[i * 74..(i + 1) * 74];
        let d = f16_to_f32(read_le_u16(b, 0)) * yb.d;
        let (qs, scales) = (&b[2..66], &b[66..74]);
        let mut sumi = 0i32;
        for g in 0..16 {
            // 16-element group g = two 8-element grid entries; scale nibble g of `scales`.
            let ls = 2 * ((scales[g / 2] >> (4 * (g % 2))) & 0x0f) as i32 + 1;
            let mut dot = 0i32;
            for h in 0..2 {
                let k = 2 * g + h;
                let q = read_le_u16(qs, 2 * k);
                let w = signed8(IQ2XS_GRID[(q & 511) as usize], (q >> 9) as usize);
                dot += dot_i8(&w, &yb.qs[8 * k..8 * k + 8]);
            }
            sumi += dot * ls;
        }
        sumf = d.mul_add(sumi as f32, sumf);
    }
    0.125 * sumf
}

/// `ggml_vec_dot_iq2_s_q8_K`: fully integer per super-block, then `0.125 * sum(d * isum)`.
pub fn vec_dot_iq2_s(row: &[u8], y: &[BlockQ8K]) -> f32 {
    let mut sumf = 0.0f32;
    for (i, yb) in y.iter().enumerate() {
        let b = &row[i * 82..(i + 1) * 82];
        let d = f16_to_f32(read_le_u16(b, 0)) * yb.d;
        let (qs, signs, qh, scales) = (&b[2..34], &b[34..66], &b[66..74], &b[74..82]);
        let mut sumi = 0i32;
        for ib32 in 0..8 {
            for half in 0..2 {
                let ls = 1 + 2 * ((scales[ib32] >> (4 * half)) & 0x0f) as i32;
                let mut dot = 0i32;
                for l in 2 * half..2 * half + 2 {
                    let idx = qs[4 * ib32 + l] as usize | (((qh[ib32] as usize) << (8 - 2 * l)) & 0x300);
                    let g = IQ2S_GRID[idx].to_le_bytes();
                    let s = signs[4 * ib32 + l];
                    let base = 32 * ib32 + 8 * l;
                    for j in 0..8 {
                        let v = g[j] as i8 as i32;
                        let v = if s & (1 << j) != 0 { -v } else { v };
                        dot += v * yb.qs[base + j] as i32;
                    }
                }
                sumi += dot * ls;
            }
        }
        sumf = d.mul_add(sumi as f32, sumf);
    }
    0.125 * sumf
}

/// `ggml_vec_dot_iq3_xxs_q8_K`: like IQ2_XXS with 4-byte grid entries, then `0.5 * sumf`.
pub fn vec_dot_iq3_xxs(row: &[u8], y: &[BlockQ8K]) -> f32 {
    let mut sumf = 0.0f32;
    for (i, yb) in y.iter().enumerate() {
        let b = &row[i * 98..(i + 1) * 98];
        let d = f16_to_f32(read_le_u16(b, 0)) * yb.d;
        let (q3, gas) = (&b[2..66], &b[66..98]);
        let mut sf = [0.0f32; 2];
        for ib32 in 0..8 {
            let aux = read_le_u32(gas, 4 * ib32);
            let mut dot = 0i32;
            for l in 0..4 {
                let g1 = IQ3XXS_GRID[q3[8 * ib32 + 2 * l] as usize] as u64;
                let g2 = IQ3XXS_GRID[q3[8 * ib32 + 2 * l + 1] as usize] as u64;
                let w = signed8(g1 | (g2 << 32), ((aux >> (7 * l)) & 127) as usize);
                dot += dot_i8(&w, &yb.qs[32 * ib32 + 8 * l..32 * ib32 + 8 * l + 8]);
            }
            let s = &mut sf[ib32 % 2];
            *s = (dot as f32).mul_add(0.5 + (aux >> 28) as f32, *s);
        }
        sumf = d.mul_add(sf[0] + sf[1], sumf);
    }
    0.5 * sumf
}

/// `ggml_vec_dot_iq4_xs_q8_K`: `sumf += x.d * y.d * (sumi1 + sumi2)`.
pub fn vec_dot_iq4_xs(row: &[u8], y: &[BlockQ8K]) -> f32 {
    let mut sumf = 0.0f32;
    for (i, yb) in y.iter().enumerate() {
        let b = &row[i * 136..(i + 1) * 136];
        let xd = f16_to_f32(read_le_u16(b, 0));
        let scales_h = read_le_u16(b, 2);
        let (scales_l, qs) = (&b[4..8], &b[8..136]);
        let mut sumi = 0i32;
        for ib32 in 0..8 {
            let lo = (scales_l[ib32 / 2] >> (4 * (ib32 % 2))) & 0x0f;
            let hi = ((scales_h >> (2 * ib32)) & 3) as u8;
            let ls = (lo | (hi << 4)) as i32 - 32;
            let q = &qs[16 * ib32..16 * ib32 + 16];
            let mut dot = 0i32;
            for j in 0..16 {
                dot += KVALUES_IQ4NL[(q[j] & 0x0f) as usize] as i32 * yb.qs[32 * ib32 + j] as i32;
                dot += KVALUES_IQ4NL[(q[j] >> 4) as usize] as i32 * yb.qs[32 * ib32 + 16 + j] as i32;
            }
            sumi += dot * ls;
        }
        sumf = (xd * yb.d).mul_add(sumi as f32, sumf);
    }
    sumf
}

#[inline]
fn bytemuck_i8(b: &[u8]) -> &[i8] {
    // SAFETY: u8 and i8 have identical size and alignment.
    unsafe { std::slice::from_raw_parts(b.as_ptr() as *const i8, b.len()) }
}

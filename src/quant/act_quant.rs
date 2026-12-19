//! Activation quantization emulation matching `llama.cpp` CPU's `vec_dot_type`.
//!
//! Why this module exists:
//! On CPU, `llama.cpp` does not multiply quantized weights by raw `f32` activations — it first
//! quantizes the activation vector `x` into the weight format's paired `vec_dot_type` (`Q8_K`,
//! `Q8_0`, or `BF16`) and runs an integer dot product. Because `x_q * w_q` is mathematically
//! identical to `dequant(x_q) * dequant(w_q)` (up to floating-point summation order), quantizing
//! and immediately dequantizing `x` lets us reuse our exact `dot_row` kernels while achieving
//! near-exact numerical parity (cosine >= 0.9999, logits KL < 1e-4) against `llama.cpp` CPU.
//!
//! Exact `vec_dot_type` mapping verified directly via `ggml_get_type_traits_cpu()` on Homebrew's
//! `libggml-cpu-apple_m2_m3.so`:
//! - `F32`, `F16`                         -> `F32`  (no activation quantization)
//! - `BF16`                               -> `BF16`
//! - `Q8_0`, `Q2_0`, `NVFP4`              -> `Q8_0` (32-elem blocks, `f16` scale)
//! - `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`,
//!   `IQ3_XXS`, `IQ2_XXS`, `IQ2_XS`,
//!   `IQ2_S`, `IQ1_S`                     -> `Q8_K` (256-elem blocks, `f32` signed scale + `bsums`)

use crate::gguf::GgmlType;
use crate::quant::{fp4, k_quants};

/// The activation quantization format paired with a weight tensor's `GgmlType` on `ggml-cpu`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActQuantKind {
    None,
    Bf16,
    Q8_0,
    Q8K,
}

/// Returns the exact `vec_dot_type` used by `ggml-cpu` (Apple M2/M3) for `weight_ty`.
#[inline]
pub fn act_quant_for_weight(weight_ty: GgmlType) -> ActQuantKind {
    match weight_ty {
        GgmlType::F32 | GgmlType::F16 => ActQuantKind::None,
        GgmlType::BF16 => ActQuantKind::Bf16,
        GgmlType::Q4_0
        | GgmlType::Q4_1
        | GgmlType::Q5_0
        | GgmlType::Q5_1
        | GgmlType::IQ4NL
        | GgmlType::Q8_0
        | GgmlType::Q2_0
        | GgmlType::NVFP4 => ActQuantKind::Q8_0,
        GgmlType::Q2K
        | GgmlType::Q3K
        | GgmlType::Q4K
        | GgmlType::Q5K
        | GgmlType::Q6K
        | GgmlType::IQ4XS
        | GgmlType::IQ3XXS
        | GgmlType::IQ2XXS
        | GgmlType::IQ2XS
        | GgmlType::IQ2S
        | GgmlType::IQ1S
        | GgmlType::IQ1M
        | GgmlType::IQ3S => ActQuantKind::Q8K,
        _ => ActQuantKind::None,
    }
}

/// Exact port of `ggml-quants.c::nearest_int` (IEEE-754 round-to-nearest-even via magic add).
#[inline]
fn nearest_int(fval: f32) -> i32 {
    debug_assert!(fval.abs() <= 4_194_303.0);
    let val = fval + 12_582_912.0f32;
    let bits = val.to_bits() as i32;
    (bits & 0x007f_ffff) - 0x0040_0000
}

/// Quantizes `x` (`x.len() % 32 == 0`) into GGML `block_q8_0` bytes (34 bytes per 32 floats).
///
/// Matches `ggml-quants.c::quantize_row_q8_0_ref`:
/// - `d = amax / 127.0`, stored as `f16`
/// - `qs[j] = roundf(x[j] / d)` (ties away from zero, matching C `roundf`).
pub fn quantize_q8_0(x: &[f32]) -> Vec<u8> {
    assert_eq!(x.len() % 32, 0, "Q8_0 requires length divisible by 32");
    let nb = x.len() / 32;
    let mut out = vec![0u8; nb * 34];

    for b in 0..nb {
        let xb = &x[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        for &v in xb {
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let d_bits = fp4::f32_to_f16(d);

        let dst = &mut out[b * 34..(b + 1) * 34];
        dst[0..2].copy_from_slice(&d_bits.to_le_bytes());
        for j in 0..32 {
            let q = (xb[j] * id).round().clamp(-127.0, 127.0) as i8;
            dst[2 + j] = q as u8;
        }
    }
    out
}

/// Quantizes `x` (`x.len() % 256 == 0`) into GGML `block_q8_K` bytes (292 bytes per 256 floats:
/// `[f32 d][i8 qs[256]][i16 bsums[16]]`).
///
/// Matches `ggml-quants.c::quantize_row_q8_K_ref`:
/// - Finds the signed element `max` with largest `|x[j]|`
/// - `iscale = -127.0 / max`, `d = 1.0 / iscale` (note: `d` preserves sign of `-max`!)
/// - `qs[j] = min(127, nearest_int(iscale * x[j]))`
/// - `bsums[g] = sum(qs[16*g .. 16*g+16])` as `i16`.
pub fn quantize_q8_k(x: &[f32]) -> Vec<u8> {
    assert_eq!(x.len() % 256, 0, "Q8_K requires length divisible by 256");
    let nb = x.len() / 256;
    let mut out = vec![0u8; nb * 292];

    for b in 0..nb {
        let xb = &x[b * 256..(b + 1) * 256];
        let dst = &mut out[b * 292..(b + 1) * 292];

        let mut max = 0.0f32;
        let mut amax = 0.0f32;
        for &v in xb {
            let ax = v.abs();
            if ax > amax {
                amax = ax;
                max = v;
            }
        }
        if amax == 0.0 {
            // `out` is already zero-initialized.
            continue;
        }

        let iscale = -127.0f32 / max;
        let d = 1.0f32 / iscale;
        dst[0..4].copy_from_slice(&d.to_le_bytes());

        for j in 0..256 {
            let v = nearest_int(iscale * xb[j]).clamp(-128, 127) as i8;
            dst[4 + j] = v as u8;
        }

        for g in 0..16 {
            let mut sum = 0i32;
            for ii in 0..16 {
                sum += (dst[4 + g * 16 + ii] as i8) as i32;
            }
            let off = 4 + 256 + g * 2;
            dst[off..off + 2].copy_from_slice(&(sum as i16).to_le_bytes());
        }
    }
    out
}

/// Dequantizes GGML `block_q8_K` bytes (292 bytes per 256 floats) back to `f32`.
pub fn dequantize_q8_k(src: &[u8], dst: &mut [f32]) {
    assert_eq!(dst.len() % 256, 0, "Q8_K requires length divisible by 256");
    let nb = dst.len() / 256;
    for b in 0..nb {
        let blk = &src[b * 292..(b + 1) * 292];
        let d = fp4::read_le_f32(blk, 0);
        let out = &mut dst[b * 256..(b + 1) * 256];
        for j in 0..256 {
            out[j] = d * (blk[4 + j] as i8) as f32;
        }
    }
}

/// Quantizes `x` to the `vec_dot_type` of `weight_ty` and dequantizes it back into `out`.
///
/// Returns `true` if `out` was written, or `false` if `weight_ty` uses raw `f32` activations
/// (in which case callers can use `x` directly without copying).
pub fn emulate_activation_for_weight(weight_ty: GgmlType, x: &[f32], out: &mut [f32]) -> bool {
    debug_assert_eq!(x.len(), out.len());
    match act_quant_for_weight(weight_ty) {
        ActQuantKind::None => false,
        ActQuantKind::Bf16 => {
            for (dst, &v) in out.iter_mut().zip(x.iter()) {
                *dst = fp4::bf16_to_f32(fp4::f32_to_bf16(v));
            }
            true
        }
        ActQuantKind::Q8_0 => {
            if x.len() % 32 != 0 {
                return false;
            }
            let q = quantize_q8_0(x);
            k_quants::dequantize_q8_0(&q, out);
            true
        }
        ActQuantKind::Q8K => {
            if x.len() % 256 != 0 {
                return false;
            }
            let q = quantize_q8_k(x);
            dequantize_q8_k(&q, out);
            true
        }
    }
}

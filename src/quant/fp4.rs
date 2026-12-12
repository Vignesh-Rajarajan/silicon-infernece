//! Floating-point and FP4 (NVFP4) dequantizers + scalar bit-format converters.
//!
//! Why this module exists:
//! Neural network weights are stored in compact float formats (F16, BF16, FP4) to cut RAM and
//! memory-bandwidth usage, while our CPU reference math runs in standard 32-bit float (`f32`).
//! Every other quantizer also depends on `f16_to_f32` because GGML block scales are stored as f16.

use super::grids::KVALUES_FP4;

/// Converts an IEEE-754 half-precision float (`f16`, 1 sign + 5 exp + 10 mantissa) into `f32`.
///
/// Critical detail:
/// Almost every GGML quantization block starts with a 2-byte `f16` super-block scale (`d`).
/// Getting subnormals or exponent bias wrong here would corrupt every quantized layer.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal f16: normalize by shifting mantissa until the implicit leading 1 appears.
        let mut m = mant;
        let mut e = 127 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        return f32::from_bits(sign | (e << 23) | (m << 13));
    }
    if exp == 31 {
        // Infinity or NaN
        return f32::from_bits(sign | (0xff << 23) | (mant << 13));
    }
    // Normal f16: re-bias exponent from 15 (f16) to 127 (f32) and shift mantissa left by 13.
    f32::from_bits(sign | ((exp + (127 - 15)) << 23) | (mant << 13))
}

/// Converts an `f32` into IEEE-754 half-precision (`f16`) with round-to-nearest-even.
///
/// Used for:
/// - `Q8_0` activation block scales (`d`) in GGML emulation (`act_quant.rs`)
/// - `f16` KV cache storage (matching `llama.cpp`'s default KV cache precision).
#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        // Inf or NaN
        if mant == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7e00 | ((mant >> 13) as u16);
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        // Overflow -> infinity
        return sign | 0x7c00;
    }
    if unbiased < -24 {
        // Too small even for smallest f16 subnormal -> signed zero
        return sign;
    }
    if unbiased < -14 {
        // Subnormal f16: shift implicit 1 + mantissa right with round-to-nearest-even.
        let shift = (-14 - unbiased) as u32; // 1..=10
        let full_mant = 0x0080_0000 | mant;
        let total_shift = shift + 13; // 14..=23
        let half = 1u32 << (total_shift - 1);
        let lsb = (full_mant >> total_shift) & 1;
        let rounded = (full_mant + (half - 1) + lsb) >> total_shift;
        return sign | (rounded as u16);
    }

    // Normal f16: round mantissa from 23 bits down to 10 bits (round-to-nearest-even).
    let half_exp = (unbiased + 15) as u32;
    let lsb = (mant >> 13) & 1;
    let rounded_mant = mant + 0x0000_0fff + lsb;
    if (rounded_mant & 0x0080_0000) != 0 {
        // Mantissa overflowed into exponent
        let new_exp = half_exp + 1;
        if new_exp >= 31 {
            return sign | 0x7c00;
        }
        return sign | ((new_exp as u16) << 10);
    }
    sign | ((half_exp as u16) << 10) | ((rounded_mant >> 13) as u16)
}

/// Converts a Brain Float 16 (`bf16`, 1 sign + 8 exp + 7 mantissa) into `f32`.
///
/// Why this is a single shift:
/// `bf16` has the exact same exponent layout as `f32` — it is literally the top 16 bits of an `f32`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Converts an `f32` into `bf16` using IEEE-754 round-to-nearest-even.
#[inline]
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        // Preserve NaN
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x0000_7fff + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Converts an unsigned 8-bit FP8 E4M3 scale (`UE4M3`, bias = 7) into `f32`, pre-halved
/// to match llama.cpp's `ggml_ue4m3_to_fp32` convention.
///
/// Why the `* 0.5` factor matters:
/// In `ggml-common.h`, `KVALUES_FP4` stores *doubled* E2M1 levels (`0, 1, 2, 3, 4, 6, 8, 12`)
/// so they fit in `i8` without fractions (real E2M1 has `0.5` and `1.5`). Halving the scale here
/// makes `KVALUES_FP4[nibble] * d` equal the exact true floating-point weight.
#[inline]
pub fn ue4m3_to_f32_half(bits: u8) -> f32 {
    let exp = (bits >> 3) & 0x0f;
    let mant = bits & 0x07;
    let raw = if exp == 0 {
        if mant == 0 {
            0.0
        } else {
            // Subnormal UE4M3: mant * 2^(-9). Crucial for small transformer weight scales.
            (mant as f32) * (2.0f32).powi(-9)
        }
    } else if exp == 15 && mant == 7 {
        f32::NAN
    } else {
        (1.0 + (mant as f32) / 8.0) * (2.0f32).powi(exp as i32 - 7)
    };
    raw * 0.5
}

#[inline]
pub(crate) fn read_le_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
pub(crate) fn read_le_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
pub(crate) fn read_le_f32(b: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

pub fn dequantize_f32(src: &[u8], dst: &mut [f32]) {
    for (i, out) in dst.iter_mut().enumerate() {
        *out = read_le_f32(src, i * 4);
    }
}

pub fn dequantize_f16(src: &[u8], dst: &mut [f32]) {
    for (i, out) in dst.iter_mut().enumerate() {
        *out = f16_to_f32(read_le_u16(src, i * 2));
    }
}

pub fn dequantize_bf16(src: &[u8], dst: &mut [f32]) {
    for (i, out) in dst.iter_mut().enumerate() {
        *out = bf16_to_f32(read_le_u16(src, i * 2));
    }
}

/// Dequantizes NVIDIA NVFP4 (`GGML_TYPE_NVFP4 = 40`): 36 bytes per 64 weights (4.5 bpw).
///
/// Block layout (`block_nvfp4`):
/// - `d[4]`  (4 bytes): 4 unsigned FP8 E4M3 scales, one for each 16-weight sub-block.
/// - `qs[32]` (32 bytes): 64 packed 4-bit E2M1 indices (8 bytes per 16-weight sub-block).
///   Within each 16-weight sub-block, low nibbles decode to `[0..8]` and high nibbles to `[8..16]`.
///
/// Note for M4 (MoE):
/// Inkling-2-Mini also stores a separate F32 per-expert tensor (`ffn_down_exps.scale`) that
/// multiplies the *output* of the expert matmul after dequantizing NVFP4.
pub fn dequantize_nvfp4(src: &[u8], dst: &mut [f32]) {
    let n = dst.len();
    assert_eq!(n % 64, 0, "NVFP4 requires row length divisible by 64");

    for b in 0..(n / 64) {
        let blk = &src[b * 36..(b + 1) * 36];
        let d_sub = &blk[0..4];
        let qs = &blk[4..36];
        let out_blk = &mut dst[b * 64..(b + 1) * 64];

        for s in 0..4 {
            let scale = ue4m3_to_f32_half(d_sub[s]);
            let q = &qs[s * 8..(s + 1) * 8];
            let out = &mut out_blk[s * 16..(s + 1) * 16];
            for j in 0..8 {
                out[j] = KVALUES_FP4[(q[j] & 0x0f) as usize] as f32 * scale;
                out[j + 8] = KVALUES_FP4[(q[j] >> 4) as usize] as f32 * scale;
            }
        }
    }
}

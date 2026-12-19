//! Importance-matrix (IQ) lattice & non-linear dequantizers:
//! IQ4_XS, IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S.
//!
//! Why IQ formats exist:
//! At 1.5 to 3 bits per weight, uniform scalar grids destroy model quality. Instead, GGML's
//! IQ formats pack 4 or 8 weights together as a *vector* index into an E8/D4 lattice codebook
//! (`grids.rs`), plus compact sign bits (using even-parity compression: 7 bits -> 8 signs via
//! `KSIGNS_IQ2XS`) and tiny 4-bit sub-block scales.
//!
//! In `Inkling-2-Mini-UD-IQ1_S.gguf`, these 6 formats account for ~4.4 GiB (60% of the model),
//! including all `ffn_gate_up_exps`, `token_embd`, and `output.weight`.

use super::fp4::{f16_to_f32, read_le_u16, read_le_u32};
use super::grids::{
    IQ1S_DELTA, IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS,
    KSIGNS_IQ2XS, KVALUES_IQ4NL,
};

/// Dequantizes `IQ4_XS` (136 bytes per 256 weights, 4.25 bpw).
/// Used for `token_embd.weight` and `output.weight` in Inkling-2-Mini.
///
/// Layout: `d` (f16) + 8 signed 6-bit sub-block scales (`scales_h` + `scales_l`) + 128 bytes
/// of 4-bit indices into the Gaussian-spaced `KVALUES_IQ4NL` table.
pub fn dequantize_iq4_xs(src: &[u8], dst: &mut [f32]) {
    let n = dst.len();
    assert_eq!(n % 256, 0, "IQ4_XS requires row length divisible by 256");

    for b in 0..(n / 256) {
        let blk = &src[b * 136..(b + 1) * 136];
        let d = f16_to_f32(read_le_u16(blk, 0));
        let scales_h = read_le_u16(blk, 2);
        let scales_l = &blk[4..8];
        let qs = &blk[8..136];
        let out_blk = &mut dst[b * 256..(b + 1) * 256];

        for ib in 0..8 {
            let lo = (scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f;
            let hi = ((scales_h >> (2 * ib)) & 0x03) as u8;
            let ls = (lo | (hi << 4)) as i32;
            let dl = d * (ls - 32) as f32;

            let q = &qs[ib * 16..(ib + 1) * 16];
            let out = &mut out_blk[ib * 32..(ib + 1) * 32];
            for j in 0..16 {
                out[j] = dl * KVALUES_IQ4NL[(q[j] & 0x0f) as usize] as f32;
                out[j + 16] = dl * KVALUES_IQ4NL[(q[j] >> 4) as usize] as f32;
            }
        }
    }
}

/// Dequantizes `IQ2_XXS` (66 bytes per 256 weights, 2.0625 bpw).
/// Covers ~1.84 GiB (24.9%) of `Inkling-2-Mini-UD-IQ1_S.gguf` (`ffn_gate_up_exps`).
///
/// How 8 weights fit in ~16.5 bits:
/// Each 32-weight group uses 8 bytes (`aux0: u32`, `aux1: u32`):
/// - `aux0` holds four 8-bit indices into `IQ2XXS_GRID` (each index expands to 8 magnitudes!).
/// - `aux1` packs four 7-bit parity-compressed sign indices (bits 0..27) + one 4-bit scale (bits 28..31).
pub fn dequantize_iq2_xxs(src: &[u8], dst: &mut [f32]) {
    let n = dst.len();
    assert_eq!(n % 256, 0, "IQ2_XXS requires row length divisible by 256");

    for b in 0..(n / 256) {
        let blk = &src[b * 66..(b + 1) * 66];
        let d = f16_to_f32(read_le_u16(blk, 0));
        let qs = &blk[2..66];
        let out_blk = &mut dst[b * 256..(b + 1) * 256];

        for ib32 in 0..8 {
            // 8 bytes per 32-weight sub-block: first 4 bytes = 4 grid indices, next 4 bytes = signs + scale
            let g_idx = &qs[ib32 * 8..ib32 * 8 + 4];
            let aux1 = read_le_u32(qs, ib32 * 8 + 4);
            let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;

            for l in 0..4 {
                let grid_bytes = IQ2XXS_GRID[g_idx[l] as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                let out = &mut out_blk[ib32 * 32 + l * 8..ib32 * 32 + (l + 1) * 8];
                for j in 0..8 {
                    let sign = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                    out[j] = db * grid_bytes[j] as f32 * sign;
                }
            }
        }
    }
}

/// Dequantizes `IQ2_XS` (74 bytes per 256 weights, 2.3125 bpw).
/// Covers ~937 MiB (12.7%) of `Inkling-2-Mini-UD-IQ1_S.gguf`.
///
/// Compared to IQ2_XXS:
/// Widens the codebook to 512 entries (9-bit index) and gives every 16 weights its own 4-bit scale
/// in `scales[8]` (two 4-bit scales per byte). Each `u16` in `qs[32]` holds `[9-bit grid | 7-bit sign]`.
pub fn dequantize_iq2_xs(src: &[u8], dst: &mut [f32]) {
    let n = dst.len();
    assert_eq!(n % 256, 0, "IQ2_XS requires row length divisible by 256");

    for b in 0..(n / 256) {
        let blk = &src[b * 74..(b + 1) * 74];
        let d = f16_to_f32(read_le_u16(blk, 0));
        let qs = &blk[2..66]; // 32 x u16
        let scales = &blk[66..74]; // 8 x u8
        let out_blk = &mut dst[b * 256..(b + 1) * 256];

        for ib32 in 0..8 {
            let db = [
                d * (0.5 + (scales[ib32] & 0x0f) as f32) * 0.25,
                d * (0.5 + (scales[ib32] >> 4) as f32) * 0.25,
            ];
            for l in 0..4 {
                let q = read_le_u16(qs, (4 * ib32 + l) * 2);
                let grid_bytes = IQ2XS_GRID[(q & 511) as usize].to_le_bytes();
                let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
                let dl = db[l / 2];
                let out = &mut out_blk[ib32 * 32 + l * 8..ib32 * 32 + (l + 1) * 8];
                for j in 0..8 {
                    let sign = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                    out[j] = dl * grid_bytes[j] as f32 * sign;
                }
            }
        }
    }
}

/// Dequantizes `IQ2_S` (82 bytes per 256 weights, 2.5625 bpw).
/// Covers ~415 MiB (5.6%) of `Inkling-2-Mini-UD-IQ1_S.gguf`.
///
/// Compared to IQ2_XS:
/// Uses a 1024-entry codebook (10-bit index: 8 low bits in `qs[0..32]` + 2 high bits in `qh[8]`)
/// and stores full uncompressed 8-bit sign masks in `qs[32..64]` (no parity restriction).
pub fn dequantize_iq2_s(src: &[u8], dst: &mut [f32]) {
    let n = dst.len();
    assert_eq!(n % 256, 0, "IQ2_S requires row length divisible by 256");

    for b in 0..(n / 256) {
        let blk = &src[b * 82..(b + 1) * 82];
        let d = f16_to_f32(read_le_u16(blk, 0));
        let qs_all = &blk[2..66];
        let qh = &blk[66..74];
        let scales = &blk[74..82];
        let out_blk = &mut dst[b * 256..(b + 1) * 256];

        for ib32 in 0..8 {
            let db = [
                d * (0.5 + (scales[ib32] & 0x0f) as f32) * 0.25,
                d * (0.5 + (scales[ib32] >> 4) as f32) * 0.25,
            ];
            let qs = &qs_all[ib32 * 4..ib32 * 4 + 4];
            let signs = &qs_all[32 + ib32 * 4..32 + ib32 * 4 + 4];

            for l in 0..4 {
                let dl = db[l / 2];
                let hi = ((qh[ib32] as usize) << (8 - 2 * l)) & 0x300;
                let idx = (qs[l] as usize) | hi;
                let grid_bytes = IQ2S_GRID[idx].to_le_bytes();
                let out = &mut out_blk[ib32 * 32 + l * 8..ib32 * 32 + (l + 1) * 8];
                for j in 0..8 {
                    let sign = if (signs[l] & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                    out[j] = dl * grid_bytes[j] as f32 * sign;
                }
            }
        }
    }
}

/// Dequantizes `IQ1_S` (50 bytes per 256 weights, 1.5625 bpw).
/// Covers ~759 MiB (10.3%) of `Inkling-2-Mini-UD-IQ1_S.gguf`.
///
/// How 1.56 bits/weight works:
/// Each 32-weight group packs 4 bytes in `qs` + one `u16` in `qh`:
/// - Bits 0..11 of `qh[ib]` give four 3-bit high indices, combining with `qs[l]` into an 11-bit
///   index (0..2047) into `IQ1S_GRID`, which already contains *signed* ternary bytes `{-1, 0, +1}`.
/// - Bits 12..14 of `qh[ib]` give a 3-bit scale multiplier `(2 * s + 1)`.
/// - Bit 15 of `qh[ib]` picks the sign of the tiny offset `±0.125` (`IQ1S_DELTA`) added to each weight.
pub fn dequantize_iq1_s(src: &[u8], dst: &mut [f32]) {
    let n = dst.len();
    assert_eq!(n % 256, 0, "IQ1_S requires row length divisible by 256");

    for b in 0..(n / 256) {
        let blk = &src[b * 50..(b + 1) * 50];
        let d = f16_to_f32(read_le_u16(blk, 0));
        let qs_all = &blk[2..34];
        let qh_bytes = &blk[34..50]; // 8 x u16
        let out_blk = &mut dst[b * 256..(b + 1) * 256];

        for ib in 0..8 {
            let qh = read_le_u16(qh_bytes, ib * 2);
            let dl = d * (2 * ((qh >> 12) & 7) + 1) as f32;
            let delta = if (qh & 0x8000) != 0 { -IQ1S_DELTA } else { IQ1S_DELTA };
            let qs = &qs_all[ib * 4..ib * 4 + 4];

            for l in 0..4 {
                let idx = (qs[l] as usize) | ((((qh >> (3 * l)) & 7) as usize) << 8);
                let grid_bytes = IQ1S_GRID[idx].to_le_bytes();
                let out = &mut out_blk[ib * 32 + l * 8..ib * 32 + (l + 1) * 8];
                for j in 0..8 {
                    // Important: IQ1S_GRID stores signed i8 values (-1, 0, +1)!
                    out[j] = dl * ((grid_bytes[j] as i8) as f32 + delta);
                }
            }
        }
    }
}

/// Dequantizes `IQ4_NL` (18 bytes per 32 weights, 4.5 bpw).
/// Non-linear 4-bit quantization using the 16-entry `KVALUES_IQ4NL` codebook.
pub fn dequantize_iq4_nl(src: &[u8], dst: &mut [f32]) {
    let n = dst.len();
    assert_eq!(n % 32, 0, "IQ4_NL requires row length divisible by 32");

    for b in 0..(n / 32) {
        let blk = &src[b * 18..(b + 1) * 18];
        let d = f16_to_f32(read_le_u16(blk, 0));
        let qs = &blk[2..18];
        let out = &mut dst[b * 32..(b + 1) * 32];
        for j in 0..16 {
            out[j] = KVALUES_IQ4NL[(qs[j] & 0x0f) as usize] as f32 * d;
            out[j + 16] = KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32 * d;
        }
    }
}

/// Dequantizes `IQ3_XXS` (98 bytes per 256 weights, 3.0625 bpw).
/// Used by 3 `attn_q` tensors in `Inkling-2-Mini-UD-IQ1_S.gguf`.
///
/// Layout:
/// - `d` (2 bytes, f16)
/// - `qs[64]` (64 bytes): pairs of 8-bit indices into `IQ3XXS_GRID` (each entry unpacks 4 magnitudes,
///   so two entries unpack 8 weights).
/// - `scales_and_signs[32]` (8 x u32): same packing as `IQ2_XXS` (`aux1`), except the sub-block
///   scale factor is `* 0.5` instead of `* 0.25`.
pub fn dequantize_iq3_xxs(src: &[u8], dst: &mut [f32]) {
    let n = dst.len();
    assert_eq!(n % 256, 0, "IQ3_XXS requires row length divisible by 256");

    for b in 0..(n / 256) {
        let blk = &src[b * 98..(b + 1) * 98];
        let d = f16_to_f32(read_le_u16(blk, 0));
        let qs_all = &blk[2..66];
        let scales_and_signs = &blk[66..98];
        let out_blk = &mut dst[b * 256..(b + 1) * 256];

        for ib32 in 0..8 {
            let aux32 = read_le_u32(scales_and_signs, ib32 * 4);
            let db = d * (0.5 + (aux32 >> 28) as f32) * 0.5;
            let qs = &qs_all[ib32 * 8..ib32 * 8 + 8];

            for l in 0..4 {
                let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                let g1 = IQ3XXS_GRID[qs[2 * l] as usize].to_le_bytes();
                let g2 = IQ3XXS_GRID[qs[2 * l + 1] as usize].to_le_bytes();
                let out = &mut out_blk[ib32 * 32 + l * 8..ib32 * 32 + (l + 1) * 8];
                for j in 0..4 {
                    let s1 = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                    let s2 = if (signs & KMASK_IQ2XS[j + 4]) != 0 { -1.0 } else { 1.0 };
                    out[j] = db * g1[j] as f32 * s1;
                    out[j + 4] = db * g2[j] as f32 * s2;
                }
            }
        }
    }
}

/// Dequantizes `IQ1_M` (56 bytes per 256 weights). There is no leading f16: the block
/// scale is rebuilt from the top nibble of four `u16` scale words. Magnitudes reuse
/// the signed `IQ1S_GRID`, and the delta is ±0.125.
///
/// Layout: `qs[32]`, `qh[16]` (8 × u16), `scales[8]` (4 × u16).
pub fn dequantize_iq1_m(src: &[u8], dst: &mut [f32]) {
    let n = dst.len();
    assert_eq!(n % 256, 0, "IQ1_M requires row length divisible by 256");

    for b in 0..(n / 256) {
        let blk = &src[b * 56..(b + 1) * 56];
        let qs_all = &blk[0..32];
        let qh_bytes = &blk[32..48];
        let sc = [
            read_le_u16(blk, 48),
            read_le_u16(blk, 50),
            read_le_u16(blk, 52),
            read_le_u16(blk, 54),
        ];
        let scale_bits = (sc[0] >> 12)
            | ((sc[1] >> 8) & 0x00f0)
            | ((sc[2] >> 4) & 0x0f00)
            | (sc[3] & 0xf000);
        let d = f16_to_f32(scale_bits);
        let out_blk = &mut dst[b * 256..(b + 1) * 256];

        for ib in 0..8 {
            let qh0 = qh_bytes[ib * 2];
            let qh1 = qh_bytes[ib * 2 + 1];
            let word = sc[ib / 2];
            let shift = 6 * (ib % 2);
            let dl0 = d * (2 * ((word >> shift) & 7) + 1) as f32;
            let dl1 = d * (2 * ((word >> (shift + 3)) & 7) + 1) as f32;
            let qs = &qs_all[ib * 4..ib * 4 + 4];
            let idx = [
                qs[0] as usize | (((qh0 as usize) << 8) & 0x700),
                qs[1] as usize | (((qh0 as usize) << 4) & 0x700),
                qs[2] as usize | (((qh1 as usize) << 8) & 0x700),
                qs[3] as usize | (((qh1 as usize) << 4) & 0x700),
            ];
            let delta = [
                if qh0 & 0x08 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
                if qh0 & 0x80 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
                if qh1 & 0x08 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
                if qh1 & 0x80 != 0 { -IQ1S_DELTA } else { IQ1S_DELTA },
            ];
            for l in 0..4 {
                let grid_bytes = IQ1S_GRID[idx[l]].to_le_bytes();
                let dl = if l < 2 { dl0 } else { dl1 };
                let out = &mut out_blk[ib * 32 + l * 8..ib * 32 + (l + 1) * 8];
                for j in 0..8 {
                    out[j] = dl * ((grid_bytes[j] as i8) as f32 + delta[l]);
                }
            }
        }
    }
}

/// Dequantizes `IQ3_S` (110 bytes per 256 weights).
///
/// Layout: `d` (f16) + `qs[64]` + `qh[8]` (4 × u16) + `signs[32]` + `scales[4]`.
/// A scale nibble `s` becomes `d * (1 + 2s)`. Signs use `KMASK_IQ2XS`.
pub fn dequantize_iq3_s(src: &[u8], dst: &mut [f32]) {
    let n = dst.len();
    assert_eq!(n % 256, 0, "IQ3_S requires row length divisible by 256");

    for b in 0..(n / 256) {
        let blk = &src[b * 110..(b + 1) * 110];
        let d = f16_to_f32(read_le_u16(blk, 0));
        let qs_all = &blk[2..66];
        let qh_bytes = &blk[66..74];
        let signs_all = &blk[74..106];
        let scales = &blk[106..110];
        let out_blk = &mut dst[b * 256..(b + 1) * 256];

        for ib32 in 0..8 {
            let sc = scales[ib32 / 2];
            let nibble = if ib32 % 2 == 0 { sc & 0x0f } else { sc >> 4 };
            let db = d * (1 + 2 * nibble as u32) as f32;
            let qh = qh_bytes[ib32] as usize;
            let qs = &qs_all[ib32 * 8..ib32 * 8 + 8];

            for l in 0..4 {
                let signs = signs_all[ib32 * 4 + l];
                let idx1 = qs[2 * l] as usize | ((qh << (8 - 2 * l)) & 256);
                let idx2 = qs[2 * l + 1] as usize | ((qh << (7 - 2 * l)) & 256);
                let g1 = IQ3S_GRID[idx1].to_le_bytes();
                let g2 = IQ3S_GRID[idx2].to_le_bytes();
                let out = &mut out_blk[ib32 * 32 + l * 8..ib32 * 32 + (l + 1) * 8];
                for j in 0..4 {
                    let s1 = if (signs & KMASK_IQ2XS[j]) != 0 { -1.0 } else { 1.0 };
                    let s2 = if (signs & KMASK_IQ2XS[j + 4]) != 0 { -1.0 } else { 1.0 };
                    out[j] = db * g1[j] as f32 * s1;
                    out[j + 4] = db * g2[j] as f32 * s2;
                }
            }
        }
    }
}

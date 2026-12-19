//! Standard scalar & K-quant dequantizers: Q8_0, Q2_0, Q4_K, Q5_K, Q6_K.
//!
//! How K-quants work from the ground up:
//! Instead of giving every 32 weights a full 16-bit float scale (which wastes memory),
//! K-quants group 256 weights into a "super-block" with one f16 master scale (`d`, plus `dmin`
//! for asymmetric formats) and pack tiny 6-bit or 8-bit sub-block scales for every 16 or 32
//! weights inside. That keeps quantization error low while staying very compact.

use super::fp4::{f16_to_f32, read_le_u16};

/// Unpacks a 6-bit scale and 6-bit min for sub-block `j` (0..8) from the 12-byte `scales` array
/// shared by `Q4_K` and `Q5_K`.
///
/// Bit layout of `q[12]`:
/// - Sub-blocks 0..4: low 6 bits of `q[0..4]` (scales) and `q[4..8]` (mins).
/// - Sub-blocks 4..8: low 4 bits come from `q[8..12]`, high 2 bits are packed into the top
///   2 bits of `q[0..4]` (scales) and `q[4..8]` (mins).
#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Dequantizes `Q4_0` (18 bytes per 32 weights, 4.5 bpw).
/// Symmetric 4-bit: `w = (q - 8) * d`, low nibbles are `[0..16]`, high nibbles are `[16..32]`.
pub fn dequantize_q4_0(src: &[u8], dst: &mut [f32]) {
    let n = dst.len();
    assert_eq!(n % 32, 0, "Q4_0 requires row length divisible by 32");

    for b in 0..(n / 32) {
        let blk = &src[b * 18..(b + 1) * 18];
        let d = f16_to_f32(read_le_u16(blk, 0));
        let qs = &blk[2..18];
        let out = &mut dst[b * 32..(b + 1) * 32];
        for j in 0..16 {
            let v0 = ((qs[j] & 0x0f) as i32) - 8;
            let v1 = ((qs[j] >> 4) as i32) - 8;
            out[j] = v0 as f32 * d;
            out[j + 16] = v1 as f32 * d;
        }
    }
}

/// Dequantizes `Q4_1` (20 bytes per 32 weights, 5.0 bpw).
/// Asymmetric 4-bit: `w = q * d + m`, low nibbles `[0..16]`, high nibbles `[16..32]`.
pub fn dequantize_q4_1(src: &[u8], dst: &mut [f32]) {
    let n = dst.len();
    assert_eq!(n % 32, 0, "Q4_1 requires row length divisible by 32");

    for b in 0..(n / 32) {
        let blk = &src[b * 20..(b + 1) * 20];
        let d = f16_to_f32(read_le_u16(blk, 0));
        let m = f16_to_f32(read_le_u16(blk, 2));
        let qs = &blk[4..20];
        let out = &mut dst[b * 32..(b + 1) * 32];
        for j in 0..16 {
            out[j] = (qs[j] & 0x0f) as f32 * d + m;
            out[j + 16] = (qs[j] >> 4) as f32 * d + m;
        }
    }
}

/// Dequantizes `Q5_0` (22 bytes per 32 weights, 5.5 bpw).
/// Symmetric 5-bit: `w = ((q | (qh_bit << 4)) - 16) * d`.
pub fn dequantize_q5_0(src: &[u8], dst: &mut [f32]) {
    let n = dst.len();
    assert_eq!(n % 32, 0, "Q5_0 requires row length divisible by 32");

    for b in 0..(n / 32) {
        let blk = &src[b * 22..(b + 1) * 22];
        let d = f16_to_f32(read_le_u16(blk, 0));
        let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
        let qs = &blk[6..22];
        let out = &mut dst[b * 32..(b + 1) * 32];
        for j in 0..16 {
            let xh0 = ((qh >> j) & 1) << 4;
            let xh1 = ((qh >> (j + 16)) & 1) << 4;
            let v0 = (((qs[j] & 0x0f) as u32 | xh0) as i32) - 16;
            let v1 = (((qs[j] >> 4) as u32 | xh1) as i32) - 16;
            out[j] = v0 as f32 * d;
            out[j + 16] = v1 as f32 * d;
        }
    }
}

/// Dequantizes `Q5_1` (24 bytes per 32 weights, 6.0 bpw).
/// Asymmetric 5-bit: `w = (q | (qh_bit << 4)) * d + m`.
pub fn dequantize_q5_1(src: &[u8], dst: &mut [f32]) {
    let n = dst.len();
    assert_eq!(n % 32, 0, "Q5_1 requires row length divisible by 32");

    for b in 0..(n / 32) {
        let blk = &src[b * 24..(b + 1) * 24];
        let d = f16_to_f32(read_le_u16(blk, 0));
        let m = f16_to_f32(read_le_u16(blk, 2));
        let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
        let qs = &blk[8..24];
        let out = &mut dst[b * 32..(b + 1) * 32];
        for j in 0..16 {
            let xh0 = ((qh >> j) & 1) << 4;
            let xh1 = ((qh >> (j + 16)) & 1) << 4;
            out[j] = ((qs[j] & 0x0f) as u32 | xh0) as f32 * d + m;
            out[j + 16] = ((qs[j] >> 4) as u32 | xh1) as f32 * d + m;
        }
    }
}

/// Dequantizes `Q2_K` (84 bytes per 256 weights, 2.625 bpw).
pub fn dequantize_q2_k(src: &[u8], dst: &mut [f32]) {
    let n = dst.len();
    assert_eq!(n % 256, 0, "Q2_K requires row length divisible by 256");

    for b in 0..(n / 256) {
        let blk = &src[b * 84..(b + 1) * 84];
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = f16_to_f32(read_le_u16(blk, 80));
        let dmin = f16_to_f32(read_le_u16(blk, 82));
        let out_blk = &mut dst[b * 256..(b + 1) * 256];

        let mut is = 0usize;
        let mut y_off = 0usize;
        for half in 0..2 {
            let q = &qs[half * 32..(half + 1) * 32];
            for shift in [0u32, 2, 4, 6] {
                let sc0 = scales[is];
                let dl0 = d * (sc0 & 0x0f) as f32;
                let ml0 = dmin * (sc0 >> 4) as f32;
                for l in 0..16 {
                    out_blk[y_off + l] = dl0 * ((q[l] >> shift) & 3) as f32 - ml0;
                }
                is += 1;
                y_off += 16;

                let sc1 = scales[is];
                let dl1 = d * (sc1 & 0x0f) as f32;
                let ml1 = dmin * (sc1 >> 4) as f32;
                for l in 0..16 {
                    out_blk[y_off + l] = dl1 * ((q[16 + l] >> shift) & 3) as f32 - ml1;
                }
                is += 1;
                y_off += 16;
            }
        }
    }
}

/// Dequantizes `Q3_K` (110 bytes per 256 weights, 3.4375 bpw).
pub fn dequantize_q3_k(src: &[u8], dst: &mut [f32]) {
    let n = dst.len();
    assert_eq!(n % 256, 0, "Q3_K requires row length divisible by 256");

    for b in 0..(n / 256) {
        let blk = &src[b * 110..(b + 1) * 110];
        let hmask = &blk[0..32];
        let qs = &blk[32..96];
        let scales_raw = &blk[96..108];
        let d_all = f16_to_f32(read_le_u16(blk, 108));
        let out_blk = &mut dst[b * 256..(b + 1) * 256];

        let a0 = u32::from_le_bytes([scales_raw[0], scales_raw[1], scales_raw[2], scales_raw[3]]);
        let a1 = u32::from_le_bytes([scales_raw[4], scales_raw[5], scales_raw[6], scales_raw[7]]);
        let tmp = u32::from_le_bytes([scales_raw[8], scales_raw[9], scales_raw[10], scales_raw[11]]);

        let aux = [
            (a0 & 0x0f0f_0f0f) | (((tmp >> 0) & 0x0303_0303) << 4),
            (a1 & 0x0f0f_0f0f) | (((tmp >> 2) & 0x0303_0303) << 4),
            ((a0 >> 4) & 0x0f0f_0f0f) | (((tmp >> 4) & 0x0303_0303) << 4),
            ((a1 >> 4) & 0x0f0f_0f0f) | (((tmp >> 6) & 0x0303_0303) << 4),
        ];
        let mut sc = [0i8; 16];
        for (i, &word) in aux.iter().enumerate() {
            let bytes = word.to_le_bytes();
            for j in 0..4 {
                sc[i * 4 + j] = bytes[j] as i8;
            }
        }

        let mut is = 0usize;
        let mut y_off = 0usize;
        let mut m: u8 = 1;
        for half in 0..2 {
            let q = &qs[half * 32..(half + 1) * 32];
            for shift in [0u32, 2, 4, 6] {
                let dl0 = d_all * (sc[is] as i32 - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let qv = ((q[l] >> shift) & 3) as i32 - if (hmask[l] & m) != 0 { 0 } else { 4 };
                    out_blk[y_off + l] = dl0 * qv as f32;
                }
                y_off += 16;

                let dl1 = d_all * (sc[is] as i32 - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let qv = ((q[16 + l] >> shift) & 3) as i32
                        - if (hmask[16 + l] & m) != 0 { 0 } else { 4 };
                    out_blk[y_off + l] = dl1 * qv as f32;
                }
                y_off += 16;

                m = m.wrapping_shl(1);
            }
        }
    }
}

/// Dequantizes `Q8_0` (34 bytes per 32 weights, 8.5 bpw).
/// Used heavily in Inkling-2-Mini attention projections (`attn_k`, `attn_v`, `attn_output`).
pub fn dequantize_q8_0(src: &[u8], dst: &mut [f32]) {
    let n = dst.len();
    assert_eq!(n % 32, 0, "Q8_0 requires row length divisible by 32");

    for b in 0..(n / 32) {
        let blk = &src[b * 34..(b + 1) * 34];
        let d = f16_to_f32(read_le_u16(blk, 0));
        let out = &mut dst[b * 32..(b + 1) * 32];
        for j in 0..32 {
            out[j] = (blk[2 + j] as i8) as f32 * d;
        }
    }
}

/// Dequantizes mainline `Q2_0` (`GGML_TYPE_Q2_0 = 42`, 18 bytes per 64 weights, 2.25 bpw).
///
/// Why this is critical for Inkling-2-Mini:
/// 23 of the 24 MoE `ffn_down_exps.weight` tensors (~2.1 GB, 28% of the whole model!) use Q2_0
/// because `ffn_down` has row width 1152 (divisible by 64, not by 256).
///
/// Exact llama.cpp mapping: 2-bit unsigned value `q ∈ {0, 1, 2, 3}` maps to `(q - 1) * d`
/// i.e., `{-1, 0, +1, +2} * d`.
pub fn dequantize_q2_0(src: &[u8], dst: &mut [f32]) {
    let n = dst.len();
    assert_eq!(n % 64, 0, "Q2_0 requires row length divisible by 64");

    for b in 0..(n / 64) {
        let blk = &src[b * 18..(b + 1) * 18];
        let d = f16_to_f32(read_le_u16(blk, 0));
        let qs = &blk[2..18];
        let out = &mut dst[b * 64..(b + 1) * 64];

        for j in 0..64 {
            let q = ((qs[j / 4] >> ((j % 4) * 2)) & 0x03) as i32;
            out[j] = (q - 1) as f32 * d;
        }
    }
}

/// Dequantizes `Q4_K` (144 bytes per 256 weights, 4.5 bpw).
/// Asymmetric 4-bit super-block: `w = (d * scale) * q - (dmin * min)`.
pub fn dequantize_q4_k(src: &[u8], dst: &mut [f32]) {
    let n = dst.len();
    assert_eq!(n % 256, 0, "Q4_K requires row length divisible by 256");

    for b in 0..(n / 256) {
        let blk = &src[b * 144..(b + 1) * 144];
        let d = f16_to_f32(read_le_u16(blk, 0));
        let dmin = f16_to_f32(read_le_u16(blk, 2));
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let out_blk = &mut dst[b * 256..(b + 1) * 256];

        let mut is = 0usize;
        for j in (0..256).step_by(64) {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d1 = d * sc1 as f32;
            let min1 = dmin * m1 as f32;
            let d2 = d * sc2 as f32;
            let min2 = dmin * m2 as f32;

            let q = &qs[(j / 2)..(j / 2 + 32)];
            for l in 0..32 {
                out_blk[j + l] = d1 * (q[l] & 0x0f) as f32 - min1;
                out_blk[j + 32 + l] = d2 * (q[l] >> 4) as f32 - min2;
            }
            is += 2;
        }
    }
}

/// Dequantizes `Q5_K` (176 bytes per 256 weights, 5.5 bpw).
///
/// How Q5_K extends Q4_K:
/// Same `d`, `dmin`, `scales[12]`, and 4-bit low nibbles `qs[128]`, plus an extra `qh[32]`
/// array storing the 5th (MSB, value `+16`) bit for all 256 weights. Each byte `qh[l]` holds
/// 8 high-bits corresponding to the 8 sub-blocks at lane `l`.
pub fn dequantize_q5_k(src: &[u8], dst: &mut [f32]) {
    let n = dst.len();
    assert_eq!(n % 256, 0, "Q5_K requires row length divisible by 256");

    for b in 0..(n / 256) {
        let blk = &src[b * 176..(b + 1) * 176];
        let d = f16_to_f32(read_le_u16(blk, 0));
        let dmin = f16_to_f32(read_le_u16(blk, 2));
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let out_blk = &mut dst[b * 256..(b + 1) * 256];

        let mut is = 0usize;
        let mut u1: u8 = 1;
        let mut u2: u8 = 2;

        for j in (0..256).step_by(64) {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d1 = d * sc1 as f32;
            let min1 = dmin * m1 as f32;
            let d2 = d * sc2 as f32;
            let min2 = dmin * m2 as f32;

            let ql = &qs[(j / 2)..(j / 2 + 32)];
            for l in 0..32 {
                let hi1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
                let hi2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
                out_blk[j + l] = d1 * ((ql[l] & 0x0f) + hi1) as f32 - min1;
                out_blk[j + 32 + l] = d2 * ((ql[l] >> 4) + hi2) as f32 - min2;
            }
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

/// Dequantizes `Q6_K` (210 bytes per 256 weights, 6.5625 bpw).
/// Symmetric 6-bit super-block: 4 low bits in `ql[128]` + 2 high bits in `qh[64]` -> signed `[-32, 31]`,
/// multiplied by signed 8-bit sub-block scales `sc[16]` and master `f16` scale `d` (stored at the end!).
pub fn dequantize_q6_k(src: &[u8], dst: &mut [f32]) {
    let n = dst.len();
    assert_eq!(n % 256, 0, "Q6_K requires row length divisible by 256");

    for b in 0..(n / 256) {
        let blk = &src[b * 210..(b + 1) * 210];
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let sc = &blk[192..208];
        let d = f16_to_f32(read_le_u16(blk, 208));
        let out_blk = &mut dst[b * 256..(b + 1) * 256];

        for half in 0..2 {
            let ql_h = &ql[half * 64..(half + 1) * 64];
            let qh_h = &qh[half * 32..(half + 1) * 32];
            let sc_h = &sc[half * 8..(half + 1) * 8];
            let y = &mut out_blk[half * 128..(half + 1) * 128];

            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql_h[l] & 0x0f) | (((qh_h[l] >> 0) & 3) << 4)) as i32 - 32;
                let q2 = ((ql_h[l + 32] & 0x0f) | (((qh_h[l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4)) as i32 - 32;

                y[l] = d * (sc_h[is] as i8) as f32 * q1 as f32;
                y[l + 32] = d * (sc_h[is + 2] as i8) as f32 * q2 as f32;
                y[l + 64] = d * (sc_h[is + 4] as i8) as f32 * q3 as f32;
                y[l + 96] = d * (sc_h[is + 6] as i8) as f32 * q4 as f32;
            }
        }
    }
}

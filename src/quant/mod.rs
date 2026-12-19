//! Unified quantization dispatcher, block-by-block fused dot product, and RMSNorm.
//!
//! Architecture note:
//! Every quantization format in `Inkling-2-Mini-UD-IQ1_S.gguf` (all 14 of them!) flows through
//! this module. For inference (`dot_row`), we dequantize one block (32, 64, or 256 floats) at a
//! time into a tiny stack buffer `[f32; 256]` and immediately accumulate the dot product. That
//! keeps working memory inside L1 cache and avoids ever allocating gigabytes of f32 weight matrices.

pub mod act_quant;
pub mod fp4;
pub mod grids;
pub mod int_dot;
pub mod iq_quants;
pub mod k_quants;

use rayon::prelude::*;

use crate::gguf::GgmlType;

/// Returns `(elements_per_block, bytes_per_block)` for every supported GGML quantization format.
pub fn block_layout(ty: GgmlType) -> Option<(usize, usize)> {
    match ty {
        GgmlType::F32 => Some((1, 4)),
        GgmlType::F16 | GgmlType::BF16 => Some((1, 2)),
        GgmlType::Q4_0 | GgmlType::IQ4NL => Some((32, 18)),
        GgmlType::Q4_1 => Some((32, 20)),
        GgmlType::Q5_0 => Some((32, 22)),
        GgmlType::Q5_1 => Some((32, 24)),
        GgmlType::Q8_0 => Some((32, 34)),
        GgmlType::Q2_0 => Some((64, 18)),
        GgmlType::NVFP4 => Some((64, 36)),
        GgmlType::Q2K => Some((256, 84)),
        GgmlType::Q3K => Some((256, 110)),
        GgmlType::Q4K => Some((256, 144)),
        GgmlType::Q5K => Some((256, 176)),
        GgmlType::Q6K => Some((256, 210)),
        GgmlType::IQ4XS => Some((256, 136)),
        GgmlType::IQ3XXS => Some((256, 98)),
        GgmlType::IQ3S => Some((256, 110)),
        GgmlType::IQ1M => Some((256, 56)),
        GgmlType::IQ2XXS => Some((256, 66)),
        GgmlType::IQ2XS => Some((256, 74)),
        GgmlType::IQ2S => Some((256, 82)),
        GgmlType::IQ1S => Some((256, 50)),
        _ => None,
    }
}

/// Dequantizes a contiguous row of `dst.len()` weights from `src` bytes into `dst`.
pub fn dequantize_row(ty: GgmlType, src: &[u8], dst: &mut [f32]) {
    match ty {
        GgmlType::F32 => fp4::dequantize_f32(src, dst),
        GgmlType::F16 => fp4::dequantize_f16(src, dst),
        GgmlType::BF16 => fp4::dequantize_bf16(src, dst),
        GgmlType::NVFP4 => fp4::dequantize_nvfp4(src, dst),
        GgmlType::Q4_0 => k_quants::dequantize_q4_0(src, dst),
        GgmlType::Q4_1 => k_quants::dequantize_q4_1(src, dst),
        GgmlType::Q5_0 => k_quants::dequantize_q5_0(src, dst),
        GgmlType::Q5_1 => k_quants::dequantize_q5_1(src, dst),
        GgmlType::Q8_0 => k_quants::dequantize_q8_0(src, dst),
        GgmlType::Q2_0 => k_quants::dequantize_q2_0(src, dst),
        GgmlType::Q2K => k_quants::dequantize_q2_k(src, dst),
        GgmlType::Q3K => k_quants::dequantize_q3_k(src, dst),
        GgmlType::Q4K => k_quants::dequantize_q4_k(src, dst),
        GgmlType::Q5K => k_quants::dequantize_q5_k(src, dst),
        GgmlType::Q6K => k_quants::dequantize_q6_k(src, dst),
        GgmlType::IQ4NL => iq_quants::dequantize_iq4_nl(src, dst),
        GgmlType::IQ4XS => iq_quants::dequantize_iq4_xs(src, dst),
        GgmlType::IQ3XXS => iq_quants::dequantize_iq3_xxs(src, dst),
        GgmlType::IQ3S => iq_quants::dequantize_iq3_s(src, dst),
        GgmlType::IQ1M => iq_quants::dequantize_iq1_m(src, dst),
        GgmlType::IQ2XXS => iq_quants::dequantize_iq2_xxs(src, dst),
        GgmlType::IQ2XS => iq_quants::dequantize_iq2_xs(src, dst),
        GgmlType::IQ2S => iq_quants::dequantize_iq2_s(src, dst),
        GgmlType::IQ1S => iq_quants::dequantize_iq1_s(src, dst),
        other => panic!("Unsupported quantization type: {:?}", other),
    }
}

/// Computes the byte length of one row of `row_len` elements for quantization type `ty`.
#[inline]
pub fn row_byte_len(ty: GgmlType, row_len: usize) -> usize {
    let (blk_elems, blk_bytes) =
        block_layout(ty).unwrap_or_else(|| panic!("Unsupported quant type: {:?}", ty));
    assert_eq!(
        row_len % blk_elems,
        0,
        "row_len ({row_len}) must be divisible by block size ({blk_elems}) for {:?}",
        ty
    );
    (row_len / blk_elems) * blk_bytes
}

/// Dequantizes a single row `row_idx` from a 2D (or flattened 3D) quantized tensor.
pub fn read_row_f32(
    ty: GgmlType,
    tensor_bytes: &[u8],
    row_len: usize,
    row_idx: usize,
    dst: &mut [f32],
) {
    debug_assert_eq!(dst.len(), row_len);
    let rb = row_byte_len(ty, row_len);
    let start = row_idx * rb;
    dequantize_row(ty, &tensor_bytes[start..start + rb], dst);
}

/// Fused block-by-block dot product between a quantized weight row (`row_bytes`) and an `f32`
/// activation vector `x`.
///
/// Why this matters for M4:
/// Rather than materializing a full `f32` matrix in RAM (which would blow past 16 GB on M2 Air),
/// we decode one block at a time into a 1 KB stack buffer (`[f32; 256]`) and immediately multiply-
/// accumulate with `x`. In M6/M7 we will replace this inner loop with NEON integer dot products
/// and Metal GPU shaders without changing any caller code.
pub fn dot_row(ty: GgmlType, row_bytes: &[u8], x: &[f32]) -> f32 {
    let n = x.len();
    match ty {
        // Fast path for unquantized F32 weights: no temporary buffer needed.
        GgmlType::F32 => {
            let mut sum = 0.0f32;
            for i in 0..n {
                sum += fp4::read_le_f32(row_bytes, i * 4) * x[i];
            }
            sum
        }
        GgmlType::BF16 => {
            let mut sum = 0.0f32;
            for i in 0..n {
                sum += fp4::bf16_to_f32(fp4::read_le_u16(row_bytes, i * 2)) * x[i];
            }
            sum
        }
        GgmlType::F16 => {
            let mut sum = 0.0f32;
            for i in 0..n {
                sum += fp4::f16_to_f32(fp4::read_le_u16(row_bytes, i * 2)) * x[i];
            }
            sum
        }
        _ => {
            let (blk_elems, blk_bytes) =
                block_layout(ty).unwrap_or_else(|| panic!("Unsupported quant type: {:?}", ty));
            assert_eq!(n % blk_elems, 0);
            let mut buf = [0.0f32; 256];
            let mut sum = 0.0f32;
            for b in 0..(n / blk_elems) {
                let src = &row_bytes[b * blk_bytes..(b + 1) * blk_bytes];
                let dst = &mut buf[..blk_elems];
                dequantize_row(ty, src, dst);
                let xb = &x[b * blk_elems..(b + 1) * blk_elems];
                for j in 0..blk_elems {
                    sum += dst[j] * xb[j];
                }
            }
            sum
        }
    }
}

/// Matrix-vector multiply `out[r] = dot(W[r, :], x)` for a GGML-layout weight matrix of shape
/// `(in_dim, out_dim)` where `in_dim` is the contiguous inner dimension.
///
/// Parallelism & determinism note:
/// Each output row `r` is independent and computes its own `dot_row` in the exact same
/// left-to-right block order as the single-threaded loop. Splitting across threads by output row
/// therefore guarantees bit-identical floating-point outputs to single-threaded execution.
/// Tiny projections (`out_dim < 64`, e.g., 32-row dynamic convs) stay serial to avoid thread-pool
/// dispatch overhead.
pub fn matvec(
    ty: GgmlType,
    weight_bytes: &[u8],
    in_dim: usize,
    out_dim: usize,
    x: &[f32],
    out: &mut [f32],
) {
    debug_assert_eq!(x.len(), in_dim);
    debug_assert_eq!(out.len(), out_dim);
    let rb = row_byte_len(ty, in_dim);
    if out_dim >= 64 {
        out.par_iter_mut().enumerate().for_each(|(r, slot)| {
            let row = &weight_bytes[r * rb..(r + 1) * rb];
            *slot = dot_row(ty, row, x);
        });
    } else {
        for r in 0..out_dim {
            let row = &weight_bytes[r * rb..(r + 1) * rb];
            out[r] = dot_row(ty, row, x);
        }
    }
}

/// Matrix-vector multiply with optional `llama.cpp` CPU activation quantization emulation.
///
/// When `emulate_ggml` is `true`, `x` is quantized once into `ty`'s paired `vec_dot_type`
/// (`Q8_K`, `Q8_0`, or `BF16`) and dequantized back to `f32` before calling `matvec`.
pub fn matvec_with_emu(
    ty: GgmlType,
    weight_bytes: &[u8],
    in_dim: usize,
    out_dim: usize,
    x: &[f32],
    out: &mut [f32],
    emulate_ggml: bool,
) {
    if emulate_ggml {
        // Bit-exact path: quantize `x` once exactly like ggml-cpu, then run integer kernels that
        // reproduce ggml's NEON accumulation order (see `int_dot`).
        if let Some(acts) = int_dot::quantize_for(ty, x) {
            debug_assert_eq!(out.len(), out_dim);
            let rb = row_byte_len(ty, in_dim);
            if out_dim >= 64 {
                out.par_iter_mut().enumerate().for_each(|(r, slot)| {
                    *slot = int_dot::vec_dot(ty, &weight_bytes[r * rb..(r + 1) * rb], &acts);
                });
            } else {
                for (r, slot) in out.iter_mut().enumerate() {
                    *slot = int_dot::vec_dot(ty, &weight_bytes[r * rb..(r + 1) * rb], &acts);
                }
            }
            return;
        }
    }
    if emulate_ggml && act_quant::act_quant_for_weight(ty) != act_quant::ActQuantKind::None {
        let mut x_emu = vec![0.0f32; in_dim];
        if act_quant::emulate_activation_for_weight(ty, x, &mut x_emu) {
            matvec(ty, weight_bytes, in_dim, out_dim, &x_emu, out);
            return;
        }
    }
    matvec(ty, weight_bytes, in_dim, out_dim, x, out);
}

/// Root-Mean-Square Layer Normalization: `out[i] = x[i] / sqrt(mean(x^2) + eps) * weight[i]`.
pub fn rmsnorm(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    debug_assert_eq!(out.len(), x.len());
    debug_assert_eq!(x.len(), weight.len());
    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let inv_rms = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

//! Normalization and vector-clipping ops used throughout Inkling-2-Mini.
//!
//! Inkling-2 uses three distinct normalization primitives:
//! 1. Standard weighted `rmsnorm` (for layer inputs, embeddings, final output).
//! 2. Weightless `unit_rmsnorm` (for Value heads `use_value_norm_no_gamma`, AttnRes keys/values,
//!    and loop controller inputs `[unorm(h); unorm(m)]`).
//! 3. `l2_clip` (caps the L2 norm of Q, K, and relative-position vectors R to prevent attention
//!    logit explosions over 1M-token contexts without needing RoPE).

/// Weighted RMSNorm: `out[i] = x[i] / sqrt(mean(x^2) + eps) * weight[i]`.
pub fn rmsnorm(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    debug_assert_eq!(out.len(), x.len());
    debug_assert_eq!(x.len(), weight.len());
    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let inv_rms = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

/// Weightless RMSNorm (no learned gamma): `out[i] = x[i] / sqrt(mean(x^2) + eps)`.
///
/// Used in three critical places in Inkling-2:
/// - Attention Value heads (`use_value_norm_no_gamma = true`)
/// - Depth residual attention (`attn_res_normalize_values = true`)
/// - Loop message controller inputs (`unorm(h)` and `unorm(m)`)
pub fn unit_rmsnorm(out: &mut [f32], x: &[f32], eps: f32) {
    debug_assert_eq!(out.len(), x.len());
    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let inv_rms = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv_rms;
    }
}

/// In-place weightless RMSNorm on a single vector (e.g., one attention head of width 128).
pub fn unit_rmsnorm_inplace(x: &mut [f32], eps: f32) {
    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let inv_rms = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    for v in x.iter_mut() {
        *v *= inv_rms;
    }
}

/// In-place L2 norm clipping with optional per-element learned scale:
/// First multiplies by `scale` (if present), then clips L2 norm to `threshold`:
///   `v[i] = x[i] * scale[i]`
///   `v[i] *= min(threshold / (||v||_2 + 1e-6), 1.0)`
///
/// Why Inkling-2 does this:
/// Without RoPE, unbounded Q/K/R norms can cause softmax saturation at long contexts.
/// Applying the learned clip weight first and then clamping L2 norm matches `llama.cpp`'s
/// `MUL(x, clip_w) -> L2_NORM(threshold) -> SCALE(threshold)` graph exactly.
pub fn l2_clip_inplace(x: &mut [f32], threshold: f32, scale: Option<&[f32]>) {
    if let Some(s) = scale {
        debug_assert_eq!(x.len(), s.len());
        for i in 0..x.len() {
            x[i] *= s[i];
        }
    }
    let norm = x.iter().map(|&v| v * v).sum::<f32>().sqrt();
    let factor = (threshold / (norm + 1e-6)).min(1.0);
    if factor < 1.0 {
        for v in x.iter_mut() {
            *v *= factor;
        }
    }
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Numerically stable in-place softmax.
pub fn softmax_inplace(x: &mut [f32]) {
    let max_v = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max_v).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

//! Inkling-2-Mini NoPE Attention (relative position bias + attention sink + output gate + log scaling).
//!
//! How this differs from standard Llama attention:
//! 1. **No RoPE**: Instead of rotating Q and K, each query head projects a 16-dim vector `r`
//!    (`attn_rel`) that dots against a learned distance table `attn_rel_bias` `(16, 1024)` to add
//!    a relative position bias for distances `0..1024`.
//! 2. **L2 Clipping & Value Norm**: Q, K, and R are L2-clipped per head; V gets weightless RMSNorm.
//! 3. **Learned Attention Sink**: Each query head predicts a scalar `sink_logit` (`attn_sink_proj`)
//!    representing a virtual "zero-value" token appended to the softmax denominator—letting heads
//!    dump unused attention mass cleanly instead of over-attending to token 0.
//! 4. **Log-Position Scaling (Global Layers 5, 11, 17, 23)**: When `pos > 8192`, Q and R are
//!    multiplied by `1 + 0.1 * ln(pos / 8192)` to keep attention sharp at up to 1M tokens.
//! 5. **Sigmoid Output Gate**: Before `attn_output`, the concatenated head outputs are multiplied
//!    elementwise by `sigmoid(attn_gate(x))`.

use crate::ops::norm::{l2_clip_inplace, sigmoid, unit_rmsnorm_inplace};

pub struct AttentionParams<'a> {
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub is_local: bool,
    pub sliding_window: usize,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub rms_norm_eps: f32,
    pub log_scale_floor: usize,
    pub log_scale_alpha: f32,
    pub pos: usize,
    pub q_clip_scale: &'a [f32],   // (head_dim, n_heads)
    pub rel_clip_scale: &'a [f32], // (d_rel, n_heads)
    pub rel_bias_table: &'a [f32], // (d_rel, rel_extent)
    pub sink_logits: &'a [f32],    // (n_heads,)
}

/// Applies Q/K/R L2 clipping, V weightless RMSNorm, and (on global layers) log-position scaling.
pub fn prepare_qkvr(
    q: &mut [f32],
    k: &mut [f32],
    v: &mut [f32],
    r: &mut [f32],
    p: &AttentionParams<'_>,
) {
    let pos1 = p.pos + 1;
    let tau = if !p.is_local && pos1 > p.log_scale_floor {
        1.0 + p.log_scale_alpha * ((pos1 as f32) / (p.log_scale_floor as f32)).ln()
    } else {
        1.0
    };

    // Clip Q (with learned q_clip_scale) and R (with learned rel_clip_scale) per query head.
    for h in 0..p.n_heads {
        let qh = &mut q[h * p.head_dim..(h + 1) * p.head_dim];
        let qs = &p.q_clip_scale[h * p.head_dim..(h + 1) * p.head_dim];
        l2_clip_inplace(qh, p.qk_clip, Some(qs));

        let rh = &mut r[h * p.d_rel..(h + 1) * p.d_rel];
        let rs = &p.rel_clip_scale[h * p.d_rel..(h + 1) * p.d_rel];
        l2_clip_inplace(rh, p.rel_clip, Some(rs));

        if tau != 1.0 {
            for val in qh.iter_mut() {
                *val *= tau;
            }
            for val in rh.iter_mut() {
                *val *= tau;
            }
        }
    }

    // Clip K (no learned scale) and RMS-normalize V (no gamma) per KV head.
    for kh in 0..p.n_kv_heads {
        let k_slice = &mut k[kh * p.head_dim..(kh + 1) * p.head_dim];
        l2_clip_inplace(k_slice, p.qk_clip, None);

        let v_slice = &mut v[kh * p.head_dim..(kh + 1) * p.head_dim];
        unit_rmsnorm_inplace(v_slice, p.rms_norm_eps);
    }
}

/// Computes single-token GQA attention over cached keys `k_cache` and values `v_cache`
/// (each containing `seq_len` entries of width `n_kv_heads * head_dim`), applying the
/// banded relative position bias, attention sink, and sigmoid output gate.
pub fn attend_single_token(
    q: &[f32],
    r: &[f32],
    gate: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    seq_len: usize,
    p: &AttentionParams<'_>,
    out: &mut [f32],
) {
    let kv_dim = p.n_kv_heads * p.head_dim;
    let group_size = p.n_heads / p.n_kv_heads;
    let scale = 1.0 / (p.head_dim as f32).sqrt();

    // Sliding-window layers only attend to the most recent `sliding_window` tokens.
    let start_pos = if p.is_local {
        seq_len.saturating_sub(p.sliding_window)
    } else {
        0
    };
    let active_len = seq_len - start_pos;
    let mut scores = vec![0.0f32; active_len + 1]; // +1 for the virtual sink token

    for h in 0..p.n_heads {
        let kh = h / group_size;
        let qh = &q[h * p.head_dim..(h + 1) * p.head_dim];
        let rh = &r[h * p.d_rel..(h + 1) * p.d_rel];

        // 1. Compute attention logits: Q·K / sqrt(d) + relative_bias(distance)
        let mut max_s = f32::NEG_INFINITY;
        for (idx, t) in (start_pos..seq_len).enumerate() {
            let kt = &k_cache[t * kv_dim + kh * p.head_dim..t * kv_dim + (kh + 1) * p.head_dim];
            let mut dot = 0.0f32;
            for d in 0..p.head_dim {
                dot += qh[d] * kt[d];
            }
            let mut logit = dot * scale;

            // Banded relative bias for distances 0 .. rel_extent-1 (distance 0 = current token)
            let dist = (seq_len - 1) - t;
            if dist < p.rel_extent {
                let rb = &p.rel_bias_table[dist * p.d_rel..(dist + 1) * p.d_rel];
                let mut rel_dot = 0.0f32;
                for d in 0..p.d_rel {
                    rel_dot += rh[d] * rb[d];
                }
                logit += rel_dot;
            }

            scores[idx] = logit;
            if logit > max_s {
                max_s = logit;
            }
        }

        // 2. Append the learned sink logit (contributes to softmax denominator with zero value).
        let sink = p.sink_logits[h];
        scores[active_len] = sink;
        if sink > max_s {
            max_s = sink;
        }

        // 3. Softmax over [start_pos..seq_len] + sink
        let mut sum_exp = 0.0f32;
        for s in scores.iter_mut() {
            *s = (*s - max_s).exp();
            sum_exp += *s;
        }
        let inv_sum = 1.0 / sum_exp;

        // 4. Weighted sum of Values (sink has V = 0, so we only loop over `0..active_len`)
        let out_h = &mut out[h * p.head_dim..(h + 1) * p.head_dim];
        out_h.fill(0.0);
        for (idx, t) in (start_pos..seq_len).enumerate() {
            let w = scores[idx] * inv_sum;
            let vt = &v_cache[t * kv_dim + kh * p.head_dim..t * kv_dim + (kh + 1) * p.head_dim];
            for d in 0..p.head_dim {
                out_h[d] += w * vt[d];
            }
        }

        // 5. Elementwise sigmoid output gate before `attn_output` projection.
        let gate_h = &gate[h * p.head_dim..(h + 1) * p.head_dim];
        for d in 0..p.head_dim {
            out_h[d] *= sigmoid(gate_h[d]);
        }
    }
}

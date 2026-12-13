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

use crate::ops::norm::{l2_clip_inplace, unit_rmsnorm_inplace};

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

/// Computes single-token GQA attention over an iterator of `(k, v, abs_pos)` entries,
/// computing relative distance directly as `dist = p.pos - abs_pos` so ring-buffered local
/// caches behave identically to unbounded caches past `sliding_window` (1,024 tokens).
///
/// The caller applies the sigmoid output gate after this call (matching `llama.cpp`'s
/// `kqv_out-{il}` trace point).
pub fn attend_single_token<'a, I>(
    q: &[f32],
    r: &[f32],
    entries: I,
    p: &AttentionParams<'_>,
    out: &mut [f32],
) where
    I: Iterator<Item = (&'a [f32], &'a [f32], usize)> + Clone,
{
    let group_size = p.n_heads / p.n_kv_heads;
    let scale = 1.0 / (p.head_dim as f32).sqrt();

    let (cap_hint, _) = entries.size_hint();
    let mut scores = Vec::with_capacity(cap_hint + 1);

    for h in 0..p.n_heads {
        let kh = h / group_size;
        let kv_off = kh * p.head_dim;
        let qh = &q[h * p.head_dim..(h + 1) * p.head_dim];
        let rh = &r[h * p.d_rel..(h + 1) * p.d_rel];

        // 1. Compute attention logits: Q·K / sqrt(d) + relative_bias(pos - abs_pos)
        scores.clear();
        let mut max_s = f32::NEG_INFINITY;
        for (k_entry, _v_entry, abs_pos) in entries.clone() {
            debug_assert!(p.pos >= abs_pos);
            let dist = p.pos - abs_pos;
            if p.is_local && dist >= p.sliding_window {
                continue;
            }

            let kt = &k_entry[kv_off..kv_off + p.head_dim];
            let mut dot = 0.0f32;
            for d in 0..p.head_dim {
                dot += qh[d] * kt[d];
            }
            let mut logit = dot * scale;

            // Banded relative bias for distances 0 .. rel_extent-1 (distance 0 = current token)
            if dist < p.rel_extent {
                let rb = &p.rel_bias_table[dist * p.d_rel..(dist + 1) * p.d_rel];
                let mut rel_dot = 0.0f32;
                for d in 0..p.d_rel {
                    rel_dot += rh[d] * rb[d];
                }
                logit += rel_dot;
            }

            scores.push(logit);
            if logit > max_s {
                max_s = logit;
            }
        }

        // 2. Append the learned sink logit (contributes to softmax denominator with zero value).
        let sink = p.sink_logits[h];
        scores.push(sink);
        if sink > max_s {
            max_s = sink;
        }

        // 3. Softmax over active entries + sink
        let mut sum_exp = 0.0f32;
        for s in scores.iter_mut() {
            *s = (*s - max_s).exp();
            sum_exp += *s;
        }
        let inv_sum = 1.0 / sum_exp;

        // 4. Weighted sum of Values (sink has V = 0, so we only loop over real KV entries)
        let out_h = &mut out[h * p.head_dim..(h + 1) * p.head_dim];
        out_h.fill(0.0);
        let mut idx = 0usize;
        for (_k_entry, v_entry, abs_pos) in entries.clone() {
            let dist = p.pos - abs_pos;
            if p.is_local && dist >= p.sliding_window {
                continue;
            }
            let w = scores[idx] * inv_sum;
            idx += 1;
            let vt = &v_entry[kv_off..kv_off + p.head_dim];
            for d in 0..p.head_dim {
                out_h[d] += w * vt[d];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::kv_cache::KvStore;

    /// Verifies that `KvStore::Ring(1024)` produces bit-identical attention output to an
    /// unbounded `KvStore::Grow` across the `pos = 1023, 1024, 1025` sliding-window boundary.
    #[test]
    fn ring_matches_grow_across_1024_boundary() {
        let n_heads = 2;
        let n_kv = 1;
        let head_dim = 4;
        let d_rel = 2;
        let rel_extent = 1024;
        let sliding_window = 1024;

        let mut ring = KvStore::new_ring(sliding_window, n_kv * head_dim);
        let mut grow = KvStore::new_grow(1030, n_kv * head_dim);

        let q_clip_scale = vec![1.0f32; n_heads * head_dim];
        let rel_clip_scale = vec![1.0f32; n_heads * d_rel];
        let rel_bias_table: Vec<f32> = (0..rel_extent * d_rel)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.01)
            .collect();
        let sink_logits = vec![0.1f32, -0.2f32];
        let q = vec![0.3f32; n_heads * head_dim];
        let r = vec![0.2f32; n_heads * d_rel];

        let mut out_ring = vec![0.0f32; n_heads * head_dim];
        let mut out_grow = vec![0.0f32; n_heads * head_dim];

        for pos in 0..=1025usize {
            let k = [
                (pos as f32 * 0.013).sin(),
                (pos as f32 * 0.017).cos(),
                (pos as f32 * 0.019).sin(),
                (pos as f32 * 0.023).cos(),
            ];
            let v = [
                (pos as f32 * 0.011).cos(),
                (pos as f32 * 0.029).sin(),
                (pos as f32 * 0.031).cos(),
                (pos as f32 * 0.037).sin(),
            ];
            ring.append(&k, &v, pos);
            grow.append(&k, &v, pos);

            if matches!(pos, 0 | 1022 | 1023 | 1024 | 1025) {
                let p = AttentionParams {
                    n_heads,
                    n_kv_heads: n_kv,
                    head_dim,
                    d_rel,
                    rel_extent,
                    is_local: true,
                    sliding_window,
                    qk_clip: 1.0,
                    rel_clip: 1.0,
                    rms_norm_eps: 1e-6,
                    log_scale_floor: 8192,
                    log_scale_alpha: 0.1,
                    pos,
                    q_clip_scale: &q_clip_scale,
                    rel_clip_scale: &rel_clip_scale,
                    rel_bias_table: &rel_bias_table,
                    sink_logits: &sink_logits,
                };
                attend_single_token(&q, &r, ring.iter(), &p, &mut out_ring);
                attend_single_token(&q, &r, grow.iter(), &p, &mut out_grow);
                assert_eq!(out_ring, out_grow, "mismatch at pos={pos}");
            }
        }
    }
}

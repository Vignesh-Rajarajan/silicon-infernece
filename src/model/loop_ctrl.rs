//! Depth Residual Attention (`AttnRes`) and Rank-64 Loop Message Controllers.
//!
//! Two unique Inkling-2-Mini mechanisms live here:
//!
//! 1. **Block AttnRes (`AttnResBank`)**:
//!    Instead of a plain `x = x + sublayer_out` residual stream, Inkling-2 groups layers into
//!    blocks of 6 (`attn_res.block_size = 6`). Completed blocks are frozen as separate residual
//!    vectors in `completed_blocks`, while updates inside the current block accumulate into
//!    `partial_block`. Before every Attention, MoE, and Final Output, a learned query vector
//!    (`attn_res_query`, `ffn_res_query`, `output_res_query`) attends over all entries in
//!    `[completed_blocks..., partial_block]` using softmax(q · unit_rmsnorm(b_i)) to produce the
//!    input vector `h`.
//!
//! 2. **Rank-64 Loop Message Controller (`apply_loop_controller`)**:
//!    On passes 2 and 3 through the looped core (layers 6..17), each layer first retrieves a
//!    message vector `m` by attending over the *previous pass's* completed residual blocks using
//!    `loop_msg_query` (4 queries: Q, K, V, FFN). Then a low-rank (rank 64) gated controller
//!    blends `h` and `m`:
//!      `z = W_down @ [unorm(h); unorm(m)]`      (4608 -> 64)
//!      `out = (1 - tanh(W_forget @ z)) * h + tanh(W_gain @ z) * m`

use crate::ops::norm::{softmax_inplace, unit_rmsnorm};

/// Maintains the depth-residual history for a single token as it flows through all 48 visits.
#[derive(Clone)]
pub struct AttnResBank {
    pub d_model: usize,
    pub eps: f32,
    /// Frozen block representations (entry 0 is the normalized token embedding; every 6 layers
    /// we push the completed `partial_block` here and start a fresh partial accumulator).
    pub blocks: Vec<Vec<f32>>,
    /// Running residual sum inside the current 6-layer block (None right after a block boundary
    /// until the first sublayer update is added).
    pub partial: Option<Vec<f32>>,
}

impl AttnResBank {
    pub fn new(embed_normed: Vec<f32>, eps: f32) -> Self {
        let d_model = embed_normed.len();
        Self {
            d_model,
            eps,
            blocks: vec![embed_normed],
            partial: None,
        }
    }

    /// Adds a sublayer output (`attn_out` or `ffn_out`) into the current partial block sum.
    pub fn add_update(&mut self, delta: &[f32]) {
        match &mut self.partial {
            Some(p) => {
                for i in 0..self.d_model {
                    p[i] += delta[i];
                }
            }
            None => {
                self.partial = Some(delta.to_vec());
            }
        }
    }

    /// Closes the current 6-layer block, freezing `partial` into `blocks`.
    pub fn finish_block(&mut self) {
        if let Some(p) = self.partial.take() {
            self.blocks.push(p);
        }
    }

    /// Computes depth-attention mix over all entries `[blocks..., partial?]` using `query` (`d_model`).
    ///
    /// Both keys and values are RMS-normalized without gamma (`attn_res_normalize_values = true`)
    /// before computing `sum_i softmax(query · unorm(v_i)) * unorm(v_i)`.
    pub fn mix(&self, query: &[f32], out: &mut [f32]) {
        let count = self.blocks.len() + usize::from(self.partial.is_some());
        debug_assert!(count >= 1);

        let inv_sqrt_d = 1.0 / (self.d_model as f32).sqrt();
        let mut logits = Vec::with_capacity(count);
        let mut normed_vals: Vec<Vec<f32>> = Vec::with_capacity(count);

        for b in &self.blocks {
            let mut nb = vec![0.0f32; self.d_model];
            unit_rmsnorm(&mut nb, b, self.eps);
            let dot: f32 = query.iter().zip(nb.iter()).map(|(a, c)| a * c).sum();
            logits.push(dot * inv_sqrt_d);
            normed_vals.push(nb);
        }
        if let Some(p) = &self.partial {
            let mut np = vec![0.0f32; self.d_model];
            unit_rmsnorm(&mut np, p, self.eps);
            let dot: f32 = query.iter().zip(np.iter()).map(|(a, c)| a * c).sum();
            logits.push(dot * inv_sqrt_d);
            normed_vals.push(np);
        }

        softmax_inplace(&mut logits);
        out.fill(0.0);
        for (w, v) in logits.iter().zip(normed_vals.iter()) {
            for i in 0..self.d_model {
                out[i] += *w * v[i];
            }
        }
    }
}

/// Computes a cross-pass message vector `m` by attending over a slice of saved previous-pass
/// residual vectors using one query slice from `loop_msg_query` `(2304, 4)`.
pub fn mix_cross_pass_message(
    query: &[f32],
    prev_pass_blocks: &[Vec<f32>],
    eps: f32,
    out: &mut [f32],
) {
    let d_model = query.len();
    let inv_sqrt_d = 1.0 / (d_model as f32).sqrt();
    let mut logits = Vec::with_capacity(prev_pass_blocks.len());
    let mut normed_vals = Vec::with_capacity(prev_pass_blocks.len());

    for b in prev_pass_blocks {
        let mut nb = vec![0.0f32; d_model];
        unit_rmsnorm(&mut nb, b, eps);
        let dot: f32 = query.iter().zip(nb.iter()).map(|(a, c)| a * c).sum();
        logits.push(dot * inv_sqrt_d);
        normed_vals.push(nb);
    }

    softmax_inplace(&mut logits);
    out.fill(0.0);
    for (w, v) in logits.iter().zip(normed_vals.iter()) {
        for i in 0..d_model {
            out[i] += *w * v[i];
        }
    }
}

/// Rank-64 loop message controller:
///   `z = W_down @ [unorm(h); unorm(m)]`                      (4608 -> 64)
///   `out[i] = (1 - tanh((W_forget @ z)[i])) * h[i] + tanh((W_gain @ z)[i]) * m[i]`
///
/// Weight shapes in GGUF (F32):
/// - `w_down`:   `(2 * d_model, rank)` = `(4608, 64)` -> 64 rows of length 4608
/// - `w_forget`: `(rank, d_model)`     = `(64, 2304)` -> 2304 rows of length 64
/// - `w_gain`:   `(rank, d_model)`     = `(64, 2304)` -> 2304 rows of length 64
pub fn apply_loop_controller(
    h: &[f32],
    m: &[f32],
    w_down: &[f32],
    w_forget: &[f32],
    w_gain: &[f32],
    rank: usize,
    eps: f32,
    out: &mut [f32],
) {
    let d = h.len();
    let mut concat = vec![0.0f32; 2 * d];
    unit_rmsnorm(&mut concat[..d], h, eps);
    unit_rmsnorm(&mut concat[d..], m, eps);

    // 1. Project [unorm(h); unorm(m)] -> z (length `rank = 64`)
    let mut z = vec![0.0f32; rank];
    for r in 0..rank {
        let row = &w_down[r * (2 * d)..(r + 1) * (2 * d)];
        let mut s = 0.0f32;
        for j in 0..(2 * d) {
            s += row[j] * concat[j];
        }
        z[r] = s;
    }

    // 2. Compute per-channel forget & gain gates and blend `h` with `m`.
    for i in 0..d {
        let f_row = &w_forget[i * rank..(i + 1) * rank];
        let g_row = &w_gain[i * rank..(i + 1) * rank];
        let mut f_dot = 0.0f32;
        let mut g_dot = 0.0f32;
        for r in 0..rank {
            f_dot += f_row[r] * z[r];
            g_dot += g_row[r] * z[r];
        }
        out[i] = (1.0 - f_dot.tanh()) * h[i] + g_dot.tanh() * m[i];
    }
}

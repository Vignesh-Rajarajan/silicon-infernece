//! Sparse Mixture-of-Experts (MoE) with biased sigmoid routing, SiTU softcaps, and per-expert scales.
//!
//! How Inkling-2-Mini's MoE works:
//! 1. **Biased Sigmoid Router**: Computes `scores = sigmoid(router_w @ x)`, selects the top-8
//!    experts using `scores + exp_probs_b` (load-balancing bias), then normalizes the *unbiased*
//!    scores of those 8 winners so they sum to 1 and multiplies by `route_scale` (`8.0`).
//! 2. **Fused Gate+Up Projection**: Each expert's `ffn_gate_up_exps` row slice has shape
//!    `(2304, 2304)` = `1152` gate rows + `1152` up rows, multiplied by optional `ffn_gate_up_exps.scale[e]`.
//! 3. **SiTU Activation** (softcapped SiLU × softcapped linear):
//!    - `gate_act = beta * tanh(gate / beta) * sigmoid(gate)` (`beta = 4.0`)
//!    - `up_act   = linear_beta * tanh(up / linear_beta)`     (`linear_beta = 25.0`)
//!    - `hidden   = gate_act * up_act`
//! 4. **Down Projection**: `(1152, 2304)` multiplied by optional `ffn_down_exps.scale[e]`,
//!    then accumulated into `out` weighted by the expert's routing weight.

use crate::gguf::GgmlType;
use crate::ops::norm::sigmoid;
use crate::quant;

pub struct MoeLayerWeights<'a> {
    pub router_w: &'a [f32],              // (d_model, n_experts)
    pub router_bias: &'a [f32],           // (n_experts,)
    pub gate_up_ty: GgmlType,
    pub gate_up_bytes: &'a [u8],          // (d_model, 2 * ffn_dim, n_experts)
    pub gate_up_scale: Option<&'a [f32]>, // (n_experts,) per-expert tensor scale
    pub down_ty: GgmlType,
    pub down_bytes: &'a [u8],             // (ffn_dim, d_model, n_experts)
    pub down_scale: Option<&'a [f32]>,    // (n_experts,) per-expert tensor scale
}

/// Selects the top-k routed experts using sigmoid scores + load-balancing bias,
/// returning `Vec<(expert_id, routing_weight)>`.
pub fn route_top_k(
    x: &[f32],
    router_w: &[f32],
    router_bias: &[f32],
    n_experts: usize,
    top_k: usize,
    route_scale: f32,
) -> Vec<(usize, f32)> {
    let d_model = x.len();
    let mut candidates: Vec<(usize, f32, f32)> = Vec::with_capacity(n_experts);

    for e in 0..n_experts {
        let w = &router_w[e * d_model..(e + 1) * d_model];
        let mut logit = 0.0f32;
        for i in 0..d_model {
            logit += w[i] * x[i];
        }
        let prob = sigmoid(logit);
        // Selection uses `prob + bias`, while weighting uses the unbiased `prob`.
        let sel_score = prob + router_bias[e];
        candidates.push((e, sel_score, prob));
    }

    // Partial sort descending by biased selection score.
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
    candidates.truncate(top_k);

    let sum_prob: f32 = candidates.iter().map(|c| c.2).sum::<f32>().max(1e-12);
    candidates
        .into_iter()
        .map(|(e, _, prob)| (e, (prob / sum_prob) * route_scale))
        .collect()
}

/// Runs the sparse MoE layer for a single token `x` (`d_model`), writing the weighted sum of
/// the `top_k` active experts into `out` (`d_model`), and returning the chosen expert IDs.
/// Per-expert intermediates in top-k order, laid out like llama.cpp's `(n, top_k)` tensors
/// (`ffn_moe_gate_up`, `ffn_moe_situ`, `ffn_moe_down`, `ffn_moe_weights_scaled`).
#[derive(Default, Debug, Clone)]
pub struct MoeDebug {
    pub gate_up: Vec<f32>,
    pub situ: Vec<f32>,
    /// Down projection output including the per-expert down `.scale`, before the routing weight.
    pub down: Vec<f32>,
    pub weights_scaled: Vec<f32>,
}

pub fn moe_forward(
    x: &[f32],
    w: &MoeLayerWeights<'_>,
    n_experts: usize,
    top_k: usize,
    ffn_dim: usize,
    route_scale: f32,
    situ_beta: f32,
    situ_linear_beta: f32,
    emulate_ggml: bool,
    out: &mut [f32],
    mut debug: Option<&mut MoeDebug>,
) -> Vec<usize> {
    let d_model = x.len();
    let routed = route_top_k(x, w.router_w, w.router_bias, n_experts, top_k, route_scale);

    let gate_up_rows = 2 * ffn_dim;
    let gate_up_row_bytes = quant::row_byte_len(w.gate_up_ty, d_model);
    let gate_up_expert_bytes = gate_up_rows * gate_up_row_bytes;

    let down_row_bytes = quant::row_byte_len(w.down_ty, ffn_dim);
    let down_expert_bytes = d_model * down_row_bytes;

    out.fill(0.0);
    let mut gate_up_buf = vec![0.0f32; gate_up_rows];
    let mut hidden_buf = vec![0.0f32; ffn_dim];
    let mut down_buf = vec![0.0f32; d_model];

    let mut chosen_ids = Vec::with_capacity(top_k);

    for (exp_id, weight) in routed {
        chosen_ids.push(exp_id);

        // 1. Fused gate+up matvec for expert `exp_id`
        // Note: The GGUF stores unscaled block deltas (e.g. Q2_0 `d ~ 370`) alongside per-expert
        // `ffn_*_exps.scale` (~5e-5 to 1e-4). llama.cpp folds `.scale` in at load time; since we
        // read the mmap zero-copy without mutating weights, we multiply by `.scale[exp_id]` here!
        let gu_slice =
            &w.gate_up_bytes[exp_id * gate_up_expert_bytes..(exp_id + 1) * gate_up_expert_bytes];
        quant::matvec_with_emu(
            w.gate_up_ty,
            gu_slice,
            d_model,
            gate_up_rows,
            x,
            &mut gate_up_buf,
            emulate_ggml,
        );
        if let Some(scales) = w.gate_up_scale {
            let s = scales[exp_id];
            for v in gate_up_buf.iter_mut() {
                *v *= s;
            }
        }

        // 2. SiTU activation: softcapped gate * sigmoid(gate) * softcapped up.
        // Verified against llama.cpp: `[0..ffn_dim]` is gate and `[ffn_dim..2*ffn_dim]` is up.
        // Bit-exact with ggml: `SCALE` multiplies by the reciprocal (not divide), in graph order.
        // An ulp here flips Q8_0 activation rounding in `down` and seeds ~1e-4 drift per layer.
        let inv_beta = 1.0 / situ_beta;
        let inv_lin_beta = 1.0 / situ_linear_beta;
        for i in 0..ffn_dim {
            let g = gate_up_buf[i];
            let u = gate_up_buf[ffn_dim + i];
            let g_act = (situ_beta * (g * inv_beta).tanh()) * sigmoid(g);
            let u_act = situ_linear_beta * (u * inv_lin_beta).tanh();
            hidden_buf[i] = g_act * u_act;
        }

        // 3. Down projection matvec for expert `exp_id`
        let dn_slice =
            &w.down_bytes[exp_id * down_expert_bytes..(exp_id + 1) * down_expert_bytes];
        quant::matvec_with_emu(
            w.down_ty,
            dn_slice,
            ffn_dim,
            d_model,
            &hidden_buf,
            &mut down_buf,
            emulate_ggml,
        );

        // Multiply by per-expert down scale * routing weight and accumulate into `out`.
        let dn_scale = w.down_scale.map(|s| s[exp_id]).unwrap_or(1.0);
        let total_scale = weight * dn_scale;
        if let Some(dbg) = debug.as_deref_mut() {
            dbg.gate_up.extend_from_slice(&gate_up_buf);
            dbg.situ.extend_from_slice(&hidden_buf);
            dbg.down.extend(down_buf.iter().map(|v| v * dn_scale));
            dbg.weights_scaled.push(weight);
        }
        for i in 0..d_model {
            out[i] += down_buf[i] * total_scale;
        }
    }

    chosen_ids
}

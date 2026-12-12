//! Complete CPU reference forward pass for Inkling-2-Mini (`inkling2_loop`).
//!
//! Execution flow for one token:
//! 1. `token_embd[token_id]` -> `rmsnorm(token_embd_norm)` -> initialize `AttnResBank`.
//! 2. Walk the 48-visit looped schedule (`0..6`, `6..18 x 3`, `18..24`):
//!    a. Depth residual mix (`attn_res_query`) -> 1 input `h` (local) or 3 inputs `h_q/h_k/h_v` (global).
//!    b. On loop passes 1 & 2 (`pass > 0`), mix cross-pass messages (`loop_msg_query`) and apply
//!       rank-64 Q/K/V loop controllers (`loop_{q,k,v}_ctrl_*`).
//!    c. Pre-attention RMSNorm (`attn_norm` on local, or separate `attn_{q,k,v}_inp_norm` on global).
//!    d. Project Q, K, V, R (rel), Gate, Sink -> run causal 4-tap `k_sconv` & `v_sconv` (static on
//!       local layers, dynamic `static + weight_proj` on global layers).
//!    e. L2-clip Q/K/R, weightless RMSNorm V, log-position scale on global layers -> append K,V to
//!       this visit's KV cache -> attend with relative bias + sink + sigmoid output gate -> `attn_output`.
//!    f. Causal `attn_post_conv` -> add to `AttnResBank`.
//!    g. Depth residual mix (`ffn_res_query`) -> (if `pass > 0`, apply `loop_ffn_ctrl_*`) -> `ffn_norm`
//!       -> sparse top-8 MoE with SiTU softcaps & per-expert scales -> `ffn_post_conv` -> add to `AttnResBank`.
//!    h. Every 6 visits (`attn_res_block_size`), freeze the partial block in `AttnResBank`.
//! 3. Final depth residual mix (`output_res_query`) -> `output_norm` -> `output.weight` unembedding
//!    -> `final_logit_softcapping` (`30.0 * tanh(logit / 30.0)`).

use std::io;

use crate::config::Inkling2Config;
use crate::gguf::{GgmlType, GgufFile};
use crate::mmap::MmapFile;
use crate::model::kv_cache::ModelState;
use crate::model::loop_ctrl::{apply_loop_controller, mix_cross_pass_message, AttnResBank};
use crate::ops::attention::{attend_single_token, prepare_qkvr, AttentionParams};
use crate::ops::moe::{moe_forward, MoeDebug, MoeLayerWeights};
use crate::ops::norm::rmsnorm;
use crate::quant;

/// Runtime execution options for `Inkling2Model::forward_token`.
#[derive(Debug, Clone, Copy, Default)]
pub struct ForwardOpts {
    /// When true (or `INKLING_Q8_EMU=1`), emulates `llama.cpp` CPU's activation quantization
    /// (`Q8_K` / `Q8_0` / `BF16` per weight type's `vec_dot_type`) and `f16` KV cache rounding.
    pub emulate_ggml: bool,
}

impl ForwardOpts {
    pub fn from_env() -> Self {
        let emulate_ggml = std::env::var("INKLING_Q8_EMU")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        Self { emulate_ggml }
    }
}

/// Lightweight reference to a quantized weight matrix inside the zero-copy `MmapFile`.
struct QuantWeight<'a> {
    ty: GgmlType,
    bytes: &'a [u8],
}

/// F32 weight vector/matrix decoded once at startup (small tensors: norms, convs, routers, loop ctrls).
fn load_f32_vec(gguf: &GgufFile, mmap: &MmapFile, name: &str) -> io::Result<Vec<f32>> {
    let (bytes, info) = mmap.tensor_by_name(gguf, name)?;
    let n = info.num_elements() as usize;
    let mut out = vec![0.0f32; n];
    quant::dequantize_row(info.ggml_type, bytes, &mut out);
    Ok(out)
}

fn load_opt_f32_vec(gguf: &GgufFile, mmap: &MmapFile, name: &str) -> io::Result<Option<Vec<f32>>> {
    if gguf.tensor(name).is_none() {
        return Ok(None);
    }
    Ok(Some(load_f32_vec(gguf, mmap, name)?))
}

fn load_qweight<'a>(gguf: &GgufFile, mmap: &'a MmapFile, name: &str) -> io::Result<QuantWeight<'a>> {
    let (bytes, info) = mmap.tensor_by_name(gguf, name)?;
    Ok(QuantWeight {
        ty: info.ggml_type,
        bytes,
    })
}

struct LoopControllers {
    msg_query: Vec<f32>, // (d_model, 4) -> [k, v, q, ffn]
    q_down: Vec<f32>,
    q_forget: Vec<f32>,
    q_gain: Vec<f32>,
    k_down: Vec<f32>,
    k_forget: Vec<f32>,
    k_gain: Vec<f32>,
    v_down: Vec<f32>,
    v_forget: Vec<f32>,
    v_gain: Vec<f32>,
    ffn_down: Vec<f32>,
    ffn_forget: Vec<f32>,
    ffn_gain: Vec<f32>,
}

struct LayerWeights<'a> {
    is_local: bool,

    // Depth residual queries & pre-attention norms
    attn_res_query: Option<Vec<f32>>, // None on layer 0; (d_model,) on local; (d_model, 3) on global
    attn_norm: Option<Vec<f32>>,      // Local layers
    attn_q_inp_norm: Option<Vec<f32>>,// Global layers
    attn_k_inp_norm: Option<Vec<f32>>,// Global layers
    attn_v_inp_norm: Option<Vec<f32>>,// Global layers

    // Attention projections (kept quantized in mmap!)
    attn_q: QuantWeight<'a>,
    attn_k: QuantWeight<'a>,
    attn_v: QuantWeight<'a>,
    attn_rel: QuantWeight<'a>,
    attn_gate: QuantWeight<'a>,
    attn_sink: QuantWeight<'a>,
    attn_output: QuantWeight<'a>,

    // Attention convs, clips & relative bias table (small F32/BF16)
    attn_k_conv: Vec<f32>,
    attn_v_conv: Vec<f32>,
    attn_k_conv_proj: Option<QuantWeight<'a>>, // Global layers only
    attn_v_conv_proj: Option<QuantWeight<'a>>, // Global layers only
    attn_q_clip: Vec<f32>,
    attn_rel_clip: Vec<f32>,
    attn_rel_bias: Vec<f32>,
    attn_post_conv: Vec<f32>,

    // MoE FFN
    ffn_res_query: Vec<f32>,
    ffn_norm: Vec<f32>,
    ffn_gate_inp: Vec<f32>,
    exp_probs_b: Vec<f32>,
    ffn_gate_up_exps: QuantWeight<'a>,
    ffn_gate_up_scale: Option<Vec<f32>>,
    ffn_down_exps: QuantWeight<'a>,
    ffn_down_scale: Option<Vec<f32>>,
    ffn_post_conv: Vec<f32>,

    // Present only on looped core layers 6..17
    loop_ctrl: Option<LoopControllers>,
}

pub struct Inkling2Model<'a> {
    pub cfg: Inkling2Config,
    token_embd: QuantWeight<'a>,
    token_embd_norm: Vec<f32>,
    layers: Vec<LayerWeights<'a>>,
    output_res_query: Vec<f32>,
    output_norm: Vec<f32>,
    output_weight: QuantWeight<'a>,
}

impl<'a> Inkling2Model<'a> {
    /// Binds all 24 physical layers directly to zero-copy slices inside `mmap`.
    /// Small F32 tensors (~140 MB total) are decoded once; all 7.0+ GiB of quantized weights
    /// remain untouched in the memory-mapped GGUF file.
    pub fn load(cfg: Inkling2Config, gguf: &GgufFile, mmap: &'a MmapFile) -> io::Result<Self> {
        let token_embd = load_qweight(gguf, mmap, "token_embd.weight")?;
        let token_embd_norm = load_f32_vec(gguf, mmap, "token_embd_norm.weight")?;
        let output_res_query = load_f32_vec(gguf, mmap, "output_res_query.weight")?;
        let output_norm = load_f32_vec(gguf, mmap, "output_norm.weight")?;
        let output_weight = load_qweight(gguf, mmap, "output.weight")?;

        let mut layers = Vec::with_capacity(cfg.block_count);
        for l in 0..cfg.block_count {
            let is_local = cfg.sliding_window_pattern[l];
            let p = format!("blk.{l}");

            let loop_ctrl = if l >= cfg.loop_start && l < cfg.loop_end {
                Some(LoopControllers {
                    msg_query: load_f32_vec(gguf, mmap, &format!("{p}.loop_msg_query.weight"))?,
                    q_down: load_f32_vec(gguf, mmap, &format!("{p}.loop_q_ctrl_down.weight"))?,
                    q_forget: load_f32_vec(gguf, mmap, &format!("{p}.loop_q_ctrl_forget.weight"))?,
                    q_gain: load_f32_vec(gguf, mmap, &format!("{p}.loop_q_ctrl_gain.weight"))?,
                    k_down: load_f32_vec(gguf, mmap, &format!("{p}.loop_k_ctrl_down.weight"))?,
                    k_forget: load_f32_vec(gguf, mmap, &format!("{p}.loop_k_ctrl_forget.weight"))?,
                    k_gain: load_f32_vec(gguf, mmap, &format!("{p}.loop_k_ctrl_gain.weight"))?,
                    v_down: load_f32_vec(gguf, mmap, &format!("{p}.loop_v_ctrl_down.weight"))?,
                    v_forget: load_f32_vec(gguf, mmap, &format!("{p}.loop_v_ctrl_forget.weight"))?,
                    v_gain: load_f32_vec(gguf, mmap, &format!("{p}.loop_v_ctrl_gain.weight"))?,
                    ffn_down: load_f32_vec(gguf, mmap, &format!("{p}.loop_ffn_ctrl_down.weight"))?,
                    ffn_forget: load_f32_vec(gguf, mmap, &format!("{p}.loop_ffn_ctrl_forget.weight"))?,
                    ffn_gain: load_f32_vec(gguf, mmap, &format!("{p}.loop_ffn_ctrl_gain.weight"))?,
                })
            } else {
                None
            };

            let attn_k_conv_proj = if !is_local {
                Some(load_qweight(gguf, mmap, &format!("{p}.attn_k_conv_proj.weight"))?)
            } else {
                None
            };
            let attn_v_conv_proj = if !is_local {
                Some(load_qweight(gguf, mmap, &format!("{p}.attn_v_conv_proj.weight"))?)
            } else {
                None
            };

            layers.push(LayerWeights {
                is_local,
                attn_res_query: load_opt_f32_vec(gguf, mmap, &format!("{p}.attn_res_query.weight"))?,
                attn_norm: load_opt_f32_vec(gguf, mmap, &format!("{p}.attn_norm.weight"))?,
                attn_q_inp_norm: load_opt_f32_vec(gguf, mmap, &format!("{p}.attn_q_inp_norm.weight"))?,
                attn_k_inp_norm: load_opt_f32_vec(gguf, mmap, &format!("{p}.attn_k_inp_norm.weight"))?,
                attn_v_inp_norm: load_opt_f32_vec(gguf, mmap, &format!("{p}.attn_v_inp_norm.weight"))?,
                attn_q: load_qweight(gguf, mmap, &format!("{p}.attn_q.weight"))?,
                attn_k: load_qweight(gguf, mmap, &format!("{p}.attn_k.weight"))?,
                attn_v: load_qweight(gguf, mmap, &format!("{p}.attn_v.weight"))?,
                attn_rel: load_qweight(gguf, mmap, &format!("{p}.attn_rel.weight"))?,
                attn_gate: load_qweight(gguf, mmap, &format!("{p}.attn_gate.weight"))?,
                attn_sink: load_qweight(gguf, mmap, &format!("{p}.attn_sink_proj.weight"))?,
                attn_output: load_qweight(gguf, mmap, &format!("{p}.attn_output.weight"))?,
                attn_k_conv: load_f32_vec(gguf, mmap, &format!("{p}.attn_k_conv.weight"))?,
                attn_v_conv: load_f32_vec(gguf, mmap, &format!("{p}.attn_v_conv.weight"))?,
                attn_k_conv_proj,
                attn_v_conv_proj,
                attn_q_clip: load_f32_vec(gguf, mmap, &format!("{p}.attn_q_clip.weight"))?,
                attn_rel_clip: load_f32_vec(gguf, mmap, &format!("{p}.attn_rel_clip.weight"))?,
                attn_rel_bias: load_f32_vec(gguf, mmap, &format!("{p}.attn_rel_bias.weight"))?,
                attn_post_conv: load_f32_vec(gguf, mmap, &format!("{p}.attn_post_conv.weight"))?,
                ffn_res_query: load_f32_vec(gguf, mmap, &format!("{p}.ffn_res_query.weight"))?,
                ffn_norm: load_f32_vec(gguf, mmap, &format!("{p}.ffn_norm.weight"))?,
                ffn_gate_inp: load_f32_vec(gguf, mmap, &format!("{p}.ffn_gate_inp.weight"))?,
                exp_probs_b: load_f32_vec(gguf, mmap, &format!("{p}.exp_probs_b.bias"))?,
                ffn_gate_up_exps: load_qweight(gguf, mmap, &format!("{p}.ffn_gate_up_exps.weight"))?,
                ffn_gate_up_scale: load_opt_f32_vec(gguf, mmap, &format!("{p}.ffn_gate_up_exps.scale"))?,
                ffn_down_exps: load_qweight(gguf, mmap, &format!("{p}.ffn_down_exps.weight"))?,
                ffn_down_scale: load_opt_f32_vec(gguf, mmap, &format!("{p}.ffn_down_exps.scale"))?,
                ffn_post_conv: load_f32_vec(gguf, mmap, &format!("{p}.ffn_post_conv.weight"))?,
                loop_ctrl,
            });
        }

        Ok(Self {
            cfg,
            token_embd,
            token_embd_norm,
            layers,
            output_res_query,
            output_norm,
            output_weight,
        })
    }

    /// Runs one token through all 48 layer visits and returns the full vocabulary logits
    /// (`vocab_size_unpadded = 200,058`) after final logit softcapping (`30.0`).
    ///
    /// Set `compute_logits = false` during prompt prefill on non-final tokens to skip the
    /// expensive `(2304 -> 200058)` unembedding projection!
    pub fn forward_token(
        &self,
        token_id: u32,
        state: &mut ModelState,
        compute_logits: bool,
        opts: ForwardOpts,
        mut tracer: Option<&mut dyn FnMut(&str, usize, &[f32])>,
    ) -> Vec<f32> {
        let d = self.cfg.embedding_length;
        let n_heads = self.cfg.head_count[0];
        let n_kv = self.cfg.head_count_kv[0];
        let head_dim = self.cfg.head_dim;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv * head_dim;
        let rel_dim = n_heads * self.cfg.relative_length;

        // 1. Embedding lookup + token_embd_norm
        let mut embd_raw = vec![0.0f32; d];
        let mut embd_normed = vec![0.0f32; d];
        quant::read_row_f32(
            self.token_embd.ty,
            self.token_embd.bytes,
            d,
            token_id as usize,
            &mut embd_raw,
        );
        rmsnorm(&mut embd_normed, &embd_raw, &self.token_embd_norm, self.cfg.rms_norm_eps);

        let mut bank = AttnResBank::new(embd_normed, self.cfg.rms_norm_eps);
        let schedule = self.cfg.execution_schedule();

        // Snapshot of the prelude bank (after layer 5) so loop passes 1 & 2 reset their
        // AttnResBank back to `[embd, l_out_5]` and read `[l_out_11_prev, l_out_17_prev]`
        // via `loop_msg_query` (verified directly against llama.cpp's execution graph).
        let mut prelude_bank: Option<AttnResBank> = None;
        let mut prev_pass_blocks: Vec<Vec<f32>> = Vec::new();
        let mut cur_pass_block0: Option<Vec<f32>> = None;

        // Reusable scratch buffers (zero heap churn inside the 48-visit loop).
        let mut h_q = vec![0.0f32; d];
        let mut h_k = vec![0.0f32; d];
        let mut h_v = vec![0.0f32; d];
        let mut x_q = vec![0.0f32; d];
        let mut x_k = vec![0.0f32; d];
        let mut x_v = vec![0.0f32; d];
        let mut msg_buf = vec![0.0f32; d];
        let mut ctrl_buf = vec![0.0f32; d];

        let mut q = vec![0.0f32; q_dim];
        let mut k_raw = vec![0.0f32; kv_dim];
        let mut v_raw = vec![0.0f32; kv_dim];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        let mut r = vec![0.0f32; rel_dim];
        let mut gate = vec![0.0f32; q_dim];
        let mut sink = vec![0.0f32; n_heads];
        let mut attn_out_heads = vec![0.0f32; q_dim];
        let mut attn_proj = vec![0.0f32; d];
        let mut attn_conv_out = vec![0.0f32; d];

        let mut h_ffn = vec![0.0f32; d];
        let mut x_ffn = vec![0.0f32; d];
        let mut moe_out = vec![0.0f32; d];
        let mut ffn_conv_out = vec![0.0f32; d];
        let mut dyn_k = vec![0.0f32; n_kv * self.cfg.shortconv_l_cache];
        let mut dyn_v = vec![0.0f32; n_kv * self.cfg.shortconv_l_cache];

        for (visit_idx, &(phys_l, pass_idx)) in schedule.iter().enumerate() {
            // At the start of loop passes 1 & 2 (re-entering layer 6):
            // 1. Freeze the previous pass's 2 core block summaries `[l_out_11, l_out_17]` for `loop_msg_query`.
            // 2. Reset `bank` back to `prelude_bank` (`blocks = [embd]`, `partial = l_out_5`).
            if phys_l == self.cfg.loop_start && pass_idx > 0 {
                let b0 = cur_pass_block0.take().expect("block 0 from prev loop pass");
                let b1 = bank.partial.clone().expect("block 1 from prev loop pass");
                prev_pass_blocks = vec![b0, b1];
                bank = prelude_bank.as_ref().expect("prelude bank saved after layer 5").clone();
            }

            let layer = &self.layers[phys_l];
            let vstate = &mut state.visits[visit_idx];

            // --- A. Depth residual mix for Attention ---
            // Note: Global layers pack `attn_res_query` (d_model, 3) in `[Q, K, V]` order
            // (verified against llama.cpp's pre-weight `norm-{il}` K/V/Q tensors).
            if phys_l == 0 {
                h_k.copy_from_slice(&bank.blocks[0]);
                h_v.copy_from_slice(&bank.blocks[0]);
                h_q.copy_from_slice(&bank.blocks[0]);
            } else if layer.is_local {
                let rq = layer.attn_res_query.as_ref().unwrap();
                bank.mix(rq, &mut h_q);
                h_k.copy_from_slice(&h_q);
                h_v.copy_from_slice(&h_q);
            } else {
                let rq = layer.attn_res_query.as_ref().unwrap();
                bank.mix(&rq[0..d], &mut h_q);
                bank.mix(&rq[d..2 * d], &mut h_k);
                bank.mix(&rq[2 * d..3 * d], &mut h_v);
            }

            // --- B. Loop message controllers on core passes 1 & 2 ---
            // Note: `loop_msg_query` (d_model, 4) is packed in `[Q, K, V, FFN]` order (verified vs llama.cpp).
            if pass_idx > 0 {
                if let Some(lc) = &layer.loop_ctrl {
                    if !prev_pass_blocks.is_empty() {
                        // Slot 0: K controller
                        mix_cross_pass_message(&lc.msg_query[d..2 * d], &prev_pass_blocks, self.cfg.rms_norm_eps, &mut msg_buf);
                        apply_loop_controller(&h_k, &msg_buf, &lc.k_down, &lc.k_forget, &lc.k_gain, self.cfg.loop_gate_rank, self.cfg.rms_norm_eps, &mut ctrl_buf);
                        h_k.copy_from_slice(&ctrl_buf);

                        // Slot 1: V controller
                        mix_cross_pass_message(&lc.msg_query[2 * d..3 * d], &prev_pass_blocks, self.cfg.rms_norm_eps, &mut msg_buf);
                        apply_loop_controller(&h_v, &msg_buf, &lc.v_down, &lc.v_forget, &lc.v_gain, self.cfg.loop_gate_rank, self.cfg.rms_norm_eps, &mut ctrl_buf);
                        h_v.copy_from_slice(&ctrl_buf);

                        // Slot 2: Q controller
                        mix_cross_pass_message(&lc.msg_query[0..d], &prev_pass_blocks, self.cfg.rms_norm_eps, &mut msg_buf);
                        apply_loop_controller(&h_q, &msg_buf, &lc.q_down, &lc.q_forget, &lc.q_gain, self.cfg.loop_gate_rank, self.cfg.rms_norm_eps, &mut ctrl_buf);
                        h_q.copy_from_slice(&ctrl_buf);
                    }
                }
            }

            // --- C. Pre-attention RMSNorm ---
            if layer.is_local {
                let wn = layer.attn_norm.as_ref().unwrap();
                rmsnorm(&mut x_q, &h_q, wn, self.cfg.rms_norm_eps);
                if pass_idx == 0 {
                    x_k.copy_from_slice(&x_q);
                    x_v.copy_from_slice(&x_q);
                } else {
                    rmsnorm(&mut x_k, &h_k, wn, self.cfg.rms_norm_eps);
                    rmsnorm(&mut x_v, &h_v, wn, self.cfg.rms_norm_eps);
                }
            } else {
                rmsnorm(&mut x_q, &h_q, layer.attn_q_inp_norm.as_ref().unwrap(), self.cfg.rms_norm_eps);
                rmsnorm(&mut x_k, &h_k, layer.attn_k_inp_norm.as_ref().unwrap(), self.cfg.rms_norm_eps);
                rmsnorm(&mut x_v, &h_v, layer.attn_v_inp_norm.as_ref().unwrap(), self.cfg.rms_norm_eps);
            }

            if let Some(ref mut cb) = tracer {
                if visit_idx == 0 {
                    cb("embd_normed", 0, &bank.blocks[0]);
                }
                if !layer.is_local {
                    // Pre-weight RMS-normed inputs; llama.cpp names these `norm-{il}` (K),
                    // `norm-{il}__1` (V), `norm-{il}__2` (Q) on global layers.
                    let eps = self.cfg.rms_norm_eps;
                    let unit = |h: &[f32]| -> Vec<f32> {
                        let ms = h.iter().map(|v| v * v).sum::<f32>() / h.len() as f32;
                        let inv = 1.0 / (ms + eps).sqrt();
                        h.iter().map(|v| v * inv).collect()
                    };
                    cb("k_inp_unit", visit_idx, &unit(&h_k));
                    cb("v_inp_unit", visit_idx, &unit(&h_v));
                    cb("q_inp_unit", visit_idx, &unit(&h_q));
                }
                cb("x_k", visit_idx, &x_k);
                cb("x_v", visit_idx, &x_v);
                cb("attn_norm", visit_idx, &x_q);
            }

            // --- D. Q, K, V, Rel, Gate, Sink projections ---
            let emu = opts.emulate_ggml;
            quant::matvec_with_emu(layer.attn_q.ty, layer.attn_q.bytes, d, q_dim, &x_q, &mut q, emu);
            quant::matvec_with_emu(layer.attn_k.ty, layer.attn_k.bytes, d, kv_dim, &x_k, &mut k_raw, emu);
            quant::matvec_with_emu(layer.attn_v.ty, layer.attn_v.bytes, d, kv_dim, &x_v, &mut v_raw, emu);
            quant::matvec_with_emu(layer.attn_rel.ty, layer.attn_rel.bytes, d, rel_dim, &x_q, &mut r, emu);
            quant::matvec_with_emu(layer.attn_gate.ty, layer.attn_gate.bytes, d, q_dim, &x_q, &mut gate, emu);
            quant::matvec_with_emu(layer.attn_sink.ty, layer.attn_sink.bytes, d, n_heads, &x_q, &mut sink, emu);
            if let Some(ref mut cb) = tracer {
                cb("k_raw", visit_idx, &k_raw);
                cb("v_raw", visit_idx, &v_raw);
                cb("sink", visit_idx, &sink);
            }

            // Causal 4-tap short convolutions on K and V
            if layer.is_local {
                vstate.k_sconv.step_static(&k_raw, &layer.attn_k_conv, &mut k);
                vstate.v_sconv.step_static(&v_raw, &layer.attn_v_conv, &mut v);
            } else {
                let kp = layer.attn_k_conv_proj.as_ref().unwrap();
                let vp = layer.attn_v_conv_proj.as_ref().unwrap();
                quant::matvec_with_emu(kp.ty, kp.bytes, d, dyn_k.len(), &x_k, &mut dyn_k, emu);
                quant::matvec_with_emu(vp.ty, vp.bytes, d, dyn_v.len(), &x_v, &mut dyn_v, emu);
                if let Some(ref mut cb) = tracer {
                    cb("dyn_k", visit_idx, &dyn_k);
                    cb("dyn_v", visit_idx, &dyn_v);
                }
                vstate.k_sconv.step_dynamic(&k_raw, &layer.attn_k_conv, &dyn_k, n_kv, head_dim, &mut k);
                vstate.v_sconv.step_dynamic(&v_raw, &layer.attn_v_conv, &dyn_v, n_kv, head_dim, &mut v);
            }
            if let Some(ref mut cb) = tracer {
                cb("k_sconv", visit_idx, &k);
                cb("v_sconv", visit_idx, &v);
            }

            // --- E. L2 clip Q/K/R, unit-norm V, append KV cache, and attend ---
            let attn_params = AttentionParams {
                n_heads,
                n_kv_heads: n_kv,
                head_dim,
                d_rel: self.cfg.relative_length,
                rel_extent: self.cfg.relative_extent,
                is_local: layer.is_local,
                sliding_window: self.cfg.sliding_window,
                qk_clip: self.cfg.qk_clip,
                rel_clip: self.cfg.relative_clip,
                rms_norm_eps: self.cfg.rms_norm_eps,
                log_scale_floor: self.cfg.log_scale_floor,
                log_scale_alpha: self.cfg.log_scale_alpha,
                pos: state.pos,
                q_clip_scale: &layer.attn_q_clip,
                rel_clip_scale: &layer.attn_rel_clip,
                rel_bias_table: &layer.attn_rel_bias,
                sink_logits: &sink,
            };

            prepare_qkvr(&mut q, &mut k, &mut v, &mut r, &attn_params);
            if let Some(ref mut cb) = tracer {
                cb("Qcur", visit_idx, &q);
                cb("Kcur", visit_idx, &k);
                cb("Vcur", visit_idx, &v);
                cb("Rcur", visit_idx, &r);
            }

            // KV f16 emulation: round K and V through IEEE f16 before storing, matching llama.cpp's default KV cache.
            if emu {
                for val in k.iter_mut() {
                    *val = quant::fp4::f16_to_f32(quant::fp4::f32_to_f16(*val));
                }
                for val in v.iter_mut() {
                    *val = quant::fp4::f16_to_f32(quant::fp4::f32_to_f16(*val));
                }
            }
            vstate.append_kv(&k, &v);

            attend_single_token(
                &q,
                &r,
                &vstate.k_cache,
                &vstate.v_cache,
                vstate.seq_len,
                &attn_params,
                &mut attn_out_heads,
            );
            if let Some(ref mut cb) = tracer {
                cb("attn_out_heads", visit_idx, &attn_out_heads);
            }
            // Sigmoid output gate, applied after tracing so `attn_out_heads` matches llama.cpp's
            // pre-gate `kqv_out-{il}`.
            for (o, g) in attn_out_heads.iter_mut().zip(gate.iter()) {
                *o *= 1.0 / (1.0 + (-*g).exp());
            }

            quant::matvec_with_emu(
                layer.attn_output.ty,
                layer.attn_output.bytes,
                q_dim,
                d,
                &attn_out_heads,
                &mut attn_proj,
                emu,
            );
            if let Some(ref mut cb) = tracer {
                cb("attn_proj", visit_idx, &attn_proj);
            }

            // --- F. Post-attention short conv -> block boundary check -> update depth residual bank ---
            // At physical block boundaries (layers 6, 12, 18), `attn_res_query` above attended over
            // the previous block's final partial sum; now we freeze that partial sum into `bank.blocks`
            // and start a fresh partial accumulator with `attn_conv_out`.
            if phys_l > 0 && phys_l % self.cfg.attn_res_block_size == 0 {
                if phys_l == self.cfg.loop_start + self.cfg.attn_res_block_size {
                    // Layer 12 boundary: record the first core block (`l_out_11`) for next loop pass.
                    cur_pass_block0 = bank.partial.clone();
                }
                bank.finish_block();
            }
            vstate.attn_post_conv.step_static(&attn_proj, &layer.attn_post_conv, &mut attn_conv_out);
            bank.add_update(&attn_conv_out);
            if let Some(ref mut cb) = tracer {
                // `llama.cpp` names the post-`attn_post_conv` residual delta `attn_out-{il}`.
                cb("attn_out", visit_idx, &attn_conv_out);
            }

            // --- G. Depth residual mix + loop controller + sparse MoE ---
            bank.mix(&layer.ffn_res_query, &mut h_ffn);
            if pass_idx > 0 {
                if let Some(lc) = &layer.loop_ctrl {
                    if !prev_pass_blocks.is_empty() {
                        // Slot 3: FFN controller
                        mix_cross_pass_message(&lc.msg_query[3 * d..4 * d], &prev_pass_blocks, self.cfg.rms_norm_eps, &mut msg_buf);
                        apply_loop_controller(&h_ffn, &msg_buf, &lc.ffn_down, &lc.ffn_forget, &lc.ffn_gain, self.cfg.loop_gate_rank, self.cfg.rms_norm_eps, &mut ctrl_buf);
                        h_ffn.copy_from_slice(&ctrl_buf);
                    }
                }
            }

            rmsnorm(&mut x_ffn, &h_ffn, &layer.ffn_norm, self.cfg.rms_norm_eps);
            if let Some(ref mut cb) = tracer {
                cb("ffn_norm", visit_idx, &x_ffn);
                // Pre-weight RMS-normed FFN input; llama.cpp: `norm-{il}__1` (local) / `norm-{il}__3` (global).
                let ms = h_ffn.iter().map(|v| v * v).sum::<f32>() / d as f32;
                let inv = 1.0 / (ms + self.cfg.rms_norm_eps).sqrt();
                let unit: Vec<f32> = h_ffn.iter().map(|v| v * inv).collect();
                cb(if layer.is_local { "ffn_inp_unit_local" } else { "ffn_inp_unit_global" }, visit_idx, &unit);
            }

            let moe_w = MoeLayerWeights {
                router_w: &layer.ffn_gate_inp,
                router_bias: &layer.exp_probs_b,
                gate_up_ty: layer.ffn_gate_up_exps.ty,
                gate_up_bytes: layer.ffn_gate_up_exps.bytes,
                gate_up_scale: layer.ffn_gate_up_scale.as_deref(),
                down_ty: layer.ffn_down_exps.ty,
                down_bytes: layer.ffn_down_exps.bytes,
                down_scale: layer.ffn_down_scale.as_deref(),
            };
            if let Some(ref mut cb) = tracer {
                // Router logits and biased selection scores (llama.cpp: `ffn_moe_logits`, `ffn_moe_probs_biased`).
                let n_exp = self.cfg.expert_count;
                let mut logits = vec![0.0f32; n_exp];
                let mut sel = vec![0.0f32; n_exp];
                for e in 0..n_exp {
                    let w = &layer.ffn_gate_inp[e * d..(e + 1) * d];
                    logits[e] = w.iter().zip(x_ffn.iter()).map(|(a, b)| a * b).sum();
                    sel[e] = 1.0 / (1.0 + (-logits[e]).exp()) + layer.exp_probs_b[e];
                }
                cb("ffn_moe_logits", visit_idx, &logits);
                cb("ffn_moe_probs_biased", visit_idx, &sel);
            }
            let mut moe_dbg = MoeDebug::default();
            let chosen = moe_forward(
                &x_ffn,
                &moe_w,
                self.cfg.expert_count,
                self.cfg.expert_used_count,
                self.cfg.expert_ffn_length,
                self.cfg.expert_weights_scale,
                self.cfg.situ_beta,
                self.cfg.situ_linear_beta,
                emu,
                &mut moe_out,
                if tracer.is_some() { Some(&mut moe_dbg) } else { None },
            );
            if let Some(ref mut cb) = tracer {
                let ids: Vec<f32> = chosen.iter().map(|&e| e as f32).collect();
                cb("ffn_moe_topk", visit_idx, &ids);
                cb("ffn_moe_gate_up", visit_idx, &moe_dbg.gate_up);
                cb("ffn_moe_situ", visit_idx, &moe_dbg.situ);
                cb("ffn_moe_down", visit_idx, &moe_dbg.down);
                cb("ffn_moe_weights_scaled", visit_idx, &moe_dbg.weights_scaled);
                cb("ffn_moe_out", visit_idx, &moe_out);
            }

            vstate.ffn_post_conv.step_static(&moe_out, &layer.ffn_post_conv, &mut ffn_conv_out);
            bank.add_update(&ffn_conv_out);
            if let Some(ref mut cb) = tracer {
                cb("ffn_out", visit_idx, &ffn_conv_out);
                cb("l_out", visit_idx, bank.partial.as_ref().unwrap());
            }

            // Save the prelude bank right after layer 5 finishes so passes 1 & 2 can restore it.
            if phys_l == self.cfg.loop_start - 1 {
                prelude_bank = Some(bank.clone());
            }
        }

        state.pos += 1;

        if !compute_logits {
            return Vec::new();
        }

        // 3. Final depth residual mix -> output_norm -> unembedding -> final_logit_softcapping (30.0)
        let mut h_final = vec![0.0f32; d];
        let mut x_final = vec![0.0f32; d];
        bank.mix(&self.output_res_query, &mut h_final);
        rmsnorm(&mut x_final, &h_final, &self.output_norm, self.cfg.rms_norm_eps);

        let vocab = self.cfg.vocab_size_unpadded;
        let mut logits = vec![0.0f32; vocab];
        quant::matvec_with_emu(
            self.output_weight.ty,
            self.output_weight.bytes,
            d,
            vocab,
            &x_final,
            &mut logits,
            opts.emulate_ggml,
        );

        let cap = self.cfg.final_logit_softcapping;
        if cap > 0.0 {
            for v in logits.iter_mut() {
                *v = cap * (*v / cap).tanh();
            }
        }

        logits
    }
}

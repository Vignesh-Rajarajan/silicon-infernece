//! Standard Decoder-Only Transformer architecture (`llama`, `qwen2`, `qwen3`, `mistral`, `mistral3`, `smollm`, `phi3`).
//!
//! Supports:
//! - Grouped-Query Attention (GQA) with optional sliding window
//! - Both RoPE conventions: interleaved NORM (`llama` / `mistral` / `mistral3` / `smollm`) and half-split NEOX
//!   (`qwen2` / `qwen3` / `phi3`), plus optional `rope_freqs.weight` scaling factors and partial `rope_dim`
//! - YaRN RoPE scaling (`rope.scaling.type = yarn`) and Mistral3 attention temperature scaling
//! - Bidirectional (non-causal) attention when `{arch}.attention.causal = false`
//! - Optional Q/K/V biases (`blk.{l}.attn_{q,k,v}.bias` — Qwen 2 / 2.5)
//! - Optional per-head Q/K RMSNorm (`blk.{l}.attn_{q,k}_norm.weight` — Qwen 3)
//! - SwiGLU feed-forward network (`ffn_gate`, `ffn_up`, `ffn_down`)
//! - Optional tied embeddings (falls back to `token_embd.weight` when `output.weight` is absent)
//! - NVIDIA Nemotron decision metadata (`{arch}.decision.*`) for single-pass `--decide` scoring

use std::io;

use crate::gguf::{GgmlType, GgufFile, MetadataValue};
use crate::mmap::MmapFile;
use crate::model::inkling::ForwardOpts;
use crate::model::kv_cache::DEFAULT_MAX_CTX;
use crate::ops::norm::rmsnorm;
use crate::quant;

/// Architectures supported by the standard RoPE + GQA + SwiGLU transformer backend.
pub const SUPPORTED_LLAMA_ARCHS: &[&str] = &[
    "llama", "qwen2", "qwen3", "mistral", "mistral3", "smollm", "phi3",
];

/// YaRN RoPE scaling parameters matching `llama.cpp` / ggml (`ext_factor = 1` when enabled).
#[derive(Debug, Clone, Copy)]
pub struct YarnRope {
    pub factor: f32,
    pub freq_scale: f32,
    pub orig_ctx: usize,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub log_mult: f32,
    pub ext_factor: f32,
    pub attn_factor: f32,
    pub corr_dim0: f32,
    pub corr_dim1: f32,
}

/// RoPE context-extension mode parsed from `{arch}.rope.scaling.*`.
#[derive(Debug, Clone, Copy)]
pub enum RopeScaling {
    None,
    Yarn(YarnRope),
}

/// NVIDIA Nemotron decision-model metadata (`{arch}.decision.*` + systemone template).
#[derive(Debug, Clone)]
pub struct DecisionConfig {
    pub decision_type: String,
    pub mask_token_id: u32,
    pub state_end_token_id: u32,
    pub labels: Vec<String>,
    pub label_token_ids: Vec<u32>,
    pub temp_choice: f32,
    pub temp_score: f32,
    pub temp_noul: f32,
    pub systemone_template: String,
}

/// Architecture hyperparameters parsed from GGUF metadata for standard Transformer models.
#[derive(Debug, Clone)]
pub struct LlamaConfig {
    pub arch: String,
    pub name: String,
    pub block_count: usize,
    pub context_length: usize,
    pub embedding_length: usize,
    pub feed_forward_length: usize,
    pub vocab_size: usize,
    pub head_count: usize,
    pub head_count_kv: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_freq_base: f32,
    pub rope_dim: usize,
    /// `true` for half-split NeoX RoPE (Qwen2/Qwen3/Phi3), `false` for interleaved (Llama/Mistral).
    pub rope_neox: bool,
    /// `0` = full causal attention; `> 0` = sliding window size.
    pub sliding_window: usize,
    /// `false` for bidirectional / non-causal models (`mistral3.attention.causal = false`).
    pub is_causal: bool,
    pub rope_scaling: RopeScaling,
    /// Mistral3 / Llama-4 attention temperature scale (`0` = disabled).
    pub attn_temp_scale: f32,
    /// Floor used by attention temperature scaling (`rope.scaling.original_context_length`).
    pub attn_temp_floor: usize,
    pub decision: Option<DecisionConfig>,
}

impl LlamaConfig {
    pub fn supports_arch(arch: &str) -> bool {
        SUPPORTED_LLAMA_ARCHS.contains(&arch)
    }

    pub fn from_gguf(gguf: &GgufFile) -> io::Result<Self> {
        let arch = gguf
            .metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        if !Self::supports_arch(&arch) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "Unsupported architecture '{arch}' (expected one of {:?})",
                    SUPPORTED_LLAMA_ARCHS
                ),
            ));
        }

        let get_u = |suffix: &str| -> io::Result<usize> {
            let k = format!("{arch}.{suffix}");
            gguf.metadata
                .get(&k)
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("Missing required GGUF metadata key: {k}"),
                    )
                })
        };
        let get_opt_u = |suffix: &str| -> Option<usize> {
            let k = format!("{arch}.{suffix}");
            gguf.metadata
                .get(&k)
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
        };
        let get_opt_f = |suffix: &str| -> Option<f32> {
            let k = format!("{arch}.{suffix}");
            gguf.metadata.get(&k).and_then(|v| v.as_f32())
        };
        let get_opt_bool = |suffix: &str| -> Option<bool> {
            let k = format!("{arch}.{suffix}");
            gguf.metadata.get(&k).and_then(|v| v.as_bool())
        };
        let get_opt_str = |suffix: &str| -> Option<String> {
            let k = format!("{arch}.{suffix}");
            gguf.metadata
                .get(&k)
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
        };

        let name = gguf
            .metadata
            .get("general.name")
            .and_then(|v| v.as_str())
            .unwrap_or(&arch)
            .to_string();

        let block_count = get_u("block_count")?;
        let context_length = get_opt_u("context_length").unwrap_or(4096);
        let embedding_length = get_u("embedding_length")?;
        let feed_forward_length = get_u("feed_forward_length")?;
        let head_count = get_u("attention.head_count")?;
        let head_count_kv = get_opt_u("attention.head_count_kv").unwrap_or(head_count);

        // Qwen3 models can have `head_dim != embedding_length / head_count` (e.g. Qwen3-0.6B:
        // d=1024, heads=16, head_dim=128 -> q_dim=2048). Infer cleanly from key_length or blk.0.attn_q.
        let head_dim = get_opt_u("attention.key_length")
            .or_else(|| {
                gguf.tensor("blk.0.attn_q.weight")
                    .and_then(|t| t.dims.get(1))
                    .map(|&q_dim| (q_dim as usize) / head_count)
            })
            .unwrap_or(embedding_length / head_count);

        let vocab_size = get_opt_u("vocab_size")
            .or_else(|| {
                gguf.tensor("token_embd.weight")
                    .and_then(|t| t.dims.get(1))
                    .map(|&v| v as usize)
            })
            .or_else(|| match gguf.metadata.get("tokenizer.ggml.tokens") {
                Some(MetadataValue::Array(arr)) => Some(arr.len()),
                _ => None,
            })
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Unable to determine vocab_size from GGUF metadata or token_embd.weight",
                )
            })?;

        let rms_norm_eps = get_opt_f("attention.layer_norm_rms_epsilon").unwrap_or(1e-5);
        let rope_freq_base = get_opt_f("rope.freq_base").unwrap_or(10_000.0);
        let rope_dim = get_opt_u("rope.dimension_count").unwrap_or(head_dim);
        let rope_neox = matches!(arch.as_str(), "qwen2" | "qwen3" | "phi3");
        let sliding_window = get_opt_u("attention.sliding_window").unwrap_or(0);
        let is_causal = get_opt_bool("attention.causal").unwrap_or(true);
        let attn_temp_scale = get_opt_f("attention.temperature_scale").unwrap_or(0.0);
        let orig_ctx = get_opt_u("rope.scaling.original_context_length").unwrap_or(context_length);
        let attn_temp_floor = if attn_temp_scale != 0.0 {
            orig_ctx.max(1)
        } else {
            orig_ctx
        };

        let rope_scaling = match get_opt_str("rope.scaling.type").as_deref() {
            Some("yarn") => {
                let factor = get_opt_f("rope.scaling.factor").unwrap_or(1.0).max(1e-6);
                let freq_scale = 1.0 / factor;
                let beta_fast = get_opt_f("rope.scaling.yarn_beta_fast").unwrap_or(32.0);
                let beta_slow = get_opt_f("rope.scaling.yarn_beta_slow").unwrap_or(1.0);
                let log_mult = get_opt_f("rope.scaling.yarn_log_multiplier").unwrap_or(0.0);
                let yarn_attn_factor_kv = get_opt_f("rope.scaling.yarn_attn_factor");
                let ext_factor = get_opt_f("rope.scaling.yarn_ext_factor").unwrap_or(1.0);
                let attn_factor = yarn_attn_factor_kv.unwrap_or_else(|| {
                    llama_yarn_attn_factor(factor, log_mult)
                });
                let (corr_dim0, corr_dim1) = yarn_corr_dims(
                    rope_dim,
                    orig_ctx,
                    rope_freq_base,
                    beta_fast,
                    beta_slow,
                );
                RopeScaling::Yarn(YarnRope {
                    factor,
                    freq_scale,
                    orig_ctx,
                    beta_fast,
                    beta_slow,
                    log_mult,
                    ext_factor,
                    attn_factor,
                    corr_dim0,
                    corr_dim1,
                })
            }
            _ => RopeScaling::None,
        };

        let decision = parse_decision_config(gguf, &arch)?;

        Ok(Self {
            arch,
            name,
            block_count,
            context_length,
            embedding_length,
            feed_forward_length,
            vocab_size,
            head_count,
            head_count_kv,
            head_dim,
            rms_norm_eps,
            rope_freq_base,
            rope_dim,
            rope_neox,
            sliding_window,
            is_causal,
            rope_scaling,
            attn_temp_scale,
            attn_temp_floor,
            decision,
        })
    }

    pub fn q_dim(&self) -> usize {
        self.head_count * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.head_count_kv * self.head_dim
    }

    pub fn is_decision(&self) -> bool {
        self.decision.is_some()
    }

    pub fn yarn(&self) -> Option<&YarnRope> {
        match &self.rope_scaling {
            RopeScaling::Yarn(y) => Some(y),
            RopeScaling::None => None,
        }
    }

    /// llama.cpp Mistral3 / Llama-4 attention temperature: `1` until `pos >= floor`.
    pub fn attn_temp_at(&self, pos: usize) -> f32 {
        if self.attn_temp_scale == 0.0 || self.attn_temp_floor == 0 {
            return 1.0;
        }
        let floor = self.attn_temp_floor as f32;
        ((pos as f32 / floor).floor() + 1.0).ln() * self.attn_temp_scale + 1.0
    }
}

fn yarn_corr_dim(n_dims: usize, n_ctx_orig: usize, n_rot: f32, base: f32) -> f32 {
    (n_dims as f32) * (n_ctx_orig as f32 / (n_rot * 2.0 * std::f32::consts::PI)).ln()
        / (2.0 * base.ln())
}

fn yarn_corr_dims(
    n_dims: usize,
    n_ctx_orig: usize,
    freq_base: f32,
    beta_fast: f32,
    beta_slow: f32,
) -> (f32, f32) {
    let start = yarn_corr_dim(n_dims, n_ctx_orig, beta_fast, freq_base).floor();
    let end = yarn_corr_dim(n_dims, n_ctx_orig, beta_slow, freq_base).ceil();
    (start.max(0.0), end.min((n_dims.saturating_sub(1)) as f32))
}

fn yarn_get_mscale(scale: f32, mscale: f32) -> f32 {
    if scale <= 1.0 {
        1.0
    } else {
        0.1 * mscale * scale.ln() + 1.0
    }
}

/// Matches `llama.cpp` `llama_context` YaRN attn-factor setup, including the ggml mscale cancel.
fn llama_yarn_attn_factor(factor: f32, yarn_log_mul: f32) -> f32 {
    let mut attn = if yarn_log_mul != 0.0 {
        yarn_get_mscale(factor, 1.0) / yarn_get_mscale(factor, yarn_log_mul)
    } else {
        yarn_get_mscale(factor, 1.0)
    };
    attn *= 1.0 / (1.0 + 0.1 * factor.ln());
    attn
}

fn parse_decision_config(gguf: &GgufFile, arch: &str) -> io::Result<Option<DecisionConfig>> {
    let type_key = format!("{arch}.decision.type");
    let Some(decision_type) = gguf
        .metadata
        .get(&type_key)
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
    else {
        return Ok(None);
    };

    let labels = gguf
        .metadata
        .get(&format!("{arch}.decision.labels"))
        .and_then(|v| v.as_str_vec())
        .unwrap_or_default();
    if labels.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Decision model is missing {arch}.decision.labels"),
        ));
    }

    let tokens = match gguf.metadata.get("tokenizer.ggml.tokens") {
        Some(MetadataValue::Array(arr)) => arr,
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Decision model requires tokenizer.ggml.tokens to resolve label IDs",
            ));
        }
    };
    let mut token_to_id = std::collections::HashMap::with_capacity(tokens.len());
    for (i, tok) in tokens.iter().enumerate() {
        if let Some(s) = tok.as_str() {
            token_to_id.insert(s.to_string(), i as u32);
        }
    }
    let mut label_token_ids = Vec::with_capacity(labels.len());
    for lab in &labels {
        let id = token_to_id.get(lab).copied().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Decision label '{lab}' is not a single tokenizer vocabulary entry"),
            )
        })?;
        label_token_ids.push(id);
    }

    let mask_token_id = gguf
        .metadata
        .get("tokenizer.ggml.mask_token_id")
        .and_then(|v| v.as_u32())
        .unwrap_or(100);
    let state_end_token_id = gguf
        .metadata
        .get(&format!("{arch}.decision.state_end_token_id"))
        .and_then(|v| v.as_u32())
        .unwrap_or(101);
    let temp_choice = gguf
        .metadata
        .get(&format!("{arch}.decision.temperature.choice"))
        .and_then(|v| v.as_f32())
        .unwrap_or(1.0);
    let temp_score = gguf
        .metadata
        .get(&format!("{arch}.decision.temperature.score"))
        .and_then(|v| v.as_f32())
        .unwrap_or(1.0);
    let temp_noul = gguf
        .metadata
        .get(&format!("{arch}.decision.temperature.noul"))
        .and_then(|v| v.as_f32())
        .unwrap_or(1.0);
    let systemone_template = gguf
        .metadata
        .get("tokenizer.chat_template.systemone")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    Ok(Some(DecisionConfig {
        decision_type,
        mask_token_id,
        state_end_token_id,
        labels,
        label_token_ids,
        temp_choice,
        temp_score,
        temp_noul,
        systemone_template,
    }))
}

/// Mutable CPU KV cache state for a standard Transformer sequence.
pub struct LlamaState {
    pub kv_k: Vec<Vec<f32>>,
    pub kv_v: Vec<Vec<f32>>,
    pub pos: usize,
    pub max_ctx: usize,
    kv_dim: usize,
}

impl LlamaState {
    pub fn new(cfg: &LlamaConfig) -> Self {
        Self::with_max_ctx(cfg, DEFAULT_MAX_CTX.min(cfg.context_length))
    }

    pub fn with_max_ctx(cfg: &LlamaConfig, max_ctx: usize) -> Self {
        let clamped = max_ctx.min(cfg.context_length).max(16);
        let kv_dim = cfg.kv_dim();
        let kv_k = (0..cfg.block_count)
            .map(|_| vec![0.0f32; clamped * kv_dim])
            .collect();
        let kv_v = (0..cfg.block_count)
            .map(|_| vec![0.0f32; clamped * kv_dim])
            .collect();
        Self {
            kv_k,
            kv_v,
            pos: 0,
            max_ctx: clamped,
            kv_dim,
        }
    }

    pub fn reset(&mut self) {
        self.pos = 0;
    }
}

struct QuantWeight<'a> {
    ty: GgmlType,
    bytes: &'a [u8],
}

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
    if quant::block_layout(info.ggml_type).is_none() {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!(
                "Unsupported quantization format {:?} for tensor '{name}'",
                info.ggml_type
            ),
        ));
    }
    Ok(QuantWeight {
        ty: info.ggml_type,
        bytes,
    })
}

struct LlamaLayer<'a> {
    attn_norm: Vec<f32>,
    attn_q: QuantWeight<'a>,
    attn_k: QuantWeight<'a>,
    attn_v: QuantWeight<'a>,
    attn_output: QuantWeight<'a>,
    attn_q_bias: Option<Vec<f32>>,
    attn_k_bias: Option<Vec<f32>>,
    attn_v_bias: Option<Vec<f32>>,
    attn_q_norm: Option<Vec<f32>>,
    attn_k_norm: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    ffn_gate: QuantWeight<'a>,
    ffn_up: QuantWeight<'a>,
    ffn_down: QuantWeight<'a>,
}

/// Zero-copy CPU Transformer model (`llama` / `qwen2` / `qwen3` / `mistral` / `smollm` / `phi3`).
pub struct LlamaModel<'a> {
    pub cfg: LlamaConfig,
    token_embd: QuantWeight<'a>,
    rope_freqs: Option<Vec<f32>>,
    layers: Vec<LlamaLayer<'a>>,
    output_norm: Vec<f32>,
    output_weight: QuantWeight<'a>,
}

impl<'a> LlamaModel<'a> {
    pub fn load(cfg: LlamaConfig, gguf: &GgufFile, mmap: &'a MmapFile) -> io::Result<Self> {
        let token_embd = load_qweight(gguf, mmap, "token_embd.weight")?;
        let rope_freqs = load_opt_f32_vec(gguf, mmap, "rope_freqs.weight")?;
        let output_norm = load_f32_vec(gguf, mmap, "output_norm.weight")?;
        let output_weight = if gguf.tensor("output.weight").is_some() {
            load_qweight(gguf, mmap, "output.weight")?
        } else {
            // Tied input/output embeddings (common in Qwen 2.5 / Qwen 3 / Llama 3.2 1B-3B)
            load_qweight(gguf, mmap, "token_embd.weight")?
        };

        let mut layers = Vec::with_capacity(cfg.block_count);
        for l in 0..cfg.block_count {
            let p = format!("blk.{l}");
            if gguf.tensor(&format!("{p}.ffn_gate_inp.weight")).is_some() {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    format!(
                        "Layer {l} has MoE router tensor '{p}.ffn_gate_inp.weight'; \
                         standard MoE architectures are not yet implemented"
                    ),
                ));
            }
            layers.push(LlamaLayer {
                attn_norm: load_f32_vec(gguf, mmap, &format!("{p}.attn_norm.weight"))?,
                attn_q: load_qweight(gguf, mmap, &format!("{p}.attn_q.weight"))?,
                attn_k: load_qweight(gguf, mmap, &format!("{p}.attn_k.weight"))?,
                attn_v: load_qweight(gguf, mmap, &format!("{p}.attn_v.weight"))?,
                attn_output: load_qweight(gguf, mmap, &format!("{p}.attn_output.weight"))?,
                attn_q_bias: load_opt_f32_vec(gguf, mmap, &format!("{p}.attn_q.bias"))?,
                attn_k_bias: load_opt_f32_vec(gguf, mmap, &format!("{p}.attn_k.bias"))?,
                attn_v_bias: load_opt_f32_vec(gguf, mmap, &format!("{p}.attn_v.bias"))?,
                attn_q_norm: load_opt_f32_vec(gguf, mmap, &format!("{p}.attn_q_norm.weight"))?,
                attn_k_norm: load_opt_f32_vec(gguf, mmap, &format!("{p}.attn_k_norm.weight"))?,
                ffn_norm: load_f32_vec(gguf, mmap, &format!("{p}.ffn_norm.weight"))?,
                ffn_gate: load_qweight(gguf, mmap, &format!("{p}.ffn_gate.weight"))?,
                ffn_up: load_qweight(gguf, mmap, &format!("{p}.ffn_up.weight"))?,
                ffn_down: load_qweight(gguf, mmap, &format!("{p}.ffn_down.weight"))?,
            });
        }

        Ok(Self {
            cfg,
            token_embd,
            rope_freqs,
            layers,
            output_norm,
            output_weight,
        })
    }

    pub fn forward_token(
        &self,
        token_id: u32,
        state: &mut LlamaState,
        compute_logits: bool,
        opts: ForwardOpts,
        mut trace: Option<&mut dyn FnMut(&str, usize, &[f32])>,
    ) -> Vec<f32> {
        let cfg = &self.cfg;
        let d = cfg.embedding_length;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let ffn_dim = cfg.feed_forward_length;
        let n_heads = cfg.head_count;
        let n_kv_heads = cfg.head_count_kv;
        let hd = cfg.head_dim;
        let pos = state.pos;
        let emu = opts.emulate_ggml;

        assert!(
            pos < state.max_ctx,
            "Context limit exceeded: pos={pos} >= max_ctx={}",
            state.max_ctx
        );

        let mut x = vec![0.0f32; d];
        quant::read_row_f32(
            self.token_embd.ty,
            self.token_embd.bytes,
            d,
            token_id as usize,
            &mut x,
        );
        if let Some(cb) = trace.as_mut() {
            cb("embd", 0, &x);
        }

        let mut x_norm = vec![0.0f32; d];
        let mut q = vec![0.0f32; q_dim];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        let mut attn_heads = vec![0.0f32; q_dim];
        let mut attn_out = vec![0.0f32; d];
        let mut gate = vec![0.0f32; ffn_dim];
        let mut up = vec![0.0f32; ffn_dim];
        let mut ffn_out = vec![0.0f32; d];
        let scale = 1.0f32 / (hd as f32).sqrt();

        for (l, layer) in self.layers.iter().enumerate() {
            // 1. Pre-attention RMSNorm
            rmsnorm(&mut x_norm, &x, &layer.attn_norm, cfg.rms_norm_eps);

            // 2. Q, K, V projections (+ optional Qwen2 biases)
            quant::matvec_with_emu(layer.attn_q.ty, layer.attn_q.bytes, d, q_dim, &x_norm, &mut q, emu);
            quant::matvec_with_emu(layer.attn_k.ty, layer.attn_k.bytes, d, kv_dim, &x_norm, &mut k, emu);
            quant::matvec_with_emu(layer.attn_v.ty, layer.attn_v.bytes, d, kv_dim, &x_norm, &mut v, emu);

            if let Some(b) = &layer.attn_q_bias {
                for (o, &bv) in q.iter_mut().zip(b.iter()) {
                    *o += bv;
                }
            }
            if let Some(b) = &layer.attn_k_bias {
                for (o, &bv) in k.iter_mut().zip(b.iter()) {
                    *o += bv;
                }
            }
            if let Some(b) = &layer.attn_v_bias {
                for (o, &bv) in v.iter_mut().zip(b.iter()) {
                    *o += bv;
                }
            }

            // 3. Optional per-head Q/K RMSNorm (Qwen3)
            if let Some(qn) = &layer.attn_q_norm {
                apply_head_rmsnorm(&mut q, n_heads, hd, qn, cfg.rms_norm_eps);
            }
            if let Some(kn) = &layer.attn_k_norm {
                apply_head_rmsnorm(&mut k, n_kv_heads, hd, kn, cfg.rms_norm_eps);
            }

            // 4. RoPE on Q and K (+ optional Mistral3 Q temperature scale)
            apply_rope(
                &mut q,
                n_heads,
                hd,
                cfg,
                pos,
                self.rope_freqs.as_deref(),
            );
            apply_attn_temp(&mut q, cfg.attn_temp_at(pos));
            apply_rope(
                &mut k,
                n_kv_heads,
                hd,
                cfg,
                pos,
                self.rope_freqs.as_deref(),
            );

            // 5. Append K, V to layer KV cache
            let dst_off = pos * state.kv_dim;
            state.kv_k[l][dst_off..dst_off + kv_dim].copy_from_slice(&k);
            state.kv_v[l][dst_off..dst_off + kv_dim].copy_from_slice(&v);

            // 6. Causal GQA online-softmax attention
            let seq_len = pos + 1;
            let win_start = if cfg.sliding_window > 0 && seq_len > cfg.sliding_window {
                seq_len - cfg.sliding_window
            } else {
                0
            };

            let kv_k_layer = &state.kv_k[l];
            let kv_v_layer = &state.kv_v[l];
            for h in 0..n_heads {
                let kvh = (h * n_kv_heads) / n_heads;
                let qh = &q[h * hd..(h + 1) * hd];
                let oh = &mut attn_heads[h * hd..(h + 1) * hd];
                oh.fill(0.0);

                let mut m = f32::NEG_INFINITY;
                let mut denom = 0.0f32;
                for p in win_start..seq_len {
                    let kh = &kv_k_layer[p * kv_dim + kvh * hd..p * kv_dim + (kvh + 1) * hd];
                    let vh = &kv_v_layer[p * kv_dim + kvh * hd..p * kv_dim + (kvh + 1) * hd];
                    let mut dot = 0.0f32;
                    for j in 0..hd {
                        dot += qh[j] * kh[j];
                    }
                    let score = dot * scale;
                    let new_m = m.max(score);
                    let exp_old = if denom > 0.0 { (m - new_m).exp() } else { 0.0 };
                    let exp_new = (score - new_m).exp();
                    denom = denom * exp_old + exp_new;
                    m = new_m;
                    for j in 0..hd {
                        oh[j] = oh[j] * exp_old + exp_new * vh[j];
                    }
                }
                let inv = 1.0 / denom;
                for j in 0..hd {
                    oh[j] *= inv;
                }
            }

            // 7. Output projection + residual
            quant::matvec_with_emu(
                layer.attn_output.ty,
                layer.attn_output.bytes,
                q_dim,
                d,
                &attn_heads,
                &mut attn_out,
                emu,
            );
            if let Some(cb) = trace.as_mut() {
                cb("attn_out", l, &attn_out);
            }
            for i in 0..d {
                x[i] += attn_out[i];
            }

            // 8. Pre-FFN RMSNorm + SwiGLU FFN + residual
            rmsnorm(&mut x_norm, &x, &layer.ffn_norm, cfg.rms_norm_eps);
            quant::matvec_with_emu(
                layer.ffn_gate.ty,
                layer.ffn_gate.bytes,
                d,
                ffn_dim,
                &x_norm,
                &mut gate,
                emu,
            );
            quant::matvec_with_emu(
                layer.ffn_up.ty,
                layer.ffn_up.bytes,
                d,
                ffn_dim,
                &x_norm,
                &mut up,
                emu,
            );
            for i in 0..ffn_dim {
                let g = gate[i];
                let silu = g / (1.0 + (-g).exp());
                gate[i] = silu * up[i];
            }
            quant::matvec_with_emu(
                layer.ffn_down.ty,
                layer.ffn_down.bytes,
                ffn_dim,
                d,
                &gate,
                &mut ffn_out,
                emu,
            );
            if let Some(cb) = trace.as_mut() {
                cb("ffn_out", l, &ffn_out);
            }
            for i in 0..d {
                x[i] += ffn_out[i];
            }
            if let Some(cb) = trace.as_mut() {
                cb("l_out", l, &x);
            }
        }

        state.pos += 1;

        if !compute_logits {
            return Vec::new();
        }

        rmsnorm(&mut x_norm, &x, &self.output_norm, cfg.rms_norm_eps);
        let mut logits = vec![0.0f32; cfg.vocab_size];
        quant::matvec_with_emu(
            self.output_weight.ty,
            self.output_weight.bytes,
            d,
            cfg.vocab_size,
            &x_norm,
            &mut logits,
            emu,
        );
        logits
    }

    /// Layer-first bidirectional forward over the full token sequence.
    ///
    /// Used when `cfg.is_causal == false`. Every query attends to keys `0..T`. Only the final
    /// token (`tokens[T-1]`, typically `<SPECIAL_100>`) is unembedded.
    pub fn forward_sequence(
        &self,
        tokens: &[u32],
        opts: ForwardOpts,
        mut trace: Option<&mut dyn FnMut(&str, usize, &[f32])>,
    ) -> Vec<f32> {
        assert!(!tokens.is_empty(), "forward_sequence requires at least 1 token");
        let cfg = &self.cfg;
        let t_len = tokens.len();
        let d = cfg.embedding_length;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let ffn_dim = cfg.feed_forward_length;
        let n_heads = cfg.head_count;
        let n_kv_heads = cfg.head_count_kv;
        let hd = cfg.head_dim;
        let emu = opts.emulate_ggml;
        let last = t_len - 1;
        let scale = 1.0f32 / (hd as f32).sqrt();

        let mut x = vec![0.0f32; t_len * d];
        for (t, &tid) in tokens.iter().enumerate() {
            quant::read_row_f32(
                self.token_embd.ty,
                self.token_embd.bytes,
                d,
                tid as usize,
                &mut x[t * d..(t + 1) * d],
            );
        }
        if let Some(cb) = trace.as_mut() {
            cb("embd", 0, &x[last * d..(last + 1) * d]);
        }

        let mut x_norm = vec![0.0f32; d];
        let mut q_all = vec![0.0f32; t_len * q_dim];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        let mut kv_k = vec![0.0f32; t_len * kv_dim];
        let mut kv_v = vec![0.0f32; t_len * kv_dim];
        let mut attn_heads = vec![0.0f32; q_dim];
        let mut attn_out = vec![0.0f32; d];
        let mut gate = vec![0.0f32; ffn_dim];
        let mut up = vec![0.0f32; ffn_dim];
        let mut ffn_out = vec![0.0f32; d];

        for (l, layer) in self.layers.iter().enumerate() {
            // Pass A: project K/V for every token and fill the layer KV cache.
            for t in 0..t_len {
                let xt = &x[t * d..(t + 1) * d];
                rmsnorm(&mut x_norm, xt, &layer.attn_norm, cfg.rms_norm_eps);
                let qt = &mut q_all[t * q_dim..(t + 1) * q_dim];
                quant::matvec_with_emu(layer.attn_q.ty, layer.attn_q.bytes, d, q_dim, &x_norm, qt, emu);
                quant::matvec_with_emu(layer.attn_k.ty, layer.attn_k.bytes, d, kv_dim, &x_norm, &mut k, emu);
                quant::matvec_with_emu(layer.attn_v.ty, layer.attn_v.bytes, d, kv_dim, &x_norm, &mut v, emu);

                if let Some(b) = &layer.attn_q_bias {
                    for (o, &bv) in qt.iter_mut().zip(b.iter()) {
                        *o += bv;
                    }
                }
                if let Some(b) = &layer.attn_k_bias {
                    for (o, &bv) in k.iter_mut().zip(b.iter()) {
                        *o += bv;
                    }
                }
                if let Some(b) = &layer.attn_v_bias {
                    for (o, &bv) in v.iter_mut().zip(b.iter()) {
                        *o += bv;
                    }
                }
                if let Some(qn) = &layer.attn_q_norm {
                    apply_head_rmsnorm(qt, n_heads, hd, qn, cfg.rms_norm_eps);
                }
                if let Some(kn) = &layer.attn_k_norm {
                    apply_head_rmsnorm(&mut k, n_kv_heads, hd, kn, cfg.rms_norm_eps);
                }

                apply_rope(qt, n_heads, hd, cfg, t, self.rope_freqs.as_deref());
                apply_attn_temp(qt, cfg.attn_temp_at(t));
                apply_rope(&mut k, n_kv_heads, hd, cfg, t, self.rope_freqs.as_deref());

                kv_k[t * kv_dim..(t + 1) * kv_dim].copy_from_slice(&k);
                kv_v[t * kv_dim..(t + 1) * kv_dim].copy_from_slice(&v);
            }

            // Pass B: bidirectional GQA + residual FFN for every token.
            for t in 0..t_len {
                let q = &q_all[t * q_dim..(t + 1) * q_dim];
                for h in 0..n_heads {
                    let kvh = (h * n_kv_heads) / n_heads;
                    let qh = &q[h * hd..(h + 1) * hd];
                    let oh = &mut attn_heads[h * hd..(h + 1) * hd];
                    oh.fill(0.0);

                    let mut m = f32::NEG_INFINITY;
                    let mut denom = 0.0f32;
                    for p in 0..t_len {
                        let kh = &kv_k[p * kv_dim + kvh * hd..p * kv_dim + (kvh + 1) * hd];
                        let vh = &kv_v[p * kv_dim + kvh * hd..p * kv_dim + (kvh + 1) * hd];
                        let mut dot = 0.0f32;
                        for j in 0..hd {
                            dot += qh[j] * kh[j];
                        }
                        let score = dot * scale;
                        let new_m = m.max(score);
                        let exp_old = if denom > 0.0 { (m - new_m).exp() } else { 0.0 };
                        let exp_new = (score - new_m).exp();
                        denom = denom * exp_old + exp_new;
                        m = new_m;
                        for j in 0..hd {
                            oh[j] = oh[j] * exp_old + exp_new * vh[j];
                        }
                    }
                    let inv = 1.0 / denom;
                    for j in 0..hd {
                        oh[j] *= inv;
                    }
                }

                quant::matvec_with_emu(
                    layer.attn_output.ty,
                    layer.attn_output.bytes,
                    q_dim,
                    d,
                    &attn_heads,
                    &mut attn_out,
                    emu,
                );
                if t == last {
                    if let Some(cb) = trace.as_mut() {
                        cb("attn_out", l, &attn_out);
                    }
                }
                let xt = &mut x[t * d..(t + 1) * d];
                for i in 0..d {
                    xt[i] += attn_out[i];
                }

                rmsnorm(&mut x_norm, xt, &layer.ffn_norm, cfg.rms_norm_eps);
                quant::matvec_with_emu(
                    layer.ffn_gate.ty,
                    layer.ffn_gate.bytes,
                    d,
                    ffn_dim,
                    &x_norm,
                    &mut gate,
                    emu,
                );
                quant::matvec_with_emu(
                    layer.ffn_up.ty,
                    layer.ffn_up.bytes,
                    d,
                    ffn_dim,
                    &x_norm,
                    &mut up,
                    emu,
                );
                for i in 0..ffn_dim {
                    let g = gate[i];
                    let silu = g / (1.0 + (-g).exp());
                    gate[i] = silu * up[i];
                }
                quant::matvec_with_emu(
                    layer.ffn_down.ty,
                    layer.ffn_down.bytes,
                    ffn_dim,
                    d,
                    &gate,
                    &mut ffn_out,
                    emu,
                );
                if t == last {
                    if let Some(cb) = trace.as_mut() {
                        cb("ffn_out", l, &ffn_out);
                    }
                }
                let xt = &mut x[t * d..(t + 1) * d];
                for i in 0..d {
                    xt[i] += ffn_out[i];
                }
                if t == last {
                    if let Some(cb) = trace.as_mut() {
                        cb("l_out", l, xt);
                    }
                }
            }
        }

        let x_last = &x[last * d..(last + 1) * d];
        rmsnorm(&mut x_norm, x_last, &self.output_norm, cfg.rms_norm_eps);
        let mut logits = vec![0.0f32; cfg.vocab_size];
        quant::matvec_with_emu(
            self.output_weight.ty,
            self.output_weight.bytes,
            d,
            cfg.vocab_size,
            &x_norm,
            &mut logits,
            emu,
        );
        logits
    }
}

fn apply_head_rmsnorm(x: &mut [f32], n_heads: usize, head_dim: usize, weight: &[f32], eps: f32) {
    for h in 0..n_heads {
        let slice = &mut x[h * head_dim..(h + 1) * head_dim];
        let ss: f32 = slice.iter().map(|&v| v * v).sum();
        let inv_rms = 1.0 / (ss / head_dim as f32 + eps).sqrt();
        for i in 0..head_dim {
            slice[i] = slice[i] * inv_rms * weight[i];
        }
    }
}

fn apply_attn_temp(q: &mut [f32], scale: f32) {
    if scale != 1.0 {
        for v in q.iter_mut() {
            *v *= scale;
        }
    }
}

fn yarn_ramp(low: f32, high: f32, pair_idx: usize) -> f32 {
    let y = (pair_idx as f32 - low) / (high - low).max(0.001);
    1.0 - y.clamp(0.0, 1.0)
}

fn apply_rope(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    cfg: &LlamaConfig,
    pos: usize,
    freq_factors: Option<&[f32]>,
) {
    let rope_dim = cfg.rope_dim;
    let half = rope_dim / 2;
    let pos_f = pos as f32;
    let rope_dim_f = rope_dim as f32;
    let yarn = cfg.yarn();
    for h in 0..n_heads {
        let xh = &mut x[h * head_dim..(h + 1) * head_dim];
        for i in 0..half {
            let mut inv_freq = cfg.rope_freq_base.powf(-2.0 * (i as f32) / rope_dim_f);
            if let Some(ff) = freq_factors {
                inv_freq /= ff[i];
            }
            let theta_extrap = pos_f * inv_freq;
            let (s, c) = if let Some(y) = yarn {
                let theta_interp = y.freq_scale * theta_extrap;
                let mut theta = theta_interp;
                let mut mscale = y.attn_factor;
                if y.ext_factor != 0.0 {
                    let ramp_mix = yarn_ramp(y.corr_dim0, y.corr_dim1, i) * y.ext_factor;
                    theta = theta_interp * (1.0 - ramp_mix) + theta_extrap * ramp_mix;
                    mscale *= 1.0 + 0.1 * (1.0 / y.freq_scale).ln();
                }
                let (s, c) = theta.sin_cos();
                (s * mscale, c * mscale)
            } else {
                theta_extrap.sin_cos()
            };
            let (idx0, idx1) = if cfg.rope_neox {
                (i, i + half)
            } else {
                (2 * i, 2 * i + 1)
            };
            let x0 = xh[idx0];
            let x1 = xh[idx1];
            xh[idx0] = x0 * c - x1 * s;
            xh[idx1] = x0 * s + x1 * c;
        }
    }
}

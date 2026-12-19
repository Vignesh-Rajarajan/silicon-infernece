//! Qwen 3.5 hybrid decoder: Gated DeltaNet layers mixed with gated full attention.
//!
//! Recurrent layers (`(layer + 1) % full_attention_interval != 0`) run a causal depthwise
//! conv, L2-normalized Q/K, and a scalar-decay Gated DeltaNet. The remaining layers are
//! Qwen3-style attention with a per-head sigmoid gate and partial NeoX RoPE.
//! Dense SwiGLU follows every layer. Math matches `llama.cpp`'s `qwen35` graph.

use std::io;

use crate::gguf::{GgmlType, GgufFile, MetadataValue};
use crate::mmap::MmapFile;
use crate::model::inkling::ForwardOpts;
use crate::model::kv_cache::DEFAULT_MAX_CTX;
use crate::ops::norm::rmsnorm;
use crate::quant;

/// Hyperparameters parsed from `qwen35.*` GGUF keys.
#[derive(Debug, Clone)]
pub struct Qwen35Config {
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
    pub ssm_conv_kernel: usize,
    pub ssm_state_size: usize,
    pub ssm_n_k_heads: usize,
    pub ssm_n_v_heads: usize,
    pub ssm_inner: usize,
    pub full_attn_interval: usize,
}

impl Qwen35Config {
    pub fn from_gguf(gguf: &GgufFile) -> io::Result<Self> {
        let arch = gguf
            .metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        if arch != "qwen35" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unsupported architecture '{arch}' (expected qwen35)"),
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
            gguf.metadata.get(&k).and_then(|v| v.as_u64()).map(|v| v as usize)
        };
        let get_opt_f = |suffix: &str| -> Option<f32> {
            let k = format!("{arch}.{suffix}");
            gguf.metadata.get(&k).and_then(|v| v.as_f32())
        };

        let name = gguf
            .metadata
            .get("general.name")
            .and_then(|v| v.as_str())
            .unwrap_or(&arch)
            .to_string();

        let block_count = get_u("block_count")?;
        let embedding_length = get_u("embedding_length")?;
        let feed_forward_length = get_u("feed_forward_length")?;
        let head_count = get_u("attention.head_count")?;
        let head_count_kv = get_opt_u("attention.head_count_kv").unwrap_or(head_count);
        let head_dim = get_opt_u("attention.key_length").unwrap_or(embedding_length / head_count);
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

        let nextn = get_opt_u("nextn_predict_layers").unwrap_or(0);
        if nextn != 0 {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("qwen35 nextn_predict_layers={nextn} is not implemented"),
            ));
        }

        Ok(Self {
            arch: arch.clone(),
            name,
            block_count,
            context_length: get_opt_u("context_length").unwrap_or(4096),
            embedding_length,
            feed_forward_length,
            vocab_size,
            head_count,
            head_count_kv,
            head_dim,
            rms_norm_eps: get_opt_f("attention.layer_norm_rms_epsilon").unwrap_or(1e-6),
            rope_freq_base: get_opt_f("rope.freq_base").unwrap_or(10_000_000.0),
            rope_dim: get_opt_u("rope.dimension_count").unwrap_or(64),
            ssm_conv_kernel: get_opt_u("ssm.conv_kernel").unwrap_or(4),
            ssm_state_size: get_u("ssm.state_size")?,
            ssm_n_k_heads: get_u("ssm.group_count")?,
            ssm_n_v_heads: get_u("ssm.time_step_rank")?,
            ssm_inner: get_u("ssm.inner_size")?,
            full_attn_interval: get_opt_u("full_attention_interval").unwrap_or(4),
        })
    }

    pub fn q_dim(&self) -> usize {
        self.head_count * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.head_count_kv * self.head_dim
    }

    pub fn key_dim(&self) -> usize {
        self.ssm_n_k_heads * self.ssm_state_size
    }

    pub fn value_dim(&self) -> usize {
        self.ssm_n_v_heads * self.ssm_state_size
    }

    pub fn qkv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }

    pub fn is_full_attn(&self, layer: usize) -> bool {
        self.full_attn_interval > 0 && (layer + 1) % self.full_attn_interval == 0
    }
}

/// Recurrent conv/SSM state for DeltaNet layers and an F32 KV cache for full-attention layers.
pub struct Qwen35State {
    pub conv_state: Vec<Vec<f32>>,
    pub ssm_state: Vec<Vec<f32>>,
    pub kv_k: Vec<Vec<f32>>,
    pub kv_v: Vec<Vec<f32>>,
    pub pos: usize,
    pub max_ctx: usize,
}

impl Qwen35State {
    pub fn new(cfg: &Qwen35Config) -> Self {
        Self::with_max_ctx(cfg, DEFAULT_MAX_CTX.min(cfg.context_length))
    }

    pub fn with_max_ctx(cfg: &Qwen35Config, max_ctx: usize) -> Self {
        let clamped = max_ctx.min(cfg.context_length).max(16);
        let hist = cfg.ssm_conv_kernel.saturating_sub(1) * cfg.qkv_dim();
        let ssm_n = cfg.ssm_n_v_heads * cfg.ssm_state_size * cfg.ssm_state_size;
        let kv_dim = cfg.kv_dim();
        let mut conv_state = Vec::with_capacity(cfg.block_count);
        let mut ssm_state = Vec::with_capacity(cfg.block_count);
        let mut kv_k = Vec::with_capacity(cfg.block_count);
        let mut kv_v = Vec::with_capacity(cfg.block_count);
        for l in 0..cfg.block_count {
            if cfg.is_full_attn(l) {
                conv_state.push(Vec::new());
                ssm_state.push(Vec::new());
                kv_k.push(vec![0.0f32; clamped * kv_dim]);
                kv_v.push(vec![0.0f32; clamped * kv_dim]);
            } else {
                conv_state.push(vec![0.0f32; hist]);
                ssm_state.push(vec![0.0f32; ssm_n]);
                kv_k.push(Vec::new());
                kv_v.push(Vec::new());
            }
        }
        Self {
            conv_state,
            ssm_state,
            kv_k,
            kv_v,
            pos: 0,
            max_ctx: clamped,
        }
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        for s in &mut self.conv_state {
            s.fill(0.0);
        }
        for s in &mut self.ssm_state {
            s.fill(0.0);
        }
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

struct DeltaWeights<'a> {
    qkv: QuantWeight<'a>,
    z: QuantWeight<'a>,
    alpha: QuantWeight<'a>,
    beta: QuantWeight<'a>,
    out: QuantWeight<'a>,
    conv: Vec<f32>,
    dt_bias: Vec<f32>,
    ssm_a: Vec<f32>,
    ssm_norm: Vec<f32>,
}

struct FullWeights<'a> {
    q: QuantWeight<'a>,
    k: QuantWeight<'a>,
    v: QuantWeight<'a>,
    out: QuantWeight<'a>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

enum LayerKind<'a> {
    Delta(DeltaWeights<'a>),
    Full(FullWeights<'a>),
}

struct Layer<'a> {
    attn_norm: Vec<f32>,
    post_norm: Vec<f32>,
    ffn_gate: QuantWeight<'a>,
    ffn_up: QuantWeight<'a>,
    ffn_down: QuantWeight<'a>,
    kind: LayerKind<'a>,
}

/// Zero-copy CPU Qwen 3.5 model.
pub struct Qwen35Model<'a> {
    pub cfg: Qwen35Config,
    token_embd: QuantWeight<'a>,
    layers: Vec<Layer<'a>>,
    output_norm: Vec<f32>,
    output_weight: QuantWeight<'a>,
}

impl<'a> Qwen35Model<'a> {
    pub fn load(cfg: Qwen35Config, gguf: &GgufFile, mmap: &'a MmapFile) -> io::Result<Self> {
        if cfg.ssm_conv_kernel == 0 || cfg.ssm_conv_kernel > 8 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("ssm.conv_kernel {} is outside 1..=8", cfg.ssm_conv_kernel),
            ));
        }
        if cfg.ssm_state_size == 0 || cfg.ssm_state_size > 128 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("ssm.state_size {} is outside 1..=128", cfg.ssm_state_size),
            ));
        }
        if cfg.value_dim() != cfg.ssm_inner {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "ssm.inner_size {} != n_v_heads * state_size {}",
                    cfg.ssm_inner,
                    cfg.value_dim()
                ),
            ));
        }

        let token_embd = load_qweight(gguf, mmap, "token_embd.weight")?;
        let output_norm = load_f32_vec(gguf, mmap, "output_norm.weight")?;
        let output_weight = if gguf.tensor("output.weight").is_some() {
            load_qweight(gguf, mmap, "output.weight")?
        } else {
            load_qweight(gguf, mmap, "token_embd.weight")?
        };

        let mut layers = Vec::with_capacity(cfg.block_count);
        for l in 0..cfg.block_count {
            let p = format!("blk.{l}");
            let attn_norm = load_f32_vec(gguf, mmap, &format!("{p}.attn_norm.weight"))?;
            let post_norm = load_f32_vec(gguf, mmap, &format!("{p}.post_attention_norm.weight"))?;
            let ffn_gate = load_qweight(gguf, mmap, &format!("{p}.ffn_gate.weight"))?;
            let ffn_up = load_qweight(gguf, mmap, &format!("{p}.ffn_up.weight"))?;
            let ffn_down = load_qweight(gguf, mmap, &format!("{p}.ffn_down.weight"))?;
            let kind = if cfg.is_full_attn(l) {
                LayerKind::Full(FullWeights {
                    q: load_qweight(gguf, mmap, &format!("{p}.attn_q.weight"))?,
                    k: load_qweight(gguf, mmap, &format!("{p}.attn_k.weight"))?,
                    v: load_qweight(gguf, mmap, &format!("{p}.attn_v.weight"))?,
                    out: load_qweight(gguf, mmap, &format!("{p}.attn_output.weight"))?,
                    q_norm: load_f32_vec(gguf, mmap, &format!("{p}.attn_q_norm.weight"))?,
                    k_norm: load_f32_vec(gguf, mmap, &format!("{p}.attn_k_norm.weight"))?,
                })
            } else {
                LayerKind::Delta(DeltaWeights {
                    qkv: load_qweight(gguf, mmap, &format!("{p}.attn_qkv.weight"))?,
                    z: load_qweight(gguf, mmap, &format!("{p}.attn_gate.weight"))?,
                    alpha: load_qweight(gguf, mmap, &format!("{p}.ssm_alpha.weight"))?,
                    beta: load_qweight(gguf, mmap, &format!("{p}.ssm_beta.weight"))?,
                    out: load_qweight(gguf, mmap, &format!("{p}.ssm_out.weight"))?,
                    conv: load_f32_vec(gguf, mmap, &format!("{p}.ssm_conv1d.weight"))?,
                    dt_bias: load_f32_vec(gguf, mmap, &format!("{p}.ssm_dt.bias"))?,
                    ssm_a: load_f32_vec(gguf, mmap, &format!("{p}.ssm_a"))?,
                    ssm_norm: load_f32_vec(gguf, mmap, &format!("{p}.ssm_norm.weight"))?,
                })
            };
            layers.push(Layer {
                attn_norm,
                post_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
                kind,
            });
        }

        Ok(Self {
            cfg,
            token_embd,
            layers,
            output_norm,
            output_weight,
        })
    }

    pub fn forward_token(
        &self,
        token_id: u32,
        state: &mut Qwen35State,
        compute_logits: bool,
        opts: ForwardOpts,
        mut trace: Option<&mut dyn FnMut(&str, usize, &[f32])>,
    ) -> Vec<f32> {
        let cfg = &self.cfg;
        let d = cfg.embedding_length;
        let pos = state.pos;
        assert!(
            pos < state.max_ctx,
            "Context limit exceeded: pos={pos} >= max_ctx={}",
            state.max_ctx
        );
        let emu = opts.emulate_ggml;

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
        let mut branch_out = vec![0.0f32; d];
        let mut ffn_gate = vec![0.0f32; cfg.feed_forward_length];
        let mut ffn_up = vec![0.0f32; cfg.feed_forward_length];
        let mut ffn_out = vec![0.0f32; d];

        for (l, layer) in self.layers.iter().enumerate() {
            rmsnorm(&mut x_norm, &x, &layer.attn_norm, cfg.rms_norm_eps);
            match &layer.kind {
                LayerKind::Delta(w) => self.delta_token(
                    w,
                    &x_norm,
                    &mut state.conv_state[l],
                    &mut state.ssm_state[l],
                    &mut branch_out,
                    emu,
                ),
                LayerKind::Full(w) => self.full_token(
                    w,
                    &x_norm,
                    pos,
                    &mut state.kv_k[l],
                    &mut state.kv_v[l],
                    &mut branch_out,
                    emu,
                ),
            }
            if let Some(cb) = trace.as_mut() {
                cb("attn_out", l, &branch_out);
            }
            for i in 0..d {
                x[i] += branch_out[i];
            }

            rmsnorm(&mut x_norm, &x, &layer.post_norm, cfg.rms_norm_eps);
            quant::matvec_with_emu(
                layer.ffn_gate.ty,
                layer.ffn_gate.bytes,
                d,
                cfg.feed_forward_length,
                &x_norm,
                &mut ffn_gate,
                emu,
            );
            quant::matvec_with_emu(
                layer.ffn_up.ty,
                layer.ffn_up.bytes,
                d,
                cfg.feed_forward_length,
                &x_norm,
                &mut ffn_up,
                emu,
            );
            for i in 0..cfg.feed_forward_length {
                let g = ffn_gate[i];
                ffn_gate[i] = (g / (1.0 + (-g).exp())) * ffn_up[i];
            }
            quant::matvec_with_emu(
                layer.ffn_down.ty,
                layer.ffn_down.bytes,
                cfg.feed_forward_length,
                d,
                &ffn_gate,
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

    fn delta_token(
        &self,
        w: &DeltaWeights<'_>,
        x: &[f32],
        conv_state: &mut [f32],
        ssm_state: &mut [f32],
        out: &mut [f32],
        emu: bool,
    ) {
        let cfg = &self.cfg;
        let d = cfg.embedding_length;
        let qkv_dim = cfg.qkv_dim();
        let key_dim = cfg.key_dim();
        let value_dim = cfg.value_dim();
        let s = cfg.ssm_state_size;
        let n_k = cfg.ssm_n_k_heads;
        let n_v = cfg.ssm_n_v_heads;
        let k = cfg.ssm_conv_kernel;

        let mut qkv = vec![0.0f32; qkv_dim];
        let mut z = vec![0.0f32; value_dim];
        let mut alpha = vec![0.0f32; n_v];
        let mut beta = vec![0.0f32; n_v];
        quant::matvec_with_emu(w.qkv.ty, w.qkv.bytes, d, qkv_dim, x, &mut qkv, emu);
        quant::matvec_with_emu(w.z.ty, w.z.bytes, d, value_dim, x, &mut z, emu);
        quant::matvec_with_emu(w.alpha.ty, w.alpha.bytes, d, n_v, x, &mut alpha, emu);
        quant::matvec_with_emu(w.beta.ty, w.beta.bytes, d, n_v, x, &mut beta, emu);

        conv_silu(&mut qkv, &w.conv, conv_state, k);
        l2_heads(&mut qkv[..key_dim], n_k, s, cfg.rms_norm_eps);
        l2_heads(&mut qkv[key_dim..2 * key_dim], n_k, s, cfg.rms_norm_eps);

        let mut y = vec![0.0f32; value_dim];
        let scale = 1.0 / (s as f32).sqrt();
        for h in 0..n_v {
            let kh = h % n_k;
            let q = &qkv[kh * s..(kh + 1) * s];
            let kk = &qkv[key_dim + kh * s..key_dim + (kh + 1) * s];
            let v = &qkv[2 * key_dim + h * s..2 * key_dim + (h + 1) * s];
            let g = softplus(alpha[h] + w.dt_bias[h]) * w.ssm_a[h];
            let decay = g.exp();
            let b = sigmoid(beta[h]);
            let st = &mut ssm_state[h * s * s..(h + 1) * s * s];
            for j in 0..s {
                let row = &mut st[j * s..(j + 1) * s];
                let mut dotk = 0.0f32;
                for i in 0..s {
                    row[i] *= decay;
                    dotk += row[i] * kk[i];
                }
                let delta = (v[j] - dotk) * b;
                let mut dotq = 0.0f32;
                for i in 0..s {
                    row[i] += delta * kk[i];
                    dotq += row[i] * q[i];
                }
                y[h * s + j] = dotq * scale;
            }
        }

        gated_rmsnorm(&mut y, &z, &w.ssm_norm, n_v, s, cfg.rms_norm_eps);
        quant::matvec_with_emu(w.out.ty, w.out.bytes, value_dim, d, &y, out, emu);
    }

    fn full_token(
        &self,
        w: &FullWeights<'_>,
        x: &[f32],
        pos: usize,
        kv_k: &mut [f32],
        kv_v: &mut [f32],
        out: &mut [f32],
        emu: bool,
    ) {
        let cfg = &self.cfg;
        let d = cfg.embedding_length;
        let hd = cfg.head_dim;
        let n_heads = cfg.head_count;
        let n_kv = cfg.head_count_kv;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();

        let mut qg = vec![0.0f32; q_dim * 2];
        let mut q = vec![0.0f32; q_dim];
        let mut gate = vec![0.0f32; q_dim];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        quant::matvec_with_emu(w.q.ty, w.q.bytes, d, q_dim * 2, x, &mut qg, emu);
        quant::matvec_with_emu(w.k.ty, w.k.bytes, d, kv_dim, x, &mut k, emu);
        quant::matvec_with_emu(w.v.ty, w.v.bytes, d, kv_dim, x, &mut v, emu);
        for h in 0..n_heads {
            let src = h * 2 * hd;
            q[h * hd..(h + 1) * hd].copy_from_slice(&qg[src..src + hd]);
            gate[h * hd..(h + 1) * hd].copy_from_slice(&qg[src + hd..src + 2 * hd]);
        }
        head_rmsnorm(&mut q, n_heads, hd, &w.q_norm, cfg.rms_norm_eps);
        head_rmsnorm(&mut k, n_kv, hd, &w.k_norm, cfg.rms_norm_eps);
        rope_neox(&mut q, n_heads, hd, cfg.rope_dim, pos, cfg.rope_freq_base);
        rope_neox(&mut k, n_kv, hd, cfg.rope_dim, pos, cfg.rope_freq_base);

        let dst = pos * kv_dim;
        kv_k[dst..dst + kv_dim].copy_from_slice(&k);
        kv_v[dst..dst + kv_dim].copy_from_slice(&v);

        let mut attn = vec![0.0f32; q_dim];
        let scale = 1.0 / (hd as f32).sqrt();
        let seq_len = pos + 1;
        for h in 0..n_heads {
            let kvh = (h * n_kv) / n_heads;
            let qh = &q[h * hd..(h + 1) * hd];
            let oh = &mut attn[h * hd..(h + 1) * hd];
            let mut m = f32::NEG_INFINITY;
            let mut denom = 0.0f32;
            for p in 0..seq_len {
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
                oh[j] *= inv * sigmoid(gate[h * hd + j]);
            }
        }
        quant::matvec_with_emu(w.out.ty, w.out.bytes, q_dim, d, &attn, out, emu);
    }
}

fn conv_silu(x: &mut [f32], weight: &[f32], state: &mut [f32], kernel: usize) {
    let channels = x.len();
    let hist = kernel - 1;
    debug_assert_eq!(weight.len(), channels * kernel);
    debug_assert_eq!(state.len(), channels * hist);
    for c in 0..channels {
        let mut acc = 0.0f32;
        for i in 0..hist {
            acc += state[c * hist + i] * weight[c * kernel + i];
        }
        acc += x[c] * weight[c * kernel + hist];
        let y = acc / (1.0 + (-acc).exp());
        for i in 0..hist.saturating_sub(1) {
            state[c * hist + i] = state[c * hist + i + 1];
        }
        if hist > 0 {
            state[c * hist + hist - 1] = x[c];
        }
        x[c] = y;
    }
}

fn l2_heads(x: &mut [f32], n_heads: usize, head_dim: usize, eps: f32) {
    for h in 0..n_heads {
        let s = &mut x[h * head_dim..(h + 1) * head_dim];
        let sum: f32 = s.iter().map(|v| v * v).sum();
        let scale = 1.0 / sum.sqrt().max(eps);
        for v in s.iter_mut() {
            *v *= scale;
        }
    }
}

fn gated_rmsnorm(y: &mut [f32], z: &[f32], weight: &[f32], n_heads: usize, head_dim: usize, eps: f32) {
    for h in 0..n_heads {
        let slice = &mut y[h * head_dim..(h + 1) * head_dim];
        let zs = &z[h * head_dim..(h + 1) * head_dim];
        let ss: f32 = slice.iter().map(|v| v * v).sum();
        let inv = 1.0 / (ss / head_dim as f32 + eps).sqrt();
        for i in 0..head_dim {
            let g = zs[i];
            slice[i] = slice[i] * inv * weight[i] * (g / (1.0 + (-g).exp()));
        }
    }
}

fn head_rmsnorm(x: &mut [f32], n_heads: usize, head_dim: usize, weight: &[f32], eps: f32) {
    for h in 0..n_heads {
        let slice = &mut x[h * head_dim..(h + 1) * head_dim];
        let ss: f32 = slice.iter().map(|v| v * v).sum();
        let inv = 1.0 / (ss / head_dim as f32 + eps).sqrt();
        for i in 0..head_dim {
            slice[i] *= inv * weight[i];
        }
    }
}

fn rope_neox(x: &mut [f32], n_heads: usize, head_dim: usize, rope_dim: usize, pos: usize, freq_base: f32) {
    let half = rope_dim / 2;
    let pos_f = pos as f32;
    let rope_dim_f = rope_dim as f32;
    for h in 0..n_heads {
        let xh = &mut x[h * head_dim..(h + 1) * head_dim];
        for i in 0..half {
            let inv_freq = freq_base.powf(-2.0 * (i as f32) / rope_dim_f);
            let theta = pos_f * inv_freq;
            let (s, c) = theta.sin_cos();
            let x0 = xh[i];
            let x1 = xh[i + half];
            xh[i] = x0 * c - x1 * s;
            xh[i + half] = x0 * s + x1 * c;
        }
    }
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

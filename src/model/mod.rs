//! Model architectures:
//! - `inkling`: Inkling-2-Mini (`inkling2_loop`) looped MoE architecture
//! - `llama`: Standard RoPE + GQA + SwiGLU Transformers (`llama`, `qwen2`, `qwen3`, `mistral`, `mistral3`, `smollm`, `phi3`)
//! - Unified dispatch (`ModelConfig`, `CpuModel`, `CpuState`) auto-selected from GGUF `general.architecture`

pub mod inkling;
pub mod kv_cache;
pub mod llama;
pub mod loop_ctrl;
pub mod qwen35;

use std::io;

use crate::config::Inkling2Config;
use crate::gguf::GgufFile;
use crate::mmap::MmapFile;
use crate::model::inkling::{ForwardOpts, Inkling2Model};
use crate::model::kv_cache::ModelState;
use crate::model::llama::{LlamaConfig, LlamaModel, LlamaState, SUPPORTED_LLAMA_ARCHS};
use crate::model::qwen35::{Qwen35Config, Qwen35Model, Qwen35State};

/// Architecture-agnostic model configuration detected from GGUF metadata.
#[derive(Debug, Clone)]
pub enum ModelConfig {
    Inkling2(Inkling2Config),
    Llama(LlamaConfig),
    Qwen35(Qwen35Config),
}

impl ModelConfig {
    pub fn from_gguf(gguf: &GgufFile) -> io::Result<Self> {
        let arch = gguf
            .metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if arch == "inkling2_loop" {
            Ok(Self::Inkling2(Inkling2Config::from_gguf(gguf)?))
        } else if arch == "qwen35" {
            Ok(Self::Qwen35(Qwen35Config::from_gguf(gguf)?))
        } else if LlamaConfig::supports_arch(arch) {
            Ok(Self::Llama(LlamaConfig::from_gguf(gguf)?))
        } else {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!(
                    "Unsupported GGUF architecture '{arch}'. Supported: inkling2_loop, qwen35, {}",
                    SUPPORTED_LLAMA_ARCHS.join(", ")
                ),
            ))
        }
    }

    pub fn arch(&self) -> &str {
        match self {
            Self::Inkling2(_) => "inkling2_loop",
            Self::Llama(c) => &c.arch,
            Self::Qwen35(c) => &c.arch,
        }
    }

    pub fn name(&self) -> &str {
        match self {
            Self::Inkling2(c) => &c.name,
            Self::Llama(c) => &c.name,
            Self::Qwen35(c) => &c.name,
        }
    }

    pub fn is_inkling(&self) -> bool {
        matches!(self, Self::Inkling2(_))
    }

    pub fn is_causal(&self) -> bool {
        match self {
            Self::Llama(c) => c.is_causal,
            _ => true,
        }
    }

    pub fn is_decision(&self) -> bool {
        match self {
            Self::Llama(c) => c.is_decision(),
            _ => false,
        }
    }

    pub fn llama(&self) -> Option<&LlamaConfig> {
        match self {
            Self::Llama(c) => Some(c),
            _ => None,
        }
    }

    pub fn context_length(&self) -> usize {
        match self {
            Self::Inkling2(c) => c.context_length,
            Self::Llama(c) => c.context_length,
            Self::Qwen35(c) => c.context_length,
        }
    }

    pub fn embedding_length(&self) -> usize {
        match self {
            Self::Inkling2(c) => c.embedding_length,
            Self::Llama(c) => c.embedding_length,
            Self::Qwen35(c) => c.embedding_length,
        }
    }

    pub fn vocab_size(&self) -> usize {
        match self {
            Self::Inkling2(c) => c.vocab_size,
            Self::Llama(c) => c.vocab_size,
            Self::Qwen35(c) => c.vocab_size,
        }
    }

    pub fn summary(&self) -> String {
        match self {
            Self::Inkling2(c) => format!(
                "inkling2_loop | d={} layers={} (visits={}) heads={}/{} vocab={} ctx={}",
                c.embedding_length,
                c.block_count,
                c.total_visits(),
                c.head_count.first().copied().unwrap_or(0),
                c.head_count_kv.first().copied().unwrap_or(0),
                c.vocab_size,
                c.context_length
            ),
            Self::Llama(c) => format!(
                "{} | d={} layers={} heads={}/{} hd={} ffn={} rope={}({:.0}{}) vocab={} ctx={} attn={}",
                c.arch,
                c.embedding_length,
                c.block_count,
                c.head_count,
                c.head_count_kv,
                c.head_dim,
                c.feed_forward_length,
                if c.rope_neox { "neox" } else { "norm" },
                c.rope_freq_base,
                match c.yarn() {
                    Some(y) => format!(" yarn/{:.0}", y.factor),
                    None => String::new(),
                },
                c.vocab_size,
                c.context_length,
                if c.is_causal { "causal" } else { "bidirectional" }
            ),
            Self::Qwen35(c) => format!(
                "qwen35 | d={} layers={} (interval={}) heads={}/{} hd={} ssm={}x{} ffn={} vocab={} ctx={}",
                c.embedding_length,
                c.block_count,
                c.full_attn_interval,
                c.head_count,
                c.head_count_kv,
                c.head_dim,
                c.ssm_n_v_heads,
                c.ssm_state_size,
                c.feed_forward_length,
                c.vocab_size,
                c.context_length
            ),
        }
    }
}

/// Architecture-agnostic CPU model.
pub enum CpuModel<'a> {
    Inkling2(Inkling2Model<'a>),
    Llama(LlamaModel<'a>),
    Qwen35(Qwen35Model<'a>),
}

/// Architecture-agnostic CPU state.
pub enum CpuState {
    Inkling2(ModelState),
    Llama(LlamaState),
    Qwen35(Qwen35State),
}

impl CpuState {
    pub fn pos(&self) -> usize {
        match self {
            Self::Inkling2(s) => s.pos,
            Self::Llama(s) => s.pos,
            Self::Qwen35(s) => s.pos,
        }
    }

    pub fn reset(&mut self) {
        match self {
            Self::Inkling2(s) => s.reset(),
            Self::Llama(s) => s.reset(),
            Self::Qwen35(s) => s.reset(),
        }
    }
}

impl<'a> CpuModel<'a> {
    pub fn load(cfg: ModelConfig, gguf: &GgufFile, mmap: &'a MmapFile) -> io::Result<Self> {
        match cfg {
            ModelConfig::Inkling2(c) => Ok(Self::Inkling2(Inkling2Model::load(c, gguf, mmap)?)),
            ModelConfig::Llama(c) => Ok(Self::Llama(LlamaModel::load(c, gguf, mmap)?)),
            ModelConfig::Qwen35(c) => Ok(Self::Qwen35(Qwen35Model::load(c, gguf, mmap)?)),
        }
    }

    pub fn new_state_with_max_ctx(&self, max_ctx: usize) -> CpuState {
        match self {
            Self::Inkling2(m) => CpuState::Inkling2(ModelState::with_max_ctx(&m.cfg, max_ctx)),
            Self::Llama(m) => CpuState::Llama(LlamaState::with_max_ctx(&m.cfg, max_ctx)),
            Self::Qwen35(m) => CpuState::Qwen35(Qwen35State::with_max_ctx(&m.cfg, max_ctx)),
        }
    }

    pub fn forward_token(
        &self,
        token_id: u32,
        state: &mut CpuState,
        compute_logits: bool,
        opts: ForwardOpts,
        trace: Option<&mut dyn FnMut(&str, usize, &[f32])>,
    ) -> Vec<f32> {
        match (self, state) {
            (Self::Inkling2(m), CpuState::Inkling2(s)) => {
                m.forward_token(token_id, s, compute_logits, opts, trace)
            }
            (Self::Llama(m), CpuState::Llama(s)) => {
                m.forward_token(token_id, s, compute_logits, opts, trace)
            }
            (Self::Qwen35(m), CpuState::Qwen35(s)) => {
                m.forward_token(token_id, s, compute_logits, opts, trace)
            }
            _ => panic!("CpuModel and CpuState architecture mismatch"),
        }
    }

    pub fn is_causal(&self) -> bool {
        match self {
            Self::Llama(m) => m.cfg.is_causal,
            _ => true,
        }
    }

    /// Full-sequence bidirectional forward for non-causal Llama/Mistral3 models.
    pub fn forward_sequence(
        &self,
        tokens: &[u32],
        opts: ForwardOpts,
        trace: Option<&mut dyn FnMut(&str, usize, &[f32])>,
    ) -> Vec<f32> {
        match self {
            Self::Llama(m) => m.forward_sequence(tokens, opts, trace),
            _ => panic!("forward_sequence is only implemented for non-causal Llama/Mistral3 models"),
        }
    }
}

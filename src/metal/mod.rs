//! Apple Silicon Metal GPU inference backends.
//!
//! Architecture:
//! - `device`: `MTLDevice`, `MTLCommandQueue`, precompiled `.metallib` (with runtime source
//!   fallback), and cached `MTLComputePipelineState`s for every GGML format & op.
//! - `buffers`: Zero-copy `mmap` weight binding (`newBufferWithBytesNoCopy`, 16 KB aligned),
//!   constant-buffer `IqGrids`, packed F32 weight arena, scratch activations, and per-visit
//!   ring/global KV + short-conv state buffers.
//! - `graph`: Inkling-2-Mini 48-visit looped MoE forward pass (`MetalModel`).
//! - `llama`: Standard RoPE + GQA + SwiGLU Transformer forward pass (`MetalLlamaModel`).
//! - Unified dispatch (`AnyMetalModel`, `AnyMetalState`) auto-selected from `ModelConfig`.

pub mod attention;
pub mod buffers;
pub mod device;
pub mod graph;
pub mod llama;
pub mod qwen35;
pub mod session;
pub mod spec;

use std::io;

pub use buffers::MetalState;
pub use device::MetalDevice;
pub use graph::MetalModel;
pub use llama::{MetalLlamaModel, MetalLlamaState};
pub use qwen35::{MetalQwen35Model, MetalQwen35State, Qwen35Journal};
pub use spec::{DraftFiles, MetalSpecModel, SpecOptions, SpecSession};
pub use session::{CachePlan, MetalSession, Session};

use crate::gguf::GgufFile;
use crate::mmap::MmapFile;
use crate::model::ModelConfig;

/// Architecture-agnostic Metal GPU model.
pub enum AnyMetalModel<'a> {
    Inkling2(MetalModel<'a>),
    Llama(MetalLlamaModel<'a>),
    Qwen35(MetalQwen35Model<'a>),
}

/// Tokens after a prompt's snapshot: enough for the `<|im_start|>assistant\n<think>\n` that the
/// next render of the same conversation may write differently.
pub const SNAPSHOT_TAIL: usize = 8;

/// Architecture-agnostic Metal GPU KV/recurrent state.
pub enum AnyMetalState {
    Inkling2(MetalState),
    Llama(MetalLlamaState),
    Qwen35(MetalQwen35State),
}

impl AnyMetalState {
    pub fn pos(&self) -> usize {
        match self {
            Self::Inkling2(s) => s.pos,
            Self::Llama(s) => s.pos,
            Self::Qwen35(s) => s.pos,
        }
    }

    pub fn max_ctx(&self) -> usize {
        match self {
            Self::Inkling2(s) => s.max_ctx,
            Self::Llama(s) => s.max_ctx,
            Self::Qwen35(s) => s.max_ctx,
        }
    }

    /// Positions `rewind` can go back to. Only Qwen 3.5 keeps any.
    pub fn snapshot_positions(&self) -> Vec<usize> {
        match self {
            Self::Qwen35(s) => s.snapshot_positions().collect(),
            _ => Vec::new(),
        }
    }

    pub fn rewind(&mut self, pos: usize) -> bool {
        match self {
            Self::Qwen35(s) => s.rewind(pos),
            _ => false,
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

impl<'a> AnyMetalModel<'a> {
    pub fn load(cfg: ModelConfig, gguf: &GgufFile, mmap: &'a MmapFile) -> io::Result<Self> {
        match cfg {
            ModelConfig::Inkling2(c) => Ok(Self::Inkling2(MetalModel::load(c, gguf, mmap)?)),
            ModelConfig::Llama(c) => Ok(Self::Llama(MetalLlamaModel::load(c, gguf, mmap)?)),
            ModelConfig::Qwen35(c) => Ok(Self::Qwen35(MetalQwen35Model::load(c, gguf, mmap)?)),
        }
    }

    pub fn dev(&self) -> &MetalDevice {
        match self {
            Self::Inkling2(m) => &m.dev,
            Self::Llama(m) => &m.dev,
            Self::Qwen35(m) => &m.dev,
        }
    }

    pub fn is_inkling(&self) -> bool {
        matches!(self, Self::Inkling2(_))
    }

    pub fn is_causal(&self) -> bool {
        match self {
            Self::Llama(m) => m.cfg.is_causal,
            _ => true,
        }
    }

    pub fn forward_bidirectional_traced<F>(
        &self,
        tokens: &[u32],
        state: &mut AnyMetalState,
        on_node: F,
    ) -> Vec<f32>
    where
        F: FnMut(&str, usize, &[f32]),
    {
        match (self, state) {
            (Self::Llama(m), AnyMetalState::Llama(s)) => {
                m.forward_bidirectional_traced(tokens, s, on_node)
            }
            _ => panic!("forward_bidirectional_traced requires a Llama/Mistral3 Metal model"),
        }
    }

    pub fn model_name(&self) -> &str {
        match self {
            Self::Inkling2(m) => &m.cfg.name,
            Self::Llama(m) => &m.cfg.name,
            Self::Qwen35(m) => &m.cfg.name,
        }
    }

    pub fn new_state_with_max_ctx(&self, max_ctx: usize) -> io::Result<AnyMetalState> {
        match self {
            Self::Inkling2(m) => Ok(AnyMetalState::Inkling2(
                m.new_state_with_max_ctx(max_ctx)?,
            )),
            Self::Llama(m) => Ok(AnyMetalState::Llama(
                m.new_state_with_max_ctx(max_ctx)?,
            )),
            Self::Qwen35(m) => Ok(AnyMetalState::Qwen35(
                m.new_state_with_max_ctx(max_ctx)?,
            )),
        }
    }

    /// `prefill` that leaves a snapshot `SNAPSHOT_TAIL` tokens before the end, so that a later
    /// prompt which differs only in how this one closes can go back to it.
    pub fn prefill_with_snapshot(
        &self,
        tokens: &[u32],
        state: &mut AnyMetalState,
    ) -> (Vec<f32>, MetalTokenStats) {
        if !matches!(self, Self::Qwen35(_)) || tokens.len() <= SNAPSHOT_TAIL {
            return self.prefill(tokens, state);
        }
        let (head, tail) = tokens.split_at(tokens.len() - SNAPSHOT_TAIL);
        let (_, first) = self.prefill(head, state);
        if let (Self::Qwen35(m), AnyMetalState::Qwen35(s)) = (self, &mut *state) {
            // Out of memory only costs the shortcut.
            if let Err(e) = m.snapshot(s) {
                eprintln!("warning: no rewind snapshot: {e}");
            }
        }
        let (logits, mut stats) = self.prefill(tail, state);
        stats.wall_ms += first.wall_ms;
        stats.gpu_ms += first.gpu_ms;
        stats.bytes_read += first.bytes_read;
        (logits, stats)
    }

    pub fn prefill(
        &self,
        tokens: &[u32],
        state: &mut AnyMetalState,
    ) -> (Vec<f32>, MetalTokenStats) {
        match (self, state) {
            (Self::Inkling2(m), AnyMetalState::Inkling2(s)) => m.prefill(tokens, s),
            (Self::Llama(m), AnyMetalState::Llama(s)) => m.prefill(tokens, s),
            (Self::Qwen35(m), AnyMetalState::Qwen35(s)) => m.prefill(tokens, s),
            _ => panic!("AnyMetalModel and AnyMetalState architecture mismatch"),
        }
    }

    pub fn forward_token(
        &self,
        token_id: u32,
        state: &mut AnyMetalState,
        compute_logits: bool,
    ) -> (Vec<f32>, MetalTokenStats) {
        match (self, state) {
            (Self::Inkling2(m), AnyMetalState::Inkling2(s)) => {
                m.forward_token(token_id, s, compute_logits)
            }
            (Self::Llama(m), AnyMetalState::Llama(s)) => {
                m.forward_token(token_id, s, compute_logits)
            }
            (Self::Qwen35(m), AnyMetalState::Qwen35(s)) => {
                m.forward_token(token_id, s, compute_logits)
            }
            _ => panic!("AnyMetalModel and AnyMetalState architecture mismatch"),
        }
    }

    pub fn forward_token_traced<F>(
        &self,
        token_id: u32,
        state: &mut AnyMetalState,
        compute_logits: bool,
        on_node: F,
    ) -> Vec<f32>
    where
        F: FnMut(&str, usize, &[f32]),
    {
        match (self, state) {
            (Self::Inkling2(m), AnyMetalState::Inkling2(s)) => {
                m.forward_token_traced(token_id, s, compute_logits, on_node)
            }
            (Self::Llama(m), AnyMetalState::Llama(s)) => {
                m.forward_token_traced(token_id, s, compute_logits, on_node)
            }
            (Self::Qwen35(m), AnyMetalState::Qwen35(s)) => {
                m.forward_token_traced(token_id, s, compute_logits, on_node)
            }
            _ => panic!("AnyMetalModel and AnyMetalState architecture mismatch"),
        }
    }
}

/// Peak unified memory bandwidth of the target Apple M2 MacBook Air (100 GB/s).
pub const M2_PEAK_BW_GBS: f64 = 100.0;

/// Per-token execution metrics collected by `MetalModel::forward_token`.
#[derive(Debug, Clone, Copy, Default)]
pub struct MetalTokenStats {
    /// End-to-end host wall time (commit -> waitUntilCompleted + logits copy), in milliseconds.
    pub wall_ms: f64,
    /// Pure GPU execution time (`GPUEndTime - GPUStartTime`), in milliseconds.
    pub gpu_ms: f64,
    /// Estimated total weight + KV bytes read from unified memory during this token step.
    pub bytes_read: u64,
}

impl MetalTokenStats {
    /// Effective memory bandwidth based on wall time (GB/s).
    pub fn wall_gb_s(&self) -> f64 {
        if self.wall_ms <= 0.0 {
            return 0.0;
        }
        (self.bytes_read as f64) / (self.wall_ms * 1e6)
    }

    /// Effective memory bandwidth based on pure GPU time (GB/s).
    pub fn gpu_gb_s(&self) -> f64 {
        if self.gpu_ms <= 0.0 {
            return 0.0;
        }
        (self.bytes_read as f64) / (self.gpu_ms * 1e6)
    }

    /// Percentage of M2 Air's default 100 GB/s peak bandwidth achieved (using GPU time if available).
    pub fn pct_peak(&self) -> f64 {
        self.pct_peak_of(M2_PEAK_BW_GBS)
    }

    /// Percentage of a configured peak memory bandwidth (`peak_bw_gbs`) achieved.
    pub fn pct_peak_of(&self, peak_bw_gbs: f64) -> f64 {
        if peak_bw_gbs <= 0.0 {
            return 0.0;
        }
        let bw = if self.gpu_ms > 0.0 {
            self.gpu_gb_s()
        } else {
            self.wall_gb_s()
        };
        (bw / peak_bw_gbs) * 100.0
    }
}

/// Computes `(p50, p95)` percentiles of a non-empty slice of `f64`.
pub fn percentiles(values: &[f64]) -> (f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0);
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let idx = |q: f64| -> usize {
        let pos = ((sorted.len() - 1) as f64 * q).round() as usize;
        pos.min(sorted.len() - 1)
    };
    (sorted[idx(0.50)], sorted[idx(0.95)])
}

//! Per-visit KV cache and short-convolution state for Inkling-2-Mini.
//!
//! Critical Inkling-2 architectural rule:
//! Although only 24 physical layers exist on disk, layers 6..18 execute **3 times** per token,
//! giving **48 logical layer visits**. Every single visit owns its own independent:
//! - K and V cache (so pass 2 of layer 6 does not overwrite pass 1's keys/values!)
//! - 4 causal short-convolution buffers (`k_sconv`, `v_sconv`, `attn_post_conv`, `ffn_post_conv`).
//!
//! In M4 (reference correctness), we store K/V as simple growing `Vec<f32>` per visit.
//! In M5, sliding-window visits will switch to fixed 1024-slot f16 ring buffers (~160 MB total).

use crate::config::Inkling2Config;
use crate::ops::conv::ShortConvState;

/// Mutable state owned by a single logical layer visit (0..48).
pub struct VisitState {
    pub kv_dim: usize,
    /// Flattened K history: `[seq_len, kv_dim]`.
    pub k_cache: Vec<f32>,
    /// Flattened V history: `[seq_len, kv_dim]`.
    pub v_cache: Vec<f32>,
    pub seq_len: usize,

    pub k_sconv: ShortConvState,
    pub v_sconv: ShortConvState,
    pub attn_post_conv: ShortConvState,
    pub ffn_post_conv: ShortConvState,
}

impl VisitState {
    pub fn new(d_model: usize, kv_dim: usize, conv_k: usize) -> Self {
        Self {
            kv_dim,
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            seq_len: 0,
            k_sconv: ShortConvState::new(kv_dim, conv_k),
            v_sconv: ShortConvState::new(kv_dim, conv_k),
            attn_post_conv: ShortConvState::new(d_model, conv_k),
            ffn_post_conv: ShortConvState::new(d_model, conv_k),
        }
    }

    pub fn append_kv(&mut self, k: &[f32], v: &[f32]) {
        debug_assert_eq!(k.len(), self.kv_dim);
        debug_assert_eq!(v.len(), self.kv_dim);
        self.k_cache.extend_from_slice(k);
        self.v_cache.extend_from_slice(v);
        self.seq_len += 1;
    }

    pub fn reset(&mut self) {
        self.k_cache.clear();
        self.v_cache.clear();
        self.seq_len = 0;
        self.k_sconv.reset();
        self.v_sconv.reset();
        self.attn_post_conv.reset();
        self.ffn_post_conv.reset();
    }
}

/// Complete recurrent + KV state across all 48 visits for one sequence.
pub struct ModelState {
    pub visits: Vec<VisitState>,
    pub pos: usize,
}

impl ModelState {
    pub fn new(cfg: &Inkling2Config) -> Self {
        let total = cfg.total_visits();
        let kv_dim = cfg.head_count_kv[0] * cfg.head_dim;
        let visits = (0..total)
            .map(|_| VisitState::new(cfg.embedding_length, kv_dim, cfg.shortconv_l_cache))
            .collect();
        Self { visits, pos: 0 }
    }

    pub fn reset(&mut self) {
        for v in &mut self.visits {
            v.reset();
        }
        self.pos = 0;
    }
}

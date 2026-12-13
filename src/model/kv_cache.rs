//! Per-visit KV cache and short-convolution state for Inkling-2-Mini.
//!
//! Critical Inkling-2 architectural rule:
//! Although only 24 physical layers exist on disk, layers 6..18 execute **3 times** per token,
//! giving **48 logical layer visits**. Every single visit owns its own independent:
//! - K and V cache (so pass 2 of layer 6 does not overwrite pass 1's keys/values!)
//!   - **40 local visits** (sliding window 1,024): fixed-capacity `KvStore::Ring` storing
//!     `(k, v, abs_pos)` so relative-position distances survive wrap-around past 1,024.
//!   - **8 global visits** (layers 5 & 23 once, layers 11 & 17 × 3 passes): `KvStore::Grow`
//!     pre-allocated to `max_ctx`.
//! - 4 causal short-convolution buffers (`k_sconv`, `v_sconv`, `attn_post_conv`, `ffn_post_conv`).

use crate::config::Inkling2Config;
use crate::ops::conv::ShortConvState;

/// Default pre-allocated context capacity for the 8 global KV caches (~268 MB f32 at 4096).
pub const DEFAULT_MAX_CTX: usize = 4096;

/// Storage backing a single visit's K/V history, together with each entry's absolute position.
#[derive(Clone)]
pub enum KvStore {
    /// Fixed-capacity circular buffer for sliding-window local visits (`cap = 1024`).
    ///
    /// Window semantics: at `pos = 1023`, the ring holds `abs_pos = 0..=1023` (1,024 tokens
    /// including the current token, distances `1023..=0`). At `pos = 1024`, slot 0 (`abs_pos = 0`)
    /// is overwritten by `abs_pos = 1024`, so the ring holds `1..=1024` (still 1,024 tokens,
    /// distances `1023..=0`).
    Ring {
        cap: usize,
        kv_dim: usize,
        k: Vec<f32>,
        v: Vec<f32>,
        abs_pos: Vec<usize>,
        /// Next write slot in `0..cap`.
        head: usize,
        /// Number of valid entries currently in the ring (`0..=cap`).
        len: usize,
    },
    /// Unbounded (pre-allocated) store for global attention visits.
    Grow {
        kv_dim: usize,
        k: Vec<f32>,
        v: Vec<f32>,
        abs_pos: Vec<usize>,
    },
}

impl KvStore {
    pub fn new_ring(cap: usize, kv_dim: usize) -> Self {
        Self::Ring {
            cap,
            kv_dim,
            k: vec![0.0f32; cap * kv_dim],
            v: vec![0.0f32; cap * kv_dim],
            abs_pos: vec![0usize; cap],
            head: 0,
            len: 0,
        }
    }

    pub fn new_grow(max_ctx: usize, kv_dim: usize) -> Self {
        Self::Grow {
            kv_dim,
            k: Vec::with_capacity(max_ctx * kv_dim),
            v: Vec::with_capacity(max_ctx * kv_dim),
            abs_pos: Vec::with_capacity(max_ctx),
        }
    }

    pub fn len(&self) -> usize {
        match self {
            KvStore::Ring { len, .. } => *len,
            KvStore::Grow { abs_pos, .. } => abs_pos.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn is_ring(&self) -> bool {
        matches!(self, KvStore::Ring { .. })
    }

    pub fn append(&mut self, k_vec: &[f32], v_vec: &[f32], pos: usize) {
        match self {
            KvStore::Ring {
                cap,
                kv_dim,
                k,
                v,
                abs_pos,
                head,
                len,
            } => {
                debug_assert_eq!(k_vec.len(), *kv_dim);
                debug_assert_eq!(v_vec.len(), *kv_dim);
                let slot = *head;
                let off = slot * *kv_dim;
                k[off..off + *kv_dim].copy_from_slice(k_vec);
                v[off..off + *kv_dim].copy_from_slice(v_vec);
                abs_pos[slot] = pos;
                *head = (slot + 1) % *cap;
                if *len < *cap {
                    *len += 1;
                }
            }
            KvStore::Grow {
                kv_dim,
                k,
                v,
                abs_pos,
            } => {
                debug_assert_eq!(k_vec.len(), *kv_dim);
                debug_assert_eq!(v_vec.len(), *kv_dim);
                k.extend_from_slice(k_vec);
                v.extend_from_slice(v_vec);
                abs_pos.push(pos);
            }
        }
    }

    pub fn reset(&mut self) {
        match self {
            KvStore::Ring { head, len, .. } => {
                *head = 0;
                *len = 0;
            }
            KvStore::Grow { k, v, abs_pos, .. } => {
                k.clear();
                v.clear();
                abs_pos.clear();
            }
        }
    }

    /// Iterates over valid `(k_slice, v_slice, abs_pos)` entries in chronological order
    /// (oldest to newest), preserving exact summation order across ring wrap-around.
    pub fn iter(&self) -> KvIter<'_> {
        KvIter {
            store: self,
            idx: 0,
            len: self.len(),
        }
    }
}

/// Chronological iterator over `(k, v, abs_pos)` entries in a `KvStore`.
#[derive(Clone)]
pub struct KvIter<'a> {
    store: &'a KvStore,
    idx: usize,
    len: usize,
}

impl<'a> Iterator for KvIter<'a> {
    type Item = (&'a [f32], &'a [f32], usize);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.idx >= self.len {
            return None;
        }
        let i = self.idx;
        self.idx += 1;
        match self.store {
            KvStore::Ring {
                cap,
                kv_dim,
                k,
                v,
                abs_pos,
                head,
                len,
            } => {
                let slot = if *len < *cap { i } else { (*head + i) % *cap };
                let off = slot * *kv_dim;
                Some((&k[off..off + *kv_dim], &v[off..off + *kv_dim], abs_pos[slot]))
            }
            KvStore::Grow {
                kv_dim,
                k,
                v,
                abs_pos,
            } => {
                let off = i * *kv_dim;
                Some((&k[off..off + *kv_dim], &v[off..off + *kv_dim], abs_pos[i]))
            }
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.len - self.idx;
        (rem, Some(rem))
    }
}

impl<'a> ExactSizeIterator for KvIter<'a> {}

/// Mutable state owned by a single logical layer visit (0..48).
#[derive(Clone)]
pub struct VisitState {
    pub kv_dim: usize,
    pub kv: KvStore,

    pub k_sconv: ShortConvState,
    pub v_sconv: ShortConvState,
    pub attn_post_conv: ShortConvState,
    pub ffn_post_conv: ShortConvState,
}

impl VisitState {
    pub fn new(
        d_model: usize,
        kv_dim: usize,
        conv_k: usize,
        is_local: bool,
        sliding_window: usize,
        max_ctx: usize,
    ) -> Self {
        let kv = if is_local {
            KvStore::new_ring(sliding_window, kv_dim)
        } else {
            KvStore::new_grow(max_ctx, kv_dim)
        };
        Self {
            kv_dim,
            kv,
            k_sconv: ShortConvState::new(kv_dim, conv_k),
            v_sconv: ShortConvState::new(kv_dim, conv_k),
            attn_post_conv: ShortConvState::new(d_model, conv_k),
            ffn_post_conv: ShortConvState::new(d_model, conv_k),
        }
    }

    pub fn append_kv(&mut self, k: &[f32], v: &[f32], abs_pos: usize) {
        self.kv.append(k, v, abs_pos);
    }

    pub fn reset(&mut self) {
        self.kv.reset();
        self.k_sconv.reset();
        self.v_sconv.reset();
        self.attn_post_conv.reset();
        self.ffn_post_conv.reset();
    }
}

/// Complete recurrent + KV state across all 48 visits for one sequence.
#[derive(Clone)]
pub struct ModelState {
    pub visits: Vec<VisitState>,
    pub pos: usize,
}

impl ModelState {
    pub fn new(cfg: &Inkling2Config) -> Self {
        Self::with_max_ctx(cfg, DEFAULT_MAX_CTX.min(cfg.context_length))
    }

    pub fn with_max_ctx(cfg: &Inkling2Config, max_ctx: usize) -> Self {
        let schedule = cfg.execution_schedule();
        let kv_dim = cfg.head_count_kv[0] * cfg.head_dim;
        let visits = schedule
            .iter()
            .map(|&(phys_l, _pass)| {
                let is_local = cfg.sliding_window_pattern[phys_l];
                VisitState::new(
                    cfg.embedding_length,
                    kv_dim,
                    cfg.shortconv_l_cache,
                    is_local,
                    cfg.sliding_window,
                    max_ctx,
                )
            })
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_buffer_boundary_1023_1024_1025() {
        let cap = 1024;
        let kv_dim = 4;
        let mut ring = KvStore::new_ring(cap, kv_dim);

        for pos in 0..=1025usize {
            let k = [pos as f32; 4];
            let v = [(pos as f32) * 2.0; 4];
            ring.append(&k, &v, pos);

            if pos == 1023 {
                assert_eq!(ring.len(), 1024);
                let positions: Vec<usize> = ring.iter().map(|(_, _, p)| p).collect();
                assert_eq!(positions.first(), Some(&0));
                assert_eq!(positions.last(), Some(&1023));
                assert_eq!(pos - positions[0], 1023);
                assert_eq!(pos - positions[1023], 0);
            } else if pos == 1024 {
                assert_eq!(ring.len(), 1024);
                let positions: Vec<usize> = ring.iter().map(|(_, _, p)| p).collect();
                assert_eq!(positions.first(), Some(&1));
                assert_eq!(positions.last(), Some(&1024));
                assert_eq!(pos - positions[0], 1023);
                assert_eq!(pos - positions[1023], 0);
            } else if pos == 1025 {
                assert_eq!(ring.len(), 1024);
                let positions: Vec<usize> = ring.iter().map(|(_, _, p)| p).collect();
                assert_eq!(positions.first(), Some(&2));
                assert_eq!(positions.last(), Some(&1025));
                assert_eq!(pos - positions[0], 1023);
                assert_eq!(pos - positions[1023], 0);
            }
        }
    }
}

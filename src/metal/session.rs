//! A Metal KV state together with the tokens in it, for prefix reuse across turns and requests.

use super::{AnyMetalModel, AnyMetalState, MetalTokenStats};

/// How a whole prompt gets into the KV cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CachePlan {
    /// The first `reused` tokens are already cached; prefill the rest.
    Extend { reused: usize },
    /// Reset and prefill everything.
    Restart,
}

impl CachePlan {
    /// Extends only when `cached` is a non-empty, strictly shorter, exact prefix of `prompt`.
    pub fn new(cached: &[u32], prompt: &[u32]) -> Self {
        if !cached.is_empty() && cached.len() < prompt.len() && prompt.starts_with(cached) {
            Self::Extend {
                reused: cached.len(),
            }
        } else {
            Self::Restart
        }
    }

    pub fn reused(self) -> usize {
        match self {
            Self::Extend { reused } => reused,
            Self::Restart => 0,
        }
    }
}

/// `state.pos() == cached.len()` holds after every method. Bidirectional models are the
/// exception (their pass rewrites the whole sequence), and `plan` then restarts.
pub struct MetalSession {
    state: AnyMetalState,
    cached: Vec<u32>,
}

impl MetalSession {
    pub fn new(state: AnyMetalState) -> Self {
        Self {
            state,
            cached: Vec::new(),
        }
    }

    pub fn pos(&self) -> usize {
        self.state.pos()
    }

    pub fn max_ctx(&self) -> usize {
        self.state.max_ctx()
    }

    /// Changes nothing, so a caller can still refuse the prompt.
    pub fn plan(&self, prompt: &[u32]) -> CachePlan {
        if self.state.pos() != self.cached.len() {
            return CachePlan::Restart;
        }
        CachePlan::new(&self.cached, prompt)
    }

    pub fn apply(&mut self, plan: CachePlan) {
        if plan == CachePlan::Restart {
            self.reset();
        }
    }

    pub fn reset(&mut self) {
        self.state.reset();
        self.cached.clear();
    }

    pub fn prefill(
        &mut self,
        model: &AnyMetalModel,
        tokens: &[u32],
    ) -> (Vec<f32>, MetalTokenStats) {
        let out = model.prefill(tokens, &mut self.state);
        self.cached.extend_from_slice(tokens);
        self.check(model);
        out
    }

    pub fn forward(&mut self, model: &AnyMetalModel, token: u32) -> (Vec<f32>, MetalTokenStats) {
        let out = model.forward_token(token, &mut self.state, true);
        self.cached.push(token);
        self.check(model);
        out
    }

    fn check(&self, model: &AnyMetalModel) {
        debug_assert!(!model.is_causal() || self.state.pos() == self.cached.len());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extends_only_a_strict_exact_prefix() {
        let extend = |cached: &[u32], prompt: &[u32]| CachePlan::new(cached, prompt).reused();
        assert_eq!(extend(&[1, 2], &[1, 2, 3]), 2);
        assert_eq!(extend(&[], &[1, 2]), 0);
        assert_eq!(extend(&[1, 2], &[1, 2]), 0);
        assert_eq!(extend(&[1, 2, 3], &[1, 2]), 0);
        assert_eq!(extend(&[1, 9], &[1, 2, 3]), 0);
        assert_eq!(
            CachePlan::new(&[1], &[1, 2]),
            CachePlan::Extend { reused: 1 }
        );
    }
}

//! A Metal KV state together with the tokens in it, for prefix reuse across turns and requests.

use std::convert::Infallible;
use std::io;
use std::ops::ControlFlow;

use super::{AnyMetalModel, AnyMetalState, MetalTokenStats, SpecOptions, SpecSession};
use crate::chat::StopCriteria;
use crate::generation::{generate, DecodeParams, Forward, Generation, StopCheck, StopText};
use crate::sampler::Sampler;
use crate::speculative::SpecStats;

/// How a whole prompt gets into the KV cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CachePlan {
    /// The first `reused` tokens are already cached; prefill the rest.
    Extend { reused: usize },
    /// Go back to a snapshot, then prefill from there.
    Rewind { reused: usize },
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

    /// `new`, falling back to the latest of `snapshots` whose tokens the prompt repeats.
    pub fn with_snapshots(cached: &[u32], prompt: &[u32], snapshots: &[usize]) -> Self {
        let plan = Self::new(cached, prompt);
        if plan != Self::Restart {
            return plan;
        }
        let usable = |&p: &usize| p < prompt.len() && cached.get(..p) == Some(&prompt[..p]);
        match snapshots.iter().copied().filter(usable).max() {
            Some(reused) => Self::Rewind { reused },
            None => Self::Restart,
        }
    }

    pub fn reused(self) -> usize {
        match self {
            Self::Extend { reused } | Self::Rewind { reused } => reused,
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
        CachePlan::with_snapshots(&self.cached, prompt, &self.state.snapshot_positions())
    }

    pub fn apply(&mut self, plan: CachePlan) {
        match plan {
            CachePlan::Extend { .. } => {}
            CachePlan::Rewind { reused } => {
                assert!(self.state.rewind(reused), "planned a missing snapshot");
                self.cached.truncate(reused);
            }
            CachePlan::Restart => self.reset(),
        }
    }

    /// Runs a throwaway pass so the first request does not pay for making the weights resident
    /// (several seconds for a multi-GB model). Leaves the session empty.
    pub fn warm_up(&mut self, model: &AnyMetalModel) {
        model.prefill(&[0, 0], &mut self.state);
        self.reset();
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
        let out = model.prefill_with_snapshot(tokens, &mut self.state);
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

/// What `--serve` and `--repl` talk to: a plain session, or a speculative one.
pub enum Session<'m, 'a> {
    Plain {
        model: &'m AnyMetalModel<'a>,
        session: MetalSession,
    },
    Spec(Box<SpecSession<'m, 'a>>),
}

impl<'m, 'a> Session<'m, 'a> {
    /// Speculative when `options` ask for it; `draft` is the model they name, already loaded.
    pub fn new(
        model: &'m AnyMetalModel<'a>,
        draft: Option<&'m AnyMetalModel<'a>>,
        options: &SpecOptions,
        max_ctx: usize,
    ) -> io::Result<Self> {
        if options.enabled() {
            let session = SpecSession::new(model, draft, options, max_ctx)?;
            return Ok(Self::Spec(Box::new(session)));
        }
        Ok(Self::Plain {
            model,
            session: MetalSession::new(model.new_state_with_max_ctx(max_ctx)?),
        })
    }

    pub fn pos(&self) -> usize {
        match self {
            Self::Plain { session, .. } => session.pos(),
            Self::Spec(session) => session.pos(),
        }
    }

    pub fn max_ctx(&self) -> usize {
        match self {
            Self::Plain { session, .. } => session.max_ctx(),
            Self::Spec(session) => session.max_ctx(),
        }
    }

    pub fn plan(&self, prompt: &[u32]) -> CachePlan {
        match self {
            Self::Plain { session, .. } => session.plan(prompt),
            Self::Spec(session) => session.plan(prompt),
        }
    }

    pub fn apply(&mut self, plan: CachePlan) {
        match self {
            Self::Plain { session, .. } => session.apply(plan),
            Self::Spec(session) => session.apply(plan),
        }
    }

    pub fn reset(&mut self) {
        match self {
            Self::Plain { session, .. } => session.reset(),
            Self::Spec(session) => session.reset(),
        }
    }

    pub fn warm_up(&mut self) {
        match self {
            Self::Plain { model, session } => session.warm_up(model),
            Self::Spec(session) => session.warm_up(),
        }
    }

    pub fn prefill(&mut self, tokens: &[u32]) -> (Vec<f32>, MetalTokenStats) {
        match self {
            Self::Plain { model, session } => session.prefill(model, tokens),
            Self::Spec(session) => session.prefill(tokens),
        }
    }

    /// Replies to the prompt just prefilled. `logits` is what `prefill` returned and `history` the
    /// sampler's view of the conversation, which grows by the reply.
    #[allow(clippy::too_many_arguments)]
    pub fn generate(
        &mut self,
        sampler: &mut Sampler,
        stop: &StopCriteria,
        max_tokens: usize,
        mut logits: Vec<f32>,
        history: &mut Vec<u32>,
        decode: impl Fn(&[u32]) -> String,
        on_token: impl FnMut(u32, &str) -> ControlFlow<()>,
    ) -> (Generation, Option<SpecStats>) {
        match self {
            Self::Plain { model, session } => {
                let params = DecodeParams {
                    sampler,
                    stop,
                    max_tokens,
                    stop_check: StopCheck::AfterEmit,
                    stop_text: StopText::Pieces,
                };
                let Ok(run) = generate(
                    params,
                    &mut logits,
                    history,
                    decode,
                    |id, logits| {
                        if session.pos() + 1 >= session.max_ctx() {
                            return Ok::<_, Infallible>(Forward::ContextFull);
                        }
                        *logits = session.forward(model, id).0;
                        Ok(Forward::Done)
                    },
                    on_token,
                );
                (run, None)
            }
            Self::Spec(session) => {
                let (run, stats) = session.generate(sampler, stop, max_tokens, &logits, decode, on_token);
                history.extend_from_slice(&run.ids);
                (run, Some(stats))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewinds_to_the_latest_snapshot_the_prompt_repeats() {
        let plan = |prompt: &[u32]| CachePlan::with_snapshots(&[1, 2, 3, 4, 5], prompt, &[2, 4]);
        assert_eq!(plan(&[1, 2, 3, 4, 5, 6]), CachePlan::Extend { reused: 5 });
        assert_eq!(plan(&[1, 2, 3, 4, 9]), CachePlan::Rewind { reused: 4 });
        assert_eq!(plan(&[1, 2, 3, 9, 9]), CachePlan::Rewind { reused: 2 });
        // Something must be left to prefill.
        assert_eq!(plan(&[1, 2, 3, 4]), CachePlan::Rewind { reused: 2 });
        assert_eq!(plan(&[9, 2, 3, 4, 5]), CachePlan::Restart);
    }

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

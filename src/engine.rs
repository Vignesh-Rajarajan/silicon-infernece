//! High-level CPU generation engines wrapping `Inkling2Model` (`Engine`) and architecture-agnostic
//! `CpuModel` (`AnyCpuEngine`), `Tokenizer`, `Sampler`, and `StopCriteria`.

use std::convert::Infallible;
use std::ops::ControlFlow;
use std::time::Instant;

use crate::chat::StopCriteria;
use crate::generation::{generate, DecodeParams, FinishReason, Forward, StopCheck, StopText};
use crate::model::inkling::{ForwardOpts, Inkling2Model};
use crate::model::kv_cache::{ModelState, DEFAULT_MAX_CTX};
use crate::model::{CpuModel, CpuState};
use crate::sampler::Sampler;
use crate::tokenizer::Tokenizer;

/// Per-generation timing and token-count summary.
#[derive(Debug, Clone, Copy, Default)]
pub struct GenerateStats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    /// Number of forward passes actually executed during decode (may be `generated_tokens - 1`
    /// since the final sampled token does not need another forward pass).
    pub decode_forward_steps: usize,
    pub finish: FinishReason,
}

impl GenerateStats {
    pub fn prefill_tok_per_s(&self) -> f64 {
        if self.prefill_ms <= 0.0 {
            0.0
        } else {
            self.prompt_tokens as f64 / (self.prefill_ms / 1000.0)
        }
    }

    pub fn decode_ms_per_tok(&self) -> f64 {
        if self.decode_forward_steps == 0 {
            0.0
        } else {
            self.decode_ms / self.decode_forward_steps as f64
        }
    }

    pub fn decode_tok_per_s(&self) -> f64 {
        let ms = self.decode_ms_per_tok();
        if ms <= 0.0 {
            0.0
        } else {
            1000.0 / ms
        }
    }
}

/// Stateful single-sequence CPU inference engine for `Inkling2Model`.
pub struct Engine<'a> {
    pub model: &'a Inkling2Model<'a>,
    pub tok: &'a Tokenizer,
    pub state: ModelState,
    pub opts: ForwardOpts,
    pub last_logits: Vec<f32>,
    pub history: Vec<u32>,
    max_ctx: usize,
}

impl<'a> Engine<'a> {
    pub fn new(model: &'a Inkling2Model<'a>, tok: &'a Tokenizer, opts: ForwardOpts) -> Self {
        let state = ModelState::new(&model.cfg);
        let max_ctx = DEFAULT_MAX_CTX.min(model.cfg.context_length);
        Self {
            model,
            tok,
            state,
            opts,
            last_logits: Vec::new(),
            history: Vec::new(),
            max_ctx,
        }
    }

    pub fn with_max_ctx(
        model: &'a Inkling2Model<'a>,
        tok: &'a Tokenizer,
        opts: ForwardOpts,
        max_ctx: usize,
    ) -> Self {
        let state = ModelState::with_max_ctx(&model.cfg, max_ctx);
        Self {
            model,
            tok,
            state,
            opts,
            last_logits: Vec::new(),
            history: Vec::new(),
            max_ctx,
        }
    }

    pub fn reset(&mut self) {
        self.state.reset();
        self.last_logits.clear();
        self.history.clear();
    }

    /// Prefills a slice of prompt tokens, computing full vocabulary logits only on the final
    /// token, and returns a slice of those logits.
    pub fn prefill(&mut self, tokens: &[u32]) -> &[f32] {
        assert!(!tokens.is_empty(), "prefill requires at least 1 token");
        for (i, &tid) in tokens.iter().enumerate() {
            let is_last = i + 1 == tokens.len();
            let logits = self
                .model
                .forward_token(tid, &mut self.state, is_last, self.opts, None);
            self.history.push(tid);
            if is_last {
                self.last_logits = logits;
            }
        }
        &self.last_logits
    }

    /// Samples the next token from `self.last_logits`, feeds it through the model to update
    /// `self.last_logits`, and returns the sampled token ID.
    pub fn step(&mut self, sampler: &mut Sampler) -> u32 {
        assert!(
            !self.last_logits.is_empty(),
            "Engine::step called before prefill"
        );
        let next_tok = sampler.sample(&self.last_logits, &self.history);
        self.history.push(next_tok);
        self.last_logits =
            self.model
                .forward_token(next_tok, &mut self.state, true, self.opts, None);
        next_tok
    }

    /// Encodes `prompt`, runs prefill, and streams up to `max_new` generated tokens to
    /// `on_token(token_id, decoded_piece)`, stopping early on any token or string in `stop`.
    pub fn generate<F>(
        &mut self,
        prompt: &str,
        max_new: usize,
        sampler: &mut Sampler,
        stop: &StopCriteria,
        mut on_token: F,
    ) -> GenerateStats
    where
        F: FnMut(u32, &str),
    {
        self.reset();
        let prompt_ids = self.tok.encode(prompt);
        if prompt_ids.is_empty() {
            return GenerateStats::default();
        }

        let t_prefill = Instant::now();
        self.prefill(&prompt_ids);
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let max_ctx = self.max_ctx;
        let mut decode_ms = 0.0f64;
        let (model, state, opts, tok) = (self.model, &mut self.state, self.opts, self.tok);
        let params = DecodeParams {
            sampler,
            stop,
            max_tokens: max_new,
            stop_check: StopCheck::BeforeEmit,
            stop_text: StopText::Pieces,
        };
        let Ok(run) = generate(
            params,
            &mut self.last_logits,
            &mut self.history,
            |ids| tok.decode(ids),
            |id, logits| {
                if state.pos >= max_ctx {
                    return Ok::<_, Infallible>(Forward::ContextFull);
                }
                let t_step = Instant::now();
                *logits = model.forward_token(id, state, true, opts, None);
                decode_ms += t_step.elapsed().as_secs_f64() * 1000.0;
                Ok(Forward::Done)
            },
            |id, piece| {
                on_token(id, piece);
                ControlFlow::Continue(())
            },
        );

        GenerateStats {
            prompt_tokens: prompt_ids.len(),
            generated_tokens: run.ids.len(),
            prefill_ms,
            decode_ms,
            decode_forward_steps: run.forwards,
            finish: run.finish,
        }
    }
}

/// Architecture-agnostic stateful CPU inference engine (`inkling2_loop`, `llama`, `qwen2`, `qwen3`, `mistral`, ...).
pub struct AnyCpuEngine<'a> {
    pub model: &'a CpuModel<'a>,
    pub tok: &'a Tokenizer,
    pub state: CpuState,
    pub opts: ForwardOpts,
    pub last_logits: Vec<f32>,
    pub history: Vec<u32>,
    max_ctx: usize,
}

impl<'a> AnyCpuEngine<'a> {
    pub fn with_max_ctx(
        model: &'a CpuModel<'a>,
        tok: &'a Tokenizer,
        opts: ForwardOpts,
        max_ctx: usize,
    ) -> Self {
        let state = model.new_state_with_max_ctx(max_ctx);
        // Llama and Qwen states clamp the request; Inkling's state has no limit of its own.
        let max_ctx = match &state {
            CpuState::Inkling2(_) => max_ctx,
            CpuState::Llama(s) => s.max_ctx,
            CpuState::Qwen35(s) => s.max_ctx,
        };
        Self {
            model,
            tok,
            state,
            opts,
            last_logits: Vec::new(),
            history: Vec::new(),
            max_ctx,
        }
    }

    /// Tokens the sequence may hold; a prompt must not exceed it.
    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    pub fn reset(&mut self) {
        self.state.reset();
        self.last_logits.clear();
        self.history.clear();
    }

    pub fn prefill(&mut self, tokens: &[u32]) -> &[f32] {
        assert!(!tokens.is_empty(), "prefill requires at least 1 token");
        for (i, &tid) in tokens.iter().enumerate() {
            let is_last = i + 1 == tokens.len();
            let logits = self
                .model
                .forward_token(tid, &mut self.state, is_last, self.opts, None);
            self.history.push(tid);
            if is_last {
                self.last_logits = logits;
            }
        }
        &self.last_logits
    }

    pub fn generate_ids<F>(
        &mut self,
        prompt_ids: &[u32],
        max_new: usize,
        sampler: &mut Sampler,
        stop: &StopCriteria,
        mut on_token: F,
    ) -> GenerateStats
    where
        F: FnMut(u32, &str),
    {
        self.reset();
        if prompt_ids.is_empty() {
            return GenerateStats::default();
        }

        let t_prefill = Instant::now();
        self.prefill(prompt_ids);
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let max_ctx = self.max_ctx;
        let mut decode_ms = 0.0f64;
        let (model, state, opts, tok) = (self.model, &mut self.state, self.opts, self.tok);
        let params = DecodeParams {
            sampler,
            stop,
            max_tokens: max_new,
            stop_check: StopCheck::BeforeEmit,
            stop_text: StopText::Pieces,
        };
        let Ok(run) = generate(
            params,
            &mut self.last_logits,
            &mut self.history,
            |ids| tok.decode(ids),
            |id, logits| {
                if state.pos() >= max_ctx {
                    return Ok::<_, Infallible>(Forward::ContextFull);
                }
                let t_step = Instant::now();
                *logits = model.forward_token(id, state, true, opts, None);
                decode_ms += t_step.elapsed().as_secs_f64() * 1000.0;
                Ok(Forward::Done)
            },
            |id, piece| {
                on_token(id, piece);
                ControlFlow::Continue(())
            },
        );

        GenerateStats {
            prompt_tokens: prompt_ids.len(),
            generated_tokens: run.ids.len(),
            prefill_ms,
            decode_ms,
            decode_forward_steps: run.forwards,
            finish: run.finish,
        }
    }
}

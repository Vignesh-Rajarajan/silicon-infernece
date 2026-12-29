//! `SpecModel` over a Qwen 3.5 Metal model.

use std::io;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};

use super::{
    AnyMetalModel, CachePlan, MetalQwen35Model, MetalQwen35State, MetalTokenStats, Qwen35Journal,
    SNAPSHOT_TAIL,
};
use crate::chat::StopCriteria;
use crate::generation::Generation;
use crate::gguf::GgufFile;
use crate::mmap::MmapFile;
use crate::model::ModelConfig;
use crate::sampler::Sampler;
use crate::speculative::{
    generate_speculative, Adaptive, NgramLookup, SpecModel, SpecParams, SpecStats, HIT_RATE_PRIOR,
};

/// What `--draft-*` asked for.
#[derive(Debug, Clone)]
pub struct SpecOptions {
    pub draft_model: Option<PathBuf>,
    /// Draft tokens per round.
    pub k: usize,
    pub adaptive: bool,
    /// Length of the n-gram to copy after.
    pub ngram: Option<usize>,
}

impl SpecOptions {
    pub fn enabled(&self) -> bool {
        self.draft_model.is_some() || self.ngram.is_some()
    }
}

/// The draft model's file, kept open for as long as the model loaded from it.
pub struct DraftFiles {
    gguf: GgufFile,
    mmap: MmapFile,
}

impl DraftFiles {
    pub fn open(path: &Path, target: &GgufFile) -> io::Result<Self> {
        let gguf = GgufFile::open(path, true)?;
        check_same_vocabulary(target, &gguf)?;
        let mmap = MmapFile::open(path)?;
        Ok(Self { gguf, mmap })
    }

    pub fn load(&self) -> io::Result<AnyMetalModel<'_>> {
        AnyMetalModel::load(ModelConfig::from_gguf(&self.gguf)?, &self.gguf, &self.mmap)
    }
}

pub struct MetalSpecModel<'m, 'a> {
    model: &'m MetalQwen35Model<'a>,
    state: MetalQwen35State,
    journal: Qwen35Journal,
}

impl<'m, 'a> MetalSpecModel<'m, 'a> {
    pub fn new(model: &'m AnyMetalModel<'a>, max_ctx: usize) -> io::Result<Self> {
        // Only Qwen 3.5 has checkpoint and rollback so far.
        let AnyMetalModel::Qwen35(model) = model else {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "speculative decoding supports qwen35 models only",
            ));
        };
        Ok(Self {
            model,
            state: model.new_state_with_max_ctx(max_ctx)?,
            journal: model.new_journal()?,
        })
    }

    /// Clears the sequence, feeds the prompt and returns the logits after its last token.
    pub fn load_prompt(&mut self, prompt: &[u32]) -> Vec<f32> {
        self.state.reset();
        self.model.prefill(prompt, &mut self.state).0
    }

    pub fn reset(&mut self) {
        self.state.reset();
    }

    /// Appends `tokens` and returns the logits after the last one.
    fn append(&mut self, tokens: &[u32]) -> (Vec<f32>, MetalTokenStats) {
        self.model.prefill(tokens, &mut self.state)
    }

    fn snapshot(&mut self) {
        if let Err(e) = self.model.snapshot(&mut self.state) {
            eprintln!("warning: no rewind snapshot: {e}");
        }
    }
}

impl SpecModel for MetalSpecModel<'_, '_> {
    fn pos(&self) -> usize {
        self.state.pos
    }
    fn max_ctx(&self) -> usize {
        self.state.max_ctx
    }
    fn step(&mut self, token: u32) -> Vec<f32> {
        self.model.forward_token(token, &mut self.state, true).0
    }
    fn feed(&mut self, tokens: &[u32]) {
        self.model.prefill(tokens, &mut self.state);
    }
    fn checkpoint(&mut self) {
        self.model.checkpoint(&self.state, &mut self.journal);
    }
    fn forward(&mut self, tokens: &[u32]) -> Vec<f32> {
        self.model.forward_journaled(tokens, &mut self.state, &mut self.journal)
    }
    fn rollback(&mut self, keep: usize) {
        self.model.rollback(&mut self.state, &mut self.journal, keep);
    }
}

/// A draft must number tokens exactly as the target does.
pub fn check_same_vocabulary(target: &GgufFile, draft: &GgufFile) -> io::Result<()> {
    for key in ["tokenizer.ggml.tokens", "tokenizer.ggml.merges"] {
        if target.metadata.get(key) != draft.metadata.get(key) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("draft and target differ in {key}"),
            ));
        }
    }
    Ok(())
}

/// A speculative conversation: both models' states and the tokens in them. Between replies the
/// target holds exactly `cached`, and the draft a prefix of it.
pub struct SpecSession<'m, 'a> {
    target: MetalSpecModel<'m, 'a>,
    draft: Option<MetalSpecModel<'m, 'a>>,
    cached: Vec<u32>,
    hit_rate: f32,
    k: usize,
    adaptive: Option<Adaptive>,
    ngram: Option<NgramLookup>,
}

impl<'m, 'a> SpecSession<'m, 'a> {
    pub fn new(
        target: &'m AnyMetalModel<'a>,
        draft: Option<&'m AnyMetalModel<'a>>,
        options: &SpecOptions,
        max_ctx: usize,
    ) -> io::Result<Self> {
        let draft = draft.map(|m| MetalSpecModel::new(m, max_ctx)).transpose()?;
        // The target must not outgrow the draft's context.
        let max_ctx = draft.as_ref().map_or(max_ctx, |d| max_ctx.min(d.max_ctx()));
        Ok(Self {
            target: MetalSpecModel::new(target, max_ctx)?,
            draft,
            cached: Vec::new(),
            hit_rate: HIT_RATE_PRIOR,
            k: options.k,
            adaptive: options.adaptive.then(Adaptive::default),
            ngram: options.ngram.map(|n| NgramLookup { n }),
        })
    }

    pub fn pos(&self) -> usize {
        self.target.pos()
    }

    pub fn max_ctx(&self) -> usize {
        self.target.max_ctx()
    }

    pub fn plan(&self, prompt: &[u32]) -> CachePlan {
        if self.target.pos() != self.cached.len() {
            return CachePlan::Restart;
        }
        let snapshots: Vec<usize> = self.target.state.snapshot_positions().collect();
        CachePlan::with_snapshots(&self.cached, prompt, &snapshots)
    }

    pub fn apply(&mut self, plan: CachePlan) {
        match plan {
            CachePlan::Extend { .. } => {}
            CachePlan::Rewind { reused } => {
                assert!(self.target.state.rewind(reused), "planned a missing snapshot");
                self.cached.truncate(reused);
                // The draft may have fallen behind, or have no snapshot to go back to.
                if let Some(draft) = self.draft.as_mut().filter(|d| d.pos() > reused) {
                    if !draft.state.rewind(reused) {
                        draft.reset();
                    }
                }
            }
            CachePlan::Restart => self.reset(),
        }
    }

    pub fn reset(&mut self) {
        self.target.reset();
        if let Some(draft) = self.draft.as_mut() {
            draft.reset();
        }
        self.cached.clear();
        self.hit_rate = HIT_RATE_PRIOR;
    }

    /// Makes both models' weights resident, then empties the session.
    pub fn warm_up(&mut self) {
        self.target.append(&[0, 0]);
        if let Some(draft) = self.draft.as_mut() {
            draft.append(&[0, 0]);
        }
        self.reset();
    }

    /// Feeds `tokens` to the target, and to the draft whatever it has not seen yet.
    pub fn prefill(&mut self, tokens: &[u32]) -> (Vec<f32>, MetalTokenStats) {
        // Where `MetalSession` puts its snapshot too.
        let cut = tokens.len().checked_sub(SNAPSHOT_TAIL).filter(|&cut| cut > 0);
        let out = match cut {
            Some(cut) => {
                let (_, first) = self.target.append(&tokens[..cut]);
                self.target.snapshot();
                let (logits, mut stats) = self.target.append(&tokens[cut..]);
                stats.wall_ms += first.wall_ms;
                stats.gpu_ms += first.gpu_ms;
                stats.bytes_read += first.bytes_read;
                (logits, stats)
            }
            None => self.target.append(tokens),
        };
        self.cached.extend_from_slice(tokens);
        if let Some(draft) = self.draft.as_mut() {
            if let Some(mark) = cut.map(|_| self.cached.len() - SNAPSHOT_TAIL) {
                if draft.pos() < mark {
                    draft.append(&self.cached[draft.pos()..mark]);
                }
                if draft.pos() == mark {
                    draft.snapshot();
                }
            }
            if draft.pos() < self.cached.len() {
                draft.append(&self.cached[draft.pos()..]);
            }
        }
        out
    }

    /// Replies to the cached prompt. `prompt_logits` is what `prefill` returned.
    pub fn generate(
        &mut self,
        sampler: &mut Sampler,
        stop: &StopCriteria,
        max_tokens: usize,
        prompt_logits: &[f32],
        decode: impl Fn(&[u32]) -> String,
        on_token: impl FnMut(u32, &str) -> ControlFlow<()>,
    ) -> (Generation, SpecStats) {
        // A rejected guess would need the constraint rolled back, so a constrained reply does
        // not draft.
        let k = if sampler.constraint.is_some() { 0 } else { self.k };
        let params = SpecParams {
            k,
            ngram: self.ngram,
            sampler,
            adaptive: self.adaptive,
            hit_rate: self.hit_rate,
            stop,
            max_tokens,
        };
        let (run, stats) = generate_speculative(
            &mut self.target,
            self.draft.as_mut(),
            params,
            &self.cached,
            prompt_logits,
            decode,
            on_token,
        );
        self.hit_rate = stats.hit_rate;
        self.cached.extend_from_slice(&run.ids);
        self.cached.truncate(self.target.pos());
        (run, stats)
    }
}

//! Speculative decoding: a small draft model proposes `k` tokens and the target checks them all
//! in one pass (Leviathan et al., "Fast Inference from Transformers via Speculative Decoding").
//!
//! The speculator decides tokens; `generation::generate` still applies every stop and length
//! rule, so baseline and speculative runs end the same way. Each decided token reaches it as
//! one-hot logits.
//!
//! Between rounds both models hold every decided token except the last one (`pending`). The draft
//! may also lag by the tokens in `backlog`, which it is fed at the start of the next round.

use std::collections::VecDeque;
use std::convert::Infallible;
use std::ops::ControlFlow;
use std::time::Instant;

use crate::chat::StopCriteria;
use crate::generation::{generate, DecodeParams, Forward, Generation, StopCheck, StopText};
use crate::sampler::Sampler;

/// A model that can undo the tokens it was fed since a checkpoint.
pub trait SpecModel {
    fn pos(&self) -> usize;
    fn max_ctx(&self) -> usize;
    /// Feeds one token for good and returns the logits after it: the ordinary decode step.
    fn step(&mut self, token: u32) -> Vec<f32>;
    /// Feeds any number of tokens for good, to catch up a model that has fallen behind.
    fn feed(&mut self, tokens: &[u32]);
    fn checkpoint(&mut self);
    /// Feeds `tokens` and returns the logits after each of them, concatenated.
    fn forward(&mut self, tokens: &[u32]) -> Vec<f32>;
    /// Keeps the first `keep` tokens fed since `checkpoint` and forgets the rest.
    fn rollback(&mut self, keep: usize);
}

/// Chooses each round's draft length from how often the draft has been right lately. Costs are in
/// target decode steps; the defaults were measured for Qwen3.8-27B on an M2.
#[derive(Debug, Clone, Copy)]
pub struct Adaptive {
    /// One batched verify pass of up to `SMALL_BATCH` tokens.
    pub verify_cost: f32,
    /// One verify pass of more than `SMALL_BATCH` tokens.
    pub wide_verify_cost: f32,
    /// One draft token.
    pub draft_cost: f32,
}

impl Default for Adaptive {
    fn default() -> Self {
        Self { verify_cost: 2.6, wide_verify_cost: 3.45, draft_cost: 0.05 }
    }
}

impl Adaptive {
    /// The `k <= max` with the most expected tokens per unit of time, if every draft token is
    /// accepted with probability `p`. 0 means a plain decode step.
    pub fn best_k(&self, p: f32, max: usize) -> usize {
        // A plain step still runs the draft once, to keep measuring it.
        let mut best = (0, 1.0 / (1.0 + self.draft_cost));
        let (mut tokens, mut reach) = (1.0, 1.0);
        for k in 1..=max {
            reach *= p;
            tokens += reach;
            // The batch is the pending token and the k drafted ones.
            let verify = if k < SMALL_BATCH { self.verify_cost } else { self.wide_verify_cost };
            let rate = tokens / (verify + k as f32 * self.draft_cost);
            if rate > best.1 {
                best = (k, rate);
            }
        }
        best.0
    }
}

/// Largest batch the target verifies with its cheaper small-batch kernels.
const SMALL_BATCH: usize = 8;

/// Shorter n-gram proposals do not repay a verify pass.
const MIN_NGRAM_DRAFT: usize = 3;

/// Drafts by copying: proposes what followed the latest earlier occurrence of the last `n` tokens.
/// Needs no draft model, and helps when the reply repeats its prompt or itself.
#[derive(Debug, Clone, Copy)]
pub struct NgramLookup {
    pub n: usize,
}

impl NgramLookup {
    /// Up to `max` tokens, or none if there is no match or too little follows it.
    pub fn propose(&self, history: &[u32], max: usize) -> Vec<u32> {
        let (n, len) = (self.n, history.len());
        if n == 0 || len <= n {
            return Vec::new();
        }
        let key = &history[len - n..];
        let Some(at) = (0..len - n).rev().find(|&i| &history[i..i + n] == key) else {
            return Vec::new();
        };
        let next = &history[at + n..len.min(at + n + max)];
        if next.len() < MIN_NGRAM_DRAFT {
            return Vec::new();
        }
        next.to_vec()
    }
}

/// Weight of the newest hit or miss in the running acceptance estimate.
const HIT_RATE_STEP: f32 = 0.1;

#[derive(Debug, Clone, Default)]
pub struct SpecStats {
    /// Rounds that drafted at least one token.
    pub rounds: usize,
    pub drafted: usize,
    pub accepted: usize,
    /// By draft position: how often it was checked (every earlier one accepted) and accepted.
    pub checked_at: Vec<usize>,
    pub accepted_at: Vec<usize>,
    /// The part of `drafted` and `accepted` that came from the n-gram lookup.
    pub ngram_drafted: usize,
    pub ngram_accepted: usize,
    pub draft_ms: f64,
    /// Saving the target's recurrent state before each verify.
    pub checkpoint_ms: f64,
    pub verify_ms: f64,
    pub rollback_ms: f64,
    /// Target log-probability (temperature 1, unfiltered) of each decided token.
    pub logprobs: Vec<f32>,
    /// Gap between the two highest target logits at each decided token: how close a tie it was.
    pub margins: Vec<f32>,
    /// The acceptance estimate at the end, for the next reply in the same conversation.
    pub hit_rate: f32,
}

impl SpecStats {
    /// ` | accepted a/b (p%)`, for a log line.
    pub fn summary(&self) -> String {
        let percent = 100.0 * self.acceptance_rate();
        format!(" | accepted {}/{} ({percent:.0}%)", self.accepted, self.drafted)
    }

    pub fn acceptance_rate(&self) -> f64 {
        if self.drafted == 0 {
            0.0
        } else {
            self.accepted as f64 / self.drafted as f64
        }
    }
}

/// Log-probability of `token` under `logits` at temperature 1.
pub fn log_prob(logits: &[f32], token: u32) -> f32 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits.iter().map(|&l| ((l - max) as f64).exp()).sum();
    ((logits[token as usize] - max) as f64 - sum.ln()) as f32
}

fn top_margin(logits: &[f32]) -> f32 {
    let (mut first, mut second) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &l in logits {
        if l > first {
            (first, second) = (l, first);
        } else if l > second {
            second = l;
        }
    }
    first - second
}

fn ms_since(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

/// `sampler.distribution`, normalised to sum to 1.
fn probs(sampler: &Sampler, logits: &[f32], history: &[u32]) -> Vec<(u32, f32)> {
    let mut d = sampler.distribution(logits, history);
    let total: f32 = d.iter().map(|&(_, w)| w).sum();
    d.iter_mut().for_each(|c| c.1 /= total);
    d
}

fn weight(dist: &[(u32, f32)], token: u32) -> f32 {
    dist.iter().find(|c| c.0 == token).map_or(0.0, |c| c.1)
}

/// Picks one token from `dist`. Greedy takes the only candidate without using the RNG.
fn pick(sampler: &mut Sampler, dist: &[(u32, f32)]) -> u32 {
    if dist.len() == 1 {
        dist[0].0
    } else {
        sampler.draw(dist)
    }
}

struct Speculator<'a, T: SpecModel, D: SpecModel> {
    target: &'a mut T,
    /// `None`, or `k == 0`, is plain autoregressive decoding.
    draft: Option<&'a mut D>,
    k: usize,
    ngram: Option<NgramLookup>,
    sampler: &'a mut Sampler,
    /// `None` drafts `k` tokens every round.
    adaptive: Option<Adaptive>,
    /// Running estimate of the chance that a draft token is accepted.
    hit_rate: f32,
    history: Vec<u32>,
    backlog: Vec<u32>,
    /// Where each model stood at its last checkpoint.
    target_mark: usize,
    draft_mark: usize,
    /// Decided by the last round and not yet handed to `generate`.
    queue: VecDeque<u32>,
    stats: SpecStats,
}

impl<T: SpecModel, D: SpecModel> Speculator<'_, T, D> {
    /// Samples a token from the target's `logits` and records it.
    fn decide(&mut self, logits: &[f32]) -> u32 {
        let dist = probs(self.sampler, logits, &self.history);
        let token = pick(self.sampler, &dist);
        self.commit(logits, token);
        token
    }

    fn commit(&mut self, logits: &[f32], token: u32) {
        self.sampler.advance(token);
        self.stats.logprobs.push(log_prob(logits, token));
        self.stats.margins.push(top_margin(logits));
        self.history.push(token);
        self.queue.push_back(token);
    }

    fn observe(&mut self, hit: bool) {
        self.hit_rate += HIT_RATE_STEP * (f32::from(u8::from(hit)) - self.hit_rate);
    }

    /// One ordinary target step. When adaptive, the draft takes the same step so that its guess
    /// can be compared with the token chosen.
    fn plain_round(&mut self, pending: u32) {
        let mut guess = None;
        match self.draft.as_deref_mut() {
            Some(draft) if self.adaptive.is_some() => {
                let t = Instant::now();
                if !self.backlog.is_empty() {
                    draft.feed(&self.backlog);
                    self.backlog.clear();
                }
                let logits = draft.step(pending);
                guess = Some(Sampler::greedy().distribution(&logits, &[])[0].0);
                self.stats.draft_ms += ms_since(t);
            }
            _ => self.backlog.push(pending),
        }
        let t = Instant::now();
        let logits = self.target.step(pending);
        self.stats.verify_ms += ms_since(t);
        let token = self.decide(&logits);
        if let Some(guess) = guess {
            self.observe(guess == token);
        }
    }

    /// Decides at least one token after `pending`; `budget` is how many are still wanted.
    fn round(&mut self, pending: u32, budget: usize) {
        let room = self.target.max_ctx() - self.target.pos();
        let mut k = self.k.min(budget.saturating_sub(1)).min(room.saturating_sub(1));
        if let Some(ngram) = self.ngram {
            let copied = ngram.propose(&self.history, k);
            if !copied.is_empty() {
                self.ngram_round(pending, &copied);
                return;
            }
        }
        if let Some(adaptive) = self.adaptive {
            k = adaptive.best_k(self.hit_rate, k);
        }
        let Some(draft) = self.draft.as_deref_mut().filter(|_| k > 0) else {
            self.plain_round(pending);
            return;
        };

        // Draft k tokens, each from the draft's own distribution.
        let t = Instant::now();
        // N-gram rounds can leave the draft further behind than its journal holds.
        if self.backlog.len() > 1 {
            draft.feed(&self.backlog);
            self.backlog.clear();
        }
        self.draft_mark = draft.pos();
        draft.checkpoint();
        let mut feed = std::mem::take(&mut self.backlog);
        let lag = feed.len();
        feed.push(pending);
        let rows = draft.forward(&feed);
        let vocab = rows.len() / feed.len();
        let mut logits = rows[rows.len() - vocab..].to_vec();
        let mut drafted = Vec::with_capacity(k);
        let mut q = Vec::with_capacity(k);
        let mut seen = self.history.clone();
        for i in 0..k {
            let dist = probs(self.sampler, &logits, &seen);
            let token = pick(self.sampler, &dist);
            drafted.push(token);
            seen.push(token);
            q.push(dist);
            if i + 1 < k {
                logits = draft.forward(&[token]);
            }
        }
        self.stats.draft_ms += ms_since(t);

        let accepted = self.verify(pending, &drafted, &q);
        for i in 0..k.min(accepted + 1) {
            self.observe(i < accepted);
        }

        // The draft never saw the last proposal, so it keeps at most k - 1 of them and catches
        // up next round.
        let t = Instant::now();
        let draft = self.draft.as_deref_mut().expect("drafting");
        draft.rollback(lag + (accepted + 1).min(k));
        if accepted == k {
            self.backlog.push(drafted[k - 1]);
        }
        self.stats.rollback_ms += ms_since(t);
    }

    /// Verifies tokens copied from the history. The draft model sits the round out, so its hit
    /// rate is not updated.
    fn ngram_round(&mut self, pending: u32, copied: &[u32]) {
        // The proposal's own distribution is a single point.
        let q: Vec<_> = copied.iter().map(|&t| vec![(t, 1.0)]).collect();
        let accepted = self.verify(pending, copied, &q);
        self.stats.ngram_drafted += copied.len();
        self.stats.ngram_accepted += accepted;
        if self.draft.is_some() {
            self.backlog.push(pending);
            self.backlog.extend_from_slice(&copied[..accepted]);
        }
    }

    /// Scores every drafted position in one target pass, decides the accepted tokens and one
    /// more, and returns how many were accepted. `q` holds the distribution each was drawn from.
    fn verify(&mut self, pending: u32, drafted: &[u32], q: &[Vec<(u32, f32)>]) -> usize {
        let k = drafted.len();
        let t = Instant::now();
        self.target_mark = self.target.pos();
        self.target.checkpoint();
        self.stats.checkpoint_ms += ms_since(t);
        let t = Instant::now();
        let mut input = vec![pending];
        input.extend_from_slice(drafted);
        let rows = self.target.forward(&input);
        self.stats.verify_ms += ms_since(t);
        let vocab = rows.len() / input.len();

        // Accept d with probability min(1, p(d) / q(d)); on the first rejection draw from the
        // part of p that q did not cover. The result is distributed exactly as p.
        let mut accepted = 0;
        for (i, (&token, q)) in drafted.iter().zip(q).enumerate() {
            let row = &rows[i * vocab..(i + 1) * vocab];
            let p = probs(self.sampler, row, &self.history);
            let ratio = weight(&p, token) / weight(q, token);
            let keep = ratio >= 1.0 || (ratio > 0.0 && self.sampler.rng.next_f32() < ratio);
            self.stats.checked_at[i] += 1;
            if keep {
                self.stats.accepted_at[i] += 1;
                accepted += 1;
                self.commit(row, token);
                continue;
            }
            let mut residual: Vec<(u32, f32)> = p
                .iter()
                .map(|&(id, w)| (id, (w - weight(q, id)).max(0.0)))
                .filter(|c| c.1 > 0.0)
                .collect();
            if residual.is_empty() {
                residual = p;
            }
            let token = pick(self.sampler, &residual);
            self.commit(row, token);
            break;
        }
        if accepted == k {
            self.decide(&rows[k * vocab..]);
        }
        self.stats.rounds += 1;
        self.stats.drafted += k;
        self.stats.accepted += accepted;

        // Target keeps pending + accepted.
        let t = Instant::now();
        self.target.rollback(accepted + 1);
        self.stats.rollback_ms += ms_since(t);
        accepted
    }

    /// Undoes what either model was fed past `end`, the length of the reply that was kept. Only
    /// the last round can have gone past it, and its journal still holds that checkpoint.
    fn trim(&mut self, end: usize) {
        if self.target.pos() > end {
            self.target.rollback(end - self.target_mark);
        }
        if let Some(draft) = self.draft.as_deref_mut().filter(|d| d.pos() > end) {
            draft.rollback(end - self.draft_mark);
        }
    }
}

pub struct SpecParams<'a> {
    /// Draft tokens per round; 0 is the baseline.
    pub k: usize,
    /// Tried before the draft model each round.
    pub ngram: Option<NgramLookup>,
    /// The caller's, so that the next reply continues its random stream.
    pub sampler: &'a mut Sampler,
    /// Lets each round draft fewer than `k` tokens, or none.
    pub adaptive: Option<Adaptive>,
    /// Starting acceptance estimate for `adaptive`; `HIT_RATE_PRIOR` for a new conversation.
    pub hit_rate: f32,
    pub stop: &'a StopCriteria,
    pub max_tokens: usize,
}

pub const HIT_RATE_PRIOR: f32 = 0.5;

/// Generates after a prompt both models have already been fed. `prompt_logits` is the target's
/// output for the last prompt token. On return neither model holds anything past the prompt and
/// the reply's `ids`.
pub fn generate_speculative<T: SpecModel, D: SpecModel>(
    target: &mut T,
    draft: Option<&mut D>,
    params: SpecParams<'_>,
    prompt_ids: &[u32],
    prompt_logits: &[f32],
    decode: impl Fn(&[u32]) -> String,
    on_token: impl FnMut(u32, &str) -> ControlFlow<()>,
) -> (Generation, SpecStats) {
    let SpecParams { k, ngram, sampler, adaptive, hit_rate, stop, max_tokens } = params;
    let vocab = prompt_logits.len();
    let mut spec = Speculator {
        target,
        draft: draft.filter(|_| k > 0),
        k,
        ngram: ngram.filter(|_| k > 0),
        sampler,
        adaptive,
        hit_rate,
        history: prompt_ids.to_vec(),
        backlog: Vec::new(),
        target_mark: 0,
        draft_mark: 0,
        queue: VecDeque::new(),
        stats: SpecStats {
            checked_at: vec![0; k],
            accepted_at: vec![0; k],
            ..SpecStats::default()
        },
    };

    let one_hot = |logits: &mut Vec<f32>, token: u32| {
        logits.clear();
        logits.resize(vocab, 0.0);
        logits[token as usize] = 1.0;
    };
    let mut logits = Vec::new();
    spec.decide(prompt_logits);
    let first = spec.queue.pop_front().expect("first token");
    one_hot(&mut logits, first);

    let mut picker = Sampler::greedy();
    let mut history = prompt_ids.to_vec();
    let mut emitted = 0;
    let Ok(run) = generate(
        DecodeParams {
            sampler: &mut picker,
            stop,
            max_tokens,
            stop_check: StopCheck::AfterEmit,
            stop_text: StopText::Pieces,
        },
        &mut logits,
        &mut history,
        decode,
        |token, logits| {
            emitted += 1;
            if spec.queue.is_empty() {
                if spec.target.pos() >= spec.target.max_ctx() {
                    return Ok::<_, Infallible>(Forward::ContextFull);
                }
                spec.round(token, max_tokens - emitted);
            }
            let next = spec.queue.pop_front().expect("a round decides a token");
            one_hot(logits, next);
            Ok(Forward::Done)
        },
        on_token,
    );
    spec.trim(prompt_ids.len() + run.ids.len());
    spec.stats.hit_rate = spec.hit_rate;
    let mut stats = spec.stats;
    // Tokens decided beyond where `generate` stopped are not part of the reply.
    stats.logprobs.truncate(run.ids.len());
    stats.margins.truncate(run.ids.len());
    (run, stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    const VOCAB: usize = 6;
    const EOS: u32 = 5;

    /// Logits are a fixed pseudo-random function of the whole sequence, so a wrong rollback
    /// changes the output. `noise` is the share of positions where a draft differs.
    struct Toy {
        seq: Vec<u32>,
        max_ctx: usize,
        mark: usize,
        noise: f32,
        /// Below this length the likeliest token counts 0..4 round and round, for n-grams to find.
        cycle: usize,
    }

    impl Toy {
        fn new(noise: f32, max_ctx: usize) -> Self {
            Self { seq: vec![1, 2], max_ctx, mark: 0, noise, cycle: 0 }
        }

        fn row(seq: &[u32], noise: f32, cycle: usize) -> Vec<f32> {
            if seq.len() < cycle {
                let next = (seq[seq.len() - 1] + 1) % 5;
                return (0..VOCAB as u32).map(|i| if i == next { 9.0 } else { 0.0 }).collect();
            }
            let hash = |salt: u64| {
                let mut h = 0xcbf2_9ce4_8422_2325u64 ^ salt;
                for &t in seq {
                    h = (h ^ t as u64).wrapping_mul(0x0100_0000_01b3);
                }
                h ^ (h >> 29)
            };
            let salt = if (hash(7) % 1000) as f32 / 1000.0 < noise { 100 } else { 0 };
            (0..VOCAB as u64).map(|i| (hash(salt + i + 1) % 4000) as f32 / 1000.0).collect()
        }
    }

    impl SpecModel for Toy {
        fn pos(&self) -> usize {
            self.seq.len()
        }
        fn max_ctx(&self) -> usize {
            self.max_ctx
        }
        fn step(&mut self, token: u32) -> Vec<f32> {
            self.feed(&[token]);
            Self::row(&self.seq, self.noise, self.cycle)
        }
        fn feed(&mut self, tokens: &[u32]) {
            assert!(self.seq.len() + tokens.len() <= self.max_ctx, "context overflow");
            self.seq.extend_from_slice(tokens);
        }
        fn checkpoint(&mut self) {
            self.mark = self.seq.len();
        }
        fn forward(&mut self, tokens: &[u32]) -> Vec<f32> {
            let mut out = Vec::new();
            for &t in tokens {
                self.feed(&[t]);
                assert!(self.seq.len() - self.mark <= 16, "journal overflow");
                out.extend(Self::row(&self.seq, self.noise, self.cycle));
            }
            out
        }
        fn rollback(&mut self, keep: usize) {
            assert!(self.mark + keep <= self.seq.len());
            self.seq.truncate(self.mark + keep);
        }
    }

    fn decode(ids: &[u32]) -> String {
        ids.iter().map(u32::to_string).collect()
    }

    struct Run {
        ids: Vec<u32>,
        stats: SpecStats,
        finish: &'static str,
    }

    fn run(k: usize, noise: f32, max_tokens: usize, max_ctx: usize, stop_ids: &[u32], sampler: Sampler) -> Run {
        run_with(None, k, noise, max_tokens, max_ctx, stop_ids, sampler)
    }

    fn run_with(
        adaptive: Option<Adaptive>,
        k: usize,
        noise: f32,
        max_tokens: usize,
        max_ctx: usize,
        stop_ids: &[u32],
        sampler: Sampler,
    ) -> Run {
        let (target, draft) = (Toy::new(0.0, max_ctx), Toy::new(noise, max_ctx));
        run_toys(target, Some(draft), None, adaptive, k, max_tokens, stop_ids, sampler)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_toys(
        mut target: Toy,
        mut draft: Option<Toy>,
        ngram: Option<NgramLookup>,
        adaptive: Option<Adaptive>,
        k: usize,
        max_tokens: usize,
        stop_ids: &[u32],
        sampler: Sampler,
    ) -> Run {
        let prompt = target.seq.clone();
        let logits = Toy::row(&prompt, 0.0, target.cycle);
        let stop = StopCriteria { stop_token_ids: stop_ids.to_vec(), stop_strings: vec![] };
        let mut sampler = sampler;
        let (out, stats) = generate_speculative(
            &mut target,
            draft.as_mut(),
            SpecParams {
                k,
                ngram,
                sampler: &mut sampler,
                adaptive,
                hit_rate: HIT_RATE_PRIOR,
                stop: &stop,
                max_tokens,
            },
            &prompt,
            &logits,
            decode,
            |_, _| ControlFlow::Continue(()),
        );
        Run { ids: out.ids, stats, finish: out.finish.as_str() }
    }

    #[test]
    fn greedy_output_equals_baseline_for_any_draft() {
        for max_tokens in [1, 2, 7, 40] {
            let base = run(0, 0.0, max_tokens, 1000, &[], Sampler::greedy());
            assert_eq!(base.ids.len(), max_tokens);
            for k in 1..=8 {
                for noise in [0.0, 0.3, 1.0] {
                    let spec = run(k, noise, max_tokens, 1000, &[], Sampler::greedy());
                    assert_eq!(spec.ids, base.ids, "k={k} noise={noise} max={max_tokens}");
                    assert_eq!(spec.stats.logprobs, base.stats.logprobs);
                }
            }
        }
    }

    #[test]
    fn counters_match_the_draft_quality() {
        let perfect = run(4, 0.0, 41, 1000, &[], Sampler::greedy());
        assert_eq!(perfect.stats.acceptance_rate(), 1.0);
        // 1 token from the prompt, then 8 rounds of 4 accepted + 1 bonus.
        assert_eq!((perfect.stats.rounds, perfect.stats.drafted), (8, 32));
        assert_eq!(perfect.stats.accepted_at, vec![8; 4]);

        let bad = run(4, 1.0, 40, 1000, &[], Sampler::greedy());
        assert!(bad.stats.acceptance_rate() < 0.3, "{:?}", bad.stats);
        assert_eq!(bad.stats.checked_at[0], bad.stats.rounds);
        assert_eq!(bad.stats.accepted_at.iter().sum::<usize>(), bad.stats.accepted);
    }

    #[test]
    fn stop_token_length_and_context_end_the_same_way_as_baseline() {
        for max_ctx in [3, 4, 9, 14] {
            for k in [1, 4, 8] {
                let base = run(0, 0.0, 50, max_ctx, &[], Sampler::greedy());
                let spec = run(k, 0.3, 50, max_ctx, &[], Sampler::greedy());
                assert_eq!((spec.ids, spec.finish), (base.ids, base.finish), "ctx={max_ctx} k={k}");
                assert_eq!(base.finish, "context_full");
            }
        }
        let base = run(0, 0.0, 200, 1000, &[EOS], Sampler::greedy());
        assert_eq!(base.finish, "stop_token");
        for k in [1, 3, 8] {
            let spec = run(k, 0.0, 200, 1000, &[EOS], Sampler::greedy());
            assert_eq!((&spec.ids, spec.finish), (&base.ids, base.finish));
            assert_eq!(spec.stats.logprobs.len(), spec.ids.len());
        }
    }

    #[test]
    fn best_k_drafts_only_when_the_draft_is_good() {
        let adaptive = Adaptive::default();
        assert_eq!(adaptive.best_k(0.5, 8), 0);
        // 7 fills the small batch; an eighth draft token would pay for the wide one.
        assert_eq!(adaptive.best_k(0.95, 8), 7);
        assert_eq!(adaptive.best_k(0.95, 15), 15);
        assert_eq!(adaptive.best_k(0.95, 0), 0);
    }

    #[test]
    fn adaptive_output_equals_baseline_and_follows_the_draft_quality() {
        let adaptive = Some(Adaptive::default());
        for noise in [0.0, 0.3, 1.0] {
            for max_ctx in [9, 1000] {
                let base = run(0, 0.0, 120, max_ctx, &[], Sampler::greedy());
                let spec = run_with(adaptive, 8, noise, 120, max_ctx, &[], Sampler::greedy());
                assert_eq!((spec.ids, spec.finish), (base.ids, base.finish), "noise={noise}");
            }
        }
        let good = run_with(adaptive, 8, 0.0, 120, 1000, &[], Sampler::greedy());
        assert!(good.stats.drafted > 40, "{:?}", good.stats);
        let bad = run_with(adaptive, 8, 1.0, 120, 1000, &[], Sampler::greedy());
        assert!(bad.stats.drafted < 16, "{:?}", bad.stats);
    }

    #[test]
    fn ngram_lookup_takes_what_followed_the_latest_match() {
        let ngram = NgramLookup { n: 2 };
        assert_eq!(ngram.propose(&[1, 2, 3, 4, 5, 1, 2], 3), [3, 4, 5]);
        assert_eq!(ngram.propose(&[1, 2, 3, 4, 5, 1, 2], 9), [3, 4, 5, 1, 2]);
        assert_eq!(ngram.propose(&[1, 2, 9, 9, 9, 1, 2, 7, 7, 7, 1, 2], 3), [7, 7, 7]);
        assert_eq!(ngram.propose(&[1, 2, 3, 4, 5, 6], 3), [0u32; 0]);
        // The latest match is followed by too little to be worth a verify pass.
        assert_eq!(ngram.propose(&[5, 5, 5, 5, 5, 5], 8), [0u32; 0]);
        assert_eq!(ngram.propose(&[1, 2], 8), [0u32; 0]);
        assert_eq!(ngram.propose(&[1, 2, 3, 4, 5, 1, 2], 2), [0u32; 0]);
    }

    #[test]
    fn ngram_drafting_equals_baseline_with_and_without_a_draft_model() {
        let ngram = Some(NgramLookup { n: 1 });
        let toy = |noise, max_ctx, cycle| Toy { cycle, ..Toy::new(noise, max_ctx) };
        let greedy = Sampler::greedy;
        // Cycles for a while and then stops, so n-gram rounds are followed by draft rounds.
        for cycle in [0, 60] {
            for max_ctx in [14, 1000] {
                let base = run_toys(toy(0.0, max_ctx, cycle), None, None, None, 0, 90, &[], greedy());
                for k in [3, 7, 15] {
                    for draft in [None, Some(0.0), Some(1.0)] {
                        let draft = draft.map(|noise| toy(noise, max_ctx, cycle));
                        let spec = run_toys(toy(0.0, max_ctx, cycle), draft, ngram, None, k, 90, &[], greedy());
                        assert_eq!((&spec.ids, spec.finish), (&base.ids, base.finish), "k={k} ctx={max_ctx}");
                        assert_eq!(spec.stats.logprobs, base.stats.logprobs);
                    }
                }
            }
        }
        // More than a journal of n-gram tokens, then the draft model has to catch up.
        for adaptive in [None, Some(Adaptive::default())] {
            let spec = run_toys(toy(0.0, 1000, 60), Some(toy(0.0, 1000, 60)), ngram, adaptive, 7, 90, &[], greedy());
            let s = &spec.stats;
            assert!(s.ngram_accepted > 16 && s.drafted > s.ngram_drafted, "{s:?}");
        }
    }

    #[test]
    fn sampled_ngram_drafting_follows_the_target_distribution() {
        const TRIALS: usize = 40_000;
        // The prompt ends in a token seen before, so the first round copies what followed it.
        let prompt = vec![0, 1, 2, 3, 4, 0];
        let mut want = vec![0.0f64; VOCAB * VOCAB * VOCAB * VOCAB];
        let p = |seq: &[u32]| {
            let row = Toy::row(seq, 0.0, 0);
            (0..VOCAB as u32).map(|t| log_prob(&row, t).exp() as f64).collect::<Vec<_>>()
        };
        for (i, w) in want.iter_mut().enumerate() {
            let mut seq = prompt.clone();
            *w = 1.0;
            for place in (0..4).rev() {
                let token = i / VOCAB.pow(place) % VOCAB;
                *w *= p(&seq)[token];
                seq.push(token as u32);
            }
        }
        let mut got = vec![0usize; want.len()];
        let mut seeds = crate::sampler::XorShift64::new(7);
        let mut copied = 0;
        for _ in 0..TRIALS {
            let target = Toy { seq: prompt.clone(), ..Toy::new(0.0, 1000) };
            let sampler = Sampler::new(1.0, 0, 1.0, 0.0, 1.0, seeds.next_u64());
            let run = run_toys(target, None, Some(NgramLookup { n: 1 }), None, 3, 5, &[], sampler);
            copied += run.stats.ngram_drafted;
            // Five tokens leave room to draft three; the first four are compared.
            got[run.ids[..4].iter().fold(0, |i, &t| i * VOCAB + t as usize)] += 1;
        }
        assert!(copied > TRIALS, "n-gram rarely proposed: {copied}");
        let chi2: f64 = want
            .iter()
            .zip(&got)
            .map(|(w, &g)| (g as f64 - w * TRIALS as f64).powi(2) / (w * TRIALS as f64))
            .sum();
        // 1295 degrees of freedom: the 99.9th percentile is about 1460.
        assert!(chi2 < 1460.0, "chi2 = {chi2:.1}");
    }

    #[test]
    fn sampled_output_follows_the_target_distribution() {
        const TRIALS: usize = 40_000;
        let sampler = |seed| Sampler::new(1.0, 0, 1.0, 0.0, 1.0, seed);
        // Exact joint probability of the first three tokens under the target.
        let p = |seq: &[u32]| {
            let row = Toy::row(seq, 0.0, 0);
            (0..VOCAB as u32).map(|t| log_prob(&row, t).exp() as f64).collect::<Vec<_>>()
        };
        let mut want = vec![0.0f64; VOCAB * VOCAB * VOCAB];
        for (a, pa) in p(&[1, 2]).iter().enumerate() {
            for (b, pb) in p(&[1, 2, a as u32]).iter().enumerate() {
                for (c, pc) in p(&[1, 2, a as u32, b as u32]).iter().enumerate() {
                    want[(a * VOCAB + b) * VOCAB + c] = pa * pb * pc;
                }
            }
        }
        // A cheap verify makes the adaptive case draft from the first round.
        let eager = Some(Adaptive { verify_cost: 1.0, wide_verify_cost: 1.0, draft_cost: 0.05 });
        for (adaptive, k, noise) in [(None, 2, 0.0), (None, 2, 0.5), (None, 4, 1.0), (eager, 4, 0.5)] {
            let mut got = vec![0usize; want.len()];
            let mut seeds = crate::sampler::XorShift64::new(99);
            for _ in 0..TRIALS {
                let ids = run_with(adaptive, k, noise, 3, 1000, &[], sampler(seeds.next_u64())).ids;
                got[(ids[0] as usize * VOCAB + ids[1] as usize) * VOCAB + ids[2] as usize] += 1;
            }
            let chi2: f64 = want
                .iter()
                .zip(&got)
                .map(|(w, &g)| (g as f64 - w * TRIALS as f64).powi(2) / (w * TRIALS as f64))
                .sum();
            // 215 degrees of freedom: the 99.9th percentile is about 286.
            assert!(chi2 < 286.0, "k={k} noise={noise}: chi2 = {chi2:.1}");
        }
    }

    /// One reply over models that already hold `target.seq`; `cancel_at` breaks on that token.
    #[allow(clippy::too_many_arguments)]
    fn reply(
        target: &mut Toy,
        draft: Option<&mut Toy>,
        sampler: &mut Sampler,
        (k, ngram, adaptive): (usize, Option<NgramLookup>, Option<Adaptive>),
        max_tokens: usize,
        stop: &StopCriteria,
        cancel_at: usize,
    ) -> Generation {
        let prompt = target.seq.clone();
        let logits = Toy::row(&prompt, 0.0, target.cycle);
        let mut emitted = 0;
        let params = SpecParams {
            k,
            ngram,
            sampler,
            adaptive,
            hit_rate: HIT_RATE_PRIOR,
            stop,
            max_tokens,
        };
        let on_token = |_, _: &str| {
            emitted += 1;
            if emitted == cancel_at {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        };
        generate_speculative(target, draft, params, &prompt, &logits, decode, on_token).0
    }

    #[test]
    fn a_reply_cut_short_leaves_both_models_ready_for_the_next_turn() {
        let ngram = Some(NgramLookup { n: 1 });
        let plain_stop = StopCriteria { stop_token_ids: vec![], stop_strings: vec![] };
        let greedy = Sampler::greedy;
        for cycle in [0, 40] {
            let toy = |noise| Toy { cycle, ..Toy::new(noise, 1000) };
            let base = reply(&mut toy(0.0), None, &mut greedy(), (0, None, None), 30, &plain_stop, 0);
            // Each way of ending, at several places, so some land in the middle of a round.
            for at in 2..14 {
                let token = base.ids[at];
                let stop_token = StopCriteria { stop_token_ids: vec![token], stop_strings: vec![] };
                let text = decode(&base.ids[at - 1..=at]);
                let stop_string = StopCriteria { stop_token_ids: vec![], stop_strings: vec![text] };
                let cuts = [(at, &plain_stop, 0), (30, &plain_stop, at), (30, &stop_token, 0), (30, &stop_string, 0)];
                for (max_tokens, stop, cancel_at) in cuts {
                    let adaptive = Some(Adaptive::default());
                    for (config, noise) in [
                        ((4, None, None), Some(0.0)),
                        ((7, None, None), Some(0.3)),
                        ((15, None, adaptive), Some(0.0)),
                        ((7, ngram, adaptive), Some(0.3)),
                        ((7, ngram, None), None),
                    ] {
                        let (mut target, mut draft) = (toy(0.0), noise.map(toy));
                        let want = reply(&mut toy(0.0), None, &mut greedy(), (0, None, None), max_tokens, stop, cancel_at);
                        let got = reply(&mut target, draft.as_mut(), &mut greedy(), config, max_tokens, stop, cancel_at);
                        assert_eq!((&got.ids, got.finish), (&want.ids, want.finish), "at={at} {config:?}");

                        let kept: Vec<u32> = [1, 2].into_iter().chain(got.ids.iter().copied()).collect();
                        assert!(kept.starts_with(&target.seq), "target went past the reply: at={at}");
                        assert!(target.seq.len() + 1 >= kept.len());
                        if let Some(draft) = &draft {
                            assert!(target.seq.starts_with(&draft.seq), "draft got ahead: at={at}");
                        }

                        // The next turn, as a session runs it: catch both up, then generate again.
                        let prompt: Vec<u32> = kept.into_iter().chain([3, 4]).collect();
                        let behind = prompt[target.seq.len()..].to_vec();
                        target.feed(&behind);
                        if let Some(draft) = draft.as_mut() {
                            let behind = prompt[draft.seq.len()..].to_vec();
                            draft.feed(&behind);
                        }
                        let mut fresh = Toy { seq: prompt, ..toy(0.0) };
                        let want = reply(&mut fresh, None, &mut greedy(), (0, None, None), 12, &plain_stop, 0);
                        let got = reply(&mut target, draft.as_mut(), &mut greedy(), config, 12, &plain_stop, 0);
                        assert_eq!(got.ids, want.ids, "second turn: at={at} {config:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn replies_sharing_a_sampler_continue_its_random_stream() {
        let stop = StopCriteria { stop_token_ids: vec![], stop_strings: vec![] };
        let turn = |sampler: &mut Sampler| {
            let (mut target, mut draft) = (Toy::new(0.0, 1000), Toy::new(0.5, 1000));
            reply(&mut target, Some(&mut draft), sampler, (4, None, None), 20, &stop, 0).ids
        };
        let mut sampler = Sampler::new(1.0, 0, 1.0, 0.0, 1.0, 5);
        let (first, second) = (turn(&mut sampler), turn(&mut sampler));
        assert_ne!(first, second);
        assert_eq!(first, turn(&mut Sampler::new(1.0, 0, 1.0, 0.0, 1.0, 5)));
    }
}

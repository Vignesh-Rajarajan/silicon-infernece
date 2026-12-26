//! Token sampling (`greedy`, `temperature`, `top_k`, `top_p`, `min_p`, `rep_penalty`)
//! backed by a tiny dependency-free xorshift64 PRNG.

/// Minimal 64-bit xorshift PRNG (zero external dependencies).
#[derive(Debug, Clone)]
pub struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    pub fn new(seed: u64) -> Self {
        // xorshift64 must never be seeded with 0.
        let state = if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed };
        Self { state }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    /// Returns a uniform float in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        // Use the top 24 bits to construct an exact IEEE-754 f32 in [0, 1).
        ((self.next_u64() >> 40) as f32) * (1.0 / (1u64 << 24) as f32)
    }
}

/// Configurable token sampler.
///
/// - When `greedy == true` or `temp <= 0.0`, selects `argmax(logits)` with the **lowest token ID
///   winning ties**, matching `llama.cpp`'s greedy sampler.
/// - Otherwise applies `rep_penalty` -> `1 / temp` scaling -> `top_k` -> softmax -> `min_p` ->
///   `top_p` -> categorical draw from `XorShift64`.
#[derive(Debug, Clone)]
pub struct Sampler {
    pub greedy: bool,
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub rep_penalty: f32,
    pub rng: XorShift64,
}

impl Sampler {
    pub fn greedy() -> Self {
        Self {
            greedy: true,
            temp: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            rep_penalty: 1.0,
            rng: XorShift64::new(42),
        }
    }

    pub fn new(
        temp: f32,
        top_k: usize,
        top_p: f32,
        min_p: f32,
        rep_penalty: f32,
        seed: u64,
    ) -> Self {
        Self {
            greedy: temp <= 0.0,
            temp,
            top_k,
            top_p,
            min_p,
            rep_penalty,
            rng: XorShift64::new(seed),
        }
    }

    /// Samples a single token ID from `logits`, optionally penalizing `recent_tokens`.
    pub fn sample(&mut self, logits: &[f32], recent_tokens: &[u32]) -> u32 {
        assert!(!logits.is_empty(), "logits must not be empty");

        // Fast path: pure greedy without repetition penalty.
        if (self.greedy || self.temp <= 0.0)
            && ((self.rep_penalty - 1.0).abs() < 1e-7 || recent_tokens.is_empty())
        {
            return argmax_lowest_tie(logits);
        }
        let cands = self.distribution(logits, recent_tokens);
        if self.greedy || self.temp <= 0.0 {
            return cands[0].0;
        }
        self.draw(&cands)
    }

    /// The `(token, weight)` candidates `sample` draws from, after every filter. Weights need not
    /// sum to 1. Greedy sampling has one candidate.
    pub fn distribution(&self, logits: &[f32], recent_tokens: &[u32]) -> Vec<(u32, f32)> {
        // Apply repetition penalty if enabled.
        let mut work = logits.to_vec();
        if (self.rep_penalty - 1.0).abs() >= 1e-7 && !recent_tokens.is_empty() {
            let pen = self.rep_penalty;
            // Deduplicate recent tokens cheaply via a small sorted copy or direct mark.
            let mut seen = recent_tokens.to_vec();
            seen.sort_unstable();
            seen.dedup();
            for tok in seen {
                let idx = tok as usize;
                if idx < work.len() {
                    if work[idx] > 0.0 {
                        work[idx] /= pen;
                    } else {
                        work[idx] *= pen;
                    }
                }
            }
        }

        if self.greedy || self.temp <= 0.0 {
            return vec![(argmax_lowest_tie(&work), 1.0)];
        }

        // Build candidate list `(token_id, scaled_logit)`.
        let inv_temp = 1.0 / self.temp;
        let mut cands: Vec<(u32, f32)> = work
            .iter()
            .enumerate()
            .map(|(i, &l)| (i as u32, l * inv_temp))
            .collect();

        // Sort descending by logit, with lowest token ID winning ties.
        let cmp_desc = |a: &(u32, f32), b: &(u32, f32)| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        };

        // Top-k truncation before softmax (partial sort for speed on 200k vocab).
        if self.top_k > 0 && self.top_k < cands.len() {
            cands.select_nth_unstable_by(self.top_k, cmp_desc);
            cands.truncate(self.top_k);
        }
        cands.sort_unstable_by(cmp_desc);

        // Softmax over surviving candidates.
        let max_l = cands[0].1;
        let mut sum_exp = 0.0f64;
        for &mut (_, ref mut v) in &mut cands {
            let p = ((*v - max_l) as f64).exp();
            *v = p as f32;
            sum_exp += p;
        }
        let inv_sum = (1.0 / sum_exp) as f32;
        for &mut (_, ref mut v) in &mut cands {
            *v *= inv_sum;
        }

        // Min-p filter: keep probabilities >= min_p * max_prob (always keep at least 1).
        if self.min_p > 0.0 {
            let thresh = self.min_p * cands[0].1;
            let keep = cands
                .iter()
                .position(|&(_, p)| p < thresh)
                .unwrap_or(cands.len())
                .max(1);
            cands.truncate(keep);
        }

        // Top-p (nucleus) filter: keep smallest prefix whose cumulative prob >= top_p.
        if self.top_p > 0.0 && self.top_p < 1.0 {
            let mut cum = 0.0f32;
            let mut keep = cands.len();
            for (i, &(_, p)) in cands.iter().enumerate() {
                cum += p;
                if cum >= self.top_p {
                    keep = (i + 1).max(1);
                    break;
                }
            }
            cands.truncate(keep);
        }

        cands
    }

    /// Draws from weighted candidates; consumes one random number.
    pub fn draw(&mut self, cands: &[(u32, f32)]) -> u32 {
        let total: f32 = cands.iter().map(|&(_, p)| p).sum();
        let target = self.rng.next_f32() * total;
        let mut acc = 0.0f32;
        for &(id, p) in cands {
            acc += p;
            if target < acc {
                return id;
            }
        }
        cands.last().unwrap().0
    }
}

/// Returns the index of the maximum finite logit, with the **lowest ID winning ties**
/// (strictly greater `>` comparison, matching `llama.cpp`).
#[inline]
pub fn argmax_lowest_tie(logits: &[f32]) -> u32 {
    let mut best_id = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_id = i;
        }
    }
    best_id as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_lowest_id_wins_ties() {
        let logits = [1.0f32, 5.0, 5.0, 3.0, 5.0];
        let mut s = Sampler::greedy();
        assert_eq!(s.sample(&logits, &[]), 1);
    }

    #[test]
    fn rep_penalty_demotes_recent_token() {
        let logits = [1.0f32, 4.0, 3.5];
        let mut s = Sampler::greedy();
        s.rep_penalty = 1.5; // 4.0 / 1.5 = 2.667 < 3.5
        assert_eq!(s.sample(&logits, &[1]), 2);
    }

    #[test]
    fn stochastic_sampler_is_deterministic_with_seed() {
        let logits = [0.2f32, 1.5, 1.4, 0.8, -0.5, 1.3];
        let mut s1 = Sampler::new(0.8, 4, 0.9, 0.05, 1.0, 12345);
        let mut s2 = Sampler::new(0.8, 4, 0.9, 0.05, 1.0, 12345);
        for _ in 0..16 {
            assert_eq!(s1.sample(&logits, &[]), s2.sample(&logits, &[]));
        }
    }
}

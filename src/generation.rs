//! The decode loop shared by every backend, and why a reply ended.

use std::ops::ControlFlow;
use std::time::Instant;

use crate::chat::StopCriteria;
use crate::sampler::Sampler;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum FinishReason {
    StopToken,
    StopString,
    /// Reached `max_tokens`.
    #[default]
    Length,
    /// The model context cannot take another token.
    ContextFull,
    /// The token consumer asked to stop.
    Cancelled,
}

impl FinishReason {
    /// OpenAI `finish_reason`.
    pub fn api_str(self) -> &'static str {
        match self {
            Self::StopToken | Self::StopString => "stop",
            Self::Length | Self::ContextFull | Self::Cancelled => "length",
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::StopToken => "stop_token",
            Self::StopString => "stop_string",
            Self::Length => "length",
            Self::ContextFull => "context_full",
            Self::Cancelled => "cancelled",
        }
    }
}

impl std::fmt::Display for FinishReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Order of the stop-string check and the token callback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopCheck {
    /// The token that completes a stop string is neither emitted nor counted (CPU engines).
    BeforeEmit,
    /// It is emitted and counted, then the reply ends (Metal and Core AI).
    AfterEmit,
}

/// What stop strings are matched against.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopText {
    /// The per-token pieces, concatenated.
    Pieces,
    /// All generated ids decoded together (SentencePiece pieces do not concatenate).
    Redecode,
}

/// Result of feeding a token back into the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Forward {
    /// The logits now describe the next token.
    Done,
    /// Nothing was run: the context has no room.
    ContextFull,
}

pub struct DecodeParams<'a> {
    pub sampler: &'a mut Sampler,
    pub stop: &'a StopCriteria,
    pub max_tokens: usize,
    pub stop_check: StopCheck,
    pub stop_text: StopText,
}

pub struct Generation {
    /// Accepted tokens; never the stop token.
    pub ids: Vec<u32>,
    /// Their pieces concatenated; with `BeforeEmit` it also holds the rejected piece.
    pub text: String,
    /// Forward passes run.
    pub forwards: usize,
    pub finish: FinishReason,
    /// Last accepted token if it was never forwarded, so it is missing from the KV cache.
    pub pending: Option<u32>,
    /// When the first token was sampled.
    pub first_sample: Option<Instant>,
}

/// Samples from `logits` and feeds each token back through `forward` until something ends the
/// reply. `history` is the sampler's view and grows by every accepted token.
pub fn generate<E>(
    params: DecodeParams<'_>,
    logits: &mut Vec<f32>,
    history: &mut Vec<u32>,
    decode: impl Fn(&[u32]) -> String,
    mut forward: impl FnMut(u32, &mut Vec<f32>) -> Result<Forward, E>,
    mut on_token: impl FnMut(u32, &str) -> ControlFlow<()>,
) -> Result<Generation, E> {
    let DecodeParams {
        sampler,
        stop,
        max_tokens,
        stop_check,
        stop_text,
    } = params;
    let mut out = Generation {
        ids: Vec::new(),
        text: String::new(),
        forwards: 0,
        finish: FinishReason::Length,
        pending: None,
        first_sample: None,
    };
    for step in 0..max_tokens {
        let next = sampler.sample(logits, history);
        if step == 0 {
            out.first_sample = Some(Instant::now());
        }
        if stop.is_stop_token(next) {
            out.finish = FinishReason::StopToken;
            break;
        }
        let piece = decode(&[next]);
        out.text.push_str(&piece);
        if stop_check == StopCheck::BeforeEmit && stop.matches_stop_string(&out.text) {
            out.finish = FinishReason::StopString;
            break;
        }

        history.push(next);
        out.ids.push(next);
        out.pending = Some(next);
        if on_token(next, &piece).is_break() {
            out.finish = FinishReason::Cancelled;
            break;
        }
        if stop_check == StopCheck::AfterEmit {
            let stopped = match stop_text {
                StopText::Pieces => stop.matches_stop_string(&out.text),
                StopText::Redecode => stop.matches_stop_string(&decode(&out.ids)),
            };
            if stopped {
                out.finish = FinishReason::StopString;
                break;
            }
        }

        if step + 1 == max_tokens {
            break;
        }
        match forward(next, logits)? {
            Forward::Done => {
                out.forwards += 1;
                out.pending = None;
            }
            Forward::ContextFull => {
                out.finish = FinishReason::ContextFull;
                break;
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::convert::Infallible;

    const VOCAB: [&str; 4] = ["a", "b", "c", "<eos>"];

    fn one_hot(id: usize) -> Vec<f32> {
        (0..VOCAB.len())
            .map(|i| if i == id { 1.0 } else { 0.0 })
            .collect()
    }

    /// Greedy run of a model that emits `script` in order, with room for `room` forwards.
    fn run(
        script: &[usize],
        max_tokens: usize,
        stop_strings: &[&str],
        stop_check: StopCheck,
        room: usize,
        cancel_at: usize,
    ) -> (Generation, Vec<u32>, usize) {
        let stop = StopCriteria {
            stop_token_ids: vec![3],
            stop_strings: stop_strings.iter().map(|s| s.to_string()).collect(),
        };
        let mut sampler = Sampler::greedy();
        let mut logits = one_hot(script[0]);
        let mut history = vec![0u32];
        let (mut fed, mut emitted) = (0, 0);
        let params = DecodeParams {
            sampler: &mut sampler,
            stop: &stop,
            max_tokens,
            stop_check,
            stop_text: StopText::Pieces,
        };
        let out = generate(
            params,
            &mut logits,
            &mut history,
            |ids| ids.iter().map(|&i| VOCAB[i as usize]).collect(),
            |_, logits| {
                if fed == room {
                    return Ok::<_, Infallible>(Forward::ContextFull);
                }
                fed += 1;
                *logits = one_hot(script[fed]);
                Ok(Forward::Done)
            },
            |_, _| {
                emitted += 1;
                if emitted == cancel_at {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            },
        )
        .unwrap();
        (out, history, emitted)
    }

    const ABC: [usize; 4] = [0, 1, 2, 3];

    #[test]
    fn every_way_to_finish() {
        let (out, history, _) = run(&ABC, 8, &[], StopCheck::AfterEmit, 8, 0);
        assert_eq!(
            (out.finish, out.pending, out.forwards),
            (FinishReason::StopToken, None, 3)
        );
        assert_eq!(
            (out.ids, out.text.as_str(), history),
            (vec![0, 1, 2], "abc", vec![0, 0, 1, 2])
        );

        let (out, ..) = run(&ABC, 2, &[], StopCheck::AfterEmit, 8, 0);
        assert_eq!(
            (out.finish, out.pending, out.forwards),
            (FinishReason::Length, Some(1), 1)
        );

        let (out, ..) = run(&ABC, 8, &[], StopCheck::AfterEmit, 1, 0);
        assert_eq!(
            (out.finish, out.pending, out.forwards),
            (FinishReason::ContextFull, Some(1), 1)
        );

        let (out, ..) = run(&ABC, 8, &["b"], StopCheck::AfterEmit, 8, 2);
        assert_eq!(
            (out.finish, out.pending),
            (FinishReason::Cancelled, Some(1))
        );

        let (out, ..) = run(&ABC, 0, &[], StopCheck::AfterEmit, 8, 0);
        assert_eq!((out.finish, out.pending), (FinishReason::Length, None));
        assert!(out.ids.is_empty() && out.first_sample.is_none());
    }

    #[test]
    fn stop_string_order_decides_whether_the_last_token_is_emitted() {
        let (out, history, emitted) = run(&ABC, 8, &["b"], StopCheck::AfterEmit, 8, 0);
        assert_eq!(
            (out.finish, out.ids, emitted),
            (FinishReason::StopString, vec![0, 1], 2)
        );
        assert_eq!((out.pending, history), (Some(1), vec![0, 0, 1]));

        let (out, history, emitted) = run(&ABC, 8, &["b"], StopCheck::BeforeEmit, 8, 0);
        assert_eq!(
            (out.finish, out.ids, emitted),
            (FinishReason::StopString, vec![0], 1)
        );
        assert_eq!((out.pending, history), (None, vec![0, 0]));
    }

    #[test]
    fn api_strings() {
        use FinishReason::*;
        for (reason, api, log) in [
            (StopToken, "stop", "stop_token"),
            (StopString, "stop", "stop_string"),
            (Length, "length", "length"),
            (ContextFull, "length", "context_full"),
            (Cancelled, "length", "cancelled"),
        ] {
            assert_eq!((reason.api_str(), reason.to_string().as_str()), (api, log));
        }
    }
}

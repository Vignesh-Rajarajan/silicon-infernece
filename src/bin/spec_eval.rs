//! Runs the speculative decoding eval: every prompt at every `k`, one JSON line per generation.
//! Lines already in the output file are skipped, so an interrupted run resumes.
//!
//! `cargo run --release --bin spec_eval -- <target.gguf> <draft.gguf> <prompts.jsonl> <out.jsonl> [k,k,...]`
//! A `k` written as `a8` drafts up to 8 tokens adaptively; `n7` copies n-grams only, up to 7
//! tokens; `h7` tries an n-gram first and otherwise drafts adaptively.

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("spec_eval needs the Metal backend");
    std::process::exit(1);
}

#[cfg(target_os = "macos")]
fn main() -> std::io::Result<()> {
    eval::main()
}

#[cfg(target_os = "macos")]
mod eval {
    use std::collections::HashSet;
    use std::io::{self, Write};
    use std::path::Path;
    use std::time::Instant;

    use serde_json::{json, Value};
    use silicon_infer::chat::{ChatMessage, ChatTemplate, StopCriteria};
    use silicon_infer::gguf::GgufFile;
    use std::ops::ControlFlow;

    use silicon_infer::metal::spec::check_same_vocabulary;
    use silicon_infer::metal::{AnyMetalModel, MetalSpecModel};
    use silicon_infer::mmap::MmapFile;
    use silicon_infer::model::ModelConfig;
    use silicon_infer::sampler::Sampler;
    use silicon_infer::speculative::{
        generate_speculative, log_prob, Adaptive, NgramLookup, SpecModel, SpecParams,
        HIT_RATE_PRIOR,
    };
    use silicon_infer::tokenizer::Tokenizer;

    const MAX_CTX: usize = 2048;
    const CHUNK: usize = 16;
    const NGRAM: NgramLookup = NgramLookup { n: 6 };

    fn open(path: &str) -> io::Result<(GgufFile, MmapFile)> {
        Ok((GgufFile::open(Path::new(path), true)?, MmapFile::open(Path::new(path))?))
    }

    /// Mean log-probability the model gives `text`, one position per token after the first.
    fn text_logprob(model: &mut MetalSpecModel, ids: &[u32]) -> f64 {
        let first = model.load_prompt(&ids[..1]);
        let vocab = first.len();
        let mut total = log_prob(&first, ids[1]) as f64;
        let mut at = 1;
        while at + 1 < ids.len() {
            let t = (ids.len() - 1 - at).min(CHUNK);
            model.checkpoint();
            let rows = model.forward(&ids[at..at + t]);
            for i in 0..t {
                total += log_prob(&rows[i * vocab..(i + 1) * vocab], ids[at + i + 1]) as f64;
            }
            at += t;
        }
        total / (ids.len() - 1) as f64
    }

    pub fn main() -> io::Result<()> {
        let args: Vec<String> = std::env::args().skip(1).collect();
        if args.len() < 4 {
            eprintln!("usage: spec_eval <target.gguf> <draft.gguf> <prompts.jsonl> <out.jsonl> [k,k,...]");
            std::process::exit(2);
        }
        // (label in the results, most tokens per round, kind: ' ', 'a', 'n' or 'h')
        let configs: Vec<(Value, usize, char)> = args
            .get(4)
            .map_or("0,2,4,6,8,a8", String::as_str)
            .split(',')
            .map(|c| {
                let kind = c.chars().next().filter(|c| "anh".contains(*c)).unwrap_or(' ');
                let k: usize = c.trim_start_matches(kind).parse().expect("k must be a number");
                (if kind == ' ' { json!(k) } else { json!(c) }, k, kind)
            })
            .collect();
        let prompts: Vec<Value> = std::fs::read_to_string(&args[2])?
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(l).expect("prompt line"))
            .collect();
        let done: HashSet<(String, String)> = std::fs::read_to_string(&args[3])
            .unwrap_or_default()
            .lines()
            .filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .map(|r| (r["id"].as_str().unwrap_or("").to_string(), r["k"].to_string()))
            .collect();
        // An interrupted run can leave half a line, which must not swallow the next one.
        let torn = std::fs::read(&args[3]).is_ok_and(|b| b.last().is_some_and(|&c| c != b'\n'));
        let mut out = std::fs::OpenOptions::new().create(true).append(true).open(&args[3])?;
        if torn {
            writeln!(out)?;
        }

        let (t_gguf, t_mmap) = open(&args[0])?;
        let (d_gguf, d_mmap) = open(&args[1])?;
        check_same_vocabulary(&t_gguf, &d_gguf)?;
        let tok = Tokenizer::from_gguf(&t_gguf)?;
        let template = ChatTemplate::from_gguf(&t_gguf)?;
        let t_model = AnyMetalModel::load(ModelConfig::from_gguf(&t_gguf)?, &t_gguf, &t_mmap)?;
        let d_model = AnyMetalModel::load(ModelConfig::from_gguf(&d_gguf)?, &d_gguf, &d_mmap)?;
        let mut target = MetalSpecModel::new(&t_model, MAX_CTX)?;
        let mut draft = MetalSpecModel::new(&d_model, MAX_CTX)?;
        let stop = StopCriteria::default_for_tokenizer(&tok, Vec::new());

        // Both models on the same fixed text: a property of each model, independent of k.
        for p in &prompts {
            let id = p["id"].as_str().expect("id").to_string();
            let Some(reference) = p["reference"].as_str() else { continue };
            if done.contains(&(id.clone(), "\"reference\"".to_string())) {
                continue;
            }
            let ids = tok.encode(reference);
            if ids.len() < 2 {
                continue;
            }
            let row = json!({
                "id": id, "k": "reference", "workload": p["workload"], "tokens": ids.len() - 1,
                "target_logprob": text_logprob(&mut target, &ids),
                "draft_logprob": text_logprob(&mut draft, &ids),
            });
            writeln!(out, "{row}")?;
            eprintln!("{id}: reference scored");
        }

        // Warm both models so the first generation does not pay for wiring the weights.
        target.load_prompt(&[1000, 1001]);
        draft.load_prompt(&[1000, 1001]);

        for (n, p) in prompts.iter().enumerate() {
            let id = p["id"].as_str().expect("id").to_string();
            let messages = [ChatMessage::user(p["prompt"].as_str().expect("prompt"))];
            let rendered = template
                .render_with(&messages, None, Some(false))
                .map_err(|e| io::Error::other(e.to_string()))?;
            let prompt_ids = tok.encode_prompt(&rendered, true);
            let max_tokens = p["max_tokens"].as_u64().unwrap_or(128) as usize;
            let temp = p["temp"].as_f64().unwrap_or(0.0) as f32;
            // Rotate the order so that no config always runs on the coolest machine.
            for j in 0..configs.len() {
                let (label, k, kind) = &configs[(n + j) % configs.len()];
                let (k, kind) = (*k, *kind);
                let drafts_with_model = k > 0 && kind != 'n';
                if done.contains(&(id.clone(), label.to_string())) {
                    continue;
                }
                let mut sampler = if temp <= 0.0 {
                    Sampler::greedy()
                } else {
                    Sampler::new(temp, 40, 0.95, 0.05, 1.0, 42)
                };
                let t0 = Instant::now();
                let logits = target.load_prompt(&prompt_ids);
                if drafts_with_model {
                    draft.load_prompt(&prompt_ids);
                }
                let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let t1 = Instant::now();
                let (run, stats) = generate_speculative(
                    &mut target,
                    drafts_with_model.then_some(&mut draft),
                    SpecParams {
                        k,
                        ngram: matches!(kind, 'n' | 'h').then_some(NGRAM),
                        sampler: &mut sampler,
                        adaptive: matches!(kind, 'a' | 'h').then(Adaptive::default),
                        hit_rate: HIT_RATE_PRIOR,
                        stop: &stop,
                        max_tokens,
                    },
                    &prompt_ids,
                    &logits,
                    |ids| tok.decode(ids),
                    |_, _| ControlFlow::Continue(()),
                );
                let decode_ms = t1.elapsed().as_secs_f64() * 1000.0;
                let mean_logprob = stats.logprobs.iter().map(|&l| l as f64).sum::<f64>()
                    / stats.logprobs.len().max(1) as f64;
                let row = json!({
                    "id": id, "k": label, "workload": p["workload"], "temp": temp,
                    "tokens": run.ids.len(), "finish": run.finish.as_str(), "text": run.text,
                    "ids": run.ids, "margins": stats.margins,
                    "prefill_ms": prefill_ms, "decode_ms": decode_ms,
                    "rounds": stats.rounds, "drafted": stats.drafted, "accepted": stats.accepted,
                    "checked_at": stats.checked_at, "accepted_at": stats.accepted_at,
                    "ngram_drafted": stats.ngram_drafted, "ngram_accepted": stats.ngram_accepted,
                    "draft_ms": stats.draft_ms, "checkpoint_ms": stats.checkpoint_ms,
                    "verify_ms": stats.verify_ms,
                    "rollback_ms": stats.rollback_ms, "mean_logprob": mean_logprob,
                });
                writeln!(out, "{row}")?;
                eprintln!(
                    "{id} k={label}: {} tok in {:.1} s ({:.2} tok/s), accepted {}/{}",
                    run.ids.len(),
                    decode_ms / 1000.0,
                    run.ids.len() as f64 / (decode_ms / 1000.0),
                    stats.accepted,
                    stats.drafted,
                );
            }
        }
        Ok(())
    }
}

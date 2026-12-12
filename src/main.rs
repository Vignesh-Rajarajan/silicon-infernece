use std::env;
use std::process;
use std::time::Instant;

use inkling_rs::config::Inkling2Config;
use inkling_rs::gguf::GgufFile;
use inkling_rs::mmap::MmapFile;
use inkling_rs::model::inkling::{ForwardOpts, Inkling2Model};
use inkling_rs::model::kv_cache::ModelState;
use inkling_rs::ops::norm::softmax_inplace;
use inkling_rs::tokenizer::Tokenizer;

const DEFAULT_MODEL_PATH: &str =
    "/Users/vignesh/Desktop/infer-engine/inkling-gguf/Inkling-2-Mini-UD-IQ1_S.gguf";

fn main() {
    let args: Vec<String> = env::args().collect();
    let prompt = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("The capital of France is");
    let env_model = env::var("INKLING_MODEL").ok();
    let path = args
        .get(2)
        .map(String::as_str)
        .or(env_model.as_deref())
        .unwrap_or(DEFAULT_MODEL_PATH);

    let opts = ForwardOpts::from_env();
    let trace_enabled = env::var_os("INKLING_TRACE").is_some();

    let t0 = Instant::now();
    let gguf = GgufFile::open(path, true).unwrap_or_else(|e| {
        eprintln!("Failed to open GGUF '{path}': {e}");
        process::exit(1);
    });
    let cfg = Inkling2Config::from_gguf(&gguf).expect("Config parse failed");
    let tok = Tokenizer::from_gguf(&gguf).expect("Tokenizer load failed");
    let mmap = MmapFile::open(path).expect("mmap failed");
    let model = Inkling2Model::load(cfg.clone(), &gguf, &mmap).expect("Model load failed");
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

    println!("=== inkling-rs :: Milestone 4 (CPU Reference Forward Pass) ===");
    println!(
        "Loaded {} (24 layers -> {} visits) in {:.2} ms (ggml_emu={})",
        cfg.name,
        cfg.total_visits(),
        load_ms,
        opts.emulate_ggml
    );

    let ids = tok.encode(prompt);
    println!("Prompt:   {:?}", prompt);
    println!("TokenIDs: {:?} ({} tokens)", ids, ids.len());

    let mut state = ModelState::new(&cfg);
    let mut logits = Vec::new();

    let t_fwd = Instant::now();
    for (idx, &tid) in ids.iter().enumerate() {
        let is_last = idx + 1 == ids.len();
        let t_tok = Instant::now();
        let mut trace_cb = |name: &str, visit: usize, data: &[f32]| {
            if idx == 0
                && (visit == 0
                    || (name == "l_out"
                        && matches!(visit, 0 | 1 | 5 | 6 | 11 | 12 | 17 | 18 | 29 | 30 | 41 | 42 | 47)))
            {
                let preview_len = data.len().min(3);
                eprintln!("[TRACE v={visit:2}] {name}[0..{preview_len}] = {:.4?}", &data[..preview_len]);
            }
        };
        let tracer: Option<&mut dyn FnMut(&str, usize, &[f32])> = if trace_enabled {
            Some(&mut trace_cb)
        } else {
            None
        };
        logits = model.forward_token(tid, &mut state, is_last, opts, tracer);
        let tok_ms = t_tok.elapsed().as_secs_f64() * 1000.0;
        println!(
            "  step {}/{}: token {:>6} ({:?}) -> {:.1} ms",
            idx + 1,
            ids.len(),
            tid,
            tok.decode(&[tid]),
            tok_ms
        );
    }
    let total_s = t_fwd.elapsed().as_secs_f64();
    println!(
        "\nPrefill finished in {:.2} s ({:.2} tok/s f32 CPU, {} rayon threads)",
        total_s,
        ids.len() as f64 / total_s.max(1e-6),
        rayon::current_num_threads()
    );

    // Show top-10 predicted next tokens.
    let mut probs = logits.clone();
    softmax_inplace(&mut probs);

    let mut ranked: Vec<(usize, f32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &l)| (i, l, probs[i]))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

    let n = logits.len();
    let sum: f32 = logits.iter().sum();
    println!(
        "\nLogit check: [{:.4}, {:.4}, {:.4}, ..., {:.4}, {:.4}, {:.4}]  sum = {:.4}",
        logits[0],
        logits[1],
        logits[2],
        logits[n - 3],
        logits[n - 2],
        logits[n - 1],
        sum
    );

    println!("\n--- Top-10 Next Token Predictions ---");
    for (rank, &(tid, logit, prob)) in ranked.iter().take(10).enumerate() {
        println!(
            "  {:>2}. id={:<6} logit={:>7.3}  prob={:>6.2}%  text={:?}",
            rank + 1,
            tid,
            logit,
            prob * 100.0,
            tok.decode(&[tid as u32])
        );
    }
}

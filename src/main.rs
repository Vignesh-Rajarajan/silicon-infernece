use std::collections::HashMap;
use std::env;
use std::io::{self, Write};
use std::process;
use std::time::Instant;

use inkling_rs::chat::{ChatMessage, ChatTemplate, StopCriteria};
use inkling_rs::config::Inkling2Config;
use inkling_rs::engine::Engine;
use inkling_rs::gguf::GgufFile;
use inkling_rs::mmap::MmapFile;
use inkling_rs::model::inkling::{ForwardOpts, Inkling2Model};
use inkling_rs::model::kv_cache::ModelState;
use inkling_rs::sampler::Sampler;
use inkling_rs::tokenizer::Tokenizer;

#[cfg(target_os = "macos")]
use inkling_rs::metal::{percentiles, MetalModel, MetalTokenStats};

const DEFAULT_MODEL_PATH: &str =
    "/Users/vignesh/Desktop/infer-engine/inkling-gguf/Inkling-2-Mini-UD-IQ1_S.gguf";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Backend {
    Cpu,
    Metal,
}

struct Cli {
    model_path: String,
    prompt: String,
    system_prompt: Option<String>,
    backend: Backend,
    check: bool,
    bench: bool,
    profile: bool,
    chat: bool,
    greedy: bool,
    max_tokens: usize,
    emu: bool,
    reasoning_effort: Option<f32>,
    temp: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    rep_penalty: f32,
    seed: u64,
    stop_strings: Vec<String>,
}

fn print_usage() {
    eprintln!(
        "Usage: inkling-rs [options] [prompt]\n\
         \x20 -m, --model <path>        GGUF model path (or $INKLING_MODEL)\n\
         \x20 -p, --prompt <text>       Input prompt (default: \"The capital of France is\")\n\
         \x20     --backend <cpu|metal> Execution backend (default: cpu)\n\
         \x20     --check               Side-by-side CPU vs Metal parity check (every visit + 32 greedy tok)\n\
         \x20     --bench               Print per-token latency, GPU time, bytes read, GB/s, and p50/p95\n\
         \x20     --profile             Print per-stage GPU time and bandwidth breakdown for 1 warm decode token\n\
         \x20     --chat                Render prompt with GGUF tokenizer.chat_template\n\
         \x20     --system <text>       Optional system message (used with --chat)\n\
         \x20     --effort <0.0..0.99>  Thinking effort level (used with --chat)\n\
         \x20     --greedy              Greedy argmax decoding (lowest ID wins ties)\n\
         \x20 -n, --max-tokens <N>      Max new tokens to generate (default: 64; 32 with --check)\n\
         \x20     --emu                 Enable GGML Q8_K/Q8_0/f16 CPU emulation (or $INKLING_Q8_EMU=1)\n\
         \x20     --temp <f>            Sampling temperature (default: 0.7; ignored if --greedy)\n\
         \x20     --top-k <N>           Top-k cutoff (default: 40; 0 disables)\n\
         \x20     --top-p <f>           Top-p nucleus cutoff (default: 0.95)\n\
         \x20     --min-p <f>           Min-p cutoff (default: 0.05)\n\
         \x20     --rep-penalty <f>     Repetition penalty (default: 1.0)\n\
         \x20     --seed <u64>          PRNG seed (default: 42)\n\
         \x20     --stop <str>          Extra stop string (repeatable)\n\
         \x20 -h, --help                Show this help"
    );
}

fn parse_cli() -> Cli {
    let mut model_path = env::var("INKLING_MODEL").unwrap_or_else(|_| DEFAULT_MODEL_PATH.to_string());
    let mut prompt: Option<String> = None;
    let mut system_prompt: Option<String> = None;
    let mut backend = Backend::Cpu;
    let mut check = false;
    let mut bench = false;
    let mut profile = false;
    let mut chat = false;
    let mut greedy = false;
    let mut max_tokens: usize = 64;
    let mut max_tokens_explicit = false;
    let mut emu = ForwardOpts::from_env().emulate_ggml;
    let mut reasoning_effort: Option<f32> = None;
    let mut temp: f32 = 0.7;
    let mut top_k: usize = 40;
    let mut top_p: f32 = 0.95;
    let mut min_p: f32 = 0.05;
    let mut rep_penalty: f32 = 1.0;
    let mut seed: u64 = 42;
    let mut stop_strings: Vec<String> = Vec::new();

    let args: Vec<String> = env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_usage();
                process::exit(0);
            }
            "-m" | "--model" if i + 1 < args.len() => {
                model_path = args[i + 1].clone();
                i += 2;
            }
            "-p" | "--prompt" if i + 1 < args.len() => {
                prompt = Some(args[i + 1].clone());
                i += 2;
            }
            "--backend" if i + 1 < args.len() => {
                backend = match args[i + 1].to_ascii_lowercase().as_str() {
                    "cpu" => Backend::Cpu,
                    "metal" | "gpu" => Backend::Metal,
                    other => {
                        eprintln!("Unknown backend '{other}' (expected 'cpu' or 'metal')");
                        process::exit(1);
                    }
                };
                i += 2;
            }
            "--check" => {
                check = true;
                i += 1;
            }
            "--bench" => {
                bench = true;
                i += 1;
            }
            "--profile" => {
                profile = true;
                i += 1;
            }
            "--system" if i + 1 < args.len() => {
                system_prompt = Some(args[i + 1].clone());
                i += 2;
            }
            "--chat" => {
                chat = true;
                i += 1;
            }
            "--greedy" => {
                greedy = true;
                i += 1;
            }
            "-n" | "--max-tokens" if i + 1 < args.len() => {
                max_tokens = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("Invalid integer for {}: {}", args[i], args[i + 1]);
                    process::exit(1);
                });
                max_tokens_explicit = true;
                i += 2;
            }
            "--emu" => {
                emu = true;
                i += 1;
            }
            "--effort" if i + 1 < args.len() => {
                reasoning_effort = Some(args[i + 1].parse().expect("--effort must be a float"));
                i += 2;
            }
            "--temp" if i + 1 < args.len() => {
                temp = args[i + 1].parse().expect("--temp must be a float");
                i += 2;
            }
            "--top-k" if i + 1 < args.len() => {
                top_k = args[i + 1].parse().expect("--top-k must be an integer");
                i += 2;
            }
            "--top-p" if i + 1 < args.len() => {
                top_p = args[i + 1].parse().expect("--top-p must be a float");
                i += 2;
            }
            "--min-p" if i + 1 < args.len() => {
                min_p = args[i + 1].parse().expect("--min-p must be a float");
                i += 2;
            }
            "--rep-penalty" if i + 1 < args.len() => {
                rep_penalty = args[i + 1].parse().expect("--rep-penalty must be a float");
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                seed = args[i + 1].parse().expect("--seed must be a u64");
                i += 2;
            }
            "--stop" if i + 1 < args.len() => {
                stop_strings.push(args[i + 1].clone());
                i += 2;
            }
            other if !other.starts_with('-') && prompt.is_none() => {
                prompt = Some(other.to_string());
                i += 1;
            }
            other => {
                eprintln!("Unknown or incomplete argument: {other}");
                print_usage();
                process::exit(1);
            }
        }
    }

    if check && !max_tokens_explicit {
        max_tokens = 32;
    }

    Cli {
        model_path,
        prompt: prompt.unwrap_or_else(|| "The capital of France is".to_string()),
        system_prompt,
        backend,
        check,
        bench,
        profile,
        chat,
        greedy,
        max_tokens,
        emu,
        reasoning_effort,
        temp,
        top_k,
        top_p,
        min_p,
        rep_penalty,
        seed,
        stop_strings,
    }
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = (na * nb).sqrt();
    if denom == 0.0 {
        if na == 0.0 && nb == 0.0 {
            1.0
        } else {
            0.0
        }
    } else {
        dot / denom
    }
}

fn argmax_id(logits: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

fn render_prompt(cli: &Cli, gguf: &GgufFile) -> String {
    if cli.chat {
        let tmpl = ChatTemplate::from_gguf(gguf).unwrap_or_else(|e| {
            eprintln!("Failed to load chat template: {e}");
            process::exit(1);
        });
        let mut msgs = Vec::new();
        if let Some(sys) = &cli.system_prompt {
            msgs.push(ChatMessage::system(sys));
        }
        msgs.push(ChatMessage::user(&cli.prompt));
        tmpl.render(&msgs, cli.reasoning_effort).unwrap_or_else(|e| {
            eprintln!("Failed to render chat template: {e}");
            process::exit(1);
        })
    } else {
        cli.prompt.clone()
    }
}

fn build_sampler(cli: &Cli) -> Sampler {
    if cli.greedy {
        let mut s = Sampler::greedy();
        s.rep_penalty = cli.rep_penalty;
        s
    } else {
        Sampler::new(
            cli.temp,
            cli.top_k,
            cli.top_p,
            cli.min_p,
            cli.rep_penalty,
            cli.seed,
        )
    }
}

#[cfg(target_os = "macos")]
fn run_metal_check(
    cli: &Cli,
    cfg: &Inkling2Config,
    gguf: &GgufFile,
    mmap: &MmapFile,
    tok: &Tokenizer,
    rendered_prompt: &str,
) {
    let t0 = Instant::now();
    let cpu_model = Inkling2Model::load(cfg.clone(), gguf, mmap).expect("CPU model load failed");
    let gpu_model = MetalModel::load(cfg.clone(), gguf, mmap).expect("Metal model load failed");
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let prompt_ids = tok.encode(rendered_prompt);
    assert!(!prompt_ids.is_empty(), "prompt encoded to 0 tokens");

    eprintln!(
        "Loaded CPU + Metal ({}) in {:.2} ms | prompt_tokens={} | check_decode_tokens={}",
        gpu_model.dev.name(),
        load_ms,
        prompt_ids.len(),
        cli.max_tokens
    );

    let mut cpu_state = ModelState::new(cfg);
    let mut gpu_state = gpu_model.new_state().expect("MetalState alloc failed");
    let cpu_opts = ForwardOpts {
        emulate_ggml: false,
    };

    let mut min_node_cos = 1.0f64;
    let mut worst_node = String::new();
    let mut bad_nodes = 0usize;
    let mut last_cpu_logits = Vec::new();
    let mut last_gpu_logits = Vec::new();

    // 1. Prompt prefill with full per-visit trace comparison
    for (step, &tid) in prompt_ids.iter().enumerate() {
        let is_last = step + 1 == prompt_ids.len();
        let mut cpu_nodes: HashMap<(String, usize), Vec<f32>> = HashMap::new();
        {
            let mut cb = |name: &str, v: usize, data: &[f32]| {
                if matches!(name, "embd_normed" | "attn_out" | "ffn_moe_out" | "l_out") {
                    cpu_nodes.insert((name.to_string(), v), data.to_vec());
                }
            };
            last_cpu_logits =
                cpu_model.forward_token(tid, &mut cpu_state, is_last, cpu_opts, Some(&mut cb));
        }

        last_gpu_logits = gpu_model.forward_token_traced(
            tid,
            &mut gpu_state,
            is_last,
            |name, v, gpu_data| {
                if let Some(cpu_data) = cpu_nodes.get(&(name.to_string(), v)) {
                    let c = cosine_sim(cpu_data, gpu_data);
                    if c < min_node_cos {
                        min_node_cos = c;
                        worst_node = format!("step={step} v={v} {name}");
                    }
                    if c < 0.999 {
                        bad_nodes += 1;
                        if bad_nodes <= 12 {
                            eprintln!("  [WARN] step={step} v={v} {name}: cos={c:.6}");
                        }
                    }
                }
            },
        );
    }

    let prompt_logits_cos = cosine_sim(&last_cpu_logits, &last_gpu_logits);
    eprintln!(
        "\n=== Prefill Node Parity (CPU f32 vs Metal) ===\n\
         \x20 min_node_cos : {:.6} (worst: {})\n\
         \x20 nodes < 0.999: {}\n\
         \x20 logits cos   : {:.6}",
        min_node_cos, worst_node, bad_nodes, prompt_logits_cos
    );

    // 2. Greedy decode parity over `cli.max_tokens` tokens
    let mut cpu_next = argmax_id(&last_cpu_logits);
    let mut gpu_next = argmax_id(&last_gpu_logits);
    let mut matched = 0usize;
    let mut min_logit_cos = prompt_logits_cos;

    let mut cpu_tokens = Vec::with_capacity(cli.max_tokens);
    let mut gpu_tokens = Vec::with_capacity(cli.max_tokens);

    for step in 0..cli.max_tokens {
        cpu_tokens.push(cpu_next);
        gpu_tokens.push(gpu_next);
        if cpu_next == gpu_next {
            matched += 1;
        } else {
            eprintln!(
                "  [DIFF] decode tok {step}: cpu={} ({:?}) != metal={} ({:?})",
                cpu_next,
                tok.decode(&[cpu_next]),
                gpu_next,
                tok.decode(&[gpu_next])
            );
        }

        if step + 1 < cli.max_tokens {
            let cpu_l = cpu_model.forward_token(cpu_next, &mut cpu_state, true, cpu_opts, None);
            let (gpu_l, _) = gpu_model.forward_token(gpu_next, &mut gpu_state, true);
            let c = cosine_sim(&cpu_l, &gpu_l);
            if c < min_logit_cos {
                min_logit_cos = c;
            }
            cpu_next = argmax_id(&cpu_l);
            gpu_next = argmax_id(&gpu_l);
        }
    }

    // 3. Step 3 Batched/Chunked Prefill parity check (logits + 1st decode step against CPU f32)
    let mut chunk_state = gpu_model.new_state().expect("MetalState alloc failed");
    let (chunk_logits, chunk_st) = gpu_model.prefill(&prompt_ids, &mut chunk_state);
    let chunk_logits_cos = cosine_sim(&last_cpu_logits, &chunk_logits);
    let chunk_next = argmax_id(&chunk_logits);
    let mut chunk_dec_ok = chunk_next == cpu_tokens[0];
    if cli.max_tokens > 1 {
        let (chunk_l1, _) = gpu_model.forward_token(chunk_next, &mut chunk_state, true);
        let c1_next = argmax_id(&chunk_l1);
        chunk_dec_ok = chunk_dec_ok && (c1_next == cpu_tokens[1]);
    }
    let chunk_ok = chunk_logits_cos > 0.999 && chunk_dec_ok;

    let node_ok = min_node_cos > 0.999;
    let tok_ok = matched == cli.max_tokens;
    eprintln!(
        "\n=== M6 Metal Check Exit Gate ===\n\
         \x20 every node cos > 0.999 : {} ({:.6})\n\
         \x20 decode logits min_cos  : {:.6}\n\
         \x20 greedy token parity    : {} ({}/{})\n\
         \x20 chunked prefill parity : {} (logits_cos={:.6}, gpu={:.1} ms, {:.1} tok/s)",
        if node_ok { "PASS" } else { "FAIL" },
        min_node_cos,
        min_logit_cos,
        if tok_ok { "PASS" } else { "FAIL" },
        matched,
        cli.max_tokens,
        if chunk_ok { "PASS" } else { "FAIL" },
        chunk_logits_cos,
        chunk_st.gpu_ms,
        if chunk_st.wall_ms > 0.0 { prompt_ids.len() as f64 / (chunk_st.wall_ms / 1000.0) } else { 0.0 },
    );
    eprintln!("  Metal text: {}{}", cli.prompt, tok.decode(&gpu_tokens));

    if !node_ok || !tok_ok || !chunk_ok {
        process::exit(1);
    }
}

#[cfg(target_os = "macos")]
fn run_metal(
    cli: &Cli,
    cfg: &Inkling2Config,
    gguf: &GgufFile,
    mmap: &MmapFile,
    tok: &Tokenizer,
    rendered_prompt: &str,
) {
    let t0 = Instant::now();
    let model = MetalModel::load(cfg.clone(), gguf, mmap).expect("Metal model load failed");
    let mut state = model.new_state().expect("MetalState alloc failed");
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut sampler = build_sampler(cli);
    let stop = StopCriteria::default_for_tokenizer(tok, cli.stop_strings.clone());

    eprintln!(
        "Loaded {} on Metal ({}) in {:.2} ms | mode={} | bench={}",
        cfg.name,
        model.dev.name(),
        load_ms,
        if cli.chat { "chat" } else { "raw" },
        cli.bench
    );

    let prompt_ids = tok.encode(rendered_prompt);
    assert!(!prompt_ids.is_empty(), "prompt encoded to 0 tokens");

    if !cli.chat && !cli.bench {
        print!("{}", cli.prompt);
        let _ = io::stdout().flush();
    }

    // Batched / chunked Metal prefill (up to MAX_PREFILL_CHUNK = 32 tokens per chunk)
    let tp0 = Instant::now();
    let (mut last_logits, prefill_stats) = model.prefill(&prompt_ids, &mut state);
    let prefill_ms = tp0.elapsed().as_secs_f64() * 1000.0;

    // Decode loop
    let mut history = prompt_ids.clone();
    let mut generated_text = String::new();
    let mut token_stats: Vec<MetalTokenStats> = Vec::with_capacity(cli.max_tokens);
    let mut generated_tokens = 0usize;

    if cli.bench {
        eprintln!(
            "\n{:>4} | {:>9} | {:>9} | {:>10} | {:>9} | {:>10}",
            "tok", "wall_ms", "gpu_ms", "read_MB", "gpu_GB/s", "%_100GB/s"
        );
    }

    let td0 = Instant::now();
    for step in 0..cli.max_tokens {
        let next_id = sampler.sample(&last_logits, &history);
        if stop.is_stop_token(next_id) {
            break;
        }
        let piece = tok.decode(&[next_id]);
        generated_text.push_str(&piece);
        generated_tokens += 1;
        history.push(next_id);

        if !cli.bench {
            print!("{piece}");
            let _ = io::stdout().flush();
        }

        if stop.matches_stop_string(&generated_text) {
            break;
        }

        if step + 1 < cli.max_tokens {
            let (logits, st) = model.forward_token(next_id, &mut state, true);
            last_logits = logits;
            if cli.bench {
                eprintln!(
                    "{:>4} | {:>9.2} | {:>9.2} | {:>10.1} | {:>9.2} | {:>9.1}%",
                    step + 1,
                    st.wall_ms,
                    st.gpu_ms,
                    st.bytes_read as f64 / 1e6,
                    st.gpu_gb_s(),
                    st.pct_peak(),
                );
            }
            token_stats.push(st);
        }
    }
    let decode_ms = td0.elapsed().as_secs_f64() * 1000.0;

    if !cli.bench {
        println!();
    } else {
        println!("\n{}{}", if cli.chat { "" } else { &cli.prompt }, generated_text);
    }

    let decode_fwds = token_stats.len();
    let avg_ms = if decode_fwds > 0 {
        decode_ms / decode_fwds as f64
    } else {
        0.0
    };
    let tok_s = if decode_ms > 0.0 && decode_fwds > 0 {
        decode_fwds as f64 / (decode_ms / 1000.0)
    } else {
        0.0
    };
    let prefill_tok_s = if prefill_ms > 0.0 {
        prompt_ids.len() as f64 / (prefill_ms / 1000.0)
    } else {
        0.0
    };
    let prefill_gpu_tok_s = if prefill_stats.gpu_ms > 0.0 {
        prompt_ids.len() as f64 / (prefill_stats.gpu_ms / 1000.0)
    } else {
        0.0
    };

    eprintln!(
        "\n[timings] prefill: {} tok in {:.1} ms wall ({:.2} tok/s), {:.1} ms gpu ({:.2} tok/s) | decode: {} tok ({} fwd) in {:.1} ms ({:.1} ms/tok, {:.2} tok/s)",
        prompt_ids.len(),
        prefill_ms,
        prefill_tok_s,
        prefill_stats.gpu_ms,
        prefill_gpu_tok_s,
        generated_tokens,
        decode_fwds,
        decode_ms,
        avg_ms,
        tok_s,
    );

    if !token_stats.is_empty() {
        let walls: Vec<f64> = token_stats.iter().map(|s| s.wall_ms).collect();
        let gpus: Vec<f64> = token_stats.iter().map(|s| s.gpu_ms).collect();
        let bws: Vec<f64> = token_stats.iter().map(|s| s.gpu_gb_s()).collect();
        let (w50, w95) = percentiles(&walls);
        let (g50, g95) = percentiles(&gpus);
        let (bw50, bw95) = percentiles(&bws);
        eprintln!(
            "[metal]   wall p50={:.2} ms p95={:.2} ms | gpu p50={:.2} ms p95={:.2} ms | bw p50={:.2} GB/s ({:.1}% peak) p95={:.2} GB/s",
            w50, w95, g50, g95, bw50, bw50, bw95
        );
    }

    if cli.profile {
        let rows = model.profile_token(*history.last().unwrap(), &mut state);
        let total_ms: f64 = rows.iter().map(|r| r.1).sum();
        let total_b: u64 = rows.iter().map(|r| r.2).sum();
        eprintln!(
            "\n=== Metal Per-Stage GPU Profile (1 warm decode token) ===\n{:26} | {:>8} | {:>6} | {:>9} | {:>8} | {:>5}",
            "stage", "gpu_ms", "%_tot", "read_MB", "GB/s", "calls"
        );
        for (name, ms, bytes, calls) in &rows {
            let pct = if total_ms > 0.0 { (*ms / total_ms) * 100.0 } else { 0.0 };
            let mb = *bytes as f64 / 1e6;
            let gbs = if *ms > 0.0 { (*bytes as f64) / (*ms * 1e6) } else { 0.0 };
            eprintln!("{:26} | {:>8.2} | {:>5.1}% | {:>9.1} | {:>8.1} | {:>5}", name, ms, pct, mb, gbs, calls);
        }
        let tot_gbs = if total_ms > 0.0 { (total_b as f64) / (total_ms * 1e6) } else { 0.0 };
        eprintln!(
            "{:26} | {:>8.2} | {:>5.1}% | {:>9.1} | {:>8.1} |",
            "TOTAL", total_ms, 100.0, total_b as f64 / 1e6, tot_gbs
        );
    }
}

fn main() {
    let cli = parse_cli();

    let t0 = Instant::now();
    let gguf = GgufFile::open(&cli.model_path, true).unwrap_or_else(|e| {
        eprintln!("Failed to open GGUF '{}': {e}", cli.model_path);
        process::exit(1);
    });
    let cfg = Inkling2Config::from_gguf(&gguf).expect("Config parse failed");
    let tok = Tokenizer::from_gguf(&gguf).expect("Tokenizer load failed");
    let mmap = MmapFile::open(&cli.model_path).expect("mmap failed");
    let rendered_prompt = render_prompt(&cli, &gguf);

    match cli.backend {
        Backend::Metal => {
            #[cfg(target_os = "macos")]
            {
                if cli.check {
                    run_metal_check(&cli, &cfg, &gguf, &mmap, &tok, &rendered_prompt);
                } else {
                    run_metal(&cli, &cfg, &gguf, &mmap, &tok, &rendered_prompt);
                }
                return;
            }
            #[cfg(not(target_os = "macos"))]
            {
                eprintln!("--backend metal is only supported on macOS");
                process::exit(1);
            }
        }
        Backend::Cpu => {}
    }

    let model = Inkling2Model::load(cfg.clone(), &gguf, &mmap).expect("Model load failed");
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let opts = ForwardOpts {
        emulate_ggml: cli.emu,
    };
    let mut sampler = build_sampler(&cli);
    let stop = StopCriteria::default_for_tokenizer(&tok, cli.stop_strings);

    eprintln!(
        "Loaded {} (24 layers -> {} visits) in {:.2} ms | emu={} | mode={} | threads={}",
        cfg.name,
        cfg.total_visits(),
        load_ms,
        opts.emulate_ggml,
        if cli.chat { "chat" } else { "raw" },
        rayon::current_num_threads()
    );

    let mut engine = Engine::new(&model, &tok, opts);
    if !cli.chat {
        print!("{}", cli.prompt);
        let _ = io::stdout().flush();
    }

    let stats = engine.generate(&rendered_prompt, cli.max_tokens, &mut sampler, &stop, |_id, piece| {
        print!("{piece}");
        let _ = io::stdout().flush();
    });
    println!();

    eprintln!(
        "\n[timings] prefill: {} tok in {:.1} ms ({:.2} tok/s) | decode: {} tok ({} fwd) in {:.1} ms ({:.1} ms/tok, {:.2} tok/s)",
        stats.prompt_tokens,
        stats.prefill_ms,
        stats.prefill_tok_per_s(),
        stats.generated_tokens,
        stats.decode_forward_steps,
        stats.decode_ms,
        stats.decode_ms_per_tok(),
        stats.decode_tok_per_s(),
    );
}

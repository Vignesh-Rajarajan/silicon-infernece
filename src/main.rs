use std::collections::HashMap;
#[cfg(target_os = "macos")]
use std::convert::Infallible;
use std::env;
use std::io::{self, BufRead, Write};
#[cfg(target_os = "macos")]
use std::ops::ControlFlow;
use std::path::PathBuf;
use std::process;
use std::time::Instant;

use silicon_infer::chat::{
    ends_in_open_think, split_reasoning, ChatMessage, ChatStreamFormatter, ChatTemplate,
    ReasoningEffort, StopCriteria,
};
use silicon_infer::config::{env_bool, env_var, RuntimeConfig};
use silicon_infer::decision::{
    default_temperature, encode_decision_prompt, score_labels, DecisionResult,
};
use silicon_infer::engine::AnyCpuEngine;
use silicon_infer::generation::FinishReason;
#[cfg(target_os = "macos")]
use silicon_infer::generation::{generate, DecodeParams, Forward, StopCheck, StopText};
use silicon_infer::gguf::GgufFile;
use silicon_infer::mmap::MmapFile;
use silicon_infer::mode::{resolve, Mode, ModeFlags, ModelKind};
use silicon_infer::model::inkling::ForwardOpts;
use silicon_infer::model::{CpuModel, ModelConfig};
use silicon_infer::sampler::Sampler;
use silicon_infer::tokenizer::Tokenizer;

#[cfg(target_os = "macos")]
use silicon_infer::metal::{
    percentiles, AnyMetalModel, CachePlan, DraftFiles, MetalTokenStats, Session, SpecOptions,
    SpecSession, M2_PEAK_BW_GBS,
};
#[cfg(target_os = "macos")]
use silicon_infer::speculative::SpecStats;
#[cfg(target_os = "macos")]
use silicon_infer::repl::{inkling_tail, Conversation, Phase, ReplInput, TurnPrompt};
#[cfg(target_os = "macos")]
use silicon_infer::server::{run_metal_server, ServerConfig};

#[cfg(not(target_os = "macos"))]
const M2_PEAK_BW_GBS: f64 = 100.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Backend {
    Cpu,
    Metal,
}

impl Backend {
    fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cpu" => Ok(Backend::Cpu),
            "metal" | "gpu" => Ok(Backend::Metal),
            other => Err(format!("Unknown backend '{other}' (expected 'cpu' or 'metal')")),
        }
    }
}

struct Cli {
    /// Conversations `--serve` keeps cached at once.
    cache_slots: usize,
    model_path: PathBuf,
    prompt: String,
    system_prompt: Option<String>,
    backend: Backend,
    /// `--backend`, the env var or the config file chose `backend`.
    backend_explicit: bool,
    ctx_size: usize,
    peak_bw_gbs: f64,
    check: bool,
    bench: bool,
    profile: bool,
    chat: bool,
    repl: bool,
    serve: bool,
    host: String,
    port: u16,
    hide_thinking: bool,
    no_think: bool,
    raw_tags: bool,
    greedy: bool,
    max_tokens: usize,
    emu: bool,
    reasoning_effort: Option<ReasoningEffort>,
    temp: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    rep_penalty: f32,
    seed: u64,
    stop_strings: Vec<String>,
    decide: bool,
    raw: bool,
    json: bool,
    state: Option<String>,
    question: Option<String>,
    options: Vec<String>,
    prompt_explicit: bool,
    image: Option<PathBuf>,
    draft_model: Option<PathBuf>,
    draft_tokens: usize,
    draft_adaptive: bool,
    draft_ngram: Option<usize>,
    /// `--temp` was given on the command line.
    temp_flag: bool,
}

fn print_usage() {
    eprintln!(
        "Usage: silicon-infer [options] [prompt]\n\
         \n\
         Configuration precedence: CLI flags > SILICON_INFER_* (or legacy INKLING_*) env vars > config file > defaults\n\
         Config file lookup: --config <path>, $SILICON_INFER_CONFIG, ./silicon-infer.json, ~/.config/silicon-infer/config.json\n\
         \n\
         Options:\n\
         \x20 -c, --config <path>       Path to JSON config file (or $SILICON_INFER_CONFIG)\n\
         \x20 -m, --model <path>        GGUF model path (required via flag, $SILICON_INFER_MODEL, or config)\n\
         \x20 -p, --prompt <text>       Input prompt (default: \"The capital of France is\")\n\
         \x20     --backend <cpu|metal> Execution backend ($SILICON_INFER_BACKEND; default: cpu; metal for --repl, --serve and decision models on macOS)\n\
         \x20     --ctx-size <N>        Global KV cache context length ($SILICON_INFER_CTX_SIZE; default: 4096)\n\
         \x20     --peak-bw <GB/s>      Peak memory bandwidth for --bench % reporting ($SILICON_INFER_PEAK_BW_GBS; default: 100)\n\
         \x20     --check               Side-by-side CPU vs Metal parity check (every visit + 32 greedy tok)\n\
         \x20     --bench               Print per-token latency, GPU time, bytes read, GB/s, and p50/p95\n\
         \x20     --profile             Print per-stage GPU time and bandwidth breakdown for 1 warm decode token\n\
         \x20     --chat                Render prompt with GGUF tokenizer.chat_template\n\
         \x20     --repl                Interactive multi-turn Metal chat with persistent KV cache\n\
         \x20     --serve               Start local OpenAI-compatible HTTP server (/v1/chat/completions)\n\
         \x20     --host <addr>         HTTP bind address for --serve ($SILICON_INFER_HOST; default: 127.0.0.1)\n\
         \x20     --port <N>            HTTP bind port for --serve ($SILICON_INFER_PORT; default: 8080)\n\
         \x20     --cache-slots <n>     Conversations --serve keeps cached at once (default: 1)\n\
         \x20     --hide-thinking       Suppress thinking tokens in --chat / --repl ($SILICON_INFER_HIDE_THINKING)\n\
         \x20     --no-think            Disable thinking (enable_thinking=false) in --chat / --repl / --serve\n\
         \x20     --raw-tags            Print raw special tags in chat mode ($SILICON_INFER_RAW_TAGS)\n\
         \x20     --system <text>       Optional system message ($SILICON_INFER_SYSTEM; used with --chat / --repl)\n\
         \x20     --effort <f|level>    Thinking effort: 0.0..0.99 or low|medium|high|xhigh, per model ($SILICON_INFER_EFFORT; used with --chat / --repl / --serve)\n\
         \x20     --greedy              Greedy argmax decoding (lowest ID wins ties)\n\
         \x20 -n, --max-tokens <N>      Max new tokens ($SILICON_INFER_MAX_TOKENS; default: 64, 32 --check, 1024 --repl/--serve)\n\
         \x20     --emu                 Enable GGML Q8_K/Q8_0/f16 CPU emulation ($SILICON_INFER_Q8_EMU=1)\n\
         \x20     --temp <f>            Sampling temperature ($SILICON_INFER_TEMP; default: 0.7; ignored if --greedy)\n\
         \x20     --top-k <N>           Top-k cutoff ($SILICON_INFER_TOP_K; default: 40; 0 disables)\n\
         \x20     --top-p <f>           Top-p nucleus cutoff ($SILICON_INFER_TOP_P; default: 0.95)\n\
         \x20     --min-p <f>           Min-p cutoff ($SILICON_INFER_MIN_P; default: 0.05)\n\
         \x20     --rep-penalty <f>     Repetition penalty ($SILICON_INFER_REP_PENALTY; default: 1.0)\n\
         \x20     --seed <u64>          PRNG seed ($SILICON_INFER_SEED; default: 42)\n\
         \x20     --stop <str>          Extra stop string (repeatable)\n\
         \x20     --decide              Single-pass decision scoring (auto for decision models)\n\
         \x20     --raw                 Disable auto --decide and run causal/raw generation\n\
         \x20     --state <text>        Decision state / evidence text or JSON\n\
         \x20     --question <text>     Decision question text\n\
         \x20     --options <A,B,C>     Option labels or codes to score (comma-separated)\n\
         \x20     --json                Emit decision result as JSON\n\
         \x20     --image <path>        Optional screenshot / image for Gemma 4 `.litertlm` vision\n\
         \x20     --draft-model <path>  Speculative decoding (Metal, qwen35 only; also --serve and --repl)\n\
         \x20     --draft-tokens <k>    Draft tokens per round, 0..15 (default: 7; 0 is the baseline)\n\
         \x20     --no-draft-adaptive   Always draft --draft-tokens (default: fewer, or none, while the\n\
         \x20                           draft is often wrong)\n\
         \x20     --draft-ngram <n>     Draft by copying what followed the last n tokens before (try 6);\n\
         \x20                           needs --draft-tokens >= 3 (7 is best), with or without --draft-model\n\
         \x20 -h, --help                Show this help"
    );
}

fn env_parsed<T: std::str::FromStr>(suffix: &str) -> Option<T> {
    let raw = env_var(suffix)?;
    match raw.parse::<T>() {
        Ok(v) => Some(v),
        Err(_) => {
            eprintln!("Invalid value for $SILICON_INFER_{suffix}='{raw}'");
            process::exit(1);
        }
    }
}

fn parse_cli() -> Cli {
    let args: Vec<String> = env::args().collect();

    // First pass: capture `-h/--help` and `-c/--config` so config file defaults can load cleanly.
    let mut config_path: Option<PathBuf> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_usage();
                process::exit(0);
            }
            "-c" | "--config" if i + 1 < args.len() => {
                config_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            _ => i += 1,
        }
    }

    let file_cfg = RuntimeConfig::load(config_path.as_deref()).unwrap_or_else(|e| {
        eprintln!("Configuration error: {e}");
        process::exit(1);
    });

    let mut cli_model: Option<String> = None;
    let mut cli_ctx_size: Option<usize> = None;
    let mut cli_peak_bw: Option<f64> = None;
    let mut prompt: Option<String> = None;
    let mut system_prompt: Option<String> =
        env_var("SYSTEM").or_else(|| file_cfg.system_prompt.clone());
    let mut backend_opt: Option<Backend> = env_var("BACKEND")
        .or_else(|| file_cfg.backend.clone())
        .map(|s| {
            Backend::parse(&s).unwrap_or_else(|e| {
                eprintln!("{e}");
                process::exit(1);
            })
        });
    let mut check = false;
    let mut bench = false;
    let mut profile = false;
    let mut chat = false;
    let mut repl = false;
    let mut serve = false;
    let mut host = env_var("HOST")
        .or_else(|| file_cfg.host.clone())
        .unwrap_or_else(|| "127.0.0.1".to_string());
    let mut port: u16 = env_parsed("PORT").or(file_cfg.port).unwrap_or(8080);
    let mut hide_thinking = env_bool("HIDE_THINKING")
        .or(file_cfg.hide_thinking)
        .unwrap_or(false);
    let mut no_think = false;
    let mut raw_tags = env_bool("RAW_TAGS").or(file_cfg.raw_tags).unwrap_or(false);
    let mut greedy = false;
    let mut cache_slots = 1usize;
    let mut max_tokens_opt: Option<usize> = env_parsed("MAX_TOKENS").or(file_cfg.max_tokens);
    let mut emu = env_bool("Q8_EMU")
        .or(file_cfg.emu)
        .unwrap_or_else(|| ForwardOpts::from_env().emulate_ggml);
    let mut reasoning_effort: Option<ReasoningEffort> = env_parsed("EFFORT").or_else(|| file_cfg.reasoning_effort.clone());
    let mut temp: f32 = env_parsed("TEMP").or(file_cfg.temp).unwrap_or(0.7);
    let mut top_k: usize = env_parsed("TOP_K").or(file_cfg.top_k).unwrap_or(40);
    let mut top_p: f32 = env_parsed("TOP_P").or(file_cfg.top_p).unwrap_or(0.95);
    let mut min_p: f32 = env_parsed("MIN_P").or(file_cfg.min_p).unwrap_or(0.05);
    let mut rep_penalty: f32 = env_parsed("REP_PENALTY")
        .or(file_cfg.rep_penalty)
        .unwrap_or(1.0);
    let mut seed: u64 = env_parsed("SEED").or(file_cfg.seed).unwrap_or(42);
    let mut stop_strings: Vec<String> = Vec::new();
    let mut decide = false;
    let mut raw = false;
    let mut json = false;
    let mut state: Option<String> = None;
    let mut question: Option<String> = None;
    let mut options: Vec<String> = Vec::new();
    let mut prompt_explicit = false;
    let mut image: Option<PathBuf> = None;
    let mut draft_model: Option<PathBuf> = None;
    let mut draft_tokens = 7usize;
    let mut draft_adaptive = true;
    let mut draft_ngram = None;
    let mut temp_flag = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_usage();
                process::exit(0);
            }
            "-c" | "--config" if i + 1 < args.len() => {
                i += 2;
            }
            "-m" | "--model" if i + 1 < args.len() => {
                cli_model = Some(args[i + 1].clone());
                i += 2;
            }
            "-p" | "--prompt" if i + 1 < args.len() => {
                prompt = Some(args[i + 1].clone());
                prompt_explicit = true;
                i += 2;
            }
            "--backend" if i + 1 < args.len() => {
                backend_opt = Some(Backend::parse(&args[i + 1]).unwrap_or_else(|e| {
                    eprintln!("{e}");
                    process::exit(1);
                }));
                i += 2;
            }
            "--ctx-size" if i + 1 < args.len() => {
                cli_ctx_size = Some(args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("Invalid integer for --ctx-size: {}", args[i + 1]);
                    process::exit(1);
                }));
                i += 2;
            }
            "--peak-bw" if i + 1 < args.len() => {
                cli_peak_bw = Some(args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("Invalid float for --peak-bw: {}", args[i + 1]);
                    process::exit(1);
                }));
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
            "--repl" => {
                repl = true;
                chat = true;
                i += 1;
            }
            "--serve" => {
                serve = true;
                chat = true;
                i += 1;
            }
            "--host" if i + 1 < args.len() => {
                host = args[i + 1].clone();
                i += 2;
            }
            "--port" if i + 1 < args.len() => {
                port = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("Invalid u16 for --port: {}", args[i + 1]);
                    process::exit(1);
                });
                i += 2;
            }
            "--cache-slots" if i + 1 < args.len() => {
                cache_slots = args[i + 1].parse().ok().filter(|&n| n >= 1).unwrap_or_else(|| {
                    eprintln!("--cache-slots must be a whole number, at least 1, got {}", args[i + 1]);
                    process::exit(1);
                });
                i += 2;
            }
            "--hide-thinking" => {
                hide_thinking = true;
                i += 1;
            }
            "--no-think" => {
                no_think = true;
                i += 1;
            }
            "--raw-tags" => {
                raw_tags = true;
                i += 1;
            }
            "--greedy" => {
                greedy = true;
                i += 1;
            }
            "-n" | "--max-tokens" if i + 1 < args.len() => {
                let parsed = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("Invalid integer for {}: {}", args[i], args[i + 1]);
                    process::exit(1);
                });
                max_tokens_opt = Some(parsed);
                i += 2;
            }
            "--emu" => {
                emu = true;
                i += 1;
            }
            "--effort" if i + 1 < args.len() => {
                reasoning_effort = Some(args[i + 1].parse().unwrap_or_else(|e| {
                    eprintln!("Invalid value for --effort: {e}");
                    process::exit(1);
                }));
                i += 2;
            }
            "--temp" if i + 1 < args.len() => {
                temp_flag = true;
                temp = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("Invalid float for --temp: {}", args[i + 1]);
                    process::exit(1);
                });
                i += 2;
            }
            "--top-k" if i + 1 < args.len() => {
                top_k = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("Invalid integer for --top-k: {}", args[i + 1]);
                    process::exit(1);
                });
                i += 2;
            }
            "--top-p" if i + 1 < args.len() => {
                top_p = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("Invalid float for --top-p: {}", args[i + 1]);
                    process::exit(1);
                });
                i += 2;
            }
            "--min-p" if i + 1 < args.len() => {
                min_p = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("Invalid float for --min-p: {}", args[i + 1]);
                    process::exit(1);
                });
                i += 2;
            }
            "--rep-penalty" if i + 1 < args.len() => {
                rep_penalty = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("Invalid float for --rep-penalty: {}", args[i + 1]);
                    process::exit(1);
                });
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                seed = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("Invalid u64 for --seed: {}", args[i + 1]);
                    process::exit(1);
                });
                i += 2;
            }
            "--stop" if i + 1 < args.len() => {
                stop_strings.push(args[i + 1].clone());
                i += 2;
            }
            "--decide" => {
                decide = true;
                i += 1;
            }
            "--raw" => {
                raw = true;
                i += 1;
            }
            "--json" => {
                json = true;
                i += 1;
            }
            "--draft-model" if i + 1 < args.len() => {
                draft_model = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--draft-adaptive" | "--no-draft-adaptive" => {
                draft_adaptive = args[i] == "--draft-adaptive";
                i += 1;
            }
            "--draft-ngram" if i + 1 < args.len() => {
                draft_ngram = match args[i + 1].parse() {
                    Ok(n) if n > 0 => Some(n),
                    _ => {
                        eprintln!("--draft-ngram must be at least 1, got {}", args[i + 1]);
                        process::exit(1);
                    }
                };
                i += 2;
            }
            "--draft-tokens" if i + 1 < args.len() => {
                draft_tokens = match args[i + 1].parse() {
                    Ok(k) if k <= 15 => k,
                    _ => {
                        eprintln!("--draft-tokens must be 0..=15, got {}", args[i + 1]);
                        process::exit(1);
                    }
                };
                i += 2;
            }
            "--image" if i + 1 < args.len() => {
                image = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--state" if i + 1 < args.len() => {
                state = Some(args[i + 1].clone());
                i += 2;
            }
            "--question" if i + 1 < args.len() => {
                question = Some(args[i + 1].clone());
                i += 2;
            }
            "--options" if i + 1 < args.len() => {
                options = args[i + 1]
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                i += 2;
            }
            other if !other.starts_with('-') && prompt.is_none() => {
                prompt = Some(other.to_string());
                prompt_explicit = true;
                i += 1;
            }
            other => {
                eprintln!("Unknown or incomplete argument: {other}");
                print_usage();
                process::exit(1);
            }
        }
    }

    let model_path = file_cfg
        .resolve_model_path(cli_model.as_deref())
        .unwrap_or_else(|e| {
            eprintln!("error: {e}");
            process::exit(1);
        });

    let ctx_size = file_cfg.resolve_ctx_size(cli_ctx_size).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        process::exit(1);
    });

    let peak_bw_gbs = cli_peak_bw
        .or_else(|| env_parsed("PEAK_BW_GBS"))
        .or(file_cfg.peak_bw_gbs)
        .unwrap_or(M2_PEAK_BW_GBS);

    let backend = match backend_opt {
        Some(b) => b,
        None => {
            if repl || serve {
                #[cfg(target_os = "macos")]
                {
                    Backend::Metal
                }
                #[cfg(not(target_os = "macos"))]
                {
                    Backend::Cpu
                }
            } else {
                Backend::Cpu
            }
        }
    };

    let max_tokens = max_tokens_opt.unwrap_or_else(|| {
        if repl || serve {
            1024
        } else if check {
            32
        } else {
            64
        }
    });

    Cli {
        cache_slots,
        model_path,
        prompt: prompt.unwrap_or_else(|| "The capital of France is".to_string()),
        system_prompt,
        backend,
        backend_explicit: backend_opt.is_some(),
        ctx_size,
        peak_bw_gbs,
        check,
        bench,
        profile,
        chat,
        repl,
        serve,
        host,
        port,
        hide_thinking,
        no_think,
        raw_tags,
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
        decide,
        raw,
        json,
        state,
        question,
        options,
        prompt_explicit,
        image,
        draft_model,
        draft_tokens,
        draft_adaptive,
        draft_ngram,
        temp_flag,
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

fn option_codes_and_labels(
    cfg: &silicon_infer::model::llama::DecisionConfig,
    options: &[String],
    structured_state_question: bool,
) -> (Vec<String>, Vec<String>) {
    if options.is_empty() {
        if structured_state_question {
            let labels = vec!["yes".to_string(), "no".to_string()];
            let codes: Vec<String> = cfg.labels.iter().take(labels.len()).cloned().collect();
            return (codes, labels);
        }
        return (cfg.labels.clone(), Vec::new());
    }
    if structured_state_question {
        let codes: Vec<String> = cfg.labels.iter().take(options.len()).cloned().collect();
        return (codes, options.to_vec());
    }
    let all_codes = options.iter().all(|o| cfg.labels.iter().any(|l| l == o));
    if all_codes {
        (options.to_vec(), options.to_vec())
    } else {
        let codes: Vec<String> = cfg.labels.iter().take(options.len()).cloned().collect();
        (codes, options.to_vec())
    }
}

fn print_decision(cli: &Cli, result: &DecisionResult, gpu_ms: Option<f64>, wall_ms: f64, n_tok: usize) {
    if cli.json {
        let mut probs = serde_json::Map::new();
        for s in &result.scores {
            probs.insert(s.code.clone(), serde_json::json!(s.prob));
        }
        let mut obj = serde_json::json!({
            "choice": result.choice,
            "probs": probs,
            "wall_ms": wall_ms,
            "prompt_tokens": n_tok,
        });
        if let Some(ms) = gpu_ms {
            obj["gpu_ms"] = serde_json::json!(ms);
        }
        println!("{}", obj);
        return;
    }
    println!("choice: {}", result.choice);
    let mut ranked = result.scores.clone();
    ranked.sort_by(|a, b| b.prob.total_cmp(&a.prob));
    let show = ranked.len().min(8);
    for s in ranked.iter().take(show) {
        println!("  {:>4}  p={:.4}  logit={:.4}", s.code, s.prob, s.logit);
    }
    if ranked.len() > show {
        eprintln!("  ... {} more labels", ranked.len() - show);
    }
    if let Some(ms) = gpu_ms {
        eprintln!(
            "[decide] {} tok in {:.1} ms wall, {:.1} ms gpu",
            n_tok, wall_ms, ms
        );
    } else {
        eprintln!("[decide] {} tok in {:.1} ms wall", n_tok, wall_ms);
    }
}

fn require_decision_config(
    cfg: &ModelConfig,
) -> (
    &silicon_infer::model::llama::LlamaConfig,
    &silicon_infer::model::llama::DecisionConfig,
) {
    let Some(llama) = cfg.llama() else {
        eprintln!("--decide is only supported for decision models (e.g. mistral3 with decision metadata)");
        process::exit(1);
    };
    let Some(dcfg) = llama.decision.as_ref() else {
        eprintln!("Model '{}' does not contain decision metadata", cfg.name());
        process::exit(1);
    };
    (llama, dcfg)
}

fn run_cpu_decide(
    cli: &Cli,
    cfg: &ModelConfig,
    gguf: &GgufFile,
    mmap: &MmapFile,
    tok: &Tokenizer,
) {
    let (llama, dcfg) = require_decision_config(cfg);
    let structured = cli.state.is_some() && cli.question.is_some();
    let (codes, labels) = option_codes_and_labels(dcfg, &cli.options, structured);
    let prompt_ids = encode_decision_prompt(
        tok,
        dcfg,
        &cli.prompt,
        cli.state.as_deref(),
        cli.question.as_deref(),
        &labels,
    )
    .unwrap_or_else(|e| {
        eprintln!("Failed to build decision prompt: {e}");
        process::exit(1);
    });
    let t0 = Instant::now();
    let model = CpuModel::load(cfg.clone(), gguf, mmap).expect("CPU model load failed");
    let opts = ForwardOpts {
        emulate_ggml: cli.emu,
    };
    let logits = model.forward_sequence(&prompt_ids, opts, None);
    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let result = score_labels(
        &logits,
        dcfg,
        Some(&codes),
        default_temperature(llama),
    )
    .unwrap_or_else(|e| {
        eprintln!("Decision scoring failed: {e}");
        process::exit(1);
    });
    print_decision(cli, &result, None, wall_ms, prompt_ids.len());
}

#[cfg(target_os = "macos")]
fn run_metal_decide(
    cli: &Cli,
    cfg: &ModelConfig,
    gguf: &GgufFile,
    mmap: &MmapFile,
    tok: &Tokenizer,
) {
    let (llama, dcfg) = require_decision_config(cfg);
    let structured = cli.state.is_some() && cli.question.is_some();
    let (codes, labels) = option_codes_and_labels(dcfg, &cli.options, structured);
    let prompt_ids = encode_decision_prompt(
        tok,
        dcfg,
        &cli.prompt,
        cli.state.as_deref(),
        cli.question.as_deref(),
        &labels,
    )
    .unwrap_or_else(|e| {
        eprintln!("Failed to build decision prompt: {e}");
        process::exit(1);
    });
    let t0 = Instant::now();
    let model = AnyMetalModel::load(cfg.clone(), gguf, mmap).expect("Metal model load failed");
    let mut state = model
        .new_state_with_max_ctx(cli.ctx_size.min(cfg.context_length()).max(prompt_ids.len()))
        .expect("MetalState alloc failed");
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "Loaded {} on Metal ({}) in {:.2} ms | decide tokens={}",
        cfg.summary(),
        model.dev().name(),
        load_ms,
        prompt_ids.len()
    );
    let tp0 = Instant::now();
    let (logits, stats) = model.prefill(&prompt_ids, &mut state);
    let wall_ms = tp0.elapsed().as_secs_f64() * 1000.0;
    let result = score_labels(
        &logits,
        dcfg,
        Some(&codes),
        default_temperature(llama),
    )
    .unwrap_or_else(|e| {
        eprintln!("Decision scoring failed: {e}");
        process::exit(1);
    });
    print_decision(cli, &result, Some(stats.gpu_ms), wall_ms, prompt_ids.len());
}

#[cfg(target_os = "macos")]
fn run_noncausal_check(
    cli: &Cli,
    cfg: &ModelConfig,
    gguf: &GgufFile,
    mmap: &MmapFile,
    tok: &Tokenizer,
    prompt_ids: &[u32],
) {
    let t0 = Instant::now();
    let cpu_model = CpuModel::load(cfg.clone(), gguf, mmap).expect("CPU model load failed");
    let gpu_model = AnyMetalModel::load(cfg.clone(), gguf, mmap).expect("Metal model load failed");
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "Loaded {} on CPU + Metal ({}) in {:.2} ms | bidirectional tokens={}",
        cfg.summary(),
        gpu_model.dev().name(),
        load_ms,
        prompt_ids.len()
    );

    let mut cpu_nodes: HashMap<(String, usize), Vec<f32>> = HashMap::new();
    let cpu_opts = ForwardOpts {
        emulate_ggml: false,
    };
    let cpu_logits = {
        let mut cb = |name: &str, l: usize, data: &[f32]| {
            cpu_nodes.insert((name.to_string(), l), data.to_vec());
        };
        cpu_model.forward_sequence(prompt_ids, cpu_opts, Some(&mut cb))
    };

    let mut gpu_state = gpu_model
        .new_state_with_max_ctx(cli.ctx_size.min(cfg.context_length()).max(prompt_ids.len()))
        .expect("MetalState alloc failed");
    let mut min_node_cos = 1.0f64;
    let mut worst_node = String::new();
    let mut bad_nodes = 0usize;
    let gpu_logits = gpu_model.forward_bidirectional_traced(prompt_ids, &mut gpu_state, |name, l, gpu_data| {
        if let Some(cpu_data) = cpu_nodes.get(&(name.to_string(), l)) {
            let c = cosine_sim(cpu_data, gpu_data);
            if c < min_node_cos {
                min_node_cos = c;
                worst_node = format!("l={l} {name}");
            }
            if c < 0.999 {
                bad_nodes += 1;
                if bad_nodes <= 12 {
                    eprintln!("  [WARN] l={l} {name}: cos={c:.6}");
                }
            }
        }
    });
    let logits_cos = cosine_sim(&cpu_logits, &gpu_logits);
    let cpu_top = argmax_id(&cpu_logits);
    let gpu_top = argmax_id(&gpu_logits);
    let mut decision_match = cpu_top == gpu_top;
    if let Some(dcfg) = cfg.llama().and_then(|c| c.decision.as_ref()) {
        let cpu_choice = score_labels(&cpu_logits, dcfg, None, 1.0).ok().map(|r| r.choice);
        let gpu_choice = score_labels(&gpu_logits, dcfg, None, 1.0).ok().map(|r| r.choice);
        decision_match = cpu_choice == gpu_choice;
        eprintln!(
            "  decision cpu={:?} metal={:?}",
            cpu_choice, gpu_choice
        );
    }
    let node_ok = min_node_cos > 0.999;
    let logit_ok = logits_cos > 0.9999;
    eprintln!(
        "\n=== Bidirectional Check ===\n\
         \x20 min_node_cos : {:.6} (worst: {})\n\
         \x20 nodes < 0.999: {}\n\
         \x20 logits cos   : {:.6}\n\
         \x20 top-1 match  : {}\n\
         \x20 node gate    : {}\n\
         \x20 logit gate   : {}",
        min_node_cos,
        worst_node,
        bad_nodes,
        logits_cos,
        if decision_match { "PASS" } else { "FAIL" },
        if node_ok { "PASS" } else { "FAIL" },
        if logit_ok { "PASS" } else { "FAIL" },
    );
    if !(node_ok && logit_ok && decision_match) {
        process::exit(1);
    }
    let _ = tok;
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
        let thinking = cli.no_think.then_some(false);
        tmpl.render_with(&msgs, cli.reasoning_effort.as_ref(), thinking).unwrap_or_else(|e| {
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
    cfg: &ModelConfig,
    gguf: &GgufFile,
    mmap: &MmapFile,
    tok: &Tokenizer,
    rendered_prompt: &str,
) {
    let t0 = Instant::now();
    let cpu_model = CpuModel::load(cfg.clone(), gguf, mmap).expect("CPU model load failed");
    let gpu_model = AnyMetalModel::load(cfg.clone(), gguf, mmap).expect("Metal model load failed");
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let prompt_ids = tok.encode_prompt(rendered_prompt, !cfg.is_inkling());
    assert!(!prompt_ids.is_empty(), "prompt encoded to 0 tokens");

    eprintln!(
        "Loaded {} on CPU + Metal ({}) in {:.2} ms | prompt_tokens={} | check_decode_tokens={}",
        cfg.summary(),
        gpu_model.dev().name(),
        load_ms,
        prompt_ids.len(),
        cli.max_tokens
    );

    let mut cpu_state = cpu_model.new_state_with_max_ctx(cli.ctx_size.min(cfg.context_length()));
    let mut gpu_state = gpu_model
        .new_state_with_max_ctx(cli.ctx_size)
        .expect("MetalState alloc failed");
    let cpu_opts = ForwardOpts {
        emulate_ggml: false,
    };

    let mut min_node_cos = 1.0f64;
    let mut worst_node = String::new();
    let mut bad_nodes = 0usize;
    let mut last_cpu_logits = Vec::new();
    let mut last_gpu_logits = Vec::new();

    // 1. Prompt prefill with full per-layer/visit trace comparison
    for (step, &tid) in prompt_ids.iter().enumerate() {
        let is_last = step + 1 == prompt_ids.len();
        let mut cpu_nodes: HashMap<(String, usize), Vec<f32>> = HashMap::new();
        {
            let mut cb = |name: &str, v: usize, data: &[f32]| {
                if matches!(
                    name,
                    "embd" | "embd_normed" | "attn_out" | "ffn_out" | "ffn_moe_out" | "l_out"
                ) {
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

    // 3. Batched/Chunked Prefill parity check (logits + 1st decode step against CPU f32)
    let mut chunk_state = gpu_model
        .new_state_with_max_ctx(cli.ctx_size)
        .expect("MetalState alloc failed");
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
        "\n=== Metal Check Exit Gate ===\n\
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
    cfg: &ModelConfig,
    gguf: &GgufFile,
    mmap: &MmapFile,
    tok: &Tokenizer,
    rendered_prompt: &str,
) {
    let t0 = Instant::now();
    let model = AnyMetalModel::load(cfg.clone(), gguf, mmap).expect("Metal model load failed");
    let mut state = model
        .new_state_with_max_ctx(cli.ctx_size)
        .expect("MetalState alloc failed");
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut sampler = build_sampler(cli);
    let stop = StopCriteria::default_for_tokenizer(tok, cli.stop_strings.clone());

    eprintln!(
        "Loaded {} ({}) on Metal ({}) in {:.2} ms | mode={} | bench={}",
        cfg.name(),
        cfg.summary(),
        model.dev().name(),
        load_ms,
        if cli.chat { "chat" } else { "raw" },
        cli.bench
    );

    let prompt_ids = tok.encode_prompt(rendered_prompt, !cfg.is_inkling());
    assert!(!prompt_ids.is_empty(), "prompt encoded to 0 tokens");
    require_fits_context(prompt_ids.len(), state.max_ctx());

    if !cli.chat && !cli.bench {
        print!("{}", cli.prompt);
        let _ = io::stdout().flush();
    }

    // Batched / chunked Metal prefill (up to MAX_PREFILL_CHUNK = 64 tokens per chunk)
    let tp0 = Instant::now();
    let (mut last_logits, prefill_stats) = model.prefill(&prompt_ids, &mut state);
    let prefill_ms = tp0.elapsed().as_secs_f64() * 1000.0;

    // Decode loop
    let mut history = prompt_ids.clone();
    let mut token_stats: Vec<MetalTokenStats> = Vec::with_capacity(cli.max_tokens);
    let mut formatter = ChatStreamFormatter::new(cli.hide_thinking, cli.raw_tags);
    let mut stdout = io::stdout();

    if cli.bench {
        eprintln!(
            "\n{:>4} | {:>9} | {:>9} | {:>10} | {:>9} | {:>10}",
            "tok",
            "wall_ms",
            "gpu_ms",
            "read_MB",
            "gpu_GB/s",
            format!("%_{:.0}GB/s", cli.peak_bw_gbs)
        );
    }

    if !cli.bench && cli.chat && ends_in_open_think(rendered_prompt) {
        let _ = formatter.start_in_thinking(&mut stdout);
    }

    let td0 = Instant::now();
    let params = DecodeParams {
        sampler: &mut sampler,
        stop: &stop,
        max_tokens: cli.max_tokens,
        stop_check: StopCheck::AfterEmit,
        stop_text: StopText::Pieces,
    };
    let Ok(run) = generate(
        params,
        &mut last_logits,
        &mut history,
        |ids| tok.decode(ids),
        |id, logits| {
            if state.pos() >= state.max_ctx() {
                return Ok::<_, Infallible>(Forward::ContextFull);
            }
            let (next, st) = model.forward_token(id, &mut state, true);
            *logits = next;
            if cli.bench {
                eprintln!(
                    "{:>4} | {:>9.2} | {:>9.2} | {:>10.1} | {:>9.2} | {:>9.1}%",
                    token_stats.len() + 1,
                    st.wall_ms,
                    st.gpu_ms,
                    st.bytes_read as f64 / 1e6,
                    st.gpu_gb_s(),
                    st.pct_peak_of(cli.peak_bw_gbs),
                );
            }
            token_stats.push(st);
            Ok(Forward::Done)
        },
        |_, piece| {
            if !cli.bench {
                if cli.chat {
                    let _ = formatter.push(piece, &mut stdout);
                } else {
                    let _ = write!(stdout, "{piece}");
                    let _ = stdout.flush();
                }
            }
            ControlFlow::Continue(())
        },
    );
    let generated_tokens = run.ids.len();
    let generated_text = run.text;
    let decode_ms = td0.elapsed().as_secs_f64() * 1000.0;

    if !cli.bench {
        if cli.chat {
            let _ = formatter.finish(&mut stdout);
        } else {
            println!();
        }
    } else {
        println!("\n{}{}", if cli.chat { "" } else { &cli.prompt }, generated_text);
    }

    if run.finish == FinishReason::ContextFull {
        report_context_full(state.max_ctx());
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
        let pct50 = if cli.peak_bw_gbs > 0.0 {
            (bw50 / cli.peak_bw_gbs) * 100.0
        } else {
            0.0
        };
        eprintln!(
            "[metal]   wall p50={:.2} ms p95={:.2} ms | gpu p50={:.2} ms p95={:.2} ms | bw p50={:.2} GB/s ({:.1}% of {:.0} GB/s peak) p95={:.2} GB/s",
            w50, w95, g50, g95, bw50, pct50, cli.peak_bw_gbs, bw95
        );
    }

    // The single-token profile runs one more forward, which needs a free position.
    if cli.profile && state.pos() >= state.max_ctx() {
        eprintln!("\n[profile] skipped: the context is full; raise --ctx-size");
    } else if cli.profile {
        if let (AnyMetalModel::Inkling2(m), silicon_infer::metal::AnyMetalState::Inkling2(st)) =
            (&model, &mut state)
        {
            // 1. Batched prefill chunk profile (64 tokens on a fresh state)
            let mut chunk_ids = Vec::with_capacity(64);
            while chunk_ids.len() < 64 {
                chunk_ids.extend_from_slice(&prompt_ids);
            }
            chunk_ids.truncate(64);
            let mut pstate = m.new_state().expect("MetalState alloc failed");
            let p_rows = m.profile_chunk(&chunk_ids, &mut pstate);
            let p_total_ms: f64 = p_rows.iter().map(|r| r.1).sum();
            let p_total_b: u64 = p_rows.iter().map(|r| r.2).sum();
            eprintln!(
                "\n=== Metal Per-Stage GPU Profile ({}-token prefill chunk) ===\n{:26} | {:>8} | {:>6} | {:>9} | {:>8} | {:>5}",
                chunk_ids.len(), "stage", "gpu_ms", "%_tot", "read_MB", "GB/s", "calls"
            );
            for (name, ms, bytes, calls) in &p_rows {
                let pct = if p_total_ms > 0.0 { (*ms / p_total_ms) * 100.0 } else { 0.0 };
                let mb = *bytes as f64 / 1e6;
                let gbs = if *ms > 0.0 { (*bytes as f64) / (*ms * 1e6) } else { 0.0 };
                eprintln!("{:26} | {:>8.2} | {:>5.1}% | {:>9.1} | {:>8.1} | {:>5}", name, ms, pct, mb, gbs, calls);
            }
            let p_tot_gbs = if p_total_ms > 0.0 { (p_total_b as f64) / (p_total_ms * 1e6) } else { 0.0 };
            eprintln!(
                "{:26} | {:>8.2} | {:>5.1}% | {:>9.1} | {:>8.1} | ({:.1} tok/s)",
                "TOTAL",
                p_total_ms,
                100.0,
                p_total_b as f64 / 1e6,
                p_tot_gbs,
                if p_total_ms > 0.0 { chunk_ids.len() as f64 / (p_total_ms / 1000.0) } else { 0.0 },
            );

            // 2. Single warm decode token profile
            let rows = m.profile_token(*history.last().unwrap(), st);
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
        } else if let (AnyMetalModel::Qwen35(m), silicon_infer::metal::AnyMetalState::Qwen35(st)) =
            (&model, &mut state)
        {
            // A 64-token chunk at the current position, so attention sees the prompt's history.
            let chunk: Vec<u32> = history.iter().copied().cycle().take(64).collect();
            if st.pos + chunk.len() < st.max_ctx {
                let rows = m.profile_chunk(&chunk, st);
                let total_ms: f64 = rows.iter().map(|r| r.1).sum();
                eprintln!(
                    "\n=== Metal Per-Stage GPU Profile (64-token prefill chunk at pos {}, qwen35) ===",
                    st.pos - chunk.len()
                );
                for (name, ms) in &rows {
                    eprintln!("{:26} | {:>9.2} | {:>5.1}%", name, ms, ms / total_ms * 100.0);
                }
                eprintln!("{:26} | {:>9.2} | ({:.1} tok/s)", "TOTAL", total_ms, 64_000.0 / total_ms);
            }
            let rows = m.profile_token(*history.last().unwrap(), st);
            let total_ms: f64 = rows.iter().map(|r| r.1).sum();
            let total_b: u64 = rows.iter().map(|r| r.2).sum();
            eprintln!(
                "\n=== Metal Per-Stage GPU Profile (1 warm decode token, qwen35) ===\n{:26} | {:>8} | {:>6} | {:>9} | {:>8} | {:>5}",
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
        } else {
            eprintln!("\n[profile] Per-stage profiling is currently implemented for inkling2_loop and qwen35; use --bench for per-token GPU latency & GB/s.");
        }
    }
}

#[cfg(target_os = "macos")]
fn run_metal_repl(
    cli: &Cli,
    cfg: &ModelConfig,
    gguf: &GgufFile,
    mmap: &MmapFile,
    tok: &Tokenizer,
) {
    let t0 = Instant::now();
    let model = AnyMetalModel::load(cfg.clone(), gguf, mmap).expect("Metal model load failed");
    let options = spec_options(cli);
    let draft_files = open_draft(&options, gguf);
    let draft = load_draft(&draft_files);
    let mut session = Session::new(&model, draft.as_ref(), &options, cli.ctx_size)
        .unwrap_or_else(|e| fail("session", e));
    session.warm_up();
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut tmpl = ChatTemplate::from_gguf(gguf).ok();
    if let Some(t) = tmpl.as_mut().filter(|_| cli.no_think) {
        t.set_enable_thinking(false);
    }
    let mut sampler = build_sampler(cli);
    let stop = StopCriteria::default_for_tokenizer(tok, cli.stop_strings.clone());
    let end_msg_id = tok.token_id("<|end_message|>");

    let mut effort = cli.reasoning_effort.clone();
    let mut hide_thinking = cli.hide_thinking;
    let system = cli.system_prompt.as_deref();
    let mut conversation = Conversation::new(cfg.is_inkling(), system);
    let mut turns = 0usize;
    // The sampler's view of the session, for the repetition penalty.
    let mut history: Vec<u32> = Vec::new();

    eprintln!(
        "Loaded {} ({}) on Metal ({}) in {:.2} ms | REPL (max_tokens={}, max_ctx={}, effort={})",
        cfg.name(),
        cfg.arch(),
        model.dev().name(),
        load_ms,
        cli.max_tokens,
        session.max_ctx(),
        effort.as_ref().map_or_else(|| "default".to_string(), ToString::to_string),
    );
    if let Some(path) = &options.draft_model {
        eprintln!("Speculative decoding with draft {}", path.display());
    }
    eprintln!("Commands: /clear (reset KV), /thinking (toggle thinking), /effort <f|level>, /exit");

    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();
    let mut stdout = io::stdout();

    loop {
        let _ = write!(stdout, "\n> ");
        let _ = stdout.flush();

        let Some(Ok(raw_line)) = lines.next() else {
            println!();
            break;
        };
        let input = match ReplInput::parse(&raw_line) {
            ReplInput::Empty => continue,
            ReplInput::Exit => break,
            ReplInput::Clear => {
                session.reset();
                history.clear();
                conversation = Conversation::new(cfg.is_inkling(), system);
                turns = 0;
                eprintln!("[cleared KV cache]");
                continue;
            }
            ReplInput::ToggleThinking => {
                hide_thinking = !hide_thinking;
                eprintln!(
                    "[thinking display: {}]",
                    if hide_thinking { "hidden" } else { "shown" }
                );
                continue;
            }
            ReplInput::Effort(None) => {
                eprintln!(
                    "[effort: {}]",
                    effort.as_ref().map_or_else(|| "default".to_string(), ToString::to_string)
                );
                continue;
            }
            ReplInput::Effort(Some(arg)) => {
                match arg.parse::<ReasoningEffort>() {
                    Ok(v) => {
                        if matches!(conversation, Conversation::Incremental { phase: Phase::Open { .. } }) {
                            eprintln!("[effort set to {v} — run /clear to apply to a fresh session]");
                        } else {
                            eprintln!("[effort set to {v}]");
                        }
                        effort = Some(v);
                    }
                    Err(e) => eprintln!("[{e}]"),
                }
                continue;
            }
            ReplInput::Unknown(cmd) => {
                eprintln!("[unknown command '{cmd}' — try /clear, /thinking, /effort <f|level>, /exit]");
                continue;
            }
            ReplInput::Message(text) => text,
        };

        let prepared = conversation.prepare(
            system,
            input,
            |msgs| match &tmpl {
                Some(t) => t.render(msgs, effort.as_ref()),
                None => {
                    assert!(!cfg.is_inkling(), "Inkling-2 GGUF missing tokenizer.chat_template");
                    let mut s = String::new();
                    for m in msgs {
                        s.push_str(&format!("{}: {}\n", m.role, m.content));
                    }
                    s.push_str("assistant: ");
                    Ok(s)
                }
            },
            |rendered, full| {
                if full {
                    tok.encode_prompt(rendered, true)
                } else {
                    tok.encode(rendered)
                }
            },
        );
        let turn = match prepared {
            Ok(turn) => turn,
            Err(e) => {
                eprintln!("Failed to render chat template: {e}");
                continue;
            }
        };

        // Plan first: a refused message must leave the cache and the conversation alone.
        let (plan, turn_ids) = match &turn.prompt {
            TurnPrompt::Full(ids) => {
                let plan = session.plan(ids);
                (Some(plan), ids[plan.reused()..].to_vec())
            }
            TurnPrompt::Append(ids) => (None, ids.clone()),
        };
        let needed = plan.map_or(session.pos(), CachePlan::reused) + turn_ids.len();
        if needed + 2 >= session.max_ctx() {
            eprintln!(
                "[context limit: this message needs {needed} of {} tokens, leaving no room to reply — run /clear to start a fresh session]",
                session.max_ctx()
            );
            continue;
        }
        if let Some(plan) = plan {
            session.apply(plan);
            // What follows `reused` is about to be fed again.
            history.truncate(plan.reused());
        }

        let tp0 = Instant::now();
        let (last_logits, prefill_stats) = session.prefill(&turn_ids);
        let prefill_ms = tp0.elapsed().as_secs_f64() * 1000.0;
        history.extend_from_slice(&turn_ids);

        let mut formatter = ChatStreamFormatter::new(hide_thinking, cli.raw_tags);
        if turn.open_think {
            let _ = formatter.start_in_thinking(&mut stdout);
        }

        let td0 = Instant::now();
        let (run, spec_stats) = session.generate(
            &mut sampler,
            &stop,
            cli.max_tokens,
            last_logits,
            &mut history,
            |ids| tok.decode(ids),
            |_, piece| {
                let _ = formatter.push(piece, &mut stdout);
                ControlFlow::Continue(())
            },
        );
        let decode_ms = td0.elapsed().as_secs_f64() * 1000.0;
        let _ = formatter.finish(&mut stdout);
        if run.finish == FinishReason::ContextFull {
            eprintln!("\n[context limit reached mid-turn — run /clear]");
        }
        if run.finish == FinishReason::Length {
            eprintln!("[reply cut off at {} tokens; raise --max-tokens]", cli.max_tokens);
        }

        let (reasoning, answer) = if tmpl.as_ref().is_some_and(ChatTemplate::uses_reasoning_content) {
            split_reasoning(&run.text, turn.open_think)
        } else {
            (None, run.text.trim().to_string())
        };
        let tail = inkling_tail(run.pending, run.ids.last().copied(), end_msg_id);
        conversation.commit(turn, ChatMessage::assistant(answer).with_reasoning(reasoning), tail);

        turns += 1;
        let prefill_gpu_tok_s = if prefill_stats.gpu_ms > 0.0 {
            turn_ids.len() as f64 / (prefill_stats.gpu_ms / 1000.0)
        } else {
            0.0
        };
        let decode_tok_s = if decode_ms > 0.0 && run.forwards > 0 {
            run.forwards as f64 / (decode_ms / 1000.0)
        } else {
            0.0
        };
        eprintln!(
            "[turn {} | prefill: {} tok, {:.1} ms gpu ({:.1} tok/s), {:.1} ms wall | decode: {} tok ({:.2} tok/s){} | ctx: {}/{}]",
            turns,
            turn_ids.len(),
            prefill_stats.gpu_ms,
            prefill_gpu_tok_s,
            prefill_ms,
            run.ids.len(),
            decode_tok_s,
            spec_stats.as_ref().map(SpecStats::summary).unwrap_or_default(),
            session.pos(),
            session.max_ctx(),
        );
    }
}

#[cfg(target_os = "macos")]
fn fail(what: &str, e: io::Error) -> ! {
    eprintln!("error: {what}: {e}");
    process::exit(1);
}

#[cfg(target_os = "macos")]
fn spec_options(cli: &Cli) -> SpecOptions {
    SpecOptions {
        draft_model: cli.draft_model.clone(),
        k: cli.draft_tokens,
        adaptive: cli.draft_adaptive,
        ngram: cli.draft_ngram,
    }
}

/// Opened before any model loads, so that a wrong draft fails at once.
#[cfg(target_os = "macos")]
fn open_draft(options: &SpecOptions, target: &GgufFile) -> Option<DraftFiles> {
    let path = options.draft_model.as_deref()?;
    Some(DraftFiles::open(path, target).unwrap_or_else(|e| fail("draft", e)))
}

#[cfg(target_os = "macos")]
fn load_draft(files: &Option<DraftFiles>) -> Option<AnyMetalModel<'_>> {
    Some(files.as_ref()?.load().unwrap_or_else(|e| fail("draft", e)))
}

/// Single-shot speculative decoding: `cli.model_path` is the target, `--draft-model` the draft.
#[cfg(target_os = "macos")]
fn run_metal_speculative(
    cli: &Cli,
    cfg: &ModelConfig,
    gguf: &GgufFile,
    mmap: &MmapFile,
    tok: &Tokenizer,
    rendered_prompt: &str,
) {
    let options = spec_options(cli);
    let draft_files = open_draft(&options, gguf);
    let model = AnyMetalModel::load(cfg.clone(), gguf, mmap).unwrap_or_else(|e| fail("target", e));
    let draft = load_draft(&draft_files);
    let mut session = SpecSession::new(&model, draft.as_ref(), &options, cli.ctx_size)
        .unwrap_or_else(|e| fail("session", e));

    let prompt_ids = tok.encode_prompt(rendered_prompt, true);
    assert!(!prompt_ids.is_empty(), "prompt encoded to 0 tokens");
    require_fits_context(prompt_ids.len(), session.max_ctx());
    let (logits, _) = session.prefill(&prompt_ids);

    let stop = StopCriteria::default_for_tokenizer(tok, cli.stop_strings.clone());
    let mut formatter = ChatStreamFormatter::new(cli.hide_thinking, cli.raw_tags);
    let mut stdout = io::stdout();
    if cli.chat && ends_in_open_think(rendered_prompt) {
        let _ = formatter.start_in_thinking(&mut stdout);
    } else if !cli.chat {
        print!("{}", cli.prompt);
    }
    let started = Instant::now();
    let (run, stats) = session.generate(
        &mut build_sampler(cli),
        &stop,
        cli.max_tokens,
        &logits,
        |ids| tok.decode(ids),
        |_, piece| {
            if cli.chat {
                let _ = formatter.push(piece, &mut stdout);
            } else {
                let _ = write!(stdout, "{piece}");
                let _ = stdout.flush();
            }
            ControlFlow::Continue(())
        },
    );
    let secs = started.elapsed().as_secs_f64();
    if cli.chat {
        let _ = formatter.finish(&mut stdout);
    } else {
        println!();
    }
    if run.finish == FinishReason::ContextFull {
        report_context_full(session.max_ctx());
    }
    eprintln!(
        "\n[speculative k={}{}] {} tok in {:.1} s ({:.2} tok/s) | accepted {}/{} ({:.0}%, n-gram {}/{}) over {} rounds | draft {:.1} s, checkpoint {:.1} s, verify {:.1} s, rollback {:.1} s",
        cli.draft_tokens,
        if cli.draft_adaptive { " adaptive" } else { "" },
        run.ids.len(),
        secs,
        run.ids.len() as f64 / secs,
        stats.accepted,
        stats.drafted,
        100.0 * stats.acceptance_rate(),
        stats.ngram_accepted,
        stats.ngram_drafted,
        stats.rounds,
        stats.draft_ms / 1000.0,
        stats.checkpoint_ms / 1000.0,
        stats.verify_ms / 1000.0,
        stats.rollback_ms / 1000.0,
    );
}

/// A prompt may fill the context exactly, but not exceed it.
fn require_fits_context(prompt_tokens: usize, max_ctx: usize) {
    if prompt_tokens > max_ctx {
        eprintln!("error: prompt is {prompt_tokens} tokens; the context holds {max_ctx} (raise --ctx-size)");
        process::exit(1);
    }
}

fn report_context_full(max_ctx: usize) {
    eprintln!("[context limit reached ({max_ctx} tokens); raise --ctx-size]");
}

/// Resolves the mode, warning about flags that lose; exits on a combination that cannot run.
fn resolve_mode(cli: &Cli, kind: ModelKind) -> Mode {
    let flags = ModeFlags {
        check: cli.check,
        bench: cli.bench,
        profile: cli.profile,
        chat: cli.chat,
        repl: cli.repl,
        serve: cli.serve,
        decide: cli.decide,
        raw: cli.raw,
    };
    let resolved = resolve(flags, kind, cli.backend == Backend::Metal).unwrap_or_else(|e| {
        eprintln!("{e}");
        process::exit(1);
    });
    for flag in &resolved.ignored {
        eprintln!("warning: {flag} is ignored with {}", resolved.winner);
    }
    resolved.mode
}

fn main() {
    let mut cli = parse_cli();

    match (&cli.state, &cli.question) {
        (Some(_), None) => eprintln!("warning: --state without --question does not form a structured decision"),
        (None, Some(_)) => eprintln!("warning: --question without --state does not form a structured decision"),
        _ => {}
    }

    let litertlm_magic = std::fs::File::open(&cli.model_path)
        .ok()
        .and_then(|mut f| {
            use std::io::Read;
            let mut magic = [0u8; 8];
            f.read_exact(&mut magic).ok()?;
            Some(silicon_infer::litertlm::looks_like_litertlm(&magic))
        })
        .unwrap_or(false);
    if silicon_infer::litertlm::is_litertlm_path(&cli.model_path) || litertlm_magic {
        let (chat, repl, serve, bench) = match resolve_mode(&cli, ModelKind::LiteRtLm) {
            Mode::Serve => (true, false, true, false),
            Mode::Repl { chat } => (chat, true, false, false),
            Mode::Generate { chat, bench, .. } => (chat, false, false, bench),
            Mode::Check { .. } | Mode::Decide => unreachable!("rejected for .litertlm"),
        };
        if let Err(e) = silicon_infer::litertlm::gemma4::run_cli(
            &cli.model_path,
            &cli.prompt,
            cli.system_prompt.as_deref(),
            chat,
            repl,
            serve,
            cli.hide_thinking || cli.no_think,
            cli.raw_tags,
            cli.greedy || (bench && !cli.temp_flag),
            cli.max_tokens,
            cli.temp,
            cli.top_k,
            cli.top_p,
            cli.min_p,
            cli.rep_penalty,
            cli.seed,
            cli.stop_strings.clone(),
            cli.image.as_deref(),
            &cli.host,
            cli.port,
            bench,
        ) {
            eprintln!("LiteRT-LM / Gemma 4 inference failed: {e}");
            process::exit(1);
        }
        return;
    }

    let t0 = Instant::now();
    let gguf = GgufFile::open(&cli.model_path, true).unwrap_or_else(|e| {
        eprintln!("Failed to open GGUF '{}': {e}", cli.model_path.display());
        process::exit(1);
    });
    let cfg = ModelConfig::from_gguf(&gguf).unwrap_or_else(|e| {
        eprintln!("Unsupported or invalid GGUF model: {e}");
        process::exit(1);
    });
    let tok = Tokenizer::from_gguf(&gguf).expect("Tokenizer load failed");
    let mmap = MmapFile::open(&cli.model_path).expect("mmap failed");

    if cli.no_think
        && cli.chat
        && ChatTemplate::from_gguf(&gguf).is_ok_and(|t| !t.supports_enable_thinking())
    {
        eprintln!("warning: --no-think has no effect; this chat template never reads enable_thinking");
    }

    #[cfg(not(target_os = "macos"))]
    if cli.backend == Backend::Metal {
        eprintln!("--backend metal is only supported on macOS");
        process::exit(1);
    }

    // A decision read is one dense pass over the whole prompt: minutes on the CPU, seconds on Metal.
    if cfg!(target_os = "macos") && !cli.backend_explicit && !cli.raw && cfg.is_decision() {
        cli.backend = Backend::Metal;
    }
    let mode = resolve_mode(&cli, ModelKind::Gguf { decision: cfg.is_decision() });
    let speculative = cli.draft_model.is_some() || cli.draft_ngram.is_some();
    if speculative
        && !matches!(
            (cli.backend, &mode),
            (Backend::Metal, Mode::Generate { .. } | Mode::Serve | Mode::Repl { .. })
        )
    {
        eprintln!("error: --draft-model and --draft-ngram work only for generation, --serve and --repl with --backend metal");
        process::exit(1);
    }
    match (cli.backend, mode) {
        #[cfg(target_os = "macos")]
        (Backend::Metal, Mode::Serve) => {
            let srv_cfg = ServerConfig {
                host: cli.host.clone(),
                port: cli.port,
                max_ctx: cli.ctx_size,
                default_max_tokens: cli.max_tokens,
                default_effort: cli.reasoning_effort.clone(),
                enable_thinking: cli.no_think.then_some(false),
                default_temp: if cli.greedy { 0.0 } else { cli.temp },
                default_top_k: cli.top_k,
                default_top_p: cli.top_p,
                default_min_p: cli.min_p,
                default_rep_penalty: cli.rep_penalty,
                default_seed: cli.seed,
                spec: spec_options(&cli),
                cache_slots: cli.cache_slots,
            };
            run_metal_server(&srv_cfg, &cfg, &gguf, &mmap, &tok);
        }
        #[cfg(target_os = "macos")]
        (Backend::Metal, Mode::Repl { .. }) => run_metal_repl(&cli, &cfg, &gguf, &mmap, &tok),
        #[cfg(target_os = "macos")]
        (Backend::Metal, Mode::Check { decide: true }) => {
            let (_llama, dcfg) = require_decision_config(&cfg);
            let structured = cli.state.is_some() && cli.question.is_some();
            let (_codes, labels) = option_codes_and_labels(dcfg, &cli.options, structured);
            let prompt_ids = encode_decision_prompt(
                &tok,
                dcfg,
                if cli.prompt_explicit {
                    &cli.prompt
                } else {
                    "The capital of France is Paris."
                },
                cli.state.as_deref(),
                cli.question.as_deref(),
                &labels,
            )
            .unwrap_or_else(|e| {
                eprintln!("Failed to build decision prompt: {e}");
                process::exit(1);
            });
            run_noncausal_check(&cli, &cfg, &gguf, &mmap, &tok, &prompt_ids);
        }
        #[cfg(target_os = "macos")]
        (Backend::Metal, Mode::Decide) => run_metal_decide(&cli, &cfg, &gguf, &mmap, &tok),
        #[cfg(target_os = "macos")]
        (Backend::Metal, Mode::Check { decide: false }) => {
            let rendered_prompt = render_prompt(&cli, &gguf);
            if !cfg.is_causal() {
                let prompt_ids = tok.encode_prompt(&rendered_prompt, true);
                run_noncausal_check(&cli, &cfg, &gguf, &mmap, &tok, &prompt_ids);
            } else {
                run_metal_check(&cli, &cfg, &gguf, &mmap, &tok, &rendered_prompt);
            }
        }
        #[cfg(target_os = "macos")]
        (Backend::Metal, Mode::Generate { .. }) if speculative => {
            run_metal_speculative(&cli, &cfg, &gguf, &mmap, &tok, &render_prompt(&cli, &gguf))
        }
        #[cfg(target_os = "macos")]
        (Backend::Metal, Mode::Generate { .. }) => {
            let rendered_prompt = render_prompt(&cli, &gguf);
            run_metal(&cli, &cfg, &gguf, &mmap, &tok, &rendered_prompt);
        }
        #[cfg(not(target_os = "macos"))]
        (Backend::Metal, _) => unreachable!("rejected above"),
        (Backend::Cpu, Mode::Decide) => run_cpu_decide(&cli, &cfg, &gguf, &mmap, &tok),
        (Backend::Cpu, Mode::Generate { .. }) => {
            run_cpu(&cli, &cfg, &gguf, &mmap, &tok, t0);
        }
        (Backend::Cpu, Mode::Serve | Mode::Repl { .. } | Mode::Check { .. }) => {
            unreachable!("resolve rejects or replaces these on the CPU")
        }
    }
}

fn run_cpu(
    cli: &Cli,
    cfg: &ModelConfig,
    gguf: &GgufFile,
    mmap: &MmapFile,
    tok: &Tokenizer,
    t0: Instant,
) {
    let rendered_prompt = render_prompt(cli, gguf);
    let prompt_ids = tok.encode_prompt(&rendered_prompt, !cfg.is_inkling());
    let model = CpuModel::load(cfg.clone(), gguf, mmap).expect("Model load failed");
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let opts = ForwardOpts {
        emulate_ggml: cli.emu,
    };
    let mut sampler = build_sampler(cli);
    let stop = StopCriteria::default_for_tokenizer(tok, cli.stop_strings.clone());

    eprintln!(
        "Loaded {} ({}) in {:.2} ms | emu={} | mode={} | threads={}",
        cfg.name(),
        cfg.summary(),
        load_ms,
        opts.emulate_ggml,
        if cli.chat { "chat" } else { "raw" },
        rayon::current_num_threads()
    );

    let mut engine = AnyCpuEngine::with_max_ctx(
        &model,
        tok,
        opts,
        cli.ctx_size.min(cfg.context_length()),
    );
    require_fits_context(prompt_ids.len(), engine.max_ctx());
    if !cli.chat {
        print!("{}", cli.prompt);
        let _ = io::stdout().flush();
    }

    let mut formatter = ChatStreamFormatter::new(cli.hide_thinking, cli.raw_tags);
    let mut stdout = io::stdout();
    if cli.chat && ends_in_open_think(&rendered_prompt) {
        let _ = formatter.start_in_thinking(&mut stdout);
    }
    let stats = engine.generate_ids(&prompt_ids, cli.max_tokens, &mut sampler, &stop, |_id, piece| {
        if cli.chat {
            let _ = formatter.push(piece, &mut stdout);
        } else {
            let _ = write!(stdout, "{piece}");
            let _ = stdout.flush();
        }
    });
    if cli.chat {
        let _ = formatter.finish(&mut stdout);
    } else {
        println!();
    }

    if stats.finish == FinishReason::ContextFull {
        report_context_full(engine.max_ctx());
    }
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

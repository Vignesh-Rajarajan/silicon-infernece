use std::collections::HashMap;
use std::env;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::process;
use std::time::Instant;

use inkling_rs::chat::{ChatMessage, ChatStreamFormatter, ChatTemplate, StopCriteria};
use inkling_rs::config::{env_bool, Inkling2Config, RuntimeConfig};
use inkling_rs::engine::Engine;
use inkling_rs::gguf::GgufFile;
use inkling_rs::mmap::MmapFile;
use inkling_rs::model::inkling::{ForwardOpts, Inkling2Model};
use inkling_rs::model::kv_cache::ModelState;
use inkling_rs::sampler::Sampler;
use inkling_rs::tokenizer::Tokenizer;

#[cfg(target_os = "macos")]
use inkling_rs::metal::{percentiles, MetalModel, MetalTokenStats, M2_PEAK_BW_GBS};
#[cfg(target_os = "macos")]
use inkling_rs::server::{run_metal_server, ServerConfig};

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
    model_path: PathBuf,
    prompt: String,
    system_prompt: Option<String>,
    backend: Backend,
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
    raw_tags: bool,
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
         \n\
         Configuration precedence: CLI flags > INKLING_* env vars > config file > defaults\n\
         Config file lookup: --config <path>, $INKLING_CONFIG, ./inkling.json, ~/.config/inkling-rs/config.json\n\
         \n\
         Options:\n\
         \x20 -c, --config <path>       Path to JSON config file (or $INKLING_CONFIG)\n\
         \x20 -m, --model <path>        GGUF model path (required via flag, $INKLING_MODEL, or config)\n\
         \x20 -p, --prompt <text>       Input prompt (default: \"The capital of France is\")\n\
         \x20     --backend <cpu|metal> Execution backend ($INKLING_BACKEND; default: cpu, or metal for --repl/--serve)\n\
         \x20     --ctx-size <N>        Global KV cache context length ($INKLING_CTX_SIZE; default: 4096)\n\
         \x20     --peak-bw <GB/s>      Peak memory bandwidth for --bench % reporting ($INKLING_PEAK_BW_GBS; default: 100)\n\
         \x20     --check               Side-by-side CPU vs Metal parity check (every visit + 32 greedy tok)\n\
         \x20     --bench               Print per-token latency, GPU time, bytes read, GB/s, and p50/p95\n\
         \x20     --profile             Print per-stage GPU time and bandwidth breakdown for 1 warm decode token\n\
         \x20     --chat                Render prompt with GGUF tokenizer.chat_template\n\
         \x20     --repl                Interactive multi-turn Metal chat with persistent KV cache\n\
         \x20     --serve               Start local OpenAI-compatible HTTP server (/v1/chat/completions)\n\
         \x20     --host <addr>         HTTP bind address for --serve ($INKLING_HOST; default: 127.0.0.1)\n\
         \x20     --port <N>            HTTP bind port for --serve ($INKLING_PORT; default: 8080)\n\
         \x20     --hide-thinking       Suppress thinking tokens in --chat / --repl ($INKLING_HIDE_THINKING)\n\
         \x20     --raw-tags            Print raw special tags in chat mode ($INKLING_RAW_TAGS)\n\
         \x20     --system <text>       Optional system message ($INKLING_SYSTEM; used with --chat / --repl)\n\
         \x20     --effort <0.0..0.99>  Thinking effort level ($INKLING_EFFORT; used with --chat / --repl / --serve)\n\
         \x20     --greedy              Greedy argmax decoding (lowest ID wins ties)\n\
         \x20 -n, --max-tokens <N>      Max new tokens ($INKLING_MAX_TOKENS; default: 64, 32 --check, 1024 --repl/--serve)\n\
         \x20     --emu                 Enable GGML Q8_K/Q8_0/f16 CPU emulation ($INKLING_Q8_EMU=1)\n\
         \x20     --temp <f>            Sampling temperature ($INKLING_TEMP; default: 0.7; ignored if --greedy)\n\
         \x20     --top-k <N>           Top-k cutoff ($INKLING_TOP_K; default: 40; 0 disables)\n\
         \x20     --top-p <f>           Top-p nucleus cutoff ($INKLING_TOP_P; default: 0.95)\n\
         \x20     --min-p <f>           Min-p cutoff ($INKLING_MIN_P; default: 0.05)\n\
         \x20     --rep-penalty <f>     Repetition penalty ($INKLING_REP_PENALTY; default: 1.0)\n\
         \x20     --seed <u64>          PRNG seed ($INKLING_SEED; default: 42)\n\
         \x20     --stop <str>          Extra stop string (repeatable)\n\
         \x20 -h, --help                Show this help"
    );
}

fn env_parsed<T: std::str::FromStr>(key: &str) -> Option<T> {
    let raw = env::var(key).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    match trimmed.parse::<T>() {
        Ok(v) => Some(v),
        Err(_) => {
            eprintln!("Invalid value for ${key}='{trimmed}'");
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
    let mut system_prompt: Option<String> = env::var("INKLING_SYSTEM")
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| file_cfg.system_prompt.clone());
    let mut backend_opt: Option<Backend> = env::var("INKLING_BACKEND")
        .ok()
        .filter(|s| !s.trim().is_empty())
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
    let mut host = env::var("INKLING_HOST")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| file_cfg.host.clone())
        .unwrap_or_else(|| "127.0.0.1".to_string());
    let mut port: u16 = env_parsed("INKLING_PORT")
        .or(file_cfg.port)
        .unwrap_or(8080);
    let mut hide_thinking = env_bool("INKLING_HIDE_THINKING")
        .or(file_cfg.hide_thinking)
        .unwrap_or(false);
    let mut raw_tags = env_bool("INKLING_RAW_TAGS")
        .or(file_cfg.raw_tags)
        .unwrap_or(false);
    let mut greedy = false;
    let mut max_tokens_opt: Option<usize> =
        env_parsed("INKLING_MAX_TOKENS").or(file_cfg.max_tokens);
    let mut emu = env_bool("INKLING_Q8_EMU")
        .or(file_cfg.emu)
        .unwrap_or_else(|| ForwardOpts::from_env().emulate_ggml);
    let mut reasoning_effort: Option<f32> =
        env_parsed("INKLING_EFFORT").or(file_cfg.reasoning_effort);
    let mut temp: f32 = env_parsed("INKLING_TEMP").or(file_cfg.temp).unwrap_or(0.7);
    let mut top_k: usize = env_parsed("INKLING_TOP_K").or(file_cfg.top_k).unwrap_or(40);
    let mut top_p: f32 = env_parsed("INKLING_TOP_P").or(file_cfg.top_p).unwrap_or(0.95);
    let mut min_p: f32 = env_parsed("INKLING_MIN_P").or(file_cfg.min_p).unwrap_or(0.05);
    let mut rep_penalty: f32 = env_parsed("INKLING_REP_PENALTY")
        .or(file_cfg.rep_penalty)
        .unwrap_or(1.0);
    let mut seed: u64 = env_parsed("INKLING_SEED").or(file_cfg.seed).unwrap_or(42);
    let mut stop_strings: Vec<String> = Vec::new();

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
            "--hide-thinking" => {
                hide_thinking = true;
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
                reasoning_effort = Some(args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("Invalid float for --effort: {}", args[i + 1]);
                    process::exit(1);
                }));
                i += 2;
            }
            "--temp" if i + 1 < args.len() => {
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
        .or_else(|| env_parsed("INKLING_PEAK_BW_GBS"))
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
        model_path,
        prompt: prompt.unwrap_or_else(|| "The capital of France is".to_string()),
        system_prompt,
        backend,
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

    let mut cpu_state = ModelState::with_max_ctx(cfg, cli.ctx_size.min(cfg.context_length));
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
    let mut state = model
        .new_state_with_max_ctx(cli.ctx_size)
        .expect("MetalState alloc failed");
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

    // Batched / chunked Metal prefill (up to MAX_PREFILL_CHUNK = 64 tokens per chunk)
    let tp0 = Instant::now();
    let (mut last_logits, prefill_stats) = model.prefill(&prompt_ids, &mut state);
    let prefill_ms = tp0.elapsed().as_secs_f64() * 1000.0;

    // Decode loop
    let mut history = prompt_ids.clone();
    let mut generated_text = String::new();
    let mut token_stats: Vec<MetalTokenStats> = Vec::with_capacity(cli.max_tokens);
    let mut generated_tokens = 0usize;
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
            if cli.chat {
                let _ = formatter.push(&piece, &mut stdout);
            } else {
                let _ = write!(stdout, "{piece}");
                let _ = stdout.flush();
            }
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
                    st.pct_peak_of(cli.peak_bw_gbs),
                );
            }
            token_stats.push(st);
        }
    }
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

    if cli.profile {
        // 1. Batched prefill chunk profile (64 tokens on a fresh state)
        let mut chunk_ids = Vec::with_capacity(64);
        while chunk_ids.len() < 64 {
            chunk_ids.extend_from_slice(&prompt_ids);
        }
        chunk_ids.truncate(64);
        let mut pstate = model.new_state().expect("MetalState alloc failed");
        let p_rows = model.profile_chunk(&chunk_ids, &mut pstate);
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

#[cfg(target_os = "macos")]
fn run_metal_repl(
    cli: &Cli,
    cfg: &Inkling2Config,
    gguf: &GgufFile,
    mmap: &MmapFile,
    tok: &Tokenizer,
) {
    let t0 = Instant::now();
    let model = MetalModel::load(cfg.clone(), gguf, mmap).expect("Metal model load failed");
    let mut state = model
        .new_state_with_max_ctx(cli.ctx_size)
        .expect("MetalState alloc failed");
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let tmpl = ChatTemplate::from_gguf(gguf).unwrap_or_else(|e| {
        eprintln!("Failed to load chat template: {e}");
        process::exit(1);
    });
    let mut sampler = build_sampler(cli);
    let stop = StopCriteria::default_for_tokenizer(tok, cli.stop_strings.clone());
    let end_msg_id = tok.token_id("<|end_message|>");

    let mut effort = cli.reasoning_effort;
    let mut hide_thinking = cli.hide_thinking;
    let mut turn = 0usize;
    let mut history: Vec<u32> = Vec::new();
    let mut pending_tail: Vec<u32> = Vec::new();

    eprintln!(
        "Loaded {} on Metal ({}) in {:.2} ms | REPL (max_tokens={}, max_ctx={}, effort={})",
        cfg.name,
        model.dev.name(),
        load_ms,
        cli.max_tokens,
        state.max_ctx,
        effort.map(|e| format!("{e:.2}")).unwrap_or_else(|| "default".to_string()),
    );
    eprintln!("Commands: /clear (reset KV), /thinking (toggle thinking), /effort <0.0..0.99>, /exit");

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
        let input = raw_line.trim();
        if input.is_empty() {
            continue;
        }

        if input.starts_with('/') {
            let mut parts = input.splitn(2, char::is_whitespace);
            let cmd = parts.next().unwrap_or("");
            let arg = parts.next().map(str::trim).unwrap_or("");
            match cmd {
                "/exit" | "/quit" => break,
                "/clear" | "/reset" => {
                    state.reset();
                    history.clear();
                    pending_tail.clear();
                    turn = 0;
                    eprintln!("[cleared KV cache]");
                }
                "/thinking" => {
                    hide_thinking = !hide_thinking;
                    eprintln!(
                        "[thinking display: {}]",
                        if hide_thinking { "hidden" } else { "shown" }
                    );
                }
                "/effort" => {
                    if arg.is_empty() {
                        eprintln!(
                            "[effort: {}]",
                            effort.map(|e| format!("{e:.2}")).unwrap_or_else(|| "default".to_string())
                        );
                    } else if let Ok(v) = arg.parse::<f32>() {
                        effort = Some(v);
                        if turn > 0 {
                            eprintln!("[effort set to {v:.2} — run /clear to apply to a fresh session]");
                        } else {
                            eprintln!("[effort set to {v:.2}]");
                        }
                    } else {
                        eprintln!("[invalid effort '{arg}' — expected a float like 0.0 or 0.5]");
                    }
                }
                _ => {
                    eprintln!("[unknown command '{cmd}' — try /clear, /thinking, /effort <f>, /exit]");
                }
            }
            continue;
        }

        let turn_ids: Vec<u32> = if turn == 0 {
            let mut msgs = Vec::new();
            if let Some(sys) = &cli.system_prompt {
                msgs.push(ChatMessage::system(sys));
            }
            msgs.push(ChatMessage::user(input));
            let rendered = tmpl.render(&msgs, effort).unwrap_or_else(|e| {
                eprintln!("Failed to render chat template: {e}");
                process::exit(1);
            });
            tok.encode(&rendered)
        } else {
            let mut ids = std::mem::take(&mut pending_tail);
            let turn_str = format!("<|message_user|><|content_text|>{input}<|end_message|>");
            ids.extend(tok.encode(&turn_str));
            ids
        };

        if state.pos + turn_ids.len() + 2 >= state.max_ctx {
            eprintln!(
                "[context limit reached ({}/{} tokens) — run /clear to start a fresh session]",
                state.pos,
                state.max_ctx
            );
            continue;
        }

        let tp0 = Instant::now();
        let (mut last_logits, prefill_stats) = model.prefill(&turn_ids, &mut state);
        let prefill_ms = tp0.elapsed().as_secs_f64() * 1000.0;
        history.extend_from_slice(&turn_ids);

        let mut formatter = ChatStreamFormatter::new(hide_thinking, cli.raw_tags);
        let mut generated_text = String::new();
        let mut generated_tokens = 0usize;
        let mut decode_fwds = 0usize;
        let mut last_gen_id: Option<u32> = None;
        let mut unforwarded_id: Option<u32> = None;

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
            last_gen_id = Some(next_id);
            unforwarded_id = Some(next_id);

            let _ = formatter.push(&piece, &mut stdout);

            if stop.matches_stop_string(&generated_text) {
                break;
            }

            if step + 1 < cli.max_tokens {
                if state.pos + 1 >= state.max_ctx {
                    eprintln!("\n[context limit reached mid-turn — run /clear]");
                    break;
                }
                let (logits, _) = model.forward_token(next_id, &mut state, true);
                last_logits = logits;
                decode_fwds += 1;
                unforwarded_id = None;
            }
        }
        let decode_ms = td0.elapsed().as_secs_f64() * 1000.0;
        let _ = formatter.finish(&mut stdout);

        // If the turn stopped before feeding <|end_message|> (e.g. hit -n max_tokens),
        // queue the un-forwarded token and a closing <|end_message|> for the next prefill.
        if let Some(uid) = unforwarded_id {
            pending_tail.push(uid);
        }
        if let Some(em_id) = end_msg_id {
            if last_gen_id != Some(em_id) {
                pending_tail.push(em_id);
            }
        }

        turn += 1;
        let prefill_gpu_tok_s = if prefill_stats.gpu_ms > 0.0 {
            turn_ids.len() as f64 / (prefill_stats.gpu_ms / 1000.0)
        } else {
            0.0
        };
        let decode_tok_s = if decode_ms > 0.0 && decode_fwds > 0 {
            decode_fwds as f64 / (decode_ms / 1000.0)
        } else {
            0.0
        };
        eprintln!(
            "[turn {} | prefill: {} tok, {:.1} ms gpu ({:.1} tok/s), {:.1} ms wall | decode: {} tok ({:.2} tok/s) | ctx: {}/{}]",
            turn,
            turn_ids.len(),
            prefill_stats.gpu_ms,
            prefill_gpu_tok_s,
            prefill_ms,
            generated_tokens,
            decode_tok_s,
            state.pos,
            state.max_ctx,
        );
    }
}

fn main() {
    let cli = parse_cli();

    let t0 = Instant::now();
    let gguf = GgufFile::open(&cli.model_path, true).unwrap_or_else(|e| {
        eprintln!("Failed to open GGUF '{}': {e}", cli.model_path.display());
        process::exit(1);
    });
    let cfg = Inkling2Config::from_gguf(&gguf).expect("Config parse failed");
    let tok = Tokenizer::from_gguf(&gguf).expect("Tokenizer load failed");
    let mmap = MmapFile::open(&cli.model_path).expect("mmap failed");

    match cli.backend {
        Backend::Metal => {
            #[cfg(target_os = "macos")]
            {
                if cli.serve {
                    let srv_cfg = ServerConfig {
                        host: cli.host.clone(),
                        port: cli.port,
                        max_ctx: cli.ctx_size,
                        default_max_tokens: cli.max_tokens,
                        default_effort: cli.reasoning_effort,
                        default_temp: if cli.greedy { 0.0 } else { cli.temp },
                        default_top_k: cli.top_k,
                        default_top_p: cli.top_p,
                        default_min_p: cli.min_p,
                        default_rep_penalty: cli.rep_penalty,
                        default_seed: cli.seed,
                    };
                    run_metal_server(&srv_cfg, &cfg, &gguf, &mmap, &tok);
                } else if cli.repl {
                    run_metal_repl(&cli, &cfg, &gguf, &mmap, &tok);
                } else {
                    let rendered_prompt = render_prompt(&cli, &gguf);
                    if cli.check {
                        run_metal_check(&cli, &cfg, &gguf, &mmap, &tok, &rendered_prompt);
                    } else {
                        run_metal(&cli, &cfg, &gguf, &mmap, &tok, &rendered_prompt);
                    }
                }
                return;
            }
            #[cfg(not(target_os = "macos"))]
            {
                eprintln!("--backend metal is only supported on macOS");
                process::exit(1);
            }
        }
        Backend::Cpu => {
            if cli.repl || cli.serve {
                eprintln!("--repl and --serve currently require --backend metal (macOS)");
                process::exit(1);
            }
        }
    }

    let rendered_prompt = render_prompt(&cli, &gguf);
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

    let mut engine = Engine::with_max_ctx(&model, &tok, opts, cli.ctx_size.min(cfg.context_length));
    if !cli.chat {
        print!("{}", cli.prompt);
        let _ = io::stdout().flush();
    }

    let mut formatter = ChatStreamFormatter::new(cli.hide_thinking, cli.raw_tags);
    let mut stdout = io::stdout();
    let stats = engine.generate(&rendered_prompt, cli.max_tokens, &mut sampler, &stop, |_id, piece| {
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

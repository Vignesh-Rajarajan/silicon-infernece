//! Step 0c comparison harness: diffs `silicon-infer` against `tools/dump_ref` (`llama.cpp` CPU).
//!
//! Usage:
//!   SILICON_INFER_MODEL=/path/to/model.gguf cargo run --release --bin compare -- \
//!       --ref-dir golden/ref --prompt "The capital of France is" --emu both
//!
//! Metrics reported:
//! - Per traced tensor (mapped from our `Tracer` hook to `golden/ref/<step>/<ggml_name>.bin`):
//!   cosine similarity, relative RMS error (`rms(ours - ref) / rms(ref)`), max abs error.
//! - Per step logits (`golden/ref/logits_<step>.bin`):
//!   cosine similarity, top-1 match, top-5 overlap, and `KL(p_ref || p_ours)`.
//!
//! Exit gate (checked on EMU ON when `--emu on` or `--emu both`):
//! - All 48 `l_out` visits on every step have `cosine >= 0.9999`
//! - Every step's logits have `KL(p_ref || p_ours) < 1e-4`
//! - Every step's top-1 predicted token equals `llama.cpp`'s top-1.

use std::collections::HashSet;
use std::env;
use std::fs::File;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process;
use std::time::Instant;

use silicon_infer::config::{env_var, Inkling2Config, RuntimeConfig, DEFAULT_REF_DIR};
use silicon_infer::gguf::GgufFile;
use silicon_infer::mmap::MmapFile;
use silicon_infer::model::inkling::{ForwardOpts, Inkling2Model};
use silicon_infer::model::kv_cache::ModelState;
use silicon_infer::tokenizer::Tokenizer;

const DEFAULT_PROMPT: &str = "The capital of France is";

/// Maps our execution-order `visit_idx` (0..48) to `llama.cpp`'s graph layer index (`il`).
///
/// In `llama.cpp`'s `inkling2_loop` graph:
/// - Pass 0 (prelude `0..5`, core `6..17`, epilogue `18..23`) uses `il = phys_l` (`0..23`).
/// - Loop pass 1 (core `6..17`, our visits `18..29`) uses `il = 24 + (phys_l - 6)` (`24..35`).
/// - Loop pass 2 (core `6..17`, our visits `30..41`) uses `il = 36 + (phys_l - 6)` (`36..47`).
fn visit_to_ggml_il(phys_l: usize, pass_idx: usize, cfg: &Inkling2Config) -> usize {
    if pass_idx == 0 {
        phys_l
    } else {
        let loop_len = cfg.loop_end - cfg.loop_start;
        cfg.block_count + (pass_idx - 1) * loop_len + (phys_l - cfg.loop_start)
    }
}

/// Maps our clean `Tracer` hook `(name, ggml_il)` to `llama.cpp`'s `cb_eval` filename.
fn map_trace_to_ggml_filename(name: &str, ggml_il: usize) -> Option<String> {
    match name {
        "l_out" => Some(format!("l_out-{ggml_il}.bin")),
        "ffn_moe_out" => Some(format!("ffn_moe_out-{ggml_il}.bin")),
        "attn_out" => Some(format!("attn_out-{ggml_il}.bin")),
        "Qcur" => Some(format!("Qcur-{ggml_il}.bin")),
        "Kcur" => Some(format!("Kcur-{ggml_il}.bin")),
        "Vcur" => Some(format!("Vcur-{ggml_il}.bin")),
        "k_inp_unit" => Some(format!("norm-{ggml_il}.bin")),
        "v_inp_unit" => Some(format!("norm-{ggml_il}__1.bin")),
        "q_inp_unit" => Some(format!("norm-{ggml_il}__2.bin")),
        "ffn_moe_logits" => Some(format!("ffn_moe_logits-{ggml_il}.bin")),
        "ffn_moe_probs_biased" => Some(format!("ffn_moe_probs_biased-{ggml_il}.bin")),
        "ffn_moe_gate_up" => Some(format!("ffn_moe_gate_up-{ggml_il}.bin")),
        "ffn_moe_situ" => Some(format!("ffn_moe_situ-{ggml_il}.bin")),
        "ffn_moe_down" => Some(format!("ffn_moe_down-{ggml_il}.bin")),
        "ffn_moe_weights_scaled" => Some(format!("ffn_moe_weights_scaled-{ggml_il}.bin")),
        "ffn_inp_unit_local" => Some(format!("norm-{ggml_il}__1.bin")),
        "ffn_inp_unit_global" => Some(format!("norm-{ggml_il}__3.bin")),
        "Rcur" => Some(format!("Rcur-{ggml_il}.bin")),
        // Gated per-head attention output, before `attn_output` projection (q_dim wide).
        "attn_out_heads" => Some(format!("kqv_out-{ggml_il}.bin")),
        "ffn_inp" => Some(format!("ffn_inp-{ggml_il}.bin")),
        "attn_norm" => Some(format!("attn_norm-{ggml_il}.bin")),
        "ffn_norm" => Some(format!("ffn_norm-{ggml_il}.bin")),
        _ => None,
    }
}

/// Reads `[u32 ndims][i64 dims[ndims]][f32 data[nelements]]` written by `tools/dump_ref.c`.
fn read_ref_bin(path: &Path) -> io::Result<Vec<f32>> {
    let mut f = File::open(path)?;
    let mut b4 = [0u8; 4];
    f.read_exact(&mut b4)?;
    let ndims = u32::from_le_bytes(b4) as usize;

    let mut total: usize = 1;
    let mut b8 = [0u8; 8];
    for _ in 0..ndims {
        f.read_exact(&mut b8)?;
        let dim = i64::from_le_bytes(b8) as usize;
        total *= dim;
    }

    let mut raw = vec![0u8; total * 4];
    f.read_exact(&mut raw)?;
    let mut out = Vec::with_capacity(total);
    for chunk in raw.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy)]
struct TensorMetrics {
    cosine: f64,
    rel_rms: f64,
    max_abs: f64,
    /// Fraction of elements whose f32 bits match the reference exactly.
    exact: f64,
}

fn compare_tensors(ours: &[f32], reference: &[f32]) -> TensorMetrics {
    let n = ours.len().min(reference.len());
    let mut dot = 0.0f64;
    let mut norm_o = 0.0f64;
    let mut norm_r = 0.0f64;
    let mut diff_sq = 0.0f64;
    let mut max_abs = 0.0f64;

    for i in 0..n {
        let o = ours[i] as f64;
        let r = reference[i] as f64;
        dot += o * r;
        norm_o += o * o;
        norm_r += r * r;
        let d = (o - r).abs();
        diff_sq += d * d;
        if d > max_abs {
            max_abs = d;
        }
    }

    let cosine = if norm_o > 0.0 && norm_r > 0.0 {
        dot / (norm_o.sqrt() * norm_r.sqrt())
    } else if norm_o == 0.0 && norm_r == 0.0 {
        1.0
    } else {
        0.0
    };
    let rel_rms = if norm_r > 0.0 {
        (diff_sq / norm_r).sqrt()
    } else {
        diff_sq.sqrt()
    };

    let exact = ours.iter().zip(reference).filter(|(a, b)| a.to_bits() == b.to_bits()).count() as f64 / n.max(1) as f64;
    TensorMetrics {
        cosine,
        rel_rms,
        max_abs,
        exact,
    }
}

#[derive(Debug, Clone)]
struct LogitMetrics {
    step: usize,
    cosine: f64,
    rel_rms: f64,
    max_abs: f64,
    ref_top1: usize,
    ours_top1: usize,
    top5_overlap: usize,
    kl_ref_ours: f64,
}

fn top_k_indices(logits: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.select_nth_unstable_by(k.min(logits.len().saturating_sub(1)), |&a, &b| {
        logits[b].total_cmp(&logits[a])
    });
    idx.truncate(k);
    idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    idx
}

/// Computes `KL(p_ref || p_ours) = sum_i p_ref[i] * (log p_ref[i] - log p_ours[i])` in `f64`.
fn kl_divergence_from_logits(ref_logits: &[f32], ours_logits: &[f32]) -> f64 {
    let n = ref_logits.len().min(ours_logits.len());
    let max_r = ref_logits[..n]
        .iter()
        .fold(f64::NEG_INFINITY, |a, &b| a.max(b as f64));
    let max_o = ours_logits[..n]
        .iter()
        .fold(f64::NEG_INFINITY, |a, &b| a.max(b as f64));

    let mut sum_exp_r = 0.0f64;
    let mut sum_exp_o = 0.0f64;
    for i in 0..n {
        sum_exp_r += (ref_logits[i] as f64 - max_r).exp();
        sum_exp_o += (ours_logits[i] as f64 - max_o).exp();
    }
    let log_z_r = max_r + sum_exp_r.ln();
    let log_z_o = max_o + sum_exp_o.ln();

    let mut kl = 0.0f64;
    for i in 0..n {
        let lr = ref_logits[i] as f64 - log_z_r;
        let lo = ours_logits[i] as f64 - log_z_o;
        let pr = lr.exp();
        if pr > 0.0 {
            kl += pr * (lr - lo);
        }
    }
    kl.max(0.0)
}

struct RunReport {
    min_l_out_cos: f64,
    l_out_checked: usize,
    logit_steps: Vec<LogitMetrics>,
}

fn run_comparison(
    model: &Inkling2Model<'_>,
    tok: &Tokenizer,
    ids: &[u32],
    ref_dir: &Path,
    emulate_ggml: bool,
) -> RunReport {
    let mut state = ModelState::new(&model.cfg);
    let opts = ForwardOpts { emulate_ggml };

    let mut min_l_out_cos = 1.0f64;
    let mut worst_l_out_label = String::from("<none>");
    let mut max_l_out_rel_rms = 0.0f64;
    let mut max_l_out_max_abs = 0.0f64;
    let mut l_out_checked = 0usize;

    let mut other_checked = 0usize;
    let mut min_other_cos = 1.0f64;
    let mut worst_other_label = String::from("<none>");

    let schedule = model.cfg.execution_schedule();
    let mut first_div_per_step: Vec<Option<String>> = vec![None; ids.len()];
    let mut first_jump_per_step: Vec<Option<String>> = vec![None; ids.len()];
    let mut logit_steps = Vec::new();

    for (step, &tid) in ids.iter().enumerate() {
        let step_dir = ref_dir.join(step.to_string());
        let mut our_sel: Vec<f32> = Vec::new();
        let mut cb = |name: &str, visit_idx: usize, data: &[f32]| {
            if name == "ffn_moe_probs_biased" {
                our_sel = data.to_vec();
            }
            if step == 0 && (visit_idx == 0 || visit_idx == 5) {
                let want = match (visit_idx, name) {
                    (0, "attn_norm" | "k_raw") => true,
                    (5, "x_k" | "dyn_k" | "k_raw" | "k_sconv" | "x_v" | "dyn_v" | "v_raw" | "v_sconv" | "attn_norm" | "Qcur" | "Kcur" | "Vcur" | "Rcur" | "sink" | "attn_proj" | "attn_out") => true,
                    _ => false,
                };
                if want && data.len() >= 3 {
                    let tag = if emulate_ggml { "EMU" } else { "F32" };
                    println!(
                        "  [step0 {tag} L{visit_idx} {name:10}] = [{:9.4}, {:9.4}, {:9.4}]",
                        data[0], data[1], data[2]
                    );
                }
            }
            let (phys_l, pass_idx) = schedule[visit_idx];
            let ggml_il = visit_to_ggml_il(phys_l, pass_idx, &model.cfg);
            if name == "ffn_moe_topk" {
                // Expert-set diff vs llama.cpp, with the biased-score margin around the top-k cutoff.
                let Ok(ref_ids) = read_ref_bin(&step_dir.join(format!("ffn_moe_topk-{ggml_il}.bin"))) else {
                    return;
                };
                let mut ours: Vec<i64> = data.iter().map(|&v| v as i64).collect();
                let mut theirs: Vec<i64> = ref_ids.iter().map(|&v| v as i64).collect();
                ours.sort();
                theirs.sort();
                if ours != theirs {
                    let only_ours: Vec<i64> = ours.iter().filter(|e| !theirs.contains(e)).copied().collect();
                    let only_ref: Vec<i64> = theirs.iter().filter(|e| !ours.contains(e)).copied().collect();
                    let sc = read_ref_bin(&step_dir.join(format!("ffn_moe_probs_biased-{ggml_il}.bin"))).unwrap_or_default();
                    let fmt = |ids: &[i64]| -> String {
                        ids.iter()
                            .map(|&e| {
                                let r = sc.get(e as usize).copied().unwrap_or(f32::NAN);
                                let o = our_sel.get(e as usize).copied().unwrap_or(f32::NAN);
                                format!("{e}(ref {r:+.5} ours {o:+.5})")
                            })
                            .collect::<Vec<_>>()
                            .join(" ")
                    };
                    println!(
                        "  [ROUTING FLIP s{step} v{visit_idx} L{phys_l} p{pass_idx} il={ggml_il}] ours-only: {} | ref-only: {}",
                        fmt(&only_ours),
                        fmt(&only_ref)
                    );
                }
                return;
            }
            let Some(fname) = map_trace_to_ggml_filename(name, ggml_il) else {
                return;
            };
            let path = step_dir.join(&fname);
            if !path.exists() {
                return;
            }
            let Ok(ref_data) = read_ref_bin(&path) else {
                return;
            };
            let m = compare_tensors(data, &ref_data);
            let moe_detail = name.starts_with("ffn_moe_") && !matches!(name, "ffn_moe_out" | "ffn_moe_logits" | "ffn_moe_probs_biased");
            if visit_idx < 3 || std::env::var("CMP_ALL").is_ok() || !(moe_detail || matches!(name, "l_out" | "attn_out" | "ffn_moe_out" | "ffn_moe_logits" | "ffn_moe_probs_biased")) {
                println!(
                    "  [ref check s{step} v{visit_idx} {fname:16}] cos={:.6} rel_rms={:.2e} max_abs={:.4} bit-exact={:.4}",
                    m.cosine, m.rel_rms, m.max_abs, m.exact
                );
            }
            if first_div_per_step[step].is_none() && m.cosine < 0.9999 {
                first_div_per_step[step] = Some(format!(
                    "v={visit_idx} (L{phys_l} p{pass_idx}, {fname}): cos={:.6} rel_rms={:.5} max_abs={:.4}",
                    m.cosine, m.rel_rms, m.max_abs
                ));
            }
            if first_jump_per_step[step].is_none() && m.cosine < 0.999 {
                first_jump_per_step[step] = Some(format!(
                    "v={visit_idx} (L{phys_l} p{pass_idx}, {fname}): cos={:.6} rel_rms={:.5} max_abs={:.4}",
                    m.cosine, m.rel_rms, m.max_abs
                ));
            }
            if name == "l_out" {
                l_out_checked += 1;
                if m.cosine < min_l_out_cos {
                    min_l_out_cos = m.cosine;
                    worst_l_out_label = format!("step={step} v={visit_idx} (L{phys_l} p{pass_idx}) {fname}");
                }
                if m.rel_rms > max_l_out_rel_rms {
                    max_l_out_rel_rms = m.rel_rms;
                }
                if m.max_abs > max_l_out_max_abs {
                    max_l_out_max_abs = m.max_abs;
                }
            } else {
                other_checked += 1;
                if m.cosine < min_other_cos {
                    min_other_cos = m.cosine;
                    worst_other_label = format!("step={step} v={visit_idx} (L{phys_l} p{pass_idx}) {fname}");
                }
            }
        };

        let logits = model.forward_token(tid, &mut state, true, opts, Some(&mut cb));

        let ref_logits_path = ref_dir.join(format!("logits_{step}.bin"));
        if let Ok(ref_logits) = read_ref_bin(&ref_logits_path) {
            let tm = compare_tensors(&logits, &ref_logits);
            let ref_top5 = top_k_indices(&ref_logits, 5);
            let ours_top5 = top_k_indices(&logits, 5);
            let ref_set: HashSet<usize> = ref_top5.iter().copied().collect();
            let top5_overlap = ours_top5.iter().filter(|id| ref_set.contains(id)).count();
            let kl = kl_divergence_from_logits(&ref_logits, &logits);

            logit_steps.push(LogitMetrics {
                step,
                cosine: tm.cosine,
                rel_rms: tm.rel_rms,
                max_abs: tm.max_abs,
                ref_top1: ref_top5[0],
                ours_top1: ours_top5[0],
                top5_overlap,
                kl_ref_ours: kl,
            });
        } else {
            eprintln!("Warning: missing reference logits at {}", ref_logits_path.display());
        }
    }

    let label = if emulate_ggml { "EMU ON  (Q8K/Q8_0/BF16 + KV f16)" } else { "EMU OFF (pure f32 activations & KV)" };
    println!("\n=== {label} ===");
    println!(
        "l_out ({l_out_checked} checks): min_cos={min_l_out_cos:.6} (worst: {worst_l_out_label}) | max_rel_rms={max_l_out_rel_rms:.5} | max_abs={max_l_out_max_abs:.5}"
    );
    if other_checked > 0 {
        println!(
            "other ({other_checked} checks): min_cos={min_other_cos:.6} (worst: {worst_other_label})"
        );
    }
    for (step, div) in first_div_per_step.iter().enumerate() {
        if let Some(msg) = div {
            println!("  step {step} first < 0.9999 -> {msg}");
        }
        if let Some(jmsg) = &first_jump_per_step[step] {
            println!("  step {step} first < 0.9990 -> {jmsg}");
        }
    }
    println!(
        "{:>4}  {:>9}  {:>9}  {:>8}  {:>11}  {:>5}  {:>18}  {:>18}",
        "step", "cos", "rel_rms", "max_abs", "KL(ref||us)", "top5", "ref_top1", "ours_top1"
    );
    for ls in &logit_steps {
        let ref_txt = format!("{} ({:?})", ls.ref_top1, tok.decode(&[ls.ref_top1 as u32]));
        let ours_txt = format!("{} ({:?})", ls.ours_top1, tok.decode(&[ls.ours_top1 as u32]));
        let eq = if ls.ref_top1 == ls.ours_top1 { "==" } else { "!=" };
        println!(
            "{:>4}  {:>9.6}  {:>9.5}  {:>8.4}  {:>11.3e}  {:>3}/5  {:>18} {} {}",
            ls.step, ls.cosine, ls.rel_rms, ls.max_abs, ls.kl_ref_ours, ls.top5_overlap, ref_txt, eq, ours_txt
        );
    }

    RunReport {
        min_l_out_cos,
        l_out_checked,
        logit_steps,
    }
}

fn main() {
    let mut config_path: Option<PathBuf> = None;
    let mut cli_model: Option<String> = None;
    let mut prompt = env_var("PROMPT").unwrap_or_else(|| DEFAULT_PROMPT.to_string());
    let mut cli_ref_dir: Option<String> = None;
    let mut emu_mode = String::from("both");
    let mut max_steps: Option<usize> = None;

    let args: Vec<String> = env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-c" | "--config" if i + 1 < args.len() => {
                config_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "-m" | "--model" if i + 1 < args.len() => {
                cli_model = Some(args[i + 1].clone());
                i += 2;
            }
            "-p" | "--prompt" if i + 1 < args.len() => {
                prompt = args[i + 1].clone();
                i += 2;
            }
            "-r" | "--ref-dir" if i + 1 < args.len() => {
                cli_ref_dir = Some(args[i + 1].clone());
                i += 2;
            }
            "--emu" if i + 1 < args.len() => {
                emu_mode = args[i + 1].to_lowercase();
                i += 2;
            }
            "--max-steps" if i + 1 < args.len() => {
                max_steps = Some(args[i + 1].parse().expect("--max-steps must be an integer"));
                i += 2;
            }
            "-h" | "--help" => {
                eprintln!(
                    "Usage: compare [options]\n\
                     \x20 -c, --config <path>    JSON config file (or $SILICON_INFER_CONFIG)\n\
                     \x20 -m, --model <path>     GGUF model path (or $SILICON_INFER_MODEL / config)\n\
                     \x20 -p, --prompt <text>    Prompt (or $SILICON_INFER_PROMPT; default: \"{DEFAULT_PROMPT}\")\n\
                     \x20 -r, --ref-dir <dir>    Reference dump dir (or $SILICON_INFER_REF_DIR; default: {DEFAULT_REF_DIR})\n\
                     \x20     --emu <both|on|off> Run with GGML emulation on, off, or both (default: both)\n\
                     \x20     --max-steps <N>     Limit to first N prompt tokens"
                );
                return;
            }
            other => {
                eprintln!("Unknown argument: {other}");
                process::exit(1);
            }
        }
    }

    let rt_cfg = RuntimeConfig::load(config_path.as_deref()).unwrap_or_else(|e| {
        eprintln!("Configuration error: {e}");
        process::exit(1);
    });
    let model_path = rt_cfg
        .resolve_model_path(cli_model.as_deref())
        .unwrap_or_else(|e| {
            eprintln!("error: {e}");
            process::exit(1);
        });
    let ref_dir = rt_cfg.resolve_ref_dir(cli_ref_dir.as_deref());

    let t0 = Instant::now();
    let gguf = GgufFile::open(&model_path, true).expect("Failed to open GGUF");
    let cfg = Inkling2Config::from_gguf(&gguf).expect("Config parse failed");
    let tok = Tokenizer::from_gguf(&gguf).expect("Tokenizer load failed");
    let mmap = MmapFile::open(&model_path).expect("mmap failed");
    let model = Inkling2Model::load(cfg, &gguf, &mmap).expect("Model load failed");
    println!(
        "Loaded {} in {:.2} ms | ref_dir={} | prompt={:?}",
        model.cfg.name,
        t0.elapsed().as_secs_f64() * 1000.0,
        ref_dir.display(),
        prompt
    );

    let mut ids = tok.encode(&prompt);
    if let Some(n) = max_steps {
        ids.truncate(n);
    }
    println!("Tokens ({}): {:?}", ids.len(), ids);

    let mut emu_on_report: Option<RunReport> = None;
    if emu_mode == "both" || emu_mode == "on" {
        emu_on_report = Some(run_comparison(&model, &tok, &ids, &ref_dir, true));
    }
    if emu_mode == "both" || emu_mode == "off" {
        let _off = run_comparison(&model, &tok, &ids, &ref_dir, false);
    }

    if let Some(r) = emu_on_report {
        let all_top1_eq = !r.logit_steps.is_empty()
            && r.logit_steps.iter().all(|s| s.ref_top1 == s.ours_top1);
        let max_kl = r
            .logit_steps
            .iter()
            .map(|s| s.kl_ref_ours)
            .fold(0.0f64, f64::max);
        let l_out_ok = r.l_out_checked > 0 && r.min_l_out_cos >= 0.9999;
        let kl_ok = !r.logit_steps.is_empty() && max_kl < 1e-4;

        println!("\n=== Step 0c Exit Gate (EMU ON) ===");
        println!(
            "  l_out min_cos >= 0.9999 : {} ({:.6})",
            if l_out_ok { "PASS" } else { "FAIL" },
            r.min_l_out_cos
        );
        println!(
            "  logits max KL < 1e-4    : {} ({:.3e})",
            if kl_ok { "PASS" } else { "FAIL" },
            max_kl
        );
        println!(
            "  top-1 equal every step  : {}",
            if all_top1_eq { "PASS" } else { "FAIL" }
        );

        if !(l_out_ok && kl_ok && all_top1_eq) {
            process::exit(1);
        }
    }
}

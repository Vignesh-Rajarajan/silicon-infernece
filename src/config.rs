use std::env;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::chat::ReasoningEffort;
use crate::gguf::GgufFile;
use crate::model::kv_cache::DEFAULT_MAX_CTX;

/// Strongly-typed Inkling-2-Mini (`inkling2_loop`) architecture configuration
/// parsed directly from GGUF metadata keys.
#[derive(Debug, Clone)]
pub struct Inkling2Config {
    pub name: String,
    pub block_count: usize,
    pub context_length: usize,
    pub embedding_length: usize,
    pub vocab_size: usize,
    pub vocab_size_unpadded: usize,
    pub rms_norm_eps: f32,

    // Attention
    pub head_count: Vec<usize>,
    pub head_count_kv: Vec<usize>,
    pub head_dim: usize,
    pub sliding_window: usize,
    pub sliding_window_pattern: Vec<bool>,
    pub relative_length: usize,
    pub relative_extent: usize,
    pub qk_clip: f32,
    pub relative_clip: f32,
    pub log_scale_floor: usize,
    pub log_scale_alpha: f32,
    pub shortconv_l_cache: usize,
    pub attn_res_block_size: usize,

    // MoE
    pub expert_count: usize,
    pub expert_used_count: usize,
    pub expert_ffn_length: usize,
    pub expert_weights_scale: f32,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub final_logit_softcapping: f32,

    // Loop
    pub loop_start: usize,
    pub loop_end: usize,
    pub loop_count: usize,
    pub loop_gate_rank: usize,
    pub loop_varying: bool,
}

impl Inkling2Config {
    pub fn from_gguf(gguf: &GgufFile) -> io::Result<Self> {
        let arch = gguf
            .metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if arch != "inkling2_loop" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Expected architecture 'inkling2_loop', found '{arch}'"),
            ));
        }

        let get_u = |k: &str| -> io::Result<usize> {
            gguf.metadata
                .get(k)
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .ok_or_else(|| missing_key(k))
        };
        let get_f = |k: &str| -> io::Result<f32> {
            gguf.metadata
                .get(k)
                .and_then(|v| v.as_f32())
                .ok_or_else(|| missing_key(k))
        };

        let head_count = gguf
            .metadata
            .get("inkling2_loop.attention.head_count")
            .and_then(|v| v.as_u32_vec())
            .map(|v| v.into_iter().map(|x| x as usize).collect())
            .ok_or_else(|| missing_key("inkling2_loop.attention.head_count"))?;

        let head_count_kv = gguf
            .metadata
            .get("inkling2_loop.attention.head_count_kv")
            .and_then(|v| v.as_u32_vec())
            .map(|v| v.into_iter().map(|x| x as usize).collect())
            .ok_or_else(|| missing_key("inkling2_loop.attention.head_count_kv"))?;

        let sliding_window_pattern = gguf
            .metadata
            .get("inkling2_loop.attention.sliding_window_pattern")
            .and_then(|v| v.as_bool_vec())
            .ok_or_else(|| missing_key("inkling2_loop.attention.sliding_window_pattern"))?;

        let name = gguf
            .metadata
            .get("general.name")
            .and_then(|v| v.as_str())
            .unwrap_or("Inkling-2-Mini")
            .to_string();

        Ok(Self {
            name,
            block_count: get_u("inkling2_loop.block_count")?,
            context_length: get_u("inkling2_loop.context_length")?,
            embedding_length: get_u("inkling2_loop.embedding_length")?,
            vocab_size: get_u("inkling2_loop.vocab_size")?,
            vocab_size_unpadded: get_u("inkling2_loop.vocab_size_unpadded")?,
            rms_norm_eps: get_f("inkling2_loop.attention.layer_norm_rms_epsilon")?,
            head_count,
            head_count_kv,
            head_dim: get_u("inkling2_loop.attention.key_length")?,
            sliding_window: get_u("inkling2_loop.attention.sliding_window")?,
            sliding_window_pattern,
            relative_length: get_u("inkling2_loop.attention.relative_length")?,
            relative_extent: get_u("inkling2_loop.attention.relative_extent")?,
            qk_clip: get_f("inkling2_loop.attention.qk_clip")?,
            relative_clip: get_f("inkling2_loop.attention.relative_clip")?,
            log_scale_floor: get_u("inkling2_loop.attention.log_scale_floor")?,
            log_scale_alpha: get_f("inkling2_loop.attention.log_scale_alpha")?,
            shortconv_l_cache: get_u("inkling2_loop.shortconv.l_cache")?,
            attn_res_block_size: get_u("inkling2_loop.attn_res.block_size")?,
            expert_count: get_u("inkling2_loop.expert_count")?,
            expert_used_count: get_u("inkling2_loop.expert_used_count")?,
            expert_ffn_length: get_u("inkling2_loop.expert_feed_forward_length")?,
            expert_weights_scale: get_f("inkling2_loop.expert_weights_scale")?,
            situ_beta: get_f("inkling2_loop.activation.situ_beta")?,
            situ_linear_beta: get_f("inkling2_loop.activation.situ_linear_beta")?,
            final_logit_softcapping: get_f("inkling2_loop.final_logit_softcapping")?,
            loop_start: get_u("inkling2_loop.loop.start")?,
            loop_end: get_u("inkling2_loop.loop.end")?,
            loop_count: get_u("inkling2_loop.loop.count")?,
            loop_gate_rank: get_u("inkling2_loop.loop.gate_rank")?,
            loop_varying: gguf
                .metadata
                .get("inkling2_loop.loop.varying")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
        })
    }

    /// Total effective layer visits per token (prelude + core * loop_count + coda).
    pub fn total_visits(&self) -> usize {
        let prelude = self.loop_start;
        let core = (self.loop_end - self.loop_start) * self.loop_count;
        let coda = self.block_count - self.loop_end;
        prelude + core + coda
    }

    /// Returns the execution schedule: Vec<(physical_layer_idx, loop_pass_idx)>.
    pub fn execution_schedule(&self) -> Vec<(usize, usize)> {
        let mut sched = Vec::with_capacity(self.total_visits());
        for l in 0..self.loop_start {
            sched.push((l, 0));
        }
        for pass in 0..self.loop_count {
            for l in self.loop_start..self.loop_end {
                sched.push((l, pass));
            }
        }
        for l in self.loop_end..self.block_count {
            sched.push((l, 0));
        }
        sched
    }
}

fn missing_key(key: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("Missing required GGUF metadata key: {key}"),
    )
}

/// Default reference dump directory used by `compare`, `dump_ref`, and parity tests.
pub const DEFAULT_REF_DIR: &str = "golden/ref";

/// Primary environment variable prefix (`SILICON_INFER_*`).
pub const ENV_PREFIX: &str = "SILICON_INFER_";
/// Legacy environment variable prefix (`INKLING_*`), accepted as a fallback.
pub const LEGACY_ENV_PREFIX: &str = "INKLING_";

/// Looks up `SILICON_INFER_<suffix>` first, falling back to legacy `INKLING_<suffix>`.
/// Empty/whitespace-only values are treated as unset.
pub fn env_var(suffix: &str) -> Option<String> {
    for prefix in [ENV_PREFIX, LEGACY_ENV_PREFIX] {
        let key = format!("{prefix}{suffix}");
        if let Ok(val) = env::var(&key) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

/// Optional JSON configuration file loaded by the CLI, server, tools, and tests.
///
/// Discovery order (first match wins):
/// 1. Explicit `--config <path>` CLI flag (error if missing/invalid)
/// 2. `$SILICON_INFER_CONFIG` (or legacy `$INKLING_CONFIG`) (error if missing/invalid)
/// 3. `./silicon-infer.json` (fallback: `./inkling.json`)
/// 4. `$XDG_CONFIG_HOME/silicon-infer/config.json` or `$HOME/.config/silicon-infer/config.json`
///    (fallback: `.../inkling-rs/config.json`)
///
/// Runtime precedence is always: **CLI flags > `SILICON_INFER_*` (or `INKLING_*`) env vars > config file > defaults**.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct RuntimeConfig {
    pub model_path: Option<String>,
    pub backend: Option<String>,
    pub ctx_size: Option<usize>,
    pub host: Option<String>,
    pub port: Option<u16>,
    pub max_tokens: Option<usize>,
    pub system_prompt: Option<String>,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub temp: Option<f32>,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub rep_penalty: Option<f32>,
    pub seed: Option<u64>,
    pub emu: Option<bool>,
    pub hide_thinking: Option<bool>,
    pub raw_tags: Option<bool>,
    pub ref_dir: Option<String>,
    pub peak_bw_gbs: Option<f64>,
}

/// Expands a leading `~` or `~/` to `$HOME`.
pub fn expand_tilde(raw: &str) -> PathBuf {
    if raw == "~" {
        if let Ok(home) = env::var("HOME") {
            return PathBuf::from(home);
        }
    } else if let Some(rest) = raw.strip_prefix("~/") {
        if let Ok(home) = env::var("HOME") {
            return PathBuf::from(home).join(rest);
        }
    }
    PathBuf::from(raw)
}

fn user_config_path_for(dir_name: &str) -> Option<PathBuf> {
    if let Ok(xdg) = env::var("XDG_CONFIG_HOME") {
        if !xdg.trim().is_empty() {
            return Some(PathBuf::from(xdg).join(dir_name).join("config.json"));
        }
    }
    env::var("HOME")
        .ok()
        .filter(|h| !h.trim().is_empty())
        .map(|home| PathBuf::from(home).join(".config").join(dir_name).join("config.json"))
}

/// Returns the default user-level config file path (`$XDG_CONFIG_HOME/silicon-infer/config.json`
/// or `$HOME/.config/silicon-infer/config.json`).
pub fn user_config_path() -> Option<PathBuf> {
    user_config_path_for("silicon-infer")
}

impl RuntimeConfig {
    /// Loads `RuntimeConfig` from an explicit path, `$SILICON_INFER_CONFIG` (`$INKLING_CONFIG`),
    /// `./silicon-infer.json` (`./inkling.json`), or the XDG/user config directory. Missing default
    /// locations silently return `Default::default()`, while an explicitly requested config path
    /// returns an error if unreadable or invalid JSON.
    pub fn load(explicit_path: Option<&Path>) -> io::Result<Self> {
        let explicit = explicit_path
            .map(|p| expand_tilde(&p.to_string_lossy()))
            .or_else(|| env_var("CONFIG").map(|s| expand_tilde(&s)));

        if let Some(path) = explicit {
            return Self::from_file(&path);
        }

        for local in ["silicon-infer.json", "inkling.json"] {
            let p = PathBuf::from(local);
            if p.is_file() {
                return Self::from_file(&p);
            }
        }

        for dir_name in ["silicon-infer", "inkling-rs"] {
            if let Some(user_cfg) = user_config_path_for(dir_name) {
                if user_cfg.is_file() {
                    return Self::from_file(&user_cfg);
                }
            }
        }

        Ok(Self::default())
    }

    pub fn from_file(path: &Path) -> io::Result<Self> {
        let raw = fs::read_to_string(path).map_err(|e| {
            io::Error::new(
                e.kind(),
                format!("Failed to read config file '{}': {e}", path.display()),
            )
        })?;
        serde_json::from_str(&raw).map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Invalid JSON in config file '{}': {e}", path.display()),
            )
        })
    }

    /// Resolves the GGUF model path using precedence:
    /// CLI arg > `$SILICON_INFER_MODEL` (or `$INKLING_MODEL`) > config file.
    pub fn resolve_model_path(&self, cli_model: Option<&str>) -> io::Result<PathBuf> {
        let raw = cli_model
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .or_else(|| env_var("MODEL"))
            .or_else(|| {
                self.model_path
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(String::from)
            });

        match raw {
            Some(p) => Ok(expand_tilde(&p)),
            None => Err(io::Error::new(
                io::ErrorKind::NotFound,
                "Model path not configured. Provide one via:\n  \
                 1. CLI flag:   -m / --model /path/to/model.gguf\n  \
                 2. Env var:    export SILICON_INFER_MODEL=/path/to/model.gguf\n  \
                 3. Config:     \"model_path\" in ./silicon-infer.json or ~/.config/silicon-infer/config.json (see silicon-infer.example.json)",
            )),
        }
    }

    /// Resolves context window size (CLI > `$SILICON_INFER_CTX_SIZE` > config file > `DEFAULT_MAX_CTX`).
    pub fn resolve_ctx_size(&self, cli_ctx: Option<usize>) -> io::Result<usize> {
        if let Some(v) = cli_ctx {
            return validate_ctx_size(v);
        }
        if let Some(raw) = env_var("CTX_SIZE") {
            let v = raw.parse::<usize>().map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("Invalid CTX_SIZE='{raw}' (expected positive integer)"),
                )
            })?;
            return validate_ctx_size(v);
        }
        if let Some(v) = self.ctx_size {
            return validate_ctx_size(v);
        }
        Ok(DEFAULT_MAX_CTX)
    }

    /// Resolves the reference dump directory (CLI > `$SILICON_INFER_REF_DIR` > config file > `golden/ref`).
    pub fn resolve_ref_dir(&self, cli_ref_dir: Option<&str>) -> PathBuf {
        let raw = cli_ref_dir
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .or_else(|| env_var("REF_DIR"))
            .or_else(|| {
                self.ref_dir
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(String::from)
            })
            .unwrap_or_else(|| DEFAULT_REF_DIR.to_string());
        expand_tilde(&raw)
    }
}

fn validate_ctx_size(v: usize) -> io::Result<usize> {
    if v < 16 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("ctx_size must be at least 16, got {v}"),
        ));
    }
    Ok(v)
}

/// Convenience helper for binaries, examples, and tests to resolve the GGUF model path
/// via CLI > `$SILICON_INFER_MODEL` (`$INKLING_MODEL`) > config file.
pub fn resolve_model_path(
    cli_model: Option<&str>,
    explicit_config: Option<&Path>,
) -> io::Result<PathBuf> {
    let cfg = RuntimeConfig::load(explicit_config)?;
    cfg.resolve_model_path(cli_model)
}

/// Convenience helper to resolve the reference dump directory (`golden/ref` by default).
pub fn resolve_ref_dir(
    cli_ref_dir: Option<&str>,
    explicit_config: Option<&Path>,
) -> io::Result<PathBuf> {
    let cfg = RuntimeConfig::load(explicit_config)?;
    Ok(cfg.resolve_ref_dir(cli_ref_dir))
}

/// Helper to read an optional boolean environment variable (`SILICON_INFER_<suffix>` or legacy
/// `INKLING_<suffix>`) accepting `1`/`true`/`yes` vs `0`/`false`/`no`.
pub fn env_bool(suffix: &str) -> Option<bool> {
    let raw = env_var(suffix)?;
    if raw == "1" || raw.eq_ignore_ascii_case("true") || raw.eq_ignore_ascii_case("yes") {
        Some(true)
    } else if raw == "0" || raw.eq_ignore_ascii_case("false") || raw.eq_ignore_ascii_case("no") {
        Some(false)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expand_tilde_uses_home() {
        let home = env::var("HOME").unwrap_or_default();
        if !home.is_empty() {
            assert_eq!(
                expand_tilde("~/models/test.gguf"),
                PathBuf::from(&home).join("models/test.gguf")
            );
            assert_eq!(expand_tilde("~"), PathBuf::from(&home));
        }
        assert_eq!(expand_tilde("/abs/model.gguf"), PathBuf::from("/abs/model.gguf"));
    }

    #[test]
    fn runtime_config_parses_partial_json() {
        let json = r#"{
            "model_path": "~/models/model.gguf",
            "host": "0.0.0.0",
            "port": 9090,
            "ctx_size": 8192,
            "peak_bw_gbs": 200.0
        }"#;
        let cfg: RuntimeConfig = serde_json::from_str(json).expect("valid json");
        assert_eq!(cfg.model_path.as_deref(), Some("~/models/model.gguf"));
        assert_eq!(cfg.host.as_deref(), Some("0.0.0.0"));
        assert_eq!(cfg.port, Some(9090));
        assert_eq!(cfg.ctx_size, Some(8192));
        assert_eq!(cfg.peak_bw_gbs, Some(200.0));
        assert_eq!(cfg.backend, None);
    }

    #[test]
    fn cli_model_overrides_config_model() {
        let cfg = RuntimeConfig {
            model_path: Some("/from/config.gguf".to_string()),
            ..Default::default()
        };
        let resolved = cfg
            .resolve_model_path(Some("/from/cli.gguf"))
            .expect("should resolve");
        assert_eq!(resolved, PathBuf::from("/from/cli.gguf"));
    }

    #[test]
    fn missing_explicit_config_returns_error() {
        let err = RuntimeConfig::load(Some(Path::new("/nonexistent/inkling-config-12345.json")))
            .expect_err("explicit missing config must fail");
        assert_eq!(err.kind(), io::ErrorKind::NotFound);
    }
}

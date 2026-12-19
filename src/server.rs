//! Local OpenAI-compatible HTTP server (`--serve`) for Inkling-2-Mini on Metal.
//!
//! Endpoints:
//! - `GET  /health`
//! - `GET  /v1/models`
//! - `POST /v1/chat/completions` (supports both `"stream": true` SSE and `"stream": false` JSON)
//!
//! Uses `std::net::TcpListener` with zero async runtime overhead and serializes GPU inference
//! cleanly over a single resident `MetalModel` + `MetalState` (so the ~7.3 s first-commit
//! Metal page-wiring cost is paid once, and exact token-prefix matches reuse the KV cache).

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::chat::{ChatMessage, ChatTemplate, StopCriteria};
use crate::gguf::GgufFile;
use crate::metal::{AnyMetalModel, AnyMetalState};
use crate::mmap::MmapFile;
use crate::model::ModelConfig;
use crate::sampler::Sampler;
use crate::tokenizer::Tokenizer;

pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub max_ctx: usize,
    pub default_max_tokens: usize,
    pub default_effort: Option<f32>,
    pub default_temp: f32,
    pub default_top_k: usize,
    pub default_top_p: f32,
    pub default_min_p: f32,
    pub default_rep_penalty: f32,
    pub default_seed: u64,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ApiMessage>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stop: Option<StopParam>,
    #[serde(default)]
    reasoning_effort: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct ApiMessage {
    role: String,
    content: ApiContent,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ApiContent {
    Text(String),
    Parts(Vec<ApiContentPart>),
    Null,
}

#[derive(Debug, Deserialize)]
struct ApiContentPart {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    text: Option<String>,
}

impl ApiContent {
    fn into_text(self) -> String {
        match self {
            ApiContent::Text(s) => s,
            ApiContent::Parts(parts) => parts
                .into_iter()
                .filter(|p| p.kind == "text")
                .filter_map(|p| p.text)
                .collect::<Vec<_>>()
                .join(""),
            ApiContent::Null => String::new(),
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum StopParam {
    Single(String),
    Many(Vec<String>),
}

impl StopParam {
    fn into_vec(self) -> Vec<String> {
        match self {
            StopParam::Single(s) => vec![s],
            StopParam::Many(v) => v,
        }
    }
}

#[derive(Debug, Serialize)]
struct Usage {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ApiSection {
    Idle,
    Thinking,
    Answer,
}

struct TagRouter {
    section: ApiSection,
}

enum RoutedPiece<'a> {
    Skip,
    Reasoning(&'a str),
    Content(&'a str),
}

impl TagRouter {
    fn new() -> Self {
        Self {
            section: ApiSection::Idle,
        }
    }

    fn route<'a>(&mut self, piece: &'a str) -> RoutedPiece<'a> {
        match piece {
            "<|message_model|>" | "<|content_model_end_sampling|>" => RoutedPiece::Skip,
            "<|content_thinking|>" | "<think>" => {
                self.section = ApiSection::Thinking;
                RoutedPiece::Skip
            }
            "<|content_text|>" | "</think>" => {
                self.section = ApiSection::Answer;
                RoutedPiece::Skip
            }
            "<|end_message|>" => {
                self.section = ApiSection::Idle;
                RoutedPiece::Skip
            }
            other => match self.section {
                ApiSection::Thinking => RoutedPiece::Reasoning(other),
                ApiSection::Answer | ApiSection::Idle => RoutedPiece::Content(other),
            },
        }
    }
}

struct HttpRequest {
    method: String,
    path: String,
    body: Vec<u8>,
}

fn read_http_request(stream: &mut TcpStream) -> io::Result<Option<HttpRequest>> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    let n = reader.read_line(&mut request_line)?;
    if n == 0 {
        return Ok(None);
    }

    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let raw_path = parts.next().unwrap_or("/");
    let path = raw_path.split('?').next().unwrap_or("/").to_string();

    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body)?;
    }

    Ok(Some(HttpRequest { method, path, body }))
}

fn write_json_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    body: &str,
) -> io::Result<()> {
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

fn write_cors_preflight(stream: &mut TcpStream) -> io::Result<()> {
    let header = "HTTP/1.1 204 No Content\r\n\
                  Access-Control-Allow-Origin: *\r\n\
                  Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
                  Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
                  Content-Length: 0\r\n\
                  Connection: close\r\n\r\n";
    stream.write_all(header.as_bytes())?;
    stream.flush()
}

fn write_sse_headers(stream: &mut TcpStream) -> io::Result<()> {
    let header = "HTTP/1.1 200 OK\r\n\
                  Content-Type: text/event-stream; charset=utf-8\r\n\
                  Cache-Control: no-cache\r\n\
                  Access-Control-Allow-Origin: *\r\n\
                  Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
                  Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
                  Connection: close\r\n\r\n";
    stream.write_all(header.as_bytes())?;
    stream.flush()
}

fn write_sse_event(stream: &mut TcpStream, data: &str) -> io::Result<()> {
    write!(stream, "data: {data}\n\n")?;
    stream.flush()
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn run_metal_server(
    srv_cfg: &ServerConfig,
    cfg: &ModelConfig,
    gguf: &GgufFile,
    mmap: &MmapFile,
    tok: &Tokenizer,
) {
    let t0 = Instant::now();
    let model = AnyMetalModel::load(cfg.clone(), gguf, mmap).expect("Metal model load failed");
    let mut state = model
        .new_state_with_max_ctx(srv_cfg.max_ctx)
        .expect("MetalState alloc failed");
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let tmpl = ChatTemplate::from_gguf(gguf).ok();
    let addr = format!("{}:{}", srv_cfg.host, srv_cfg.port);
    let listener = TcpListener::bind(&addr).unwrap_or_else(|e| {
        eprintln!("Failed to bind {addr}: {e}");
        std::process::exit(1);
    });

    eprintln!(
        "Loaded {} ({}) on Metal ({}) in {:.2} ms | max_ctx={}",
        cfg.name(),
        cfg.arch(),
        model.dev().name(),
        load_ms,
        state.max_ctx(),
    );
    eprintln!("Listening on http://{addr}");
    eprintln!("  GET  http://{addr}/v1/models");
    eprintln!("  POST http://{addr}/v1/chat/completions");

    let mut req_counter = 0u64;
    let mut cached_tokens: Vec<u32> = Vec::new();

    for incoming in listener.incoming() {
        let mut stream = match incoming {
            Ok(s) => s,
            Err(e) => {
                eprintln!("[http] accept error: {e}");
                continue;
            }
        };
        let _ = stream.set_nodelay(true);

        let req = match read_http_request(&mut stream) {
            Ok(Some(r)) => r,
            Ok(None) => continue,
            Err(e) => {
                eprintln!("[http] read error: {e}");
                continue;
            }
        };

        if req.method == "OPTIONS" {
            let _ = write_cors_preflight(&mut stream);
            continue;
        }

        match (req.method.as_str(), req.path.as_str()) {
            ("GET", "/health") => {
                let body = json!({ "status": "ok", "model": cfg.name(), "arch": cfg.arch() }).to_string();
                let _ = write_json_response(&mut stream, 200, "OK", &body);
            }
            ("GET", "/v1/models") => {
                let body = json!({
                    "object": "list",
                    "data": [{
                        "id": cfg.name(),
                        "object": "model",
                        "created": unix_timestamp(),
                        "owned_by": "silicon-infer"
                    }]
                })
                .to_string();
                let _ = write_json_response(&mut stream, 200, "OK", &body);
            }
            ("POST", "/v1/chat/completions") => {
                req_counter += 1;
                handle_chat_completions(
                    req_counter,
                    &req.body,
                    &mut stream,
                    srv_cfg,
                    cfg,
                    &model,
                    &mut state,
                    &mut cached_tokens,
                    tok,
                    tmpl.as_ref(),
                );
            }
            _ => {
                let body = json!({
                    "error": {
                        "message": format!("Unknown endpoint: {} {}", req.method, req.path),
                        "type": "invalid_request_error"
                    }
                })
                .to_string();
                let _ = write_json_response(&mut stream, 404, "Not Found", &body);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_chat_completions(
    req_id: u64,
    body: &[u8],
    stream: &mut TcpStream,
    srv_cfg: &ServerConfig,
    cfg: &ModelConfig,
    model: &AnyMetalModel,
    state: &mut AnyMetalState,
    cached_tokens: &mut Vec<u32>,
    tok: &Tokenizer,
    tmpl: Option<&ChatTemplate>,
) {
    let parsed: ChatCompletionRequest = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(e) => {
            let err = json!({
                "error": {
                    "message": format!("Invalid JSON body: {e}"),
                    "type": "invalid_request_error"
                }
            })
            .to_string();
            let _ = write_json_response(stream, 400, "Bad Request", &err);
            return;
        }
    };

    if parsed.messages.is_empty() {
        let err = json!({
            "error": {
                "message": "`messages` must be a non-empty array",
                "type": "invalid_request_error"
            }
        })
        .to_string();
        let _ = write_json_response(stream, 400, "Bad Request", &err);
        return;
    }

    let chat_msgs: Vec<ChatMessage> = parsed
        .messages
        .into_iter()
        .map(|m| ChatMessage::new(m.role, m.content.into_text()))
        .collect();
    let effort = parsed.reasoning_effort.or(srv_cfg.default_effort);
    let rendered = match tmpl {
        Some(t) => match t.render(&chat_msgs, effort) {
            Ok(s) => s,
            Err(e) => {
                let err = json!({
                    "error": {
                        "message": format!("Chat template render failed: {e}"),
                        "type": "invalid_request_error"
                    }
                })
                .to_string();
                let _ = write_json_response(stream, 400, "Bad Request", &err);
                return;
            }
        },
        None => {
            let mut s = String::new();
            for m in &chat_msgs {
                s.push_str(&format!("{}: {}\n", m.role, m.content));
            }
            s.push_str("assistant: ");
            s
        }
    };

    let prompt_ids = tok.encode_prompt(&rendered, !cfg.is_inkling());
    if prompt_ids.is_empty() || prompt_ids.len() + 2 >= state.max_ctx() {
        let err = json!({
            "error": {
                "message": format!(
                    "Prompt length {} exceeds max_ctx ({})",
                    prompt_ids.len(),
                    state.max_ctx()
                ),
                "type": "invalid_request_error"
            }
        })
        .to_string();
        let _ = write_json_response(stream, 400, "Bad Request", &err);
        return;
    }

    let max_tokens = parsed
        .max_completion_tokens
        .or(parsed.max_tokens)
        .unwrap_or(srv_cfg.default_max_tokens)
        .min(state.max_ctx().saturating_sub(prompt_ids.len() + 1));

    let temp = parsed.temperature.unwrap_or(srv_cfg.default_temp);
    let rep_penalty = parsed
        .repetition_penalty
        .unwrap_or(srv_cfg.default_rep_penalty);
    let mut sampler = if temp <= 0.0 {
        let mut s = Sampler::greedy();
        s.rep_penalty = rep_penalty;
        s
    } else {
        Sampler::new(
            temp,
            parsed.top_k.unwrap_or(srv_cfg.default_top_k),
            parsed.top_p.unwrap_or(srv_cfg.default_top_p),
            parsed.min_p.unwrap_or(srv_cfg.default_min_p),
            rep_penalty,
            parsed.seed.unwrap_or(srv_cfg.default_seed),
        )
    };

    let stop_strings = parsed.stop.map(StopParam::into_vec).unwrap_or_default();
    let stop = StopCriteria::default_for_tokenizer(tok, stop_strings);
    let do_stream = parsed.stream.unwrap_or(false);
    let model_name = parsed.model.unwrap_or_else(|| cfg.name().to_string());
    let completion_id = format!("chatcmpl-si-{req_id}");
    let created = unix_timestamp();

    // Exact KV prefix reuse when the incoming prompt extends `cached_tokens`.
    let prefill_slice: &[u32] = if !cached_tokens.is_empty()
        && cached_tokens.len() < prompt_ids.len()
        && prompt_ids.starts_with(cached_tokens.as_slice())
        && state.pos() == cached_tokens.len()
    {
        &prompt_ids[cached_tokens.len()..]
    } else {
        state.reset();
        cached_tokens.clear();
        &prompt_ids
    };

    let tp0 = Instant::now();
    let (mut last_logits, prefill_stats) = model.prefill(prefill_slice, state);
    let prefill_wall_ms = tp0.elapsed().as_secs_f64() * 1000.0;
    cached_tokens.extend_from_slice(prefill_slice);

    if do_stream {
        if write_sse_headers(stream).is_err() {
            return;
        }
        let role_chunk = json!({
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{
                "index": 0,
                "delta": { "role": "assistant" },
                "finish_reason": serde_json::Value::Null
            }]
        })
        .to_string();
        if write_sse_event(stream, &role_chunk).is_err() {
            return;
        }
    }

    let mut history = prompt_ids.clone();
    let mut generated_raw = String::new();
    let mut reasoning_acc = String::new();
    let mut content_acc = String::new();
    let mut router = TagRouter::new();
    let mut completion_tokens = 0usize;
    let mut decode_fwds = 0usize;
    let mut finish_reason = "length";
    let mut client_disconnected = false;

    let td0 = Instant::now();
    for step in 0..max_tokens {
        let next_id = sampler.sample(&last_logits, &history);
        if stop.is_stop_token(next_id) {
            finish_reason = "stop";
            break;
        }
        let piece = tok.decode(&[next_id]);
        generated_raw.push_str(&piece);
        completion_tokens += 1;
        history.push(next_id);

        match router.route(&piece) {
            RoutedPiece::Skip => {}
            RoutedPiece::Reasoning(s) => {
                if do_stream {
                    let chunk = json!({
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{
                            "index": 0,
                            "delta": { "reasoning_content": s },
                            "finish_reason": serde_json::Value::Null
                        }]
                    })
                    .to_string();
                    if write_sse_event(stream, &chunk).is_err() {
                        client_disconnected = true;
                        break;
                    }
                } else {
                    reasoning_acc.push_str(s);
                }
            }
            RoutedPiece::Content(s) => {
                if do_stream {
                    let chunk = json!({
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{
                            "index": 0,
                            "delta": { "content": s },
                            "finish_reason": serde_json::Value::Null
                        }]
                    })
                    .to_string();
                    if write_sse_event(stream, &chunk).is_err() {
                        client_disconnected = true;
                        break;
                    }
                } else {
                    content_acc.push_str(s);
                }
            }
        }

        if stop.matches_stop_string(&generated_raw) {
            finish_reason = "stop";
            break;
        }

        if step + 1 < max_tokens {
            if state.pos() + 1 >= state.max_ctx() {
                finish_reason = "length";
                break;
            }
            let (logits, _) = model.forward_token(next_id, state, true);
            last_logits = logits;
            cached_tokens.push(next_id);
            decode_fwds += 1;
        }
    }
    let decode_ms = td0.elapsed().as_secs_f64() * 1000.0;

    let usage = Usage {
        prompt_tokens: prompt_ids.len(),
        completion_tokens,
        total_tokens: prompt_ids.len() + completion_tokens,
    };

    if do_stream {
        if !client_disconnected {
            let done_chunk = json!({
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "delta": {},
                    "finish_reason": finish_reason
                }],
                "usage": usage
            })
            .to_string();
            let _ = write_sse_event(stream, &done_chunk);
            let _ = write_sse_event(stream, "[DONE]");
        }
    } else {
        let mut msg = json!({
            "role": "assistant",
            "content": content_acc
        });
        if !reasoning_acc.is_empty() {
            msg["reasoning_content"] = json!(reasoning_acc);
        }
        let resp = json!({
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": model_name,
            "choices": [{
                "index": 0,
                "message": msg,
                "finish_reason": finish_reason
            }],
            "usage": usage
        })
        .to_string();
        let _ = write_json_response(stream, 200, "OK", &resp);
    }

    let prefill_gpu_tok_s = if prefill_stats.gpu_ms > 0.0 {
        prefill_slice.len() as f64 / (prefill_stats.gpu_ms / 1000.0)
    } else {
        0.0
    };
    let decode_tok_s = if decode_ms > 0.0 && decode_fwds > 0 {
        decode_fwds as f64 / (decode_ms / 1000.0)
    } else {
        0.0
    };
    eprintln!(
        "[http] POST /v1/chat/completions | stream={} | prompt={} tok ({} new, {:.1} ms gpu / {:.1} tok/s, {:.1} ms wall) | gen={} tok ({:.2} tok/s) | finish={}{}",
        do_stream,
        prompt_ids.len(),
        prefill_slice.len(),
        prefill_stats.gpu_ms,
        prefill_gpu_tok_s,
        prefill_wall_ms,
        completion_tokens,
        decode_tok_s,
        finish_reason,
        if client_disconnected { " [disconnected]" } else { "" },
    );
}

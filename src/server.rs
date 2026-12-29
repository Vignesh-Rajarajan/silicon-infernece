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
use std::ops::ControlFlow;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::chat::{
    ends_in_open_think, ChatMessage, ChatTemplate, ReasoningEffort, StopCriteria,
};
use crate::generation::FinishReason;
use crate::gguf::GgufFile;
use crate::json_grammar::{Constraint, Grammar};
use crate::metal::{AnyMetalModel, DraftFiles, Session, SpecOptions};
use crate::mmap::MmapFile;
use crate::model::ModelConfig;
use crate::sampler::Sampler;
use crate::speculative::SpecStats;
use crate::stream::{ChannelParser, StreamEvent};
use crate::tokenizer::Tokenizer;
use crate::tool_call::{Part, ToolCall, ToolCallParser};

pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub max_ctx: usize,
    pub default_max_tokens: usize,
    pub default_effort: Option<ReasoningEffort>,
    /// `--no-think`; a request's `chat_template_kwargs.enable_thinking` overrides it.
    pub enable_thinking: Option<bool>,
    pub default_temp: f32,
    pub default_top_k: usize,
    pub default_top_p: f32,
    pub default_min_p: f32,
    pub default_rep_penalty: f32,
    pub default_seed: u64,
    pub spec: SpecOptions,
    /// Conversations kept cached at once, each with its own KV cache.
    pub cache_slots: usize,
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
    frequency_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stop: Option<StopParam>,
    #[serde(default)]
    reasoning_effort: Option<ReasoningEffort>,
    #[serde(default)]
    chat_template_kwargs: Option<TemplateKwargs>,
    #[serde(default)]
    tools: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    tool_choice: Option<serde_json::Value>,
    #[serde(default)]
    response_format: Option<ResponseFormat>,
}

#[derive(Debug, Deserialize)]
struct ResponseFormat {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    json_schema: Option<JsonSchema>,
}

#[derive(Debug, Deserialize)]
struct JsonSchema {
    schema: serde_json::Value,
}

/// The grammar a `response_format` asks for; `None` for plain text.
fn grammar_for(format: Option<&ResponseFormat>) -> Result<Option<Grammar>, String> {
    let Some(format) = format else { return Ok(None) };
    match format.kind.as_str() {
        "text" => Ok(None),
        "json_object" => Ok(Some(Grammar::any_object())),
        "json_schema" => {
            let wrapper = format.json_schema.as_ref().ok_or("`response_format.json_schema.schema` is missing")?;
            Grammar::from_schema(&wrapper.schema).map(Some)
        }
        other => Err(format!("unsupported `response_format` type `{other}`")),
    }
}

impl ChatCompletionRequest {
    fn enable_thinking(&self) -> Option<bool> {
        self.chat_template_kwargs.as_ref().and_then(|k| k.enable_thinking)
    }
}

#[derive(Debug, Deserialize)]
struct TemplateKwargs {
    #[serde(default)]
    enable_thinking: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct ApiMessage {
    role: String,
    #[serde(default)]
    content: ApiContent,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    tool_call_id: Option<String>,
    #[serde(default)]
    name: Option<String>,
}

impl ApiMessage {
    fn into_chat(self) -> Result<ChatMessage, String> {
        let mut m = ChatMessage::new(self.role, self.content.into_text()).with_reasoning(self.reasoning_content);
        m.tool_calls = self.tool_calls.map(parse_arguments).transpose()?;
        m.tool_call_id = self.tool_call_id;
        m.name = self.name;
        Ok(m)
    }
}

/// OpenAI sends a past call's arguments as a JSON string; the templates want the object.
fn parse_arguments(mut calls: Vec<serde_json::Value>) -> Result<serde_json::Value, String> {
    for call in &mut calls {
        let slot = match call.get_mut("function") {
            Some(function) => function.get_mut("arguments"),
            None => call.get_mut("arguments"),
        };
        let Some(arguments) = slot else { continue };
        if let Some(text) = arguments.as_str() {
            let text = if text.trim().is_empty() { "{}" } else { text };
            *arguments = serde_json::from_str::<serde_json::Value>(text)
                .ok()
                .filter(serde_json::Value::is_object)
                .ok_or_else(|| "tool call `arguments` must be a JSON object".to_string())?;
        }
    }
    Ok(calls.into())
}

#[derive(Debug, Default, Deserialize)]
#[serde(untagged)]
enum ApiContent {
    Text(String),
    Parts(Vec<ApiContentPart>),
    #[default]
    Null,
}

#[derive(Debug, Deserialize)]
struct ApiContentPart {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    image_url: Option<ImageUrlParam>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum ImageUrlParam {
    Text(String),
    Obj { url: String },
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

struct HttpRequest {
    method: String,
    path: String,
    body: Vec<u8>,
}

enum ReadOutcome {
    Request(HttpRequest),
    /// The peer closed without sending anything.
    Closed,
    /// Already answered with an error.
    Rejected,
}

/// The server handles one connection at a time, so a silent peer must not hold it.
const IO_TIMEOUT: Duration = Duration::from_secs(10);

fn set_io_timeouts(stream: &TcpStream) {
    let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(IO_TIMEOUT));
}

/// Fits a ~48 MB image after base64 expansion.
const MAX_BODY_BYTES: usize = 64 << 20;

fn api_error(message: &str, kind: &str) -> String {
    json!({ "error": { "message": message, "type": kind } }).to_string()
}

fn read_http_request(stream: &mut TcpStream) -> io::Result<ReadOutcome> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    let n = reader.read_line(&mut request_line)?;
    if n == 0 {
        return Ok(ReadOutcome::Closed);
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

    if content_length > MAX_BODY_BYTES {
        let err = api_error(&format!("request body exceeds {MAX_BODY_BYTES} bytes"), "invalid_request_error");
        write_json_response(stream, 413, "Payload Too Large", &err)?;
        return Ok(ReadOutcome::Rejected);
    }
    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body)?;
    }

    Ok(ReadOutcome::Request(HttpRequest { method, path, body }))
}

fn write_json_response<W: Write + ?Sized>(
    stream: &mut W,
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

fn write_sse_headers<W: Write + ?Sized>(stream: &mut W) -> io::Result<()> {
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

fn write_sse_event<W: Write + ?Sized>(stream: &mut W, data: &str) -> io::Result<()> {
    write!(stream, "data: {data}\n\n")?;
    stream.flush()
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Nothing written, so the status is still ours to choose.
    Waiting,
    /// SSE headers and the role chunk are out.
    Streaming,
    Done,
    /// A write failed; nothing more is attempted.
    Disconnected,
}

/// One chat completion response, streamed as SSE or collected into a JSON body.
struct Reply<'a> {
    out: &'a mut dyn Write,
    stream: bool,
    phase: Phase,
    id: String,
    model: String,
    created: u64,
    reasoning: String,
    content: String,
    tool_calls: Vec<serde_json::Value>,
}

impl<'a> Reply<'a> {
    fn new(out: &'a mut dyn Write, stream: bool, id: String, model: String, created: u64) -> Self {
        Self {
            out,
            stream,
            phase: Phase::Waiting,
            id,
            model,
            created,
            reasoning: String::new(),
            content: String::new(),
            tool_calls: Vec::new(),
        }
    }

    fn is_open(&self) -> bool {
        matches!(self.phase, Phase::Waiting | Phase::Streaming)
    }

    fn chunk(&self, delta: serde_json::Value, finish: Option<&str>) -> serde_json::Value {
        json!({
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [{ "index": 0, "delta": delta, "finish_reason": finish }]
        })
    }

    fn send(&mut self, data: &str) {
        if write_sse_event(self.out, data).is_err() {
            self.phase = Phase::Disconnected;
        }
    }

    /// Opens the stream; a JSON reply has nothing to send yet.
    fn start(&mut self) {
        if !self.stream || self.phase != Phase::Waiting {
            return;
        }
        if write_sse_headers(self.out).is_err() {
            self.phase = Phase::Disconnected;
            return;
        }
        self.phase = Phase::Streaming;
        let role = self.chunk(json!({ "role": "assistant" }), None).to_string();
        self.send(&role);
    }

    fn event(&mut self, event: StreamEvent) {
        let (key, text) = match event {
            StreamEvent::Reasoning(s) => ("reasoning_content", s),
            StreamEvent::Answer(s) => ("content", s),
            _ => return,
        };
        if !self.is_open() {
            return;
        }
        if !self.stream {
            if key == "content" {
                self.content.push_str(text);
            } else {
                self.reasoning.push_str(text);
            }
            return;
        }
        self.start();
        if self.phase == Phase::Streaming {
            let chunk = self.chunk(json!({ key: text }), None).to_string();
            self.send(&chunk);
        }
    }

    fn tool_call(&mut self, call: ToolCall) {
        if !self.is_open() {
            return;
        }
        let index = self.tool_calls.len();
        let mut entry = json!({
            "id": format!("call_{}_{index}", self.id),
            "type": "function",
            "function": { "name": call.name, "arguments": call.arguments }
        });
        self.tool_calls.push(entry.clone());
        if !self.stream {
            return;
        }
        self.start();
        if self.phase == Phase::Streaming {
            entry["index"] = json!(index);
            let chunk = self.chunk(json!({ "tool_calls": [entry] }), None).to_string();
            self.send(&chunk);
        }
    }

    fn part(&mut self, part: Part) {
        match part {
            Part::Reasoning(s) => self.event(StreamEvent::Reasoning(&s)),
            Part::Answer(s) => self.event(StreamEvent::Answer(&s)),
            Part::Call(call) => self.tool_call(call),
        }
    }

    fn finish(&mut self, finish: FinishReason, usage: Usage) {
        self.start();
        if !self.is_open() {
            return;
        }
        // A reply cut off by the length limit says so, even if it made a call first.
        let reason = match finish.api_str() {
            "stop" if !self.tool_calls.is_empty() => "tool_calls",
            reason => reason,
        };
        if self.stream {
            let mut last = self.chunk(json!({}), Some(reason));
            last["usage"] = json!(usage);
            self.send(&last.to_string());
            if self.phase == Phase::Streaming {
                self.send("[DONE]");
            }
        } else {
            let mut msg = json!({ "role": "assistant", "content": self.content });
            if !self.reasoning.is_empty() {
                msg["reasoning_content"] = json!(self.reasoning);
            }
            if !self.tool_calls.is_empty() {
                if self.content.trim().is_empty() {
                    msg["content"] = serde_json::Value::Null;
                }
                msg["tool_calls"] = json!(self.tool_calls);
            }
            let body = json!({
                "id": self.id,
                "object": "chat.completion",
                "created": self.created,
                "model": self.model,
                "choices": [{ "index": 0, "message": msg, "finish_reason": reason }],
                "usage": usage
            })
            .to_string();
            if write_json_response(self.out, 200, "OK", &body).is_err() {
                self.phase = Phase::Disconnected;
            }
        }
        if self.phase != Phase::Disconnected {
            self.phase = Phase::Done;
        }
    }

    /// An error response while the status is unsent, an in-band error event afterwards.
    fn fail(&mut self, status: u16, kind: &str, message: &str) {
        let body = api_error(message, kind);
        let sent = match self.phase {
            Phase::Waiting => {
                let reason = if status == 400 { "Bad Request" } else { "Internal Server Error" };
                write_json_response(self.out, status, reason, &body)
            }
            Phase::Streaming => write_sse_event(self.out, &body),
            Phase::Done | Phase::Disconnected => return,
        };
        self.phase = if sent.is_ok() { Phase::Done } else { Phase::Disconnected };
    }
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
    let fail = |what: &str, e: io::Error| -> ! {
        eprintln!("error: {what}: {e}");
        std::process::exit(1);
    };
    let draft_path = srv_cfg.spec.draft_model.as_deref();
    let draft_files = draft_path.map(|p| DraftFiles::open(p, gguf).unwrap_or_else(|e| fail("draft", e)));
    let draft = draft_files.as_ref().map(|f| f.load().unwrap_or_else(|e| fail("draft", e)));
    let mut slots: Vec<Slot> = (0..srv_cfg.cache_slots)
        .map(|_| {
            let session = Session::new(&model, draft.as_ref(), &srv_cfg.spec, srv_cfg.max_ctx)
                .unwrap_or_else(|e| fail("session", e));
            Slot { session, last_used: 0 }
        })
        .collect();
    // The weights are shared, so one pass makes them resident for every slot.
    slots[0].session.warm_up();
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
        slots[0].session.max_ctx(),
    );
    if slots.len() > 1 {
        eprintln!("Caching up to {} conversations", slots.len());
    }
    if let Some(path) = draft_path {
        eprintln!("Speculative decoding with draft {}", path.display());
    }
    eprintln!("Listening on http://{addr}");
    eprintln!("  GET  http://{addr}/v1/models");
    eprintln!("  POST http://{addr}/v1/chat/completions");

    let mut req_counter = 0u64;
    // Built by the first request that needs it.
    let token_bytes = OnceLock::new();

    for incoming in listener.incoming() {
        let mut stream = match incoming {
            Ok(s) => s,
            Err(e) => {
                eprintln!("[http] accept error: {e}");
                continue;
            }
        };
        let _ = stream.set_nodelay(true);
        set_io_timeouts(&stream);

        let req = match read_http_request(&mut stream) {
            Ok(ReadOutcome::Request(r)) => r,
            Ok(ReadOutcome::Closed | ReadOutcome::Rejected) => continue,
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
                    &mut slots,
                    &token_bytes,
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
    slots: &mut [Slot],
    token_bytes: &OnceLock<Arc<Vec<Vec<u8>>>>,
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

    let frequency_penalty = parsed.frequency_penalty.unwrap_or(0.0);
    let presence_penalty = parsed.presence_penalty.unwrap_or(0.0);
    if ![frequency_penalty, presence_penalty].iter().all(|p| (-2.0..=2.0).contains(p)) {
        let err = api_error(
            "`frequency_penalty` and `presence_penalty` must be between -2 and 2",
            "invalid_request_error",
        );
        let _ = write_json_response(stream, 400, "Bad Request", &err);
        return;
    }

    let thinking = parsed.enable_thinking().or(srv_cfg.enable_thinking);
    let refuse = |stream: &mut TcpStream, message: &str| {
        let _ = write_json_response(stream, 400, "Bad Request", &api_error(message, "invalid_request_error"));
    };
    let declared = match parsed.tool_choice.as_ref().map(|c| c.as_str()) {
        None | Some(Some("auto")) => parsed.tools.filter(|t| !t.is_empty()),
        Some(Some("none")) => None,
        _ => return refuse(stream, "`tool_choice` supports only \"auto\" and \"none\""),
    };
    if declared.is_some() && !tmpl.is_some_and(ChatTemplate::supports_tools) {
        return refuse(stream, "this model's chat template does not support tools");
    }
    let tools = declared.map(serde_json::Value::from);
    let grammar = match grammar_for(parsed.response_format.as_ref()) {
        Ok(Some(_)) if tools.is_some() => return refuse(stream, "`response_format` cannot be combined with `tools`"),
        Ok(grammar) => grammar,
        Err(e) => return refuse(stream, &e),
    };
    let chat_msgs: Vec<ChatMessage> = match parsed.messages.into_iter().map(ApiMessage::into_chat).collect() {
        Ok(msgs) => msgs,
        Err(e) => return refuse(stream, &e),
    };
    let effort = parsed.reasoning_effort.as_ref().or(srv_cfg.default_effort.as_ref());
    let rendered = match tmpl {
        Some(t) => match t.render_tools(&chat_msgs, effort, thinking, tools.as_ref()) {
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
    let max_ctx = slots[0].session.max_ctx();
    if prompt_ids.is_empty() || prompt_ids.len() + 2 >= max_ctx {
        let err = json!({
            "error": {
                "message": format!(
                    "Prompt length {} exceeds max_ctx ({})",
                    prompt_ids.len(),
                    max_ctx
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
        .min(max_ctx.saturating_sub(prompt_ids.len() + 1));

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

    sampler.frequency_penalty = frequency_penalty;
    sampler.presence_penalty = presence_penalty;
    sampler.penalty_from = prompt_ids.len();

    let stop_strings = parsed.stop.map(StopParam::into_vec).unwrap_or_default();
    let stop = StopCriteria::default_for_tokenizer(tok, stop_strings);
    if let Some(grammar) = grammar {
        // The document follows the thinking; Inkling also wraps it in a tagged message.
        let (start_after, end) = if cfg.is_inkling() {
            (tok.token_id("<|content_text|>"), tok.token_id("<|end_message|>"))
        } else {
            (ends_in_open_think(&rendered).then(|| tok.token_id("</think>")).flatten(), None)
        };
        let enders = end.into_iter().chain(stop.stop_token_ids.iter().copied()).collect();
        let bytes = Arc::clone(token_bytes.get_or_init(|| Arc::new(tok.text_token_bytes())));
        sampler.constraint = Some(Constraint::new(grammar, bytes, enders, start_after));
    }
    let do_stream = parsed.stream.unwrap_or(false);
    let model_name = parsed.model.unwrap_or_else(|| cfg.name().to_string());
    let completion_id = format!("chatcmpl-si-{req_id}");
    let created = unix_timestamp();

    // Exact KV prefix reuse, from whichever cached conversation shares the most.
    let candidates: Vec<SlotChoice> = slots
        .iter()
        .map(|s| SlotChoice {
            reused: s.session.plan(&prompt_ids).reused(),
            empty: s.session.pos() == 0,
            last_used: s.last_used,
        })
        .collect();
    let slot = choose_slot(&candidates);
    slots[slot].last_used = req_id;
    let slot_note = if slots.len() > 1 { format!(" | slot={slot}") } else { String::new() };
    let session = &mut slots[slot].session;
    let plan = session.plan(&prompt_ids);
    session.apply(plan);
    let prefill_slice = &prompt_ids[plan.reused()..];

    let tp0 = Instant::now();
    let (last_logits, prefill_stats) = session.prefill(prefill_slice);
    let prefill_wall_ms = tp0.elapsed().as_secs_f64() * 1000.0;

    let mut reply = Reply::new(stream, do_stream, completion_id, model_name, created);
    reply.start();
    if !reply.is_open() {
        return;
    }

    let mut history = prompt_ids.clone();
    let mut parser = if ends_in_open_think(&rendered) {
        ChannelParser::in_open_think()
    } else {
        ChannelParser::new()
    };

    let mut calls = tools.map(ToolCallParser::new);

    let td0 = Instant::now();
    let (run, spec_stats) = session.generate(
        &mut sampler,
        &stop,
        max_tokens,
        last_logits,
        &mut history,
        |ids| tok.decode(ids),
        |_, piece| {
            let event = parser.push(piece);
            match calls.as_mut() {
                Some(calls) => calls.push(piece, event).into_iter().for_each(|p| reply.part(p)),
                None => reply.event(event),
            }
            if reply.is_open() {
                ControlFlow::Continue(())
            } else {
                ControlFlow::Break(())
            }
        },
    );
    let decode_ms = td0.elapsed().as_secs_f64() * 1000.0;
    let completion_tokens = run.ids.len();
    let decode_fwds = run.forwards;
    if let Some(calls) = calls.as_mut() {
        calls.finish().into_iter().for_each(|p| reply.part(p));
    }

    reply.finish(
        run.finish,
        Usage {
            prompt_tokens: prompt_ids.len(),
            completion_tokens,
            total_tokens: prompt_ids.len() + completion_tokens,
        },
    );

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
        "[http] POST /v1/chat/completions | stream={} | prompt={} tok ({} new, {:.1} ms gpu / {:.1} tok/s, {:.1} ms wall) | gen={} tok ({:.2} tok/s){} | finish={}{}{slot_note}",
        do_stream,
        prompt_ids.len(),
        prefill_slice.len(),
        prefill_stats.gpu_ms,
        prefill_gpu_tok_s,
        prefill_wall_ms,
        completion_tokens,
        decode_tok_s,
        spec_stats.as_ref().map(SpecStats::summary).unwrap_or_default(),
        run.finish.as_str(),
        if run.finish == FinishReason::Cancelled { " [disconnected]" } else { "" },
    );
}

/// One cached conversation.
struct Slot<'m, 'a> {
    session: Session<'m, 'a>,
    /// Request number of its latest use; 0 if never used.
    last_used: u64,
}

/// What a slot offers the incoming prompt.
struct SlotChoice {
    reused: usize,
    empty: bool,
    last_used: u64,
}

/// The slot that reuses most of the prompt; if none reuses anything, an empty one, else the
/// least recently used.
fn choose_slot(slots: &[SlotChoice]) -> usize {
    (0..slots.len())
        .max_by_key(|&i| {
            let s = &slots[i];
            (s.reused, s.empty, std::cmp::Reverse(s.last_used))
        })
        .expect("at least one slot")
}

/// OpenAI-compatible server for a resident Gemma 4 `.litertlm` Core AI engine.
#[allow(clippy::too_many_arguments)]
pub fn run_litertlm_server(
    engine: &mut crate::litertlm::gemma4::Gemma4Engine,
    host: &str,
    port: u16,
    default_max_tokens: usize,
    greedy: bool,
    temp: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    rep_penalty: f32,
    seed: u64,
) -> io::Result<()> {
    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr)?;
    eprintln!("Gemma 4 Core AI server listening on http://{addr}");
    eprintln!("  POST http://{addr}/v1/chat/completions");
    for incoming in listener.incoming() {
        let mut stream = match incoming {
            Ok(s) => s,
            Err(_) => continue,
        };
        set_io_timeouts(&stream);
        let req = match read_http_request(&mut stream) {
            Ok(ReadOutcome::Request(r)) => r,
            _ => continue,
        };
        if req.method == "OPTIONS" {
            let _ = write_cors_preflight(&mut stream);
            continue;
        }
        match (req.method.as_str(), req.path.as_str()) {
            ("GET", "/health") => {
                let body = json!({ "status": "ok", "model": "gemma-4-E2B-skyfall", "arch": "litertlm" }).to_string();
                let _ = write_json_response(&mut stream, 200, "OK", &body);
            }
            ("GET", "/v1/models") => {
                let body = json!({
                    "object": "list",
                    "data": [{ "id": "gemma-4-E2B-skyfall", "object": "model", "owned_by": "silicon-infer" }]
                })
                .to_string();
                let _ = write_json_response(&mut stream, 200, "OK", &body);
            }
            ("POST", "/v1/chat/completions") => {
                if let Err(e) = handle_litertlm_chat(
                    engine,
                    &req.body,
                    &mut stream,
                    default_max_tokens,
                    greedy,
                    temp,
                    top_k,
                    top_p,
                    min_p,
                    rep_penalty,
                    seed,
                ) {
                    // `InvalidInput` is reserved for problems with the request itself.
                    let _ = if e.kind() == io::ErrorKind::InvalidInput {
                        let err = api_error(&e.to_string(), "invalid_request_error");
                        write_json_response(&mut stream, 400, "Bad Request", &err)
                    } else {
                        let err = api_error(&e.to_string(), "server_error");
                        write_json_response(&mut stream, 500, "Internal Server Error", &err)
                    };
                }
            }
            _ => {
                let body = json!({ "error": { "message": "unknown endpoint", "type": "invalid_request_error" } }).to_string();
                let _ = write_json_response(&mut stream, 404, "Not Found", &body);
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn handle_litertlm_chat(
    engine: &mut crate::litertlm::gemma4::Gemma4Engine,
    body: &[u8],
    stream: &mut TcpStream,
    default_max_tokens: usize,
    greedy: bool,
    temp: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    rep_penalty: f32,
    seed: u64,
) -> io::Result<()> {
    let parsed: ChatCompletionRequest =
        serde_json::from_slice(body).map_err(|e| bad_request(format!("Invalid JSON body: {e}")))?;
    if parsed.messages.is_empty() {
        return Err(bad_request("`messages` must be a non-empty array"));
    }
    if parsed.tools.as_ref().is_some_and(|t| !t.is_empty()) {
        return Err(bad_request("tools are not supported for this model"));
    }
    if parsed.response_format.as_ref().is_some_and(|f| f.kind != "text") {
        return Err(bad_request("`response_format` is not supported for this model"));
    }
    let thinking = parsed.enable_thinking();
    let (msgs, image_url) = split_image(parsed.messages)?;
    match image_url {
        Some(url) => {
            engine.set_image(&load_image_url(&url)?)?;
        }
        None => engine.clear_image(),
    }
    let rendered = match engine.template.as_ref() {
        Some(t) => t
            .render_with(&msgs, parsed.reasoning_effort.as_ref(), thinking)
            .map_err(|e| bad_request(format!("Chat template render failed: {e}")))?,
        None => msgs.iter().map(|m| m.content.clone()).collect::<Vec<_>>().join("\n"),
    };
    let ids = engine.encode_prompt(&rendered, true);
    let max_tokens = parsed
        .max_completion_tokens
        .or(parsed.max_tokens)
        .unwrap_or(default_max_tokens);
    let temp = parsed.temperature.unwrap_or(if greedy { 0.0 } else { temp });
    let rep_penalty = parsed.repetition_penalty.unwrap_or(rep_penalty);
    let mut sampler = if temp <= 0.0 {
        let mut s = Sampler::greedy();
        s.rep_penalty = rep_penalty;
        s
    } else {
        Sampler::new(
            temp,
            parsed.top_k.unwrap_or(top_k),
            parsed.top_p.unwrap_or(top_p),
            parsed.min_p.unwrap_or(min_p),
            rep_penalty,
            parsed.seed.unwrap_or(seed),
        )
    };
    sampler.frequency_penalty = parsed.frequency_penalty.unwrap_or(0.0).clamp(-2.0, 2.0);
    sampler.presence_penalty = parsed.presence_penalty.unwrap_or(0.0).clamp(-2.0, 2.0);
    // `generate`'s history starts with the prompt.
    sampler.penalty_from = ids.len();
    let stop_strings = parsed.stop.map(StopParam::into_vec).unwrap_or_default();
    let mut stop = StopCriteria::default_for_tokenizer(&engine.tokenizer, stop_strings);
    stop.stop_token_ids
        .extend(engine.metadata.stop_token_ids.iter().map(|&id| id as u32));
    stop.stop_token_ids.extend(engine.tokenizer.token_id("<turn|>"));

    let do_stream = parsed.stream.unwrap_or(false);
    let model = parsed.model.unwrap_or_else(|| "gemma-4-E2B-skyfall".into());
    let created = unix_timestamp();
    let id = format!("chatcmpl-litertlm-{created}");

    let mut reply = Reply::new(stream, do_stream, id, model, created);
    let mut parser = ChannelParser::new();
    let result = engine.generate(&ids, max_tokens, &mut sampler, &stop, |_tok, piece| {
        // Headers wait for the first token so prefill errors can still use a proper status.
        reply.start();
        reply.event(parser.push(piece));
        reply.is_open()
    });
    let stats = match result {
        Ok(s) => s,
        Err(e) => {
            // `InvalidInput` is the request's fault, and can only say so before the 200 is out.
            if e.kind() == io::ErrorKind::InvalidInput && reply.phase == Phase::Waiting {
                reply.fail(400, "invalid_request_error", &e.to_string());
            } else {
                reply.fail(500, "server_error", &e.to_string());
            }
            return Ok(());
        }
    };
    reply.finish(
        stats.finish,
        Usage {
            prompt_tokens: stats.prompt_tokens,
            completion_tokens: stats.generated_tokens,
            total_tokens: stats.prompt_tokens + stats.generated_tokens,
        },
    );
    eprintln!(
        "[http] POST /v1/chat/completions | stream={} | prompt={} tok ({:.1} ms) | gen={} tok ({:.2} tok/s) | finish={}{}",
        do_stream,
        stats.prompt_tokens,
        stats.prefill_ms,
        stats.generated_tokens,
        stats.decode_tok_s(),
        stats.finish.as_str(),
        if stats.finish == FinishReason::Cancelled { " [disconnected]" } else { "" },
    );
    Ok(())
}

fn bad_request(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, msg.into())
}

/// Flatten API messages to text, leaving `<|image|>` where the image goes, and return its URL.
fn split_image(messages: Vec<ApiMessage>) -> io::Result<(Vec<ChatMessage>, Option<String>)> {
    let mut image = None;
    let mut out = Vec::with_capacity(messages.len());
    for m in messages {
        let text = match m.content {
            ApiContent::Text(s) => s,
            ApiContent::Null => String::new(),
            ApiContent::Parts(parts) => {
                let mut text = String::new();
                for p in parts {
                    match (p.kind.as_str(), p.text, p.image_url) {
                        ("text", Some(t), _) => text.push_str(&t),
                        ("image_url", _, Some(url)) => {
                            let url = match url {
                                ImageUrlParam::Text(s) => s,
                                ImageUrlParam::Obj { url } => url,
                            };
                            if image.replace(url).is_some() {
                                return Err(bad_request("only one image per request is supported"));
                            }
                            text.push_str("<|image|>");
                        }
                        (kind, _, _) => {
                            return Err(bad_request(format!("unsupported or incomplete content part '{kind}'")))
                        }
                    }
                }
                text
            }
        };
        out.push(ChatMessage::new(m.role, text).with_reasoning(m.reasoning_content));
    }
    Ok((out, image))
}

/// Load an `image_url`: a base64 `data:` URL, a `file://` URL, or a local path.
fn load_image_url(url: &str) -> io::Result<crate::litertlm::vision::RgbImage> {
    use crate::litertlm::vision::{decode_rgb, load_rgb};
    let as_bad_request = |e: io::Error| match e.kind() {
        io::ErrorKind::InvalidData => bad_request(e.to_string()),
        _ => e,
    };
    if let Some(rest) = url.strip_prefix("data:") {
        let data = rest
            .split_once(',')
            .filter(|(meta, _)| meta.ends_with(";base64"))
            .ok_or_else(|| bad_request("data: image URLs must be base64-encoded"))?
            .1;
        let bytes = decode_base64(data).ok_or_else(|| bad_request("invalid base64 in image URL"))?;
        return decode_rgb(&bytes).map_err(as_bad_request);
    }
    if url.starts_with("http://") || url.starts_with("https://") {
        return Err(bad_request(
            "http(s) image URLs are not fetched; send the image as a base64 data: URL",
        ));
    }
    let path = url.strip_prefix("file://").unwrap_or(url);
    load_rgb(std::path::Path::new(path)).map_err(as_bad_request)
}

/// Standard-alphabet base64 with optional padding; `None` if malformed.
fn decode_base64(s: &str) -> Option<Vec<u8>> {
    let s = s.trim_end_matches('=').as_bytes();
    if s.len() % 4 == 1 {
        return None;
    }
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    for group in s.chunks(4) {
        let mut v = 0u32;
        for &c in group {
            let d = match c {
                b'A'..=b'Z' => c - b'A',
                b'a'..=b'z' => c - b'a' + 26,
                b'0'..=b'9' => c - b'0' + 52,
                b'+' => 62,
                b'/' => 63,
                _ => return None,
            };
            v = v << 6 | d as u32;
        }
        v <<= 6 * (4 - group.len());
        out.extend_from_slice(&v.to_be_bytes()[1..group.len()]);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn messages(v: serde_json::Value) -> Vec<ApiMessage> {
        serde_json::from_value(v).unwrap()
    }

    /// Accepts `left` writes, then fails; `attempts` counts every call.
    struct FailAfter {
        left: usize,
        attempts: usize,
    }

    impl Write for FailAfter {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.attempts += 1;
            if self.left == 0 {
                return Err(io::ErrorKind::BrokenPipe.into());
            }
            self.left -= 1;
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn respond(stream: bool, act: impl FnOnce(&mut Reply)) -> String {
        let mut out = Vec::new();
        act(&mut Reply::new(&mut out, stream, "i".into(), "m".into(), 7));
        String::from_utf8(out).unwrap()
    }

    fn usage() -> Usage {
        Usage {
            prompt_tokens: 1,
            completion_tokens: 2,
            total_tokens: 3,
        }
    }

    fn whole_reply(reply: &mut Reply) {
        reply.start();
        reply.start();
        reply.event(StreamEvent::ThinkingStarted);
        reply.event(StreamEvent::Reasoning("why"));
        reply.event(StreamEvent::Answer("yes"));
        reply.finish(FinishReason::StopString, usage());
        // All of these come too late.
        reply.event(StreamEvent::Answer("late"));
        reply.finish(FinishReason::Length, usage());
        reply.fail(500, "server_error", "late");
    }

    #[test]
    fn a_stream_has_one_header_one_role_and_one_end() {
        let out = respond(true, whole_reply);
        let head = "{\"id\":\"i\",\"object\":\"chat.completion.chunk\",\"created\":7,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":";
        let events: Vec<&str> = out.split("\r\n\r\n").nth(1).unwrap().split_terminator("\n\n").collect();
        assert_eq!(out.matches("HTTP/1.1 200 OK").count(), 1);
        assert_eq!(
            events,
            [
                format!("data: {head}{{\"role\":\"assistant\"}},\"finish_reason\":null}}]}}"),
                format!("data: {head}{{\"reasoning_content\":\"why\"}},\"finish_reason\":null}}]}}"),
                format!("data: {head}{{\"content\":\"yes\"}},\"finish_reason\":null}}]}}"),
                format!("data: {head}{{}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":1,\"completion_tokens\":2,\"total_tokens\":3}}}}"),
                "data: [DONE]".to_string(),
            ]
        );
    }

    #[test]
    fn a_json_reply_is_written_once_at_the_end() {
        let out = respond(false, whole_reply);
        assert_eq!(out.matches("HTTP/1.1").count(), 1);
        assert_eq!(
            out.split("\r\n\r\n").nth(1).unwrap(),
            "{\"id\":\"i\",\"object\":\"chat.completion\",\"created\":7,\"model\":\"m\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"yes\",\"reasoning_content\":\"why\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":2,\"total_tokens\":3}}"
        );
    }

    #[test]
    fn a_stream_with_no_tokens_still_names_the_role() {
        let out = respond(true, |reply| reply.finish(FinishReason::StopToken, usage()));
        assert_eq!(out.matches("\"role\":\"assistant\"").count(), 1);
        assert!(out.ends_with("data: [DONE]\n\n"), "{out}");
    }

    #[test]
    fn an_error_takes_the_status_only_while_it_is_unsent() {
        let early = respond(true, |reply| reply.fail(400, "invalid_request_error", "no"));
        assert!(early.starts_with("HTTP/1.1 400 Bad Request\r\n"), "{early}");
        let late = respond(true, |reply| {
            reply.start();
            reply.fail(500, "server_error", "no");
            reply.finish(FinishReason::Length, usage());
        });
        assert!(late.starts_with("HTTP/1.1 200 OK\r\n"), "{late}");
        assert!(late.ends_with("data: {\"error\":{\"message\":\"no\",\"type\":\"server_error\"}}\n\n"), "{late}");
    }

    #[test]
    fn nothing_is_written_after_a_failed_write() {
        for stream in [false, true] {
            for left in 0..6 {
                let mut out = FailAfter { left, attempts: 0 };
                let mut reply = Reply::new(&mut out, stream, "i".into(), "m".into(), 7);
                whole_reply(&mut reply);
                let phase = reply.phase;
                assert!(out.attempts <= left + 1, "stream={stream} left={left}");
                let failed = out.attempts == left + 1;
                assert_eq!(phase == Phase::Disconnected, failed, "stream={stream} left={left}");
            }
        }
    }

    #[test]
    fn a_prompt_goes_to_the_slot_that_reuses_most() {
        let slot = |reused, empty, last_used| SlotChoice { reused, empty, last_used };
        assert_eq!(choose_slot(&[slot(3, false, 9), slot(40, false, 1), slot(0, true, 0)]), 1);
        // Nothing to reuse: an unused slot before overwriting a conversation.
        assert_eq!(choose_slot(&[slot(0, false, 1), slot(0, true, 0)]), 1);
        // All in use: the one used longest ago.
        assert_eq!(choose_slot(&[slot(0, false, 5), slot(0, false, 2), slot(0, false, 8)]), 1);
        assert_eq!(choose_slot(&[slot(0, false, 5)]), 0);
    }

    #[test]
    fn base64_handles_every_padding_length() {
        for (enc, dec) in [("", ""), ("Zg==", "f"), ("Zm8=", "fo"), ("Zm9v", "foo"), ("Zm9vYg", "foob")] {
            assert_eq!(decode_base64(enc).unwrap(), dec.as_bytes());
        }
        assert!(decode_base64("Zm9vY").is_none());
        assert!(decode_base64("Zm 9").is_none());
    }

    #[test]
    fn image_part_becomes_a_placeholder_in_order() {
        let (msgs, url) = split_image(messages(json!([{ "role": "user", "content": [
            { "type": "text", "text": "a" },
            { "type": "image_url", "image_url": { "url": "data:x" } },
            { "type": "text", "text": "b" }
        ]}])))
        .unwrap();
        assert_eq!(msgs[0].content, "a<|image|>b");
        assert_eq!(url.as_deref(), Some("data:x"));
    }

    #[test]
    fn bad_images_are_request_errors() {
        let image = json!({ "type": "image_url", "image_url": "data:x" });
        let two = messages(json!([{ "role": "user", "content": [image, image] }]));
        assert_eq!(split_image(two).err().unwrap().kind(), io::ErrorKind::InvalidInput);
        for url in ["https://example.com/a.png", "data:image/png,abc", "data:image/png;base64,!!"] {
            assert_eq!(load_image_url(url).err().unwrap().kind(), io::ErrorKind::InvalidInput, "{url}");
        }
    }
}

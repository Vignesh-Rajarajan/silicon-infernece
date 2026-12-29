//! Chat template rendering (`minijinja`) and stop-token / stop-string handling.
//!
//! Supports HuggingFace Jinja2 chat templates across Inkling-2, Llama 3, Qwen 2.5 / Qwen 3,
//! Mistral, SmolLM, and Phi-3:
//! - Strips HF `{%- generation -%}` / `{%- endgeneration -%}` tags
//! - Registers `raise_exception(...)`
//! - Exposes `bos_token`, `eos_token`, `add_generation_prompt`, and optional `reasoning_effort`
//!   / `enable_thinking`

use std::collections::BTreeMap;
use std::io;

use minijinja::value::Kwargs;
use minijinja::{context, Environment, Error, ErrorKind, Value};
use serde::Deserialize;

use crate::gguf::{GgufFile, MetadataValue};
use crate::stream::{ChannelParser, StreamEvent};
use crate::tokenizer::Tokenizer;

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    /// Thinking of a past assistant turn; templates only see it when set.
    pub reasoning_content: Option<String>,
    /// Calls a past assistant turn made, OpenAI-shaped but with `arguments` as an object.
    pub tool_calls: Option<serde_json::Value>,
    /// On a `tool` message: which call it answers, and the tool's name.
    pub tool_call_id: Option<String>,
    pub name: Option<String>,
}

/// Effort levels accepted by name (Qwen); Inkling-2 takes a float instead.
const EFFORT_NAMES: [&str; 4] = ["low", "medium", "high", "xhigh"];

/// `reasoning_effort`, handed to the chat template in its own type.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(try_from = "RawEffort")]
pub enum ReasoningEffort {
    Value(f32),
    Named(String),
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RawEffort {
    Value(f32),
    Text(String),
}

impl TryFrom<RawEffort> for ReasoningEffort {
    type Error = String;

    fn try_from(raw: RawEffort) -> Result<Self, String> {
        match raw {
            RawEffort::Value(v) => Ok(Self::Value(v)),
            RawEffort::Text(s) => s.parse(),
        }
    }
}

impl std::str::FromStr for ReasoningEffort {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        if let Ok(v) = s.parse::<f32>() {
            Ok(Self::Value(v))
        } else if EFFORT_NAMES.contains(&s) {
            Ok(Self::Named(s.to_string()))
        } else {
            Err(format!(
                "invalid reasoning effort '{s}' (expected a float such as 0.5, or one of {})",
                EFFORT_NAMES.join(", ")
            ))
        }
    }
}

impl std::fmt::Display for ReasoningEffort {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Value(v) => write!(f, "{v:.2}"),
            Self::Named(s) => f.write_str(s),
        }
    }
}

/// True when a rendered prompt leaves a `<think>` block open, so the model's output starts
/// inside it and never carries the opening tag.
pub fn ends_in_open_think(rendered: &str) -> bool {
    rendered.trim_end().ends_with("<think>")
}

/// Splits generated text into `(reasoning, answer)` for the conversation history.
pub fn split_reasoning(generated: &str, open_think: bool) -> (Option<String>, String) {
    let body = if open_think {
        Some(generated)
    } else {
        generated.trim_start().strip_prefix("<think>")
    };
    match body {
        Some(body) => {
            let (reasoning, answer) = body.split_once("</think>").unwrap_or((body, ""));
            (Some(reasoning.trim().to_string()), answer.trim().to_string())
        }
        None => (None, generated.trim().to_string()),
    }
}

impl ChatMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }
    }

    pub fn with_reasoning(mut self, reasoning_content: Option<String>) -> Self {
        self.reasoning_content = reasoning_content;
        self
    }

    pub fn system(content: impl Into<String>) -> Self {
        Self::new("system", content)
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self::new("user", content)
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new("assistant", content)
    }
}

/// Strips HuggingFace `{% generation %}` / `{% endgeneration %}` (with optional `-` whitespace
/// trimming markers) before passing the template to `minijinja`.
pub fn strip_hf_generation_tags(src: &str) -> String {
    src.replace("{%- generation -%}", "")
        .replace("{%- generation %}", "")
        .replace("{% generation -%}", "")
        .replace("{% generation %}", "")
        .replace("{%- endgeneration -%}", "")
        .replace("{%- endgeneration %}", "")
        .replace("{% endgeneration -%}", "")
        .replace("{% endgeneration %}", "")
}

pub struct ChatTemplate {
    env: Environment<'static>,
    bos_token: String,
    eos_token: String,
    enable_thinking: Option<bool>,
    mentions_enable_thinking: bool,
    mentions_reasoning_content: bool,
    mentions_tools: bool,
}

impl ChatTemplate {
    pub fn from_gguf(gguf: &GgufFile) -> io::Result<Self> {
        let raw = gguf
            .metadata
            .get("tokenizer.chat_template")
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Missing tokenizer.chat_template in GGUF metadata",
                )
            })?;

        let lookup_tok = |meta_key: &str| -> String {
            let id = match gguf.metadata.get(meta_key).and_then(|v| v.as_u32()) {
                Some(id) => id as usize,
                None => return String::new(),
            };
            match gguf.metadata.get("tokenizer.ggml.tokens") {
                Some(MetadataValue::Array(arr)) => arr
                    .get(id)
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                _ => String::new(),
            }
        };

        let mut ct = Self::from_source(raw)?;
        ct.bos_token = lookup_tok("tokenizer.ggml.bos_token_id");
        ct.eos_token = lookup_tok("tokenizer.ggml.eos_token_id");
        Ok(ct)
    }

    pub fn from_source(raw: &str) -> io::Result<Self> {
        let cleaned = strip_hf_generation_tags(raw);
        let mut env = Environment::new();
        env.add_function("raise_exception", |msg: String| -> Result<String, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, msg))
        });
        // Python `str` methods minijinja lacks: Gemma 4 strips old reasoning with `split`,
        // Qwen 3.8 finds tool responses with `startswith` / `endswith`.
        env.set_unknown_method_callback(|_state, value, method, args| {
            match (value.as_str(), method, args) {
                (Some(s), "split", [sep]) => match sep.as_str() {
                    Some(sep) if !sep.is_empty() => Ok(Value::from_iter(s.split(sep).map(str::to_string))),
                    _ => Err(Error::new(ErrorKind::InvalidOperation, "split needs a non-empty string")),
                },
                (Some(s), "startswith" | "endswith", [arg]) => match arg.as_str() {
                    Some(a) if method == "startswith" => Ok(Value::from(s.starts_with(a))),
                    Some(a) => Ok(Value::from(s.ends_with(a))),
                    None => Err(Error::new(ErrorKind::InvalidOperation, format!("{method} needs a string"))),
                },
                _ => Err(Error::from(ErrorKind::UnknownMethod)),
            }
        });
        env.add_filter("tojson", python_tojson);
        env.add_template_owned("chat".to_string(), cleaned)
            .map_err(|e| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("chat_template compile error: {e}"),
                )
            })?;
        Ok(Self {
            env,
            bos_token: String::new(),
            eos_token: String::new(),
            enable_thinking: None,
            mentions_enable_thinking: raw.contains("enable_thinking"),
            mentions_reasoning_content: raw.contains("reasoning_content"),
            mentions_tools: raw.contains("tools"),
        })
    }

    pub fn set_tokens(&mut self, bos: &str, eos: &str) {
        self.bos_token = bos.to_string();
        self.eos_token = eos.to_string();
    }

    pub fn set_enable_thinking(&mut self, enable: bool) {
        self.enable_thinking = Some(enable);
    }

    /// False when `enable_thinking` cannot change this template's output.
    pub fn supports_enable_thinking(&self) -> bool {
        self.mentions_enable_thinking
    }

    /// True when past thinking belongs in `reasoning_content` rather than in `content`.
    pub fn uses_reasoning_content(&self) -> bool {
        self.mentions_reasoning_content
    }

    /// Renders `messages` through the GGUF's Jinja2 chat template.
    /// `reasoning_effort` defaults to `None` (which lets the template use its built-in default).
    pub fn render(
        &self,
        messages: &[ChatMessage],
        reasoning_effort: Option<&ReasoningEffort>,
    ) -> io::Result<String> {
        self.render_with(messages, reasoning_effort, None)
    }

    /// False when declaring tools cannot change this template's output.
    pub fn supports_tools(&self) -> bool {
        self.mentions_tools
    }

    /// `render` with `enable_thinking` overridden for this call only.
    pub fn render_with(
        &self,
        messages: &[ChatMessage],
        reasoning_effort: Option<&ReasoningEffort>,
        enable_thinking: Option<bool>,
    ) -> io::Result<String> {
        self.render_tools(messages, reasoning_effort, enable_thinking, None)
    }

    /// `render_with`, declaring `tools` (an OpenAI `tools` array) to the model.
    pub fn render_tools(
        &self,
        messages: &[ChatMessage],
        reasoning_effort: Option<&ReasoningEffort>,
        enable_thinking: Option<bool>,
        tools: Option<&serde_json::Value>,
    ) -> io::Result<String> {
        let tmpl = self.env.get_template("chat").map_err(|e| {
            io::Error::new(
                io::ErrorKind::Other,
                format!("Missing compiled chat template: {e}"),
            )
        })?;

        let msg_values: Vec<Value> = messages
            .iter()
            .map(|m| {
                let mut map = BTreeMap::new();
                map.insert("role".to_string(), Value::from(m.role.as_str()));
                map.insert("content".to_string(), Value::from(m.content.as_str()));
                if let Some(r) = &m.reasoning_content {
                    map.insert("reasoning_content".to_string(), Value::from(r.as_str()));
                }
                if let Some(calls) = &m.tool_calls {
                    map.insert("tool_calls".to_string(), Value::from_serialize(calls));
                }
                if let Some(id) = &m.tool_call_id {
                    map.insert("tool_call_id".to_string(), Value::from(id.as_str()));
                }
                if let Some(name) = &m.name {
                    map.insert("name".to_string(), Value::from(name.as_str()));
                }
                Value::from(map)
            })
            .collect();

        // Unset variables must stay undefined (not `none`) for `default` / `is defined`.
        let effort = match reasoning_effort {
            Some(ReasoningEffort::Value(v)) => Value::from(*v),
            Some(ReasoningEffort::Named(s)) => Value::from(s.as_str()),
            None => Value::UNDEFINED,
        };
        let thinking = enable_thinking
            .or(self.enable_thinking)
            .map_or(Value::UNDEFINED, Value::from);

        let tools = tools.map_or(Value::UNDEFINED, Value::from_serialize);

        tmpl.render(context!(
            tools => tools,
            messages => msg_values,
            reasoning_effort => effort,
            add_generation_prompt => true,
            bos_token => self.bos_token.as_str(),
            eos_token => self.eos_token.as_str(),
            enable_thinking => thinking,
        ))
        .map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("chat_template render error: {e}"),
            )
        })
    }
}

/// Jinja's `tojson` as `transformers` defines it, which is what the templates were written for:
/// Python `json.dumps` with `ensure_ascii=False`. The built-in filter writes `<` as `\u003c`,
/// packs separators tightly and rejects `sort_keys` and `separators`.
fn python_tojson(value: Value, args: Kwargs) -> Result<Value, Error> {
    let indent: Option<usize> = args.get("indent")?;
    let sort_keys: Option<bool> = args.get("sort_keys")?;
    let separators: Option<Vec<String>> = args.get("separators")?;
    args.assert_all_used()?;
    let (item, key) = match separators.as_deref() {
        Some([item, key]) => (item.as_str(), key.as_str()),
        Some(_) => return Err(Error::new(ErrorKind::InvalidOperation, "separators needs two strings")),
        None => (if indent.is_some() { "," } else { ", " }, ": "),
    };
    let json = serde_json::to_value(&value)
        .map_err(|e| Error::new(ErrorKind::InvalidOperation, format!("cannot serialize to JSON: {e}")))?;
    let format = JsonFormat { indent, sort_keys: sort_keys.unwrap_or(false), item, key };
    let mut out = String::new();
    format.write(&json, 0, &mut out);
    Ok(Value::from_safe_string(out))
}

struct JsonFormat<'a> {
    indent: Option<usize>,
    sort_keys: bool,
    item: &'a str,
    key: &'a str,
}

impl JsonFormat<'_> {
    fn write(&self, value: &serde_json::Value, depth: usize, out: &mut String) {
        use serde_json::Value as Json;
        let newline = |out: &mut String, depth: usize| {
            if let Some(n) = self.indent {
                out.push('\n');
                out.push_str(&" ".repeat(n * depth));
            }
        };
        match value {
            Json::Array(items) if !items.is_empty() => {
                out.push('[');
                for (i, v) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(self.item);
                    }
                    newline(out, depth + 1);
                    self.write(v, depth + 1, out);
                }
                newline(out, depth);
                out.push(']');
            }
            Json::Object(map) if !map.is_empty() => {
                let mut entries: Vec<_> = map.iter().collect();
                if self.sort_keys {
                    entries.sort_by_key(|e| e.0);
                }
                out.push('{');
                for (i, (k, v)) in entries.into_iter().enumerate() {
                    if i > 0 {
                        out.push_str(self.item);
                    }
                    newline(out, depth + 1);
                    out.push_str(&Json::from(k.as_str()).to_string());
                    out.push_str(self.key);
                    self.write(v, depth + 1, out);
                }
                newline(out, depth);
                out.push('}');
            }
            scalar_or_empty => out.push_str(&scalar_or_empty.to_string()),
        }
    }
}

/// Stop criteria for generation: stops on any matching token ID or user-supplied stop string.
#[derive(Debug, Clone)]
pub struct StopCriteria {
    pub stop_token_ids: Vec<u32>,
    pub stop_strings: Vec<String>,
}

impl StopCriteria {
    /// Default stop criteria for any GGUF tokenizer:
    /// - `eos_token_id`
    /// - `eot_token_id` if present and distinct from Inkling-2's `<|end_message|>`
    /// - Common turn-end tokens (`<|im_end|>`, `<|eot_id|>`, `<|end_of_text|>`, `<|endoftext|>`, `</s>`)
    ///   when present in the vocabulary
    /// - Plus any user-supplied stop strings.
    ///
    /// Note: `<|end_message|>` is intentionally NOT a stop token because Inkling-2 emits
    /// `<|message_model|><|content_thinking|>...<|end_message|>` before starting the final answer
    /// `<|message_model|><|content_text|>...<|end_message|><|content_model_end_sampling|>`.
    pub fn default_for_tokenizer(tok: &Tokenizer, stop_strings: Vec<String>) -> Self {
        let mut stop_token_ids = vec![tok.eos_token_id];
        let end_msg_id = tok.token_id("<|end_message|>");
        if tok.eot_token_id != tok.eos_token_id && Some(tok.eot_token_id) != end_msg_id {
            stop_token_ids.push(tok.eot_token_id);
        }
        for marker in [
            "<|im_end|>",
            "<|eot_id|>",
            "<|end_of_text|>",
            "<|endoftext|>",
            "</s>",
        ] {
            if let Some(id) = tok.token_id(marker) {
                if Some(id) != end_msg_id && !stop_token_ids.contains(&id) {
                    stop_token_ids.push(id);
                }
            }
        }
        Self {
            stop_token_ids,
            stop_strings,
        }
    }

    /// Minimal stop criteria (no stop tokens or strings — runs for the full `max_new` steps,
    /// useful for exact greedy parity tests).
    pub fn none() -> Self {
        Self {
            stop_token_ids: Vec::new(),
            stop_strings: Vec::new(),
        }
    }

    pub fn is_stop_token(&self, token_id: u32) -> bool {
        self.stop_token_ids.contains(&token_id)
    }

    /// Returns true if `generated_text` contains any configured stop string.
    pub fn matches_stop_string(&self, generated_text: &str) -> bool {
        self.stop_strings
            .iter()
            .any(|s| !s.is_empty() && generated_text.ends_with(s.as_str()))
    }
}

/// What the thinking header has left on screen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Display {
    /// No header printed.
    Fresh,
    /// Header printed, dim ANSI still open.
    Dimmed,
    /// Header printed, ANSI closed.
    Thought,
}

/// Formats streamed chat tokens cleanly for terminal display across both Inkling-2
/// (`<|content_thinking|>` / `<|content_text|>` / `<|end_message|>`) and Qwen 3 / DeepSeek
/// (`<think>` / `</think>`): renders thinking dimmed (or hides it with `hide_thinking`),
/// and always resets ANSI state.
pub struct ChatStreamFormatter {
    hide_thinking: bool,
    raw_tags: bool,
    parser: ChannelParser,
    display: Display,
}

impl ChatStreamFormatter {
    pub fn new(hide_thinking: bool, raw_tags: bool) -> Self {
        Self {
            hide_thinking,
            raw_tags,
            parser: ChannelParser::new(),
            display: Display::Fresh,
        }
    }

    /// Starts inside a thinking block that the prompt already opened.
    pub fn start_in_thinking<W: io::Write>(&mut self, w: &mut W) -> io::Result<()> {
        if self.raw_tags {
            return Ok(());
        }
        self.push("<think>", w)
    }

    /// Processes one decoded token piece and writes formatted output to `w`.
    pub fn push<W: io::Write>(&mut self, piece: &str, w: &mut W) -> io::Result<()> {
        if self.raw_tags {
            write!(w, "{piece}")?;
            return w.flush();
        }

        match self.parser.push(piece) {
            StreamEvent::None => Ok(()),
            StreamEvent::ThinkingStarted => {
                if !self.hide_thinking {
                    write!(w, "\x1b[2m[Thinking]\n")?;
                    self.display = Display::Dimmed;
                    w.flush()?;
                }
                Ok(())
            }
            StreamEvent::AnswerStarted => {
                match self.display {
                    Display::Dimmed => {
                        write!(w, "\x1b[0m\n\n")?;
                        self.display = Display::Thought;
                    }
                    Display::Thought => write!(w, "\n\n")?,
                    Display::Fresh => {}
                }
                w.flush()
            }
            StreamEvent::MessageEnded => {
                self.undim(w)?;
                w.flush()
            }
            StreamEvent::Reasoning(text) => {
                if !self.hide_thinking {
                    write!(w, "{text}")?;
                    w.flush()?;
                }
                Ok(())
            }
            StreamEvent::Answer(text) => {
                write!(w, "{text}")?;
                w.flush()
            }
        }
    }

    /// Resets any open ANSI escape sequence and prints a trailing newline.
    pub fn finish<W: io::Write>(&mut self, w: &mut W) -> io::Result<()> {
        self.undim(w)?;
        writeln!(w)?;
        w.flush()
    }

    fn undim<W: io::Write>(&mut self, w: &mut W) -> io::Result<()> {
        if self.display == Display::Dimmed {
            write!(w, "\x1b[0m")?;
            self.display = Display::Thought;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_channel_label_thought_is_dropped() {
        let run = |pieces: &[&str]| {
            let mut f = ChatStreamFormatter::new(false, false);
            let mut out = Vec::new();
            for p in pieces {
                f.push(p, &mut out).unwrap();
            }
            String::from_utf8(out).unwrap()
        };
        let out = run(&["<|channel>", "thought", "\n", "A", " thought", "<channel|>"]);
        assert_eq!(out, "\x1b[2m[Thinking]\n\nA thought\x1b[0m\n\n");
        assert!(run(&["<think>", "thought"]).ends_with("thought"));
    }

    #[test]
    fn templates_can_split_strings() {
        let t = ChatTemplate::from_source("{{ messages[0]['content'].split('|')[1] }}").unwrap();
        assert_eq!(t.render(&[ChatMessage::user("a|b")], None).unwrap(), "b");
    }

    #[test]
    fn templates_can_test_prefixes_and_suffixes() {
        let t = ChatTemplate::from_source(
            "{% set c = messages[0]['content'] %}{{ c.startswith('<a>') }} {{ c.endswith('</a>') }}",
        )
        .unwrap();
        let run = |s: &str| t.render(&[ChatMessage::user(s)], None).unwrap();
        assert_eq!(run("<a>x</a>"), "True True");
        assert_eq!(run("x</a><a>"), "False False");
    }

    #[test]
    fn raise_exception_is_an_error_even_inside_a_macro() {
        let t = ChatTemplate::from_source(
            "{% macro f() %}{{ raise_exception('bad effort') }}{% endmacro %}{% set x = f()|trim %}ok",
        )
        .unwrap();
        let err = t.render(&[ChatMessage::user("a")], None).unwrap_err();
        assert!(err.to_string().contains("bad effort"), "{err}");
    }

    #[test]
    fn effort_and_thinking_reach_the_template_in_their_own_types() {
        let mut t = ChatTemplate::from_source(
            "{{ reasoning_effort|default('unset') }}/{{ reasoning_effort is string }}/{% if enable_thinking is defined %}{{ enable_thinking }}{% endif %}",
        )
        .unwrap();
        let msgs = [ChatMessage::user("a")];
        assert_eq!(t.render(&msgs, None).unwrap(), "unset/False/");
        let value = "0.5".parse().unwrap();
        assert_eq!(t.render(&msgs, Some(&value)).unwrap(), "0.5/False/");
        let named = "low".parse().unwrap();
        assert_eq!(t.render(&msgs, Some(&named)).unwrap(), "low/True/");
        assert!("lots".parse::<ReasoningEffort>().is_err());
        assert_eq!(serde_json::from_str::<ReasoningEffort>("\"xhigh\"").unwrap().to_string(), "xhigh");
        assert_eq!(serde_json::from_str::<ReasoningEffort>("0.2").unwrap(), ReasoningEffort::Value(0.2));
        // A per-call override does not outlive the call.
        t.set_enable_thinking(false);
        assert_eq!(t.render_with(&msgs, None, Some(true)).unwrap(), "unset/False/True");
        assert_eq!(t.render(&msgs, None).unwrap(), "unset/False/False");
    }

    #[test]
    fn reasoning_content_is_only_defined_when_set() {
        let t = ChatTemplate::from_source(
            "{% for m in messages %}[{% if m.reasoning_content is defined %}{{ m.reasoning_content }}{% endif %}|{{ m.content }}]{% endfor %}",
        )
        .unwrap();
        let msgs = [
            ChatMessage::user("q"),
            ChatMessage::assistant("a").with_reasoning(Some("r".into())),
        ];
        assert_eq!(t.render(&msgs, None).unwrap(), "[|q][r|a]");
    }

    #[test]
    fn open_think_block_starts_in_thinking() {
        assert!(ends_in_open_think("<|im_start|>assistant\n<think>\n"));
        assert!(!ends_in_open_think("<think>\n\n</think>\n\n"));

        let run = |hide: bool| {
            let mut f = ChatStreamFormatter::new(hide, false);
            let mut out = Vec::new();
            f.start_in_thinking(&mut out).unwrap();
            for p in ["plan", "</think>", "\n\n", "Paris"] {
                f.push(p, &mut out).unwrap();
            }
            String::from_utf8(out).unwrap()
        };
        assert_eq!(run(false), "\x1b[2m[Thinking]\nplan\x1b[0m\n\nParis");
        assert_eq!(run(true), "Paris");

        let split = |s, open| split_reasoning(s, open);
        assert_eq!(split("plan\n</think>\n\nParis", true), (Some("plan".into()), "Paris".into()));
        assert_eq!(split("cut off", true), (Some("cut off".into()), String::new()));
        assert_eq!(split("<think>\np\n</think>\n\nA", false), (Some("p".into()), "A".into()));
        assert_eq!(split(" Paris ", false), (None, "Paris".into()));
    }

    #[test]
    fn strip_generation_tags_and_render() {
        let tmpl_src = r#"{%- set role_token = {"user": "<|message_user|>", "assistant": "<|message_model|>", "system": "<|message_system|>"} -%}
{%- set state = namespace(effort_emitted=false) -%}
{%- for message in messages -%}
{%- if not state.effort_emitted and message.role != "system" -%}
{{- "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>" -}}
{%- set state.effort_emitted = true -%}
{%- endif -%}
{%- set rendered = role_token[message.role] ~ "<|content_text|>" ~ message.content ~ "<|end_message|>" -%}
{%- if message.role == "assistant" -%}
{%- generation -%}{{- rendered -}}{%- endgeneration -%}
{%- else -%}
{{- rendered -}}
{%- endif -%}
{%- endfor -%}"#;

        let ct = ChatTemplate::from_source(tmpl_src).expect("template compile failed");
        let out = ct
            .render(&[ChatMessage::user("Hello!")], None)
            .expect("render failed");
        assert_eq!(
            out,
            "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>Hello!<|end_message|>"
        );
    }

    #[test]
    fn tojson_writes_what_python_writes() {
        let render = |filter: &str| {
            let source = format!("{{% for t in tools %}}{{{{ t | {filter} }}}}{{% endfor %}}");
            let tmpl = ChatTemplate::from_source(&source).unwrap();
            let tools = serde_json::json!([{ "name": "f<x>", "d": "it's é", "a": [1, {}] }]);
            tmpl.render_tools(&[], None, None, Some(&tools)).unwrap()
        };
        assert_eq!(render("tojson"), r#"{"name": "f<x>", "d": "it's é", "a": [1, {}]}"#);
        assert_eq!(
            render(r#"tojson(sort_keys=true, separators=(",", ":"))"#),
            r#"{"a":[1,{}],"d":"it's é","name":"f<x>"}"#
        );
    }
}

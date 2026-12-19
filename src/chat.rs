//! Chat template rendering (`minijinja`) and stop-token / stop-string handling.
//!
//! Supports HuggingFace Jinja2 chat templates across Inkling-2, Llama 3, Qwen 2.5 / Qwen 3,
//! Mistral, SmolLM, and Phi-3:
//! - Strips HF `{%- generation -%}` / `{%- endgeneration -%}` tags
//! - Registers `raise_exception(...)`
//! - Exposes `bos_token`, `eos_token`, `add_generation_prompt`, and optional `reasoning_effort`

use std::collections::BTreeMap;
use std::io;

use minijinja::{context, Environment, Error, ErrorKind, Value};

use crate::gguf::{GgufFile, MetadataValue};
use crate::tokenizer::Tokenizer;

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
        }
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
        })
    }

    /// Renders `messages` through the GGUF's Jinja2 chat template.
    /// `reasoning_effort` defaults to `None` (which lets the template use its built-in default).
    pub fn render(
        &self,
        messages: &[ChatMessage],
        reasoning_effort: Option<f32>,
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
                Value::from(map)
            })
            .collect();

        let rendered = match reasoning_effort {
            Some(eff) => tmpl.render(context!(
                messages => msg_values,
                reasoning_effort => eff,
                add_generation_prompt => true,
                bos_token => self.bos_token.as_str(),
                eos_token => self.eos_token.as_str(),
            )),
            None => tmpl.render(context!(
                messages => msg_values,
                add_generation_prompt => true,
                bos_token => self.bos_token.as_str(),
                eos_token => self.eos_token.as_str(),
            )),
        }
        .map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("chat_template render error: {e}"),
            )
        })?;

        Ok(rendered)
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamSection {
    Idle,
    Thinking,
    Answer,
}

/// Formats streamed chat tokens cleanly for terminal display across both Inkling-2
/// (`<|content_thinking|>` / `<|content_text|>` / `<|end_message|>`) and Qwen 3 / DeepSeek
/// (`<think>` / `</think>`): renders thinking dimmed (or hides it with `hide_thinking`),
/// and always resets ANSI state.
pub struct ChatStreamFormatter {
    hide_thinking: bool,
    raw_tags: bool,
    section: StreamSection,
    printed_thinking_header: bool,
    thinking_active_ansi: bool,
    printed_any_answer: bool,
}

impl ChatStreamFormatter {
    pub fn new(hide_thinking: bool, raw_tags: bool) -> Self {
        Self {
            hide_thinking,
            raw_tags,
            section: StreamSection::Idle,
            printed_thinking_header: false,
            thinking_active_ansi: false,
            printed_any_answer: false,
        }
    }

    /// Processes one decoded token piece and writes formatted output to `w`.
    pub fn push<W: io::Write>(&mut self, piece: &str, w: &mut W) -> io::Result<()> {
        if self.raw_tags {
            write!(w, "{piece}")?;
            return w.flush();
        }

        match piece {
            "<|message_model|>" | "<|content_model_end_sampling|>" => Ok(()),
            "<|content_thinking|>" | "<think>" => {
                self.section = StreamSection::Thinking;
                if !self.hide_thinking {
                    write!(w, "\x1b[2m[Thinking]\n")?;
                    self.printed_thinking_header = true;
                    self.thinking_active_ansi = true;
                    w.flush()?;
                }
                Ok(())
            }
            "<|content_text|>" | "</think>" => {
                if self.thinking_active_ansi {
                    write!(w, "\x1b[0m\n\n")?;
                    self.thinking_active_ansi = false;
                } else if self.printed_thinking_header {
                    write!(w, "\n\n")?;
                }
                self.section = StreamSection::Answer;
                w.flush()
            }
            "<|end_message|>" => {
                if self.thinking_active_ansi {
                    write!(w, "\x1b[0m")?;
                    self.thinking_active_ansi = false;
                }
                self.section = StreamSection::Idle;
                w.flush()
            }
            other => {
                match self.section {
                    StreamSection::Thinking => {
                        if !self.hide_thinking {
                            write!(w, "{other}")?;
                            w.flush()?;
                        }
                    }
                    StreamSection::Answer | StreamSection::Idle => {
                        self.printed_any_answer = true;
                        write!(w, "{other}")?;
                        w.flush()?;
                    }
                }
                Ok(())
            }
        }
    }

    /// Resets any open ANSI escape sequence and prints a trailing newline.
    pub fn finish<W: io::Write>(&mut self, w: &mut W) -> io::Result<()> {
        if self.thinking_active_ansi {
            write!(w, "\x1b[0m")?;
            self.thinking_active_ansi = false;
        }
        writeln!(w)?;
        w.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}

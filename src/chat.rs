//! Chat template rendering (`minijinja`) and stop-token / stop-string handling for Inkling-2-Mini.
//!
//! Inkling-2's `tokenizer.chat_template` uses HuggingFace's `{%- generation -%}` /
//! `{%- endgeneration -%}` tags (which standard Jinja2/MiniJinja don't recognize) and calls
//! `raise_exception(...)`. We strip the generation tags before compiling and register
//! `raise_exception` on the MiniJinja environment.

use std::collections::BTreeMap;
use std::io;

use minijinja::{context, Environment, Error, ErrorKind, Value};

use crate::gguf::GgufFile;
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
        Self::from_source(raw)
    }

    pub fn from_source(raw: &str) -> io::Result<Self> {
        let cleaned = strip_hf_generation_tags(raw);
        let mut env = Environment::new();
        env.add_function("raise_exception", |msg: String| -> Result<String, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, msg))
        });
        env.add_template_owned("chat".to_string(), cleaned)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("chat_template compile error: {e}")))?;
        Ok(Self { env })
    }

    /// Renders `messages` through Inkling-2's Jinja2 chat template.
    /// `reasoning_effort` defaults to `None` (which lets the template use its built-in default `0.9`).
    pub fn render(
        &self,
        messages: &[ChatMessage],
        reasoning_effort: Option<f32>,
    ) -> io::Result<String> {
        let tmpl = self.env.get_template("chat").map_err(|e| {
            io::Error::new(io::ErrorKind::Other, format!("Missing compiled chat template: {e}"))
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
            )),
            None => tmpl.render(context!(
                messages => msg_values,
                add_generation_prompt => true,
            )),
        }
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("chat_template render error: {e}")))?;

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
    /// Default stop criteria for Inkling-2:
    /// - `eos_token_id` (`200006` `<|content_model_end_sampling|>`)
    /// - `eot_token_id` if present and distinct from `<|end_message|>`
    /// - Plus any user-supplied stop strings.
    ///
    /// Note: `<|end_message|>` (`200010`) is intentionally NOT a stop token because Inkling-2
    /// emits `<|message_model|><|content_thinking|>...<|end_message|>` before starting the
    /// final answer `<|message_model|><|content_text|>...<|end_message|><|content_model_end_sampling|>`.
    pub fn default_for_tokenizer(tok: &Tokenizer, stop_strings: Vec<String>) -> Self {
        let mut stop_token_ids = vec![tok.eos_token_id];
        let end_msg_id = tok.token_id("<|end_message|>");
        if tok.eot_token_id != tok.eos_token_id && Some(tok.eot_token_id) != end_msg_id {
            stop_token_ids.push(tok.eot_token_id);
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

/// Formats Inkling-2's streamed chat tokens cleanly for terminal display:
/// strips `<|message_model|>`, `<|content_thinking|>`, `<|content_text|>`, and `<|end_message|>`,
/// renders thinking dimmed (or hides it with `hide_thinking`), and always resets ANSI state.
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
            "<|content_thinking|>" => {
                self.section = StreamSection::Thinking;
                if !self.hide_thinking {
                    write!(w, "\x1b[2m[Thinking]\n")?;
                    self.printed_thinking_header = true;
                    self.thinking_active_ansi = true;
                    w.flush()?;
                }
                Ok(())
            }
            "<|content_text|>" => {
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

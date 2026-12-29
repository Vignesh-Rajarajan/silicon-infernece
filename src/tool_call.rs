//! Picks the tool calls out of a streamed reply, in the two forms the supported models write:
//! Qwen's `<tool_call><function=…><parameter=…>` and Inkling's `<|content_invoke_tool_json|>`.

use serde_json::{Map, Value};

use crate::stream::StreamEvent;

const QWEN_OPEN: &str = "<tool_call>";
const QWEN_CLOSE: &str = "</tool_call>";
const INKLING_MESSAGE: &str = "<|message_model|>";
const INKLING_OPEN: &str = "<|content_invoke_tool_json|>";
const INKLING_CLOSE: &str = "<|end_message|>";

#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub name: String,
    /// A JSON object, as OpenAI sends it: in a string.
    pub arguments: String,
}

/// What the reply turned out to hold.
#[derive(Debug, Clone, PartialEq)]
pub enum Part {
    Reasoning(String),
    Answer(String),
    Call(ToolCall),
}

enum State {
    Text,
    /// Between Inkling's message marker and its content tag, where a tool's name goes.
    Header(String),
    Qwen(String),
    Inkling(String),
}

pub struct ToolCallParser {
    state: State,
    /// The request's `tools`, for the parameter types.
    tools: Value,
    calls: usize,
}

impl ToolCallParser {
    pub fn new(tools: Value) -> Self {
        Self { state: State::Text, tools, calls: 0 }
    }

    /// Takes one decoded piece and what the channel parser made of it.
    pub fn push(&mut self, piece: &str, event: StreamEvent<'_>) -> Vec<Part> {
        match std::mem::replace(&mut self.state, State::Text) {
            State::Qwen(mut body) if piece == QWEN_CLOSE => {
                let call = parse_qwen(&body, &self.tools);
                body.insert_str(0, QWEN_OPEN);
                body.push_str(QWEN_CLOSE);
                self.close(call, body)
            }
            State::Qwen(mut body) => {
                body.push_str(piece);
                self.state = State::Qwen(body);
                Vec::new()
            }
            State::Inkling(body) if piece == INKLING_CLOSE => {
                let call = parse_inkling(&body);
                self.close(call, body)
            }
            State::Inkling(mut body) => {
                body.push_str(piece);
                self.state = State::Inkling(body);
                Vec::new()
            }
            State::Header(_) if piece == INKLING_OPEN => {
                self.state = State::Inkling(String::new());
                Vec::new()
            }
            State::Header(mut name) => match event {
                StreamEvent::Answer(text) => {
                    name.push_str(text);
                    self.state = State::Header(name);
                    Vec::new()
                }
                // Another tag: this was an ordinary message.
                _ => {
                    let mut parts = self.text(name);
                    parts.extend(self.event(piece, event));
                    parts
                }
            },
            State::Text => self.event(piece, event),
        }
    }

    /// Whatever is still held when the reply ends: an unfinished call is ordinary text.
    pub fn finish(&mut self) -> Vec<Part> {
        match std::mem::replace(&mut self.state, State::Text) {
            State::Text => Vec::new(),
            State::Header(held) | State::Inkling(held) => self.text(held),
            State::Qwen(body) => self.text(format!("{QWEN_OPEN}{body}")),
        }
    }

    /// A piece that is outside any call.
    fn event(&mut self, piece: &str, event: StreamEvent<'_>) -> Vec<Part> {
        if piece == INKLING_MESSAGE {
            self.state = State::Header(String::new());
            return Vec::new();
        }
        match event {
            StreamEvent::Answer(QWEN_OPEN) => {
                self.state = State::Qwen(String::new());
                Vec::new()
            }
            StreamEvent::Answer(INKLING_OPEN) => {
                self.state = State::Inkling(String::new());
                Vec::new()
            }
            StreamEvent::Answer(text) => self.text(text.to_string()),
            StreamEvent::Reasoning(text) => vec![Part::Reasoning(text.to_string())],
            _ => Vec::new(),
        }
    }

    /// Answer text. The line breaks the model puts between calls are not part of the answer.
    fn text(&self, text: String) -> Vec<Part> {
        if text.is_empty() || (self.calls > 0 && text.trim().is_empty()) {
            Vec::new()
        } else {
            vec![Part::Answer(text)]
        }
    }

    fn close(&mut self, call: Option<ToolCall>, raw: String) -> Vec<Part> {
        match call {
            Some(call) => {
                self.calls += 1;
                vec![Part::Call(call)]
            }
            None => self.text(raw),
        }
    }
}

/// `<function=NAME>`, then `<parameter=KEY>\nVALUE\n</parameter>` for each argument.
fn parse_qwen(body: &str, tools: &Value) -> Option<ToolCall> {
    let inner = body.trim().strip_prefix("<function=")?.strip_suffix("</function>")?;
    let (name, mut rest) = inner.split_once('>')?;
    let name = name.trim();
    let schema = parameters_of(tools, name);
    let mut arguments = Map::new();
    loop {
        rest = rest.trim_start();
        if rest.is_empty() {
            break;
        }
        let (key, after) = rest.strip_prefix("<parameter=")?.split_once('>')?;
        let (value, after) = after.split_once("</parameter>")?;
        let value = value.strip_prefix('\n').unwrap_or(value);
        let value = value.strip_suffix('\n').unwrap_or(value);
        arguments.insert(key.to_string(), typed(value, schema.and_then(|s| s.get(key))));
        rest = after;
    }
    (!name.is_empty()).then(|| ToolCall {
        name: name.to_string(),
        arguments: Value::Object(arguments).to_string(),
    })
}

fn parameters_of<'a>(tools: &'a Value, name: &str) -> Option<&'a Value> {
    tools.as_array()?.iter().find_map(|tool| {
        let function = tool.get("function").unwrap_or(tool);
        (function.get("name")?.as_str()? == name).then(|| function.get("parameters")?.get("properties"))?
    })
}

/// The model writes every value as bare text, so the schema says whether it is a string.
fn typed(value: &str, schema: Option<&Value>) -> Value {
    let string = schema.and_then(|s| s.get("type")).and_then(Value::as_str) == Some("string");
    let parsed = if string { None } else { serde_json::from_str(value).ok() };
    parsed.unwrap_or_else(|| Value::from(value))
}

/// `{"name": …, "args": {…}}`.
fn parse_inkling(body: &str) -> Option<ToolCall> {
    let call: Value = serde_json::from_str(body.trim()).ok()?;
    Some(ToolCall {
        name: call.get("name")?.as_str()?.to_string(),
        arguments: call.get("args").filter(|a| a.is_object())?.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stream::ChannelParser;
    use serde_json::json;

    fn run(pieces: &[&str]) -> Vec<Part> {
        let tools = json!([{ "type": "function", "function": { "name": "add", "parameters": { "type": "object",
            "properties": { "a": { "type": "integer" }, "note": { "type": "string" } } } } }]);
        let (mut channel, mut calls) = (ChannelParser::new(), ToolCallParser::new(tools));
        let mut parts: Vec<Part> = pieces.iter().flat_map(|p| calls.push(p, channel.push(p))).collect();
        parts.extend(calls.finish());
        parts
    }

    fn call(arguments: &str) -> Part {
        Part::Call(ToolCall { name: "add".into(), arguments: arguments.into() })
    }

    fn answer(s: &str) -> Part {
        Part::Answer(s.into())
    }

    #[test]
    fn qwen_calls_are_typed_by_the_schema() {
        let one = ["<tool_call>", "\n<function=add>\n<parameter=a>\n", "2", "\n</parameter>\n<parameter=note>\n",
            "17", "\n</parameter>\n</function>\n", "</tool_call>"];
        let mut pieces = vec!["<think>", "hm", "</think>", "\n\n", "Adding."];
        pieces.extend(one);
        pieces.push("\n");
        pieces.extend(one);
        let expected = r#"{"a":2,"note":"17"}"#;
        assert_eq!(run(&pieces), [Part::Reasoning("hm".into()), answer("Adding."), call(expected), call(expected)]);
    }

    #[test]
    fn a_call_inside_thinking_stays_reasoning() {
        let parts = run(&["<think>", "<tool_call>", "</think>"]);
        assert_eq!(parts, [Part::Reasoning("<tool_call>".into())]);
    }

    #[test]
    fn a_broken_or_unfinished_call_is_returned_as_text() {
        assert_eq!(run(&["<tool_call>", "nonsense", "</tool_call>"]), [answer("<tool_call>nonsense</tool_call>")]);
        assert_eq!(run(&["<tool_call>", "\n<function=add>"]), [answer("<tool_call>\n<function=add>")]);
    }

    #[test]
    fn inkling_call_drops_the_name_header() {
        let parts = run(&["<|message_model|>", "add", "<|content_invoke_tool_json|>",
            r#"{"name":"add","args":{"a":1}}"#, "<|end_message|>"]);
        assert_eq!(parts, [call(r#"{"a":1}"#)]);
        let parts = run(&["<|message_model|>", "<|content_text|>", "Hi", "<|end_message|>"]);
        assert_eq!(parts, [answer("Hi")]);
    }
}

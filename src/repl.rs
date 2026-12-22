//! REPL input, and the conversation the GGUF REPL keeps between turns.

use crate::chat::{ends_in_open_think, ChatMessage};

/// One line typed at a REPL prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplInput<'a> {
    Empty,
    Exit,
    Clear,
    ToggleThinking,
    Effort(Option<&'a str>),
    /// An unrecognized `/command`; holds the command word.
    Unknown(&'a str),
    Message(&'a str),
}

impl<'a> ReplInput<'a> {
    pub fn parse(line: &'a str) -> Self {
        let line = line.trim();
        if line.is_empty() {
            return Self::Empty;
        }
        if !line.starts_with('/') {
            return Self::Message(line);
        }
        let (cmd, arg) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        let arg = arg.trim();
        match cmd {
            "/exit" | "/quit" => Self::Exit,
            "/clear" | "/reset" => Self::Clear,
            "/thinking" => Self::ToggleThinking,
            "/effort" => Self::Effort((!arg.is_empty()).then_some(arg)),
            _ => Self::Unknown(cmd),
        }
    }
}

/// What the GGUF REPL remembers between turns.
#[derive(Debug, Clone)]
pub enum Conversation {
    /// Every turn re-renders all of it.
    Transcript(Vec<ChatMessage>),
    /// Inkling: the KV cache is only ever appended to.
    Incremental { phase: Phase },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Phase {
    /// Nothing sent yet: the first turn renders the template.
    Fresh,
    /// `tail` closes the last reply and still has to be fed to the model.
    Open { tail: Vec<u32> },
}

/// What a turn feeds the model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TurnPrompt {
    /// The whole conversation; a cached prefix may be reused.
    Full(Vec<u32>),
    /// Only what follows the cached tokens.
    Append(Vec<u32>),
}

/// A prepared message. Dropping it leaves the conversation as it was.
#[derive(Debug, Clone)]
pub struct Turn {
    pub prompt: TurnPrompt,
    /// The rendered prompt leaves `<think>` open.
    pub open_think: bool,
    user: ChatMessage,
}

impl Conversation {
    pub fn new(incremental: bool, system: Option<&str>) -> Self {
        if incremental {
            Self::Incremental {
                phase: Phase::Fresh,
            }
        } else {
            Self::Transcript(system.map(ChatMessage::system).into_iter().collect())
        }
    }

    /// `render` applies the chat template. `encode` tokenizes a rendered prompt; its flag says
    /// whether it is a full one (which gets the BOS treatment).
    pub fn prepare<E>(
        &self,
        system: Option<&str>,
        input: &str,
        render: impl FnOnce(&[ChatMessage]) -> Result<String, E>,
        encode: impl FnOnce(&str, bool) -> Vec<u32>,
    ) -> Result<Turn, E> {
        let user = ChatMessage::user(input);
        let mut open_think = false;
        let prompt = match self {
            Self::Transcript(messages) => {
                let mut messages = messages.clone();
                messages.push(user.clone());
                let rendered = render(&messages)?;
                open_think = ends_in_open_think(&rendered);
                TurnPrompt::Full(encode(&rendered, true))
            }
            Self::Incremental {
                phase: Phase::Fresh,
            } => {
                let mut messages: Vec<ChatMessage> =
                    system.map(ChatMessage::system).into_iter().collect();
                messages.push(user.clone());
                TurnPrompt::Append(encode(&render(&messages)?, false))
            }
            Self::Incremental {
                phase: Phase::Open { tail },
            } => {
                let mut ids = tail.clone();
                ids.extend(encode(
                    &format!("<|message_user|><|content_text|>{input}<|end_message|>"),
                    false,
                ));
                TurnPrompt::Append(ids)
            }
        };
        Ok(Turn {
            prompt,
            open_think,
            user,
        })
    }

    /// Records a turn the model has answered. A transcript keeps `reply`; Inkling keeps `tail`.
    pub fn commit(&mut self, turn: Turn, reply: ChatMessage, tail: Vec<u32>) {
        match self {
            Self::Transcript(messages) => messages.extend([turn.user, reply]),
            Self::Incremental { phase } => *phase = Phase::Open { tail },
        }
    }
}

/// Tokens the next Inkling turn must feed first: the sampled token that never was, then the
/// end-of-message marker unless the model emitted it last.
pub fn inkling_tail(pending: Option<u32>, last: Option<u32>, end_message: Option<u32>) -> Vec<u32> {
    let mut tail: Vec<u32> = pending.into_iter().collect();
    tail.extend(end_message.filter(|&id| last != Some(id)));
    tail
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::convert::Infallible;

    fn prepare(conversation: &Conversation, input: &str) -> Turn {
        let render = |messages: &[ChatMessage]| {
            Ok::<_, Infallible>(
                messages
                    .iter()
                    .map(|m| format!("[{}]", m.content))
                    .collect(),
            )
        };
        let encode = |text: &str, full: bool| {
            std::iter::once(full as u32)
                .chain(text.bytes().map(u32::from))
                .collect()
        };
        conversation
            .prepare(Some("s"), input, render, encode)
            .unwrap()
    }

    fn ids(full: bool, text: &str) -> Vec<u32> {
        std::iter::once(full as u32)
            .chain(text.bytes().map(u32::from))
            .collect()
    }

    #[test]
    fn parses_commands_and_messages() {
        use ReplInput::*;
        for (line, want) in [
            ("  ", Empty),
            (" hi /there ", Message("hi /there")),
            ("/exit", Exit),
            ("/quit now", Exit),
            ("/clear", Clear),
            ("/reset", Clear),
            ("/thinking", ToggleThinking),
            ("/effort", Effort(None)),
            ("/effort  0.5 ", Effort(Some("0.5"))),
            ("/bogus x", Unknown("/bogus")),
        ] {
            assert_eq!(ReplInput::parse(line), want, "{line:?}");
        }
    }

    #[test]
    fn a_rejected_turn_keeps_the_inkling_tail() {
        let mut conversation = Conversation::new(true, Some("s"));
        let first = prepare(&conversation, "a");
        assert_eq!(first.prompt, TurnPrompt::Append(ids(false, "[s][a]")));
        conversation.commit(first, ChatMessage::assistant(""), vec![7, 8]);

        let rejected = prepare(&conversation, "too long");
        drop(rejected);
        let next = prepare(&conversation, "b");
        let mut want = vec![7, 8];
        want.extend(ids(
            false,
            "<|message_user|><|content_text|>b<|end_message|>",
        ));
        assert_eq!(next.prompt, TurnPrompt::Append(want));
    }

    #[test]
    fn a_transcript_only_grows_on_commit() {
        let mut conversation = Conversation::new(false, Some("s"));
        drop(prepare(&conversation, "too long"));
        let turn = prepare(&conversation, "a");
        assert_eq!(turn.prompt, TurnPrompt::Full(ids(true, "[s][a]")));
        conversation.commit(turn, ChatMessage::assistant("r"), Vec::new());
        assert_eq!(
            prepare(&conversation, "b").prompt,
            TurnPrompt::Full(ids(true, "[s][a][r][b]"))
        );
    }

    #[test]
    fn the_tail_closes_the_last_reply() {
        assert_eq!(inkling_tail(Some(5), Some(5), Some(9)), [5, 9]);
        assert_eq!(inkling_tail(Some(9), Some(9), Some(9)), [9]);
        assert_eq!(inkling_tail(None, Some(9), Some(9)), Vec::<u32>::new());
        assert_eq!(inkling_tail(None, None, Some(9)), [9]);
        assert_eq!(inkling_tail(Some(5), Some(5), None), [5]);
    }
}

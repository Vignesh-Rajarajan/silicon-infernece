//! Reasoning / answer channel of a streamed reply, tracked from the tag tokens the model emits:
//! Inkling-2 `<|content_thinking|>`, Qwen / DeepSeek `<think>`, Gemma 4 `<|channel>`.

/// Where the next text piece belongs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Channel {
    /// Before any tag, or after a message ended; text here is answer text.
    Idle,
    /// `expect_label` only straight after `<|channel>`: the next piece may be the `thought` label.
    Thinking { expect_label: bool },
    /// `skip_blank` only straight after `</think>`: the blank lines before the answer are dropped.
    Answer { skip_blank: bool },
}

/// What one decoded piece means.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamEvent<'a> {
    None,
    /// Repeats if the opening tag repeats.
    ThinkingStarted,
    AnswerStarted,
    MessageEnded,
    Reasoning(&'a str),
    Answer(&'a str),
}

#[derive(Debug, Clone)]
pub struct ChannelParser {
    channel: Channel,
}

impl Default for ChannelParser {
    fn default() -> Self {
        Self::new()
    }
}

impl ChannelParser {
    pub fn new() -> Self {
        Self {
            channel: Channel::Idle,
        }
    }

    /// For a prompt that already opened `<think>`.
    pub fn in_open_think() -> Self {
        Self {
            channel: Channel::Thinking {
                expect_label: false,
            },
        }
    }

    pub fn push<'a>(&mut self, piece: &'a str) -> StreamEvent<'a> {
        let before = self.channel;
        // Both one-piece flags expire here, whatever the piece is.
        self.channel = match before {
            Channel::Idle => Channel::Idle,
            Channel::Thinking { .. } => Channel::Thinking {
                expect_label: false,
            },
            Channel::Answer { .. } => Channel::Answer { skip_blank: false },
        };
        if before == (Channel::Answer { skip_blank: true }) && piece.trim().is_empty() {
            return StreamEvent::None;
        }
        match piece {
            "<|message_model|>"
            | "<|content_model_end_sampling|>"
            | "<|think|>"
            | "<|turn>"
            | "<turn|>" => StreamEvent::None,
            "<|content_thinking|>" | "<think>" | "<|channel>" => {
                self.channel = Channel::Thinking {
                    expect_label: piece == "<|channel>",
                };
                StreamEvent::ThinkingStarted
            }
            "<|content_text|>" | "</think>" | "<channel|>" => {
                self.channel = Channel::Answer {
                    skip_blank: piece == "</think>",
                };
                StreamEvent::AnswerStarted
            }
            "<|end_message|>" => {
                self.channel = Channel::Idle;
                StreamEvent::MessageEnded
            }
            text => match before {
                Channel::Thinking { expect_label: true } if text.trim() == "thought" => {
                    StreamEvent::None
                }
                Channel::Thinking { .. } => StreamEvent::Reasoning(text),
                Channel::Idle | Channel::Answer { .. } => StreamEvent::Answer(text),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::ChatStreamFormatter;
    use oracle::{OldFormatter, OldRouter, Routed};

    /// Every tag either implementation knows, the channel label, a blank piece and plain text.
    const ALPHABET: [&str; 15] = [
        "<|message_model|>",
        "<|content_model_end_sampling|>",
        "<|think|>",
        "<|turn>",
        "<turn|>",
        "<|content_thinking|>",
        "<think>",
        "<|channel>",
        "<|content_text|>",
        "</think>",
        "<channel|>",
        "<|end_message|>",
        "thought",
        "\n",
        "x",
    ];

    fn for_every_sequence(max_len: u32, mut check: impl FnMut(&[&str])) {
        let mut seq = Vec::with_capacity(max_len as usize);
        for len in 0..=max_len {
            for mut n in 0..ALPHABET.len().pow(len) {
                seq.clear();
                for _ in 0..len {
                    seq.push(ALPHABET[n % ALPHABET.len()]);
                    n /= ALPHABET.len();
                }
                check(&seq);
            }
        }
    }

    fn routed<'a>(event: StreamEvent<'a>) -> Routed<'a> {
        match event {
            StreamEvent::Reasoning(s) => Routed::Reasoning(s),
            StreamEvent::Answer(s) => Routed::Content(s),
            _ => Routed::Skip,
        }
    }

    #[test]
    fn parser_routes_like_the_old_router() {
        for_every_sequence(5, |seq| {
            let (mut new, mut old) = (ChannelParser::new(), OldRouter::new());
            for piece in seq {
                assert_eq!(routed(new.push(piece)), old.route(piece), "{seq:?}");
            }
        });
    }

    #[test]
    fn formatter_prints_like_the_old_formatter() {
        for hide in [false, true] {
            let (mut a, mut b) = (Vec::new(), Vec::new());
            for_every_sequence(5, |seq| {
                a.clear();
                b.clear();
                let mut new = ChatStreamFormatter::new(hide, false);
                let mut old = OldFormatter::new(hide);
                for piece in seq {
                    new.push(piece, &mut a).unwrap();
                    old.push(piece, &mut b).unwrap();
                }
                new.finish(&mut a).unwrap();
                old.finish(&mut b).unwrap();
                assert_eq!(a, b, "hide={hide} {seq:?}");
            });
        }
    }

    #[test]
    fn open_think_matches_an_opening_tag() {
        let mut pushed = ChannelParser::new();
        pushed.push("<think>");
        assert_eq!(pushed.channel, ChannelParser::in_open_think().channel);
    }

    #[test]
    fn only_the_channel_label_thought_is_dropped() {
        let reasoning = |pieces: &[&str]| {
            let mut parser = ChannelParser::new();
            let mut out = String::new();
            for p in pieces {
                if let StreamEvent::Reasoning(s) = parser.push(p) {
                    out.push_str(s);
                }
            }
            out
        };
        assert_eq!(
            reasoning(&["<|channel>", "thought", "\n", "A", " thought"]),
            "\nA thought"
        );
        assert_eq!(reasoning(&["<think>", "thought"]), "thought");
    }

    /// The two implementations this module replaced, kept verbatim.
    mod oracle {
        use std::io;

        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        enum Section {
            Idle,
            Thinking,
            Answer,
        }

        pub struct OldRouter {
            section: Section,
            channel_label: bool,
            after_think: bool,
        }

        #[derive(Debug, PartialEq, Eq)]
        pub enum Routed<'a> {
            Skip,
            Reasoning(&'a str),
            Content(&'a str),
        }

        impl OldRouter {
            pub fn new() -> Self {
                Self {
                    section: Section::Idle,
                    channel_label: false,
                    after_think: false,
                }
            }

            pub fn route<'a>(&mut self, piece: &'a str) -> Routed<'a> {
                let label = std::mem::replace(&mut self.channel_label, piece == "<|channel>");
                if std::mem::replace(&mut self.after_think, piece == "</think>")
                    && piece.trim().is_empty()
                {
                    return Routed::Skip;
                }
                match piece {
                    "<|message_model|>"
                    | "<|content_model_end_sampling|>"
                    | "<|think|>"
                    | "<|turn>"
                    | "<turn|>" => Routed::Skip,
                    "<|content_thinking|>" | "<think>" | "<|channel>" => {
                        self.section = Section::Thinking;
                        Routed::Skip
                    }
                    "<|content_text|>" | "</think>" | "<channel|>" => {
                        self.section = Section::Answer;
                        Routed::Skip
                    }
                    "<|end_message|>" => {
                        self.section = Section::Idle;
                        Routed::Skip
                    }
                    other => match self.section {
                        Section::Thinking => {
                            if label && other.trim() == "thought" {
                                Routed::Skip
                            } else {
                                Routed::Reasoning(other)
                            }
                        }
                        Section::Answer | Section::Idle => Routed::Content(other),
                    },
                }
            }
        }

        pub struct OldFormatter {
            hide_thinking: bool,
            section: Section,
            printed_thinking_header: bool,
            thinking_active_ansi: bool,
            channel_label: bool,
            after_think: bool,
        }

        impl OldFormatter {
            pub fn new(hide_thinking: bool) -> Self {
                Self {
                    hide_thinking,
                    section: Section::Idle,
                    printed_thinking_header: false,
                    thinking_active_ansi: false,
                    channel_label: false,
                    after_think: false,
                }
            }

            pub fn push<W: io::Write>(&mut self, piece: &str, w: &mut W) -> io::Result<()> {
                let label = std::mem::replace(&mut self.channel_label, piece == "<|channel>");
                if std::mem::replace(&mut self.after_think, piece == "</think>")
                    && piece.trim().is_empty()
                {
                    return Ok(());
                }
                match piece {
                    "<|message_model|>"
                    | "<|content_model_end_sampling|>"
                    | "<|think|>"
                    | "<|turn>"
                    | "<turn|>" => Ok(()),
                    "<|content_thinking|>" | "<think>" | "<|channel>" => {
                        self.section = Section::Thinking;
                        if !self.hide_thinking {
                            write!(w, "\x1b[2m[Thinking]\n")?;
                            self.printed_thinking_header = true;
                            self.thinking_active_ansi = true;
                            w.flush()?;
                        }
                        Ok(())
                    }
                    "<|content_text|>" | "</think>" | "<channel|>" => {
                        if self.thinking_active_ansi {
                            write!(w, "\x1b[0m\n\n")?;
                            self.thinking_active_ansi = false;
                        } else if self.printed_thinking_header {
                            write!(w, "\n\n")?;
                        }
                        self.section = Section::Answer;
                        w.flush()
                    }
                    "<|end_message|>" => {
                        if self.thinking_active_ansi {
                            write!(w, "\x1b[0m")?;
                            self.thinking_active_ansi = false;
                        }
                        self.section = Section::Idle;
                        w.flush()
                    }
                    other => {
                        match self.section {
                            Section::Thinking => {
                                if label && other.trim() == "thought" {
                                    return Ok(());
                                }
                                if !self.hide_thinking {
                                    write!(w, "{other}")?;
                                    w.flush()?;
                                }
                            }
                            Section::Answer | Section::Idle => {
                                write!(w, "{other}")?;
                                w.flush()?;
                            }
                        }
                        Ok(())
                    }
                }
            }

            pub fn finish<W: io::Write>(&mut self, w: &mut W) -> io::Result<()> {
                if self.thinking_active_ansi {
                    write!(w, "\x1b[0m")?;
                    self.thinking_active_ansi = false;
                }
                writeln!(w)?;
                w.flush()
            }
        }
    }
}

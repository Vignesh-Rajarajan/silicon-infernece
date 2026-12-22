//! Which one thing a run does, resolved from the mode flags, the model and the backend.

/// The flags that compete to pick a mode. `--repl` and `--serve` also set `chat`.
#[derive(Debug, Clone, Copy, Default)]
pub struct ModeFlags {
    pub check: bool,
    pub bench: bool,
    pub profile: bool,
    pub chat: bool,
    pub repl: bool,
    pub serve: bool,
    pub decide: bool,
    pub raw: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Serve,
    /// `chat` is false for a `.litertlm` REPL under `--raw`: turns stay independent.
    Repl {
        chat: bool,
    },
    /// CPU vs Metal parity, over the decision prompt when `decide`.
    Check {
        decide: bool,
    },
    Decide,
    Generate {
        chat: bool,
        bench: bool,
        profile: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelKind {
    LiteRtLm,
    /// `decision` models score options unless `--raw`.
    Gguf {
        decision: bool,
    },
}

#[derive(Debug, PartialEq, Eq)]
pub struct Resolved {
    pub mode: Mode,
    /// Flags that were given but have no effect in `mode`.
    pub ignored: Vec<&'static str>,
    /// What they lose to, for the warning.
    pub winner: &'static str,
}

/// Precedence: serve, then repl, then decide / check, then plain generation. The error is the
/// message to print before exiting.
pub fn resolve(
    flags: ModeFlags,
    kind: ModelKind,
    backend_is_metal: bool,
) -> Result<Resolved, String> {
    let ModeFlags {
        check,
        bench,
        profile,
        chat,
        repl,
        serve,
        decide,
        raw,
    } = flags;
    let (mode, winner, unused): (Mode, &'static str, Vec<(bool, &'static str)>) = match kind {
        ModelKind::LiteRtLm => {
            let unsupported = [
                (check, "--check"),
                (decide, "--decide"),
                (profile, "--profile"),
                (bench && (repl || serve), "--bench with --repl or --serve"),
            ];
            if let Some((_, flag)) = unsupported.iter().find(|(set, _)| *set) {
                return Err(format!(
                    "error: {flag} is not supported for .litertlm models"
                ));
            }
            if serve {
                (Mode::Serve, "--serve", vec![(repl, "--repl")])
            } else {
                // `--repl` implies `--chat`, so `--raw` has to win there.
                let chat = !raw || (chat && !repl);
                let mode = if repl {
                    Mode::Repl { chat }
                } else {
                    Mode::Generate {
                        chat,
                        bench,
                        profile,
                    }
                };
                (mode, "--repl", Vec::new())
            }
        }
        ModelKind::Gguf { decision } => {
            if !backend_is_metal && (repl || serve) {
                return Err("--repl and --serve currently require --backend metal (macOS)".into());
            }
            let deciding = decide || (!raw && decision);
            let generation_only = [(bench, "--bench"), (profile, "--profile")];
            let mut unused = generation_only.to_vec();
            let (mode, winner) = if serve {
                unused.extend([(repl, "--repl"), (check, "--check"), (decide, "--decide")]);
                (Mode::Serve, "--serve")
            } else if repl {
                unused.extend([(check, "--check"), (decide, "--decide")]);
                (Mode::Repl { chat }, "--repl")
            } else if deciding {
                if check && !backend_is_metal {
                    return Err("--check requires --backend metal".into());
                }
                unused.push((chat, "--chat"));
                if check {
                    (Mode::Check { decide: true }, "--decide")
                } else {
                    (Mode::Decide, "--decide")
                }
            } else if check && backend_is_metal {
                (Mode::Check { decide: false }, "--check")
            } else {
                let mode = Mode::Generate {
                    chat,
                    bench,
                    profile,
                };
                if backend_is_metal {
                    unused.clear();
                } else {
                    unused.push((check, "--check"));
                }
                (mode, "--backend cpu")
            };
            (mode, winner, unused)
        }
    };
    let ignored = unused
        .into_iter()
        .filter(|(set, _)| *set)
        .map(|(_, flag)| flag)
        .collect();
    Ok(Resolved {
        mode,
        ignored,
        winner,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flags(bits: u32) -> ModeFlags {
        let on = |i: u32| bits & (1 << i) != 0;
        ModeFlags {
            check: on(0),
            bench: on(1),
            profile: on(2),
            chat: on(3),
            repl: on(4),
            serve: on(5),
            decide: on(6),
            raw: on(7),
        }
    }

    /// The `if` / `else` chain in `main` that `resolve` replaced.
    fn old(f: ModeFlags, kind: ModelKind, metal: bool) -> Result<Mode, String> {
        let generate = |chat| Mode::Generate {
            chat,
            bench: f.bench,
            profile: f.profile,
        };
        let decision = match kind {
            ModelKind::LiteRtLm => {
                let unsupported = [
                    (f.check, "--check"),
                    (f.decide, "--decide"),
                    (f.profile, "--profile"),
                    (
                        f.bench && (f.repl || f.serve),
                        "--bench with --repl or --serve",
                    ),
                ];
                if let Some((_, flag)) = unsupported.iter().find(|(set, _)| *set) {
                    return Err(format!(
                        "error: {flag} is not supported for .litertlm models"
                    ));
                }
                let chat = !f.raw || (f.chat && !f.repl);
                return Ok(if f.serve {
                    Mode::Serve
                } else if f.repl {
                    Mode::Repl { chat }
                } else {
                    generate(chat)
                });
            }
            ModelKind::Gguf { decision } => decision,
        };
        let mut decide = f.decide;
        if !f.raw && (f.decide || decision) {
            decide = true;
        }
        if metal {
            if f.serve {
                return Ok(Mode::Serve);
            } else if f.repl {
                return Ok(Mode::Repl { chat: f.chat });
            } else if decide {
                if f.check {
                    return Ok(Mode::Check { decide: true });
                }
                return Ok(Mode::Decide);
            } else if f.check {
                return Ok(Mode::Check { decide: false });
            }
            return Ok(generate(f.chat));
        }
        if f.repl || f.serve {
            return Err("--repl and --serve currently require --backend metal (macOS)".into());
        }
        if decide {
            if f.check {
                return Err("--check requires --backend metal".into());
            }
            return Ok(Mode::Decide);
        }
        Ok(generate(f.chat))
    }

    #[test]
    fn every_combination_resolves_as_before() {
        for bits in 0..256 {
            for kind in [
                ModelKind::LiteRtLm,
                ModelKind::Gguf { decision: false },
                ModelKind::Gguf { decision: true },
            ] {
                for metal in [false, true] {
                    let got = resolve(flags(bits), kind, metal).map(|r| r.mode);
                    assert_eq!(
                        got,
                        old(flags(bits), kind, metal),
                        "{:?} {kind:?} metal={metal}",
                        flags(bits)
                    );
                }
            }
        }
    }

    #[test]
    fn losing_flags_are_reported() {
        let ignored = |f: ModeFlags, metal| {
            let r = resolve(f, ModelKind::Gguf { decision: false }, metal).unwrap();
            (r.ignored, r.winner)
        };
        let on = ModeFlags::default();
        let serve = ModeFlags {
            serve: true,
            chat: true,
            bench: true,
            ..on
        };
        assert_eq!(ignored(serve, true), (vec!["--bench"], "--serve"));
        let check = ModeFlags { check: true, ..on };
        assert_eq!(ignored(check, false), (vec!["--check"], "--backend cpu"));
        assert_eq!(ignored(check, true), (vec![], "--check"));
        let bench = ModeFlags {
            bench: true,
            profile: true,
            chat: true,
            ..on
        };
        assert_eq!(ignored(bench, true).0, Vec::<&str>::new());
    }
}

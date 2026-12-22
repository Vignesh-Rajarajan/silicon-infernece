# State machines

One section per piece of state that moves through stages. Run `cargo test --offline --all-targets`
after touching any of them; none of the tests named below needs a model.

## Reasoning / answer channel

`src/stream.rs`, `ChannelParser`. Turns tag tokens into `StreamEvent`s for the terminal formatter
and the HTTP server.

States: `Idle`, `Thinking { expect_label }`, `Answer { skip_blank }`.

| Piece | Next state | Event |
|---|---|---|
| `<\|content_thinking\|>`, `<think>` | `Thinking` | `ThinkingStarted` (again if repeated) |
| `<\|channel>` | `Thinking { expect_label: true }` | `ThinkingStarted` |
| `<\|content_text\|>`, `<channel\|>` | `Answer` | `AnswerStarted` |
| `</think>` | `Answer { skip_blank: true }` | `AnswerStarted` |
| `<\|end_message\|>` | `Idle` | `MessageEnded` |
| `<\|message_model\|>`, `<\|content_model_end_sampling\|>`, `<\|think\|>`, `<\|turn>`, `<turn\|>` | same | `None` |
| text in `Thinking` | `Thinking` | `Reasoning` (`None` for `thought` under `expect_label`) |
| text in `Idle` / `Answer` | same | `Answer` (`None` for a blank piece under `skip_blank`) |

Invariants: `expect_label` and `skip_blank` last exactly one piece, whatever that piece is.

Renderer: `ChatStreamFormatter` in `src/chat.rs` tracks the terminal as `Display`: `Fresh` (no
header), `Dimmed` (ANSI open), `Thought` (header printed, ANSI closed). `finish` closes `Dimmed`.

To change safely: the tests in `src/stream.rs` compare both consumers with the pre-refactor
implementations over every sequence of up to 5 pieces. An intended behaviour change has to be
made in the oracle too.

## Decode loop

`src/generation.rs`, `generate`. Used by both CPU engines, `run_metal`, the Metal REPL, the GGUF
server and Gemma.

Each step: sample, check stop token, check stop string and emit, check `max_tokens`, forward.
It ends with one `FinishReason`:

| Reason | When | API string |
|---|---|---|
| `StopToken` | sampled a stop token (not emitted) | `stop` |
| `StopString` | a stop string completed | `stop` |
| `Length` | `max_tokens` reached | `length` |
| `ContextFull` | `forward` returned `Forward::ContextFull` | `length` |
| `Cancelled` | `on_token` returned `Break` | `length` |

Invariants:
- `StopCheck::BeforeEmit` (CPU) drops the token completing a stop string; `AfterEmit` emits and
  counts it. `Cancelled` is decided before stop strings.
- `Generation::pending` is the last accepted token that never reached the KV cache.
- `forward` owns the context limit and must not run the model when it reports `ContextFull`.
  `run_metal` and the CPU engines allow filling the context exactly; the REPL and the server keep
  one position free; Gemma stops at its 4096 positions.
- The server clamps `max_tokens` to what fits, so a full context usually shows as `Length` there.

To change safely: tests in `src/generation.rs`.

## KV cache session

`src/metal/session.rs`, `MetalSession`: a Metal state plus the tokens in it.

`plan(prompt)` returns `Extend { reused }` (cached is non-empty, strictly shorter than the prompt
and an exact prefix) or `Restart`. It changes nothing; `apply` performs the reset.

Invariants: `state.pos() == cached.len()`, mutated only through `prefill`, `forward` and `reset`.
Bidirectional models break it by design, and `plan` then answers `Restart`. Check the context
limit between `plan` and `apply`, so a refused prompt leaves the cache intact.

To change safely: the `CachePlan` test in `src/metal/session.rs`. Nothing tests the invariant
against a real state.

## GGUF REPL conversation

`src/repl.rs`, `Conversation`, used by `run_metal_repl` in `src/main.rs`.

```mermaid
stateDiagram-v2
    [*] --> Fresh: Inkling
    Fresh --> Open: commit(tail)
    Open --> Open: commit(tail)
    Open --> Fresh: /clear
    [*] --> Transcript: other templates
    Transcript --> Transcript: commit appends user + reply
```

`prepare` borrows the conversation and returns a `Turn`; `commit` records it. Dropping a `Turn`
(context limit, template error) changes nothing. In `Open`, `tail` is what closes the last reply
and has not been fed to the model (`inkling_tail`).

`ReplInput::parse` is shared with the Gemma REPL, which treats a command followed by an argument
as unknown (except `/effort`).

To change safely: tests in `src/repl.rs`.

## HTTP response

`src/server.rs`, `Reply`, one per chat completion, used by both handlers.

```mermaid
stateDiagram-v2
    [*] --> Waiting
    Waiting --> Streaming: start / event (stream)
    Waiting --> Done: finish (JSON) / fail
    Streaming --> Done: finish / fail
    Waiting --> Disconnected: write failed
    Streaming --> Disconnected: write failed
```

Invariants: headers are written once; nothing is written from `Done` or `Disconnected`; `fail`
chooses a status only while `Waiting`, and sends an SSE error event while `Streaming`. A stream
that ends with no tokens still sends the role chunk. The GGUF handler calls `start` after prefill,
the Gemma handler at the first token, so Gemma prefill errors keep a real status.

Request side: `read_http_request` returns `Request`, `Closed` or `Rejected` (already answered).
Sockets have a 10 s read and write timeout, per call rather than per request.

To change safely: the `Reply` tests in `src/server.rs`, which compare exact bytes.

## CLI mode

`src/mode.rs`, `resolve(flags, model kind, backend)`; `main` matches on the result once.

Precedence: `--serve`, `--repl`, decide / `--check`, generate. Flags that lose are returned in
`ignored` and `main` warns about them. `--raw` is a modifier and is never listed.

To change safely: `every_combination_resolves_as_before` in `src/mode.rs` checks all 256 flag
sets for each model kind and backend against a copy of the old `if` / `else` chain.

## Gemma engine

`src/litertlm/gemma4.rs`.

- `Option<PromptImage { outputs, next_soft }>`: `set_image` installs, `clear_image` removes,
  `reset` (start of every `generate`) rewinds `next_soft`, `splice_vision` advances it.
- `AimodelCache`: `probe` answers `Ready` or `Missing` (incomplete counts as missing). Files are
  renamed into place, so presence means complete. Without a `sha256` item it is always `Missing`.

No model-free test covers these two; use the real-model tests in `tests/litertlm.rs`.

## Considered, left alone

- The Metal and CPU state `pos` counters.
- IOSurface lock / unlock, already scoped by `defer` and the `&mut` borrow.
- The `AttnResBank` partial state.
- Independent settings such as `hide_thinking` and `no_think`.

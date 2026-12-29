# silicon-infer

A from-scratch Rust inference engine for GGUF models on Apple Metal and Gemma 4 `.litertlm` bundles on the Apple Neural Engine, built for **Apple Silicon** (developed and tuned on a **16 GB MacBook Air M2**), with zero C++/llama.cpp runtime dependencies.

It ships with a zero-copy `mmap` GGUF loader, **24 GGML quantization kernels** (CPU integer `vec_dot` + Metal SIMD-group / `simdgroup_half8x8` MMA), GPT-2 BPE & SentencePiece tokenizers, an interactive multi-turn REPL, a local OpenAI-compatible HTTP/SSE server, single-pass `--decide` scoring, and parity tooling against `llama.cpp`. It auto-detects architectures from GGUF metadata across **`inkling2_loop`**, **`qwen35`**, bidirectional **`mistral3`** decision models, and standard open Transformers (**Llama 2/3, Qwen 2/2.5/3, Mistral, SmolLM, Phi-3**).

It also runs **Gemma 4 E2B** (text and images) straight from a `.litertlm` bundle: the decoder runs on the Neural Engine through Core AI, and our own TFLite interpreter runs the embedding, mask, RoPE and vision graphs on the CPU.

> For the deep-dive engineering notebook—how we debugged each architecture, hit exact parity against `llama.cpp`, and tuned Metal kernels across Inkling-2, Qwen3.8-27B, Nemotron 3.5 Decision 8B, and Gemma 4 E2B—see [`LEARNINGS.md`](LEARNINGS.md).

---

## Supported models

| model | weights | notes |
|---|---|---|
| `Inkling-2-Mini` (`inkling2_loop`, 26.4B MoE) | `UD-IQ1_S` (7.23 GiB — `IQ1_S`/`Q2_0` experts, `Q6_K`/`Q8_0` attn, `BF16` sinks) | 48-visit looped-core MoE (8 of 128 experts), block depth-residual attention, NoPE short-convs + sinks, F16 ring/global KV, `<\|content_thinking\|>` reasoning |
| `Qwen3.8-27B` (`qwen35`, 27B hybrid SSM) | `UD-IQ2_S` (7.8 GiB — `IQ1_M`/`IQ2_XXS`/`IQ3_S` dense, `Q4_K` LM head) | 64 layers (48 Gated DeltaNet SSM with fixed 144 MB state + 16 gated full-attention layers), partial NeoX/MRoPE, `<think>` reasoning |
| `NVIDIA-Nemotron-3.5-Decision-8B` (`mistral3`, 8B) | `Q5_K_M` (6.06 GiB — `Q5_K`, `Q6_K`, `F32`) | bidirectional (`causal = false`) 34-layer Transformer, YaRN RoPE (16×, 131k ctx) + Q temp scaling, single-pass `--decide` readout at `<SPECIAL_100>` with `<SPECIAL_101>` state separator |
| `Gemma 4 E2B` Skyfall (`.litertlm`, macOS 27+) | Core AI `.aimodel` decoder + TFLite front-end graphs | Neural Engine decode, 4,096-token context (544-slot local ring + global KV cache), image input, `<\|channel>thought` reasoning |
| Standard Transformers (`llama`, `qwen2`, `qwen3`, `mistral`, `smollm`, `phi3`) | Any of 24 GGML quant formats (`F32`..`IQ1_S`, `NVFP4`) | Normal & NeoX RoPE, GQA, SwiGLU, Q/K/V biases, per-head Q/K RMSNorm, sliding window, tied embeddings, GPT-2 BPE & SentencePiece |

## Performance

Measured on one **16 GB Apple M2 MacBook Air** (100 GB/s unified memory, F16 KV cache, zero-copy `mmap` Metal backend).

| | Inkling-2-Mini (`UD-IQ1_S`) | Qwen3.8-27B (`UD-IQ2_S`) | Nemotron-3.5-Decision-8B (`Q5_K_M`) |
|---|---|---|---|
| model size on disk (`mmap` zero-copy) | `7.23 GiB` | `7.8 GiB` | `6.06 GiB` |
| active weights read per decode token | `~2.4 GB` (8/128 experts) | `~8.0 GB` (dense) | single-pass bidirectional (`--decide`) |
| Metal decode (1-cmd-buffer, warm) | **`16.72 tok/s`** (`59.8 ms/tok`) | **`4.49 tok/s`** (`222.6 ms/tok`) | N/A (single-pass readout) |
| sustained memory bandwidth | `40.1 GB/s` (~40% M2 peak) | `36.0 GB/s` (~36% M2 peak) | — |
| Metal prefill / bidirectional pass (GPU) | `~46 tok/s` (100 tok) / `0.56 s` (22 tok) | **`30.5 tok/s`** (95 tok) / `1.06 s` (18 tok) | **`1.70 s`** GPU (155-tok `--decide`, ~91 tok/s) |
| cold first-commit wall TTFT (`mmap` wiring) | `~7.9 s` (25 tok) | `~10.5 s` (26 tok) | `~8.7–9.3 s` (141 tok) |
| CPU (8 threads, `--emu` integer `vec_dot`) | `~2.46 tok/s` | — | supported (`--backend cpu --decide`) |
| parity vs. CPU / `llama.cpp` | **32/32 greedy**, `logits_cos = 1.000000` | **4/4 greedy**, `logits_cos = 1.000000` | **141/141 tok**, `logits_cos = 1.000000`, `~1e-6` prob vs `libllama` |

### Long context (Metal, M2, ~2,000-token prompt)

| Model | Decode per token, before -> after the block attention kernels |
|---|---|
| Qwen3.5-0.8B | 25 -> 13 ms |
| Inkling-2-Mini | 118 -> 82 ms |
| Qwen3.8-27B | about 3-9% faster (attention 38 -> 9 ms) |

Single runs; see `LEARNINGS.md`, Stage 16. The table above was measured before these kernels.

### Gemma 4 E2B (`.litertlm`, Neural Engine)

Same machine, with the `.aimodel` already cached:

| | Gemma 4 E2B Skyfall |
|---|---|
| decode | **`~46 tok/s`** (`~21 ms/tok`; 100-token runs) |
| prefill | `~2,800 tok/s` (3,000-token prompt) |
| image encode (CPU) | `~2.6 s` |
| peak memory | `0.52 GB` (short text run), `1.8–2.1 GB` with an image |
| first load on a Mac | `~30–40 s` once, while Core AI compiles the decoder |

> **First-commit warmup note:** On the very first GPU commit in a process, macOS wires the 16 KB pages of the zero-copy `mmap` buffer into GPU page tables (~6–10 s one-time cost). In `--repl` and `--serve` modes a warm-up pass pays it at startup, not on the first request; every subsequent turn runs at full GPU speed.

---

## Requirements

- **Rust** (stable toolchain, edition 2021)
- **macOS on Apple Silicon** (M1/M2/M3/M4) for `--backend metal`
  - Works with Xcode Command Line Tools alone: `build.rs` tries AOT `xcrun metal` compilation first and falls back seamlessly to runtime `newLibraryWithSource` (~150 ms).
  - `.litertlm` models also need macOS 27+ and a Swift toolchain with the Core AI SDK, because `build.rs` compiles `swift/`. Without it, GGUF models still work and `.litertlm` loading returns an error.
  - CPU execution (`--backend cpu`) builds and runs on any platform.
- A supported GGUF model file (`inkling2_loop`, `llama`, `qwen2`, `qwen3`, `qwen35`, `mistral`, `mistral3`, `smollm`, or `phi3`).
- Optional: a Gemma 4 E2B `.litertlm` bundle (Skyfall / Core AI 4k) on macOS 27+ for native Apple Neural Engine decode. Skyfall itself runs this file with LiteRT-LM (`--backend=npu --vision-backend=gpu --audio-backend=cpu`, 4096 tokens); `silicon-infer` loads the same container directly through Core AI + TFLite front-ends.

---

## Quick Start

### 1. Configure your model path

`silicon-infer` resolves configuration in strict priority order:

**CLI flags > `SILICON_INFER_*` environment variables > JSON config file > built-in defaults**

*(Legacy `INKLING_*` environment variables and `inkling.json` are still accepted as lower-priority fallbacks for backwards compatibility.)*

Config files are discovered automatically in this order:
1. `-c` / `--config <path>`
2. `$SILICON_INFER_CONFIG`
3. `./silicon-infer.json` *(gitignored)*
4. `$XDG_CONFIG_HOME/silicon-infer/config.json` (or `~/.config/silicon-infer/config.json`)

The easiest setup for local development is copying the example config:

```bash
cp silicon-infer.example.json silicon-infer.json
# Edit "model_path" in silicon-infer.json to point to your GGUF file (supports ~/...)
```

Or pass it via environment variable or CLI flag:

```bash
export SILICON_INFER_MODEL=/path/to/model.gguf
# or pass `-m /path/to/model.gguf` to any command
```

### 2. Build

```bash
cargo build --release
```

### 3. Run

#### Interactive multi-turn chat (REPL)
Keeps the model and KV cache resident in Metal memory across turns:

```bash
cargo run --release -- --repl
# Optional flags: --hide-thinking, --effort 0.5, --ctx-size 8192, --system "You are helpful."
```

REPL slash commands: `/clear` (reset KV cache), `/thinking` (toggle thinking display), `/effort <f|level>`, `/exit`. If a reply stops at `--max-tokens` or the context limit, the REPL says so.

#### Speculative decoding (Metal, qwen35)

```sh
silicon-infer -m <target.gguf> --draft-model <small.gguf> --backend metal --repl
```

`--draft-model` works for one-off prompts, `--repl` and `--serve`. A small model drafts up to 7 tokens and the target checks them in one pass, fewer or none while the draft is often wrong (`--no-draft-adaptive` to always draft). The draft must share the target's vocabulary.

| Flag | Default | Effect |
|---|---|---|
| `--draft-tokens <k>` | `7` | Draft tokens per round, 0 to 15 (0 decodes plainly) |
| `--no-draft-adaptive` | off | Draft `k` tokens every round |
| `--draft-ngram <n>` | off | Draft by copying what followed the last `n` tokens; works without `--draft-model` |

On an M2 with Qwen3.8-27B and a Qwen3.5-0.8B draft, completing code given in the prompt was about 2.3x faster (single-shot eval), writing new code from a one-line request only 1.15x, factual text about the same, and **creative writing slower** (0.77-0.95x): leave the draft off for prose. Greedy output matched plain decoding except at near-ties and in long runs of repeated tokens.

#### OpenAI-compatible HTTP server (`--serve`)
Starts a zero-dependency local server with SSE streaming, `reasoning_content` separation, and exact token-prefix KV cache reuse. On `qwen35`, a follow-up that drops `reasoning_content` or edits the last message rewinds to a snapshot and re-reads only what changed (also in `--repl`; switching conversations re-reads everything unless `--cache-slots` keeps more than one):

```bash
cargo run --release -- --serve --host 127.0.0.1 --port 8080
```

Endpoints:
- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions` (`"stream": true` SSE or `"stream": false` JSON)

Example request:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Inkling-2-Mini",
    "messages": [{"role": "user", "content": "Explain unified memory in two sentences."}],
    "temperature": 0.7,
    "stream": false
  }'
```

##### Request options (Metal server)

| Field | Notes |
|---|---|
| `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `stop`, `max_tokens` | As usual |
| `repetition_penalty`, `frequency_penalty`, `presence_penalty` | The last two count only the reply; -2 to 2 |
| `tools`, `tool_choice` | `auto` or `none`. Qwen 3.5/3.8 and Inkling; calls come back as `tool_calls`, results go in `role: "tool"` messages |
| `response_format` | `json_object` or `json_schema` |

`response_format` forces the reply to be JSON of that shape, after any thinking. The model is not shown the schema, so say what you want in the prompt too. Supported keywords: `type` (a single one), `properties`, `required`, `additionalProperties` (true or false), `items`, `enum`, `const`; others are refused. An object with `properties` gets only those keys. It can't be combined with `tools`, it decodes without the draft model, and a reply cut off by `max_tokens` (`finish_reason: "length"`) is incomplete JSON: arrays have no length limit, so allow room.

`--cache-slots <n>` (default 1) keeps `n` conversations cached. Each slot holds its own KV cache and snapshots (on the 27B at 4K context, roughly 0.4 to 0.7 GB), so 2 or 3 is the practical limit on 16 GB.

#### Gemma 4 E2B `.litertlm` (Core AI / ANE)
Same Skyfall bundle, native path (no LiteRT-LM dylibs). First load specializes the decoder for this Mac (~30–40 s) and caches the `.aimodel` under `~/Library/Caches/silicon-infer/coreai/`.

```bash
cargo run --release -- -m /path/to/gemma-4-E2B-skyfall_coreai_4k.litertlm \
  --chat --greedy --hide-thinking -p "What is the capital of France?"

# Optional screenshot / UI grounding
cargo run --release -- -m /path/to/gemma-4-E2B-skyfall_coreai_4k.litertlm \
  --chat --image /path/to/screenshot.png -p "What is on the screen?"
```

`--repl` keeps the conversation (`/clear`, `/thinking`, `/exit`), and `--bench` splits each decode step into front-end, Core AI, and KV update time. `--check`, `--decide`, and `--profile` are GGUF-only.

The vision encoder runs on the CPU (~3 s per image, ~2 GB peak). With `--serve`, `image_url` accepts a base64 `data:` URL, a `file://` URL, or a local path (one image per request); `http(s)` URLs are not fetched.

#### Single-shot completion & chat

```bash
# Raw completion on Metal
cargo run --release -- --backend metal --greedy -n 64 "The capital of France is"

# Single-turn chat rendered via GGUF tokenizer.chat_template
cargo run --release -- --backend metal --chat --effort 0.0 -n 512 "What is the capital of France?"

# CPU execution with GGML-exact integer kernels
cargo run --release -- --backend cpu --emu --greedy -n 32 "The capital of France is"
```

#### Single-pass decision scoring (`--decide`)
Auto-enabled for decision checkpoints (e.g. `NVIDIA-Nemotron-3.5-Decision-8B`) unless `--raw` is passed. On macOS these models run on Metal by default; pass `--backend cpu` to override:

```bash
cargo run --release -- \
  -m /path/to/NVIDIA-Nemotron-3.5-Decision-8B-Q5_K_M.gguf \
  --backend metal --decide \
  --state "The capital of France is Paris." \
  --question "What is the capital of France?" \
  --options "Paris,London,Berlin" --json
```

#### Parity check, benchmarking & GPU profiling

```bash
# Side-by-side CPU f32 vs Metal check (every visit + 32 greedy tokens + chunked prefill)
cargo run --release -- --backend metal --check

# Per-token latency, GPU time, bytes read, GB/s, and p50/p95 summary
cargo run --release -- --backend metal --bench --greedy -n 32 "The capital of France is"

# Per-stage hardware GPU profile (64-token prefill chunk + 1 warm decode token)
cargo run --release -- --backend metal --profile -n 2
```

> Running on M2 Pro/Max, M3, or M4? Pass `--peak-bw <GB/s>` (or `SILICON_INFER_PEAK_BW_GBS` / `"peak_bw_gbs"` in `silicon-infer.json`) to calibrate the `% peak` bandwidth column to your chip.

---

## Configuration Reference

All options can be set via CLI flags, `SILICON_INFER_*` environment variables (legacy `INKLING_*` also accepted), or `silicon-infer.json` (see [`silicon-infer.example.json`](silicon-infer.example.json)):

| CLI Flag | Environment Variable | JSON Key | Default | Description |
|---|---|---|---|---|
| `-c, --config <path>` | `SILICON_INFER_CONFIG` | — | auto-lookup | Explicit JSON config file |
| `-m, --model <path>` | `SILICON_INFER_MODEL` | `model_path` | *(required)* | Path to a GGUF or `.litertlm` model (`~/` supported) |
| `--backend <cpu\|metal>` | `SILICON_INFER_BACKEND` | `backend` | `cpu` (`metal` for `--repl`/`--serve`, and for decision models on macOS) | Execution backend |
| `--ctx-size <N>` | `SILICON_INFER_CTX_SIZE` | `ctx_size` | `4096` | Global KV cache context capacity |
| `--peak-bw <GB/s>` | `SILICON_INFER_PEAK_BW_GBS` | `peak_bw_gbs` | `100.0` | Peak memory bandwidth for `--bench` % |
| `--host <addr>` | `SILICON_INFER_HOST` | `host` | `127.0.0.1` | Bind address for `--serve` |
| `--port <N>` | `SILICON_INFER_PORT` | `port` | `8080` | Bind port for `--serve` |
| `--cache-slots <n>` | - | - | `1` | Conversations `--serve` keeps cached |
| `-n, --max-tokens <N>` | `SILICON_INFER_MAX_TOKENS` | `max_tokens` | `64` (`1024` REPL/serve, `32` check) | Maximum tokens to generate |
| `--system <text>` | `SILICON_INFER_SYSTEM` | `system_prompt` | none | Optional system message |
| `--effort <f>` | `SILICON_INFER_EFFORT` | `reasoning_effort` | template default | Reasoning effort: `0.0..0.99` (Inkling) or `low`, `medium`, `high`, `xhigh` (Qwen; its default is `xhigh`) |
| `--temp <f>` | `SILICON_INFER_TEMP` | `temp` | `0.7` | Sampling temperature (`--greedy` overrides) |
| `--top-k <N>` | `SILICON_INFER_TOP_K` | `top_k` | `40` | Top-k cutoff (`0` disables) |
| `--top-p <f>` | `SILICON_INFER_TOP_P` | `top_p` | `0.95` | Top-p nucleus cutoff |
| `--min-p <f>` | `SILICON_INFER_MIN_P` | `min_p` | `0.05` | Min-p cutoff |
| `--rep-penalty <f>` | `SILICON_INFER_REP_PENALTY` | `rep_penalty` | `1.0` | Repetition penalty |
| `--seed <u64>` | `SILICON_INFER_SEED` | `seed` | `42` | PRNG seed |
| `--emu` | `SILICON_INFER_Q8_EMU` | `emu` | `false` | GGML `Q8_K`/`Q8_0`/`BF16` CPU emulation |
| `--hide-thinking` | `SILICON_INFER_HIDE_THINKING` | `hide_thinking` | `false` | Hide thinking blocks in chat/REPL. GGUF models still generate them; on Gemma this also turns thinking off |
| `--no-think` | — | — | off | Turn thinking off, if the chat template supports it (e.g. Qwen). Much faster for short answers |
| `--image <path>` | — | — | none | Image for Gemma 4 `.litertlm` models |
| `--raw-tags` | `SILICON_INFER_RAW_TAGS` | `raw_tags` | `false` | Print raw special chat tags |
| `-r, --ref-dir <dir>` | `SILICON_INFER_REF_DIR` | `ref_dir` | `golden/ref` | Reference dump dir (`compare`/tests) |

---

## Architecture Overview

### Currently Supported Architecture: `inkling2_loop`
Inkling-2-Mini (`inkling2_loop`) is a non-standard looped MoE transformer:
- **Looped execution (24 physical layers → 48 logical visits):** `0..6` prelude, `6..18` looped core × 3 passes (with rank-64 `loop_*_ctrl` controllers), and `18..24` epilogue. Each of the 48 visits owns independent KV and short-conv state.
- **Block Depth Residual Attention (`AttnResBank`):** Freezes residual blocks every 6 visits and attends over past blocks rather than plain residual addition.
- **NoPE + Short Convs + Sinks:** No RoPE. Uses 4-tap causal convolutions (`k_sconv`, `v_sconv`, `attn_post_conv`, `ffn_post_conv`), banded relative position bias, conditional L2 clipping, virtual attention sinks, and a sigmoid output gate.
- **Memory-bounded KV cache (F16):** 40 local visits use fixed-capacity ring buffers (`1,024 + 64` slots for chunked prefill safety); only 8 global visits grow to `ctx_size`.
- **Sparse MoE with SiTU:** 128 experts, sigmoid router with load-balancing bias, top-8 selection, `tanh`-softcapped SiTU activation, and per-expert `.scale` multipliers applied on the fly to keep weights read-only in `mmap`.

### Repository Layout

```text
├── build.rs                     # Concatenates kernels/*.metal; AOT xcrun metal w/ runtime fallback
├── silicon-infer.example.json   # Example runtime configuration file
├── LEARNINGS.md                 # Full engineering & optimization journal
├── LEARNINGS_SPECULATIVE.md     # Speculative decoding and rewind: every try and miss
├── docs/state-machines.md       # Every state machine: states, transitions, invariants, tests
├── kernels/
│   ├── dequant.metal            # 15 GGML decode dot/matvec kernels + embedding lookup
│   ├── ops.metal                # RMSNorm, static/dynamic short-convs, AttnRes, F16 loop ctrl
│   ├── moe.metal                # Zero-readback GPU decode router, fused gate+up, Q2_0 down
│   ├── attention.metal          # Q/K/V/R prep, F16 ring/global KV append, block and tiled attention
│   └── prefill.metal            # simdgroup_half8x8 GEMM (64-row × 32-token tiles), zero-atomic bucketed MoE, causal attn
├── src/
│   ├── main.rs                  # CLI, REPL, --check, --bench, --profile
│   ├── mode.rs / repl.rs        # CLI mode resolution; REPL input and conversation state
│   ├── stream.rs                # Splits a reply into reasoning and answer from its tags
│   ├── generation.rs            # The decode loop shared by every backend, and FinishReason
│   ├── server.rs                # Zero-dep OpenAI-compatible HTTP/SSE server + prefix KV reuse
│   ├── speculative.rs           # Draft / verify / rollback loop, adaptive draft length, n-grams
│   ├── config.rs                # Inkling2Config (GGUF) + RuntimeConfig (CLI/env/JSON)
│   ├── gguf.rs / mmap.rs        # Fast BufReader::seek_relative GGUF parser + zero-copy mmap
│   ├── tokenizer.rs             # GPT-2 byte-level BPE (per-model pre-tokenizer rules) + SentencePiece
│   ├── chat.rs                  # MiniJinja chat_template renderer, StopCriteria, ChatStreamFormatter
│   ├── sampler.rs               # Greedy / temp / top-k / top-p / min-p / penalties
│   ├── engine.rs                # High-level CPU generation loop
│   ├── model/                   # CPU reference forward pass, loop controllers, Ring/Grow KV store
│   ├── ops/                     # CPU attention, MoE, short-conv, RMSNorm
│   ├── quant/                   # 15 GGML formats: dequantizers, Q8_K/Q8_0 act quant, integer vec_dot
│   ├── litertlm/                # .litertlm container, TFLite interpreter, vision, Core AI FFI, Gemma 4 engine
│   ├── metal/                   # MTLDevice/pipelines, buffers, graph; attention.rs, spec.rs, session.rs (rewind)
│   └── bin/                     # compare.rs (diff vs llama.cpp dumps), spec_eval.rs (draft-model eval)
├── swift/                       # Core AI bridge (Neural Engine) and image loading
├── scripts/
│   ├── litert_vision_parity.py  # Compares our vision encoder with Google's LiteRT
│   ├── dump_ref.sh              # Builds & runs tools/dump_ref.c against Homebrew libllama
│   └── generate_oracle.py       # Generates Python gguf.quants dequantization golden vectors
├── tools/dump_ref.c             # CPU-only libllama intermediate tensor & logits dumper
├── evals/specdec/               # Speculative decoding prompts, scripts and results
├── tests/                       # Quant oracle unit tests + 32-token greedy parity tests
└── examples/                    # ggml_oracle, op_oracle, moe_isolate, tensor_types, matvec_bench, attn_bench, verify_bench, litertlm_vision_dump
```

---

## Testing & Verification

```bash
# Run unit tests + quant dequantization tests (all targets)
cargo test --all-targets

# Run full 32-token greedy parity tests against llama.cpp reference dumps
# (generate dumps first with: ./scripts/dump_ref.sh -m $SILICON_INFER_MODEL --greedy 32)
cargo test --release --test decode_parity -- --ignored --nocapture

# Include the Gemma 4 tests that need the real bundle
SILICON_INFER_LITERTLM_MODEL=/path/to/gemma-4-E2B-skyfall_coreai_4k.litertlm \
  cargo test --release --test litertlm

# Diff every layer & logit against llama.cpp CPU
cargo run --release --bin compare -- --emu both

# Inspect tensor types & byte breakdown of any GGUF file
cargo run --release --example tensor_types -- /path/to/model.gguf
```

---

## Model Compatibility & Roadmap

**Supported architectures (CPU + Metal GPU, auto-detected via `general.architecture`):**
- **`inkling2_loop`**: Inkling-2-Mini (48-visit looped core, depth-residual attention, short convolutions, NoPE relative-bias attention, 8-of-128 MoE)
- **Standard RoPE + GQA + SwiGLU Transformers**:
  - `llama` (Llama 2, Llama 3 / 3.1 / 3.2 / 3.3, TinyLlama)
  - `qwen2` (Qwen 2 / 2.5 — NeoX RoPE + Q/K/V biases + sliding window)
  - `qwen3` (Qwen 3 dense — NeoX RoPE + per-head Q/K RMSNorm + non-square `head_dim` + `<think>` tag formatting)
  - `qwen35` (Qwen 3.5 hybrid — Gated DeltaNet layers plus gated full attention, partial NeoX RoPE)
  - `mistral`, `mistral3` (including bidirectional `causal = false`, YaRN RoPE, Q temperature scaling, and NVIDIA Nemotron `--decide`), `smollm`, `phi3`

**Supported `.litertlm` model (Core AI, macOS 27+):**
- **Gemma 4 E2B Skyfall**: `--chat`, `--repl`, `--serve`, `--bench` and image input. Audio and multi-token prediction are not supported.

**Supported GGML quantization formats (24 formats on both CPU & Metal decode + batched GEMM prefill):**
`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_0`, `NVFP4`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`.

**Supported tokenizers & chat formats:**
- GPT-2 byte-level BPE (`tokenizer.ggml.model == "gpt2"`) and SentencePiece (`"llama"` with `▁` space prefix & `<0xXX>` byte fallback)
- Arbitrary HuggingFace Jinja2 `tokenizer.chat_template` via MiniJinja (`bos_token`, `eos_token`, `add_generation_prompt`, `reasoning_effort`), plus clean fallback for base models without a chat template
- Reasoning tag routing in CLI & OpenAI SSE (`<|content_thinking|>` / `<|content_text|>`, `<think>` / `</think>`, and Gemma's `<|channel>thought` / `<channel|>`)

**Not yet supported (clear error on load):**
- Standard MoE architectures (`qwen3moe`, `mixtral`, `deepseek2`)
- Non-SwiGLU / hybrid architectures (`gemma2` / `gemma3`, `mamba`, `rwkv`), and vision encoders in GGUF files

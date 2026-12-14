# inkling-rs

A from-scratch Rust + Apple Metal inference engine for **Inkling-2-Mini** (`inkling2_loop`, 26.4B parameters, 7.23 GiB `UD-IQ1_S` GGUF), built to run locally on a **16 GB MacBook Air M2** with zero C++/llama.cpp runtime dependencies.

It ships with a zero-copy `mmap` GGUF loader, 15 GGML quantization kernels (CPU integer `vec_dot` + Metal SIMD-group / `simdgroup_half8x8` MMA), an interactive multi-turn REPL, a local OpenAI-compatible HTTP/SSE server, and bit-exact parity tooling against `llama.cpp`.

> For the deep-dive engineering notebook—how we debugged the graph, hit 32/32 greedy parity, and profiled our way from `0.19 tok/s` to `16+ tok/s` decode and `46+ tok/s` prefill—see [`LEARNINGS.md`](LEARNINGS.md).

---

## Performance (Apple M2 MacBook Air, 16 GB, 100 GB/s Unified Memory)

| Path | Speed | Notes |
|---|---|---|
| **CPU (8 threads, `--emu`)** | `~2.0–2.5 tok/s` | Row-parallel `rayon` + GGML-exact integer `vec_dot` (`Q8_K` / `Q8_0`) |
| **Metal Decode (1-cmd-buffer)** | **`~16.2–16.6 tok/s`** | `~57–60 ms/tok` GPU, `~41 GB/s` sustained (~41% of M2 Air peak), F16 KV cache |
| **Metal Prefill (64-tok chunk)** | **`~46.5–46.9 tok/s`** | `simdgroup_half8x8` 16×64 GEMM + zero-atomic GPU expert-grouped MoE |
| **Parity vs. `llama.cpp` / CPU** | **32/32 greedy match** | `min_node_cos > 0.9999` across all 48 visits, `logits_cos = 1.000000` |

> **First-commit warmup note:** On the very first GPU commit in a process, macOS wires the ~473,000 16 KB pages of the zero-copy 7.23 GiB `mmap` buffer (~7–12 s one-time cost). In `--repl` and `--serve` modes this is paid once at startup; every subsequent turn runs at full GPU speed.

---

## Requirements

- **Rust** (stable toolchain, edition 2021)
- **macOS on Apple Silicon** (M1/M2/M3/M4) for `--backend metal`
  - Works with Xcode Command Line Tools alone: `build.rs` tries AOT `xcrun metal` compilation first and falls back seamlessly to runtime `newLibraryWithSource` (~150 ms).
  - CPU execution (`--backend cpu`) builds and runs on any platform.
- An **Inkling-2-Mini GGUF** file (e.g., `Inkling-2-Mini-UD-IQ1_S.gguf`).

---

## Quick Start

### 1. Configure your model path

`inkling-rs` resolves configuration in strict priority order:

**CLI flags > `INKLING_*` environment variables > JSON config file > built-in defaults**

Config files are discovered automatically in this order:
1. `-c` / `--config <path>`
2. `$INKLING_CONFIG`
3. `./inkling.json` *(gitignored)*
4. `$XDG_CONFIG_HOME/inkling-rs/config.json` (or `~/.config/inkling-rs/config.json`)

The easiest setup for local development is copying the example config:

```bash
cp inkling.example.json inkling.json
# Edit "model_path" in inkling.json to point to your GGUF file (supports ~/...)
```

Or pass it via environment variable or CLI flag:

```bash
export INKLING_MODEL=/path/to/Inkling-2-Mini-UD-IQ1_S.gguf
# or pass `-m /path/to/Inkling-2-Mini-UD-IQ1_S.gguf` to any command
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

REPL slash commands: `/clear` (reset KV cache), `/thinking` (toggle thinking display), `/effort <0.0..0.99>`, `/exit`.

#### OpenAI-compatible HTTP server (`--serve`)
Starts a zero-dependency local server with SSE streaming, `reasoning_content` separation, and exact token-prefix KV cache reuse:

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

#### Single-shot completion & chat

```bash
# Raw completion on Metal
cargo run --release -- --backend metal --greedy -n 64 "The capital of France is"

# Single-turn chat rendered via GGUF tokenizer.chat_template
cargo run --release -- --backend metal --chat --effort 0.0 -n 512 "What is the capital of France?"

# CPU execution with GGML-exact integer kernels
cargo run --release -- --backend cpu --emu --greedy -n 32 "The capital of France is"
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

> Running on M2 Pro/Max, M3, or M4? Pass `--peak-bw <GB/s>` (or `INKLING_PEAK_BW_GBS` / `"peak_bw_gbs"` in `inkling.json`) to calibrate the `% peak` bandwidth column to your chip.

---

## Configuration Reference

All options can be set via CLI flags, `INKLING_*` environment variables, or `inkling.json` (see [`inkling.example.json`](inkling.example.json)):

| CLI Flag | Environment Variable | JSON Key | Default | Description |
|---|---|---|---|---|
| `-c, --config <path>` | `INKLING_CONFIG` | — | auto-lookup | Explicit JSON config file |
| `-m, --model <path>` | `INKLING_MODEL` | `model_path` | *(required)* | Path to GGUF model (`~/` supported) |
| `--backend <cpu\|metal>` | `INKLING_BACKEND` | `backend` | `cpu` (`metal` for `--repl`/`--serve`) | Execution backend |
| `--ctx-size <N>` | `INKLING_CTX_SIZE` | `ctx_size` | `4096` | Global KV cache context capacity |
| `--peak-bw <GB/s>` | `INKLING_PEAK_BW_GBS` | `peak_bw_gbs` | `100.0` | Peak memory bandwidth for `--bench` % |
| `--host <addr>` | `INKLING_HOST` | `host` | `127.0.0.1` | Bind address for `--serve` |
| `--port <N>` | `INKLING_PORT` | `port` | `8080` | Bind port for `--serve` |
| `-n, --max-tokens <N>` | `INKLING_MAX_TOKENS` | `max_tokens` | `64` (`1024` REPL/serve, `32` check) | Maximum tokens to generate |
| `--system <text>` | `INKLING_SYSTEM` | `system_prompt` | none | Optional system message |
| `--effort <f>` | `INKLING_EFFORT` | `reasoning_effort` | template default | Reasoning effort (`0.0..0.99`) |
| `--temp <f>` | `INKLING_TEMP` | `temp` | `0.7` | Sampling temperature (`--greedy` overrides) |
| `--top-k <N>` | `INKLING_TOP_K` | `top_k` | `40` | Top-k cutoff (`0` disables) |
| `--top-p <f>` | `INKLING_TOP_P` | `top_p` | `0.95` | Top-p nucleus cutoff |
| `--min-p <f>` | `INKLING_MIN_P` | `min_p` | `0.05` | Min-p cutoff |
| `--rep-penalty <f>` | `INKLING_REP_PENALTY` | `rep_penalty` | `1.0` | Repetition penalty |
| `--seed <u64>` | `INKLING_SEED` | `seed` | `42` | PRNG seed |
| `--emu` | `INKLING_Q8_EMU` | `emu` | `false` | GGML `Q8_K`/`Q8_0`/`BF16` CPU emulation |
| `--hide-thinking` | `INKLING_HIDE_THINKING` | `hide_thinking` | `false` | Hide thinking blocks in chat/REPL |
| `--raw-tags` | `INKLING_RAW_TAGS` | `raw_tags` | `false` | Print raw special chat tags |
| `-r, --ref-dir <dir>` | `INKLING_REF_DIR` | `ref_dir` | `golden/ref` | Reference dump dir (`compare`/tests) |

---

## Architecture Overview

### How Inkling-2-Mini Executes
Inkling-2-Mini (`inkling2_loop`) is a non-standard looped MoE transformer:
- **Looped execution (24 physical layers → 48 logical visits):** `0..6` prelude, `6..18` looped core × 3 passes (with rank-64 `loop_*_ctrl` controllers), and `18..24` epilogue. Each of the 48 visits owns independent KV and short-conv state.
- **Block Depth Residual Attention (`AttnResBank`):** Freezes residual blocks every 6 visits and attends over past blocks rather than plain residual addition.
- **NoPE + Short Convs + Sinks:** No RoPE. Uses 4-tap causal convolutions (`k_sconv`, `v_sconv`, `attn_post_conv`, `ffn_post_conv`), banded relative position bias, conditional L2 clipping, virtual attention sinks, and a sigmoid output gate.
- **Memory-bounded KV cache (F16):** 40 local visits use fixed-capacity ring buffers (`1,024 + 64` slots for chunked prefill safety); only 8 global visits grow to `ctx_size`.
- **Sparse MoE with SiTU:** 128 experts, sigmoid router with load-balancing bias, top-8 selection, `tanh`-softcapped SiTU activation, and per-expert `.scale` multipliers applied on the fly to keep weights read-only in `mmap`.

### Repository Layout

```text
├── build.rs                 # Concatenates kernels/*.metal; AOT xcrun metal w/ runtime fallback
├── inkling.example.json     # Example runtime configuration file
├── LEARNINGS.md             # Full engineering & optimization journal
├── kernels/
│   ├── dequant.metal        # 15 GGML decode dot/matvec kernels + embedding lookup
│   ├── ops.metal            # RMSNorm, static/dynamic short-convs, AttnRes, F16 loop ctrl
│   ├── moe.metal            # Zero-readback GPU decode router, fused gate+up, Q2_0 down
│   ├── attention.metal      # Q/K/V/R prep, F16 ring/global KV append, online-softmax + sink
│   └── prefill.metal        # simdgroup_half8x8 16×64 GEMM, zero-atomic bucketed MoE, causal attn
├── src/
│   ├── main.rs              # CLI, REPL, --check, --bench, --profile
│   ├── server.rs            # Zero-dep OpenAI-compatible HTTP/SSE server + prefix KV reuse
│   ├── config.rs            # Inkling2Config (GGUF) + RuntimeConfig (CLI/env/JSON)
│   ├── gguf.rs / mmap.rs    # Fast BufReader::seek_relative GGUF parser + zero-copy mmap
│   ├── tokenizer.rs         # GPT-2 byte-level BPE + atomic special-token splitting
│   ├── chat.rs              # MiniJinja chat_template renderer, StopCriteria, ChatStreamFormatter
│   ├── sampler.rs           # Greedy / temp / top-k / top-p / min-p / repetition penalty
│   ├── engine.rs            # High-level CPU generation loop
│   ├── model/               # CPU reference forward pass, loop controllers, Ring/Grow KV store
│   ├── ops/                 # CPU attention, MoE, short-conv, RMSNorm
│   ├── quant/               # 15 GGML formats: dequantizers, Q8_K/Q8_0 act quant, integer vec_dot
│   ├── metal/               # MTLDevice/pipelines, zero-copy NoCopy buffers, 1-cmd-buffer graph
│   └── bin/compare.rs       # Automated tensor/logits diff harness vs llama.cpp dumps
├── scripts/
│   ├── dump_ref.sh          # Builds & runs tools/dump_ref.c against Homebrew libllama
│   └── generate_oracle.py   # Generates Python gguf.quants dequantization golden vectors
├── tools/dump_ref.c         # CPU-only libllama intermediate tensor & logits dumper
├── tests/                   # Quant oracle unit tests + 32-token greedy parity tests
└── examples/                # ggml_oracle, op_oracle, moe_isolate, tensor_types
```

---

## Testing & Verification

```bash
# Run unit tests + quant dequantization tests (all targets)
cargo test --all-targets

# Run full 32-token greedy parity tests against llama.cpp reference dumps
# (generate dumps first with: ./scripts/dump_ref.sh -m $INKLING_MODEL --greedy 32)
cargo test --release --test decode_parity -- --ignored --nocapture

# Diff every layer & logit against llama.cpp CPU
cargo run --release --bin compare -- --emu both

# Inspect tensor types & byte breakdown of any GGUF file
cargo run --release --example tensor_types -- /path/to/model.gguf
```

---

## Model Compatibility

**Current scope:** `inkling-rs` currently executes the **`inkling2_loop`** architecture only (Inkling-2-Mini). Standard open models such as Llama 3, Qwen 2.5/3, Mistral, Gemma, or DeepSeek will be rejected at load time (`general.architecture != "inkling2_loop"`), because their forward pass uses RoPE + SwiGLU + standard residual blocks rather than Inkling-2's looped core, depth-residual attention, short convolutions, and NoPE relative-bias attention.

**What is reusable if extending to standard open models:**
- Generic GGUF loader (`src/gguf.rs`), zero-copy `mmap` (`src/mmap.rs`), and Metal `newBufferWithBytesNoCopy` binding (`src/metal/buffers.rs`)
- CPU & Metal quantization/GEMM kernels for 15 GGML formats (including `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `F16`, `BF16`)
- Byte-level BPE tokenizer (`src/tokenizer.rs`), sampling (`src/sampler.rs`), and the OpenAI HTTP/SSE server (`src/server.rs`)

Adding Llama/Qwen-family support would primarily require a `ModelArch` abstraction, RoPE + SwiGLU + standard GQA attention kernels, optional `Q4_0`/`Q3_K`/`Q2_K` quant kernels for broader community GGUFs, and template-driven thinking/turn tags.

# Speculative decoding: engineering notebook

Work from 24 December 2026, branch `speculative-decoding` (nothing committed). Companion to `LEARNINGS.md`; the shorter story version is `substack/speculative-decoding-log.md`.

**Status:** faster verification kernel prototyped for one format; draft-verify loop, rollback, CLI flags and eval runner built (section 6).

---

## 0. Setup

| | |
|---|---|
| Machine | MacBook Air `Mac14,2`, Apple M2, 16 GB, fanless |
| OS / toolchain | macOS 27.0.1, rustc 1.100.1, Metal shaders compiled at runtime (`xcrun metal` unavailable) |
| Power | **On battery** for every measurement below (78% down to 73%) |
| Target | `Qwen3.8-27B-UD-IQ2_S.gguf`, 8,422,719,488 bytes |
| Draft | `Qwen3.5-0.8B-Q8_0.gguf`, 811,843,840 bytes, sha256 `0ad885ff...7a6c` (matches Hugging Face `unsloth/Qwen3.5-0.8B-GGUF`) |
| Comparison engine | `llama.cpp` 1.1.1, build 12977, commit 1579b0254 |

**Why this pair:** both are `qwen35` (hybrid DeltaNet + gated attention), with identical token list and merges (checked by hashing both). A draft must share the tokenizer.

**Goal:** draft k tokens (2/4/6/8), verify in one target pass, compare with plain autoregressive decoding on code, factual Q&A and creative writing.

---

## 1. Facts about the models

**27B weight formats** (from the GGUF tensor table). Mostly `IQ2_XXS`, `IQ3_XXS`, `IQ1_S`, `IQ2_XS`, `IQ3_S`, `IQ2_S`, plus smaller amounts of `IQ4_XS`, `Q2_K`, `Q8_0`, `IQ1_M`. LM head is `Q4_K` 5120 x 248320 (715 MB); token embedding is `Q2_K` (417 MB).

`IQ2_XXS` is the largest by bytes (about 2 GB): `ffn_gate`/`ffn_up` 43 tensors 988 MB, `ffn_down` 17 / 391 MB, `attn_qkv` 19 / 257 MB, `attn_gate` 24 / 195 MB, `attn_q` 10 / 162 MB, `ssm_out`/`attn_output` 6 / 49 MB.

**Recurrent state** cannot be truncated: 48 delta layers update it in place. Target: 144 MB DeltaNet state. Draft: 19 MB. Rollback on a rejected draft therefore needs a saved copy (design in the plan, not built).

**`IQ2_XXS` block:** 66 bytes per 256 weights: an f16 scale, then 8 sub-blocks of 8 bytes (4 grid indices + 4 bytes holding 4 x 7-bit signs and a 4-bit sub-scale).

---

## 2. Timeline of failures and what each taught

### F1. MLX could not use the files on disk
The first idea was MLX with "any draft model". MLX cannot run the low-bit GGUF formats. Decision: build in `silicon-infer`.

### F2. The planned fix was based on a wrong theory
- Theory: `gemm_*` uses a 64-row x 32-token threadgroup tile, so 3 tokens pay for 32. Planned `gemm_t8_*` / `gemm_t16_*` tiles.
- Test before building: `matvec_bench verify`. Time was flat from 1 to 16 tokens.
- Lesson: benchmark the assumption before writing the kernel. The tiles were never written.

`cargo run --release --example matvec_bench verify` (ms; `matvec` = one token):

| Type | Shape | matvec | T=1 | T=3 | T=5 | T=7 | T=9 | T=16 | T=32 |
|---|---|---|---|---|---|---|---|---|---|
| IQ2_XXS | 5120x17408 | 2.0 | 2.5 | 2.5 | 2.5 | 2.5 | 2.5 | 2.5 | 3.6 |
| IQ2_XXS | 17408x5120 | 0.6 | 2.7 | 2.7 | 2.7 | 2.7 | 2.7 | 2.7 | 3.8 |
| IQ2_S | 5120x17408 | 0.9 | 2.4 | 2.4 | 2.4 | 2.4 | 2.4 | 2.5 | 3.7 |
| IQ2_S | 17408x5120 | 0.9 | 2.7 | 2.7 | 2.7 | 2.7 | 2.7 | 2.7 | 3.9 |
| IQ3_XXS | 5120x17408 | 0.8 | 2.5 | 2.6 | 2.6 | 2.6 | 2.6 | 2.6 | 3.8 |
| IQ3_XXS | 17408x5120 | 0.8 | 2.8 | 2.8 | 2.7 | 2.8 | 2.9 | 2.8 | 3.9 |
| IQ1_S | 5120x17408 | 1.0 | 2.2 | 2.2 | 2.2 | 2.2 | 2.2 | 2.2 | 3.3 |
| IQ1_S | 17408x5120 | 1.0 | 2.4 | 2.4 | 2.4 | 2.4 | 2.4 | 2.5 | 3.5 |
| IQ2_XS | 5120x17408 | 0.7 | 2.4 | 2.4 | 2.4 | 2.4 | 2.4 | 2.4 | 3.5 |
| IQ2_XS | 17408x5120 | 0.7 | 2.6 | 2.6 | 2.6 | 2.6 | 2.7 | 2.7 | 3.8 |
| Q4_K (LM head) | 5120x248320 | 9.9 | 30.5 | 30.4 | 30.4 | 30.4 | 30.5 | 30.7 | 46.0 |

### F3. Whole-model verification is 3.2x a single step
`cargo run --release --example verify_bench <gguf>`: GPU ms, median of 5, after a 16-token warm-up, arbitrary token ids.

| T | 1 | 2 | 3 | 5 | 7 | 9 | 16 |
|---|---|---|---|---|---|---|---|
| 27B | 227.0 | 730.3 | 732.8 | 736.3 | 741.4 | 745.4 | 769.7 |
| 0.8B | 11.0 | 22.4 | 22.6 | 23.0 | 23.4 | 24.2 | 26.7 |

T>1 uses `prefill`, which runs the LM head for the last token only. A real verify step needs it for every position (about +20 ms from the Q4_K row above).

Break-even estimate at that point, in tokens per round: `(verify + 20 + k*11) / 227` = 3.4 (k=2, most possible 3: impossible), 3.5 (k=4), 3.6 (k=6), 3.7 (k=8).

### F4. `llama.cpp` speculative decoding was slower than no draft
Server flags: `--spec-type draft-simple --spec-draft-n-max 8 --spec-draft-n-min 0 --spec-draft-p-min 0 -ngl 99 -ngld 99 -c 2048 -np 1 --jinja`. Requests: greedy, `max_tokens` 128, `enable_thinking: false`, **one prompt per workload**.

| Prompt | Baseline tok/s | Draft tok/s | Change | Accepted / drafted | "mean len" |
|---|---|---|---|---|---|
| Code | 4.99 | 3.87 | -22% | 77 / 202 (38%) | 3.96 |
| Factual | 4.99 | 3.53 | -29% | 41 / 136 (30%) | 3.41 |
| Creative | 4.96 | 2.51 | -49% | 45 / 318 (14%) | 2.10 |

Prompts:
- code: "Write a Python function that merges overlapping intervals. Include a docstring."
- factual: "Who wrote Pride and Prejudice? Answer, then explain briefly."
- creative: "Write the opening of a short story about a lighthouse keeper who receives a letter."

The first 160 characters of each answer matched the baseline (the rest was not compared).

**Unexplained:** `accepted / (mean len - 1)` gives about 26 / 17 / 41 rounds, and rounds x mean len is less than the tokens generated (103 of 128, 58 of 74, 86 of 128). Some tokens seem to be produced outside draft rounds. Not investigated, so treat "mean len" with care.

**Mistake corrected:** the first "acceptance needed: 75-82%" figures assumed a fixed per-position probability, and were then easy to compare wrongly with `llama.cpp`'s accepted/drafted, which counts every token after a rejection as rejected. Compare tokens per round.

### F5. First multi-vector kernel was slower than the thing it replaced
Idea: the single-token `matvec` layout (one simdgroup = 4 rows, lane = sub-block and block phase), unpack each row's weights once, reuse them for NT token vectors. Three widths: NT = 2, 4, 8.

**Variant A** (first try): scalar `float acc[4*NT]`, array of input pointers, inputs loaded inside the row loop.

```metal
for (uint b = (lane >> 3); b < nb; b += 4u) {
    for (uint r = 0u; r < 4u; ++r) {
        /* unpack row r: half4 wv[8] */
        for (uint t = 0u; t < NT; ++t) {
            device const float4* xv = (device const float4*)(xr[t] + xb);   // re-read per row
            half s = 0.0h;
            for (uint k = 0u; k < 8u; ++k) s += dot(wv[k], half4(xv[k]));
            acc[r * NT + t] += db * float(s);
        }
    }
}
```

Correct but slow (e.g. 17408x5120: NT=2, T=1 about 2.1 ms vs `matvec` 0.65; NT=4, T=4 about 8.6 ms vs `gemm` 2.65).

**Variant B** (kept, this is what is in `kernels/prefill.metal`): read the inputs once per block, before the row loop; `float4 acc[NT]`.

```metal
for (uint b = (lane >> 3); b < nb; b += 4u) {
    half4 xh[8 * NT];                       // this lane's 32 inputs of every token
    for (uint t = 0u; t < NT; ++t) { /* load 8 float4 -> xh[t*8 .. t*8+7] */ }
    for (uint r = 0u; r < 4u; ++r) {
        /* unpack row r: half4 wv[8] */
        for (uint t = 0u; t < NT; ++t) {
            half s = 0.0h;
            for (uint k = 0u; k < 8u; ++k) s += dot(wv[k], xh[t * 8u + k]);
            acc[t][r] += db * float(s);
        }
    }
}
```

**Variant C** (control): B's `float4 acc[NT]`, but inputs loaded inside the row loop again. As slow as A (17408x5120: mv2 T=2 2.69 ms, mv4 T=4 8.69 ms, mv8 T=8 7.33 ms).

**Conclusion:** A vs C vs B isolates the cost. Where inputs are read matters; the accumulator type does not. Re-reading inputs for every row dominated, not unpacking weights. (Inference from timings; no GPU profiler was used.) Why NT=4 and NT=8 stay slow in B is **not proven**; the likely cause is that `xh` (32 or 64 `half4` per thread) no longer fits in registers.

This also weakens the explanation given in F2 that unpacking dominates `gemm_*`. Why `gemm_*` is flat from T=1 to 16 remains unexplained.

### Variant B benchmark
`cargo run --release --example matvec_bench multivec` (best of 5, ms):

**IQ2_XXS 5120x17408** (`matvec` 2.03)

| T | 1 | 2 | 3 | 4 | 5 | 7 | 8 | 9 | 16 |
|---|---|---|---|---|---|---|---|---|---|
| gemm | 3.51 | 2.45 | 2.46 | 2.47 | 2.46 | 2.45 | 2.45 | 2.46 | 2.47 |
| mv2 | 0.94 | 0.94 | 1.84 | 1.84 | 2.74 | 3.64 | 3.64 | 4.54 | 7.26 |
| mv4 | 2.82 | 2.88 | 2.92 | 2.93 | 5.75 | 5.80 | 5.81 | 8.64 | 11.53 |
| mv8 | 6.14 | 6.30 | 6.49 | 6.76 | 7.08 | 7.31 | 7.45 | 15.35 | 17.72 |

**IQ2_XXS 17408x5120** (`matvec` 0.65)

| T | 1 | 2 | 3 | 4 | 5 | 7 | 8 | 9 | 16 |
|---|---|---|---|---|---|---|---|---|---|
| gemm | 2.62 | 2.63 | 2.63 | 2.64 | 2.65 | 2.65 | 2.64 | 2.66 | 2.68 |
| mv2 | 0.92 | 0.92 | 1.79 | 1.78 | 2.66 | 3.52 | 3.53 | 4.40 | 7.01 |
| mv4 | 2.93 | 2.99 | 3.00 | 3.02 | 5.91 | 5.91 | 5.90 | 8.77 | 11.83 |
| mv8 | 6.74 | 7.10 | 7.57 | 7.89 | 8.11 | 8.75 | 9.01 | 18.05 | 21.34 |

**IQ2_XXS 5120x10240** (`matvec` 0.40)

| T | 1 | 2 | 3 | 4 | 5 | 7 | 8 | 9 | 16 |
|---|---|---|---|---|---|---|---|---|---|
| gemm | 1.49 | 1.49 | 1.49 | 1.49 | 1.49 | 1.49 | 1.59 | 1.49 | 1.50 |
| mv2 | 0.56 | 0.56 | 1.08 | 1.08 | 1.62 | 2.14 | 2.15 | 2.68 | 4.28 |
| mv4 | 1.67 | 1.70 | 1.72 | 1.73 | 3.40 | 3.47 | 3.44 | 5.10 | 6.80 |
| mv8 | 3.71 | 3.72 | 3.91 | 3.98 | 4.15 | 4.44 | 4.45 | 9.03 | 10.11 |

Takeaways: **mv2 wins up to T=4** (2.7-2.8x faster than `gemm` at T<=2, about 1.4x at T=3-4) and loses from T=5 (slightly on 5120x17408 and 5120x10240). mv4 and mv8 are never the best choice. The `gemm` 3.51 at the first T=1 cell was 3.16 and 2.44 in other runs: likely first-dispatch noise. `matvec` at 5120x17408 is about 3x slower than at 17408x5120 for the same weight count; unexplained.

### Correctness
- `test_multivec_iq2_xxs_matches_cpu_at_odd_sizes` (`tests/llama_parity.rs`): NT = 2/4/8, T = 1,2,3,4,5,8,9,16, n_out = 1,5,16,17,130, n_in = 1280, with a sentinel check for writes past the end. Worst `|err| / sum|w x|`: 1.15e-4 (NT=2), 1.29e-4 (NT=4), 1.27e-4 (NT=8).
- On the real 27B, batched vs step-by-step last-token logits: cosine 1.000000 / 1.000000 / 0.999999 / 1.000000 at T = 2/3/4/8, same top token each time. (T=8 does not use the new kernel.) Only the last position was compared.

### Whole-model effect
`src/metal/qwen35.rs` `encode_gemm` now uses `multivec2_iq2_xxs` when the tensor is `IQ2_XXS` and T <= 4.

| T | 1 | 2 | 3 | 5 | 7 | 9 | 16 |
|---|---|---|---|---|---|---|---|
| Before | 227.0 | 730.3 | 732.8 | 736.3 | 741.4 | 745.4 | 769.7 |
| After | 225.2 | **589.6** | **673.7** | 736.4 | 743.1 | 747.5 | 768.3 |

A second run gave 225.8 / 588.9 / 673.9. Converting one format (about 2 GB of weights) saved 141 ms at T=2 and 59 ms at T=3.

---

## 3. Where this leaves speculative decoding (ESTIMATE, not measured)

- Only batches of up to 4 tokens benefit, so only **k <= 3** (k=1 is the best case). k = 4/6/8 are unchanged.
- If the other formats and the `Q4_K` LM head get similar kernels, a 2-token batch might reach 300-400 ms. This is a guess: scaling the 141 ms saving linearly by weight bytes gives an impossible number, below one decode step.
- At k=1, break-even tokens per round = `(batch + 11) / 227` = 1.37 to 1.81, out of a possible 2.
- Per-position acceptance derived roughly from F4 (`accepted / (accepted + rounds)`, so it inherits the unexplained round count): code 0.75, factual 0.71, creative 0.52, i.e. 1.75 / 1.71 / 1.52 tokens per round.
- Speedup would then be about **1.1-1.3x in the good case (300 ms)** and **below 1x in the bad case (400 ms)**.
- It needs kernels for about ten formats, plus the loop.

Unexplored: a kernel that keeps inputs in threadgroup memory (could make NT=4/8 work); a smaller or better draft; a target whose formats batch cheaply; drafting from the prompt (no draft model, same verification cost).

---

## 4. What changed on the branch

| File | Change |
|---|---|
| `kernels/prefill.metal` | `multivec{2,4,8}_iq2_xxs` (variant B) |
| `src/metal/device.rs` | register the three pipelines |
| `src/metal/qwen35.rs` | `encode_gemm` uses `multivec2` for `IQ2_XXS`, T <= 4 |
| `tests/llama_parity.rs` | CPU parity test |
| `examples/matvec_bench.rs` | `verify` and `multivec` modes |
| `examples/verify_bench.rs` | new: whole-model batch timing and batch-vs-step check |

Checks run: `cargo test --release` (no failures; 3 tests are `#[ignore]`), `cargo clippy --release --all-targets` (no warning I recognised as new). Not run: `--check` against the CPU on the real models, a decode tok/s comparison via `--bench`.

## 5. Habits worth keeping
1. Time the assumption before building the fix (F2 saved a set of useless kernels).
2. Run the existing tool (`llama.cpp`) on your own models before writing your own version (F4).
3. When a kernel is slow, change one thing at a time; the A / B / C comparison found the cause.
4. A kernel benchmark is not a model benchmark: always re-measure the whole model.

---

## 6. Building the loop

### 6.1 Design
- **`src/speculative.rs`**: the speculator only *decides tokens*. `generation::generate` (unchanged) still applies stop tokens, stop strings, max tokens and context limits; each decided token reaches it as one-hot logits picked by a greedy sampler. So baseline (`k = 0`) and speculative runs end identically by construction.
- **Sampling rule:** draft token d from q; accept with probability min(1, p(d)/q(d)); on rejection sample from max(p - q, 0). Greedy is the special case where p and q are single points. `Sampler::distribution` / `Sampler::draw` were split out of `Sampler::sample` so p and q pass through the same temperature / top-k / top-p / min-p filters.
- **Lag:** when all k are accepted the draft has not seen the last one; it goes in a `backlog` and is fed with `pending` next round.
- **Rollback without re-running the model** (`Qwen35Journal`, `src/metal/qwen35.rs`): at a checkpoint, copy conv + DeltaNet state on the CPU (shared memory). During a batch, copy each delta layer's `mixed`, `alpha`, `beta` into per-layer trace buffers. On rollback restore the copy and replay only conv -> split -> L2 norm -> DeltaNet for the kept tokens. No large weights are read. Full-attention layers only need `pos` moved back.
- `encode_delta` was split into projections + `encode_recurrence` so the replay reuses the same kernels.
- Journal capacity 16 tokens, so k <= 15.
- **Plan deviation:** none in behaviour; perplexity of reference text is computed in the eval binary.

### 6.2 Problems hit while building
| Problem | How found | Fix |
|---|---|---|
| `lib.rs` declared `speculative` before the file existed | build error | wrote the file |
| `MetadataValue` had no `PartialEq`, needed to compare draft and target vocabularies | build error `E0369` | derive `PartialEq` |
| Unused `key_dim` after moving the recurrence out | compiler warning | removed |

Nothing failed at run time: the toy tests and the GPU rollback test passed on their first run. That is luck plus design, not proof the code is bug-free; see what the tests cover below.

### 6.3 Tests
- Toy-model tests (`src/speculative.rs`), logits a hash of the whole sequence so a wrong rollback changes output: greedy equals baseline for k = 1..8 with draft noise 0 / 0.3 / 1.0; counters; stop token, max tokens and context-full match baseline; sampled 3-token joint distribution passes chi-square (40,000 trials, 215 d.o.f., threshold 286) for (k, noise) = (2,0), (2,0.5), (4,1.0).
- GPU test (`check_qwen35_rollback` in `tests/llama_parity.rs`): journaled rows match step-by-step logits, and for every `keep` 0..6 the conv and DeltaNet state matches a fresh run (max relative difference < 2e-2) and so does the next token.

### 6.4 First run on the real models (one factual prompt, 69 tokens, greedy)
| k | tok/s | accepted / drafted | rounds | verify s | draft s | rollback s | output |
|---|---|---|---|---|---|---|---|
| 0 | 4.38 | - | - | 15.6 | - | - | baseline |
| 1 | 2.68 | 29 / 40 | 40 | 24.7 | 0.9 | 0.1 | identical ids |
| 4 | 3.06 | 46 / 108 | 27 | 20.8 | 1.4 | 0.3 | identical ids |

Rollback is cheap (0.1-0.3 s per run). The cost is verification. Reference-text mean log-prob on this prompt: target -2.72, draft -2.85.

CLI check: `--draft-tokens 2` on "Name three primary colours." gave 10 / 10 accepted and 3.99 tok/s (no baseline run for that prompt).

---

## 7. Small eval (24 December 2026)

Run: `caffeinate -i ./target/release/spec_eval <27B> <0.8B> evals/specdec/prompts.jsonl evals/specdec/results.jsonl`, then `python3 -I evals/specdec/report.py evals/specdec/results.jsonl`. 3 prompts per workload, k = 0,1,2,4,6,8, 54 generations, on battery (70% falling to 37%), free memory 17% at one mid-run check.

Prompts: HumanEval/98, /107, /10 ("complete this function, reply with the full function"); three TriviaQA questions; three creative prompts at temperature 0.8 (top-k 40, top-p 0.95, min-p 0.05, seed 42, 200 tokens). Factual and code are greedy. Thinking off. All six creative/0 and creative/2 runs hit the 200-token cap.

### 7.1 Speed and acceptance
| Workload | k | n | tok/s | vs baseline | accepted / drafted | tokens per round | draft s | verify s | rollback s |
|---|---|---|---|---|---|---|---|---|---|
| code | 0 | 3 | 3.16 | 1.00x | - | - | 0.0 | 214.1 | 0.0 |
| code | 1 | 3 | 2.35 | 0.74x | 331/351 (94%) | 1.94 | 13.9 | 273.4 | 0.2 |
| code | 2 | 3 | 2.93 | 0.93x | 442/484 (91%) | 2.83 | 12.9 | 217.9 | 0.6 |
| code | 4 | 3 | 3.76 | 1.19x | 534/620 (86%) | 4.45 | 14.7 | 164.8 | 0.4 |
| code | 6 | 3 | 4.61 | 1.46x | 569/696 (82%) | 5.91 | 14.3 | 131.7 | 0.4 |
| code | 8 | 3 | 5.23 | 1.65x | 593/776 (76%) | 7.11 | 15.3 | 113.1 | 0.7 |
| creative | 0 | 3 | 3.81 | 1.00x | - | - | 0.0 | 126.7 | 0.0 |
| creative | 1 | 3 | 2.24 | 0.59x | 168/312 (54%) | 1.54 | 6.9 | 206.8 | 1.4 |
| creative | 2 | 3 | 2.24 | 0.59x | 230/549 (42%) | 1.84 | 8.4 | 214.7 | 2.2 |
| creative | 4 | 3 | 2.09 | 0.55x | 245/1022 (24%) | 1.95 | 13.5 | 223.6 | 2.8 |
| creative | 6 | 3 | 2.14 | 0.56x | 246/1380 (18%) | 2.06 | 18.1 | 202.7 | 2.7 |
| creative | 8 | 3 | 2.17 | 0.57x | 276/1818 (15%) | 2.20 | 23.6 | 205.5 | 2.7 |
| factual | 0 | 3 | 3.43 | 1.00x | - | - | 0.0 | 75.4 | 0.0 |
| factual | 1 | 3 | 2.07 | 0.60x | 103/157 (66%) | 1.66 | 4.8 | 119.8 | 0.5 |
| factual | 2 | 3 | 2.13 | 0.62x | 133/254 (52%) | 2.05 | 4.8 | 115.4 | 1.3 |
| factual | 4 | 3 | 2.46 | 0.72x | 163/404 (40%) | 2.61 | 6.1 | 98.3 | 1.1 |
| factual | 6 | 3 | 2.59 | 0.76x | 167/564 (30%) | 2.78 | 8.6 | 89.6 | 1.6 |
| factual | 8 | 3 | 2.56 | 0.75x | 169/752 (22%) | 2.80 | 13.4 | 84.9 | 2.4 |

### 7.2 Per prompt, speed relative to its own baseline
| Prompt | baseline tok/s | k1 | k2 | k4 | k6 | k8 |
|---|---|---|---|---|---|---|
| HumanEval/98 | 4.40 | 0.69 | 0.87 | 1.26 | 1.43 | 1.64 |
| HumanEval/107 | 3.40 | 0.81 | 1.00 | 1.10 | 1.38 | 1.75 |
| HumanEval/10 | 2.57 | 0.71 | 0.88 | 1.26 | 1.55 | 1.58 |
| odql_11191 | 2.73 | 0.74 | 0.66 | 0.78 | 0.86 | 0.86 |
| odql_10771 | 3.13 | 0.52 | 0.59 | 0.66 | 0.69 | 0.68 |
| sfq_26206 | 4.39 | 0.59 | 0.62 | 0.73 | 0.74 | 0.72 |
| creative/0 | 4.44 | 0.55 | 0.56 | 0.48 | 0.48 | 0.47 |
| creative/1 | 3.37 | 0.66 | 0.60 | 0.66 | 0.56 | 0.62 |
| creative/2 | 3.52 | 0.59 | 0.62 | 0.57 | 0.64 | 0.65 |

Over all 9 prompts, tok/s by k: 3.41 (k=0), 2.26, 2.49, 2.74, 3.01, 3.11 (k=8).

### 7.3 Acceptance by draft position
Accepted / checked. A position is checked only if every earlier one was accepted.

- code, k=1: 94%
- code, k=2: 93%, 96%
- code, k=4: 91%, 96%, 97%, 95%
- code, k=6: 90%, 96%, 97%, 95%, 98%, 96%
- code, k=8: 91%, 94%, 95%, 96%, 95%, 94%, 94%, 98%
- creative, k=1: 54%
- creative, k=2: 57%, 46%
- creative, k=4: 52%, 46%, 53%, 45%
- creative, k=6: 58%, 50%, 34%, 52%, 64%, 43%
- creative, k=8: 59%, 59%, 48%, 42%, 50%, 0%, -, -
- factual, k=1: 66%
- factual, k=2: 65%, 60%
- factual, k=4: 64%, 66%, 77%, 67%
- factual, k=6: 67%, 67%, 74%, 58%, 44%, 62%
- factual, k=8: 66%, 63%, 74%, 62%, 44%, 62%, 80%, 100%

### 7.4 Quality and perplexity
| Workload | k | score | perplexity of its output (target) |
|---|---|---|---|
| code | 0 | not scored | 1.031 |
| code | 1 | not scored | 1.031 |
| code | 2 | not scored | 1.031 |
| code | 4 | not scored | 1.031 |
| code | 6 | not scored | 1.031 |
| code | 8 | not scored | 1.031 |
| creative | 0 | 1.00 distinct trigrams | 2.055 |
| creative | 1 | 1.00 distinct trigrams | 2.120 |
| creative | 2 | 1.00 distinct trigrams | 2.125 |
| creative | 4 | 1.00 distinct trigrams | 2.044 |
| creative | 6 | 1.00 distinct trigrams | 2.113 |
| creative | 8 | 1.00 distinct trigrams | 2.109 |
| factual | 0 | 3/3 answers matched | 1.518 |
| factual | 1 | 3/3 answers matched | 1.516 |
| factual | 2 | 3/3 answers matched | 1.516 |
| factual | 4 | 3/3 answers matched | 1.516 |
| factual | 6 | 3/3 answers matched | 1.516 |
| factual | 8 | 3/3 answers matched | 1.516 |

| Workload | tokens | target | draft |
|---|---|---|---|
| code | 864 | 2.58 | 3.24 |
| creative | 96 | 18.31 | 69.22 |
| factual | 72 | 21.85 | 38.82 |

- Code answers, scored afterwards with `python3 -I evals/specdec/score_code.py evals/specdec/results.jsonl`: **18/18 pass** (3 problems x 6 values of k). Easy problems for this model, and speculation did not change correctness.
- Sandbox: switched from Docker/Colima to **Apple `container` 1.8.0** (`brew install container`, `container system start --enable-kernel-install`). Each answer runs in its own VM with `--network none --read-only --memory 512m --cpus 1 --ulimit nproc=64 --cap-drop ALL --user 65534:65534`, no mounts. The script first checks that a passing program passes, a failing one fails, and network and root writes are refused (seen: `Errno 101`, `Errno 30`). Apple `container` has no `--pids-limit` or `no-new-privileges`; `--ulimit nproc` stands in for the former.
- Gotcha: `container image pull` without `--platform linux/arm64` unpacks every architecture.
- The creative metric (distinct trigrams) is 1.00 everywhere, so it says nothing. It needs replacing.
- Factual: 3/3 at every k, which is only an alias match on three easy questions.
- Reference texts for factual and creative are a few short sentences written for this run; their perplexities are weak evidence.

### 7.5 Divergences from baseline
25 of 30 greedy speculative runs are token-identical to the baseline. The other 5 are all `sfq_26206`, all first differ at token 50, where the top two target logits are 0.006 apart (k=1,2) or tied at 3 decimals (k=4,6,8). That fits rounding between batched (half precision) and single-token kernels, not a loop bug.

### 7.6 What this corrects
- Section 3 estimated "1.1-1.3x at best" and treated k>=4 as hopeless. **Wrong for code**: k=8 is 1.65x. The estimate used acceptance from one `llama.cpp` code prompt that had no code to copy (38% of drafts accepted). HumanEval completions reached 76-94%. The likely reason (not tested) is that the answer repeats the signature and docstring given in the prompt.
- A verify pass costs about the same whether it checks 5 or 9 tokens, so long accepted runs are what pay. k<=2 loses even at 90%+ acceptance.
- For factual and creative text the draft is right about 45-77% of the time per position, too low at this verify cost.

### 7.7 Reliability of the timings
The same baseline prompt ran at 4.38 tok/s in the smoke test and 2.73 in the eval. Baselines ranged 2.57-4.44 tok/s, and code k=8 verify averaged about 1.17 s per round against 0.75 s in `verify_bench`. Machine speed varied during the run (battery, memory pressure and heat are candidates; none was measured). Each prompt's k values ran in the same order, k=0 first. Trust the direction (code k>=4 faster, everything else slower), not the second decimal. No repeats were run.

---

## 8. Regression checks, review, adaptive drafting (24 December 2026)

### 8.1 Regression checks on real models (current `silicon-infer` binary, AC power)
| Check | Result |
|---|---|
| `--bench` 27B, 32 greedy tokens | decode 226.4 ms/tok (4.42 tok/s), wall p50 225.6 ms; 222 ms recorded before |
| `--check` 27B (4 tokens) | pass, 4/4, min node cos 0.999981 |
| `--check` 0.8B (32 tokens) | pass, 32/32, min node cos 0.999994 |
| `--check` Inkling-2-Mini (32 tokens) | pass, 32/32, min node cos 0.999997 |
| `cargo test --release` | no failures (library 62; 3 tests `#[ignore]`) |
| `cargo clippy --release --all-targets` | only the earlier `main.rs` lint `unnecessary_lazy_evaluations` seen in the filtered output |

### 8.2 Problems hit
| Problem | How found | Fix |
|---|---|---|
| Ran `target/release/inkling-rs`, a stale binary from before the package was renamed to `silicon-infer` | `--check` rejected qwen35 ("expected inkling2_loop") | use `target/release/silicon-infer`; redo all four checks, including the Inkling one that had "passed" |
| The new match arm in `main.rs` took the `#[cfg(target_os = "macos")]` off the original Metal arm | diff review | restored. A non-macOS build was not attempted |
| An interrupted eval could leave half a line, gluing the next row to it | diff review | newline on resume; readers skip bad lines |
| Hugging Face datasets server returned HTTP 429 | fetching 90 prompts | cache rows, 3 s between requests, honour `Retry-After` |
| `$flags` not word-split in zsh | smoke runs printed usage | pass flags directly |

### 8.3 Adaptive drafting (`--draft-adaptive`, `Adaptive` in `src/speculative.rs`)
- A batched verify costs 2.6-3.7 single steps whatever its length, so a round is worth drafting only when the draft is usually right.
- Each round picks k (0..max) maximising `(1 + p + p^2 + ... + p^k) / (3.5 + 0.05 k)` against a plain step, `1 / 1.05`. `p` is a running hit rate (weight 0.1 on the newest, starting at 0.5).
- While not drafting, the draft model still takes each step (about 5% extra) and its top guess is compared with the chosen token, so `p` stays current and drafting can switch back on.
- The choice uses only past tokens, so sampled output still follows the target's distribution (covered by the chi-square test).
- The constants 3.5 and 0.05 come from this machine and model pair. Another pair needs its own.
- One smoke prompt (code, 128 tokens): k=0 4.39 tok/s, k=8 4.79, adaptive 4.44.

### 8.4 Outside check against `llama.cpp` (same prompts, greedy, n-max 8)
| Prompt | llama.cpp accepted/drafted | ours (k=8) |
|---|---|---|
| HumanEval/98 | 105/128 (82%) | 112/136 (82%) |
| HumanEval/107 | 275/304 (90%) | 275/304 (90%) |
| HumanEval/10 | 186/288 (65%) | 206/336 (61%) |
| odql_11191 | 31/136 (23%) | 49/184 (27%) |
| odql_10771 | 32/184 (17%) | 47/240 (20%) |
| sfq_26206 | 55/248 (22%) | 73/328 (22%) |

Acceptance agrees, which is strong evidence the loop is right. Section 2 F4 saw 38% on a different code prompt with no code to copy; that is a property of the prompt. `llama.cpp` reported 8.0 / 9.0 / 3.7 tok/s on the three code prompts and about 2 on the factual ones; its own no-draft speed was not measured in this run.

### 8.5 Larger eval: 45 prompts (15 per workload), 270 generations, AC power
Planned for 90; stopped at 45 by choice to save time (resumable with the same command). Configs 0, 2, 4, 6, 8, `a8`, order rotated per prompt. Full tables: `evals/specdec/full/report.md`.

| Workload | k=2 | k=4 | k=6 | k=8 | adaptive (95% interval) |
|---|---|---|---|---|---|
| code | 1.03x | 1.45x | 1.83x | **2.15x** | 2.02x (1.88-2.17) |
| factual | 0.73x | 0.80x | 0.79x | 0.83x | 0.91x (0.88-0.96) |
| creative | 0.64x | 0.68x | 0.65x | 0.65x | 0.90x (0.89-0.90) |
| all pooled by tokens | 0.79x | 0.93x | 0.97x | 1.01x | 1.21x |

- The pooled row depends on this mix of workloads.
- Greedy: **0 of 150** speculative runs differ from the baseline.
- Code: 11/15 tests pass at every config. Three of the four failures hit the 384-token cap in the baseline and every other config, so the pass rate understates the model. Factual: 9/15 alias matches at every config.
- Creative judge: 50% of 30 for k=8 and for adaptive. It is a blunt instrument: on k=8 pairs it picked whichever answer came second in 24 of 30 (3/15 spec-first, 12/15 base-first). Both orders cancel the bias, but "no difference found" is weak evidence of no difference.
- Adaptive still loses about 10% where drafting never pays. Draft time is about 4% of it; the rest is presumably occasional drafting rounds and run-to-run variation (not isolated).

---

## 10. Getting past 4 tok/s: every try and miss (24 December 2026)

All kernel timings here were taken **on battery** (80%), not AC. Compare old and new within one run only.

### 10.1 Where a round's time goes (saved 45-prompt eval, k=8, median per round)
| Part | ms |
|---|---|
| verify | 958 (one plain step in the same eval: 322) |
| draft | 104 |
| CPU sampling and stats | 4 |
| rollback | about 0-5 |

Outside advice pointed at command-buffer sync, KV reallocation and rollback. None of those is the cost; verify is.

### 10.2 Miss: suggested n-gram flags
Suggested: `--spec-type ngram-map-k --spec-ngram-size-n 16 --draft-min 12 --draft-max 48`.
- Evidence: the installed `llama-server --help` lists `--draft-min`, `--draft-max` and `--spec-ngram-size-n` as "the argument has been removed". They are `llama.cpp` flags and never applied to this engine.
- Offline replay of n-gram lookup over the 45 saved baseline outputs. **Simulated, not measured**: verify assumed to cost 3.35 steps up to 16 tokens, 4.8 up to 32, 8 above; the Python tokenizer is approximate.

| Setting | code | factual | creative |
|---|---|---|---|
| suggested: n=16, draft 12-48 | 1.41x (62 rounds) | 1.00x (never fired) | 1.00x (never fired) |
| n=12, max 48 | 1.47x | 1.00x | 1.00x |
| n=3, max 15 | 1.74x | 0.96x | 0.98x |
| n=6, max 15 | 1.78x | 0.98x | 1.00x |
| n=6, max 31 | 1.78x | 0.97x | 0.99x |
| n=6/15, then 0.8B k=8 | 2.56x | 0.81x | 0.63x |

Sanity check of the same simulation for the 0.8B draft at k=8: 1.95x / 0.81x / 0.63x, against 2.15x / 0.83x / 0.65x measured.

Lesson: a short match and short drafts help code. Long drafts add nothing, and n-gram cannot help factual or creative text.

### 10.3 Correction to F2
F2 dropped the small-tile kernel because `gemm_*` time was flat from T=1 to 16. But `DEFINE_GEMM_SM_KERNEL` always computes 16 tokens per active simdgroup and leaves half the simdgroups idle when T <= 16, so flat time is what it must produce. F2 did not rule out a smaller tile.

### 10.4 Try 1: `gemm_t8_*` (128 rows x 8 tokens, all four simdgroups active)
CPU parity passed for all 24 formats (`cargo test --release --test llama_parity gemm_all`, T = 1,2,7,8,9,17,32,33,64 on both kernels).

`cargo run --release --example matvec_bench verify`, ms at T=8 (`gemm` -> `gemm_t8`):

| Type | 5120x17408 | 17408x5120 |
|---|---|---|
| IQ2_XXS | 2.5 -> 1.8 | 2.7 -> 2.0 |
| IQ2_S | 2.4 -> 1.9 | 2.6 -> 2.1 |
| IQ3_XXS | 2.6 -> 1.8 | 2.7 -> 2.0 |
| IQ1_S | 2.2 -> 1.7 | 2.4 -> 1.8 |
| IQ2_XS | 2.4 -> 1.9 | 2.6 -> 2.0 |
| Q4_K (LM head, 5120x248320) | 30.6 -> 29.0 | - |

- T=9 and T=16 need two tiles and are **slower** than `gemm` (e.g. IQ2_XXS 2.5 -> 3.5), so the tile is only for T <= 8.
- At T=2, `multivec2_iq2_xxs` (0.94 ms) still beats it (1.8 ms).
- **Gate missed:** the target set beforehand was <= 1.7 ms at T=8 for IQ2_XXS, IQ3_XXS and IQ1_S at 5120x17408. Got 1.8 / 1.8 / 1.7.

### 10.5 Try 2: `dequant32` (read the IQ sub-block header once for 32 weights)
Own unpackers for IQ2_XXS, IQ3_XXS and IQ1_S; parity still passed. `gemm_t8` ms at T=8:

| Type | Shape | Try 1 | Try 2 |
|---|---|---|---|
| IQ2_XXS | 5120x17408 | 1.8 | 1.8 |
| IQ2_XXS | 17408x5120 | 2.0 | 1.9 |
| IQ3_XXS | 5120x17408 | 1.8 | 1.8 |
| IQ3_XXS | 17408x5120 | 2.0 | 2.0 |
| IQ1_S | 5120x17408 | 1.7 | 1.7 |
| IQ1_S | 17408x5120 | 1.8 | 1.8 |

**Miss, reverted.** No change beyond run-to-run noise. The likely reason (not checked) is that the compiler already shared the header reads across the four inlined `dequant4_*` calls.

### 10.6 Small misses while measuring
- `verify_bench` timed `prefill`, which runs the LM head on the last token only, so it understated verify. Changed to time `forward_journaled`.
- The first build of that change failed: `E0308`, `AnyMetalState` passed where `MetalQwen35State` is needed; and `GEMM_T8_TILE_TOKENS` was not imported into `qwen35.rs`.

### 10.7 Whole-model result of try 1
`cargo run --release --example verify_bench <27B>`: wall ms of `forward_journaled` (LM head on every row), median of 5. "Before" is the old routing (`multivec2` up to T=4, else `gemm`); "after" is `multivec2` up to T=2, `gemm_t8` up to T=8, else `gemm`. Battery 80%.

| T | 1 (plain step) | 2 | 3 | 4 | 5 | 7 | 8 | 9 | 16 |
|---|---|---|---|---|---|---|---|---|---|
| before, ms | 224.5 | 605.9 | 687.9 | 688.6 | 750.4 | 754.1 | 755.3 | 756.4 | 769.7 |
| after, ms | 222.4 | 486.9 | 566.7 | 567.9 | 569.6 | 573.0 | 574.2 | 756.7 | 769.8 |
| after, steps | 1 | 2.19 | 2.55 | 2.55 | 2.56 | 2.58 | 2.58 | 3.40 | 3.46 |

- T=3 to 8 is 18-24% cheaper (T=8: 755 -> 574 ms). T=2 also improved (606 -> 487 ms).
- Batch and step-by-step logits still agree (cos 0.999999-1.000000, same top token, T = 2,3,4,8).
- The earlier guess was 1.9 steps at T <= 8. **Got 2.58.**
- Verify now costs the same for k=2..7, and jumps at k=8 (T=9). So k should be at most 7.

Replay with these measured costs (**simulated**, same method and limits as 10.2; acceptance per position 95.5% / 68% / 55%):

| Setting | code | factual | creative |
|---|---|---|---|
| 0.8B draft k=4 | 1.63x | 0.98x | 0.80x |
| 0.8B draft k=7 | 2.43x | 1.04x | 0.81x |
| n-gram n=6, max 7 only | 1.61x | 0.99x | 1.00x |
| n-gram n=6, max 15 only | 1.76x | 0.98x | 1.00x |
| n-gram (6/7), then 0.8B k=7 | 2.57x | 1.04x | 0.81x |

Projected gain over the measured k=8 results: code 2.15x -> about 2.4-2.6x, factual 0.83x -> about 1.0x. Creative stays below 1.0x with fixed k; adaptive drafting is what protects it. No real speculative run has been made with the new kernel yet.

### 10.8 Checks with the new routing, and two misses in checking
- `cargo test --release`: no failures (3 tests `#[ignore]`).
- `--check` 27B (4 tokens): PASS, min node cos 0.999981. 0.8B (32 tokens): PASS, 0.999994. Both unchanged from section 8.1.
- `--check` Inkling-2-Mini (32 tokens, default prompt): PASS, 0.999997.
- `cargo clippy --release --all-targets`: warnings remain; the two in `qwen35.rs` are on the signatures of `encode_linear` / `encode_gemm`, which did not change.
- **Miss:** `silicon-infer <path.gguf> --check` ignores the path as a model (it needs `-m`), loads the default Inkling model and uses the path text as the prompt. The first "qwen" checks were really Inkling runs.
- **Found by that miss, not investigated:** with those 20-token path prompts, Inkling's node-level parity FAILED (min cos 0.949303 and 0.996926, `ffn_moe_out`), though greedy tokens matched. Inkling does not use the kernels or routing changed here, so it is probably older, but that was not tested.

### 10.9 N-gram drafting (step 3)
Kept try 1's kernel despite the missed 1.7 ms target, because the whole-model gain (10.7) is what the target stood in for.

**Design.** Each round first looks for the latest earlier occurrence of the last `n` tokens and copies up to `k` of what followed (at least 3, else it falls through to the draft model). The copy's distribution is a single point, so the existing accept / reject rule stays exact for sampling. `--draft-ngram <n>` works with or without `--draft-model`; `spec_eval` takes `n7` and `h7`.

- After n-gram rounds the draft model is many tokens behind, more than its 16-token journal holds. `SpecModel::feed` catches it up first.
- `Adaptive` now costs a verify by batch size (2.6 steps up to 8 tokens, 3.45 above), so at p = 0.95 it picks k=7, not 8. The unit test's expected value changed to match.
- `SpecStats` gained `checkpoint_ms` and the n-gram drafted / accepted counts.

**Miss:** the first chi-square test for n-gram sampling never drafted anything (0 proposals in 40,000 trials). It generated 4 tokens, which leaves room to draft only 2, under the minimum of 3.

`cargo test --release`: no failures (library 65; 3 tests `#[ignore]`).

**Miss:** the first CLI smoke runs all failed: `--effort 0.0` is not accepted by this chat template (only `xhigh`, `medium`, `low`).

**Smoke run** (one raw code-completion prompt, 27B, greedy, 96 tokens, battery 73%; one run each, so not a measurement of speed):

| Setting | tok/s | accepted / drafted | n-gram accepted / drafted |
|---|---|---|---|
| baseline | 4.45 | - | - |
| n-gram only (6, k=7) | 4.67 | 16/35 | 16/35 |
| 0.8B draft, k=7 | 7.56 | 77/122 | - |
| n-gram, then 0.8B | 7.27 | 76/129 | 6/21 |

The visible output was the same in all four. N-gram gained little here: the model re-indented the function, so there was less to copy than expected. The hybrid was not faster than the draft model alone on this prompt.

### 10.10 Real eval with the 8-token kernel and n-gram drafting
`spec_eval <27B> <0.8B> evals/specdec/ngram/prompts.jsonl evals/specdec/ngram/results.jsonl 0,7,a7,n7,h7`: 15 prompts (5 per workload), 75 generations, AC power. Full tables: `evals/specdec/ngram/report.md`.

| Workload | 0.8B k=7 | adaptive a7 | n-gram then 0.8B (h7) | n-gram only (n7) |
|---|---|---|---|---|
| code | **2.37x** (2.04-2.82) | 2.26x | 2.09x | 1.22x |
| factual | 1.12x (1.02-1.28) | 1.03x | 1.04x | 0.96x |
| creative | 0.83x | 0.95x | 0.96x | 1.04x (0.98-1.14) |
| all pooled by tokens (baseline 3.08 tok/s) | 3.96 tok/s | 4.10 tok/s | 4.05 tok/s | 3.41 tok/s |

Absolute speeds: code 3.06 -> 7.25 tok/s at k=7.

Before and after on the **same 15 prompts** (old rows from section 8.5's run, each against its own baseline; separate sessions, and the old run's draft length was 8):

| Workload | old k=8 | new k=7 | old a8 | new a7 |
|---|---|---|---|---|
| code | 1.99x | 2.37x | 1.87x | 2.26x |
| factual | 0.87x | 1.12x | 0.93x | 1.03x |
| creative | 0.70x | 0.83x | 0.89x | 0.95x |

- Greedy: 0 of 40 speculative runs differ from the baseline.
- Code tests 4/5 and factual alias matches 3/5 at every config. The creative judge was not run.
- The simulation in 10.7 was close for the 0.8B draft (predicted 2.43 / 1.04 / 0.81, got 2.37 / 1.12 / 0.83).

**Miss: n-gram.** Alone it gave 1.22x on code, against 1.61x simulated. In front of the draft model it made code slower (h7 2.09x, a7 2.26x). Its proposals were accepted 60% of the time on code, against about 95% per position for the draft model, yet each costs the same verify pass. Why the simulation was optimistic was not investigated. It stays off by default.

**Still below the baseline:** creative text in every draft-model setting (0.83-0.96x).
- Plain decode is unchanged: `--bench` 27B, 32 tokens, 227.8 ms/tok (4.39 tok/s), against 226.4 ms in section 8.1.

### 10.11 Not done
- No tuning of the n-gram length, the minimum proposal length or the adaptive costs from these results.
- No repeats: each prompt and setting ran once.

---

## 11. Speculative decoding in `--serve` and `--repl` (26 December 2026)

**Design.** `SpecSession` (`src/metal/spec.rs`) keeps one token list: the target holds all of it, the draft a prefix, so one `CachePlan` covers both. A reply that stops mid-queue (stop token, stop string, `max_tokens`, disconnect) now rolls both models back to the kept tokens; the journal still holds the checkpoint, and a second rollback replays correctly. The sampler is borrowed, so REPL turns do not replay the same random numbers. Defaults are now adaptive, up to 7 tokens (`--no-draft-adaptive` for fixed).

**Checks (27B + 0.8B, greedy).**
- Server: two streamed and JSON replies, a follow-up after a `curl` cancel, a code and a creative prompt: all identical with and without the draft.
- REPL, three short turns: identical text.

**Found: the tokenizer breaks prefix reuse on indented text.** The model writes an indent as one token (262); re-encoding the reply gives single spaces (220 220 220). After a code reply, the next turn re-reads the whole conversation, with or without a draft. **Fixed, see 11.1.**

**Found: greedy output can differ from plain decode.** In a three-turn code chat, a run of 70+ spaces ended 5 tokens earlier with the draft. A probe fed the same 72 tokens three ways: batched verify drifts from single steps by up to 3 logits in such a run (under 0.1 over the first 16). Rollback is exact (identical to never rolling back), and turning the tiled attention kernel off changes nothing, so it is the batched weight multiplies accumulating in the recurrent state.

**Miss: timing with the Mac asleep.** A scripted server comparison reported 265-1248 s for requests the server decoded in under 100 s; `pmset -g log` showed maintenance sleep. Use `caffeinate` for unattended timing.

**Speed through the server** (AC, one 160-token reply each; other runs were hit by sleep or ranged widely, so treat as rough).

| Prompt | plain (runs 1, 2) | draft (run 2) |
|---|---|---|
| code | 2.90, 4.42 tok/s | 7.48 tok/s (67% accepted) |
| creative | 3.74, 4.45 tok/s | 3.43 tok/s (11% accepted) |

Creative was slower than plain here (0.77-0.92x), worse than the 0.95x of the single-shot eval. One prompt, not investigated.

**Also checked:** 98 tests pass; Inkling REPL text and one server reply are identical to the previous binary.

### 11.1 Tokenizer fix (26 December 2026)

**Cause.** `encode_plain_bpe` cut text before every space, so a run of spaces could never merge. `PreTokenizer` in `src/tokenizer.rs` now follows the model's own rule for `qwen35`, and for `inkling2` (the same, with up to three digits together).

**Checked against `llama-tokenize --no-escape`** (tabs, CRLF, trailing spaces, CJK, combining accents, emoji, source and Markdown): Qwen 215/215 blocks identical, Inkling 134/134. In the three-turn code chat, turn 3 now reads 23 new tokens.

**Still wrong:** other pre-tokenizers keep the old rule. Nemotron (`pixtral`) differed on 15 of 134 blocks with the Qwen rule; it only answers one-off decisions, so no cache is affected.

**Miss:** `llama-tokenize` unescapes `\n` in its input file unless given `--no-escape`, which first looked like 19 mismatches of ours.

---

## 12. Rewind snapshots (26 December 2026)

Idea taken from reading `github.com/ashhart/HKV` (session save and resume); no code. Its int8 and SSD paging were not adopted: lossy, and built for contexts we cannot prefill.

The DeltaNet state cannot be rewound, so any divergence re-read the whole prompt. `MetalQwen35State` now keeps the last two copies of it (149 MiB each on the 27B, 19 MiB on the 0.8B; copy 4-39 ms). KV rows below a snapshot are still valid. `CachePlan::Rewind` picks the latest one whose tokens the prompt repeats.

**Miss in the plan:** a snapshot at the exact end of a prompt never matches the dropped-reasoning case, because `<think>\n` becomes `<think>\n\n</think>`. It is taken `SNAPSHOT_TAIL` = 8 tokens earlier, by splitting that turn's prefill.

| 27B server, greedy | before (re-read all) | now |
|---|---|---|
| reply sent back without `reasoning_content` | 128 tok | 44 tok |
| last message edited | 131 tok | 47 tok |

Text was identical to a from-scratch run, with and without the draft.

**Cost of the split**, prefill GPU ms, old -> new build, one run each: 57 tok 2038 -> 2577; 72 tok 2577 -> 2615; 102 tok 3812 -> 3677; 222 tok 7228 -> 7773. So up to about 0.55 s per turn.

**Not covered:** a different conversation on the same server, or an edit to the first message, still re-reads everything.

---

## 13. Repeated, alternating measurements (27 December 2026)

M2 Air, **on battery** (76% falling to 64%), `caffeinate -i`. Old = the build from before this round of work.

**Plain decode** (`--bench --greedy -n 32`, five runs each, alternating), tok/s:

| Build | Runs | Median |
|---|---|---|
| old | 4.41, 4.41, 4.48, 4.49, 4.48 | 4.48 |
| new | 4.39, 4.47, 4.47, 4.47, 4.46 | 4.47 |

Unchanged.

**Draft on new code** ("Write a Python function that merges overlapping intervals. Include a docstring.", 160 tokens, greedy, no-think, adaptive k=7, new build):

| | Runs, tok/s | Median |
|---|---|---|
| plain | 4.45, 4.44, 4.42, 4.46, 4.45 | 4.45 |
| draft | 5.03, 5.11, 5.12, 5.06, 5.11 | 5.11 |

**Miss in how we described it:** "about 2.3x on code" is for completing code given in the prompt (the HumanEval set). Code written from a one-line request gained **1.15x** (86 of 224 drafted accepted, 38%). All ten outputs were identical.

**Rewind on a long chat** (server, ~2,100 tokens of history, reply sent back without reasoning, three trials). Server prefill time:

| | Tokens read | Seconds | Median |
|---|---|---|---|
| re-read everything | 2,103 | 69.4, 73.7, 74.1 | 73.7 |
| rewind | 45 | 2.4, 2.5, 2.8 | 2.5 |

Same text both ways in all three. "Re-read" was forced on the same build by sending an unrelated request first, which is what every such follow-up cost before. Whole request with 16 reply tokens: 5.9-7.0 s against 72.9-78.4 s.

---

## 14. Rerun of the three cut-off code problems (27 December 2026)

`spec_eval ... evals/specdec/rerun/prompts.jsonl evals/specdec/rerun/results.jsonl 0,7,a7`, `max_tokens` 1024 (was 384), current build, scored in Apple `container`.

| Problem | Tokens | Result (plain, k=7, adaptive) |
|---|---|---|
| HumanEval/130 | 486 | pass, pass, pass |
| HumanEval/124 | 602 | pass, pass, pass |
| HumanEval/129 | 1024 (cap) | fail, fail, fail (still writing comments about approaches) |

So two of the four failures in 8.5 were the token limit. HumanEval/91 is a model error (checks for the letter "I", not the word).

**Greedy divergence:** 1 of 6 draft runs (129, adaptive) differs from plain, first at token 859; top-two logit margin 0.0074 plain, 0.0029 drafted. Same near-tie effect as 7.5.

---

## 15. Three open problems, investigated (27 December 2026)

No engine code changed; every experiment below was reverted.

### 15.1 Inkling `--check` fails on `ffn_moe_out`
- Printed both sides' chosen experts: 959 of 960 selections identical; the one that differs is the failing node (step 1, visit 38), experts 37 (CPU) vs 126 (Metal), selection scores 0.08013464 vs 0.08013449 (gap 1.5e-7). The other path prompt has more such swaps (gaps 2e-6 to 4e-4).
- **Wrong guess:** that the F16 router caused it (router logits differ by up to 0.0012). Running both router kernels in F32 (weights and input) left the error at 0.0011 and only moved the swaps (visit 44). The router's *input* already differs: earlier GPU arithmetic is half precision.
- Fix options: make `--check` report a swap between near-tied experts as a tie (judge only the first divergence per token). No router change helps.
- Also seen: with the 27B path as prompt, chunked prefill parity FAILED (logits cos 0.999998, next token differs).

### 15.2 Draft output can differ from plain
- Single-token kernels (`dot_grid8_signed_half`) form each partial dot product in `half`; batched `gemm*` kernels use `simdgroup_multiply_accumulate` into `float`. Both round inputs to `half`.
- So the two paths cannot agree bit for bit, and batched is likely the more precise. **Not proven** that this is the whole cause (`multivec2` also accumulates in `half`).
- Options: accept (near-ties only); accumulate single-token kernels in `float` (cost unmeasured); or run T=1 through `gemm_t8` (slower: about 1.8 ms vs 0.6-2 ms per matrix).

### 15.3 Nemotron (`tekken` / `pixtral`) pre-tokenizer
- Today's `Spaces` rule differs from `llama-tokenize` on **137 of 158** blocks. The earlier "15 of 134" was with the Qwen rule, which is not what runs.
- A `tekken` rule (splits camelCase, single digits, `/` kept with punctuation, no contractions) matched **158 of 158**. First prototyped behind an environment variable.
- Five easy `--decide` cases: same choice; probabilities moved by at most 0.00005. Close decisions were not tested.

**Fixed (27 December 2026).** `PreTokenizer::Tekken`, gated on `tokenizer.ggml.pre` `pixtral` / `tekken`. 407 of 407 blocks (157 from source files, 250 random) match `llama-tokenize`; the same set matches for Qwen and Inkling. 102 tests pass. The patch file was applied and removed.

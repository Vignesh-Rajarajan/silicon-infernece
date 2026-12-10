# inkling-rs — Ground-Up Learnings Guide

This document explains each core component we build in **staggered depth**:
1. **How it is designed from the ground up**
2. **What breaks without it**
3. **How it directly helps our 16 GB M2 Air + Inkling-2-Mini case**

---

## Stage 1: Binary Loader & Zero-Copy Memory Mapping (`gguf.rs`, `mmap.rs`, `config.rs`)

### 1.1 Streaming GGUF v3 Parser with `BufReader::seek_relative`
- **Ground-up design**: A GGUF file is a sequential binary container: `[Header] -> [KV Metadata] -> [Tensor Directory] -> [32-byte Aligned Raw Weights]`. Each tensor entry stores only its `name`, `dims`, `ggml_type`, and byte `offset` relative to `data_offset`.
- **Without it**: Using standard `Seek::seek(SeekFrom::Current)` on a `BufReader` flushes the buffer on every skipped vocab string, turning 400k skips into 400k OS `lseek` syscalls (~18.8 seconds).
- **How it helps our case**: Switching to `seek_relative` keeps skips inside the 1 MiB userspace buffer, cutting startup from **18.8 s down to ~92 ms** (including loading the 200k-token BPE vocabulary).

### 1.2 Zero-Copy POSIX `mmap`
- **Ground-up design**: `mmap(PROT_READ, MAP_PRIVATE)` maps the 7.23 GiB file directly into virtual address space. The OS kernel demand-pages 16 KB pages from SSD into RAM only when touched and shares those physical pages without extra heap copies.
- **Without it**: Calling `std::fs::read` allocates a 7.23 GiB `Vec<u8>` on the heap, copying the entire file through the kernel page cache and doubling peak RAM usage (~14.5 GiB) — immediately triggering macOS swap on a 16 GB M2 Air.
- **How it helps our case**: Peak startup RAM stays near zero for weights, and in **M7 (Metal)** we can wrap the exact same page-aligned `mmap` pointer with `newBufferWithBytesNoCopy` so the M2 GPU reads weights directly over unified memory with zero copy.

---

## Stage 2: Quantization & Fused Block-by-Block Math (`src/quant/*`)

### 2.1 Why Mixed Quantization (`UD-IQ1_S`) Uses 14 Different Formats
- **Ground-up design**: Not all layers in an LLM are equally sensitive to rounding noise. Embeddings, attention projections, and layer norms collapse if crushed to 2 bits, while sparse MoE expert matrices (128 experts per layer) tolerate 1.5–2.5 bits per weight well. Unsloth Dynamic (`UD`) assigns each tensor the lowest bit-width it can safely tolerate.
- **Without it**:
  - Keeping all 26.4B parameters in FP16 takes **~53 GB** (impossible on 16 GB RAM).
  - Even uniform 4-bit NVFP4 (~15–17 GB) spills to SSD on a 16 GB M2 Air and collapses decode speed to ~1–2 tok/s.
  - Missing even one of the 14 dequantizers leaves ~4.1 GB of MoE experts unreadable.
- **How it helps our case**: Supporting all 14 formats natively shrinks the entire 26.4B text model to **7.23 GiB**, fitting 100% in unified memory with ~5–6 GB left over for macOS, the 48-visit KV cache, and activations.

### 2.2 Lattice / Vector Quantization (`grids.rs`, `iq_quants.rs`)
- **Ground-up design**: Below 3 bits per weight, scalar quantization only has 2–4 levels per number. GGML's IQ formats (`IQ1_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`) instead quantize **8 weights at once** as an 8D vector snapping to the nearest point on an E8-like lattice. Storing an 8-to-11-bit codebook index + 7-bit even-parity sign mask reconstructs 8 weights in one lookup.
- **Without it**: Naive 2-bit scalar rounding produces garbage perplexity at 2 bpw.
- **How it helps our case**: Lets the 128 routed experts live at 1.56–2.56 bpw while preserving coherent reasoning, cutting the bytes read per token across 48 layer visits down to **~1 GB/token** (making 20–40 tok/s physically achievable on M2's 100 GB/s memory bus).

### 2.3 Fused Block-by-Block `dot_row` (`quant/mod.rs`)
- **Ground-up design**: During a matrix-vector multiply (`W · x`), we never allocate a full `f32` copy of `W`. Instead, `dot_row` dequantizes one tiny block (32, 64, or 256 weights = at most 1 KB) onto the stack, multiplies it with the matching slice of `x`, and discards the block before moving to the next.
- **Without it**: Dequantizing a single MoE `ffn_gate_up_exps` tensor `(2304, 2304, 128)` to `f32` would allocate **2.7 GB** for *one layer alone*, immediately OOMing or thrashing swap.
- **How it helps our case**: Working memory stays inside the M2 CPU's **L1 data cache**, and the exact same block-by-block boundary maps 1-to-1 onto **M6 (NEON SIMD)** and **M7 (Metal threadgroup kernels)**.

### 2.4 Per-Expert Post-Matmul Scales (`ffn_*_exps.scale`)
- **Ground-up design**: Formats like `NVFP4` and `Q2_0` use narrow 8-bit/16-bit local block scales. To preserve dynamic range across 128 different experts, Inkling-2-Mini stores a separate `f32` scalar per expert (`blk.N.ffn_down_exps.scale`) that multiplies the matmul *output*.
- **Without it**: Output magnitudes are silently off by a constant factor per expert — no crash, no NaN, just broken gibberish.
- **How it helps our case**: Flagging and wiring this explicitly before **M4** prevents one of the hardest-to-spot silent bugs in custom MoE engines.

### 2.5 Test Oracle (`scripts/generate_oracle.py` + `tests/quant_tests.rs`)
- **Ground-up design**: Before writing a single transformer layer, we compare our Rust dequantizers row-by-row against the official Python `gguf` library on real tensors from our model, requiring `max_abs_diff <= 1e-6`.
- **Without it**: A 1-bit shift bug in `Q5_K` or a `-1.5` vs `-1` offset bug in `Q2_0` (which we caught by checking `ggml-quants.c`!) compounds across 48 layer visits and looks indistinguishable from an attention or loop-controller bug.
- **How it helps our case**: Locks down the bottom layer of the stack mathematically, so when we build **M4 (CPU forward pass)**, any divergence from `llama.cpp` is guaranteed to be in the model math, not the weight loader.

---

## Stage 3: Inkling-2-Mini Looped Transformer Forward Pass (`src/ops/*`, `src/model/*`)

### 3.1 48-Visit Looped Core + Rank-64 Message Controllers (`model/loop_ctrl.rs`)
- **Ground-up design**: Layers `6..18` execute 3 times per token (`6 + 12×3 + 6 = 48` visits). On passes 2 and 3, each looped layer uses `loop_msg_query` (4 queries: Q, K, V, FFN) to attend over the previous pass's residual blocks, then blends its current input `h` with the retrieved message `m` via a low-rank (rank-64) forget/gain gate: `(1 - tanh(F z)) * h + tanh(G z) * m`.
- **Without it**: Running layers 6–17 once skips 24 layers of depth; running them 3 times *without* the loop controllers collapses the passes into repeating the same transform. And sharing one KV/conv slot across passes overwrites pass 1's keys/values with pass 3's.
- **How it helps our case**: Lets a 26.4B-weight model behave like a 48-layer deep model while storing only 24 layers in your M2 Air's 16 GB RAM.

### 3.2 Block Depth Residual Attention (`AttnResBank`)
- **Ground-up design**: Every 6 visits (`attn_res.block_size = 6`), Inkling-2 freezes the accumulated residual sum into a block bank. Before every Attention, MoE, and Final Output, a learned query (`attn_res_query`, `ffn_res_query`, `output_res_query`) computes softmax attention over all previous blocks + the current partial block (with weightless RMSNorm on keys/values).
- **Without it**: Plain `x = x + out` residual addition ignores all `*_res_query` tensors and completely breaks signal routing across the 48 visits.
- **How it helps our case**: Gives later loop passes direct, selective access to earlier block summaries without blowing up residual norms across 48 visits.

### 3.3 NoPE Attention + Causal Short Convolutions (`ops/attention.rs`, `ops/conv.rs`)
- **Ground-up design**: Inkling-2 drops RoPE completely. Instead, it injects local token order via 4-tap causal depthwise convolutions (`k_sconv`, `v_sconv`, `attn_post_conv`, `ffn_post_conv`, with dynamic per-head kernels on global layers 5, 11, 17, 23), adds a learned banded relative position bias (`d_rel = 16` over `rel_extent = 1024`), clips Q/K/R L2 norms, RMS-norms V, appends a learned per-head attention sink logit, and gates the output with `sigmoid(attn_gate(x))`.
- **Without it**: Dropping the short convs leaves attention blind to local word order; dropping the sink forces heads to dump unused probability mass onto token 0; dropping L2 clipping or log-position scaling breaks long-context stability.
- **How it helps our case**: 20 of 24 physical layers use a 1,024-token sliding window, so in M5 their KV cache stays capped at a fixed ~160 MB even at long contexts.

### 3.4 Biased Top-8 MoE + SiTU Softcaps (`ops/moe.rs`)
- **Ground-up design**: The router computes `sigmoid(router_w @ x)`, picks top-8 using `prob + exp_probs_b` (load-balancing bias), normalizes the unbiased probabilities of the 8 winners, scales by `route_scale = 8.0`, runs fused gate+up with SiTU softcapping (`4.0 * tanh(g/4) * sigmoid(g)` and `25.0 * tanh(u/25)`), and multiplies each expert's output by its optional `ffn_*_exps.scale`.
- **Without it**: Forgetting `ffn_*_exps.scale` leaves expert outputs ~10,000× too large (because `Q2_0`/`IQ*` block deltas are stored unscaled at `±370..460` and multiplied by `~9e-5` at load time in `llama.cpp`); using softmax instead of biased sigmoid routing picks the wrong experts.
- **How it helps our case**: Only 8 of 128 experts run per visit, keeping active memory traffic to ~1–2 GB/token on the M2 Air instead of reading all 7.23 GiB every token.

### 3.5 Pinpointing Parity Bugs with `llama-eval-callback` (`INKLING_TRACE=1`)
- **Ground-up design**: Rather than guessing across 48 visits when logits disagree, we dumped `llama.cpp`'s exact 10,588-node compute graph (`llama-eval-callback --device none`) and added an `INKLING_TRACE=1` checkpoint flag to `src/model/inkling.rs` that prints Layer 0 sub-steps and per-visit `l_out` values alongside a residual RMS explosion guard (`rms > 1e3`).
- **What we caught & fixed**:
  1. Static short-convs (`k_sconv`, `v_sconv`, `attn_post_conv`, `ffn_post_conv`) compute `(x + conv(x)) / sqrt(5)`, not raw `conv(x)`.
  2. Global dynamic conv weights (`attn_{k,v}_conv_proj`) are ordered `[lag * n_kv_heads + h]` with `lag = 0` as the current token (reverse of static `SSM_CONV`).
  3. Global `attn_res_query (2304, 3)` and `loop_msg_query (2304, 4)` pack slots in **`[K, V, Q]`** (and `[K, V, Q, FFN]`) order, not `[Q, K, V]`.
  4. `AttnRes` and `loop_msg_query` divide dot products by `sqrt(d_model) = 48.0` before softmax.
  5. Block closure happens at physical layers `6, 12, 18` *between* `attn_res_query` and `ffn_res_query`; passes 1 and 2 reset `AttnResBank` to the saved prelude bank (`[embd, l_out_5]`) while `loop_msg_query` attends over the previous pass's 2 core blocks (`[l_out_11, l_out_17]`).
  6. `l2_clip` multiplies by `attn_{q,rel}_clip` *before* computing the L2 norm, and `ffn_*_exps.scale` is folded at load time by `llama.cpp` so zero-copy engines must multiply by `.scale[exp_id]` after each expert matvec.
- **Verified parity result**: Verified end-to-end against `llama-eval-callback --device none` and `llama-completion --device none -no-cnv`:
  - `L0 x_q` matches to 4 decimal places (`[1.6751, -0.0094, 0.0988]` vs. `[1.6751, -0.0094, 0.0988]`), `L0 moe_topk` matches **8/8 experts** (`[63, 34, 99, 93, 26, 19, 24, 12]`), and zero RMS warnings fire across all 48 visits (including `NVFP4` on `blk.9`, all 4 global layers, and all 3 loop passes).
  - On `"The capital of France is"`, `inkling-rs` predicts **`" Paris"` #1** (`id=152717, logit=25.182, prob=11.35%`) with reference checksum `Logit check: [15.9600, 15.6027, 8.5329, ..., 10.5822, -6.9064, 2.8999]  sum = 141680.7344`.
  - The small numeric drift by visit 47 comes from `inkling-rs` keeping activations in full `f32` while `llama.cpp` CPU quantizes activations to 8-bit `Q8_K` before quantized matmuls.

### 3.6 Row-Parallel Quantized Matvec (`rayon` in `quant/mod.rs`)
- **Ground-up design**: Every heavy projection (attention Q/K/V/R/O, MoE gate+up and down, and the 201,024-row `lm_head`) routes through `quant::matvec`. Splitting `out` across `rayon` worker threads by output row (`out.par_iter_mut().enumerate()`) keeps each row's `dot_row` summation order identical to the single-threaded loop, while leaving tiny projections (`out_dim < 64`) serial to avoid thread-pool dispatch overhead.
- **Without it**: Single-threaded CPU prefill takes ~5.3–7.5 s/token (~0.19 tok/s), making multi-token decode testing in M5 painfully slow. Parallelizing *inside* a row's dot product would reorder floating-point additions and break bit-for-bit parity checks.
- **How it helps our case**: Verified on the M2 Air (4 performance cores + 4 efficiency cores): prefill dropped from **26.35 s (0.19 tok/s)** to **7.61 s (0.66 tok/s, ~1.31–1.37 s/token steady state)** with **bit-identical** logits (`Logit check: [15.9600, 15.6027, 8.5329, ..., 10.5822, -6.9064, 2.8999]  sum = 141680.7344`, `" Paris"` #1 at `25.182`).

---

## Issues Faced & Solutions (M1–M4 + `rayon`)

| Stage | Issue | Root Cause | Solution |
|---|---|---|---|
| **M1** | GGUF startup took **18.8 s** | `Seek::seek(SeekFrom::Current)` flushed `BufReader` on every skipped vocab string (~400k `lseek` syscalls) | Switched to `BufReader::seek_relative` inside a 1 MiB userspace buffer -> **~92 ms** load |
| **M2–M3** | Silent dequantization bugs (`Q2_0` offset `-1.5` vs `-1`, `Q5_K` high-bit shifts) | Quantization math errors compound across 48 visits and look like model-graph bugs | Verified all 14 formats against `ggml-quants.c` and a Python `gguf` row-by-row oracle (`max_abs_diff <= 1e-6`, 5/5 tests) |
| **M4** | Layer 0 `moe_out` blew up by **~10⁷×** (`~4.1e6`) producing gibberish top-10 (`"Iso"`, `"ење"`, `" dành"`) | `blk.0..19` store unscaled block deltas (`d ~ 5..460`) paired with `ffn_*_exps.scale` (`~4e-5..1.3e-4`); `llama.cpp` folds `.scale` at load time so it is invisible in the compute graph (`blk.20..23` have no `.scale`) | Inspected raw GGUF block bytes and multiplied each expert matvec output by `ffn_*_exps.scale[exp_id]` while keeping `mmap` zero-copy |
| **M4** | 7 subtle graph mismatches across 48 visits | Assumed standard transformer conventions instead of Inkling-2's exact graph | Dumped `llama-eval-callback --device none` (10,588 nodes) and added `INKLING_TRACE=1` + RMS guard (`rms > 1e3`): fixed static conv `(x + conv(x))/sqrt(5)`, reversed dynamic conv lag order, `[K, V, Q]` / `[K, V, Q, FFN]` query slot order, `1/sqrt(d_model)` scaling on `AttnRes`/`loop_msg_query`, `MUL -> L2_NORM -> SCALE` order in `l2_clip`, `pos + 1` in global log scaling, and block closure timing + `prelude_bank` reset across loop passes |
| **M4 -> `rayon`** | Single-threaded prefill was **0.19 tok/s** (26.35 s for 5 tokens); parallelizing inside `dot_row` would break float determinism | Serial `quant::matvec` left 7 of 8 M2 cores idle; inner-loop reductions change addition order | Split `quant::matvec` by output row (`out.par_iter_mut()` for `out_dim >= 64`), preserving exact per-row summation order -> **0.66 tok/s (7.61 s)** and **bit-identical** logits |
| **Tooling** | `llama-completion` aborted on Inkling-2's chat template; Python `gguf` v0.19.0 threw `ValueError: np.uint32(42)` on tensor types | Inkling-2 uses HF's `{% generation %}` Jinja extension tag; `gguf` Python enum lags newer GGML quant IDs | Pass `-no-cnv` to `llama-completion` for raw completion baselines; read GGUF KV metadata with stdlib `struct` in Python; strip `{% generation %}` blocks before `minijinja` in M5 |

# inkling-rs — A Beginner's Field Guide to Building an LLM Engine from Scratch

This is our running notebook of **how we actually figured things out** while building `inkling-rs` (a custom Rust inference engine for **Inkling-2-Mini**, 26.4B params, on a **16 GB MacBook Air M2**).

Every learning below follows the same pattern:
1. **What went wrong (or what we didn't know at first)**
2. **How we actually investigated it** (real commands, real `llama.cpp` graph dumps, real numbers)
3. **The fix & why it matters** on a 16 GB M2 Air

---

## Stage 1: Opening a 7.23 GB Model File Without Waiting 19 Seconds or Crashing RAM

### 1.1 Why skipping through a file took 18.8 seconds (`BufReader::seek_relative`)
- **What we hit**: Our very first GGUF loader parsed the header and skipped past the 200,000-token vocabulary to reach the tensor table — and it took **18.8 seconds** just to open the file.
- **How we figured it out**: We were calling standard `Seek::seek(SeekFrom::Current(n))` on a `BufReader`. Even though `BufReader` already had the next 1 MiB sitting in memory, `Seek::seek` throws away its internal buffer and asks macOS for a fresh `lseek` syscall every single time. Skipping ~200k strings meant ~400,000 OS syscalls.
- **The fix & real numbers**: Switching to `BufReader::seek_relative(n)` moves the pointer *inside* the 1 MiB userspace buffer without talking to the OS.
  - **Before**: `18.8 s` startup
  - **After**: **`~92 ms`** startup (200× faster, including loading the entire 200k BPE vocabulary).

### 1.2 How a 7.23 GiB file fits in 16 GB RAM without copying (`mmap`)
- **What we hit**: If you naively load a 7.23 GiB model file with `std::fs::read("model.gguf")`, macOS reads the file into its kernel page cache *and* copies all 7.23 GiB into a Rust `Vec<u8>` on the heap.
- **Real example**: `7.23 GiB (kernel) + 7.23 GiB (heap) = ~14.5 GiB` before you even generate a single token. On a 16 GB M2 Air, that immediately triggers SSD swap and tanks performance.
- **The fix**: Use POSIX `mmap(PROT_READ, MAP_PRIVATE)`. The OS maps the file straight into virtual memory and loads 16 KB pages on demand with **zero extra copies** (startup weight RAM is near zero). Bonus: in **M7 (Metal)** we can hand that exact same page-aligned pointer to `newBufferWithBytesNoCopy` so the M2 GPU reads weights directly over unified memory.

---

## Stage 2: Reading Compressed Weights Without Turning Everything into Gibberish

### 2.1 Why our model uses 14 different compression formats (`UD-IQ1_S`)
- **The puzzle**: A 26.4B-parameter model in normal 16-bit floats (FP16) takes **~53 GB** — completely impossible on a 16 GB laptop. Even uniform 4-bit quantization (~15–17 GB) spills to SSD.
- **Real example from our GGUF header**: When we inspected Layer 0's tensor types, they weren't all the same format at all:
  ```text
  blk.0.attn_q.weight          -> Q6_K   (6.5 bits/weight — attention is sensitive!)
  blk.0.attn_k.weight          -> Q8_0   (8.5 bits/weight — keys/values are very sensitive!)
  blk.0.attn_v.weight          -> Q8_0
  blk.0.attn_sink_proj.weight  -> BF16   (16 bits — tiny tensor, keep high precision)
  blk.0.ffn_gate_up_exps       -> IQ1_S  (1.56 bits/weight — 128 huge MoE experts)
  blk.0.ffn_down_exps          -> Q2_0   (2.6 bits/weight)
  ```
- **Why it works**: Unsloth Dynamic (`UD`) gives more bits to sensitive layers (attention, embeddings, norms) and compresses the giant 128-expert MoE blocks down to **1.56–2.56 bits/weight** using **lattice/vector quantization** (`IQ1_S`, `IQ2_XXS`, etc.), which snaps **8 weights at a time** to an 8D codebook point instead of rounding each number individually. Result: the whole 26.4B text model shrinks to **7.23 GiB** and only reads ~1–2 GB of weights per token.

### 2.2 Why we NEVER dequantize a whole matrix into RAM (`dot_row` on the stack)
- **What would break**: A beginner's first instinct is *"just decode the whole weight matrix to `Vec<f32>` and multiply!"*
- **Real example**: One single MoE tensor `ffn_gate_up_exps` has shape `(2304, 2304, 128)`. Decoding just that *one* layer to `f32` allocates `2304 × 2304 × 128 × 4 bytes =` **2.7 GB**! Multiply by 24 layers and you instantly OOM.
- **The fix**: `quant/mod.rs::dot_row` decodes **one tiny block at a time** (32, 64, or 256 weights = at most **1 KB**) right onto the CPU stack, multiplies it against the matching slice of the input vector `x`, and throws the block away. Everything stays hot inside the M2 CPU's L1 cache.

### 2.3 Never trust your own bit-twiddling — build an oracle first (`scripts/generate_oracle.py`)
- **What we feared**: If you have a 1-bit shift mistake in `Q5_K` or a wrong offset in `Q2_0`, you won't get a crash — you'll just get slightly wrong numbers that snowball over 48 layers and look identical to an attention bug.
- **How we checked it**: Before writing a single transformer layer, we wrote `scripts/generate_oracle.py` to dequantize real tensors from our GGUF file using Python's `gguf` library and `ggml-quants.c`, then asserted in `tests/quant_tests.rs` that every Rust dequantizer matched to `max_abs_diff <= 1e-6`.
- **Real bug caught early**: Checking `ggml-quants.c` caught a **`Q2_0` offset bug (`-1.5` vs `-1`)** and a **`Q5_K` high-bit shift bug** on day one — saving hours of blind debugging later.

### 2.4 The silent 10,000,000× explosion (`ffn_*_exps.scale`)
- **What we hit**: The first time we ran Layer 0 end-to-end, `moe_out` exploded to **`~4.1e6`** and the model predicted total gibberish top tokens like `"Iso"`, `"ење"`, and `" dành"`.
- **How we figured it out**: We looked at `llama.cpp`'s compute graph and didn't see any extra scale op! So we inspected the raw GGUF bytes of `blk.0.ffn_down_exps` and noticed two weird things:
  1. The block scales `d` inside the quantized blocks were huge (`~5` to `~460`).
  2. Sitting right next to the tensor in GGUF was a tiny 128-element `f32` tensor called `blk.0.ffn_down_exps.scale` with values around `~4e-5` to `~1.3e-4`.
  `llama.cpp` silently multiplies `.scale` into the weights *at load time* (so it never appears in the compute graph!), whereas `blk.20..23` don't have `.scale` tensors at all.
- **The fix**: Since we keep our weights read-only via `mmap`, we multiply each expert's output by `ffn_*_exps.scale[exp_id]` right after the expert matvec. Zero extra memory, instant fix.

---

## Stage 3: Cracking Inkling-2-Mini's Weird Architecture by Spying on `llama.cpp`

Inkling-2-Mini is not a standard Llama/GPT transformer:
- **Looped core**: Layers `6..18` run **3 times** per token (`6 prelude + 12×3 looped core + 6 epilogue = 48 visits`) using rank-64 `loop_msg_query` controllers to pass messages between passes.
- **Block Depth Residual Attention (`AttnResBank`)**: Every 6 visits, it freezes the residual sum into a bank, and every Attention/MoE/Output layer attends over past blocks instead of doing plain `x = x + out`.
- **NoPE + Short Convs + Sinks**: No RoPE at all! Instead, 4-tap causal convolutions (`k_sconv`, `v_sconv`, `attn_post_conv`, `ffn_post_conv`), banded relative position bias, L2 norm clipping, attention sinks, and a sigmoid output gate.
- **Biased Top-8 MoE + SiTU**: Sigmoid router with load-balancing bias (`prob + exp_probs_b`) and `tanh`-softcapped SiTU activation.

When our first full forward pass disagreed with `llama.cpp`, guessing which of the 48 visits was wrong was impossible. Here is the exact detective workflow that solved it.

### 3.1 The #1 debugging trick: dump `llama.cpp`'s exact compute graph
- **The problem**: Reading C++ model code tells you what the author *intended*, not the exact tensor shapes and numbers at runtime.
- **What we ran**:
  ```bash
  llama-eval-callback --device none \
    -m /Users/vignesh/Desktop/infer-engine/inkling-gguf/Inkling-2-Mini-UD-IQ1_S.gguf \
    -p "The capital of France is" > llama_trace.txt
  ```
  *(Note: we passed `--device none` to force CPU-only so Metal optimizations wouldn't hide intermediate nodes, and `-no-cnv` on `llama-completion` because Inkling-2's Jinja chat template uses HF's `{% generation %}` tag which aborts `llama-completion`.)*
- **What the extracted graph actually looks like**: `llama_trace.txt` is a 10,588-node play-by-play of every single math op, its input tensor names, its exact shape, and its first few float values! For example:
  ```text
  node_851 = MUL_MAT(blk.5.attn_k_conv_proj.weight{2304, 32}, node_850{2304, 5})
  node_852 = RESHAPE(node_851) -> {4, 8, 5, 1}
  ...
  attn_out-7 = SCALE(node_1333)
  ffn_inp-7  = ADD(l_out-6, attn_out-7)
  ```
- **How we paired it with Rust**: We added `INKLING_TRACE=1` (later upgraded to a `Tracer` callback) to `src/model/inkling.rs` plus an RMS explosion guard (`rms > 1e3`). Comparing Layer 0 side-by-side immediately verified our base wiring:
  - `L0 x_q` matched to 4 decimal places: `[1.6751, -0.0094, 0.0988]` vs `[1.6751, -0.0094, 0.0988]`
  - `L0 moe_topk` matched **8/8 experts**: `[63, 34, 99, 93, 26, 19, 24, 12]`

### 3.2 Real graph forensics #1: the transposed dynamic convolution (`blk.5`)
- **What we saw**: Layers 0–4 matched fine, then at Layer 5 (the first global attention layer) our `attn_out` suddenly dropped to **`cos = 0.834875`** even at **position 0** (where there is only 1 token in the KV cache!).
- **How `llama_trace.txt` caught it**: Since position 0 has no history, the bug had to be in Q/K/V prep or the dynamic conv. Opening `llama_trace.txt` (lines 19223–20233) showed:
  ```text
  node_851 = MUL_MAT(blk.5.attn_k_conv_proj.weight{2304, 32}, node_850)
  RESHAPE  = {4, 8, 5, 1}
  ```
  In GGML's column-major layout, `{4, 8}` means **4 lags are contiguous per head**: index `[h * 4 + lag]` (`lag = 0` is the current token, `lag = 3` is oldest). We had written `[lag * 8 + h]` — completely transposed!
- **Hand-verified example (Token 0, channel 0)**:
  - `k_raw = -0.4959`, `static_conv = -0.7787`, `dyn_w[0] = 3.4121`
  - `dyn_conv = -0.4959 * 3.4121 = -1.6921`
  - `(-0.4959 + -0.7787 + -1.6921) / 3.0 = -0.9889` — matched `llama_trace.txt` to the 4th decimal!
- **Result**: Fixing that one index expression jumped Layer 5 `attn_out` cosine from **`0.835` -> `0.974`**.

### 3.3 Real graph forensics #2: the `[K, V, Q]` vs `[Q, K, V]` slot trap
- **What we saw**: Even after fixing dynamic conv, Layer 5 was still stuck at `cos = 0.974`, later layers drifted to `0.812`, and logits KL was a terrible `1.782`.
- **How we caught it**: Global layers have 3 separate `AttnRes` queries packed into `attn_res_query (2304, 3)` (and 4 in `loop_msg_query (2304, 4)`). Earlier we had guessed the slots were `[K, V, Q]` (we even wrote that wrong assumption in an older version of this doc!). When we checked the pre-weight `norm-{il}` outputs for each slot against `llama_trace.txt`, it turned out the real order is **`[Q, K, V]`** (and **`[Q, K, V, FFN]`**).
- **Result**: Fixing the slot order in `src/model/inkling.rs` collapsed the drift across all 48 visits (`l_out min_cos` jumped from **`0.812` -> `0.9957`** and logits cosine jumped from `~0.65` -> **`0.99968`**).

### 3.4 Real graph forensics #3: check your ruler before blaming your engine (`l_out` numbering & `attn_out` tap)
- **What scared us**: Our first automated comparison run printed a horrifying **`min_cos = -0.036`** at `l_out-47.bin`!
- **What was actually wrong**: Our *comparison harness* was comparing the wrong layer numbers! In `llama.cpp`:
  - Pass 0 (prelude `0..5`, core `6..17`, **and** epilogue `18..23`) is numbered **`l_out-0..23`**
  - Loop pass 1 (`6..17`) is numbered **`l_out-24..35`**
  - Loop pass 2 (`6..17`) is numbered **`l_out-36..47`**
  We were comparing our epilogue against `llama.cpp`'s loop pass 2!
- **Second ruler trap**: `llama_trace.txt` line 30677 showed:
  ```text
  attn_out-7 = SCALE(node_1333)
  ffn_inp-7  = ADD(l_out-6, attn_out-7)
  ```
  That proved `llama.cpp` labels `attn_out` *after* `attn_post_conv`, while our trace hook was firing *before* `attn_post_conv`. Moving the hook fixed a fake mismatch instantly.

### 3.5 Other Inkling-2 quirks we caught straight from `llama_trace.txt`
- **Static short-conv scaling**: `k_sconv`, `v_sconv`, `attn_post_conv`, and `ffn_post_conv` compute **`(x + conv(x)) / sqrt(5)`**, not raw `conv(x)`.
- **Depth-attention scaling**: Both `AttnRes` and `loop_msg_query` divide dot products by **`sqrt(d_model) = sqrt(2304) = 48.0`** before softmax.
- **Block closure & loop reset**: Blocks close at physical layers `6, 12, 18` *between* `attn_res_query` and `ffn_res_query`. On passes 1 and 2, `AttnResBank` resets to the saved prelude bank (`[embd, l_out_5]`) while `loop_msg_query` attends over the previous pass's 2 core blocks (`[l_out_11, l_out_17]`).
- **Conditional L2 clipping**: `l2_clip` multiplies by `attn_{q,rel}_clip` *before* computing the L2 norm, and only scales down when `norm > 1.0` (`.min(1.0)`). We once accidentally removed `.min(1.0)` and `l_out-0` immediately tanked to `cos = 0.636`!

---

## Stage 4: Automated Parity Harness & Making CPU Math Both Faster AND Bit-Exact

### 4.1 Speedup #1: Row-parallel matvec with `rayon` (`quant/mod.rs`)
- **What we hit**: Single-threaded CPU prefill on `"The capital of France is"` (5 tokens) took **26.35 s (`0.19 tok/s`)** — 7 of our 8 M2 cores were sitting idle!
- **Why we didn't parallelize inside `dot_row`**: Floating-point addition isn't associative (`(a + b) + c != a + (b + c)`). Splitting one dot product across threads changes addition order and breaks bit-for-bit reproducibility.
- **The fix**: Split `quant::matvec` **by output row** (`out.par_iter_mut().enumerate()` whenever `out_dim >= 64`). Every row still runs the exact same serial `dot_row`.
- **Real before vs. after**:
  - **Before (1 thread)**: `26.35 s` (`0.19 tok/s`)
  - **After (8 threads)**: **`7.61 s` (`0.66 tok/s`, ~1.31–1.37 s/tok steady state)** — **3.5× faster**, with **bit-identical** logits (`sum = 141680.7344`).

### 4.2 Building our own reference dump & automated diff tool (`tools/dump_ref.c` + `src/bin/compare.rs`)
- **Why we built it**: Eyeballing `llama_trace.txt` works for 1 layer, not for 48 visits × 5 tokens = **240 checkpoints** + **200,058 logits** per token.
- **How it works**:
  1. `tools/dump_ref.c` (run via `./scripts/dump_ref.sh`) links directly against Homebrew `libllama` (CPU-only, `n_gpu_layers = 0`), decodes 1 token at a time, and saves every named graph tensor + `logits_<step>.bin` + 32 greedy tokens (`golden/ref/greedy.txt`).
  2. `src/bin/compare.rs` runs `inkling-rs` on the same prompt, hooks every trace point, and prints cosine similarity, relative RMS error, max abs error, `KL(ref || ours)`, and top-1/top-5 token agreement automatically:
  ```bash
  ./scripts/dump_ref.sh -m /path/to/model.gguf -p "The capital of France is"
  ./target/release/compare --emu both
  ```

### 4.3 Why `f32` dequantize-then-multiply STILL drifts — and how integer kernels (`int_dot.rs`) won BOTH accuracy AND speed
- **The surprise**: Even after fixing every graph bug, our pure `f32` engine still had `KL = 9.421e-3` against `llama.cpp`. Why? Because `llama.cpp` on Apple Silicon **never** dequantizes weights to `f32` for matmuls! Instead, it quantizes the input activation `x` on the fly into 8-bit (`Q8_K` for K-quants/IQ formats, `Q8_0` for `Q8_0`/`Q2_0`/`NVFP4`), runs **integer dot products** in exact NEON lane order, and folds block scales with FMA (`mul_add`).
- **Why even a 1-ulp (`~1e-6`) difference matters in MoE**: In a 128-expert MoE, router scores for the 8th and 9th experts can be nearly tied. For example, at `step 4, visit 14`, expert 39 scored `0.22317` vs expert 99's `0.22279` (a `0.00038` gap!). A tiny rounding difference can flip which expert runs, creating a noticeable jump in `l_out`.
- **The fix (`src/quant/int_dot.rs` + `src/quant/act_quant.rs`)**:
  - Ported `llama.cpp`'s exact ARM integer `vec_dot` kernels (`ggml/src/ggml-cpu/arch/arm/quants.c`) for all 12 quantized formats, matching NEON lane accumulation (`vdot_lanes`, `vaddvq_f32`), FMA (`mul_add`), `round_ties_even` for `Q8_0`, and `nearest_int` for `Q8_K`, and verified them bit-for-bit against `libggml-cpu` with `examples/ggml_oracle.rs`.
  - Also changed SiTU's `g / situ_beta` to `g * (1.0 / situ_beta)` to match GGML's `SCALE` op bit-for-bit.
- **Real before vs. after on `"The capital of France is"` (5 tokens, 8 M2 cores, `INKLING_Q8_EMU=1`)**:

  | Metric | Before (`[K,V,Q]` bug + `f32` dequant + `rayon`) | Now (`[Q,K,V]` fix + `int_dot.rs` integer kernels) | Change |
  |---|---|---|---|
  | **Prefill time (5 tokens)** | `7.61 s` (`0.66 tok/s`, ~1350 ms/tok) | **`2.03 s` (`2.46 tok/s`, ~400 ms/tok)** | **3.7× faster** (**12.9×** over single-thread `0.19 tok/s`!) |
  | **Layer 0 MoE (`s4 v0 ffn_moe_down-0`)** | drifted | `cos = 1.000000`, `rel_rms = 0.00e0`, **`bit-exact = 1.0000`** | **100% bit-identical to `llama.cpp`** |
  | **`l_out` worst cosine (240 checks)** | `0.812510` | **`0.995679`** | Massive jump |
  | **Logits max `KL(ref \|\| ours)`** | `1.782` | **`3.292e-3`** | **540× lower error** |
  | **Step 4 (`" Paris"`) logit & top-1** | FAIL | **5/5 PASS** (`27.087` vs ref `27.035`, `cos = 0.999680`, `5/5` top-5) | Exact token match every step |

  *Why did integer kernels also make CPU inference 3.7× faster?* Because instead of converting every compressed weight into `f32` floats on the stack and doing float multiplies, we quantize the tiny 1D activation vector `x` **once** per matmul and run tight integer dot products directly on the packed bytes!

### 4.4 How `compare.rs` pinpoints the last remaining tiny gap
- Even at `KL = 3.292e-3` (with 5/5 top-1 exact matches), we want `KL < 1e-4` and `l_out min_cos >= 0.9999` to close out Step 0c cleanly.
- Because `compare.rs` logs every node, we don't have to guess where the remaining drift starts — we can literally watch it happen on `step 4`:
  ```text
  s4 v0 ffn_moe_down-0.bin : cos=1.000000  rel_rms=0.00e0   bit-exact=1.0000
  s4 v0 ffn_moe_out-0.bin  : cos=1.000000  rel_rms=5.95e-7  bit-exact=0.0265
  s4 v0 l_out-0.bin        : cos=1.000000  rel_rms=1.15e-5  bit-exact=0.0182
  s4 v1 attn_out-1.bin     : cos=0.999998  rel_rms=2.07e-3  bit-exact=0.0000  <-- 180x jump here!
  ```
  Instead of searching 48 layers, `compare.rs` points a laser straight at `v=1` attention on multi-token steps (`step >= 1`).

---

## Quick Reference: Issues Faced & Solutions

| Stage | Issue | Root Cause | Solution & Real Result |
|---|---|---|---|
| **M1** | GGUF startup took **18.8 s** | `Seek::seek(SeekFrom::Current)` flushed `BufReader` on every skipped vocab string (~400k `lseek` syscalls) | Switched to `BufReader::seek_relative` inside a 1 MiB buffer -> **`~92 ms`** load |
| **M2–M3** | Silent dequant bugs (`Q2_0` offset `-1.5` vs `-1`, `Q5_K` high-bit shifts) | Quant math errors snowball over 48 visits and mimic model-graph bugs | Verified all 14 formats against `ggml-quants.c` + Python `gguf` oracle (`max_abs_diff <= 1e-6`) |
| **M4** | Layer 0 `moe_out` blew up **~10⁷×** (`~4.1e6`) -> gibberish (`"Iso"`, `"ење"`) | `blk.0..19` store unscaled deltas (`d ~ 5..460`) + `ffn_*_exps.scale` (`~4e-5..1.3e-4`) folded at load time by `llama.cpp` | Multiplied each expert output by `ffn_*_exps.scale[exp_id]` while keeping `mmap` zero-copy |
| **M4 / Step 0** | Global L5 `attn_out` stuck at `cos = 0.835` even at token 0 | Dynamic conv weights (`{4, 8}`) were indexed `[lag * 8 + h]` instead of `[h * 4 + lag]` | Verified `{4, 8, 5, 1}` reshape in `llama_trace.txt` and fixed `ops/conv.rs` -> `cos = 0.974` |
| **M4 / Step 0** | L5+ drift (`l_out min_cos = 0.812`, `KL = 1.782`) | Packed `attn_res_query` / `loop_msg_query` slots wired as `[K, V, Q]` instead of **`[Q, K, V]`** | Verified `norm-{il}` per slot against `llama_trace.txt` and fixed `model/inkling.rs` -> `KL = 3.292e-3`, **5/5 top-1** |
| **Step 0** | Fake `min_cos = -0.036` at `l_out-47` in `compare.rs` | `llama.cpp` numbers pass 0 epilogue `18..23` as `l_out-18..23` and passes 1/2 as `24..47`; `attn_out` is post-conv | Fixed `visit_idx -> ggml_il` mapping in `compare.rs` and moved `attn_out` trace hook after `attn_post_conv` |
| **M4 -> `rayon`** | Single-thread prefill was **0.19 tok/s** (26.35 s) | Serial `quant::matvec` left 7/8 M2 cores idle | Row-parallel `out.par_iter_mut()` (`out_dim >= 64`) -> **`0.66 tok/s` (7.61 s)**, bit-identical |
| **Step 0b/0c** | `f32` dequant matvec drifted from `llama.cpp` CPU (`KL = 9.42e-3`) & stayed at `0.66 tok/s` | `llama.cpp` quantizes activations (`Q8_K`/`Q8_0`) and runs integer NEON dot products directly on packed weights | Ported exact integer `vec_dot` kernels to `src/quant/int_dot.rs` -> **`bit-exact=1.0000`** on `ffn_moe_down-0` AND **`2.46 tok/s` (2.03 s, ~400 ms/tok)** |
| **Tooling** | `llama-completion` aborted on Inkling-2 chat template; Python `gguf` v0.19.0 threw `ValueError: np.uint32(42)` | Inkling-2 uses HF's `{% generation %}` Jinja tag; `gguf` enum lags newer GGML quant IDs | Pass `-no-cnv` to `llama-completion`; read GGUF KV with Python `struct`; strip `{% generation %}` before `minijinja` in M5 |

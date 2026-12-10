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

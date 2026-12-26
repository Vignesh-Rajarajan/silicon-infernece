//! Metal GPU backend for Standard Decoder-Only Transformers (`llama`, `qwen2`, `qwen3`, `mistral`, `mistral3`, `smollm`, `phi3`).
//!
//! - Zero-copy `mmap` quantized weights via `ZeroCopyWeights` (`newBufferWithBytesNoCopy`)
//! - Supports all 22 GGML dense formats (including `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_NL`, `IQ2_*`, `F16`, `BF16`)
//! - Single-command-buffer single-token decode (`forward_token`)
//! - Batched 64-token prefill (`prefill`) reusing `simdgroup_half8x8` `gemm_*` kernels
//! - F16 KV cache per layer + per-layer traced forward (`forward_token_traced`) for `--check` parity

use std::ffi::c_void;
use std::io;
use std::ptr::NonNull;
use std::time::Instant;

use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
    MTLSize,
};

use crate::metal::attention::{encode_gqa_chunk, encode_gqa_decode, partial_bytes, tiled_supports, DecodeBuffers, Heads};
use crate::gguf::GgufFile;
use crate::metal::buffers::{
    alloc_shared, F32ArenaBuilder, F32Slice, IqGrids, MtlBuf, WeightRef, ZeroCopyWeights,
    MAX_PREFILL_CHUNK,
};
use crate::metal::device::{gemm_grid, MetalDevice, GEMM_TG_THREADS};
use crate::metal::MetalTokenStats;
use crate::mmap::MmapFile;
use crate::model::kv_cache::DEFAULT_MAX_CTX;
use crate::model::llama::LlamaConfig;
use crate::quant;

#[repr(C)]
struct MatvecParams {
    n_in: u32,
    n_out: u32,
    row_bytes: u32,
    _pad: u32,
}

#[repr(C)]
struct GemmParams {
    n_in: u32,
    n_out: u32,
    row_bytes: u32,
    t_len: u32,
}

#[repr(C)]
struct RmsNormParams {
    n: u32,
    eps: f32,
}

#[repr(C)]
struct BatchRmsNormParams {
    n: u32,
    t_len: u32,
    eps: f32,
    _pad: u32,
}

#[repr(C)]
struct VecParams {
    n: u32,
    scalar: f32,
}

#[repr(C)]
struct BiasParams {
    n: u32,
    t_len: u32,
}

#[repr(C)]
struct HeadRmsNormParams {
    n_heads: u32,
    head_dim: u32,
    t_len: u32,
    eps: f32,
}

#[repr(C)]
struct RopeParams {
    n_heads: u32,
    head_dim: u32,
    rope_dim: u32,
    start_pos: u32,
    t_len: u32,
    is_neox: u32,
    has_freq_factors: u32,
    freq_base: f32,
    yarn_enabled: u32,
    n_ctx_orig: u32,
    freq_scale: f32,
    ext_factor: f32,
    attn_factor: f32,
    beta_fast: f32,
    beta_slow: f32,
    corr_dim0: f32,
    corr_dim1: f32,
    attn_temp_scale: f32,
    attn_temp_floor: u32,
    apply_attn_temp: u32,
}

#[repr(C)]
struct KvAppendParams {
    kv_dim: u32,
    start_pos: u32,
    t_len: u32,
    _pad: u32,
}

#[repr(C)]
struct LlamaAttnParams {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    start_pos: u32,
    t_len: u32,
    sliding_window: u32,
    scale: f32,
    total_seq_len: u32,
}

#[repr(C)]
struct SwiGluParams {
    total_n: u32,
    _pad: u32,
}

#[inline]
fn size1d(x: usize) -> MTLSize {
    MTLSize {
        width: x,
        height: 1,
        depth: 1,
    }
}

#[inline]
unsafe fn set_bytes<T>(enc: &ProtocolObject<dyn MTLComputeCommandEncoder>, val: &T, idx: usize) {
    let ptr = NonNull::new_unchecked((val as *const T) as *mut c_void);
    enc.setBytes_length_atIndex(ptr, std::mem::size_of::<T>(), idx);
}

#[inline]
fn read_buf_f32(buf: &MtlBuf, len: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; len];
    unsafe {
        std::ptr::copy_nonoverlapping(buf.contents().as_ptr() as *const f32, out.as_mut_ptr(), len);
    }
    out
}

/// Per-layer GPU KV caches (F16) for a standard Transformer sequence.
pub struct MetalLlamaState {
    pub kv_k: Vec<MtlBuf>,
    pub kv_v: Vec<MtlBuf>,
    pub pos: usize,
    pub max_ctx: usize,
    pub kv_dim: usize,
    /// Full-sequence residual stream for non-causal / bidirectional models (`[max_ctx, d_model]`).
    pub seq_x: Option<MtlBuf>,
}

impl MetalLlamaState {
    pub fn with_max_ctx(
        device: &ProtocolObject<dyn objc2_metal::MTLDevice>,
        cfg: &LlamaConfig,
        max_ctx: usize,
    ) -> io::Result<Self> {
        let clamped = max_ctx.min(cfg.context_length).max(16);
        let kv_dim = cfg.kv_dim();
        let bytes = clamped * kv_dim * 2; // F16
        let mut kv_k = Vec::with_capacity(cfg.block_count);
        let mut kv_v = Vec::with_capacity(cfg.block_count);
        for _ in 0..cfg.block_count {
            kv_k.push(alloc_shared(device, bytes)?);
            kv_v.push(alloc_shared(device, bytes)?);
        }
        let seq_x = if !cfg.is_causal {
            Some(alloc_shared(device, clamped * cfg.embedding_length * 4)?)
        } else {
            None
        };
        Ok(Self {
            kv_k,
            kv_v,
            pos: 0,
            max_ctx: clamped,
            kv_dim,
            seq_x,
        })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
    }
}

struct LlamaScratch {
    x: MtlBuf,
    x_norm: MtlBuf,
    q: MtlBuf,
    k: MtlBuf,
    v: MtlBuf,
    attn_heads: MtlBuf,
    /// Per-split results of the one-token attention block pass.
    fa_partial: MtlBuf,
    attn_out: MtlBuf,
    gate: MtlBuf,
    up: MtlBuf,
    ffn_out: MtlBuf,
    logits: MtlBuf,
}

impl LlamaScratch {
    fn new(
        device: &ProtocolObject<dyn objc2_metal::MTLDevice>,
        cfg: &LlamaConfig,
        max_t: usize,
    ) -> io::Result<Self> {
        let f32_buf = |n: usize| alloc_shared(device, n * 4);
        let d = cfg.embedding_length;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let ffn_dim = cfg.feed_forward_length;
        Ok(Self {
            x: f32_buf(max_t * d)?,
            x_norm: f32_buf(max_t * d)?,
            q: f32_buf(max_t * q_dim)?,
            k: f32_buf(max_t * kv_dim)?,
            v: f32_buf(max_t * kv_dim)?,
            attn_heads: f32_buf(max_t * q_dim)?,
            fa_partial: alloc_shared(device, partial_bytes(cfg.head_count, cfg.head_dim, 1))?,
            attn_out: f32_buf(max_t * d)?,
            gate: f32_buf(max_t * ffn_dim)?,
            up: f32_buf(max_t * ffn_dim)?,
            ffn_out: f32_buf(max_t * d)?,
            logits: f32_buf(cfg.vocab_size)?,
        })
    }
}

struct MetalLlamaLayer {
    attn_norm: F32Slice,
    attn_q: WeightRef,
    attn_k: WeightRef,
    attn_v: WeightRef,
    attn_output: WeightRef,
    attn_q_bias: Option<F32Slice>,
    attn_k_bias: Option<F32Slice>,
    attn_v_bias: Option<F32Slice>,
    attn_q_norm: Option<F32Slice>,
    attn_k_norm: Option<F32Slice>,
    ffn_norm: F32Slice,
    ffn_gate: WeightRef,
    ffn_up: WeightRef,
    ffn_down: WeightRef,
    layer_weight_bytes: u64,
}

pub struct MetalLlamaModel<'a> {
    pub cfg: LlamaConfig,
    pub dev: MetalDevice,
    mmap: &'a MmapFile,
    weights: ZeroCopyWeights,
    f32_arena: MtlBuf,
    grids_buf: MtlBuf,
    scratch: LlamaScratch,
    token_embd: WeightRef,
    rope_freqs: Option<F32Slice>,
    layers: Vec<MetalLlamaLayer>,
    output_norm: F32Slice,
    output_weight: WeightRef,
}

impl<'a> MetalLlamaModel<'a> {
    pub fn load(cfg: LlamaConfig, gguf: &GgufFile, mmap: &'a MmapFile) -> io::Result<Self> {
        let dev = MetalDevice::new()?;
        let mut weights = ZeroCopyWeights::new(&dev.device, mmap)?;
        let grids_buf = IqGrids::to_metal_buffer(&dev.device)?;
        let scratch = LlamaScratch::new(&dev.device, &cfg, MAX_PREFILL_CHUNK)?;
        let mut arena = F32ArenaBuilder::new();

        let bind_checked = |w: &mut ZeroCopyWeights, name: &str| -> io::Result<WeightRef> {
            let wr = w.bind_tensor(&dev.device, gguf, mmap, name)?;
            if quant::block_layout(wr.ty).is_none() {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    format!(
                        "Unsupported quantization format {:?} for tensor '{name}'",
                        wr.ty
                    ),
                ));
            }
            Ok(wr)
        };

        let token_embd = bind_checked(&mut weights, "token_embd.weight")?;
        let rope_freqs = if gguf.tensor("rope_freqs.weight").is_some() {
            Some(arena.push_gguf_tensor(gguf, mmap, "rope_freqs.weight")?)
        } else {
            None
        };
        let output_norm = arena.push_gguf_tensor(gguf, mmap, "output_norm.weight")?;
        let output_weight = if gguf.tensor("output.weight").is_some() {
            bind_checked(&mut weights, "output.weight")?
        } else {
            token_embd
        };

        let push_opt = |arena: &mut F32ArenaBuilder, name: &str| -> io::Result<Option<F32Slice>> {
            if gguf.tensor(name).is_some() {
                Ok(Some(arena.push_gguf_tensor(gguf, mmap, name)?))
            } else {
                Ok(None)
            }
        };

        let mut layers = Vec::with_capacity(cfg.block_count);
        for l in 0..cfg.block_count {
            let p = format!("blk.{l}");
            if gguf.tensor(&format!("{p}.ffn_gate_inp.weight")).is_some() {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    format!(
                        "Layer {l} has MoE router tensor '{p}.ffn_gate_inp.weight'; \
                         standard MoE architectures are not yet implemented"
                    ),
                ));
            }
            let attn_norm = arena.push_gguf_tensor(gguf, mmap, &format!("{p}.attn_norm.weight"))?;
            let attn_q = bind_checked(&mut weights, &format!("{p}.attn_q.weight"))?;
            let attn_k = bind_checked(&mut weights, &format!("{p}.attn_k.weight"))?;
            let attn_v = bind_checked(&mut weights, &format!("{p}.attn_v.weight"))?;
            let attn_output = bind_checked(&mut weights, &format!("{p}.attn_output.weight"))?;
            let attn_q_bias = push_opt(&mut arena, &format!("{p}.attn_q.bias"))?;
            let attn_k_bias = push_opt(&mut arena, &format!("{p}.attn_k.bias"))?;
            let attn_v_bias = push_opt(&mut arena, &format!("{p}.attn_v.bias"))?;
            let attn_q_norm = push_opt(&mut arena, &format!("{p}.attn_q_norm.weight"))?;
            let attn_k_norm = push_opt(&mut arena, &format!("{p}.attn_k_norm.weight"))?;
            let ffn_norm = arena.push_gguf_tensor(gguf, mmap, &format!("{p}.ffn_norm.weight"))?;
            let ffn_gate = bind_checked(&mut weights, &format!("{p}.ffn_gate.weight"))?;
            let ffn_up = bind_checked(&mut weights, &format!("{p}.ffn_up.weight"))?;
            let ffn_down = bind_checked(&mut weights, &format!("{p}.ffn_down.weight"))?;

            let layer_weight_bytes = (attn_q.byte_len
                + attn_k.byte_len
                + attn_v.byte_len
                + attn_output.byte_len
                + ffn_gate.byte_len
                + ffn_up.byte_len
                + ffn_down.byte_len) as u64;

            layers.push(MetalLlamaLayer {
                attn_norm,
                attn_q,
                attn_k,
                attn_v,
                attn_output,
                attn_q_bias,
                attn_k_bias,
                attn_v_bias,
                attn_q_norm,
                attn_k_norm,
                ffn_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
                layer_weight_bytes,
            });
        }

        let f32_arena = arena.build(&dev.device)?;
        Ok(Self {
            cfg,
            dev,
            mmap,
            weights,
            f32_arena,
            grids_buf,
            scratch,
            token_embd,
            rope_freqs,
            layers,
            output_norm,
            output_weight,
        })
    }

    pub fn new_state(&self) -> io::Result<MetalLlamaState> {
        self.new_state_with_max_ctx(DEFAULT_MAX_CTX)
    }

    pub fn new_state_with_max_ctx(&self, max_ctx: usize) -> io::Result<MetalLlamaState> {
        MetalLlamaState::with_max_ctx(&self.dev.device, &self.cfg, max_ctx)
    }

    /// Writes `tokens` embeddings directly into `scratch.x` (supports EVERY GGML quant format!).
    fn write_embeddings(&self, tokens: &[u32]) {
        let d = self.cfg.embedding_length;
        let emb_bytes = &self.mmap.as_bytes()
            [self.token_embd.offset..self.token_embd.offset + self.token_embd.byte_len];
        let dst = unsafe {
            std::slice::from_raw_parts_mut(
                self.scratch.x.contents().as_ptr() as *mut f32,
                tokens.len() * d,
            )
        };
        for (t, &tid) in tokens.iter().enumerate() {
            quant::read_row_f32(
                self.token_embd.ty,
                emb_bytes,
                d,
                tid as usize,
                &mut dst[t * d..(t + 1) * d],
            );
        }
    }

    /// Single-token decode in ONE Metal command buffer.
    pub fn forward_token(
        &self,
        token_id: u32,
        state: &mut MetalLlamaState,
        compute_logits: bool,
    ) -> (Vec<f32>, MetalTokenStats) {
        let t0 = Instant::now();
        let pos = state.pos;
        assert!(
            pos < state.max_ctx,
            "Context limit exceeded: pos={pos} >= max_ctx={}",
            state.max_ctx
        );

        self.write_embeddings(&[token_id]);

        let cmd = self
            .dev
            .queue
            .commandBuffer()
            .expect("commandBuffer failed");
        let enc = cmd
            .computeCommandEncoder()
            .expect("computeCommandEncoder failed");

        let mut bytes_read: u64 = 0;
        let seq_len = pos + 1;
        let kv_per_layer_bytes = (seq_len * self.cfg.kv_dim() * 2 * 2) as u64; // K + V F16

        for l in 0..self.cfg.block_count {
            self.encode_layer(&enc, l, pos, 1, state);
            bytes_read += self.layers[l].layer_weight_bytes + kv_per_layer_bytes;
        }

        if compute_logits {
            self.encode_rmsnorm(
                &enc,
                &self.scratch.x,
                self.output_norm,
                &self.scratch.x_norm,
                self.cfg.embedding_length,
                1,
            );
            self.encode_matvec(
                &enc,
                self.output_weight,
                &self.scratch.x_norm,
                &self.scratch.logits,
                self.cfg.embedding_length,
                self.cfg.vocab_size,
            );
            bytes_read += self.output_weight.byte_len as u64;
        }

        enc.endEncoding();
        cmd.commit();
        cmd.waitUntilCompleted();

        state.pos += 1;

        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let gpu_start = cmd.GPUStartTime();
        let gpu_end = cmd.GPUEndTime();
        let gpu_ms = if gpu_end > gpu_start {
            (gpu_end - gpu_start) * 1000.0
        } else {
            wall_ms
        };

        let logits = if compute_logits {
            read_buf_f32(&self.scratch.logits, self.cfg.vocab_size)
        } else {
            Vec::new()
        };

        (
            logits,
            MetalTokenStats {
                wall_ms,
                gpu_ms,
                bytes_read,
            },
        )
    }

    /// Traced single-token forward pass committing after each layer for `--check` CPU vs Metal parity.
    pub fn forward_token_traced<F>(
        &self,
        token_id: u32,
        state: &mut MetalLlamaState,
        compute_logits: bool,
        mut on_node: F,
    ) -> Vec<f32>
    where
        F: FnMut(&str, usize, &[f32]),
    {
        let d = self.cfg.embedding_length;
        let pos = state.pos;
        assert!(pos < state.max_ctx);

        self.write_embeddings(&[token_id]);
        on_node("embd", 0, &read_buf_f32(&self.scratch.x, d));

        for l in 0..self.cfg.block_count {
            let cmd = self.dev.queue.commandBuffer().unwrap();
            let enc = cmd.computeCommandEncoder().unwrap();
            self.encode_layer(&enc, l, pos, 1, state);
            enc.endEncoding();
            cmd.commit();
            cmd.waitUntilCompleted();

            on_node("attn_out", l, &read_buf_f32(&self.scratch.attn_out, d));
            on_node("ffn_out", l, &read_buf_f32(&self.scratch.ffn_out, d));
            on_node("l_out", l, &read_buf_f32(&self.scratch.x, d));
        }

        state.pos += 1;
        if !compute_logits {
            return Vec::new();
        }

        let cmd = self.dev.queue.commandBuffer().unwrap();
        let enc = cmd.computeCommandEncoder().unwrap();
        self.encode_rmsnorm(
            &enc,
            &self.scratch.x,
            self.output_norm,
            &self.scratch.x_norm,
            d,
            1,
        );
        self.encode_matvec(
            &enc,
            self.output_weight,
            &self.scratch.x_norm,
            &self.scratch.logits,
            d,
            self.cfg.vocab_size,
        );
        enc.endEncoding();
        cmd.commit();
        cmd.waitUntilCompleted();

        read_buf_f32(&self.scratch.logits, self.cfg.vocab_size)
    }

    /// Batched Metal prefill (slices prompt into chunks up to `MAX_PREFILL_CHUNK = 64`),
    /// using `simdgroup_half8x8` `gemm_*` for dense projections.
    pub fn prefill(
        &self,
        tokens: &[u32],
        state: &mut MetalLlamaState,
    ) -> (Vec<f32>, MetalTokenStats) {
        assert!(!tokens.is_empty(), "prefill requires at least 1 token");
        if !self.cfg.is_causal {
            return self.forward_bidirectional(tokens, state);
        }
        if tokens.len() == 1 {
            return self.forward_token(tokens[0], state, true);
        }

        let t0 = Instant::now();
        let mut total_gpu_ms = 0.0f64;
        let mut total_bytes_read: u64 = 0;
        let mut offset = 0usize;
        let d = self.cfg.embedding_length;

        while offset < tokens.len() {
            let t_len = (tokens.len() - offset).min(MAX_PREFILL_CHUNK);
            let is_last_chunk = offset + t_len == tokens.len();
            let start_pos = state.pos;
            assert!(
                start_pos + t_len <= state.max_ctx,
                "Context limit exceeded during prefill: {} + {} > {}",
                start_pos,
                t_len,
                state.max_ctx
            );

            self.write_embeddings(&tokens[offset..offset + t_len]);

            let cmd = self
                .dev
                .queue
                .commandBuffer()
                .expect("commandBuffer failed");
            let enc = cmd
                .computeCommandEncoder()
                .expect("computeCommandEncoder failed");

            for l in 0..self.cfg.block_count {
                self.encode_layer(&enc, l, start_pos, t_len, state);
                total_bytes_read += self.layers[l].layer_weight_bytes;
            }

            if is_last_chunk {
                // Only unembed the final token of the prompt (`offset = (t_len - 1) * d * 4`).
                let last_byte_off = (t_len - 1) * d * 4;
                self.encode_rmsnorm_offset(
                    &enc,
                    &self.scratch.x,
                    last_byte_off,
                    self.output_norm,
                    &self.scratch.x_norm,
                    d,
                );
                self.encode_matvec(
                    &enc,
                    self.output_weight,
                    &self.scratch.x_norm,
                    &self.scratch.logits,
                    d,
                    self.cfg.vocab_size,
                );
                total_bytes_read += self.output_weight.byte_len as u64;
            }

            enc.endEncoding();
            cmd.commit();
            cmd.waitUntilCompleted();

            state.pos += t_len;
            offset += t_len;

            let gs = cmd.GPUStartTime();
            let ge = cmd.GPUEndTime();
            if ge > gs {
                total_gpu_ms += (ge - gs) * 1000.0;
            }
        }

        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let logits = read_buf_f32(&self.scratch.logits, self.cfg.vocab_size);
        (
            logits,
            MetalTokenStats {
                wall_ms,
                gpu_ms: if total_gpu_ms > 0.0 {
                    total_gpu_ms
                } else {
                    wall_ms
                },
                bytes_read: total_bytes_read,
            },
        )
    }

    fn encode_layer(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        l: usize,
        start_pos: usize,
        t_len: usize,
        state: &MetalLlamaState,
    ) {
        let cfg = &self.cfg;
        let layer = &self.layers[l];
        let d = cfg.embedding_length;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let ffn_dim = cfg.feed_forward_length;

        // 1. Pre-attention RMSNorm
        self.encode_rmsnorm(
            enc,
            &self.scratch.x,
            layer.attn_norm,
            &self.scratch.x_norm,
            d,
            t_len,
        );

        // 2. Q, K, V projections
        self.encode_linear(enc, layer.attn_q, &self.scratch.x_norm, &self.scratch.q, d, q_dim, t_len);
        self.encode_linear(enc, layer.attn_k, &self.scratch.x_norm, &self.scratch.k, d, kv_dim, t_len);
        self.encode_linear(enc, layer.attn_v, &self.scratch.x_norm, &self.scratch.v, d, kv_dim, t_len);

        // Optional QKV biases (Qwen2)
        if let Some(b) = layer.attn_q_bias {
            self.encode_bias(enc, &self.scratch.q, b, q_dim, t_len);
        }
        if let Some(b) = layer.attn_k_bias {
            self.encode_bias(enc, &self.scratch.k, b, kv_dim, t_len);
        }
        if let Some(b) = layer.attn_v_bias {
            self.encode_bias(enc, &self.scratch.v, b, kv_dim, t_len);
        }

        // Optional Q/K per-head RMSNorm (Qwen3)
        if let Some(qn) = layer.attn_q_norm {
            self.encode_head_rmsnorm(enc, &self.scratch.q, qn, cfg.head_count, cfg.head_dim, t_len);
        }
        if let Some(kn) = layer.attn_k_norm {
            self.encode_head_rmsnorm(
                enc,
                &self.scratch.k,
                kn,
                cfg.head_count_kv,
                cfg.head_dim,
                t_len,
            );
        }

        // 3. RoPE on Q and K (+ optional Mistral3 Q temperature scale)
        self.encode_rope_ex(enc, &self.scratch.q, cfg.head_count, start_pos, t_len, true);
        self.encode_rope(enc, &self.scratch.k, cfg.head_count_kv, start_pos, t_len);

        // 4. Append K, V to F16 KV cache
        self.encode_kv_append(enc, l, start_pos, t_len, state);

        // 5. Causal GQA online-softmax attention
        self.encode_attention(enc, l, start_pos, t_len, state);

        // 6. Output projection + residual
        self.encode_linear(
            enc,
            layer.attn_output,
            &self.scratch.attn_heads,
            &self.scratch.attn_out,
            q_dim,
            d,
            t_len,
        );
        self.encode_add_inplace(enc, &self.scratch.x, &self.scratch.attn_out, t_len * d);

        // 7. Pre-FFN RMSNorm + SwiGLU + Down + residual
        self.encode_rmsnorm(
            enc,
            &self.scratch.x,
            layer.ffn_norm,
            &self.scratch.x_norm,
            d,
            t_len,
        );
        self.encode_linear(
            enc,
            layer.ffn_gate,
            &self.scratch.x_norm,
            &self.scratch.gate,
            d,
            ffn_dim,
            t_len,
        );
        self.encode_linear(
            enc,
            layer.ffn_up,
            &self.scratch.x_norm,
            &self.scratch.up,
            d,
            ffn_dim,
            t_len,
        );
        self.encode_swiglu(enc, t_len * ffn_dim);
        self.encode_linear(
            enc,
            layer.ffn_down,
            &self.scratch.gate,
            &self.scratch.ffn_out,
            ffn_dim,
            d,
            t_len,
        );
        self.encode_add_inplace(enc, &self.scratch.x, &self.scratch.ffn_out, t_len * d);
    }

    fn encode_linear(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        w: WeightRef,
        x: &MtlBuf,
        y: &MtlBuf,
        n_in: usize,
        n_out: usize,
        t_len: usize,
    ) {
        if t_len == 1 {
            self.encode_matvec(enc, w, x, y, n_in, n_out);
        } else {
            self.encode_gemm(enc, w, x, y, n_in, n_out, t_len);
        }
    }

    fn encode_matvec(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        w: WeightRef,
        x: &MtlBuf,
        y: &MtlBuf,
        n_in: usize,
        n_out: usize,
    ) {
        let row_bytes = quant::row_byte_len(w.ty, n_in);
        let p = MatvecParams {
            n_in: n_in as u32,
            n_out: n_out as u32,
            row_bytes: row_bytes as u32,
            _pad: 0,
        };
        let pso = self.dev.matvec_pipeline(w.ty);
        enc.setComputePipelineState(pso);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*self.weights.buffers[w.buf_idx]), w.offset, 0);
            enc.setBuffer_offset_atIndex(Some(&**x), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&**y), 0, 2);
            enc.setBuffer_offset_atIndex(Some(&*self.grids_buf), 0, 3);
            set_bytes(enc, &p, 4);
        }
        let rows_per_tg = crate::metal::device::matvec_rows_per_tg(w.ty);
        enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(n_out.div_ceil(rows_per_tg)), size1d(128));
    }

    fn encode_gemm(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        w: WeightRef,
        x: &MtlBuf,
        y: &MtlBuf,
        n_in: usize,
        n_out: usize,
        t_len: usize,
    ) {
        let row_bytes = quant::row_byte_len(w.ty, n_in);
        let p = GemmParams {
            n_in: n_in as u32,
            n_out: n_out as u32,
            row_bytes: row_bytes as u32,
            t_len: t_len as u32,
        };
        let pso = self.dev.gemm_pipeline(w.ty);
        enc.setComputePipelineState(pso);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*self.weights.buffers[w.buf_idx]), w.offset, 0);
            enc.setBuffer_offset_atIndex(Some(&**x), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&**y), 0, 2);
            enc.setBuffer_offset_atIndex(Some(&*self.grids_buf), 0, 3);
            set_bytes(enc, &p, 4);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            gemm_grid(n_out, t_len),
            size1d(GEMM_TG_THREADS),
        );
    }

    fn encode_rmsnorm(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x: &MtlBuf,
        weight: F32Slice,
        out: &MtlBuf,
        n: usize,
        t_len: usize,
    ) {
        if t_len == 1 {
            self.encode_rmsnorm_offset(enc, x, 0, weight, out, n);
        } else {
            let p = BatchRmsNormParams {
                n: n as u32,
                t_len: t_len as u32,
                eps: self.cfg.rms_norm_eps,
                _pad: 0,
            };
            enc.setComputePipelineState(self.dev.pipeline("rmsnorm_batch_f32"));
            unsafe {
                enc.setBuffer_offset_atIndex(Some(&**x), 0, 0);
                enc.setBuffer_offset_atIndex(Some(&*self.f32_arena), weight.offset, 1);
                enc.setBuffer_offset_atIndex(Some(&**out), 0, 2);
                set_bytes(enc, &p, 3);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(t_len), size1d(256));
        }
    }

    fn encode_rmsnorm_offset(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x: &MtlBuf,
        x_byte_offset: usize,
        weight: F32Slice,
        out: &MtlBuf,
        n: usize,
    ) {
        let p = RmsNormParams {
            n: n as u32,
            eps: self.cfg.rms_norm_eps,
        };
        enc.setComputePipelineState(self.dev.pipeline("rmsnorm_f32"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&**x), x_byte_offset, 0);
            enc.setBuffer_offset_atIndex(Some(&*self.f32_arena), weight.offset, 1);
            enc.setBuffer_offset_atIndex(Some(&**out), 0, 2);
            set_bytes(enc, &p, 3);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(1), size1d(256));
    }

    fn encode_bias(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        y: &MtlBuf,
        bias: F32Slice,
        n: usize,
        t_len: usize,
    ) {
        let p = BiasParams {
            n: n as u32,
            t_len: t_len as u32,
        };
        enc.setComputePipelineState(self.dev.pipeline("add_bias_f32"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&**y), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&*self.f32_arena), bias.offset, 1);
            set_bytes(enc, &p, 2);
        }
        let total = n * t_len;
        enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(total.div_ceil(256)), size1d(256));
    }

    fn encode_head_rmsnorm(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x: &MtlBuf,
        weight: F32Slice,
        n_heads: usize,
        head_dim: usize,
        t_len: usize,
    ) {
        let p = HeadRmsNormParams {
            n_heads: n_heads as u32,
            head_dim: head_dim as u32,
            t_len: t_len as u32,
            eps: self.cfg.rms_norm_eps,
        };
        enc.setComputePipelineState(self.dev.pipeline("head_rmsnorm_f32"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&**x), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&*self.f32_arena), weight.offset, 1);
            set_bytes(enc, &p, 2);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: n_heads,
                height: t_len,
                depth: 1,
            },
            size1d(128),
        );
    }

    fn encode_rope(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x: &MtlBuf,
        n_heads: usize,
        start_pos: usize,
        t_len: usize,
    ) {
        self.encode_rope_ex(enc, x, n_heads, start_pos, t_len, false);
    }

    fn encode_rope_ex(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x: &MtlBuf,
        n_heads: usize,
        start_pos: usize,
        t_len: usize,
        apply_attn_temp: bool,
    ) {
        let (has_ff, ff_off) = match self.rope_freqs {
            Some(s) => (1u32, s.offset),
            None => (0u32, 0usize),
        };
        let yarn = self.cfg.yarn();
        let p = RopeParams {
            n_heads: n_heads as u32,
            head_dim: self.cfg.head_dim as u32,
            rope_dim: self.cfg.rope_dim as u32,
            start_pos: start_pos as u32,
            t_len: t_len as u32,
            is_neox: u32::from(self.cfg.rope_neox),
            has_freq_factors: has_ff,
            freq_base: self.cfg.rope_freq_base,
            yarn_enabled: u32::from(yarn.is_some()),
            n_ctx_orig: yarn.map(|y| y.orig_ctx as u32).unwrap_or(0),
            freq_scale: yarn.map(|y| y.freq_scale).unwrap_or(1.0),
            ext_factor: yarn.map(|y| y.ext_factor).unwrap_or(0.0),
            attn_factor: yarn.map(|y| y.attn_factor).unwrap_or(1.0),
            beta_fast: yarn.map(|y| y.beta_fast).unwrap_or(32.0),
            beta_slow: yarn.map(|y| y.beta_slow).unwrap_or(1.0),
            corr_dim0: yarn.map(|y| y.corr_dim0).unwrap_or(0.0),
            corr_dim1: yarn.map(|y| y.corr_dim1).unwrap_or(0.0),
            attn_temp_scale: self.cfg.attn_temp_scale,
            attn_temp_floor: self.cfg.attn_temp_floor as u32,
            apply_attn_temp: u32::from(apply_attn_temp && self.cfg.attn_temp_scale != 0.0),
        };
        enc.setComputePipelineState(self.dev.pipeline("rope_f32"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&**x), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&*self.f32_arena), ff_off, 1);
            set_bytes(enc, &p, 2);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: n_heads,
                height: t_len,
                depth: 1,
            },
            size1d(128),
        );
    }

    fn encode_kv_append(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        l: usize,
        start_pos: usize,
        t_len: usize,
        state: &MetalLlamaState,
    ) {
        let kv_dim = self.cfg.kv_dim();
        let p = KvAppendParams {
            kv_dim: kv_dim as u32,
            start_pos: start_pos as u32,
            t_len: t_len as u32,
            _pad: 0,
        };
        enc.setComputePipelineState(self.dev.pipeline("kv_append_f16"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.k), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.v), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&*state.kv_k[l]), 0, 2);
            enc.setBuffer_offset_atIndex(Some(&*state.kv_v[l]), 0, 3);
            set_bytes(enc, &p, 4);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: kv_dim.div_ceil(256),
                height: t_len,
                depth: 1,
            },
            size1d(256),
        );
    }

    fn encode_attention(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        l: usize,
        start_pos: usize,
        t_len: usize,
        state: &MetalLlamaState,
    ) {
        self.encode_attention_ex(enc, l, start_pos, t_len, state, 0);
    }

    fn encode_attention_ex(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        l: usize,
        start_pos: usize,
        t_len: usize,
        state: &MetalLlamaState,
        total_seq_len: u32,
    ) {
        if t_len == 1 {
            let seq_len = if total_seq_len > 0 { total_seq_len as usize } else { start_pos + 1 };
            let window = self.cfg.sliding_window;
            let first_key = if window > 0 { seq_len.saturating_sub(window) } else { 0 };
            let buffers = DecodeBuffers {
                q: &self.scratch.q,
                kv_k: &state.kv_k[l],
                kv_v: &state.kv_v[l],
                partial: &self.scratch.fa_partial,
                out: &self.scratch.attn_heads,
            };
            let heads = Heads {
                n_heads: self.cfg.head_count,
                n_kv_heads: self.cfg.head_count_kv,
                head_dim: self.cfg.head_dim,
            };
            encode_gqa_decode(&self.dev, enc, &buffers, heads, first_key, seq_len - first_key);
            return;
        }
        if tiled_supports(self.cfg.head_dim) {
            let heads = Heads {
                n_heads: self.cfg.head_count,
                n_kv_heads: self.cfg.head_count_kv,
                head_dim: self.cfg.head_dim,
            };
            let buffers: [&ProtocolObject<dyn MTLBuffer>; 4] =
                [&self.scratch.q, &state.kv_k[l], &state.kv_v[l], &self.scratch.attn_heads];
            let window = self.cfg.sliding_window;
            let total = total_seq_len as usize;
            encode_gqa_chunk(&self.dev, enc, buffers, heads, start_pos, t_len, window, total);
            return;
        }
        let p = LlamaAttnParams {
            n_heads: self.cfg.head_count as u32,
            n_kv_heads: self.cfg.head_count_kv as u32,
            head_dim: self.cfg.head_dim as u32,
            start_pos: start_pos as u32,
            t_len: t_len as u32,
            sliding_window: self.cfg.sliding_window as u32,
            scale: 1.0f32 / (self.cfg.head_dim as f32).sqrt(),
            total_seq_len,
        };
        enc.setComputePipelineState(self.dev.pipeline("llama_gqa_attention_f32"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.q), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&*state.kv_k[l]), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&*state.kv_v[l]), 0, 2);
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.attn_heads), 0, 3);
            set_bytes(enc, &p, 4);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: self.cfg.head_count,
                height: t_len,
                depth: 1,
            },
            size1d(128),
        );
    }

    fn encode_swiglu(&self, enc: &ProtocolObject<dyn MTLComputeCommandEncoder>, total_n: usize) {
        let p = SwiGluParams {
            total_n: total_n as u32,
            _pad: 0,
        };
        enc.setComputePipelineState(self.dev.pipeline("swiglu_f32"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.gate), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.up), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.gate), 0, 2);
            set_bytes(enc, &p, 3);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(total_n.div_ceil(256)), size1d(256));
    }

    fn encode_add_inplace(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        dst: &MtlBuf,
        delta: &MtlBuf,
        n: usize,
    ) {
        let p = VecParams {
            n: n as u32,
            scalar: 0.0,
        };
        enc.setComputePipelineState(self.dev.pipeline("add_inplace_f32"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&**dst), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&**delta), 0, 1);
            set_bytes(enc, &p, 2);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(n.div_ceil(256)), size1d(256));
    }

    fn encode_copy(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        src: &MtlBuf,
        src_byte_off: usize,
        dst: &MtlBuf,
        dst_byte_off: usize,
        n: usize,
    ) {
        let p = VecParams {
            n: n as u32,
            scalar: 0.0,
        };
        enc.setComputePipelineState(self.dev.pipeline("copy_vec_f32"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&**src), src_byte_off, 0);
            enc.setBuffer_offset_atIndex(Some(&**dst), dst_byte_off, 1);
            set_bytes(enc, &p, 2);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(n.div_ceil(256)), size1d(256));
    }

    fn write_embeddings_into(&self, buf: &MtlBuf, tokens: &[u32]) {
        let d = self.cfg.embedding_length;
        let emb_bytes = &self.mmap.as_bytes()
            [self.token_embd.offset..self.token_embd.offset + self.token_embd.byte_len];
        let dst = unsafe {
            std::slice::from_raw_parts_mut(
                buf.contents().as_ptr() as *mut f32,
                tokens.len() * d,
            )
        };
        for (t, &tid) in tokens.iter().enumerate() {
            quant::read_row_f32(
                self.token_embd.ty,
                emb_bytes,
                d,
                tid as usize,
                &mut dst[t * d..(t + 1) * d],
            );
        }
    }

    /// Layer-first bidirectional forward for non-causal Mistral3 / decision models.
    pub fn forward_bidirectional(
        &self,
        tokens: &[u32],
        state: &mut MetalLlamaState,
    ) -> (Vec<f32>, MetalTokenStats) {
        self.forward_bidirectional_inner(tokens, state, None::<fn(&str, usize, &[f32])>)
    }

    /// Traced bidirectional forward: commits after each layer so `--check` can compare `l_out`.
    pub fn forward_bidirectional_traced<F>(
        &self,
        tokens: &[u32],
        state: &mut MetalLlamaState,
        on_node: F,
    ) -> Vec<f32>
    where
        F: FnMut(&str, usize, &[f32]),
    {
        self.forward_bidirectional_inner(tokens, state, Some(on_node)).0
    }

    fn forward_bidirectional_inner<F>(
        &self,
        tokens: &[u32],
        state: &mut MetalLlamaState,
        mut trace: Option<F>,
    ) -> (Vec<f32>, MetalTokenStats)
    where
        F: FnMut(&str, usize, &[f32]),
    {
        assert!(!tokens.is_empty(), "forward_bidirectional requires at least 1 token");
        let t_len = tokens.len();
        assert!(
            t_len <= state.max_ctx,
            "Context limit exceeded: seq={t_len} > max_ctx={}",
            state.max_ctx
        );
        let seq_x = state
            .seq_x
            .as_ref()
            .expect("bidirectional Metal state requires seq_x");
        let d = self.cfg.embedding_length;
        let last = t_len - 1;
        let t0 = Instant::now();
        let mut total_gpu_ms = 0.0f64;
        let mut bytes_read: u64 = 0;

        self.write_embeddings_into(seq_x, tokens);
        if let Some(cb) = trace.as_mut() {
            let x = read_buf_f32(seq_x, t_len * d);
            cb("embd", 0, &x[last * d..(last + 1) * d]);
        }

        let tracing = trace.is_some();
        if tracing {
            for l in 0..self.cfg.block_count {
                let cmd = self.dev.queue.commandBuffer().unwrap();
                let enc = cmd.computeCommandEncoder().unwrap();
                self.encode_bidirectional_layer(&enc, l, t_len, state, seq_x);
                enc.endEncoding();
                cmd.commit();
                cmd.waitUntilCompleted();

                let gs = cmd.GPUStartTime();
                let ge = cmd.GPUEndTime();
                if ge > gs {
                    total_gpu_ms += (ge - gs) * 1000.0;
                }
                bytes_read += self.layers[l].layer_weight_bytes;

                if let Some(cb) = trace.as_mut() {
                    let last_chunk = ((t_len - 1) % MAX_PREFILL_CHUNK) + 1;
                    let last_in_chunk = last_chunk - 1;
                    let attn = read_buf_f32(&self.scratch.attn_out, last_chunk * d);
                    let ffn = read_buf_f32(&self.scratch.ffn_out, last_chunk * d);
                    cb("attn_out", l, &attn[last_in_chunk * d..(last_in_chunk + 1) * d]);
                    cb("ffn_out", l, &ffn[last_in_chunk * d..(last_in_chunk + 1) * d]);
                    let x = read_buf_f32(seq_x, t_len * d);
                    cb("l_out", l, &x[last * d..(last + 1) * d]);
                }
            }
        } else {
            let cmd = self.dev.queue.commandBuffer().unwrap();
            let enc = cmd.computeCommandEncoder().unwrap();
            for l in 0..self.cfg.block_count {
                self.encode_bidirectional_layer(&enc, l, t_len, state, seq_x);
                bytes_read += self.layers[l].layer_weight_bytes;
            }
            enc.endEncoding();
            cmd.commit();
            cmd.waitUntilCompleted();
            let gs = cmd.GPUStartTime();
            let ge = cmd.GPUEndTime();
            if ge > gs {
                total_gpu_ms += (ge - gs) * 1000.0;
            }
        }

        let cmd = self.dev.queue.commandBuffer().unwrap();
        let enc = cmd.computeCommandEncoder().unwrap();
        self.encode_copy(
            &enc,
            seq_x,
            last * d * 4,
            &self.scratch.x,
            0,
            d,
        );
        self.encode_rmsnorm(
            &enc,
            &self.scratch.x,
            self.output_norm,
            &self.scratch.x_norm,
            d,
            1,
        );
        self.encode_matvec(
            &enc,
            self.output_weight,
            &self.scratch.x_norm,
            &self.scratch.logits,
            d,
            self.cfg.vocab_size,
        );
        enc.endEncoding();
        cmd.commit();
        cmd.waitUntilCompleted();
        bytes_read += self.output_weight.byte_len as u64;
        let gs = cmd.GPUStartTime();
        let ge = cmd.GPUEndTime();
        if ge > gs {
            total_gpu_ms += (ge - gs) * 1000.0;
        }

        state.pos = t_len;
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        (
            read_buf_f32(&self.scratch.logits, self.cfg.vocab_size),
            MetalTokenStats {
                wall_ms,
                gpu_ms: if total_gpu_ms > 0.0 {
                    total_gpu_ms
                } else {
                    wall_ms
                },
                bytes_read,
            },
        )
    }

    fn encode_bidirectional_layer(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        l: usize,
        t_len: usize,
        state: &MetalLlamaState,
        seq_x: &MtlBuf,
    ) {
        let cfg = &self.cfg;
        let layer = &self.layers[l];
        let d = cfg.embedding_length;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let ffn_dim = cfg.feed_forward_length;

        // Pass A: fill K/V for every token.
        let mut offset = 0usize;
        while offset < t_len {
            let chunk = (t_len - offset).min(MAX_PREFILL_CHUNK);
            self.encode_copy(enc, seq_x, offset * d * 4, &self.scratch.x, 0, chunk * d);
            self.encode_rmsnorm(enc, &self.scratch.x, layer.attn_norm, &self.scratch.x_norm, d, chunk);
            self.encode_linear(enc, layer.attn_k, &self.scratch.x_norm, &self.scratch.k, d, kv_dim, chunk);
            self.encode_linear(enc, layer.attn_v, &self.scratch.x_norm, &self.scratch.v, d, kv_dim, chunk);
            if let Some(b) = layer.attn_k_bias {
                self.encode_bias(enc, &self.scratch.k, b, kv_dim, chunk);
            }
            if let Some(b) = layer.attn_v_bias {
                self.encode_bias(enc, &self.scratch.v, b, kv_dim, chunk);
            }
            if let Some(kn) = layer.attn_k_norm {
                self.encode_head_rmsnorm(enc, &self.scratch.k, kn, cfg.head_count_kv, cfg.head_dim, chunk);
            }
            self.encode_rope(enc, &self.scratch.k, cfg.head_count_kv, offset, chunk);
            self.encode_kv_append(enc, l, offset, chunk, state);
            offset += chunk;
        }

        // Pass B: Q, bidirectional attention, residual FFN.
        offset = 0;
        while offset < t_len {
            let chunk = (t_len - offset).min(MAX_PREFILL_CHUNK);
            self.encode_copy(enc, seq_x, offset * d * 4, &self.scratch.x, 0, chunk * d);
            self.encode_rmsnorm(enc, &self.scratch.x, layer.attn_norm, &self.scratch.x_norm, d, chunk);
            self.encode_linear(enc, layer.attn_q, &self.scratch.x_norm, &self.scratch.q, d, q_dim, chunk);
            if let Some(b) = layer.attn_q_bias {
                self.encode_bias(enc, &self.scratch.q, b, q_dim, chunk);
            }
            if let Some(qn) = layer.attn_q_norm {
                self.encode_head_rmsnorm(enc, &self.scratch.q, qn, cfg.head_count, cfg.head_dim, chunk);
            }
            self.encode_rope_ex(enc, &self.scratch.q, cfg.head_count, offset, chunk, true);
            self.encode_attention_ex(enc, l, offset, chunk, state, t_len as u32);
            self.encode_linear(
                enc,
                layer.attn_output,
                &self.scratch.attn_heads,
                &self.scratch.attn_out,
                q_dim,
                d,
                chunk,
            );
            self.encode_add_inplace(enc, &self.scratch.x, &self.scratch.attn_out, chunk * d);
            self.encode_rmsnorm(enc, &self.scratch.x, layer.ffn_norm, &self.scratch.x_norm, d, chunk);
            self.encode_linear(enc, layer.ffn_gate, &self.scratch.x_norm, &self.scratch.gate, d, ffn_dim, chunk);
            self.encode_linear(enc, layer.ffn_up, &self.scratch.x_norm, &self.scratch.up, d, ffn_dim, chunk);
            self.encode_swiglu(enc, chunk * ffn_dim);
            self.encode_linear(enc, layer.ffn_down, &self.scratch.gate, &self.scratch.ffn_out, ffn_dim, d, chunk);
            self.encode_add_inplace(enc, &self.scratch.x, &self.scratch.ffn_out, chunk * d);
            self.encode_copy(enc, &self.scratch.x, 0, seq_x, offset * d * 4, chunk * d);
            offset += chunk;
        }
    }
}

//! Metal single-command-buffer forward pass for Inkling-2-Mini (48 logical visits).
//!
//! All 48 layer visits + optional unembedding + final softcap are recorded into ONE
//! `MTLCommandBuffer` with a single `MTLComputeCommandEncoder` (zero CPU readback during MoE
//! routing!). Also provides `forward_token_traced` for `--backend metal --check` parity audits.

use std::ffi::c_void;
use std::io;
use std::ptr::NonNull;
use std::time::Instant;

use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
    MTLSize,
};

use crate::config::Inkling2Config;
use crate::gguf::{GgmlType, GgufFile};
use crate::metal::buffers::{
    F16ArenaBuilder, F16Slice, F32ArenaBuilder, F32Slice, IqGrids, MetalPrefillScratch,
    MetalScratch, MetalState, MtlBuf, WeightRef, ZeroCopyWeights, MAX_PREFILL_CHUNK,
};
use crate::metal::device::MetalDevice;
use crate::metal::MetalTokenStats;
use crate::mmap::MmapFile;
use crate::quant;

// ============================================================================
// Exact #[repr(C)] parameter structs matching kernels/*.metal
// ============================================================================

#[repr(C)]
struct MatvecParams {
    n_in: u32,
    n_out: u32,
    row_bytes: u32,
    _pad: u32,
}

#[repr(C)]
struct EmbedParams {
    token_id: u32,
    d_model: u32,
    row_bytes: u32,
    _pad: u32,
}

#[repr(C)]
struct RmsNormParams {
    n: u32,
    eps: f32,
}

#[repr(C)]
struct VecParams {
    n: u32,
    scalar: f32,
}

#[repr(C)]
struct SconvParams {
    channels: u32,
    kernel_size: u32,
    n_kv_heads: u32,
    head_dim: u32,
}

#[repr(C)]
struct AttnResParams {
    d_model: u32,
    count: u32,
    eps: f32,
    _pad: u32,
}

#[repr(C)]
struct LoopCtrlParams {
    d_model: u32,
    rank: u32,
    eps: f32,
    _pad: u32,
}

#[repr(C)]
struct MoeRouterParams {
    d_model: u32,
    n_experts: u32,
    top_k: u32,
    route_scale: f32,
}

#[repr(C)]
struct MoeGateUpParams {
    d_model: u32,
    ffn_dim: u32,
    row_bytes: u32,
    has_scale: u32,
    situ_beta: f32,
    situ_linear_beta: f32,
}

#[repr(C)]
struct MoeDownParams {
    d_model: u32,
    ffn_dim: u32,
    row_bytes: u32,
    has_scale: u32,
}

#[repr(C)]
struct MoeReduceParams {
    d_model: u32,
    top_k: u32,
}

#[repr(C)]
struct PrepAttnParams {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    d_rel: u32,
    is_local: u32,
    sliding_window: u32,
    kv_cap: u32,
    pos: u32,
    log_scale_floor: u32,
    qk_clip: f32,
    rel_clip: f32,
    rms_norm_eps: f32,
    log_scale_alpha: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
struct DecodeAttnParams {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    d_rel: u32,
    rel_extent: u32,
    is_local: u32,
    sliding_window: u32,
    pos: u32,
    n_entries: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

// --- Step 3: Batched / Chunked Prefill parameter structs (kernels/prefill.metal) ---

#[repr(C)]
struct BatchEmbedParams {
    t_len: u32,
    d_model: u32,
    row_bytes: u32,
    _pad: u32,
}

#[repr(C)]
struct BatchRmsNormParams {
    n: u32,
    t_len: u32,
    eps: f32,
    _pad: u32,
}

#[repr(C)]
struct BatchSconvParams {
    channels: u32,
    kernel_size: u32,
    n_kv_heads: u32,
    head_dim: u32,
    t_len: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
struct BatchAttnResParams {
    d_model: u32,
    count: u32,
    t_len: u32,
    eps: f32,
}

#[repr(C)]
struct BatchLoopCtrlParams {
    d_model: u32,
    rank: u32,
    t_len: u32,
    eps: f32,
}

#[repr(C)]
struct GemmParams {
    n_in: u32,
    n_out: u32,
    row_bytes: u32,
    t_len: u32,
}

#[repr(C)]
struct BatchMoeRouterParams {
    d_model: u32,
    n_experts: u32,
    top_k: u32,
    t_len: u32,
    route_scale: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
struct BatchMoeReduceParams {
    d_model: u32,
    top_k: u32,
    t_len: u32,
    _pad: u32,
}

#[repr(C)]
struct BatchPrepAttnParams {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    d_rel: u32,
    is_local: u32,
    sliding_window: u32,
    kv_cap: u32,
    pos_start: u32,
    t_len: u32,
    log_scale_floor: u32,
    qk_clip: f32,
    rel_clip: f32,
    rms_norm_eps: f32,
    log_scale_alpha: f32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
struct PrefillAttnParams {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    d_rel: u32,
    rel_extent: u32,
    is_local: u32,
    sliding_window: u32,
    pos_start: u32,
    t_len: u32,
    n_entries: u32,
    _pad0: u32,
    _pad1: u32,
}

// ============================================================================
// Layer & Model GPU descriptors
// ============================================================================

struct MetalLoopCtrl {
    msg_query: F32Slice,
    q_down: F16Slice,
    q_forget: F16Slice,
    q_gain: F16Slice,
    k_down: F16Slice,
    k_forget: F16Slice,
    k_gain: F16Slice,
    v_down: F16Slice,
    v_forget: F16Slice,
    v_gain: F16Slice,
    ffn_down: F16Slice,
    ffn_forget: F16Slice,
    ffn_gain: F16Slice,
}

struct MetalLayer {
    is_local: bool,
    attn_res_query: Option<F32Slice>,
    attn_norm: Option<F32Slice>,
    attn_q_inp_norm: Option<F32Slice>,
    attn_k_inp_norm: Option<F32Slice>,
    attn_v_inp_norm: Option<F32Slice>,

    attn_q: WeightRef,
    attn_k: WeightRef,
    attn_v: WeightRef,
    attn_rel: WeightRef,
    attn_gate: WeightRef,
    attn_sink: WeightRef,
    attn_output: WeightRef,

    attn_k_conv: F32Slice,
    attn_v_conv: F32Slice,
    attn_k_conv_proj: Option<WeightRef>,
    attn_v_conv_proj: Option<WeightRef>,
    attn_q_clip: F32Slice,
    attn_rel_clip: F32Slice,
    attn_rel_bias: F32Slice,
    attn_post_conv: F32Slice,

    ffn_res_query: F32Slice,
    ffn_norm: F32Slice,
    ffn_gate_inp: F16Slice,
    exp_probs_b: F32Slice,
    ffn_gate_up_exps: WeightRef,
    ffn_gate_up_scale: Option<F32Slice>,
    ffn_down_exps: WeightRef,
    ffn_down_scale: Option<F32Slice>,
    ffn_post_conv: F32Slice,

    loop_ctrl: Option<MetalLoopCtrl>,
    /// Precomputed active weight bytes read per visit (attention + 8 active MoE experts + F16/F32).
    active_weight_bytes: u64,
}

pub struct MetalModel<'a> {
    pub cfg: Inkling2Config,
    pub dev: MetalDevice,
    /// Keeps the underlying `mmap` alive for the lifetime of our zero-copy `MTLBuffer`s.
    mmap: &'a MmapFile,
    weights: ZeroCopyWeights,
    f32_arena: MtlBuf,
    f16_arena: MtlBuf,
    grids_buf: MtlBuf,
    scratch: MetalScratch,
    prefill_scratch: MetalPrefillScratch,

    token_embd: WeightRef,
    token_embd_norm: F32Slice,
    layers: Vec<MetalLayer>,
    output_res_query: F32Slice,
    output_norm: F32Slice,
    output_weight: WeightRef,
}

impl<'a> MetalModel<'a> {
    /// Loads Inkling-2-Mini onto the Metal GPU with zero-copy quantized weights.
    pub fn load(cfg: Inkling2Config, gguf: &GgufFile, mmap: &'a MmapFile) -> io::Result<Self> {
        let dev = MetalDevice::new()?;
        let mut weights = ZeroCopyWeights::new(&dev.device, mmap)?;
        let grids_buf = IqGrids::to_metal_buffer(&dev.device)?;
        let scratch = MetalScratch::new(&dev.device, &cfg)?;
        let prefill_scratch = MetalPrefillScratch::new(&dev.device, &cfg)?;
        let mut arena = F32ArenaBuilder::new();
        let mut f16_builder = F16ArenaBuilder::new();

        let token_embd = weights.bind_tensor(&dev.device, gguf, mmap, "token_embd.weight")?;
        let token_embd_norm = arena.push_gguf_tensor(gguf, mmap, "token_embd_norm.weight")?;
        let output_res_query = arena.push_gguf_tensor(gguf, mmap, "output_res_query.weight")?;
        let output_norm = arena.push_gguf_tensor(gguf, mmap, "output_norm.weight")?;
        let output_weight = weights.bind_tensor(&dev.device, gguf, mmap, "output.weight")?;

        let d = cfg.embedding_length;
        let top_k = cfg.expert_used_count;
        let ffn_dim = cfg.expert_ffn_length;

        let mut layers = Vec::with_capacity(cfg.block_count);
        for l in 0..cfg.block_count {
            let is_local = cfg.sliding_window_pattern[l];
            let p = format!("blk.{l}");

            let loop_ctrl = if l >= cfg.loop_start && l < cfg.loop_end {
                Some(MetalLoopCtrl {
                    msg_query: arena.push_gguf_tensor(gguf, mmap, &format!("{p}.loop_msg_query.weight"))?,
                    q_down: f16_builder.push_gguf_tensor(gguf, mmap, &format!("{p}.loop_q_ctrl_down.weight"))?,
                    q_forget: f16_builder.push_gguf_tensor(gguf, mmap, &format!("{p}.loop_q_ctrl_forget.weight"))?,
                    q_gain: f16_builder.push_gguf_tensor(gguf, mmap, &format!("{p}.loop_q_ctrl_gain.weight"))?,
                    k_down: f16_builder.push_gguf_tensor(gguf, mmap, &format!("{p}.loop_k_ctrl_down.weight"))?,
                    k_forget: f16_builder.push_gguf_tensor(gguf, mmap, &format!("{p}.loop_k_ctrl_forget.weight"))?,
                    k_gain: f16_builder.push_gguf_tensor(gguf, mmap, &format!("{p}.loop_k_ctrl_gain.weight"))?,
                    v_down: f16_builder.push_gguf_tensor(gguf, mmap, &format!("{p}.loop_v_ctrl_down.weight"))?,
                    v_forget: f16_builder.push_gguf_tensor(gguf, mmap, &format!("{p}.loop_v_ctrl_forget.weight"))?,
                    v_gain: f16_builder.push_gguf_tensor(gguf, mmap, &format!("{p}.loop_v_ctrl_gain.weight"))?,
                    ffn_down: f16_builder.push_gguf_tensor(gguf, mmap, &format!("{p}.loop_ffn_ctrl_down.weight"))?,
                    ffn_forget: f16_builder.push_gguf_tensor(gguf, mmap, &format!("{p}.loop_ffn_ctrl_forget.weight"))?,
                    ffn_gain: f16_builder.push_gguf_tensor(gguf, mmap, &format!("{p}.loop_ffn_ctrl_gain.weight"))?,
                })
            } else {
                None
            };

            let attn_q = weights.bind_tensor(&dev.device, gguf, mmap, &format!("{p}.attn_q.weight"))?;
            let attn_k = weights.bind_tensor(&dev.device, gguf, mmap, &format!("{p}.attn_k.weight"))?;
            let attn_v = weights.bind_tensor(&dev.device, gguf, mmap, &format!("{p}.attn_v.weight"))?;
            let attn_rel = weights.bind_tensor(&dev.device, gguf, mmap, &format!("{p}.attn_rel.weight"))?;
            let attn_gate = weights.bind_tensor(&dev.device, gguf, mmap, &format!("{p}.attn_gate.weight"))?;
            let attn_sink = weights.bind_tensor(&dev.device, gguf, mmap, &format!("{p}.attn_sink_proj.weight"))?;
            let attn_output = weights.bind_tensor(&dev.device, gguf, mmap, &format!("{p}.attn_output.weight"))?;

            let attn_k_conv_proj = if !is_local {
                Some(weights.bind_tensor(&dev.device, gguf, mmap, &format!("{p}.attn_k_conv_proj.weight"))?)
            } else {
                None
            };
            let attn_v_conv_proj = if !is_local {
                Some(weights.bind_tensor(&dev.device, gguf, mmap, &format!("{p}.attn_v_conv_proj.weight"))?)
            } else {
                None
            };

            let ffn_gate_up_exps =
                weights.bind_tensor(&dev.device, gguf, mmap, &format!("{p}.ffn_gate_up_exps.weight"))?;
            let ffn_down_exps =
                weights.bind_tensor(&dev.device, gguf, mmap, &format!("{p}.ffn_down_exps.weight"))?;
            let ffn_gate_inp = f16_builder.push_gguf_tensor(gguf, mmap, &format!("{p}.ffn_gate_inp.weight"))?;

            // Compute exact bytes read per visit (attention projections + router + 8 active experts).
            let gu_expert_bytes = (2 * ffn_dim) * quant::row_byte_len(ffn_gate_up_exps.ty, d);
            let dn_expert_bytes = d * quant::row_byte_len(ffn_down_exps.ty, ffn_dim);
            let mut active_weight_bytes = (attn_q.byte_len
                + attn_k.byte_len
                + attn_v.byte_len
                + attn_rel.byte_len
                + attn_gate.byte_len
                + attn_sink.byte_len
                + attn_output.byte_len
                + ffn_gate_inp.byte_len()
                + top_k * (gu_expert_bytes + dn_expert_bytes)) as u64;
            if let Some(ref kp) = attn_k_conv_proj {
                active_weight_bytes += kp.byte_len as u64;
            }
            if let Some(ref vp) = attn_v_conv_proj {
                active_weight_bytes += vp.byte_len as u64;
            }

            layers.push(MetalLayer {
                is_local,
                attn_res_query: arena.push_opt_gguf_tensor(gguf, mmap, &format!("{p}.attn_res_query.weight"))?,
                attn_norm: arena.push_opt_gguf_tensor(gguf, mmap, &format!("{p}.attn_norm.weight"))?,
                attn_q_inp_norm: arena.push_opt_gguf_tensor(gguf, mmap, &format!("{p}.attn_q_inp_norm.weight"))?,
                attn_k_inp_norm: arena.push_opt_gguf_tensor(gguf, mmap, &format!("{p}.attn_k_inp_norm.weight"))?,
                attn_v_inp_norm: arena.push_opt_gguf_tensor(gguf, mmap, &format!("{p}.attn_v_inp_norm.weight"))?,
                attn_q,
                attn_k,
                attn_v,
                attn_rel,
                attn_gate,
                attn_sink,
                attn_output,
                attn_k_conv: arena.push_gguf_tensor(gguf, mmap, &format!("{p}.attn_k_conv.weight"))?,
                attn_v_conv: arena.push_gguf_tensor(gguf, mmap, &format!("{p}.attn_v_conv.weight"))?,
                attn_k_conv_proj,
                attn_v_conv_proj,
                attn_q_clip: arena.push_gguf_tensor(gguf, mmap, &format!("{p}.attn_q_clip.weight"))?,
                attn_rel_clip: arena.push_gguf_tensor(gguf, mmap, &format!("{p}.attn_rel_clip.weight"))?,
                attn_rel_bias: arena.push_gguf_tensor(gguf, mmap, &format!("{p}.attn_rel_bias.weight"))?,
                attn_post_conv: arena.push_gguf_tensor(gguf, mmap, &format!("{p}.attn_post_conv.weight"))?,
                ffn_res_query: arena.push_gguf_tensor(gguf, mmap, &format!("{p}.ffn_res_query.weight"))?,
                ffn_norm: arena.push_gguf_tensor(gguf, mmap, &format!("{p}.ffn_norm.weight"))?,
                ffn_gate_inp,
                exp_probs_b: arena.push_gguf_tensor(gguf, mmap, &format!("{p}.exp_probs_b.bias"))?,
                ffn_gate_up_exps,
                ffn_gate_up_scale: arena.push_opt_gguf_tensor(gguf, mmap, &format!("{p}.ffn_gate_up_exps.scale"))?,
                ffn_down_exps,
                ffn_down_scale: arena.push_opt_gguf_tensor(gguf, mmap, &format!("{p}.ffn_down_exps.scale"))?,
                ffn_post_conv: arena.push_gguf_tensor(gguf, mmap, &format!("{p}.ffn_post_conv.weight"))?,
                loop_ctrl,
                active_weight_bytes,
            });
        }

        let f32_arena = arena.build(&dev.device)?;
        let f16_arena = f16_builder.build(&dev.device)?;

        Ok(Self {
            cfg,
            dev,
            mmap,
            weights,
            f32_arena,
            f16_arena,
            grids_buf,
            scratch,
            prefill_scratch,
            token_embd,
            token_embd_norm,
            layers,
            output_res_query,
            output_norm,
            output_weight,
        })
    }

    /// Allocates a fresh GPU sequence state (KV caches + conv histories) with the default context limit.
    pub fn new_state(&self) -> io::Result<MetalState> {
        MetalState::new(&self.dev.device, &self.cfg)
    }

    /// Allocates a fresh GPU sequence state with an explicit global KV context limit (clamped to `cfg.context_length`).
    pub fn new_state_with_max_ctx(&self, max_ctx: usize) -> io::Result<MetalState> {
        let clamped = max_ctx.min(self.cfg.context_length).max(16);
        MetalState::with_max_ctx(&self.dev.device, &self.cfg, clamped)
    }

    /// Runs one token through all 48 layer visits on the Metal GPU in a **single command buffer**,
    /// returning `(logits, MetalTokenStats)`.
    pub fn forward_token(
        &self,
        token_id: u32,
        state: &mut MetalState,
        compute_logits: bool,
    ) -> (Vec<f32>, MetalTokenStats) {
        let t0 = Instant::now();
        let d = self.cfg.embedding_length;
        let schedule = self.cfg.execution_schedule();

        // Fallback if token_embd isn't IQ4_XS: decode 1 row on CPU into shared embd_raw buffer.
        let gpu_embed = self.token_embd.ty == GgmlType::IQ4XS;
        if !gpu_embed {
            let mut row = vec![0.0f32; d];
            let slice = &self.mmap.as_bytes()
                [self.token_embd.offset..self.token_embd.offset + self.token_embd.byte_len];
            quant::read_row_f32(self.token_embd.ty, slice, d, token_id as usize, &mut row);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    row.as_ptr(),
                    self.scratch.embd_raw.contents().as_ptr() as *mut f32,
                    d,
                );
            }
        }

        let cmd = self
            .dev
            .queue
            .commandBuffer()
            .expect("commandBuffer failed");
        let enc = cmd
            .computeCommandEncoder()
            .expect("computeCommandEncoder failed");

        // 1. Embedding lookup + token_embd_norm -> bank[0]
        if gpu_embed {
            self.encode_embed_iq4_xs(&enc, token_id);
        }
        self.encode_rmsnorm(
            &enc,
            &self.scratch.embd_raw,
            0,
            self.token_embd_norm,
            &self.scratch.bank,
            0,
            d,
        );

        let mut n_blocks: usize = 1;
        let mut has_partial = false;
        let mut bytes_read: u64 = quant::row_byte_len(self.token_embd.ty, d) as u64;

        // 2. Walk all 48 logical visits inside the SAME command encoder
        for (visit_idx, &(phys_l, pass_idx)) in schedule.iter().enumerate() {
            bytes_read += self.encode_visit(
                &enc,
                visit_idx,
                phys_l,
                pass_idx,
                state,
                &mut n_blocks,
                &mut has_partial,
            );
        }

        // 3. Final depth residual mix -> output_norm -> unembedding -> softcap
        if compute_logits {
            let count = n_blocks + usize::from(has_partial);
            self.encode_attn_res_mix(
                &enc,
                &self.scratch.bank,
                count,
                self.output_res_query,
                0,
                &self.scratch.h_final,
            );
            self.encode_rmsnorm(
                &enc,
                &self.scratch.h_final,
                0,
                self.output_norm,
                &self.scratch.x_final,
                0,
                d,
            );
            self.encode_matvec(
                &enc,
                self.output_weight,
                &self.scratch.x_final,
                &self.scratch.logits,
                d,
                self.cfg.vocab_size_unpadded,
            );
            if self.cfg.final_logit_softcapping > 0.0 {
                self.encode_softcap(
                    &enc,
                    &self.scratch.logits,
                    self.cfg.vocab_size_unpadded,
                    self.cfg.final_logit_softcapping,
                );
            }
            bytes_read += self.output_weight.byte_len as u64;
        }

        enc.endEncoding();
        cmd.commit();
        cmd.waitUntilCompleted();

        state.pos += 1;

        let gpu_start = cmd.GPUStartTime();
        let gpu_end = cmd.GPUEndTime();
        let gpu_ms = if gpu_end > gpu_start {
            (gpu_end - gpu_start) * 1000.0
        } else {
            0.0
        };

        let logits = if compute_logits {
            MetalScratch::read_f32(&self.scratch.logits, self.cfg.vocab_size_unpadded)
        } else {
            Vec::new()
        };
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;

        (
            logits,
            MetalTokenStats {
                wall_ms,
                gpu_ms,
                bytes_read,
            },
        )
    }

    /// Diagnostic forward pass for `--backend metal --check`: commits after every visit so
    /// the caller's tracer receives `attn_out`, `ffn_moe_out`, and `l_out` for all 48 visits
    /// plus final `logits` to verify cosine similarity > 0.999 against CPU.
    pub fn forward_token_traced(
        &self,
        token_id: u32,
        state: &mut MetalState,
        compute_logits: bool,
        mut tracer: impl FnMut(&str, usize, &[f32]),
    ) -> Vec<f32> {
        let d = self.cfg.embedding_length;
        let schedule = self.cfg.execution_schedule();

        // Step 1: embedding + norm
        {
            let cmd = self.dev.queue.commandBuffer().unwrap();
            let enc = cmd.computeCommandEncoder().unwrap();
            if self.token_embd.ty == GgmlType::IQ4XS {
                self.encode_embed_iq4_xs(&enc, token_id);
            } else {
                let mut row = vec![0.0f32; d];
                let slice = &self.mmap.as_bytes()
                    [self.token_embd.offset..self.token_embd.offset + self.token_embd.byte_len];
                quant::read_row_f32(self.token_embd.ty, slice, d, token_id as usize, &mut row);
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        row.as_ptr(),
                        self.scratch.embd_raw.contents().as_ptr() as *mut f32,
                        d,
                    );
                }
            }
            self.encode_rmsnorm(
                &enc,
                &self.scratch.embd_raw,
                0,
                self.token_embd_norm,
                &self.scratch.bank,
                0,
                d,
            );
            enc.endEncoding();
            cmd.commit();
            cmd.waitUntilCompleted();
        }
        let embd_normed = MetalScratch::read_f32_offset(&self.scratch.bank, 0, d);
        tracer("embd_normed", 0, &embd_normed);

        let mut n_blocks: usize = 1;
        let mut has_partial = false;

        for (visit_idx, &(phys_l, pass_idx)) in schedule.iter().enumerate() {
            let cmd = self.dev.queue.commandBuffer().unwrap();
            let enc = cmd.computeCommandEncoder().unwrap();
            self.encode_visit(
                &enc,
                visit_idx,
                phys_l,
                pass_idx,
                state,
                &mut n_blocks,
                &mut has_partial,
            );
            enc.endEncoding();
            cmd.commit();
            cmd.waitUntilCompleted();

            let attn_out = MetalScratch::read_f32(&self.scratch.attn_conv_out, d);
            let moe_out = MetalScratch::read_f32(&self.scratch.moe_out, d);
            let l_out = MetalScratch::read_f32_offset(&self.scratch.bank, n_blocks * d, d);
            tracer("attn_out", visit_idx, &attn_out);
            tracer("ffn_moe_out", visit_idx, &moe_out);
            tracer("l_out", visit_idx, &l_out);
        }

        state.pos += 1;

        if !compute_logits {
            return Vec::new();
        }

        let cmd = self.dev.queue.commandBuffer().unwrap();
        let enc = cmd.computeCommandEncoder().unwrap();
        let count = n_blocks + usize::from(has_partial);
        self.encode_attn_res_mix(
            &enc,
            &self.scratch.bank,
            count,
            self.output_res_query,
            0,
            &self.scratch.h_final,
        );
        self.encode_rmsnorm(
            &enc,
            &self.scratch.h_final,
            0,
            self.output_norm,
            &self.scratch.x_final,
            0,
            d,
        );
        self.encode_matvec(
            &enc,
            self.output_weight,
            &self.scratch.x_final,
            &self.scratch.logits,
            d,
            self.cfg.vocab_size_unpadded,
        );
        if self.cfg.final_logit_softcapping > 0.0 {
            self.encode_softcap(
                &enc,
                &self.scratch.logits,
                self.cfg.vocab_size_unpadded,
                self.cfg.final_logit_softcapping,
            );
        }
        enc.endEncoding();
        cmd.commit();
        cmd.waitUntilCompleted();

        MetalScratch::read_f32(&self.scratch.logits, self.cfg.vocab_size_unpadded)
    }

    /// Runs a single decode token with per-stage GPU timing (`GPUStartTime`/`GPUEndTime`),
    /// returning `(category_name, gpu_ms, bytes_read, call_count)` sorted by category.
    pub fn profile_token(
        &self,
        token_id: u32,
        state: &mut MetalState,
    ) -> Vec<(String, f64, u64, usize)> {
        use std::collections::BTreeMap;

        let d = self.cfg.embedding_length;
        let d_bytes = d * 4;
        let n_heads = self.cfg.head_count[0];
        let n_kv = self.cfg.head_count_kv[0];
        let head_dim = self.cfg.head_dim;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv * head_dim;
        let rel_dim = n_heads * self.cfg.relative_length;
        let dyn_len = n_kv * self.cfg.shortconv_l_cache;
        let top_k = self.cfg.expert_used_count;
        let ffn_dim = self.cfg.expert_ffn_length;
        let schedule = self.cfg.execution_schedule();

        let mut acc: BTreeMap<String, (f64, u64, usize)> = BTreeMap::new();
        let mut record = |cat: String, ms: f64, bytes: u64| {
            let e = acc.entry(cat).or_insert((0.0, 0, 0));
            e.0 += ms;
            e.1 += bytes;
            e.2 += 1;
        };
        let run_timed = |f: &dyn Fn(&ProtocolObject<dyn MTLComputeCommandEncoder>)| -> f64 {
            let cmd = self.dev.queue.commandBuffer().unwrap();
            let enc = cmd.computeCommandEncoder().unwrap();
            f(&enc);
            enc.endEncoding();
            cmd.commit();
            cmd.waitUntilCompleted();
            let s = cmd.GPUStartTime();
            let e = cmd.GPUEndTime();
            if e > s { (e - s) * 1000.0 } else { 0.0 }
        };

        // 0. Embedding + norm
        let emb_ms = run_timed(&|enc| {
            if self.token_embd.ty == GgmlType::IQ4XS {
                self.encode_embed_iq4_xs(enc, token_id);
            }
            self.encode_rmsnorm(enc, &self.scratch.embd_raw, 0, self.token_embd_norm, &self.scratch.bank, 0, d);
        });
        record("00_embed".to_string(), emb_ms, quant::row_byte_len(self.token_embd.ty, d) as u64);

        let mut n_blocks: usize = 1;
        let mut has_partial = false;

        for (visit_idx, &(phys_l, pass_idx)) in schedule.iter().enumerate() {
            let layer = &self.layers[phys_l];
            let vstate = &state.visits[visit_idx];

            // A. Loop reset + AttnRes + pre-attn norm (excluding loop_ctrl)
            let ms_a = run_timed(&|enc| {
                if phys_l == self.cfg.loop_start && pass_idx > 0 {
                    self.encode_copy_vec(enc, &self.scratch.cur_pass_block0, 0, &self.scratch.prev_pass_blocks, 0, d);
                    self.encode_copy_vec(enc, &self.scratch.bank, n_blocks * d_bytes, &self.scratch.prev_pass_blocks, d_bytes, d);
                    self.encode_copy_vec(enc, &self.scratch.prelude_bank, 0, &self.scratch.bank, 0, 2 * d);
                }
                let bank_count = if phys_l == self.cfg.loop_start && pass_idx > 0 {
                    2
                } else {
                    n_blocks + usize::from(has_partial)
                };
                if phys_l == 0 {
                    self.encode_copy_vec(enc, &self.scratch.bank, 0, &self.scratch.h_q, 0, d);
                    self.encode_copy_vec(enc, &self.scratch.bank, 0, &self.scratch.h_k, 0, d);
                    self.encode_copy_vec(enc, &self.scratch.bank, 0, &self.scratch.h_v, 0, d);
                } else if layer.is_local {
                    let rq = layer.attn_res_query.unwrap();
                    self.encode_attn_res_mix(enc, &self.scratch.bank, bank_count, rq, 0, &self.scratch.h_q);
                    self.encode_copy_vec(enc, &self.scratch.h_q, 0, &self.scratch.h_k, 0, d);
                    self.encode_copy_vec(enc, &self.scratch.h_q, 0, &self.scratch.h_v, 0, d);
                } else {
                    let rq = layer.attn_res_query.unwrap();
                    self.encode_attn_res_mix(enc, &self.scratch.bank, bank_count, rq, 0, &self.scratch.h_q);
                    self.encode_attn_res_mix(enc, &self.scratch.bank, bank_count, rq, d_bytes, &self.scratch.h_k);
                    self.encode_attn_res_mix(enc, &self.scratch.bank, bank_count, rq, 2 * d_bytes, &self.scratch.h_v);
                }
            });
            if phys_l == self.cfg.loop_start && pass_idx > 0 {
                n_blocks = 1;
                has_partial = true;
            }
            record("01_attn_res_norm".to_string(), ms_a, 0);

            // B. Loop controllers (Q, K, V)
            if pass_idx > 0 {
                if let Some(lc) = &layer.loop_ctrl {
                    let ms_lc = run_timed(&|enc| {
                        self.encode_attn_res_mix(enc, &self.scratch.prev_pass_blocks, 2, lc.msg_query, d_bytes, &self.scratch.msg_buf);
                        self.encode_loop_ctrl(enc, &self.scratch.h_k, &self.scratch.msg_buf, lc.k_down, lc.k_forget, lc.k_gain);

                        self.encode_attn_res_mix(enc, &self.scratch.prev_pass_blocks, 2, lc.msg_query, 2 * d_bytes, &self.scratch.msg_buf);
                        self.encode_loop_ctrl(enc, &self.scratch.h_v, &self.scratch.msg_buf, lc.v_down, lc.v_forget, lc.v_gain);

                        self.encode_attn_res_mix(enc, &self.scratch.prev_pass_blocks, 2, lc.msg_query, 0, &self.scratch.msg_buf);
                        self.encode_loop_ctrl(enc, &self.scratch.h_q, &self.scratch.msg_buf, lc.q_down, lc.q_forget, lc.q_gain);
                    });
                    let lc_bytes = (lc.k_down.byte_len() + lc.k_forget.byte_len() + lc.k_gain.byte_len()
                        + lc.v_down.byte_len() + lc.v_forget.byte_len() + lc.v_gain.byte_len()
                        + lc.q_down.byte_len() + lc.q_forget.byte_len() + lc.q_gain.byte_len()) as u64;
                    record("02_loop_ctrl".to_string(), ms_lc, lc_bytes);
                }
            }

            // C. Pre-attn RMSNorm
            let ms_norm = run_timed(&|enc| {
                if layer.is_local {
                    let wn = layer.attn_norm.unwrap();
                    self.encode_rmsnorm(enc, &self.scratch.h_q, 0, wn, &self.scratch.x_q, 0, d);
                    if pass_idx == 0 {
                        self.encode_copy_vec(enc, &self.scratch.x_q, 0, &self.scratch.x_k, 0, d);
                        self.encode_copy_vec(enc, &self.scratch.x_q, 0, &self.scratch.x_v, 0, d);
                    } else {
                        self.encode_rmsnorm(enc, &self.scratch.h_k, 0, wn, &self.scratch.x_k, 0, d);
                        self.encode_rmsnorm(enc, &self.scratch.h_v, 0, wn, &self.scratch.x_v, 0, d);
                    }
                } else {
                    self.encode_rmsnorm(enc, &self.scratch.h_q, 0, layer.attn_q_inp_norm.unwrap(), &self.scratch.x_q, 0, d);
                    self.encode_rmsnorm(enc, &self.scratch.h_k, 0, layer.attn_k_inp_norm.unwrap(), &self.scratch.x_k, 0, d);
                    self.encode_rmsnorm(enc, &self.scratch.h_v, 0, layer.attn_v_inp_norm.unwrap(), &self.scratch.x_v, 0, d);
                }
            });
            record("01_attn_res_norm".to_string(), ms_norm, 0);

            // D. Attention projections (Q/K/V/Rel/Gate/Sink + dyn_conv_proj)
            let ms_ap = run_timed(&|enc| {
                self.encode_matvec(enc, layer.attn_q, &self.scratch.x_q, &self.scratch.q, d, q_dim);
                self.encode_matvec(enc, layer.attn_k, &self.scratch.x_k, &self.scratch.k_raw, d, kv_dim);
                self.encode_matvec(enc, layer.attn_v, &self.scratch.x_v, &self.scratch.v_raw, d, kv_dim);
                self.encode_matvec(enc, layer.attn_rel, &self.scratch.x_q, &self.scratch.r, d, rel_dim);
                self.encode_matvec(enc, layer.attn_gate, &self.scratch.x_q, &self.scratch.gate, d, q_dim);
                self.encode_matvec(enc, layer.attn_sink, &self.scratch.x_q, &self.scratch.sink, d, n_heads);
                if !layer.is_local {
                    self.encode_matvec(enc, layer.attn_k_conv_proj.unwrap(), &self.scratch.x_k, &self.scratch.dyn_k, d, dyn_len);
                    self.encode_matvec(enc, layer.attn_v_conv_proj.unwrap(), &self.scratch.x_v, &self.scratch.dyn_v, d, dyn_len);
                }
            });
            let mut ap_bytes = (layer.attn_q.byte_len + layer.attn_k.byte_len + layer.attn_v.byte_len
                + layer.attn_rel.byte_len + layer.attn_gate.byte_len + layer.attn_sink.byte_len) as u64;
            if let Some(ref kp) = layer.attn_k_conv_proj { ap_bytes += kp.byte_len as u64; }
            if let Some(ref vp) = layer.attn_v_conv_proj { ap_bytes += vp.byte_len as u64; }
            record("03_attn_proj".to_string(), ms_ap, ap_bytes);

            // E. Attention core (sconv + prep + decode_attn)
            let n_entries = if layer.is_local {
                (state.pos + 1).min(vstate.cap)
            } else {
                state.pos + 1
            };
            let prep_p = PrepAttnParams {
                n_heads: n_heads as u32,
                n_kv_heads: n_kv as u32,
                head_dim: head_dim as u32,
                d_rel: self.cfg.relative_length as u32,
                is_local: u32::from(layer.is_local),
                sliding_window: self.cfg.sliding_window as u32,
                kv_cap: vstate.cap as u32,
                pos: state.pos as u32,
                log_scale_floor: self.cfg.log_scale_floor as u32,
                qk_clip: self.cfg.qk_clip,
                rel_clip: self.cfg.relative_clip,
                rms_norm_eps: self.cfg.rms_norm_eps,
                log_scale_alpha: self.cfg.log_scale_alpha,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let dec_p = DecodeAttnParams {
                n_heads: n_heads as u32,
                n_kv_heads: n_kv as u32,
                head_dim: head_dim as u32,
                d_rel: self.cfg.relative_length as u32,
                rel_extent: self.cfg.relative_extent as u32,
                is_local: u32::from(layer.is_local),
                sliding_window: self.cfg.sliding_window as u32,
                pos: state.pos as u32,
                n_entries: n_entries as u32,
                _pad0: 0, _pad1: 0, _pad2: 0,
            };
            let ms_ac = run_timed(&|enc| {
                if layer.is_local {
                    self.encode_static_sconv(enc, &self.scratch.k_raw, layer.attn_k_conv, &vstate.k_sconv_hist, &self.scratch.k, kv_dim);
                    self.encode_static_sconv(enc, &self.scratch.v_raw, layer.attn_v_conv, &vstate.v_sconv_hist, &self.scratch.v, kv_dim);
                } else {
                    self.encode_dynamic_sconv(enc, &self.scratch.k_raw, layer.attn_k_conv, &self.scratch.dyn_k, &vstate.k_sconv_hist, &self.scratch.k, kv_dim);
                    self.encode_dynamic_sconv(enc, &self.scratch.v_raw, layer.attn_v_conv, &self.scratch.dyn_v, &vstate.v_sconv_hist, &self.scratch.v, kv_dim);
                }
                self.encode_prepare_qkvr(enc, layer, vstate, &prep_p);
                self.encode_decode_attention(enc, layer, vstate, &dec_p);
            });
            record("04_attn_core".to_string(), ms_ac, (n_entries * kv_dim * 2 * 2) as u64);

            // Attn output projection
            let ms_ao = run_timed(&|enc| {
                self.encode_matvec(enc, layer.attn_output, &self.scratch.attn_out_heads, &self.scratch.attn_proj, q_dim, d);
            });
            record("03_attn_proj".to_string(), ms_ao, layer.attn_output.byte_len as u64);

            // F. Post-attn conv + bank update + FFN AttnRes
            let ms_post1 = run_timed(&|enc| {
                let mut nb = n_blocks;
                let mut hp = has_partial;
                if phys_l > 0 && phys_l % self.cfg.attn_res_block_size == 0 {
                    if phys_l == self.cfg.loop_start + self.cfg.attn_res_block_size {
                        self.encode_copy_vec(enc, &self.scratch.bank, nb * d_bytes, &self.scratch.cur_pass_block0, 0, d);
                    }
                    if hp { nb += 1; hp = false; }
                }
                self.encode_static_sconv(enc, &self.scratch.attn_proj, layer.attn_post_conv, &vstate.attn_post_hist, &self.scratch.attn_conv_out, d);
                let partial_off = nb * d_bytes;
                if hp {
                    self.encode_add_inplace(enc, &self.scratch.bank, partial_off, &self.scratch.attn_conv_out, d);
                } else {
                    self.encode_copy_vec(enc, &self.scratch.attn_conv_out, 0, &self.scratch.bank, partial_off, d);
                    hp = true;
                }
                self.encode_attn_res_mix(enc, &self.scratch.bank, nb + usize::from(hp), layer.ffn_res_query, 0, &self.scratch.h_ffn);
            });
            if phys_l > 0 && phys_l % self.cfg.attn_res_block_size == 0 && has_partial {
                n_blocks += 1;
                has_partial = false;
            }
            if !has_partial { has_partial = true; }
            record("08_post_conv_small".to_string(), ms_post1, 0);

            // FFN loop controller
            if pass_idx > 0 {
                if let Some(lc) = &layer.loop_ctrl {
                    let ms_lc = run_timed(&|enc| {
                        self.encode_attn_res_mix(enc, &self.scratch.prev_pass_blocks, 2, lc.msg_query, 3 * d_bytes, &self.scratch.msg_buf);
                        self.encode_loop_ctrl(enc, &self.scratch.h_ffn, &self.scratch.msg_buf, lc.ffn_down, lc.ffn_forget, lc.ffn_gain);
                    });
                    let lc_bytes = (lc.ffn_down.byte_len() + lc.ffn_forget.byte_len() + lc.ffn_gain.byte_len()) as u64;
                    record("02_loop_ctrl".to_string(), ms_lc, lc_bytes);
                }
            }

            // FFN norm + MoE router
            let ms_rt = run_timed(&|enc| {
                self.encode_rmsnorm(enc, &self.scratch.h_ffn, 0, layer.ffn_norm, &self.scratch.x_ffn, 0, d);
                let rp = MoeRouterParams {
                    d_model: d as u32,
                    n_experts: self.cfg.expert_count as u32,
                    top_k: top_k as u32,
                    route_scale: self.cfg.expert_weights_scale,
                };
                enc.setComputePipelineState(self.dev.pipeline("moe_router_scores_f16"));
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(&*self.scratch.x_ffn), 0, 0);
                    enc.setBuffer_offset_atIndex(Some(&*self.f16_arena), layer.ffn_gate_inp.offset, 1);
                    enc.setBuffer_offset_atIndex(Some(&*self.scratch.router_logits), 0, 2);
                    set_bytes(enc, &rp, 3);
                }
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    size1d(self.cfg.expert_count.div_ceil(8)),
                    size1d(128),
                );
                enc.setComputePipelineState(self.dev.pipeline("moe_router_top8_select_f32"));
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(&*self.scratch.router_logits), 0, 0);
                    enc.setBuffer_offset_atIndex(Some(&*self.f32_arena), layer.exp_probs_b.offset, 1);
                    enc.setBuffer_offset_atIndex(Some(&*self.scratch.expert_ids), 0, 2);
                    enc.setBuffer_offset_atIndex(Some(&*self.scratch.expert_weights), 0, 3);
                    set_bytes(enc, &rp, 4);
                }
                enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(1), size1d(32));
            });
            record("05_moe_router".to_string(), ms_rt, layer.ffn_gate_inp.byte_len() as u64);

            // MoE gate_up
            let gu_w = layer.ffn_gate_up_exps;
            let gu_bytes = (top_k * 2 * ffn_dim * quant::row_byte_len(gu_w.ty, d)) as u64;
            let ms_gu = run_timed(&|enc| {
                let gup = MoeGateUpParams {
                    d_model: d as u32,
                    ffn_dim: ffn_dim as u32,
                    row_bytes: quant::row_byte_len(gu_w.ty, d) as u32,
                    has_scale: u32::from(layer.ffn_gate_up_scale.is_some()),
                    situ_beta: self.cfg.situ_beta,
                    situ_linear_beta: self.cfg.situ_linear_beta,
                };
                enc.setComputePipelineState(self.dev.moe_gate_up_pipeline(gu_w.ty));
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(&*self.weights.buffers[gu_w.buf_idx]), gu_w.offset, 0);
                    enc.setBuffer_offset_atIndex(Some(&*self.scratch.x_ffn), 0, 1);
                    enc.setBuffer_offset_atIndex(Some(&*self.scratch.expert_ids), 0, 2);
                    if let Some(sc) = layer.ffn_gate_up_scale {
                        enc.setBuffer_offset_atIndex(Some(&*self.f32_arena), sc.offset, 3);
                    } else {
                        enc.setBuffer_offset_atIndex(Some(&*self.scratch.dummy_f32), 0, 3);
                    }
                    enc.setBuffer_offset_atIndex(Some(&*self.scratch.moe_hidden), 0, 4);
                    enc.setBuffer_offset_atIndex(Some(&*self.grids_buf), 0, 5);
                    set_bytes(enc, &gup, 6);
                }
                let pairs_per_tg = if matches!(gu_w.ty, GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ2S | GgmlType::IQ1S) { 8 } else { 4 };
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize { width: ffn_dim.div_ceil(pairs_per_tg), height: top_k, depth: 1 },
                    size1d(128),
                );
            });
            record(format!("06_moe_gate_up_{:?}", gu_w.ty), ms_gu, gu_bytes);

            // MoE down
            let dn_w = layer.ffn_down_exps;
            let dn_bytes = (top_k * d * quant::row_byte_len(dn_w.ty, ffn_dim)) as u64;
            let ms_dn = run_timed(&|enc| {
                let dnp = MoeDownParams {
                    d_model: d as u32,
                    ffn_dim: ffn_dim as u32,
                    row_bytes: quant::row_byte_len(dn_w.ty, ffn_dim) as u32,
                    has_scale: u32::from(layer.ffn_down_scale.is_some()),
                };
                enc.setComputePipelineState(self.dev.moe_down_pipeline(dn_w.ty));
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(&*self.weights.buffers[dn_w.buf_idx]), dn_w.offset, 0);
                    enc.setBuffer_offset_atIndex(Some(&*self.scratch.moe_hidden), 0, 1);
                    enc.setBuffer_offset_atIndex(Some(&*self.scratch.expert_ids), 0, 2);
                    enc.setBuffer_offset_atIndex(Some(&*self.scratch.expert_weights), 0, 3);
                    if let Some(sc) = layer.ffn_down_scale {
                        enc.setBuffer_offset_atIndex(Some(&*self.f32_arena), sc.offset, 4);
                    } else {
                        enc.setBuffer_offset_atIndex(Some(&*self.scratch.dummy_f32), 0, 4);
                    }
                    enc.setBuffer_offset_atIndex(Some(&*self.scratch.moe_partials), 0, 5);
                    enc.setBuffer_offset_atIndex(Some(&*self.grids_buf), 0, 6);
                    set_bytes(enc, &dnp, 7);
                }
                let rows_per_tg = if dn_w.ty == GgmlType::Q2_0 { 16 } else { 8 };
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize { width: d.div_ceil(rows_per_tg), height: top_k, depth: 1 },
                    size1d(128),
                );
            });
            record(format!("07_moe_down_{:?}", dn_w.ty), ms_dn, dn_bytes);

            // Reduce + post-FFN conv + prelude snapshot
            let partial_off = n_blocks * d_bytes;
            let ms_post2 = run_timed(&|enc| {
                let red_p = MoeReduceParams { d_model: d as u32, top_k: top_k as u32 };
                enc.setComputePipelineState(self.dev.pipeline("moe_reduce_topk_f32"));
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(&*self.scratch.moe_partials), 0, 0);
                    enc.setBuffer_offset_atIndex(Some(&*self.scratch.moe_out), 0, 1);
                    set_bytes(enc, &red_p, 2);
                }
                enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(d.div_ceil(256)), size1d(256));
                self.encode_static_sconv(enc, &self.scratch.moe_out, layer.ffn_post_conv, &vstate.ffn_post_hist, &self.scratch.ffn_conv_out, d);
                self.encode_add_inplace(enc, &self.scratch.bank, partial_off, &self.scratch.ffn_conv_out, d);
                if phys_l == self.cfg.loop_start - 1 {
                    self.encode_copy_vec(enc, &self.scratch.bank, 0, &self.scratch.prelude_bank, 0, 2 * d);
                }
            });
            record("08_post_conv_small".to_string(), ms_post2, 0);
        }

        // Unembed
        let ms_un = run_timed(&|enc| {
            let count = n_blocks + usize::from(has_partial);
            self.encode_attn_res_mix(enc, &self.scratch.bank, count, self.output_res_query, 0, &self.scratch.h_final);
            self.encode_rmsnorm(enc, &self.scratch.h_final, 0, self.output_norm, &self.scratch.x_final, 0, d);
            self.encode_matvec(enc, self.output_weight, &self.scratch.x_final, &self.scratch.logits, d, self.cfg.vocab_size_unpadded);
            if self.cfg.final_logit_softcapping > 0.0 {
                self.encode_softcap(enc, &self.scratch.logits, self.cfg.vocab_size_unpadded, self.cfg.final_logit_softcapping);
            }
        });
        record(format!("09_unembed_{:?}", self.output_weight.ty), ms_un, self.output_weight.byte_len as u64);

        state.pos += 1;
        acc.into_iter().map(|(k, (ms, b, c))| (k, ms, b, c)).collect()
    }

    /// Encodes one logical visit (Attention + MoE + AttnRes + Loop Controllers) into `enc`.
    #[allow(clippy::too_many_arguments)]
    fn encode_visit(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        visit_idx: usize,
        phys_l: usize,
        pass_idx: usize,
        state: &MetalState,
        n_blocks: &mut usize,
        has_partial: &mut bool,
    ) -> u64 {
        let d = self.cfg.embedding_length;
        let d_bytes = d * 4;
        let n_heads = self.cfg.head_count[0];
        let n_kv = self.cfg.head_count_kv[0];
        let head_dim = self.cfg.head_dim;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv * head_dim;
        let rel_dim = n_heads * self.cfg.relative_length;
        let dyn_len = n_kv * self.cfg.shortconv_l_cache;

        // Re-entering loop core on pass 1 or 2:
        // 1. Freeze previous pass's [l_out_11, l_out_17] into `prev_pass_blocks`.
        // 2. Restore `bank` from `prelude_bank` (`n_blocks = 1, has_partial = true`).
        if phys_l == self.cfg.loop_start && pass_idx > 0 {
            self.encode_copy_vec(enc, &self.scratch.cur_pass_block0, 0, &self.scratch.prev_pass_blocks, 0, d);
            self.encode_copy_vec(
                enc,
                &self.scratch.bank,
                (*n_blocks) * d_bytes,
                &self.scratch.prev_pass_blocks,
                d_bytes,
                d,
            );
            self.encode_copy_vec(enc, &self.scratch.prelude_bank, 0, &self.scratch.bank, 0, 2 * d);
            *n_blocks = 1;
            *has_partial = true;
        }

        let layer = &self.layers[phys_l];
        let vstate = &state.visits[visit_idx];
        let bank_count = *n_blocks + usize::from(*has_partial);

        // --- A. Depth residual mix for Attention ---
        if phys_l == 0 {
            self.encode_copy_vec(enc, &self.scratch.bank, 0, &self.scratch.h_q, 0, d);
            self.encode_copy_vec(enc, &self.scratch.bank, 0, &self.scratch.h_k, 0, d);
            self.encode_copy_vec(enc, &self.scratch.bank, 0, &self.scratch.h_v, 0, d);
        } else if layer.is_local {
            let rq = layer.attn_res_query.unwrap();
            self.encode_attn_res_mix(enc, &self.scratch.bank, bank_count, rq, 0, &self.scratch.h_q);
            self.encode_copy_vec(enc, &self.scratch.h_q, 0, &self.scratch.h_k, 0, d);
            self.encode_copy_vec(enc, &self.scratch.h_q, 0, &self.scratch.h_v, 0, d);
        } else {
            let rq = layer.attn_res_query.unwrap();
            self.encode_attn_res_mix(enc, &self.scratch.bank, bank_count, rq, 0, &self.scratch.h_q);
            self.encode_attn_res_mix(enc, &self.scratch.bank, bank_count, rq, d_bytes, &self.scratch.h_k);
            self.encode_attn_res_mix(enc, &self.scratch.bank, bank_count, rq, 2 * d_bytes, &self.scratch.h_v);
        }

        // --- B. Loop message controllers on core passes 1 & 2 ---
        if pass_idx > 0 {
            if let Some(lc) = &layer.loop_ctrl {
                // K controller (msg_query slot 1 = [d..2d])
                self.encode_attn_res_mix(enc, &self.scratch.prev_pass_blocks, 2, lc.msg_query, d_bytes, &self.scratch.msg_buf);
                self.encode_loop_ctrl(enc, &self.scratch.h_k, &self.scratch.msg_buf, lc.k_down, lc.k_forget, lc.k_gain);

                // V controller (msg_query slot 2 = [2d..3d])
                self.encode_attn_res_mix(enc, &self.scratch.prev_pass_blocks, 2, lc.msg_query, 2 * d_bytes, &self.scratch.msg_buf);
                self.encode_loop_ctrl(enc, &self.scratch.h_v, &self.scratch.msg_buf, lc.v_down, lc.v_forget, lc.v_gain);

                // Q controller (msg_query slot 0 = [0..d])
                self.encode_attn_res_mix(enc, &self.scratch.prev_pass_blocks, 2, lc.msg_query, 0, &self.scratch.msg_buf);
                self.encode_loop_ctrl(enc, &self.scratch.h_q, &self.scratch.msg_buf, lc.q_down, lc.q_forget, lc.q_gain);
            }
        }

        // --- C. Pre-attention RMSNorm ---
        if layer.is_local {
            let wn = layer.attn_norm.unwrap();
            self.encode_rmsnorm(enc, &self.scratch.h_q, 0, wn, &self.scratch.x_q, 0, d);
            if pass_idx == 0 {
                self.encode_copy_vec(enc, &self.scratch.x_q, 0, &self.scratch.x_k, 0, d);
                self.encode_copy_vec(enc, &self.scratch.x_q, 0, &self.scratch.x_v, 0, d);
            } else {
                self.encode_rmsnorm(enc, &self.scratch.h_k, 0, wn, &self.scratch.x_k, 0, d);
                self.encode_rmsnorm(enc, &self.scratch.h_v, 0, wn, &self.scratch.x_v, 0, d);
            }
        } else {
            self.encode_rmsnorm(enc, &self.scratch.h_q, 0, layer.attn_q_inp_norm.unwrap(), &self.scratch.x_q, 0, d);
            self.encode_rmsnorm(enc, &self.scratch.h_k, 0, layer.attn_k_inp_norm.unwrap(), &self.scratch.x_k, 0, d);
            self.encode_rmsnorm(enc, &self.scratch.h_v, 0, layer.attn_v_inp_norm.unwrap(), &self.scratch.x_v, 0, d);
        }

        // --- D. Q, K, V, Rel, Gate, Sink projections ---
        self.encode_matvec(enc, layer.attn_q, &self.scratch.x_q, &self.scratch.q, d, q_dim);
        self.encode_matvec(enc, layer.attn_k, &self.scratch.x_k, &self.scratch.k_raw, d, kv_dim);
        self.encode_matvec(enc, layer.attn_v, &self.scratch.x_v, &self.scratch.v_raw, d, kv_dim);
        self.encode_matvec(enc, layer.attn_rel, &self.scratch.x_q, &self.scratch.r, d, rel_dim);
        self.encode_matvec(enc, layer.attn_gate, &self.scratch.x_q, &self.scratch.gate, d, q_dim);
        self.encode_matvec(enc, layer.attn_sink, &self.scratch.x_q, &self.scratch.sink, d, n_heads);

        // Causal 4-tap short convolutions on K and V
        if layer.is_local {
            self.encode_static_sconv(enc, &self.scratch.k_raw, layer.attn_k_conv, &vstate.k_sconv_hist, &self.scratch.k, kv_dim);
            self.encode_static_sconv(enc, &self.scratch.v_raw, layer.attn_v_conv, &vstate.v_sconv_hist, &self.scratch.v, kv_dim);
        } else {
            self.encode_matvec(enc, layer.attn_k_conv_proj.unwrap(), &self.scratch.x_k, &self.scratch.dyn_k, d, dyn_len);
            self.encode_matvec(enc, layer.attn_v_conv_proj.unwrap(), &self.scratch.x_v, &self.scratch.dyn_v, d, dyn_len);
            self.encode_dynamic_sconv(enc, &self.scratch.k_raw, layer.attn_k_conv, &self.scratch.dyn_k, &vstate.k_sconv_hist, &self.scratch.k, kv_dim);
            self.encode_dynamic_sconv(enc, &self.scratch.v_raw, layer.attn_v_conv, &self.scratch.dyn_v, &vstate.v_sconv_hist, &self.scratch.v, kv_dim);
        }

        // --- E. L2 clip Q/K/R, unit-norm V, append KV cache, and fused decode attention + gate ---
        let prep_p = PrepAttnParams {
            n_heads: n_heads as u32,
            n_kv_heads: n_kv as u32,
            head_dim: head_dim as u32,
            d_rel: self.cfg.relative_length as u32,
            is_local: u32::from(layer.is_local),
            sliding_window: self.cfg.sliding_window as u32,
            kv_cap: vstate.cap as u32,
            pos: state.pos as u32,
            log_scale_floor: self.cfg.log_scale_floor as u32,
            qk_clip: self.cfg.qk_clip,
            rel_clip: self.cfg.relative_clip,
            rms_norm_eps: self.cfg.rms_norm_eps,
            log_scale_alpha: self.cfg.log_scale_alpha,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        self.encode_prepare_qkvr(enc, layer, vstate, &prep_p);

        let n_entries = if layer.is_local {
            (state.pos + 1).min(vstate.cap)
        } else {
            state.pos + 1
        };
        let dec_p = DecodeAttnParams {
            n_heads: n_heads as u32,
            n_kv_heads: n_kv as u32,
            head_dim: head_dim as u32,
            d_rel: self.cfg.relative_length as u32,
            rel_extent: self.cfg.relative_extent as u32,
            is_local: u32::from(layer.is_local),
            sliding_window: self.cfg.sliding_window as u32,
            pos: state.pos as u32,
            n_entries: n_entries as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        self.encode_decode_attention(enc, layer, vstate, &dec_p);

        self.encode_matvec(enc, layer.attn_output, &self.scratch.attn_out_heads, &self.scratch.attn_proj, q_dim, d);

        // --- F. Post-attention short conv -> block boundary check -> update depth residual bank ---
        if phys_l > 0 && phys_l % self.cfg.attn_res_block_size == 0 {
            if phys_l == self.cfg.loop_start + self.cfg.attn_res_block_size {
                // Layer 12 boundary: save l_out_11 for next loop pass
                self.encode_copy_vec(
                    enc,
                    &self.scratch.bank,
                    (*n_blocks) * d_bytes,
                    &self.scratch.cur_pass_block0,
                    0,
                    d,
                );
            }
            if *has_partial {
                *n_blocks += 1;
                *has_partial = false;
            }
        }
        self.encode_static_sconv(
            enc,
            &self.scratch.attn_proj,
            layer.attn_post_conv,
            &vstate.attn_post_hist,
            &self.scratch.attn_conv_out,
            d,
        );
        let partial_off = (*n_blocks) * d_bytes;
        if *has_partial {
            self.encode_add_inplace(enc, &self.scratch.bank, partial_off, &self.scratch.attn_conv_out, d);
        } else {
            self.encode_copy_vec(enc, &self.scratch.attn_conv_out, 0, &self.scratch.bank, partial_off, d);
            *has_partial = true;
        }

        // --- G. Depth residual mix + loop controller + GPU-native sparse MoE ---
        let bank_count_ffn = *n_blocks + usize::from(*has_partial);
        self.encode_attn_res_mix(enc, &self.scratch.bank, bank_count_ffn, layer.ffn_res_query, 0, &self.scratch.h_ffn);
        if pass_idx > 0 {
            if let Some(lc) = &layer.loop_ctrl {
                self.encode_attn_res_mix(enc, &self.scratch.prev_pass_blocks, 2, lc.msg_query, 3 * d_bytes, &self.scratch.msg_buf);
                self.encode_loop_ctrl(enc, &self.scratch.h_ffn, &self.scratch.msg_buf, lc.ffn_down, lc.ffn_forget, lc.ffn_gain);
            }
        }

        self.encode_rmsnorm(enc, &self.scratch.h_ffn, 0, layer.ffn_norm, &self.scratch.x_ffn, 0, d);
        self.encode_moe(enc, layer);

        self.encode_static_sconv(
            enc,
            &self.scratch.moe_out,
            layer.ffn_post_conv,
            &vstate.ffn_post_hist,
            &self.scratch.ffn_conv_out,
            d,
        );
        self.encode_add_inplace(enc, &self.scratch.bank, partial_off, &self.scratch.ffn_conv_out, d);

        // Save prelude bank right after layer 5 finishes
        if phys_l == self.cfg.loop_start - 1 {
            self.encode_copy_vec(enc, &self.scratch.bank, 0, &self.scratch.prelude_bank, 0, 2 * d);
        }

        // Account for KV bytes read by this visit's attention (K + V in f32).
        let kv_read_bytes = (n_entries * kv_dim * 2 * 2) as u64;
        layer.active_weight_bytes + kv_read_bytes
    }

    // ========================================================================
    // Low-level kernel dispatch helpers
    // ========================================================================

    fn encode_embed_iq4_xs(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        token_id: u32,
    ) {
        let d = self.cfg.embedding_length;
        let row_bytes = quant::row_byte_len(self.token_embd.ty, d);
        let p = EmbedParams {
            token_id,
            d_model: d as u32,
            row_bytes: row_bytes as u32,
            _pad: 0,
        };
        let pso = self.dev.pipeline("embed_lookup_iq4_xs");
        enc.setComputePipelineState(pso);
        unsafe {
            enc.setBuffer_offset_atIndex(
                Some(&*self.weights.buffers[self.token_embd.buf_idx]),
                self.token_embd.offset,
                0,
            );
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.embd_raw), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&*self.grids_buf), 0, 2);
            set_bytes(enc, &p, 3);
        }
        let n_blocks = d / 256;
        enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(n_blocks), size1d(128));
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
        let rows_per_tg = if matches!(
            w.ty,
            GgmlType::Q8_0 | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::IQ4XS
        ) {
            16
        } else {
            8
        };
        let n_tg = n_out.div_ceil(rows_per_tg);
        enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(n_tg), size1d(128));
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_rmsnorm(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x: &MtlBuf,
        x_off: usize,
        weight: F32Slice,
        out: &MtlBuf,
        out_off: usize,
        n: usize,
    ) {
        let p = RmsNormParams {
            n: n as u32,
            eps: self.cfg.rms_norm_eps,
        };
        enc.setComputePipelineState(self.dev.pipeline("rmsnorm_f32"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&**x), x_off, 0);
            enc.setBuffer_offset_atIndex(Some(&*self.f32_arena), weight.offset, 1);
            enc.setBuffer_offset_atIndex(Some(&**out), out_off, 2);
            set_bytes(enc, &p, 3);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(1), size1d(256));
    }

    fn encode_copy_vec(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        src: &MtlBuf,
        src_off: usize,
        dst: &MtlBuf,
        dst_off: usize,
        n: usize,
    ) {
        let p = VecParams {
            n: n as u32,
            scalar: 0.0,
        };
        enc.setComputePipelineState(self.dev.pipeline("copy_vec_f32"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&**src), src_off, 0);
            enc.setBuffer_offset_atIndex(Some(&**dst), dst_off, 1);
            set_bytes(enc, &p, 2);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(n.div_ceil(256)), size1d(256));
    }

    fn encode_add_inplace(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        dst: &MtlBuf,
        dst_off: usize,
        delta: &MtlBuf,
        n: usize,
    ) {
        let p = VecParams {
            n: n as u32,
            scalar: 0.0,
        };
        enc.setComputePipelineState(self.dev.pipeline("add_inplace_f32"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&**dst), dst_off, 0);
            enc.setBuffer_offset_atIndex(Some(&**delta), 0, 1);
            set_bytes(enc, &p, 2);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(n.div_ceil(256)), size1d(256));
    }

    fn encode_softcap(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        logits: &MtlBuf,
        n: usize,
        cap: f32,
    ) {
        let p = VecParams {
            n: n as u32,
            scalar: cap,
        };
        enc.setComputePipelineState(self.dev.pipeline("softcap_inplace_f32"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&**logits), 0, 0);
            set_bytes(enc, &p, 1);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(n.div_ceil(256)), size1d(256));
    }

    fn encode_static_sconv(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x: &MtlBuf,
        weight: F32Slice,
        hist: &MtlBuf,
        out: &MtlBuf,
        channels: usize,
    ) {
        let p = SconvParams {
            channels: channels as u32,
            kernel_size: self.cfg.shortconv_l_cache as u32,
            n_kv_heads: 0,
            head_dim: 0,
        };
        enc.setComputePipelineState(self.dev.pipeline("static_sconv_f32"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&**x), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&*self.f32_arena), weight.offset, 1);
            enc.setBuffer_offset_atIndex(Some(&**hist), 0, 2);
            enc.setBuffer_offset_atIndex(Some(&**out), 0, 3);
            set_bytes(enc, &p, 4);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(channels.div_ceil(256)), size1d(256));
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_dynamic_sconv(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x: &MtlBuf,
        static_w: F32Slice,
        dyn_w: &MtlBuf,
        hist: &MtlBuf,
        out: &MtlBuf,
        channels: usize,
    ) {
        let p = SconvParams {
            channels: channels as u32,
            kernel_size: self.cfg.shortconv_l_cache as u32,
            n_kv_heads: self.cfg.head_count_kv[0] as u32,
            head_dim: self.cfg.head_dim as u32,
        };
        enc.setComputePipelineState(self.dev.pipeline("dynamic_sconv_f32"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&**x), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&*self.f32_arena), static_w.offset, 1);
            enc.setBuffer_offset_atIndex(Some(&**dyn_w), 0, 2);
            enc.setBuffer_offset_atIndex(Some(&**hist), 0, 3);
            enc.setBuffer_offset_atIndex(Some(&**out), 0, 4);
            set_bytes(enc, &p, 5);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(channels.div_ceil(256)), size1d(256));
    }

    fn encode_attn_res_mix(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        bank: &MtlBuf,
        count: usize,
        query: F32Slice,
        query_extra_off: usize,
        out: &MtlBuf,
    ) {
        let p = AttnResParams {
            d_model: self.cfg.embedding_length as u32,
            count: count as u32,
            eps: self.cfg.rms_norm_eps,
            _pad: 0,
        };
        enc.setComputePipelineState(self.dev.pipeline("attn_res_mix_f32"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&**bank), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&*self.f32_arena), query.offset + query_extra_off, 1);
            enc.setBuffer_offset_atIndex(Some(&**out), 0, 2);
            set_bytes(enc, &p, 3);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(1), size1d(256));
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_loop_ctrl(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        h: &MtlBuf,
        m: &MtlBuf,
        w_down: F16Slice,
        w_forget: F16Slice,
        w_gain: F16Slice,
    ) {
        let d = self.cfg.embedding_length;
        let rank = self.cfg.loop_gate_rank;
        let p = LoopCtrlParams {
            d_model: d as u32,
            rank: rank as u32,
            eps: self.cfg.rms_norm_eps,
            _pad: 0,
        };
        // Pass 1: 16 TGs x 4 SIMDs = 64 rows across all GPU cores (F16 weights)
        enc.setComputePipelineState(self.dev.pipeline("loop_ctrl_down_f16"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&**h), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&**m), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&*self.f16_arena), w_down.offset, 2);
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.loop_z), 0, 3);
            set_bytes(enc, &p, 4);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(rank.div_ceil(4)), size1d(128));

        // Pass 2: 72 TGs x 128 threads (4 coalesced lanes/channel), updates `h` in-place
        enc.setComputePipelineState(self.dev.pipeline("loop_ctrl_apply_f16"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&**h), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&**m), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.loop_z), 0, 2);
            enc.setBuffer_offset_atIndex(Some(&*self.f16_arena), w_forget.offset, 3);
            enc.setBuffer_offset_atIndex(Some(&*self.f16_arena), w_gain.offset, 4);
            set_bytes(enc, &p, 5);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(d.div_ceil(32)), size1d(128));
    }

    fn encode_prepare_qkvr(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        layer: &MetalLayer,
        vstate: &crate::metal::buffers::MetalVisitState,
        p: &PrepAttnParams,
    ) {
        enc.setComputePipelineState(self.dev.pipeline("prepare_qkvr_and_append_kv_f32"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.q), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.k), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.v), 0, 2);
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.r), 0, 3);
            enc.setBuffer_offset_atIndex(Some(&*self.f32_arena), layer.attn_q_clip.offset, 4);
            enc.setBuffer_offset_atIndex(Some(&*self.f32_arena), layer.attn_rel_clip.offset, 5);
            enc.setBuffer_offset_atIndex(Some(&*vstate.kv_k), 0, 6);
            enc.setBuffer_offset_atIndex(Some(&*vstate.kv_v), 0, 7);
            enc.setBuffer_offset_atIndex(Some(&*vstate.kv_abs_pos), 0, 8);
            set_bytes(enc, p, 9);
        }
        let n_tg = (p.n_heads + p.n_kv_heads) as usize;
        enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(n_tg), size1d(128));
    }

    fn encode_decode_attention(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        layer: &MetalLayer,
        vstate: &crate::metal::buffers::MetalVisitState,
        p: &DecodeAttnParams,
    ) {
        enc.setComputePipelineState(self.dev.pipeline("decode_attention_f32"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.q), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.r), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&*vstate.kv_k), 0, 2);
            enc.setBuffer_offset_atIndex(Some(&*vstate.kv_v), 0, 3);
            enc.setBuffer_offset_atIndex(Some(&*vstate.kv_abs_pos), 0, 4);
            enc.setBuffer_offset_atIndex(Some(&*self.f32_arena), layer.attn_rel_bias.offset, 5);
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.sink), 0, 6);
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.gate), 0, 7);
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.attn_out_heads), 0, 8);
            set_bytes(enc, p, 9);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(p.n_heads as usize), size1d(128));
    }

    fn encode_moe(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        layer: &MetalLayer,
    ) {
        let d = self.cfg.embedding_length;
        let top_k = self.cfg.expert_used_count;
        let ffn_dim = self.cfg.expert_ffn_length;

        // 1. Parallel F16 router scores (16 TGs) -> top-8 selection (1 TG), zero CPU readback
        let rp = MoeRouterParams {
            d_model: d as u32,
            n_experts: self.cfg.expert_count as u32,
            top_k: top_k as u32,
            route_scale: self.cfg.expert_weights_scale,
        };
        enc.setComputePipelineState(self.dev.pipeline("moe_router_scores_f16"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.x_ffn), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&*self.f16_arena), layer.ffn_gate_inp.offset, 1);
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.router_logits), 0, 2);
            set_bytes(enc, &rp, 3);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            size1d(self.cfg.expert_count.div_ceil(8)),
            size1d(128),
        );
        enc.setComputePipelineState(self.dev.pipeline("moe_router_top8_select_f32"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.router_logits), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&*self.f32_arena), layer.exp_probs_b.offset, 1);
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.expert_ids), 0, 2);
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.expert_weights), 0, 3);
            set_bytes(enc, &rp, 4);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(1), size1d(32));

        // 2. Fused Gate+Up + per-expert scale + SiTU for all 8 chosen experts
        let gu_w = layer.ffn_gate_up_exps;
        let gup = MoeGateUpParams {
            d_model: d as u32,
            ffn_dim: ffn_dim as u32,
            row_bytes: quant::row_byte_len(gu_w.ty, d) as u32,
            has_scale: u32::from(layer.ffn_gate_up_scale.is_some()),
            situ_beta: self.cfg.situ_beta,
            situ_linear_beta: self.cfg.situ_linear_beta,
        };
        enc.setComputePipelineState(self.dev.moe_gate_up_pipeline(gu_w.ty));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*self.weights.buffers[gu_w.buf_idx]), gu_w.offset, 0);
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.x_ffn), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.expert_ids), 0, 2);
            if let Some(sc) = layer.ffn_gate_up_scale {
                enc.setBuffer_offset_atIndex(Some(&*self.f32_arena), sc.offset, 3);
            } else {
                enc.setBuffer_offset_atIndex(Some(&*self.scratch.dummy_f32), 0, 3);
            }
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.moe_hidden), 0, 4);
            enc.setBuffer_offset_atIndex(Some(&*self.grids_buf), 0, 5);
            set_bytes(enc, &gup, 6);
        }
        let pairs_per_tg = if matches!(
            gu_w.ty,
            GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ2S | GgmlType::IQ1S
        ) {
            8
        } else {
            4
        };
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: ffn_dim.div_ceil(pairs_per_tg),
                height: top_k,
                depth: 1,
            },
            size1d(128),
        );

        // 3. Down projection * (routing_weight * down_scale) for all 8 chosen experts
        let dn_w = layer.ffn_down_exps;
        let dnp = MoeDownParams {
            d_model: d as u32,
            ffn_dim: ffn_dim as u32,
            row_bytes: quant::row_byte_len(dn_w.ty, ffn_dim) as u32,
            has_scale: u32::from(layer.ffn_down_scale.is_some()),
        };
        enc.setComputePipelineState(self.dev.moe_down_pipeline(dn_w.ty));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*self.weights.buffers[dn_w.buf_idx]), dn_w.offset, 0);
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.moe_hidden), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.expert_ids), 0, 2);
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.expert_weights), 0, 3);
            if let Some(sc) = layer.ffn_down_scale {
                enc.setBuffer_offset_atIndex(Some(&*self.f32_arena), sc.offset, 4);
            } else {
                enc.setBuffer_offset_atIndex(Some(&*self.scratch.dummy_f32), 0, 4);
            }
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.moe_partials), 0, 5);
            enc.setBuffer_offset_atIndex(Some(&*self.grids_buf), 0, 6);
            set_bytes(enc, &dnp, 7);
        }
        let rows_per_tg = if dn_w.ty == GgmlType::Q2_0 { 16 } else { 8 };
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: d.div_ceil(rows_per_tg),
                height: top_k,
                depth: 1,
            },
            size1d(128),
        );

        // 4. Reduce the 8 weighted expert outputs into `moe_out`
        let red_p = MoeReduceParams {
            d_model: d as u32,
            top_k: top_k as u32,
        };
        enc.setComputePipelineState(self.dev.pipeline("moe_reduce_topk_f32"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.moe_partials), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.moe_out), 0, 1);
            set_bytes(enc, &red_p, 2);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(d.div_ceil(256)), size1d(256));
    }

    // ========================================================================
    // Step 3: Batched / Chunked Metal Prefill (up to MAX_PREFILL_CHUNK tokens)
    // ========================================================================

    /// Prefills an arbitrary prompt by splitting into chunks of up to `MAX_PREFILL_CHUNK` (32)
    /// tokens. Single-token tail chunks delegate directly to `forward_token`; multi-token chunks
    /// run `forward_chunk` with 4-token-tiled quantized GEMMs and GPU expert-grouped MoE.
    pub fn prefill(
        &self,
        prompt_ids: &[u32],
        state: &mut MetalState,
    ) -> (Vec<f32>, MetalTokenStats) {
        assert!(!prompt_ids.is_empty(), "prefill requires at least 1 token");
        let mut total = MetalTokenStats {
            wall_ms: 0.0,
            gpu_ms: 0.0,
            bytes_read: 0,
        };
        let mut last_logits = Vec::new();

        let mut offset = 0usize;
        while offset < prompt_ids.len() {
            let end = (offset + MAX_PREFILL_CHUNK).min(prompt_ids.len());
            let chunk = &prompt_ids[offset..end];
            let is_last = end == prompt_ids.len();
            let (logits, st) = if chunk.len() == 1 {
                self.forward_token(chunk[0], state, is_last)
            } else {
                self.forward_chunk(chunk, state, is_last)
            };
            total.wall_ms += st.wall_ms;
            total.gpu_ms += st.gpu_ms;
            total.bytes_read += st.bytes_read;
            if is_last {
                last_logits = logits;
            }
            offset = end;
        }
        (last_logits, total)
    }

    /// Processes a chunk of `1..=MAX_PREFILL_CHUNK` tokens through all 48 visits in a single
    /// Metal command buffer, appending all `T` tokens to the KV caches and conv histories.
    /// If `compute_logits` is true, computes and returns the logits for the LAST token in the chunk.
    pub fn forward_chunk(
        &self,
        token_ids: &[u32],
        state: &mut MetalState,
        compute_logits: bool,
    ) -> (Vec<f32>, MetalTokenStats) {
        let t_len = token_ids.len();
        assert!(
            (1..=MAX_PREFILL_CHUNK).contains(&t_len),
            "forward_chunk expects 1..={MAX_PREFILL_CHUNK} tokens, got {t_len}"
        );
        let t0 = Instant::now();
        let d = self.cfg.embedding_length;
        let schedule = self.cfg.execution_schedule();
        let ps = &self.prefill_scratch;

        let gpu_embed = self.token_embd.ty == GgmlType::IQ4XS;
        if gpu_embed {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    token_ids.as_ptr(),
                    ps.token_ids.contents().as_ptr() as *mut u32,
                    t_len,
                );
            }
        } else {
            let mut row = vec![0.0f32; d];
            let slice = &self.mmap.as_bytes()
                [self.token_embd.offset..self.token_embd.offset + self.token_embd.byte_len];
            let dst_base = ps.embd_raw.contents().as_ptr() as *mut f32;
            for (t, &tid) in token_ids.iter().enumerate() {
                quant::read_row_f32(self.token_embd.ty, slice, d, tid as usize, &mut row);
                unsafe {
                    std::ptr::copy_nonoverlapping(row.as_ptr(), dst_base.add(t * d), d);
                }
            }
        }

        let cmd = self
            .dev
            .queue
            .commandBuffer()
            .expect("commandBuffer failed");
        let enc = cmd
            .computeCommandEncoder()
            .expect("computeCommandEncoder failed");

        // 1. Batched embedding lookup + token_embd_norm -> prefill_scratch.bank[0]
        if gpu_embed {
            self.encode_embed_batch_iq4_xs(&enc, t_len);
        }
        self.encode_rmsnorm_batch(&enc, &ps.embd_raw, self.token_embd_norm, &ps.bank, d, t_len);

        let mut n_blocks: usize = 1;
        let mut has_partial = false;
        let mut bytes_read: u64 = (t_len * quant::row_byte_len(self.token_embd.ty, d)) as u64;

        // 2. Walk all 48 logical visits in the SAME command encoder
        for (visit_idx, &(phys_l, pass_idx)) in schedule.iter().enumerate() {
            bytes_read += self.encode_visit_batch(
                &enc,
                visit_idx,
                phys_l,
                pass_idx,
                state,
                t_len,
                &mut n_blocks,
                &mut has_partial,
            );
        }

        // 3. Final depth residual mix -> output_norm + unembed + softcap on the LAST token only
        if compute_logits {
            let count = n_blocks + usize::from(has_partial);
            self.encode_attn_res_mix_batch(
                &enc,
                &ps.bank,
                count,
                self.output_res_query,
                0,
                &ps.h_final,
                t_len,
            );
            let last_tok_byte_off = (t_len - 1) * d * 4;
            self.encode_rmsnorm(
                &enc,
                &ps.h_final,
                last_tok_byte_off,
                self.output_norm,
                &self.scratch.x_final,
                0,
                d,
            );
            self.encode_matvec(
                &enc,
                self.output_weight,
                &self.scratch.x_final,
                &self.scratch.logits,
                d,
                self.cfg.vocab_size_unpadded,
            );
            if self.cfg.final_logit_softcapping > 0.0 {
                self.encode_softcap(
                    &enc,
                    &self.scratch.logits,
                    self.cfg.vocab_size_unpadded,
                    self.cfg.final_logit_softcapping,
                );
            }
            bytes_read += self.output_weight.byte_len as u64;
        }

        enc.endEncoding();
        cmd.commit();
        cmd.waitUntilCompleted();

        state.pos += t_len;

        let gpu_start = cmd.GPUStartTime();
        let gpu_end = cmd.GPUEndTime();
        let gpu_ms = if gpu_end > gpu_start {
            (gpu_end - gpu_start) * 1000.0
        } else {
            0.0
        };

        let logits = if compute_logits {
            MetalScratch::read_f32(&self.scratch.logits, self.cfg.vocab_size_unpadded)
        } else {
            Vec::new()
        };
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;

        (
            logits,
            MetalTokenStats {
                wall_ms,
                gpu_ms,
                bytes_read,
            },
        )
    }

    /// Runs a batched prefill chunk (`1..=MAX_PREFILL_CHUNK` tokens) with per-stage GPU timing
    /// (`GPUStartTime`/`GPUEndTime`), returning `(category_name, gpu_ms, bytes_read, call_count)`.
    pub fn profile_chunk(
        &self,
        token_ids: &[u32],
        state: &mut MetalState,
    ) -> Vec<(String, f64, u64, usize)> {
        use std::collections::BTreeMap;

        let t_len = token_ids.len();
        assert!(
            (1..=MAX_PREFILL_CHUNK).contains(&t_len),
            "profile_chunk expects 1..={MAX_PREFILL_CHUNK} tokens, got {t_len}"
        );

        let d = self.cfg.embedding_length;
        let d_bytes = d * 4;
        let block_elems = t_len * d;
        let block_bytes = block_elems * 4;
        let n_heads = self.cfg.head_count[0];
        let n_kv = self.cfg.head_count_kv[0];
        let head_dim = self.cfg.head_dim;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv * head_dim;
        let rel_dim = n_heads * self.cfg.relative_length;
        let dyn_len = n_kv * self.cfg.shortconv_l_cache;
        let n_experts = self.cfg.expert_count;
        let top_k = self.cfg.expert_used_count;
        let ffn_dim = self.cfg.expert_ffn_length;
        let schedule = self.cfg.execution_schedule();
        let ps = &self.prefill_scratch;
        let tile_passes: u64 = 1;

        let gpu_embed = self.token_embd.ty == GgmlType::IQ4XS;
        if gpu_embed {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    token_ids.as_ptr(),
                    ps.token_ids.contents().as_ptr() as *mut u32,
                    t_len,
                );
            }
        } else {
            let mut row = vec![0.0f32; d];
            let slice = &self.mmap.as_bytes()
                [self.token_embd.offset..self.token_embd.offset + self.token_embd.byte_len];
            let dst_base = ps.embd_raw.contents().as_ptr() as *mut f32;
            for (t, &tid) in token_ids.iter().enumerate() {
                quant::read_row_f32(self.token_embd.ty, slice, d, tid as usize, &mut row);
                unsafe {
                    std::ptr::copy_nonoverlapping(row.as_ptr(), dst_base.add(t * d), d);
                }
            }
        }

        let mut acc: BTreeMap<String, (f64, u64, usize)> = BTreeMap::new();
        let mut record = |cat: String, ms: f64, bytes: u64| {
            let e = acc.entry(cat).or_insert((0.0, 0, 0));
            e.0 += ms;
            e.1 += bytes;
            e.2 += 1;
        };
        let run_timed = |f: &dyn Fn(&ProtocolObject<dyn MTLComputeCommandEncoder>)| -> f64 {
            let cmd = self.dev.queue.commandBuffer().unwrap();
            let enc = cmd.computeCommandEncoder().unwrap();
            f(&enc);
            enc.endEncoding();
            cmd.commit();
            cmd.waitUntilCompleted();
            let s = cmd.GPUStartTime();
            let e = cmd.GPUEndTime();
            if e > s { (e - s) * 1000.0 } else { 0.0 }
        };

        // 0. Batched embedding + norm
        let emb_ms = run_timed(&|enc| {
            if gpu_embed {
                self.encode_embed_batch_iq4_xs(enc, t_len);
            }
            self.encode_rmsnorm_batch(enc, &ps.embd_raw, self.token_embd_norm, &ps.bank, d, t_len);
        });
        record(
            "00_embed".to_string(),
            emb_ms,
            (t_len * quant::row_byte_len(self.token_embd.ty, d)) as u64,
        );

        let mut n_blocks: usize = 1;
        let mut has_partial = false;

        for (visit_idx, &(phys_l, pass_idx)) in schedule.iter().enumerate() {
            let layer = &self.layers[phys_l];
            let vstate = &state.visits[visit_idx];

            // A. Loop reset + AttnRes
            let ms_a = run_timed(&|enc| {
                if phys_l == self.cfg.loop_start && pass_idx > 0 {
                    self.encode_copy_vec(enc, &ps.cur_pass_block0, 0, &ps.prev_pass_blocks, 0, block_elems);
                    self.encode_copy_vec(enc, &ps.bank, n_blocks * block_bytes, &ps.prev_pass_blocks, block_bytes, block_elems);
                    self.encode_copy_vec(enc, &ps.prelude_bank, 0, &ps.bank, 0, 2 * block_elems);
                }
                let bank_count = if phys_l == self.cfg.loop_start && pass_idx > 0 {
                    2
                } else {
                    n_blocks + usize::from(has_partial)
                };
                if phys_l == 0 {
                    self.encode_copy_vec(enc, &ps.bank, 0, &ps.h_q, 0, block_elems);
                    self.encode_copy_vec(enc, &ps.bank, 0, &ps.h_k, 0, block_elems);
                    self.encode_copy_vec(enc, &ps.bank, 0, &ps.h_v, 0, block_elems);
                } else if layer.is_local {
                    let rq = layer.attn_res_query.unwrap();
                    self.encode_attn_res_mix_batch(enc, &ps.bank, bank_count, rq, 0, &ps.h_q, t_len);
                    self.encode_copy_vec(enc, &ps.h_q, 0, &ps.h_k, 0, block_elems);
                    self.encode_copy_vec(enc, &ps.h_q, 0, &ps.h_v, 0, block_elems);
                } else {
                    let rq = layer.attn_res_query.unwrap();
                    self.encode_attn_res_mix_batch(enc, &ps.bank, bank_count, rq, 0, &ps.h_q, t_len);
                    self.encode_attn_res_mix_batch(enc, &ps.bank, bank_count, rq, d_bytes, &ps.h_k, t_len);
                    self.encode_attn_res_mix_batch(enc, &ps.bank, bank_count, rq, 2 * d_bytes, &ps.h_v, t_len);
                }
            });
            if phys_l == self.cfg.loop_start && pass_idx > 0 {
                n_blocks = 1;
                has_partial = true;
            }
            record("01_attn_res_norm".to_string(), ms_a, 0);

            // B. Loop controllers (Q, K, V)
            if pass_idx > 0 {
                if let Some(lc) = &layer.loop_ctrl {
                    let ms_lc = run_timed(&|enc| {
                        self.encode_attn_res_mix_batch(enc, &ps.prev_pass_blocks, 2, lc.msg_query, d_bytes, &ps.msg_buf, t_len);
                        self.encode_loop_ctrl_batch(enc, &ps.h_k, &ps.msg_buf, lc.k_down, lc.k_forget, lc.k_gain, t_len);

                        self.encode_attn_res_mix_batch(enc, &ps.prev_pass_blocks, 2, lc.msg_query, 2 * d_bytes, &ps.msg_buf, t_len);
                        self.encode_loop_ctrl_batch(enc, &ps.h_v, &ps.msg_buf, lc.v_down, lc.v_forget, lc.v_gain, t_len);

                        self.encode_attn_res_mix_batch(enc, &ps.prev_pass_blocks, 2, lc.msg_query, 0, &ps.msg_buf, t_len);
                        self.encode_loop_ctrl_batch(enc, &ps.h_q, &ps.msg_buf, lc.q_down, lc.q_forget, lc.q_gain, t_len);
                    });
                    let lc_bytes = (lc.k_down.byte_len() + lc.k_forget.byte_len() + lc.k_gain.byte_len()
                        + lc.v_down.byte_len() + lc.v_forget.byte_len() + lc.v_gain.byte_len()
                        + lc.q_down.byte_len() + lc.q_forget.byte_len() + lc.q_gain.byte_len()) as u64
                        * t_len as u64;
                    record("02_loop_ctrl".to_string(), ms_lc, lc_bytes);
                }
            }

            // C. Pre-attn RMSNorm
            let ms_norm = run_timed(&|enc| {
                if layer.is_local {
                    let wn = layer.attn_norm.unwrap();
                    self.encode_rmsnorm_batch(enc, &ps.h_q, wn, &ps.x_q, d, t_len);
                    if pass_idx == 0 {
                        self.encode_copy_vec(enc, &ps.x_q, 0, &ps.x_k, 0, block_elems);
                        self.encode_copy_vec(enc, &ps.x_q, 0, &ps.x_v, 0, block_elems);
                    } else {
                        self.encode_rmsnorm_batch(enc, &ps.h_k, wn, &ps.x_k, d, t_len);
                        self.encode_rmsnorm_batch(enc, &ps.h_v, wn, &ps.x_v, d, t_len);
                    }
                } else {
                    self.encode_rmsnorm_batch(enc, &ps.h_q, layer.attn_q_inp_norm.unwrap(), &ps.x_q, d, t_len);
                    self.encode_rmsnorm_batch(enc, &ps.h_k, layer.attn_k_inp_norm.unwrap(), &ps.x_k, d, t_len);
                    self.encode_rmsnorm_batch(enc, &ps.h_v, layer.attn_v_inp_norm.unwrap(), &ps.x_v, d, t_len);
                }
            });
            record("01_attn_res_norm".to_string(), ms_norm, 0);

            // D. Attention projections (GEMM)
            let ms_ap = run_timed(&|enc| {
                self.encode_gemm(enc, layer.attn_q, &ps.x_q, &ps.q, d, q_dim, t_len);
                self.encode_gemm(enc, layer.attn_k, &ps.x_k, &ps.k_raw, d, kv_dim, t_len);
                self.encode_gemm(enc, layer.attn_v, &ps.x_v, &ps.v_raw, d, kv_dim, t_len);
                self.encode_gemm(enc, layer.attn_rel, &ps.x_q, &ps.r, d, rel_dim, t_len);
                self.encode_gemm(enc, layer.attn_gate, &ps.x_q, &ps.gate, d, q_dim, t_len);
                self.encode_gemm(enc, layer.attn_sink, &ps.x_q, &ps.sink, d, n_heads, t_len);
                if !layer.is_local {
                    self.encode_gemm(enc, layer.attn_k_conv_proj.unwrap(), &ps.x_k, &ps.dyn_k, d, dyn_len, t_len);
                    self.encode_gemm(enc, layer.attn_v_conv_proj.unwrap(), &ps.x_v, &ps.dyn_v, d, dyn_len, t_len);
                }
            });
            let mut ap_bytes = (layer.attn_q.byte_len + layer.attn_k.byte_len + layer.attn_v.byte_len
                + layer.attn_rel.byte_len + layer.attn_gate.byte_len + layer.attn_sink.byte_len) as u64;
            if let Some(ref kp) = layer.attn_k_conv_proj { ap_bytes += kp.byte_len as u64; }
            if let Some(ref vp) = layer.attn_v_conv_proj { ap_bytes += vp.byte_len as u64; }
            record("03_attn_proj_gemm".to_string(), ms_ap, ap_bytes * tile_passes);

            // E1. Short convolutions (K/V)
            let ms_sc = run_timed(&|enc| {
                if layer.is_local {
                    self.encode_static_sconv_batch(enc, &ps.k_raw, layer.attn_k_conv, &vstate.k_sconv_hist, &ps.k, kv_dim, t_len);
                    self.encode_static_sconv_batch(enc, &ps.v_raw, layer.attn_v_conv, &vstate.v_sconv_hist, &ps.v, kv_dim, t_len);
                } else {
                    self.encode_dynamic_sconv_batch(enc, &ps.k_raw, layer.attn_k_conv, &ps.dyn_k, &vstate.k_sconv_hist, &ps.k, kv_dim, t_len);
                    self.encode_dynamic_sconv_batch(enc, &ps.v_raw, layer.attn_v_conv, &ps.dyn_v, &vstate.v_sconv_hist, &ps.v, kv_dim, t_len);
                }
            });
            record("04_sconv_kv".to_string(), ms_sc, (t_len * kv_dim * 2 * 4) as u64);

            // E2. Prepare QKVR + Prefill attention
            let prep_p = BatchPrepAttnParams {
                n_heads: n_heads as u32,
                n_kv_heads: n_kv as u32,
                head_dim: head_dim as u32,
                d_rel: self.cfg.relative_length as u32,
                is_local: u32::from(layer.is_local),
                sliding_window: self.cfg.sliding_window as u32,
                kv_cap: vstate.cap as u32,
                pos_start: state.pos as u32,
                t_len: t_len as u32,
                log_scale_floor: self.cfg.log_scale_floor as u32,
                qk_clip: self.cfg.qk_clip,
                rel_clip: self.cfg.relative_clip,
                rms_norm_eps: self.cfg.rms_norm_eps,
                log_scale_alpha: self.cfg.log_scale_alpha,
                _pad0: 0,
                _pad1: 0,
            };
            let n_entries = if layer.is_local {
                (state.pos + t_len).min(vstate.cap)
            } else {
                state.pos + t_len
            };
            let attn_p = PrefillAttnParams {
                n_heads: n_heads as u32,
                n_kv_heads: n_kv as u32,
                head_dim: head_dim as u32,
                d_rel: self.cfg.relative_length as u32,
                rel_extent: self.cfg.relative_extent as u32,
                is_local: u32::from(layer.is_local),
                sliding_window: self.cfg.sliding_window as u32,
                pos_start: state.pos as u32,
                t_len: t_len as u32,
                n_entries: n_entries as u32,
                _pad0: 0,
                _pad1: 0,
            };
            let ms_ac = run_timed(&|enc| {
                self.encode_prepare_qkvr_batch(enc, layer, vstate, &prep_p);
                self.encode_prefill_attention(enc, layer, vstate, &attn_p);
            });
            record("05_attn_core".to_string(), ms_ac, (t_len * n_entries * kv_dim * 2 * 2) as u64);

            // Attn output GEMM
            let ms_ao = run_timed(&|enc| {
                self.encode_gemm(enc, layer.attn_output, &ps.attn_out_heads, &ps.attn_proj, q_dim, d, t_len);
            });
            record("03_attn_proj_gemm".to_string(), ms_ao, layer.attn_output.byte_len as u64 * tile_passes);

            // F. Post-attn conv + bank update + FFN AttnRes
            let ms_post1 = run_timed(&|enc| {
                let mut nb = n_blocks;
                let mut hp = has_partial;
                if phys_l > 0 && phys_l % self.cfg.attn_res_block_size == 0 {
                    if phys_l == self.cfg.loop_start + self.cfg.attn_res_block_size {
                        self.encode_copy_vec(enc, &ps.bank, nb * block_bytes, &ps.cur_pass_block0, 0, block_elems);
                    }
                    if hp { nb += 1; hp = false; }
                }
                self.encode_static_sconv_batch(enc, &ps.attn_proj, layer.attn_post_conv, &vstate.attn_post_hist, &ps.attn_conv_out, d, t_len);
                let partial_off = nb * block_bytes;
                if hp {
                    self.encode_add_inplace(enc, &ps.bank, partial_off, &ps.attn_conv_out, block_elems);
                } else {
                    self.encode_copy_vec(enc, &ps.attn_conv_out, 0, &ps.bank, partial_off, block_elems);
                    hp = true;
                }
                self.encode_attn_res_mix_batch(enc, &ps.bank, nb + usize::from(hp), layer.ffn_res_query, 0, &ps.h_ffn, t_len);
            });
            if phys_l > 0 && phys_l % self.cfg.attn_res_block_size == 0 && has_partial {
                n_blocks += 1;
                has_partial = false;
            }
            if !has_partial { has_partial = true; }
            record("10_post_conv_small".to_string(), ms_post1, 0);

            // FFN loop controller
            if pass_idx > 0 {
                if let Some(lc) = &layer.loop_ctrl {
                    let ms_lc = run_timed(&|enc| {
                        self.encode_attn_res_mix_batch(enc, &ps.prev_pass_blocks, 2, lc.msg_query, 3 * d_bytes, &ps.msg_buf, t_len);
                        self.encode_loop_ctrl_batch(enc, &ps.h_ffn, &ps.msg_buf, lc.ffn_down, lc.ffn_forget, lc.ffn_gain, t_len);
                    });
                    let lc_bytes = (lc.ffn_down.byte_len() + lc.ffn_forget.byte_len() + lc.ffn_gain.byte_len()) as u64
                        * t_len as u64;
                    record("02_loop_ctrl".to_string(), ms_lc, lc_bytes);
                }
            }

            // G1. FFN norm + MoE router + bucketing
            let rp = BatchMoeRouterParams {
                d_model: d as u32,
                n_experts: n_experts as u32,
                top_k: top_k as u32,
                t_len: t_len as u32,
                route_scale: self.cfg.expert_weights_scale,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let ms_rt = run_timed(&|enc| {
                self.encode_rmsnorm_batch(enc, &ps.h_ffn, layer.ffn_norm, &ps.x_ffn, d, t_len);
                enc.setComputePipelineState(self.dev.pipeline("moe_router_scores_batch_f16"));
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(&*ps.x_ffn), 0, 0);
                    enc.setBuffer_offset_atIndex(Some(&*self.f16_arena), layer.ffn_gate_inp.offset, 1);
                    enc.setBuffer_offset_atIndex(Some(&*ps.router_logits), 0, 2);
                    set_bytes(enc, &rp, 3);
                }
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize { width: n_experts.div_ceil(8), height: t_len, depth: 1 },
                    size1d(128),
                );
                enc.setComputePipelineState(self.dev.pipeline("moe_router_top8_batch_f32"));
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(&*ps.router_logits), 0, 0);
                    enc.setBuffer_offset_atIndex(Some(&*self.f32_arena), layer.exp_probs_b.offset, 1);
                    enc.setBuffer_offset_atIndex(Some(&*ps.expert_ids), 0, 2);
                    enc.setBuffer_offset_atIndex(Some(&*ps.expert_weights), 0, 3);
                    set_bytes(enc, &rp, 4);
                }
                enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(t_len), size1d(32));
                enc.setComputePipelineState(self.dev.pipeline("moe_build_buckets_u32"));
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(&*ps.expert_ids), 0, 0);
                    enc.setBuffer_offset_atIndex(Some(&*ps.exp_counts), 0, 1);
                    enc.setBuffer_offset_atIndex(Some(&*ps.exp_offsets), 0, 2);
                    enc.setBuffer_offset_atIndex(Some(&*ps.exp_assignments), 0, 3);
                    set_bytes(enc, &rp, 4);
                }
                enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(1), size1d(128));
            });
            record("06_moe_router_bucket".to_string(), ms_rt, layer.ffn_gate_inp.byte_len() as u64 * t_len as u64);

            // Read actual active experts from exp_counts (each active expert's weights are read ONCE!)
            let exp_counts = MetalScratch::read_f32(&ps.exp_counts, n_experts);
            let mut active_expert_passes: u64 = 0;
            for &raw_f in &exp_counts {
                if raw_f.to_bits() > 0 {
                    active_expert_passes += 1;
                }
            }

            // G2. Expert-grouped MoE gate_up
            let gu_w = layer.ffn_gate_up_exps;
            let gu_bytes = active_expert_passes * (2 * ffn_dim * quant::row_byte_len(gu_w.ty, d)) as u64;
            let ms_gu = run_timed(&|enc| {
                let gup = MoeGateUpParams {
                    d_model: d as u32,
                    ffn_dim: ffn_dim as u32,
                    row_bytes: quant::row_byte_len(gu_w.ty, d) as u32,
                    has_scale: u32::from(layer.ffn_gate_up_scale.is_some()),
                    situ_beta: self.cfg.situ_beta,
                    situ_linear_beta: self.cfg.situ_linear_beta,
                };
                enc.setComputePipelineState(self.dev.moe_gate_up_grp_pipeline(gu_w.ty));
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(&*self.weights.buffers[gu_w.buf_idx]), gu_w.offset, 0);
                    enc.setBuffer_offset_atIndex(Some(&*ps.x_ffn), 0, 1);
                    enc.setBuffer_offset_atIndex(Some(&*ps.exp_counts), 0, 2);
                    enc.setBuffer_offset_atIndex(Some(&*ps.exp_offsets), 0, 3);
                    enc.setBuffer_offset_atIndex(Some(&*ps.exp_assignments), 0, 4);
                    if let Some(sc) = layer.ffn_gate_up_scale {
                        enc.setBuffer_offset_atIndex(Some(&*self.f32_arena), sc.offset, 5);
                    } else {
                        enc.setBuffer_offset_atIndex(Some(&*self.scratch.dummy_f32), 0, 5);
                    }
                    enc.setBuffer_offset_atIndex(Some(&*ps.moe_hidden), 0, 6);
                    enc.setBuffer_offset_atIndex(Some(&*self.grids_buf), 0, 7);
                    set_bytes(enc, &gup, 8);
                }
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize { width: ffn_dim.div_ceil(4), height: n_experts, depth: 1 },
                    size1d(128),
                );
            });
            record(format!("07_moe_gu_grp_{:?}", gu_w.ty), ms_gu, gu_bytes);

            // G3. Expert-grouped MoE down
            let dn_w = layer.ffn_down_exps;
            let dn_bytes = active_expert_passes * (d * quant::row_byte_len(dn_w.ty, ffn_dim)) as u64;
            let ms_dn = run_timed(&|enc| {
                let dnp = MoeDownParams {
                    d_model: d as u32,
                    ffn_dim: ffn_dim as u32,
                    row_bytes: quant::row_byte_len(dn_w.ty, ffn_dim) as u32,
                    has_scale: u32::from(layer.ffn_down_scale.is_some()),
                };
                enc.setComputePipelineState(self.dev.moe_down_grp_pipeline(dn_w.ty));
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(&*self.weights.buffers[dn_w.buf_idx]), dn_w.offset, 0);
                    enc.setBuffer_offset_atIndex(Some(&*ps.moe_hidden), 0, 1);
                    enc.setBuffer_offset_atIndex(Some(&*ps.exp_counts), 0, 2);
                    enc.setBuffer_offset_atIndex(Some(&*ps.exp_offsets), 0, 3);
                    enc.setBuffer_offset_atIndex(Some(&*ps.exp_assignments), 0, 4);
                    enc.setBuffer_offset_atIndex(Some(&*ps.expert_weights), 0, 5);
                    if let Some(sc) = layer.ffn_down_scale {
                        enc.setBuffer_offset_atIndex(Some(&*self.f32_arena), sc.offset, 6);
                    } else {
                        enc.setBuffer_offset_atIndex(Some(&*self.scratch.dummy_f32), 0, 6);
                    }
                    enc.setBuffer_offset_atIndex(Some(&*ps.moe_partials), 0, 7);
                    enc.setBuffer_offset_atIndex(Some(&*self.grids_buf), 0, 8);
                    set_bytes(enc, &dnp, 9);
                }
                let rows_per_tg = if dn_w.ty == GgmlType::Q2_0 { 8 } else { 4 };
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize { width: d.div_ceil(rows_per_tg), height: n_experts, depth: 1 },
                    size1d(128),
                );
            });
            record(format!("08_moe_dn_grp_{:?}", dn_w.ty), ms_dn, dn_bytes);

            // G4. MoE reduce
            let ms_red = run_timed(&|enc| {
                let red_p = BatchMoeReduceParams {
                    d_model: d as u32,
                    top_k: top_k as u32,
                    t_len: t_len as u32,
                    _pad: 0,
                };
                enc.setComputePipelineState(self.dev.pipeline("moe_reduce_topk_batch_f32"));
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(&*ps.moe_partials), 0, 0);
                    enc.setBuffer_offset_atIndex(Some(&*ps.moe_out), 0, 1);
                    set_bytes(enc, &red_p, 2);
                }
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize { width: d.div_ceil(256), height: t_len, depth: 1 },
                    size1d(256),
                );
            });
            record("09_moe_reduce".to_string(), ms_red, 0);

            // Post-FFN conv + bank add + prelude snapshot
            let partial_off = n_blocks * block_bytes;
            let ms_post2 = run_timed(&|enc| {
                self.encode_static_sconv_batch(enc, &ps.moe_out, layer.ffn_post_conv, &vstate.ffn_post_hist, &ps.ffn_conv_out, d, t_len);
                self.encode_add_inplace(enc, &ps.bank, partial_off, &ps.ffn_conv_out, block_elems);
                if phys_l == self.cfg.loop_start - 1 {
                    self.encode_copy_vec(enc, &ps.bank, 0, &ps.prelude_bank, 0, 2 * block_elems);
                }
            });
            record("10_post_conv_small".to_string(), ms_post2, 0);
        }

        // Unembed (last token only)
        let ms_un = run_timed(&|enc| {
            let count = n_blocks + usize::from(has_partial);
            self.encode_attn_res_mix_batch(enc, &ps.bank, count, self.output_res_query, 0, &ps.h_final, t_len);
            let last_tok_byte_off = (t_len - 1) * d * 4;
            self.encode_rmsnorm(enc, &ps.h_final, last_tok_byte_off, self.output_norm, &self.scratch.x_final, 0, d);
            self.encode_matvec(enc, self.output_weight, &self.scratch.x_final, &self.scratch.logits, d, self.cfg.vocab_size_unpadded);
            if self.cfg.final_logit_softcapping > 0.0 {
                self.encode_softcap(enc, &self.scratch.logits, self.cfg.vocab_size_unpadded, self.cfg.final_logit_softcapping);
            }
        });
        record(format!("11_unembed_{:?}", self.output_weight.ty), ms_un, self.output_weight.byte_len as u64);

        state.pos += t_len;
        acc.into_iter().map(|(k, (ms, b, c))| (k, ms, b, c)).collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_visit_batch(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        visit_idx: usize,
        phys_l: usize,
        pass_idx: usize,
        state: &MetalState,
        t_len: usize,
        n_blocks: &mut usize,
        has_partial: &mut bool,
    ) -> u64 {
        let d = self.cfg.embedding_length;
        let d_bytes = d * 4;
        let block_elems = t_len * d;
        let block_bytes = block_elems * 4;
        let n_heads = self.cfg.head_count[0];
        let n_kv = self.cfg.head_count_kv[0];
        let head_dim = self.cfg.head_dim;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv * head_dim;
        let rel_dim = n_heads * self.cfg.relative_length;
        let dyn_len = n_kv * self.cfg.shortconv_l_cache;
        let ps = &self.prefill_scratch;

        if phys_l == self.cfg.loop_start && pass_idx > 0 {
            self.encode_copy_vec(enc, &ps.cur_pass_block0, 0, &ps.prev_pass_blocks, 0, block_elems);
            self.encode_copy_vec(
                enc,
                &ps.bank,
                (*n_blocks) * block_bytes,
                &ps.prev_pass_blocks,
                block_bytes,
                block_elems,
            );
            self.encode_copy_vec(enc, &ps.prelude_bank, 0, &ps.bank, 0, 2 * block_elems);
            *n_blocks = 1;
            *has_partial = true;
        }

        let layer = &self.layers[phys_l];
        let vstate = &state.visits[visit_idx];
        let bank_count = *n_blocks + usize::from(*has_partial);

        // --- A. Depth residual mix for Attention ---
        if phys_l == 0 {
            self.encode_copy_vec(enc, &ps.bank, 0, &ps.h_q, 0, block_elems);
            self.encode_copy_vec(enc, &ps.bank, 0, &ps.h_k, 0, block_elems);
            self.encode_copy_vec(enc, &ps.bank, 0, &ps.h_v, 0, block_elems);
        } else if layer.is_local {
            let rq = layer.attn_res_query.unwrap();
            self.encode_attn_res_mix_batch(enc, &ps.bank, bank_count, rq, 0, &ps.h_q, t_len);
            self.encode_copy_vec(enc, &ps.h_q, 0, &ps.h_k, 0, block_elems);
            self.encode_copy_vec(enc, &ps.h_q, 0, &ps.h_v, 0, block_elems);
        } else {
            let rq = layer.attn_res_query.unwrap();
            self.encode_attn_res_mix_batch(enc, &ps.bank, bank_count, rq, 0, &ps.h_q, t_len);
            self.encode_attn_res_mix_batch(enc, &ps.bank, bank_count, rq, d_bytes, &ps.h_k, t_len);
            self.encode_attn_res_mix_batch(enc, &ps.bank, bank_count, rq, 2 * d_bytes, &ps.h_v, t_len);
        }

        // --- B. Loop message controllers on core passes 1 & 2 ---
        if pass_idx > 0 {
            if let Some(lc) = &layer.loop_ctrl {
                self.encode_attn_res_mix_batch(enc, &ps.prev_pass_blocks, 2, lc.msg_query, d_bytes, &ps.msg_buf, t_len);
                self.encode_loop_ctrl_batch(enc, &ps.h_k, &ps.msg_buf, lc.k_down, lc.k_forget, lc.k_gain, t_len);

                self.encode_attn_res_mix_batch(enc, &ps.prev_pass_blocks, 2, lc.msg_query, 2 * d_bytes, &ps.msg_buf, t_len);
                self.encode_loop_ctrl_batch(enc, &ps.h_v, &ps.msg_buf, lc.v_down, lc.v_forget, lc.v_gain, t_len);

                self.encode_attn_res_mix_batch(enc, &ps.prev_pass_blocks, 2, lc.msg_query, 0, &ps.msg_buf, t_len);
                self.encode_loop_ctrl_batch(enc, &ps.h_q, &ps.msg_buf, lc.q_down, lc.q_forget, lc.q_gain, t_len);
            }
        }

        // --- C. Pre-attention RMSNorm ---
        if layer.is_local {
            let wn = layer.attn_norm.unwrap();
            self.encode_rmsnorm_batch(enc, &ps.h_q, wn, &ps.x_q, d, t_len);
            if pass_idx == 0 {
                self.encode_copy_vec(enc, &ps.x_q, 0, &ps.x_k, 0, block_elems);
                self.encode_copy_vec(enc, &ps.x_q, 0, &ps.x_v, 0, block_elems);
            } else {
                self.encode_rmsnorm_batch(enc, &ps.h_k, wn, &ps.x_k, d, t_len);
                self.encode_rmsnorm_batch(enc, &ps.h_v, wn, &ps.x_v, d, t_len);
            }
        } else {
            self.encode_rmsnorm_batch(enc, &ps.h_q, layer.attn_q_inp_norm.unwrap(), &ps.x_q, d, t_len);
            self.encode_rmsnorm_batch(enc, &ps.h_k, layer.attn_k_inp_norm.unwrap(), &ps.x_k, d, t_len);
            self.encode_rmsnorm_batch(enc, &ps.h_v, layer.attn_v_inp_norm.unwrap(), &ps.x_v, d, t_len);
        }

        // --- D. Batched Q, K, V, Rel, Gate, Sink projections (4-token-tiled GEMM) ---
        self.encode_gemm(enc, layer.attn_q, &ps.x_q, &ps.q, d, q_dim, t_len);
        self.encode_gemm(enc, layer.attn_k, &ps.x_k, &ps.k_raw, d, kv_dim, t_len);
        self.encode_gemm(enc, layer.attn_v, &ps.x_v, &ps.v_raw, d, kv_dim, t_len);
        self.encode_gemm(enc, layer.attn_rel, &ps.x_q, &ps.r, d, rel_dim, t_len);
        self.encode_gemm(enc, layer.attn_gate, &ps.x_q, &ps.gate, d, q_dim, t_len);
        self.encode_gemm(enc, layer.attn_sink, &ps.x_q, &ps.sink, d, n_heads, t_len);

        if layer.is_local {
            self.encode_static_sconv_batch(enc, &ps.k_raw, layer.attn_k_conv, &vstate.k_sconv_hist, &ps.k, kv_dim, t_len);
            self.encode_static_sconv_batch(enc, &ps.v_raw, layer.attn_v_conv, &vstate.v_sconv_hist, &ps.v, kv_dim, t_len);
        } else {
            self.encode_gemm(enc, layer.attn_k_conv_proj.unwrap(), &ps.x_k, &ps.dyn_k, d, dyn_len, t_len);
            self.encode_gemm(enc, layer.attn_v_conv_proj.unwrap(), &ps.x_v, &ps.dyn_v, d, dyn_len, t_len);
            self.encode_dynamic_sconv_batch(enc, &ps.k_raw, layer.attn_k_conv, &ps.dyn_k, &vstate.k_sconv_hist, &ps.k, kv_dim, t_len);
            self.encode_dynamic_sconv_batch(enc, &ps.v_raw, layer.attn_v_conv, &ps.dyn_v, &vstate.v_sconv_hist, &ps.v, kv_dim, t_len);
        }

        // --- E. Batched L2 clip Q/K/R, unit-norm V, append KV cache, and causal attention ---
        let prep_p = BatchPrepAttnParams {
            n_heads: n_heads as u32,
            n_kv_heads: n_kv as u32,
            head_dim: head_dim as u32,
            d_rel: self.cfg.relative_length as u32,
            is_local: u32::from(layer.is_local),
            sliding_window: self.cfg.sliding_window as u32,
            kv_cap: vstate.cap as u32,
            pos_start: state.pos as u32,
            t_len: t_len as u32,
            log_scale_floor: self.cfg.log_scale_floor as u32,
            qk_clip: self.cfg.qk_clip,
            rel_clip: self.cfg.relative_clip,
            rms_norm_eps: self.cfg.rms_norm_eps,
            log_scale_alpha: self.cfg.log_scale_alpha,
            _pad0: 0,
            _pad1: 0,
        };
        self.encode_prepare_qkvr_batch(enc, layer, vstate, &prep_p);

        let n_entries = if layer.is_local {
            (state.pos + t_len).min(vstate.cap)
        } else {
            state.pos + t_len
        };
        let attn_p = PrefillAttnParams {
            n_heads: n_heads as u32,
            n_kv_heads: n_kv as u32,
            head_dim: head_dim as u32,
            d_rel: self.cfg.relative_length as u32,
            rel_extent: self.cfg.relative_extent as u32,
            is_local: u32::from(layer.is_local),
            sliding_window: self.cfg.sliding_window as u32,
            pos_start: state.pos as u32,
            t_len: t_len as u32,
            n_entries: n_entries as u32,
            _pad0: 0,
            _pad1: 0,
        };
        self.encode_prefill_attention(enc, layer, vstate, &attn_p);

        self.encode_gemm(enc, layer.attn_output, &ps.attn_out_heads, &ps.attn_proj, q_dim, d, t_len);

        // --- F. Post-attention short conv -> block boundary check -> update depth residual bank ---
        if phys_l > 0 && phys_l % self.cfg.attn_res_block_size == 0 {
            if phys_l == self.cfg.loop_start + self.cfg.attn_res_block_size {
                self.encode_copy_vec(
                    enc,
                    &ps.bank,
                    (*n_blocks) * block_bytes,
                    &ps.cur_pass_block0,
                    0,
                    block_elems,
                );
            }
            if *has_partial {
                *n_blocks += 1;
                *has_partial = false;
            }
        }
        self.encode_static_sconv_batch(
            enc,
            &ps.attn_proj,
            layer.attn_post_conv,
            &vstate.attn_post_hist,
            &ps.attn_conv_out,
            d,
            t_len,
        );
        let partial_off = (*n_blocks) * block_bytes;
        if *has_partial {
            self.encode_add_inplace(enc, &ps.bank, partial_off, &ps.attn_conv_out, block_elems);
        } else {
            self.encode_copy_vec(enc, &ps.attn_conv_out, 0, &ps.bank, partial_off, block_elems);
            *has_partial = true;
        }

        // --- G. Depth residual mix + loop controller + GPU expert-grouped sparse MoE ---
        let bank_count_ffn = *n_blocks + usize::from(*has_partial);
        self.encode_attn_res_mix_batch(enc, &ps.bank, bank_count_ffn, layer.ffn_res_query, 0, &ps.h_ffn, t_len);
        if pass_idx > 0 {
            if let Some(lc) = &layer.loop_ctrl {
                self.encode_attn_res_mix_batch(enc, &ps.prev_pass_blocks, 2, lc.msg_query, 3 * d_bytes, &ps.msg_buf, t_len);
                self.encode_loop_ctrl_batch(enc, &ps.h_ffn, &ps.msg_buf, lc.ffn_down, lc.ffn_forget, lc.ffn_gain, t_len);
            }
        }

        self.encode_rmsnorm_batch(enc, &ps.h_ffn, layer.ffn_norm, &ps.x_ffn, d, t_len);
        self.encode_moe_batch(enc, layer, t_len);

        self.encode_static_sconv_batch(
            enc,
            &ps.moe_out,
            layer.ffn_post_conv,
            &vstate.ffn_post_hist,
            &ps.ffn_conv_out,
            d,
            t_len,
        );
        self.encode_add_inplace(enc, &ps.bank, partial_off, &ps.ffn_conv_out, block_elems);

        if phys_l == self.cfg.loop_start - 1 {
            self.encode_copy_vec(enc, &ps.bank, 0, &ps.prelude_bank, 0, 2 * block_elems);
        }

        let kv_read_bytes = (t_len * n_entries * kv_dim * 2 * 2) as u64;
        layer.active_weight_bytes + kv_read_bytes
    }

    fn encode_embed_batch_iq4_xs(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        t_len: usize,
    ) {
        let d = self.cfg.embedding_length;
        let row_bytes = quant::row_byte_len(self.token_embd.ty, d);
        let p = BatchEmbedParams {
            t_len: t_len as u32,
            d_model: d as u32,
            row_bytes: row_bytes as u32,
            _pad: 0,
        };
        enc.setComputePipelineState(self.dev.pipeline("embed_lookup_batch_iq4_xs"));
        unsafe {
            enc.setBuffer_offset_atIndex(
                Some(&*self.weights.buffers[self.token_embd.buf_idx]),
                self.token_embd.offset,
                0,
            );
            enc.setBuffer_offset_atIndex(Some(&*self.prefill_scratch.token_ids), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&*self.prefill_scratch.embd_raw), 0, 2);
            enc.setBuffer_offset_atIndex(Some(&*self.grids_buf), 0, 3);
            set_bytes(enc, &p, 4);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: d / 256,
                height: t_len,
                depth: 1,
            },
            size1d(128),
        );
    }

    #[allow(clippy::too_many_arguments)]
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
            MTLSize {
                width: n_out.div_ceil(16),
                height: t_len.div_ceil(64),
                depth: 1,
            },
            size1d(128),
        );
    }

    fn encode_rmsnorm_batch(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x: &MtlBuf,
        weight: F32Slice,
        out: &MtlBuf,
        n: usize,
        t_len: usize,
    ) {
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

    #[allow(clippy::too_many_arguments)]
    fn encode_static_sconv_batch(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x: &MtlBuf,
        weight: F32Slice,
        hist: &MtlBuf,
        out: &MtlBuf,
        channels: usize,
        t_len: usize,
    ) {
        let p = BatchSconvParams {
            channels: channels as u32,
            kernel_size: self.cfg.shortconv_l_cache as u32,
            n_kv_heads: 0,
            head_dim: 0,
            t_len: t_len as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        enc.setComputePipelineState(self.dev.pipeline("static_sconv_batch_f32"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&**x), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&*self.f32_arena), weight.offset, 1);
            enc.setBuffer_offset_atIndex(Some(&**hist), 0, 2);
            enc.setBuffer_offset_atIndex(Some(&**out), 0, 3);
            set_bytes(enc, &p, 4);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(channels.div_ceil(256)), size1d(256));
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_dynamic_sconv_batch(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        x: &MtlBuf,
        static_w: F32Slice,
        dyn_w: &MtlBuf,
        hist: &MtlBuf,
        out: &MtlBuf,
        channels: usize,
        t_len: usize,
    ) {
        let p = BatchSconvParams {
            channels: channels as u32,
            kernel_size: self.cfg.shortconv_l_cache as u32,
            n_kv_heads: self.cfg.head_count_kv[0] as u32,
            head_dim: self.cfg.head_dim as u32,
            t_len: t_len as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        enc.setComputePipelineState(self.dev.pipeline("dynamic_sconv_batch_f32"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&**x), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&*self.f32_arena), static_w.offset, 1);
            enc.setBuffer_offset_atIndex(Some(&**dyn_w), 0, 2);
            enc.setBuffer_offset_atIndex(Some(&**hist), 0, 3);
            enc.setBuffer_offset_atIndex(Some(&**out), 0, 4);
            set_bytes(enc, &p, 5);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(channels.div_ceil(256)), size1d(256));
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_attn_res_mix_batch(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        bank: &MtlBuf,
        count: usize,
        query: F32Slice,
        query_extra_off: usize,
        out: &MtlBuf,
        t_len: usize,
    ) {
        let p = BatchAttnResParams {
            d_model: self.cfg.embedding_length as u32,
            count: count as u32,
            t_len: t_len as u32,
            eps: self.cfg.rms_norm_eps,
        };
        enc.setComputePipelineState(self.dev.pipeline("attn_res_mix_batch_f32"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&**bank), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&*self.f32_arena), query.offset + query_extra_off, 1);
            enc.setBuffer_offset_atIndex(Some(&**out), 0, 2);
            set_bytes(enc, &p, 3);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(t_len), size1d(256));
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_loop_ctrl_batch(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        h: &MtlBuf,
        m: &MtlBuf,
        w_down: F16Slice,
        w_forget: F16Slice,
        w_gain: F16Slice,
        t_len: usize,
    ) {
        let d = self.cfg.embedding_length;
        let rank = self.cfg.loop_gate_rank;
        let p = BatchLoopCtrlParams {
            d_model: d as u32,
            rank: rank as u32,
            t_len: t_len as u32,
            eps: self.cfg.rms_norm_eps,
        };
        enc.setComputePipelineState(self.dev.pipeline("loop_ctrl_down_batch_f16"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&**h), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&**m), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&*self.f16_arena), w_down.offset, 2);
            enc.setBuffer_offset_atIndex(Some(&*self.prefill_scratch.loop_z), 0, 3);
            set_bytes(enc, &p, 4);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: rank.div_ceil(4),
                height: t_len,
                depth: 1,
            },
            size1d(128),
        );

        enc.setComputePipelineState(self.dev.pipeline("loop_ctrl_apply_batch_f16"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&**h), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&**m), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&*self.prefill_scratch.loop_z), 0, 2);
            enc.setBuffer_offset_atIndex(Some(&*self.f16_arena), w_forget.offset, 3);
            enc.setBuffer_offset_atIndex(Some(&*self.f16_arena), w_gain.offset, 4);
            set_bytes(enc, &p, 5);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: d.div_ceil(32),
                height: t_len,
                depth: 1,
            },
            size1d(128),
        );
    }

    fn encode_prepare_qkvr_batch(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        layer: &MetalLayer,
        vstate: &crate::metal::buffers::MetalVisitState,
        p: &BatchPrepAttnParams,
    ) {
        let ps = &self.prefill_scratch;
        enc.setComputePipelineState(self.dev.pipeline("prepare_qkvr_and_append_kv_batch_f32"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*ps.q), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&*ps.k), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&*ps.v), 0, 2);
            enc.setBuffer_offset_atIndex(Some(&*ps.r), 0, 3);
            enc.setBuffer_offset_atIndex(Some(&*self.f32_arena), layer.attn_q_clip.offset, 4);
            enc.setBuffer_offset_atIndex(Some(&*self.f32_arena), layer.attn_rel_clip.offset, 5);
            enc.setBuffer_offset_atIndex(Some(&*vstate.kv_k), 0, 6);
            enc.setBuffer_offset_atIndex(Some(&*vstate.kv_v), 0, 7);
            enc.setBuffer_offset_atIndex(Some(&*vstate.kv_abs_pos), 0, 8);
            set_bytes(enc, p, 9);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: (p.n_heads + p.n_kv_heads) as usize,
                height: p.t_len as usize,
                depth: 1,
            },
            size1d(128),
        );
    }

    fn encode_prefill_attention(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        layer: &MetalLayer,
        vstate: &crate::metal::buffers::MetalVisitState,
        p: &PrefillAttnParams,
    ) {
        let ps = &self.prefill_scratch;
        enc.setComputePipelineState(self.dev.pipeline("prefill_attention_f32"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*ps.q), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&*ps.r), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&*vstate.kv_k), 0, 2);
            enc.setBuffer_offset_atIndex(Some(&*vstate.kv_v), 0, 3);
            enc.setBuffer_offset_atIndex(Some(&*vstate.kv_abs_pos), 0, 4);
            enc.setBuffer_offset_atIndex(Some(&*self.f32_arena), layer.attn_rel_bias.offset, 5);
            enc.setBuffer_offset_atIndex(Some(&*ps.sink), 0, 6);
            enc.setBuffer_offset_atIndex(Some(&*ps.gate), 0, 7);
            enc.setBuffer_offset_atIndex(Some(&*ps.attn_out_heads), 0, 8);
            set_bytes(enc, p, 9);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: p.n_heads as usize,
                height: p.t_len as usize,
                depth: 1,
            },
            size1d(128),
        );
    }

    fn encode_moe_batch(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        layer: &MetalLayer,
        t_len: usize,
    ) {
        let d = self.cfg.embedding_length;
        let n_experts = self.cfg.expert_count;
        let top_k = self.cfg.expert_used_count;
        let ffn_dim = self.cfg.expert_ffn_length;
        let ps = &self.prefill_scratch;

        // 1. Batched F16 router scores -> top-8 selection -> zero-atomic expert bucketing
        let rp = BatchMoeRouterParams {
            d_model: d as u32,
            n_experts: n_experts as u32,
            top_k: top_k as u32,
            t_len: t_len as u32,
            route_scale: self.cfg.expert_weights_scale,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        enc.setComputePipelineState(self.dev.pipeline("moe_router_scores_batch_f16"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*ps.x_ffn), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&*self.f16_arena), layer.ffn_gate_inp.offset, 1);
            enc.setBuffer_offset_atIndex(Some(&*ps.router_logits), 0, 2);
            set_bytes(enc, &rp, 3);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: n_experts.div_ceil(8),
                height: t_len,
                depth: 1,
            },
            size1d(128),
        );

        enc.setComputePipelineState(self.dev.pipeline("moe_router_top8_batch_f32"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*ps.router_logits), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&*self.f32_arena), layer.exp_probs_b.offset, 1);
            enc.setBuffer_offset_atIndex(Some(&*ps.expert_ids), 0, 2);
            enc.setBuffer_offset_atIndex(Some(&*ps.expert_weights), 0, 3);
            set_bytes(enc, &rp, 4);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(t_len), size1d(32));

        enc.setComputePipelineState(self.dev.pipeline("moe_build_buckets_u32"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*ps.expert_ids), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&*ps.exp_counts), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&*ps.exp_offsets), 0, 2);
            enc.setBuffer_offset_atIndex(Some(&*ps.exp_assignments), 0, 3);
            set_bytes(enc, &rp, 4);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(1), size1d(128));

        // 2. Expert-grouped Gate+Up + SiTU (8-token register-tiled, 512 B TG SRAM, zero K-barriers)
        let gu_w = layer.ffn_gate_up_exps;
        let gup = MoeGateUpParams {
            d_model: d as u32,
            ffn_dim: ffn_dim as u32,
            row_bytes: quant::row_byte_len(gu_w.ty, d) as u32,
            has_scale: u32::from(layer.ffn_gate_up_scale.is_some()),
            situ_beta: self.cfg.situ_beta,
            situ_linear_beta: self.cfg.situ_linear_beta,
        };
        enc.setComputePipelineState(self.dev.moe_gate_up_grp_pipeline(gu_w.ty));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*self.weights.buffers[gu_w.buf_idx]), gu_w.offset, 0);
            enc.setBuffer_offset_atIndex(Some(&*ps.x_ffn), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&*ps.exp_counts), 0, 2);
            enc.setBuffer_offset_atIndex(Some(&*ps.exp_offsets), 0, 3);
            enc.setBuffer_offset_atIndex(Some(&*ps.exp_assignments), 0, 4);
            if let Some(sc) = layer.ffn_gate_up_scale {
                enc.setBuffer_offset_atIndex(Some(&*self.f32_arena), sc.offset, 5);
            } else {
                enc.setBuffer_offset_atIndex(Some(&*self.scratch.dummy_f32), 0, 5);
            }
            enc.setBuffer_offset_atIndex(Some(&*ps.moe_hidden), 0, 6);
            enc.setBuffer_offset_atIndex(Some(&*self.grids_buf), 0, 7);
            set_bytes(enc, &gup, 8);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: ffn_dim.div_ceil(4),
                height: n_experts,
                depth: 1,
            },
            size1d(128),
        );

        // 3. Expert-grouped Down projection * (routing_weight * down_scale)
        let dn_w = layer.ffn_down_exps;
        let dnp = MoeDownParams {
            d_model: d as u32,
            ffn_dim: ffn_dim as u32,
            row_bytes: quant::row_byte_len(dn_w.ty, ffn_dim) as u32,
            has_scale: u32::from(layer.ffn_down_scale.is_some()),
        };
        enc.setComputePipelineState(self.dev.moe_down_grp_pipeline(dn_w.ty));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*self.weights.buffers[dn_w.buf_idx]), dn_w.offset, 0);
            enc.setBuffer_offset_atIndex(Some(&*ps.moe_hidden), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&*ps.exp_counts), 0, 2);
            enc.setBuffer_offset_atIndex(Some(&*ps.exp_offsets), 0, 3);
            enc.setBuffer_offset_atIndex(Some(&*ps.exp_assignments), 0, 4);
            enc.setBuffer_offset_atIndex(Some(&*ps.expert_weights), 0, 5);
            if let Some(sc) = layer.ffn_down_scale {
                enc.setBuffer_offset_atIndex(Some(&*self.f32_arena), sc.offset, 6);
            } else {
                enc.setBuffer_offset_atIndex(Some(&*self.scratch.dummy_f32), 0, 6);
            }
            enc.setBuffer_offset_atIndex(Some(&*ps.moe_partials), 0, 7);
            enc.setBuffer_offset_atIndex(Some(&*self.grids_buf), 0, 8);
            set_bytes(enc, &dnp, 9);
        }
        let rows_per_tg = if dn_w.ty == GgmlType::Q2_0 { 8 } else { 4 };
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: d.div_ceil(rows_per_tg),
                height: n_experts,
                depth: 1,
            },
            size1d(128),
        );

        // 4. Reduce top-8 expert outputs per token into `moe_out`
        let red_p = BatchMoeReduceParams {
            d_model: d as u32,
            top_k: top_k as u32,
            t_len: t_len as u32,
            _pad: 0,
        };
        enc.setComputePipelineState(self.dev.pipeline("moe_reduce_topk_batch_f32"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*ps.moe_partials), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&*ps.moe_out), 0, 1);
            set_bytes(enc, &red_p, 2);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: d.div_ceil(256),
                height: t_len,
                depth: 1,
            },
            size1d(256),
        );
    }
}

#[inline]
fn size1d(width: usize) -> MTLSize {
    MTLSize {
        width,
        height: 1,
        depth: 1,
    }
}

#[inline]
unsafe fn set_bytes<T>(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    val: &T,
    index: usize,
) {
    let ptr = NonNull::new(val as *const T as *mut c_void).expect("non-null param");
    enc.setBytes_length_atIndex(ptr, std::mem::size_of::<T>(), index);
}

//! Metal backend for Qwen 3.5 hybrid DeltaNet + gated full attention.
//!
//! Dense projections reuse the 24 `matvec_*` / `gemm_*` kernels. Recurrent state
//! (conv history and the S×S DeltaNet matrix) stays on the GPU. Full-attention
//! layers use the existing F16 KV cache, partial NeoX RoPE, and GQA kernels.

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
use crate::gguf::{GgmlType, GgufFile};
use crate::metal::buffers::{
    alloc_shared, F32ArenaBuilder, F32Slice, IqGrids, MtlBuf, WeightRef, ZeroCopyWeights,
    MAX_PREFILL_CHUNK,
};
use crate::metal::device::{
    gemm_grid, gemm_t8_grid, MetalDevice, GEMM_T8_TILE_TOKENS, GEMM_TG_THREADS,
};
use crate::metal::MetalTokenStats;
use crate::mmap::MmapFile;
use crate::model::qwen35::Qwen35Config;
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
    _pad: u32,
}

#[repr(C)]
struct SwiGluParams {
    total_n: u32,
    _pad: u32,
}

#[repr(C)]
struct ConvParams {
    channels: u32,
    kernel: u32,
    t_len: u32,
    _pad: u32,
}

#[repr(C)]
struct SplitQkvParams {
    t_len: u32,
    qkv_dim: u32,
    key_dim: u32,
    value_dim: u32,
}

#[repr(C)]
struct L2Params {
    n_heads: u32,
    head_dim: u32,
    t_len: u32,
    eps: f32,
}

#[repr(C)]
struct DeltaParams {
    n_v_heads: u32,
    n_k_heads: u32,
    d_state: u32,
    t_len: u32,
}

#[repr(C)]
struct GatedRmsParams {
    n_heads: u32,
    head_dim: u32,
    t_len: u32,
    eps: f32,
}

#[repr(C)]
struct SplitQgParams {
    t_len: u32,
    n_heads: u32,
    head_dim: u32,
    _pad: u32,
}

#[repr(C)]
struct SigmoidParams {
    n: u32,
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

fn zero_buf(buf: &MtlBuf) {
    unsafe {
        std::ptr::write_bytes(buf.contents().as_ptr() as *mut u8, 0, buf.length());
    }
}

/// Snapshots kept per state, oldest dropped first.
const SNAPSHOTS: usize = 2;

/// A copy of the recurrent state at `pos`. The KV rows before `pos` stay in place, so this is all
/// it takes to go back there.
struct Qwen35Snapshot {
    pos: usize,
    conv: Vec<MtlBuf>,
    ssm: Vec<MtlBuf>,
}

/// GPU recurrent + KV state for one Qwen 3.5 sequence.
pub struct MetalQwen35State {
    /// Oldest first. Every one is at or before `pos`.
    snapshots: Vec<Qwen35Snapshot>,
    /// Buffers of dropped snapshots, for the next one.
    spare: Vec<Qwen35Snapshot>,
    pub conv_state: Vec<MtlBuf>,
    pub ssm_state: Vec<MtlBuf>,
    pub kv_k: Vec<MtlBuf>,
    pub kv_v: Vec<MtlBuf>,
    pub pos: usize,
    pub max_ctx: usize,
}

impl MetalQwen35State {
    pub fn with_max_ctx(
        device: &ProtocolObject<dyn objc2_metal::MTLDevice>,
        cfg: &Qwen35Config,
        max_ctx: usize,
    ) -> io::Result<Self> {
        let clamped = max_ctx.min(cfg.context_length).max(16);
        let hist_bytes = cfg.ssm_conv_kernel.saturating_sub(1) * cfg.qkv_dim() * 4;
        let ssm_bytes = cfg.ssm_n_v_heads * cfg.ssm_state_size * cfg.ssm_state_size * 4;
        let kv_bytes = clamped * cfg.kv_dim() * 2;
        let mut conv_state = Vec::with_capacity(cfg.block_count);
        let mut ssm_state = Vec::with_capacity(cfg.block_count);
        let mut kv_k = Vec::with_capacity(cfg.block_count);
        let mut kv_v = Vec::with_capacity(cfg.block_count);
        for l in 0..cfg.block_count {
            if cfg.is_full_attn(l) {
                conv_state.push(alloc_shared(device, 16)?);
                ssm_state.push(alloc_shared(device, 16)?);
                kv_k.push(alloc_shared(device, kv_bytes)?);
                kv_v.push(alloc_shared(device, kv_bytes)?);
            } else {
                let conv = alloc_shared(device, hist_bytes.max(16))?;
                let ssm = alloc_shared(device, ssm_bytes.max(16))?;
                zero_buf(&conv);
                zero_buf(&ssm);
                conv_state.push(conv);
                ssm_state.push(ssm);
                kv_k.push(alloc_shared(device, 16)?);
                kv_v.push(alloc_shared(device, 16)?);
            }
        }
        Ok(Self {
            snapshots: Vec::new(),
            spare: Vec::new(),
            conv_state,
            ssm_state,
            kv_k,
            kv_v,
            pos: 0,
            max_ctx: clamped,
        })
    }

    /// Goes back to the snapshot taken at `pos`; false if there is none. Later ones are dropped,
    /// because the KV rows under them will be overwritten.
    pub fn rewind(&mut self, pos: usize) -> bool {
        let Some(at) = self.snapshots.iter().position(|s| s.pos == pos) else {
            return false;
        };
        self.spare.extend(self.snapshots.drain(at + 1..));
        let snapshot = &self.snapshots[at];
        for (src, dst) in snapshot.conv.iter().zip(&self.conv_state).chain(snapshot.ssm.iter().zip(&self.ssm_state)) {
            copy_buf(src, dst);
        }
        self.pos = pos;
        true
    }

    /// Positions `rewind` can go back to.
    pub fn snapshot_positions(&self) -> impl Iterator<Item = usize> + '_ {
        self.snapshots.iter().map(|s| s.pos)
    }

    pub fn reset(&mut self) {
        self.spare.append(&mut self.snapshots);
        self.pos = 0;
        for b in &self.conv_state {
            zero_buf(b);
        }
        for b in &self.ssm_state {
            zero_buf(b);
        }
    }
}

/// Most tokens that can be fed after one checkpoint.
pub const JOURNAL_TOKENS: usize = 16;

/// What it takes to undo the last tokens of a `MetalQwen35State`: a copy of the recurrent state
/// at the checkpoint, and each recurrent layer's inputs since, to replay the ones that are kept.
pub struct Qwen35Journal {
    conv: Vec<MtlBuf>,
    ssm: Vec<MtlBuf>,
    mixed: Vec<MtlBuf>,
    alpha: Vec<MtlBuf>,
    beta: Vec<MtlBuf>,
    logits: MtlBuf,
    start_pos: usize,
    len: usize,
}

fn copy_buf(src: &MtlBuf, dst: &MtlBuf) {
    debug_assert_eq!(src.length(), dst.length());
    unsafe {
        std::ptr::copy_nonoverlapping(
            src.contents().as_ptr() as *const u8,
            dst.contents().as_ptr() as *mut u8,
            src.length(),
        );
    }
}

struct Scratch {
    x: MtlBuf,
    x_norm: MtlBuf,
    mixed: MtlBuf,
    conv_out: MtlBuf,
    q_ssm: MtlBuf,
    k_ssm: MtlBuf,
    v_ssm: MtlBuf,
    y_ssm: MtlBuf,
    /// Per-split results of the one-token attention block pass.
    fa_partial: MtlBuf,
    z: MtlBuf,
    alpha: MtlBuf,
    beta: MtlBuf,
    qg: MtlBuf,
    q: MtlBuf,
    gate: MtlBuf,
    k: MtlBuf,
    v: MtlBuf,
    attn_heads: MtlBuf,
    attn_out: MtlBuf,
    ffn_gate: MtlBuf,
    ffn_up: MtlBuf,
    ffn_out: MtlBuf,
    logits: MtlBuf,
}

impl Scratch {
    fn new(
        device: &ProtocolObject<dyn objc2_metal::MTLDevice>,
        cfg: &Qwen35Config,
        max_t: usize,
    ) -> io::Result<Self> {
        let f32_buf = |n: usize| alloc_shared(device, n * 4);
        let d = cfg.embedding_length;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let ffn = cfg.feed_forward_length;
        Ok(Self {
            x: f32_buf(max_t * d)?,
            x_norm: f32_buf(max_t * d)?,
            mixed: f32_buf(max_t * cfg.qkv_dim())?,
            conv_out: f32_buf(max_t * cfg.qkv_dim())?,
            q_ssm: f32_buf(max_t * cfg.key_dim())?,
            k_ssm: f32_buf(max_t * cfg.key_dim())?,
            v_ssm: f32_buf(max_t * cfg.value_dim())?,
            y_ssm: f32_buf(max_t * cfg.value_dim())?,
            z: f32_buf(max_t * cfg.value_dim())?,
            fa_partial: alloc_shared(device, partial_bytes(cfg.head_count, cfg.head_dim, 1))?,
            alpha: f32_buf(max_t * cfg.ssm_n_v_heads)?,
            beta: f32_buf(max_t * cfg.ssm_n_v_heads)?,
            qg: f32_buf(max_t * q_dim * 2)?,
            q: f32_buf(max_t * q_dim)?,
            gate: f32_buf(max_t * q_dim)?,
            k: f32_buf(max_t * kv_dim)?,
            v: f32_buf(max_t * kv_dim)?,
            attn_heads: f32_buf(max_t * q_dim)?,
            attn_out: f32_buf(max_t * d)?,
            ffn_gate: f32_buf(max_t * ffn)?,
            ffn_up: f32_buf(max_t * ffn)?,
            ffn_out: f32_buf(max_t * d)?,
            logits: f32_buf(cfg.vocab_size)?,
        })
    }
}

struct DeltaW {
    qkv: WeightRef,
    z: WeightRef,
    alpha: WeightRef,
    beta: WeightRef,
    out: WeightRef,
    conv: F32Slice,
    dt_bias: F32Slice,
    ssm_a: F32Slice,
    ssm_norm: F32Slice,
    bytes: u64,
}

struct FullW {
    q: WeightRef,
    k: WeightRef,
    v: WeightRef,
    out: WeightRef,
    q_norm: F32Slice,
    k_norm: F32Slice,
    bytes: u64,
}

enum LayerKind {
    Delta(DeltaW),
    Full(FullW),
}

struct Layer {
    attn_norm: F32Slice,
    post_norm: F32Slice,
    ffn_gate: WeightRef,
    ffn_up: WeightRef,
    ffn_down: WeightRef,
    kind: LayerKind,
}

pub struct MetalQwen35Model<'a> {
    pub cfg: Qwen35Config,
    pub dev: MetalDevice,
    mmap: &'a MmapFile,
    weights: ZeroCopyWeights,
    f32_arena: MtlBuf,
    grids_buf: MtlBuf,
    scratch: Scratch,
    token_embd: WeightRef,
    embd_file_off: usize,
    embd_byte_len: usize,
    layers: Vec<Layer>,
    output_norm: F32Slice,
    output_weight: WeightRef,
}

impl<'a> MetalQwen35Model<'a> {
    pub fn load(cfg: Qwen35Config, gguf: &GgufFile, mmap: &'a MmapFile) -> io::Result<Self> {
        let dev = MetalDevice::new()?;
        let mut weights = ZeroCopyWeights::new(&dev.device, mmap)?;
        let grids_buf = IqGrids::to_metal_buffer(&dev.device)?;
        let scratch = Scratch::new(&dev.device, &cfg, MAX_PREFILL_CHUNK)?;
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

        let (embd_file_off, embd_info) = mmap.tensor_offset(gguf, "token_embd.weight")?;
        let token_embd = bind_checked(&mut weights, "token_embd.weight")?;
        let output_norm = arena.push_gguf_tensor(gguf, mmap, "output_norm.weight")?;
        let output_weight = if gguf.tensor("output.weight").is_some() {
            bind_checked(&mut weights, "output.weight")?
        } else {
            token_embd
        };

        let mut layers = Vec::with_capacity(cfg.block_count);
        for l in 0..cfg.block_count {
            let p = format!("blk.{l}");
            let attn_norm = arena.push_gguf_tensor(gguf, mmap, &format!("{p}.attn_norm.weight"))?;
            let post_norm =
                arena.push_gguf_tensor(gguf, mmap, &format!("{p}.post_attention_norm.weight"))?;
            let ffn_gate = bind_checked(&mut weights, &format!("{p}.ffn_gate.weight"))?;
            let ffn_up = bind_checked(&mut weights, &format!("{p}.ffn_up.weight"))?;
            let ffn_down = bind_checked(&mut weights, &format!("{p}.ffn_down.weight"))?;
            let kind = if cfg.is_full_attn(l) {
                let q = bind_checked(&mut weights, &format!("{p}.attn_q.weight"))?;
                let k = bind_checked(&mut weights, &format!("{p}.attn_k.weight"))?;
                let v = bind_checked(&mut weights, &format!("{p}.attn_v.weight"))?;
                let out = bind_checked(&mut weights, &format!("{p}.attn_output.weight"))?;
                let bytes = (q.byte_len + k.byte_len + v.byte_len + out.byte_len
                    + ffn_gate.byte_len
                    + ffn_up.byte_len
                    + ffn_down.byte_len) as u64;
                LayerKind::Full(FullW {
                    q,
                    k,
                    v,
                    out,
                    q_norm: arena.push_gguf_tensor(gguf, mmap, &format!("{p}.attn_q_norm.weight"))?,
                    k_norm: arena.push_gguf_tensor(gguf, mmap, &format!("{p}.attn_k_norm.weight"))?,
                    bytes,
                })
            } else {
                let qkv = bind_checked(&mut weights, &format!("{p}.attn_qkv.weight"))?;
                let z = bind_checked(&mut weights, &format!("{p}.attn_gate.weight"))?;
                let alpha = bind_checked(&mut weights, &format!("{p}.ssm_alpha.weight"))?;
                let beta = bind_checked(&mut weights, &format!("{p}.ssm_beta.weight"))?;
                let out = bind_checked(&mut weights, &format!("{p}.ssm_out.weight"))?;
                let bytes = (qkv.byte_len + z.byte_len + alpha.byte_len + beta.byte_len
                    + out.byte_len
                    + ffn_gate.byte_len
                    + ffn_up.byte_len
                    + ffn_down.byte_len) as u64;
                LayerKind::Delta(DeltaW {
                    qkv,
                    z,
                    alpha,
                    beta,
                    out,
                    conv: arena.push_gguf_tensor(gguf, mmap, &format!("{p}.ssm_conv1d.weight"))?,
                    dt_bias: arena.push_gguf_tensor(gguf, mmap, &format!("{p}.ssm_dt.bias"))?,
                    ssm_a: arena.push_gguf_tensor(gguf, mmap, &format!("{p}.ssm_a"))?,
                    ssm_norm: arena
                        .push_gguf_tensor(gguf, mmap, &format!("{p}.ssm_norm.weight"))?,
                    bytes,
                })
            };
            layers.push(Layer {
                attn_norm,
                post_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
                kind,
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
            embd_file_off,
            embd_byte_len: embd_info.byte_size as usize,
            layers,
            output_norm,
            output_weight,
        })
    }

    pub fn new_state_with_max_ctx(&self, max_ctx: usize) -> io::Result<MetalQwen35State> {
        MetalQwen35State::with_max_ctx(&self.dev.device, &self.cfg, max_ctx)
    }

    /// Records the current position for `rewind`.
    pub fn snapshot(&self, state: &mut MetalQwen35State) -> io::Result<()> {
        if state.snapshot_positions().any(|p| p == state.pos) {
            return Ok(());
        }
        if state.snapshots.len() == SNAPSHOTS {
            let oldest = state.snapshots.remove(0);
            state.spare.push(oldest);
        }
        let mut snapshot = match state.spare.pop() {
            Some(s) => s,
            None => {
                let alloc = |bufs: &[MtlBuf]| -> io::Result<Vec<MtlBuf>> {
                    bufs.iter().map(|b| alloc_shared(&self.dev.device, b.length())).collect()
                };
                Qwen35Snapshot { pos: 0, conv: alloc(&state.conv_state)?, ssm: alloc(&state.ssm_state)? }
            }
        };
        for (src, dst) in state.conv_state.iter().zip(&snapshot.conv).chain(state.ssm_state.iter().zip(&snapshot.ssm)) {
            copy_buf(src, dst);
        }
        snapshot.pos = state.pos;
        state.snapshots.push(snapshot);
        Ok(())
    }

    pub fn new_journal(&self) -> io::Result<Qwen35Journal> {
        let cfg = &self.cfg;
        let dev = &self.dev.device;
        let mut j = Qwen35Journal {
            conv: Vec::new(),
            ssm: Vec::new(),
            mixed: Vec::new(),
            alpha: Vec::new(),
            beta: Vec::new(),
            logits: alloc_shared(dev, JOURNAL_TOKENS * cfg.vocab_size * 4)?,
            start_pos: 0,
            len: 0,
        };
        let hist = cfg.ssm_conv_kernel.saturating_sub(1) * cfg.qkv_dim() * 4;
        let ssm = cfg.ssm_n_v_heads * cfg.ssm_state_size * cfg.ssm_state_size * 4;
        for l in 0..cfg.block_count {
            let size = |n: usize| if cfg.is_full_attn(l) { 16 } else { n.max(16) };
            j.conv.push(alloc_shared(dev, size(hist))?);
            j.ssm.push(alloc_shared(dev, size(ssm))?);
            j.mixed.push(alloc_shared(dev, size(JOURNAL_TOKENS * cfg.qkv_dim() * 4))?);
            j.alpha.push(alloc_shared(dev, size(JOURNAL_TOKENS * cfg.ssm_n_v_heads * 4))?);
            j.beta.push(alloc_shared(dev, size(JOURNAL_TOKENS * cfg.ssm_n_v_heads * 4))?);
        }
        Ok(j)
    }

    /// Marks the point `rollback` counts from.
    pub fn checkpoint(&self, state: &MetalQwen35State, journal: &mut Qwen35Journal) {
        for l in 0..self.cfg.block_count {
            if !self.cfg.is_full_attn(l) {
                copy_buf(&state.conv_state[l], &journal.conv[l]);
                copy_buf(&state.ssm_state[l], &journal.ssm[l]);
            }
        }
        journal.start_pos = state.pos;
        journal.len = 0;
    }

    /// Feeds `tokens` and returns the logits after each of them, concatenated.
    pub fn forward_journaled(
        &self,
        tokens: &[u32],
        state: &mut MetalQwen35State,
        journal: &mut Qwen35Journal,
    ) -> Vec<f32> {
        let t_len = tokens.len();
        let pos = state.pos;
        assert!(t_len > 0 && journal.len + t_len <= JOURNAL_TOKENS, "journal overflow");
        assert_eq!(pos, journal.start_pos + journal.len, "state moved since the checkpoint");
        assert!(pos + t_len <= state.max_ctx, "Context limit exceeded");
        self.write_embeddings(tokens);
        let cfg = &self.cfg;
        let d = cfg.embedding_length;
        let cmd = self.dev.queue.commandBuffer().expect("commandBuffer failed");
        let enc = cmd.computeCommandEncoder().expect("encoder failed");
        for l in 0..cfg.block_count {
            self.encode_layer(&enc, l, pos, t_len, state);
            if !cfg.is_full_attn(l) {
                let at = journal.len;
                let n_v = cfg.ssm_n_v_heads;
                self.encode_copy(&enc, &self.scratch.mixed, &journal.mixed[l], at * cfg.qkv_dim(), t_len * cfg.qkv_dim());
                self.encode_copy(&enc, &self.scratch.alpha, &journal.alpha[l], at * n_v, t_len * n_v);
                self.encode_copy(&enc, &self.scratch.beta, &journal.beta[l], at * n_v, t_len * n_v);
            }
        }
        self.encode_rmsnorm(&enc, &self.scratch.x, self.output_norm, &self.scratch.x_norm, d, t_len);
        self.encode_linear(&enc, self.output_weight, &self.scratch.x_norm, &journal.logits, d, cfg.vocab_size, t_len);
        enc.endEncoding();
        cmd.commit();
        cmd.waitUntilCompleted();
        state.pos += t_len;
        journal.len += t_len;
        read_buf_f32(&journal.logits, t_len * cfg.vocab_size)
    }

    /// Keeps the first `keep` tokens fed since the checkpoint and forgets the rest. Full-attention
    /// layers only need `pos` moved back: later tokens overwrite the stale KV rows.
    pub fn rollback(&self, state: &mut MetalQwen35State, journal: &mut Qwen35Journal, keep: usize) {
        assert!(keep <= journal.len);
        if keep == journal.len {
            return;
        }
        let cmd = self.dev.queue.commandBuffer().expect("commandBuffer failed");
        let enc = cmd.computeCommandEncoder().expect("encoder failed");
        for (l, layer) in self.layers.iter().enumerate() {
            let LayerKind::Delta(w) = &layer.kind else { continue };
            copy_buf(&journal.conv[l], &state.conv_state[l]);
            copy_buf(&journal.ssm[l], &state.ssm_state[l]);
            if keep > 0 {
                let inputs = [&journal.mixed[l], &journal.alpha[l], &journal.beta[l]];
                self.encode_recurrence(&enc, w, keep, inputs, &state.conv_state[l], &state.ssm_state[l]);
            }
        }
        enc.endEncoding();
        cmd.commit();
        cmd.waitUntilCompleted();
        state.pos = journal.start_pos + keep;
        journal.len = keep;
    }

    fn encode_copy(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        src: &MtlBuf,
        dst: &MtlBuf,
        dst_at: usize,
        n: usize,
    ) {
        let p = VecParams { n: n as u32, scalar: 0.0 };
        enc.setComputePipelineState(self.dev.pipeline("copy_vec_f32"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&**src), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&**dst), dst_at * 4, 1);
            set_bytes(enc, &p, 2);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(n.div_ceil(256)), size1d(256));
    }

    fn write_embeddings(&self, tokens: &[u32]) {
        let d = self.cfg.embedding_length;
        let emb_bytes = &self.mmap.as_bytes()[self.embd_file_off..self.embd_file_off + self.embd_byte_len];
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

    pub fn forward_token(
        &self,
        token_id: u32,
        state: &mut MetalQwen35State,
        compute_logits: bool,
    ) -> (Vec<f32>, MetalTokenStats) {
        let t0 = Instant::now();
        let pos = state.pos;
        assert!(pos < state.max_ctx, "Context limit exceeded: pos={pos}");
        self.write_embeddings(&[token_id]);

        let cmd = self.dev.queue.commandBuffer().expect("commandBuffer failed");
        let enc = cmd.computeCommandEncoder().expect("computeCommandEncoder failed");
        let mut bytes_read = 0u64;
        for l in 0..self.cfg.block_count {
            self.encode_layer(&enc, l, pos, 1, state);
            bytes_read += self.layer_bytes(l);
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

    pub fn forward_token_traced<F>(
        &self,
        token_id: u32,
        state: &mut MetalQwen35State,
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

    /// Runs a single decode token with per-stage GPU timing (`GPUStartTime`/`GPUEndTime`),
    /// returning `(category_name, gpu_ms, bytes_read, call_count)` sorted by category.
    pub fn profile_token(
        &self,
        token_id: u32,
        state: &mut MetalQwen35State,
    ) -> Vec<(String, f64, u64, usize)> {
        use std::collections::BTreeMap;

        let cfg = &self.cfg;
        let d = cfg.embedding_length;
        let ffn = cfg.feed_forward_length;
        let qkv_dim = cfg.qkv_dim();
        let key_dim = cfg.key_dim();
        let value_dim = cfg.value_dim();
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let pos = state.pos;
        assert!(pos < state.max_ctx, "Context limit exceeded: pos={pos}");
        self.write_embeddings(&[token_id]);

        let mut acc: BTreeMap<String, (f64, u64, usize)> = BTreeMap::new();
        let mut record = |cat: &str, ms: f64, bytes: u64| {
            let e = acc.entry(cat.to_string()).or_insert((0.0, 0, 0));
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

        for l in 0..cfg.block_count {
            let layer = &self.layers[l];

            let ms = run_timed(&|enc| {
                self.encode_rmsnorm(enc, &self.scratch.x, layer.attn_norm, &self.scratch.x_norm, d, 1);
            });
            record("01_norms_res", ms, (d * 4) as u64);

            match &layer.kind {
                LayerKind::Delta(w) => {
                    let ms = run_timed(&|enc| {
                        self.encode_linear(enc, w.qkv, &self.scratch.x_norm, &self.scratch.mixed, d, qkv_dim, 1);
                        self.encode_linear(enc, w.z, &self.scratch.x_norm, &self.scratch.z, d, value_dim, 1);
                    });
                    record("02_delta_proj_qkv_z", ms, (w.qkv.byte_len + w.z.byte_len) as u64);

                    let ms = run_timed(&|enc| {
                        self.encode_alpha_beta(enc, w.alpha, w.beta, d, cfg.ssm_n_v_heads, 1);
                    });
                    record("03_delta_proj_ab", ms, (w.alpha.byte_len + w.beta.byte_len) as u64);

                    let ms = run_timed(&|enc| {
                        let cp = ConvParams {
                            channels: qkv_dim as u32,
                            kernel: cfg.ssm_conv_kernel as u32,
                            t_len: 1,
                            _pad: 0,
                        };
                        enc.setComputePipelineState(self.dev.pipeline("qwen35_conv1d_silu_f32"));
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(&*self.scratch.mixed), 0, 0);
                            enc.setBuffer_offset_atIndex(Some(&*self.f32_arena), w.conv.offset, 1);
                            enc.setBuffer_offset_atIndex(Some(&*state.conv_state[l]), 0, 2);
                            enc.setBuffer_offset_atIndex(Some(&*self.scratch.conv_out), 0, 3);
                            set_bytes(enc, &cp, 4);
                        }
                        enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(qkv_dim.div_ceil(256)), size1d(256));

                        let sp = SplitQkvParams {
                            t_len: 1,
                            qkv_dim: qkv_dim as u32,
                            key_dim: key_dim as u32,
                            value_dim: value_dim as u32,
                        };
                        enc.setComputePipelineState(self.dev.pipeline("qwen35_split_qkv_f32"));
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(&*self.scratch.conv_out), 0, 0);
                            enc.setBuffer_offset_atIndex(Some(&*self.scratch.q_ssm), 0, 1);
                            enc.setBuffer_offset_atIndex(Some(&*self.scratch.k_ssm), 0, 2);
                            enc.setBuffer_offset_atIndex(Some(&*self.scratch.v_ssm), 0, 3);
                            set_bytes(enc, &sp, 4);
                        }
                        enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(qkv_dim.div_ceil(256)), size1d(256));

                        let lp = L2Params {
                            n_heads: cfg.ssm_n_k_heads as u32,
                            head_dim: cfg.ssm_state_size as u32,
                            t_len: 1,
                            eps: cfg.rms_norm_eps,
                        };
                        enc.setComputePipelineState(self.dev.pipeline("qwen35_l2_norm_f32"));
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(&*self.scratch.q_ssm), 0, 0);
                            set_bytes(enc, &lp, 1);
                        }
                        enc.dispatchThreadgroups_threadsPerThreadgroup(
                            MTLSize { width: cfg.ssm_n_k_heads, height: 1, depth: 1 },
                            size1d(128),
                        );
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(&*self.scratch.k_ssm), 0, 0);
                            set_bytes(enc, &lp, 1);
                        }
                        enc.dispatchThreadgroups_threadsPerThreadgroup(
                            MTLSize { width: cfg.ssm_n_k_heads, height: 1, depth: 1 },
                            size1d(128),
                        );
                    });
                    record("04_delta_conv_split_l2", ms, (qkv_dim * cfg.ssm_conv_kernel * 4) as u64);

                    let ms = run_timed(&|enc| {
                        let dp = DeltaParams {
                            n_v_heads: cfg.ssm_n_v_heads as u32,
                            n_k_heads: cfg.ssm_n_k_heads as u32,
                            d_state: cfg.ssm_state_size as u32,
                            t_len: 1,
                        };
                        enc.setComputePipelineState(self.dev.pipeline("qwen35_deltanet_f32"));
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(&*self.scratch.q_ssm), 0, 0);
                            enc.setBuffer_offset_atIndex(Some(&*self.scratch.k_ssm), 0, 1);
                            enc.setBuffer_offset_atIndex(Some(&*self.scratch.v_ssm), 0, 2);
                            enc.setBuffer_offset_atIndex(Some(&*self.scratch.alpha), 0, 3);
                            enc.setBuffer_offset_atIndex(Some(&*self.scratch.beta), 0, 4);
                            enc.setBuffer_offset_atIndex(Some(&*self.f32_arena), w.dt_bias.offset, 5);
                            enc.setBuffer_offset_atIndex(Some(&*self.f32_arena), w.ssm_a.offset, 6);
                            enc.setBuffer_offset_atIndex(Some(&*state.ssm_state[l]), 0, 7);
                            enc.setBuffer_offset_atIndex(Some(&*self.scratch.y_ssm), 0, 8);
                            set_bytes(enc, &dp, 9);
                        }
                        enc.dispatchThreadgroups_threadsPerThreadgroup(
                            MTLSize {
                                width: cfg.ssm_n_v_heads,
                                height: cfg.ssm_state_size.div_ceil(16),
                                depth: 1,
                            },
                            size1d(128),
                        );
                    });
                    let ssm_bytes = (cfg.ssm_n_v_heads * cfg.ssm_state_size * cfg.ssm_state_size * 4 * 2) as u64;
                    record("05_deltanet_state", ms, ssm_bytes);

                    let ms = run_timed(&|enc| {
                        let gp = GatedRmsParams {
                            n_heads: cfg.ssm_n_v_heads as u32,
                            head_dim: cfg.ssm_state_size as u32,
                            t_len: 1,
                            eps: cfg.rms_norm_eps,
                        };
                        enc.setComputePipelineState(self.dev.pipeline("qwen35_gated_rmsnorm_f32"));
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(&*self.scratch.y_ssm), 0, 0);
                            enc.setBuffer_offset_atIndex(Some(&*self.scratch.z), 0, 1);
                            enc.setBuffer_offset_atIndex(Some(&*self.f32_arena), w.ssm_norm.offset, 2);
                            set_bytes(enc, &gp, 3);
                        }
                        enc.dispatchThreadgroups_threadsPerThreadgroup(
                            MTLSize { width: cfg.ssm_n_v_heads, height: 1, depth: 1 },
                            size1d(128),
                        );
                    });
                    record("06_delta_gated_norm", ms, (value_dim * 4 * 3) as u64);

                    let ms = run_timed(&|enc| {
                        self.encode_linear(enc, w.out, &self.scratch.y_ssm, &self.scratch.attn_out, value_dim, d, 1);
                    });
                    record("07_delta_out", ms, w.out.byte_len as u64);
                }
                LayerKind::Full(w) => {
                    let ms = run_timed(&|enc| {
                        self.encode_linear(enc, w.q, &self.scratch.x_norm, &self.scratch.qg, d, q_dim * 2, 1);
                        self.encode_linear(enc, w.k, &self.scratch.x_norm, &self.scratch.k, d, kv_dim, 1);
                        self.encode_linear(enc, w.v, &self.scratch.x_norm, &self.scratch.v, d, kv_dim, 1);
                    });
                    record("08_full_qkv_proj", ms, (w.q.byte_len + w.k.byte_len + w.v.byte_len) as u64);

                    let ms = run_timed(&|enc| {
                        let sp = SplitQgParams {
                            t_len: 1,
                            n_heads: cfg.head_count as u32,
                            head_dim: cfg.head_dim as u32,
                            _pad: 0,
                        };
                        enc.setComputePipelineState(self.dev.pipeline("qwen35_split_q_gate_f32"));
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(&*self.scratch.qg), 0, 0);
                            enc.setBuffer_offset_atIndex(Some(&*self.scratch.q), 0, 1);
                            enc.setBuffer_offset_atIndex(Some(&*self.scratch.gate), 0, 2);
                            set_bytes(enc, &sp, 3);
                        }
                        enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(q_dim.div_ceil(256)), size1d(256));

                        self.encode_head_rmsnorm(enc, &self.scratch.q, w.q_norm, cfg.head_count, cfg.head_dim, 1);
                        self.encode_head_rmsnorm(enc, &self.scratch.k, w.k_norm, cfg.head_count_kv, cfg.head_dim, 1);
                        self.encode_rope(enc, &self.scratch.q, cfg.head_count, pos, 1);
                        self.encode_rope(enc, &self.scratch.k, cfg.head_count_kv, pos, 1);

                        let kp = KvAppendParams {
                            kv_dim: kv_dim as u32,
                            start_pos: pos as u32,
                            t_len: 1,
                            _pad: 0,
                        };
                        enc.setComputePipelineState(self.dev.pipeline("kv_append_f16"));
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(&*self.scratch.k), 0, 0);
                            enc.setBuffer_offset_atIndex(Some(&*self.scratch.v), 0, 1);
                            enc.setBuffer_offset_atIndex(Some(&*state.kv_k[l]), 0, 2);
                            enc.setBuffer_offset_atIndex(Some(&*state.kv_v[l]), 0, 3);
                            set_bytes(enc, &kp, 4);
                        }
                        enc.dispatchThreadgroups_threadsPerThreadgroup(
                            MTLSize { width: kv_dim.div_ceil(256), height: 1, depth: 1 },
                            size1d(256),
                        );

                        self.encode_attention(enc, pos, 1, &state.kv_k[l], &state.kv_v[l]);

                        let gp = SigmoidParams { n: q_dim as u32, _pad: 0 };
                        enc.setComputePipelineState(self.dev.pipeline("qwen35_mul_sigmoid_gate_f32"));
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(&*self.scratch.attn_heads), 0, 0);
                            enc.setBuffer_offset_atIndex(Some(&*self.scratch.gate), 0, 1);
                            set_bytes(enc, &gp, 2);
                        }
                        enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(q_dim.div_ceil(256)), size1d(256));
                    });
                    record("09_full_attn_core", ms, ((pos + 1) * kv_dim * 2 * 2) as u64);

                    let ms = run_timed(&|enc| {
                        self.encode_linear(enc, w.out, &self.scratch.attn_heads, &self.scratch.attn_out, q_dim, d, 1);
                    });
                    record("10_full_out", ms, w.out.byte_len as u64);
                }
            }

            let ms = run_timed(&|enc| {
                self.encode_add_inplace(enc, &self.scratch.x, &self.scratch.attn_out, d);
                self.encode_rmsnorm(enc, &self.scratch.x, layer.post_norm, &self.scratch.x_norm, d, 1);
            });
            record("01_norms_res", ms, (d * 4 * 3) as u64);

            let fused_gu = layer.ffn_gate.ty == layer.ffn_up.ty
                && crate::metal::device::matvec_gu_swiglu_kernel_name(layer.ffn_gate.ty).is_some();
            if fused_gu {
                let ms = run_timed(&|enc| {
                    self.encode_ffn_gate_up_swiglu(enc, layer.ffn_gate, layer.ffn_up, d, ffn);
                });
                record("11_ffn_gate_up", ms, (layer.ffn_gate.byte_len + layer.ffn_up.byte_len) as u64);
            } else {
                let ms = run_timed(&|enc| {
                    self.encode_linear(enc, layer.ffn_gate, &self.scratch.x_norm, &self.scratch.ffn_gate, d, ffn, 1);
                    self.encode_linear(enc, layer.ffn_up, &self.scratch.x_norm, &self.scratch.ffn_up, d, ffn, 1);
                });
                record("11_ffn_gate_up", ms, (layer.ffn_gate.byte_len + layer.ffn_up.byte_len) as u64);

                let ms = run_timed(&|enc| {
                    self.encode_swiglu(enc, ffn);
                });
                record("12_ffn_swiglu", ms, (ffn * 4 * 3) as u64);
            }

            let ms = run_timed(&|enc| {
                self.encode_linear(enc, layer.ffn_down, &self.scratch.ffn_gate, &self.scratch.ffn_out, ffn, d, 1);
            });
            record("13_ffn_down", ms, layer.ffn_down.byte_len as u64);

            let ms = run_timed(&|enc| {
                self.encode_add_inplace(enc, &self.scratch.x, &self.scratch.ffn_out, d);
            });
            record("01_norms_res", ms, (d * 4 * 3) as u64);
        }

        let ms = run_timed(&|enc| {
            self.encode_rmsnorm(enc, &self.scratch.x, self.output_norm, &self.scratch.x_norm, d, 1);
        });
        record("01_norms_res", ms, (d * 4) as u64);

        let ms = run_timed(&|enc| {
            self.encode_matvec(enc, self.output_weight, &self.scratch.x_norm, &self.scratch.logits, d, cfg.vocab_size);
        });
        record("14_lm_head", ms, self.output_weight.byte_len as u64);

        state.pos += 1;
        acc.into_iter().map(|(k, (ms, b, c))| (k, ms, b, c)).collect()
    }

    /// Per-stage GPU time for one prefill chunk. Each layer's attention or DeltaNet block runs
    /// whole, then its weight multiplies are replayed alone (they only rewrite their outputs);
    /// the difference is everything else in the block. The final norm and LM head are left out.
    pub fn profile_chunk(
        &self,
        tokens: &[u32],
        state: &mut MetalQwen35State,
    ) -> Vec<(&'static str, f64)> {
        use std::collections::BTreeMap;

        let cfg = &self.cfg;
        let d = cfg.embedding_length;
        let ffn = cfg.feed_forward_length;
        let t_len = tokens.len();
        assert!((2..=MAX_PREFILL_CHUNK).contains(&t_len), "chunk of 2..={MAX_PREFILL_CHUNK} tokens");
        let start_pos = state.pos;
        assert!(start_pos + t_len <= state.max_ctx, "Context limit exceeded");
        self.write_embeddings(tokens);

        let run = |f: &dyn Fn(&ProtocolObject<dyn MTLComputeCommandEncoder>)| -> f64 {
            let cmd = self.dev.queue.commandBuffer().unwrap();
            let enc = cmd.computeCommandEncoder().unwrap();
            f(&enc);
            enc.endEncoding();
            cmd.commit();
            cmd.waitUntilCompleted();
            (cmd.GPUEndTime() - cmd.GPUStartTime()).max(0.0) * 1000.0
        };
        let mut acc: BTreeMap<&'static str, f64> = BTreeMap::new();
        let mut add = |stage: &'static str, ms: f64| *acc.entry(stage).or_default() += ms;
        let s = &self.scratch;

        for (l, layer) in self.layers.iter().enumerate() {
            add("01_norms_res", run(&|enc| {
                self.encode_rmsnorm(enc, &s.x, layer.attn_norm, &s.x_norm, d, t_len)
            }));
            match &layer.kind {
                LayerKind::Delta(w) => {
                    let block = run(&|enc| {
                        self.encode_delta(enc, w, t_len, &state.conv_state[l], &state.ssm_state[l])
                    });
                    let proj = run(&|enc| {
                        self.encode_linear(enc, w.qkv, &s.x_norm, &s.mixed, d, cfg.qkv_dim(), t_len);
                        self.encode_linear(enc, w.z, &s.x_norm, &s.z, d, cfg.value_dim(), t_len);
                        self.encode_alpha_beta(enc, w.alpha, w.beta, d, cfg.ssm_n_v_heads, t_len);
                    });
                    let out = run(&|enc| {
                        self.encode_linear(enc, w.out, &s.y_ssm, &s.attn_out, cfg.value_dim(), d, t_len)
                    });
                    add("02_delta_proj", proj);
                    add("03_delta_recurrence", block - proj - out);
                    add("04_delta_out", out);
                }
                LayerKind::Full(w) => {
                    let (kv_k, kv_v) = (&state.kv_k[l], &state.kv_v[l]);
                    let block = run(&|enc| self.encode_full(enc, w, start_pos, t_len, kv_k, kv_v));
                    // The block leaves the RoPE'd K and its V in scratch; both are rewritten here.
                    let proj = run(&|enc| {
                        self.encode_linear(enc, w.q, &s.x_norm, &s.qg, d, cfg.q_dim() * 2, t_len);
                        self.encode_linear(enc, w.k, &s.x_norm, &s.k, d, cfg.kv_dim(), t_len);
                        self.encode_linear(enc, w.v, &s.x_norm, &s.v, d, cfg.kv_dim(), t_len);
                    });
                    let out = run(&|enc| {
                        self.encode_linear(enc, w.out, &s.attn_heads, &s.attn_out, cfg.q_dim(), d, t_len)
                    });
                    add("05_full_proj", proj);
                    add("06_full_attention", block - proj - out);
                    add("07_full_out", out);
                }
            }
            add("01_norms_res", run(&|enc| {
                self.encode_add_inplace(enc, &s.x, &s.attn_out, t_len * d);
                self.encode_rmsnorm(enc, &s.x, layer.post_norm, &s.x_norm, d, t_len);
            }));
            add("08_ffn_gate_up", run(&|enc| {
                self.encode_linear(enc, layer.ffn_gate, &s.x_norm, &s.ffn_gate, d, ffn, t_len);
                self.encode_linear(enc, layer.ffn_up, &s.x_norm, &s.ffn_up, d, ffn, t_len);
            }));
            add("09_ffn_swiglu", run(&|enc| self.encode_swiglu(enc, t_len * ffn)));
            add("10_ffn_down", run(&|enc| {
                self.encode_linear(enc, layer.ffn_down, &s.ffn_gate, &s.ffn_out, ffn, d, t_len)
            }));
            add("01_norms_res", run(&|enc| {
                self.encode_add_inplace(enc, &s.x, &s.ffn_out, t_len * d)
            }));
        }
        state.pos += t_len;
        acc.into_iter().collect()
    }

    pub fn prefill(
        &self,
        tokens: &[u32],
        state: &mut MetalQwen35State,
    ) -> (Vec<f32>, MetalTokenStats) {
        assert!(!tokens.is_empty(), "prefill requires at least 1 token");
        if tokens.len() == 1 {
            return self.forward_token(tokens[0], state, true);
        }
        let t0 = Instant::now();
        let mut total_gpu_ms = 0.0f64;
        let mut total_bytes = 0u64;
        let mut offset = 0usize;
        let d = self.cfg.embedding_length;
        while offset < tokens.len() {
            let t_len = (tokens.len() - offset).min(MAX_PREFILL_CHUNK);
            let is_last = offset + t_len == tokens.len();
            let start_pos = state.pos;
            assert!(
                start_pos + t_len <= state.max_ctx,
                "Context limit exceeded during prefill"
            );
            self.write_embeddings(&tokens[offset..offset + t_len]);
            let cmd = self.dev.queue.commandBuffer().expect("commandBuffer failed");
            let enc = cmd.computeCommandEncoder().expect("encoder failed");
            for l in 0..self.cfg.block_count {
                self.encode_layer(&enc, l, start_pos, t_len, state);
                total_bytes += self.layer_bytes(l);
            }
            if is_last {
                let last_off = (t_len - 1) * d * 4;
                self.encode_rmsnorm_offset(
                    &enc,
                    &self.scratch.x,
                    last_off,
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
                total_bytes += self.output_weight.byte_len as u64;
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
        (
            read_buf_f32(&self.scratch.logits, self.cfg.vocab_size),
            MetalTokenStats {
                wall_ms,
                gpu_ms: if total_gpu_ms > 0.0 { total_gpu_ms } else { wall_ms },
                bytes_read: total_bytes,
            },
        )
    }

    fn layer_bytes(&self, l: usize) -> u64 {
        let ffn = (self.layers[l].ffn_gate.byte_len
            + self.layers[l].ffn_up.byte_len
            + self.layers[l].ffn_down.byte_len) as u64;
        let branch = match &self.layers[l].kind {
            LayerKind::Delta(w) => w.bytes,
            LayerKind::Full(w) => w.bytes,
        };
        // `bytes` already includes the FFN weights.
        branch.max(ffn)
    }

    fn encode_layer(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        l: usize,
        start_pos: usize,
        t_len: usize,
        state: &MetalQwen35State,
    ) {
        let d = self.cfg.embedding_length;
        let layer = &self.layers[l];
        self.encode_rmsnorm(enc, &self.scratch.x, layer.attn_norm, &self.scratch.x_norm, d, t_len);
        match &layer.kind {
            LayerKind::Delta(w) => self.encode_delta(enc, w, t_len, &state.conv_state[l], &state.ssm_state[l]),
            LayerKind::Full(w) => self.encode_full(enc, w, start_pos, t_len, &state.kv_k[l], &state.kv_v[l]),
        }
        self.encode_add_inplace(enc, &self.scratch.x, &self.scratch.attn_out, t_len * d);
        self.encode_rmsnorm(enc, &self.scratch.x, layer.post_norm, &self.scratch.x_norm, d, t_len);
        let ffn = self.cfg.feed_forward_length;
        if t_len == 1
            && layer.ffn_gate.ty == layer.ffn_up.ty
            && crate::metal::device::matvec_gu_swiglu_kernel_name(layer.ffn_gate.ty).is_some()
        {
            self.encode_ffn_gate_up_swiglu(enc, layer.ffn_gate, layer.ffn_up, d, ffn);
        } else {
            self.encode_linear(enc, layer.ffn_gate, &self.scratch.x_norm, &self.scratch.ffn_gate, d, ffn, t_len);
            self.encode_linear(enc, layer.ffn_up, &self.scratch.x_norm, &self.scratch.ffn_up, d, ffn, t_len);
            self.encode_swiglu(enc, t_len * ffn);
        }
        self.encode_linear(enc, layer.ffn_down, &self.scratch.ffn_gate, &self.scratch.ffn_out, ffn, d, t_len);
        self.encode_add_inplace(enc, &self.scratch.x, &self.scratch.ffn_out, t_len * d);
    }

    fn encode_delta(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        w: &DeltaW,
        t_len: usize,
        conv_state: &MtlBuf,
        ssm_state: &MtlBuf,
    ) {
        let cfg = &self.cfg;
        let d = cfg.embedding_length;
        let qkv_dim = cfg.qkv_dim();
        let value_dim = cfg.value_dim();
        self.encode_linear(enc, w.qkv, &self.scratch.x_norm, &self.scratch.mixed, d, qkv_dim, t_len);
        self.encode_linear(enc, w.z, &self.scratch.x_norm, &self.scratch.z, d, value_dim, t_len);
        self.encode_alpha_beta(enc, w.alpha, w.beta, d, cfg.ssm_n_v_heads, t_len);
        let inputs = [&self.scratch.mixed, &self.scratch.alpha, &self.scratch.beta];
        self.encode_recurrence(enc, w, t_len, inputs, conv_state, ssm_state);
        let gp = GatedRmsParams {
            n_heads: cfg.ssm_n_v_heads as u32,
            head_dim: cfg.ssm_state_size as u32,
            t_len: t_len as u32,
            eps: cfg.rms_norm_eps,
        };
        enc.setComputePipelineState(self.dev.pipeline("qwen35_gated_rmsnorm_f32"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.y_ssm), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.z), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&*self.f32_arena), w.ssm_norm.offset, 2);
            set_bytes(enc, &gp, 3);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: cfg.ssm_n_v_heads,
                height: t_len,
                depth: 1,
            },
            size1d(128),
        );

        self.encode_linear(
            enc,
            w.out,
            &self.scratch.y_ssm,
            &self.scratch.attn_out,
            value_dim,
            d,
            t_len,
        );
    }

    /// The part of a DeltaNet layer that reads and writes recurrent state. It touches no large
    /// weights, so replaying it is cheap.
    fn encode_recurrence(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        w: &DeltaW,
        t_len: usize,
        [mixed, alpha, beta]: [&MtlBuf; 3],
        conv_state: &MtlBuf,
        ssm_state: &MtlBuf,
    ) {
        let cfg = &self.cfg;
        let qkv_dim = cfg.qkv_dim();
        let key_dim = cfg.key_dim();
        let value_dim = cfg.value_dim();

        let cp = ConvParams {
            channels: qkv_dim as u32,
            kernel: cfg.ssm_conv_kernel as u32,
            t_len: t_len as u32,
            _pad: 0,
        };
        enc.setComputePipelineState(self.dev.pipeline("qwen35_conv1d_silu_f32"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&**mixed), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&*self.f32_arena), w.conv.offset, 1);
            enc.setBuffer_offset_atIndex(Some(&**conv_state), 0, 2);
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.conv_out), 0, 3);
            set_bytes(enc, &cp, 4);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(qkv_dim.div_ceil(256)), size1d(256));

        let sp = SplitQkvParams {
            t_len: t_len as u32,
            qkv_dim: qkv_dim as u32,
            key_dim: key_dim as u32,
            value_dim: value_dim as u32,
        };
        enc.setComputePipelineState(self.dev.pipeline("qwen35_split_qkv_f32"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.conv_out), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.q_ssm), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.k_ssm), 0, 2);
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.v_ssm), 0, 3);
            set_bytes(enc, &sp, 4);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            size1d((t_len * qkv_dim).div_ceil(256)),
            size1d(256),
        );

        let lp = L2Params {
            n_heads: cfg.ssm_n_k_heads as u32,
            head_dim: cfg.ssm_state_size as u32,
            t_len: t_len as u32,
            eps: cfg.rms_norm_eps,
        };
        enc.setComputePipelineState(self.dev.pipeline("qwen35_l2_norm_f32"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.q_ssm), 0, 0);
            set_bytes(enc, &lp, 1);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: cfg.ssm_n_k_heads,
                height: t_len,
                depth: 1,
            },
            size1d(128),
        );
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.k_ssm), 0, 0);
            set_bytes(enc, &lp, 1);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: cfg.ssm_n_k_heads,
                height: t_len,
                depth: 1,
            },
            size1d(128),
        );

        let dp = DeltaParams {
            n_v_heads: cfg.ssm_n_v_heads as u32,
            n_k_heads: cfg.ssm_n_k_heads as u32,
            d_state: cfg.ssm_state_size as u32,
            t_len: t_len as u32,
        };
        enc.setComputePipelineState(self.dev.pipeline("qwen35_deltanet_f32"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.q_ssm), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.k_ssm), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.v_ssm), 0, 2);
            enc.setBuffer_offset_atIndex(Some(&**alpha), 0, 3);
            enc.setBuffer_offset_atIndex(Some(&**beta), 0, 4);
            enc.setBuffer_offset_atIndex(Some(&*self.f32_arena), w.dt_bias.offset, 5);
            enc.setBuffer_offset_atIndex(Some(&*self.f32_arena), w.ssm_a.offset, 6);
            enc.setBuffer_offset_atIndex(Some(&**ssm_state), 0, 7);
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.y_ssm), 0, 8);
            set_bytes(enc, &dp, 9);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: cfg.ssm_n_v_heads,
                height: cfg.ssm_state_size.div_ceil(16),
                depth: 1,
            },
            size1d(128),
        );
    }

    fn encode_full(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        w: &FullW,
        start_pos: usize,
        t_len: usize,
        kv_k: &MtlBuf,
        kv_v: &MtlBuf,
    ) {
        let cfg = &self.cfg;
        let d = cfg.embedding_length;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        self.encode_linear(enc, w.q, &self.scratch.x_norm, &self.scratch.qg, d, q_dim * 2, t_len);
        self.encode_linear(enc, w.k, &self.scratch.x_norm, &self.scratch.k, d, kv_dim, t_len);
        self.encode_linear(enc, w.v, &self.scratch.x_norm, &self.scratch.v, d, kv_dim, t_len);

        let sp = SplitQgParams {
            t_len: t_len as u32,
            n_heads: cfg.head_count as u32,
            head_dim: cfg.head_dim as u32,
            _pad: 0,
        };
        enc.setComputePipelineState(self.dev.pipeline("qwen35_split_q_gate_f32"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.qg), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.q), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.gate), 0, 2);
            set_bytes(enc, &sp, 3);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(size1d((t_len * q_dim).div_ceil(256)), size1d(256));

        self.encode_head_rmsnorm(enc, &self.scratch.q, w.q_norm, cfg.head_count, cfg.head_dim, t_len);
        self.encode_head_rmsnorm(enc, &self.scratch.k, w.k_norm, cfg.head_count_kv, cfg.head_dim, t_len);
        self.encode_rope(enc, &self.scratch.q, cfg.head_count, start_pos, t_len);
        self.encode_rope(enc, &self.scratch.k, cfg.head_count_kv, start_pos, t_len);

        let kp = KvAppendParams {
            kv_dim: kv_dim as u32,
            start_pos: start_pos as u32,
            t_len: t_len as u32,
            _pad: 0,
        };
        enc.setComputePipelineState(self.dev.pipeline("kv_append_f16"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.k), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.v), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&**kv_k), 0, 2);
            enc.setBuffer_offset_atIndex(Some(&**kv_v), 0, 3);
            set_bytes(enc, &kp, 4);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: kv_dim.div_ceil(256),
                height: t_len,
                depth: 1,
            },
            size1d(256),
        );

        self.encode_attention(enc, start_pos, t_len, kv_k, kv_v);

        let gp = SigmoidParams {
            n: (t_len * q_dim) as u32,
            _pad: 0,
        };
        enc.setComputePipelineState(self.dev.pipeline("qwen35_mul_sigmoid_gate_f32"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.attn_heads), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.gate), 0, 1);
            set_bytes(enc, &gp, 2);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(size1d((t_len * q_dim).div_ceil(256)), size1d(256));

        self.encode_linear(
            enc,
            w.out,
            &self.scratch.attn_heads,
            &self.scratch.attn_out,
            q_dim,
            cfg.embedding_length,
            t_len,
        );
    }

    /// Full attention of `scratch.q` against positions `[0, start_pos + t_len)`.
    fn encode_attention(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        start_pos: usize,
        t_len: usize,
        kv_k: &MtlBuf,
        kv_v: &MtlBuf,
    ) {
        let cfg = &self.cfg;
        if t_len == 1 {
            let buffers = DecodeBuffers {
                q: &self.scratch.q,
                kv_k,
                kv_v,
                partial: &self.scratch.fa_partial,
                out: &self.scratch.attn_heads,
            };
            let heads = Heads {
                n_heads: cfg.head_count,
                n_kv_heads: cfg.head_count_kv,
                head_dim: cfg.head_dim,
            };
            encode_gqa_decode(&self.dev, enc, &buffers, heads, 0, start_pos + 1);
            return;
        }
        if tiled_supports(cfg.head_dim) {
            let heads = Heads {
                n_heads: cfg.head_count,
                n_kv_heads: cfg.head_count_kv,
                head_dim: cfg.head_dim,
            };
            let buffers: [&ProtocolObject<dyn MTLBuffer>; 4] =
                [&self.scratch.q, kv_k, kv_v, &self.scratch.attn_heads];
            encode_gqa_chunk(&self.dev, enc, buffers, heads, start_pos, t_len, 0, 0);
            return;
        }
        let ap = LlamaAttnParams {
            n_heads: cfg.head_count as u32,
            n_kv_heads: cfg.head_count_kv as u32,
            head_dim: cfg.head_dim as u32,
            start_pos: start_pos as u32,
            t_len: t_len as u32,
            sliding_window: 0,
            scale: 1.0 / (cfg.head_dim as f32).sqrt(),
            _pad: 0,
        };
        enc.setComputePipelineState(self.dev.pipeline("llama_gqa_attention_f32"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.q), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&**kv_k), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&**kv_v), 0, 2);
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.attn_heads), 0, 3);
            set_bytes(enc, &ap, 4);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize { width: cfg.head_count, height: t_len, depth: 1 },
            size1d(128),
        );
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
        enc.setComputePipelineState(self.dev.matvec_pipeline(w.ty));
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

    fn encode_alpha_beta(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        w_alpha: WeightRef,
        w_beta: WeightRef,
        n_in: usize,
        n_out: usize,
        t_len: usize,
    ) {
        if t_len == 1 && w_alpha.ty == GgmlType::Q8_0 && w_beta.ty == GgmlType::Q8_0 {
            let row_bytes = quant::row_byte_len(GgmlType::Q8_0, n_in);
            let p = MatvecParams {
                n_in: n_in as u32,
                n_out: n_out as u32,
                row_bytes: row_bytes as u32,
                _pad: 0,
            };
            enc.setComputePipelineState(self.dev.pipeline("qwen35_alpha_beta_q8_0"));
            unsafe {
                enc.setBuffer_offset_atIndex(Some(&*self.weights.buffers[w_alpha.buf_idx]), w_alpha.offset, 0);
                enc.setBuffer_offset_atIndex(Some(&*self.weights.buffers[w_beta.buf_idx]), w_beta.offset, 1);
                enc.setBuffer_offset_atIndex(Some(&*self.scratch.x_norm), 0, 2);
                enc.setBuffer_offset_atIndex(Some(&*self.scratch.alpha), 0, 3);
                enc.setBuffer_offset_atIndex(Some(&*self.scratch.beta), 0, 4);
                set_bytes(enc, &p, 5);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(size1d((2 * n_out).div_ceil(4)), size1d(128));
        } else {
            self.encode_linear(enc, w_alpha, &self.scratch.x_norm, &self.scratch.alpha, n_in, n_out, t_len);
            self.encode_linear(enc, w_beta, &self.scratch.x_norm, &self.scratch.beta, n_in, n_out, t_len);
        }
    }

    fn encode_ffn_gate_up_swiglu(
        &self,
        enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        w_gate: WeightRef,
        w_up: WeightRef,
        n_in: usize,
        n_out: usize,
    ) {
        let name = crate::metal::device::matvec_gu_swiglu_kernel_name(w_gate.ty)
            .expect("missing fused gate_up_swiglu kernel");
        let row_bytes = quant::row_byte_len(w_gate.ty, n_in);
        let p = MatvecParams {
            n_in: n_in as u32,
            n_out: n_out as u32,
            row_bytes: row_bytes as u32,
            _pad: 0,
        };
        enc.setComputePipelineState(self.dev.pipeline(name));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*self.weights.buffers[w_gate.buf_idx]), w_gate.offset, 0);
            enc.setBuffer_offset_atIndex(Some(&*self.weights.buffers[w_up.buf_idx]), w_up.offset, 1);
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.x_norm), 0, 2);
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.ffn_gate), 0, 3);
            enc.setBuffer_offset_atIndex(Some(&*self.grids_buf), 0, 4);
            set_bytes(enc, &p, 5);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(n_out.div_ceil(8)), size1d(128));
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
        // Speculative verification feeds a few tokens at a time. `gemm_*` costs the same from 1
        // to 16 tokens, so small batches use the 8-token tile; two tokens of `IQ2_XXS` are
        // cheaper still as two multi-vector passes.
        let (pipeline, grid) = if w.ty == GgmlType::IQ2XXS && t_len <= 2 {
            let grid = MTLSize { width: n_out.div_ceil(16), height: t_len.div_ceil(2), depth: 1 };
            (self.dev.pipeline("multivec2_iq2_xxs"), grid)
        } else if t_len <= GEMM_T8_TILE_TOKENS {
            (self.dev.gemm_t8_pipeline(w.ty), gemm_t8_grid(n_out, t_len))
        } else {
            (self.dev.gemm_pipeline(w.ty), gemm_grid(n_out, t_len))
        };
        enc.setComputePipelineState(pipeline);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*self.weights.buffers[w.buf_idx]), w.offset, 0);
            enc.setBuffer_offset_atIndex(Some(&**x), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&**y), 0, 2);
            enc.setBuffer_offset_atIndex(Some(&*self.grids_buf), 0, 3);
            set_bytes(enc, &p, 4);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(grid, size1d(GEMM_TG_THREADS));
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
        let p = RopeParams {
            n_heads: n_heads as u32,
            head_dim: self.cfg.head_dim as u32,
            rope_dim: self.cfg.rope_dim as u32,
            start_pos: start_pos as u32,
            t_len: t_len as u32,
            is_neox: 1,
            has_freq_factors: 0,
            freq_base: self.cfg.rope_freq_base,
            yarn_enabled: 0,
            n_ctx_orig: 0,
            freq_scale: 1.0,
            ext_factor: 0.0,
            attn_factor: 1.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            corr_dim0: 0.0,
            corr_dim1: 0.0,
            attn_temp_scale: 0.0,
            attn_temp_floor: 0,
            apply_attn_temp: 0,
        };
        enc.setComputePipelineState(self.dev.pipeline("rope_f32"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&**x), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&*self.f32_arena), 0, 1);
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

    fn encode_swiglu(&self, enc: &ProtocolObject<dyn MTLComputeCommandEncoder>, total_n: usize) {
        let p = SwiGluParams {
            total_n: total_n as u32,
            _pad: 0,
        };
        enc.setComputePipelineState(self.dev.pipeline("swiglu_f32"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.ffn_gate), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.ffn_up), 0, 1);
            enc.setBuffer_offset_atIndex(Some(&*self.scratch.ffn_gate), 0, 2);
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
        let p = VecParams { n: n as u32, scalar: 0.0 };
        enc.setComputePipelineState(self.dev.pipeline("add_inplace_f32"));
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&**dst), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&**delta), 0, 1);
            set_bytes(enc, &p, 2);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(size1d(n.div_ceil(256)), size1d(256));
    }
}

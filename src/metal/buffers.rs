//! Metal GPU buffer management:
//! - Zero-copy `mmap` weight buffers (`newBufferWithBytesNoCopy`, 16 KB page-aligned)
//! - Constant-buffer `IqGrids` lookup tables (~32 KB)
//! - Packed `F32Arena` for small F32/BF16 tensors (norms, convs, routers, loop controllers)
//! - Single-allocation `MetalScratch` activation arena
//! - Per-visit `MetalState` (40 local 1,024-slot rings + 8 global `max_ctx` KV caches + 4 short convs)

use std::ffi::c_void;
use std::io;
use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLDevice, MTLResourceOptions};

use crate::config::Inkling2Config;
use crate::gguf::{GgmlType, GgufFile};
use crate::mmap::MmapFile;
use crate::model::kv_cache::DEFAULT_MAX_CTX;
use crate::quant;
use crate::quant::grids::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS,
    KVALUES_FP4, KVALUES_IQ4NL,
};

const PAGE_SIZE: usize = 16384; // Apple Silicon VM page size (16 KB)

/// Maximum tokens processed per batched prefill chunk (~24 MB scratch).
pub const MAX_PREFILL_CHUNK: usize = 64;

pub type MtlBuf = Retained<ProtocolObject<dyn MTLBuffer>>;

/// Exact layout match for `struct IqGrids` in `kernels/dequant.metal`.
#[repr(C)]
pub struct IqGrids {
    pub iq2xxs_grid: [u64; 256],
    pub iq2xs_grid: [u64; 512],
    pub iq2s_grid: [u64; 1024],
    pub iq1s_grid: [u64; 2048],
    pub iq3xxs_grid: [u32; 256],
    pub ksigns_iq2xs: [u8; 128],
    pub kvalues_iq4nl: [i8; 16],
    pub kvalues_fp4: [i8; 16],
    pub iq3s_grid: [u32; 512],
}

impl IqGrids {
    pub fn to_metal_buffer(device: &ProtocolObject<dyn MTLDevice>) -> io::Result<MtlBuf> {
        let grids = IqGrids {
            iq2xxs_grid: IQ2XXS_GRID,
            iq2xs_grid: IQ2XS_GRID,
            iq2s_grid: IQ2S_GRID,
            iq1s_grid: IQ1S_GRID,
            iq3xxs_grid: IQ3XXS_GRID,
            ksigns_iq2xs: KSIGNS_IQ2XS,
            kvalues_iq4nl: KVALUES_IQ4NL,
            kvalues_fp4: KVALUES_FP4,
            iq3s_grid: IQ3S_GRID,
        };
        let len = std::mem::size_of::<IqGrids>();
        let buf = alloc_shared(device, len)?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&grids as *const IqGrids) as *const u8,
                buf.contents().as_ptr() as *mut u8,
                len,
            );
        }
        Ok(buf)
    }
}

pub fn alloc_shared(device: &ProtocolObject<dyn MTLDevice>, len: usize) -> io::Result<MtlBuf> {
    let aligned = len.max(16);
    device
        .newBufferWithLength_options(aligned, MTLResourceOptions::StorageModeShared)
        .ok_or_else(|| io::Error::other(format!("Failed to allocate {aligned}-byte Metal buffer")))
}

/// Zero-copy view of the memory-mapped GGUF file on the GPU.
///
/// If the entire GGUF file fits within `device.maxBufferLength()` (true on 16 GB M2 Air for our
/// 7.23 GiB model), we create ONE zero-copy `MTLBuffer` over the whole `mmap`. Otherwise we fall
/// back to 16 KB-aligned per-tensor NoCopy wrappers so every tensor is still zero-copy.
pub struct ZeroCopyWeights {
    pub buffers: Vec<MtlBuf>,
    single_buffer: bool,
}

/// Reference to a quantized weight tensor inside `ZeroCopyWeights`.
#[derive(Debug, Clone, Copy)]
pub struct WeightRef {
    pub buf_idx: usize,
    pub offset: usize,
    pub ty: GgmlType,
    pub byte_len: usize,
}

impl ZeroCopyWeights {
    pub fn new(device: &ProtocolObject<dyn MTLDevice>, mmap: &MmapFile) -> io::Result<Self> {
        let ptr = mmap.as_ptr() as usize;
        assert_eq!(
            ptr % PAGE_SIZE,
            0,
            "mmap base pointer 0x{ptr:x} is not 16 KB page-aligned"
        );
        let aligned_len = (mmap.len() + PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
        let max_len = device.maxBufferLength();

        if aligned_len <= max_len {
            let nn = NonNull::new(mmap.as_ptr() as *mut c_void)
                .ok_or_else(|| io::Error::other("null mmap pointer"))?;
            let buf = unsafe {
                device.newBufferWithBytesNoCopy_length_options_deallocator(
                    nn,
                    aligned_len,
                    MTLResourceOptions::StorageModeShared,
                    None,
                )
            }
            .ok_or_else(|| {
                io::Error::other(format!(
                    "newBufferWithBytesNoCopy failed for {aligned_len} bytes"
                ))
            })?;
            Ok(Self {
                buffers: vec![buf],
                single_buffer: true,
            })
        } else {
            Ok(Self {
                buffers: Vec::new(),
                single_buffer: false,
            })
        }
    }

    /// Binds a named GGUF tensor to a `WeightRef` without copying any weight bytes.
    pub fn bind_tensor(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        gguf: &GgufFile,
        mmap: &MmapFile,
        name: &str,
    ) -> io::Result<WeightRef> {
        let (file_off, info) = mmap.tensor_offset(gguf, name)?;
        let byte_len = info.byte_size as usize;

        if self.single_buffer {
            return Ok(WeightRef {
                buf_idx: 0,
                offset: file_off,
                ty: info.ggml_type,
                byte_len,
            });
        }

        // Fallback for devices with smaller maxBufferLength: align window down to 16 KB.
        let aligned_start = file_off & !(PAGE_SIZE - 1);
        let inner_off = file_off - aligned_start;
        let aligned_len = ((inner_off + byte_len) + PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
        let ptr = unsafe { mmap.as_ptr().add(aligned_start) } as *mut c_void;
        let nn = NonNull::new(ptr).ok_or_else(|| io::Error::other("null slice pointer"))?;
        let buf = unsafe {
            device.newBufferWithBytesNoCopy_length_options_deallocator(
                nn,
                aligned_len,
                MTLResourceOptions::StorageModeShared,
                None,
            )
        }
        .ok_or_else(|| {
            io::Error::other(format!(
                "newBufferWithBytesNoCopy failed for tensor '{name}' ({aligned_len} bytes)"
            ))
        })?;
        let buf_idx = self.buffers.len();
        self.buffers.push(buf);
        Ok(WeightRef {
            buf_idx,
            offset: inner_off,
            ty: info.ggml_type,
            byte_len,
        })
    }
}

/// Byte offset + length into a packed `StorageModeShared` F32 buffer.
#[derive(Debug, Clone, Copy)]
pub struct F32Slice {
    pub offset: usize,
    pub len_elems: usize,
}

impl F32Slice {
    pub fn byte_len(&self) -> usize {
        self.len_elems * 4
    }
}

/// Builder that packs all small F32 tensors (norms, convs, routers, loop controllers, clip scales)
/// into a single 256-byte-aligned `StorageModeShared` Metal buffer.
pub struct F32ArenaBuilder {
    data: Vec<f32>,
}

impl F32ArenaBuilder {
    pub fn new() -> Self {
        Self {
            data: Vec::with_capacity(40_000_000),
        }
    }

    pub fn push_f32(&mut self, values: &[f32]) -> F32Slice {
        // Align to 64 floats (256 bytes) for clean Metal buffer offsets.
        let rem = self.data.len() % 64;
        if rem != 0 {
            self.data.resize(self.data.len() + (64 - rem), 0.0);
        }
        let offset = self.data.len() * 4;
        self.data.extend_from_slice(values);
        F32Slice {
            offset,
            len_elems: values.len(),
        }
    }

    pub fn push_gguf_tensor(
        &mut self,
        gguf: &GgufFile,
        mmap: &MmapFile,
        name: &str,
    ) -> io::Result<F32Slice> {
        let (bytes, info) = mmap.tensor_by_name(gguf, name)?;
        let n = info.num_elements() as usize;
        let mut vals = vec![0.0f32; n];
        quant::dequantize_row(info.ggml_type, bytes, &mut vals);
        Ok(self.push_f32(&vals))
    }

    pub fn push_opt_gguf_tensor(
        &mut self,
        gguf: &GgufFile,
        mmap: &MmapFile,
        name: &str,
    ) -> io::Result<Option<F32Slice>> {
        if gguf.tensor(name).is_none() {
            return Ok(None);
        }
        Ok(Some(self.push_gguf_tensor(gguf, mmap, name)?))
    }

    pub fn build(self, device: &ProtocolObject<dyn MTLDevice>) -> io::Result<MtlBuf> {
        let byte_len = self.data.len() * 4;
        let buf = alloc_shared(device, byte_len)?;
        if byte_len > 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.data.as_ptr() as *const u8,
                    buf.contents().as_ptr() as *mut u8,
                    byte_len,
                );
            }
        }
        Ok(buf)
    }
}

/// Byte offset + length into a packed `StorageModeShared` F16 buffer (for routers & loop controllers).
#[derive(Debug, Clone, Copy)]
pub struct F16Slice {
    pub offset: usize,
    pub len_elems: usize,
}

impl F16Slice {
    pub fn byte_len(&self) -> usize {
        self.len_elems * 2
    }
}

/// Builder that packs BF16/F16/F32 weight matrices (routers, loop controllers) as IEEE F16
/// into a single 256-byte-aligned `StorageModeShared` Metal buffer (cutting bandwidth in half).
pub struct F16ArenaBuilder {
    data: Vec<u16>,
}

impl F16ArenaBuilder {
    pub fn new() -> Self {
        Self { data: Vec::with_capacity(40_000_000) }
    }

    pub fn push_gguf_tensor(
        &mut self,
        gguf: &GgufFile,
        mmap: &MmapFile,
        name: &str,
    ) -> io::Result<F16Slice> {
        let (bytes, info) = mmap.tensor_by_name(gguf, name)?;
        let n = info.num_elements() as usize;
        let mut vals = vec![0.0f32; n];
        quant::dequantize_row(info.ggml_type, bytes, &mut vals);
        // Align to 128 halfs (256 bytes).
        let rem = self.data.len() % 128;
        if rem != 0 {
            self.data.resize(self.data.len() + (128 - rem), 0);
        }
        let offset = self.data.len() * 2;
        self.data.extend(vals.into_iter().map(quant::fp4::f32_to_f16));
        Ok(F16Slice { offset, len_elems: n })
    }

    pub fn build(self, device: &ProtocolObject<dyn MTLDevice>) -> io::Result<MtlBuf> {
        let byte_len = self.data.len() * 2;
        let buf = alloc_shared(device, byte_len)?;
        if byte_len > 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.data.as_ptr() as *const u8,
                    buf.contents().as_ptr() as *mut u8,
                    byte_len,
                );
            }
        }
        Ok(buf)
    }
}

/// Reusable GPU scratch buffers allocated once for the single-token decode forward pass.
pub struct MetalScratch {
    pub embd_raw: MtlBuf,
    /// Depth residual bank: up to 6 vectors of `d_model` floats (`[blocks..., partial]`).
    pub bank: MtlBuf,
    /// Snapshot of `[blocks[0]=embd, partial=l_out_5]` saved after layer 5.
    pub prelude_bank: MtlBuf,
    /// `[l_out_11_prev, l_out_17_prev]` for cross-pass `loop_msg_query`.
    pub prev_pass_blocks: MtlBuf,
    /// Temporary snapshot of `l_out_11` during the current loop pass.
    pub cur_pass_block0: MtlBuf,

    pub h_q: MtlBuf,
    pub h_k: MtlBuf,
    pub h_v: MtlBuf,
    pub x_q: MtlBuf,
    pub x_k: MtlBuf,
    pub x_v: MtlBuf,
    pub msg_buf: MtlBuf,
    pub loop_z: MtlBuf,

    pub q: MtlBuf,
    pub k_raw: MtlBuf,
    pub v_raw: MtlBuf,
    pub k: MtlBuf,
    pub v: MtlBuf,
    pub r: MtlBuf,
    pub gate: MtlBuf,
    pub sink: MtlBuf,
    pub dyn_k: MtlBuf,
    pub dyn_v: MtlBuf,
    /// Per-split results of the decode attention block pass.
    pub fa_partial: MtlBuf,
    pub attn_out_heads: MtlBuf,
    pub attn_proj: MtlBuf,
    pub attn_conv_out: MtlBuf,

    pub h_ffn: MtlBuf,
    pub x_ffn: MtlBuf,
    pub router_logits: MtlBuf,  // f32 * n_experts
    pub expert_ids: MtlBuf,     // u32 * top_k
    pub expert_weights: MtlBuf, // f32 * top_k
    pub moe_hidden: MtlBuf,     // f32 * (top_k * ffn_dim)
    pub moe_partials: MtlBuf,   // f32 * (top_k * d_model)
    pub moe_out: MtlBuf,        // f32 * d_model
    pub ffn_conv_out: MtlBuf,   // f32 * d_model

    pub h_final: MtlBuf,
    pub x_final: MtlBuf,
    pub logits: MtlBuf,
    /// Dummy 16-byte buffer bound when an optional tensor (like `gate_up_scale`) is absent.
    pub dummy_f32: MtlBuf,
}

impl MetalScratch {
    pub fn new(device: &ProtocolObject<dyn MTLDevice>, cfg: &Inkling2Config) -> io::Result<Self> {
        let d = cfg.embedding_length;
        let n_heads = cfg.head_count[0];
        let n_kv = cfg.head_count_kv[0];
        let head_dim = cfg.head_dim;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv * head_dim;
        let rel_dim = n_heads * cfg.relative_length;
        let top_k = cfg.expert_used_count;
        let ffn_dim = cfg.expert_ffn_length;
        let dyn_len = n_kv * cfg.shortconv_l_cache;

        let f32_buf = |n: usize| alloc_shared(device, n * 4);

        Ok(Self {
            embd_raw: f32_buf(d)?,
            bank: f32_buf(6 * d)?,
            prelude_bank: f32_buf(2 * d)?,
            prev_pass_blocks: f32_buf(2 * d)?,
            cur_pass_block0: f32_buf(d)?,

            h_q: f32_buf(d)?,
            h_k: f32_buf(d)?,
            h_v: f32_buf(d)?,
            x_q: f32_buf(d)?,
            x_k: f32_buf(d)?,
            x_v: f32_buf(d)?,
            msg_buf: f32_buf(d)?,
            loop_z: f32_buf(cfg.loop_gate_rank)?,

            q: f32_buf(q_dim)?,
            k_raw: f32_buf(kv_dim)?,
            v_raw: f32_buf(kv_dim)?,
            k: f32_buf(kv_dim)?,
            v: f32_buf(kv_dim)?,
            r: f32_buf(rel_dim)?,
            gate: f32_buf(q_dim)?,
            sink: f32_buf(n_heads)?,
            dyn_k: f32_buf(dyn_len)?,
            dyn_v: f32_buf(dyn_len)?,
            fa_partial: alloc_shared(device, crate::metal::attention::partial_bytes(n_heads, cfg.head_dim, 1))?,
            attn_out_heads: f32_buf(q_dim)?,
            attn_proj: f32_buf(d)?,
            attn_conv_out: f32_buf(d)?,

            h_ffn: f32_buf(d)?,
            x_ffn: f32_buf(d)?,
            router_logits: f32_buf(cfg.expert_count)?,
            expert_ids: alloc_shared(device, top_k * 4)?,
            expert_weights: f32_buf(top_k)?,
            moe_hidden: f32_buf(top_k * ffn_dim)?,
            moe_partials: f32_buf(top_k * d)?,
            moe_out: f32_buf(d)?,
            ffn_conv_out: f32_buf(d)?,

            h_final: f32_buf(d)?,
            x_final: f32_buf(d)?,
            logits: f32_buf(cfg.vocab_size_unpadded)?,
            dummy_f32: f32_buf(4)?,
        })
    }

    /// Reads `len` floats from a `StorageModeShared` buffer back to host memory.
    pub fn read_f32(buf: &ProtocolObject<dyn MTLBuffer>, len: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; len];
        unsafe {
            std::ptr::copy_nonoverlapping(
                buf.contents().as_ptr() as *const f32,
                out.as_mut_ptr(),
                len,
            );
        }
        out
    }

    /// Reads `len` floats at float offset `start_elem` from a `StorageModeShared` buffer.
    pub fn read_f32_offset(
        buf: &ProtocolObject<dyn MTLBuffer>,
        start_elem: usize,
        len: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; len];
        unsafe {
            let src = (buf.contents().as_ptr() as *const f32).add(start_elem);
            std::ptr::copy_nonoverlapping(src, out.as_mut_ptr(), len);
        }
        out
    }
}

/// Reusable GPU scratch buffers for batched/chunked prefill (up to `MAX_PREFILL_CHUNK` tokens).
pub struct MetalPrefillScratch {
    pub token_ids: MtlBuf,       // u32 * T
    pub embd_raw: MtlBuf,        // f32 * (T * d_model)
    pub bank: MtlBuf,            // f32 * (6 * T * d_model)
    pub prelude_bank: MtlBuf,    // f32 * (2 * T * d_model)
    pub prev_pass_blocks: MtlBuf,// f32 * (2 * T * d_model)
    pub cur_pass_block0: MtlBuf, // f32 * (T * d_model)

    pub h_q: MtlBuf,
    pub h_k: MtlBuf,
    pub h_v: MtlBuf,
    pub x_q: MtlBuf,
    pub x_k: MtlBuf,
    pub x_v: MtlBuf,
    pub msg_buf: MtlBuf,
    pub loop_z: MtlBuf,

    pub q: MtlBuf,
    pub k_raw: MtlBuf,
    pub v_raw: MtlBuf,
    pub k: MtlBuf,
    pub v: MtlBuf,
    pub r: MtlBuf,
    pub gate: MtlBuf,
    pub sink: MtlBuf,
    pub dyn_k: MtlBuf,
    pub dyn_v: MtlBuf,
    /// Per-split results of the attention block pass.
    pub fa_partial: MtlBuf,
    pub attn_out_heads: MtlBuf,
    pub attn_proj: MtlBuf,
    pub attn_conv_out: MtlBuf,

    pub h_ffn: MtlBuf,
    pub x_ffn: MtlBuf,
    pub router_logits: MtlBuf,   // f32 * (T * n_experts)
    pub expert_ids: MtlBuf,      // u32 * (T * top_k)
    pub expert_weights: MtlBuf,  // f32 * (T * top_k)
    pub exp_counts: MtlBuf,      // u32 * n_experts
    pub exp_offsets: MtlBuf,     // u32 * n_experts
    pub exp_assignments: MtlBuf, // u32 * (T * top_k)
    pub moe_hidden: MtlBuf,      // f32 * (T * top_k * ffn_dim)
    pub moe_partials: MtlBuf,    // f32 * (T * top_k * d_model)
    pub moe_out: MtlBuf,         // f32 * (T * d_model)
    pub ffn_conv_out: MtlBuf,    // f32 * (T * d_model)

    pub h_final: MtlBuf,         // f32 * (T * d_model)
}

impl MetalPrefillScratch {
    pub fn new(device: &ProtocolObject<dyn MTLDevice>, cfg: &Inkling2Config) -> io::Result<Self> {
        let t = MAX_PREFILL_CHUNK;
        let d = cfg.embedding_length;
        let n_heads = cfg.head_count[0];
        let n_kv = cfg.head_count_kv[0];
        let head_dim = cfg.head_dim;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv * head_dim;
        let rel_dim = n_heads * cfg.relative_length;
        let top_k = cfg.expert_used_count;
        let ffn_dim = cfg.expert_ffn_length;
        let dyn_len = n_kv * cfg.shortconv_l_cache;

        let f32_buf = |n: usize| alloc_shared(device, n * 4);
        let u32_buf = |n: usize| alloc_shared(device, n * 4);

        Ok(Self {
            token_ids: u32_buf(t)?,
            embd_raw: f32_buf(t * d)?,
            bank: f32_buf(6 * t * d)?,
            prelude_bank: f32_buf(2 * t * d)?,
            prev_pass_blocks: f32_buf(2 * t * d)?,
            cur_pass_block0: f32_buf(t * d)?,

            h_q: f32_buf(t * d)?,
            h_k: f32_buf(t * d)?,
            h_v: f32_buf(t * d)?,
            x_q: f32_buf(t * d)?,
            x_k: f32_buf(t * d)?,
            x_v: f32_buf(t * d)?,
            msg_buf: f32_buf(t * d)?,
            loop_z: f32_buf(t * cfg.loop_gate_rank)?,

            q: f32_buf(t * q_dim)?,
            k_raw: f32_buf(t * kv_dim)?,
            v_raw: f32_buf(t * kv_dim)?,
            k: f32_buf(t * kv_dim)?,
            v: f32_buf(t * kv_dim)?,
            r: f32_buf(t * rel_dim)?,
            gate: f32_buf(t * q_dim)?,
            sink: f32_buf(t * n_heads)?,
            dyn_k: f32_buf(t * dyn_len)?,
            dyn_v: f32_buf(t * dyn_len)?,
            fa_partial: alloc_shared(device, crate::metal::attention::partial_bytes(n_heads, cfg.head_dim, t))?,
            attn_out_heads: f32_buf(t * q_dim)?,
            attn_proj: f32_buf(t * d)?,
            attn_conv_out: f32_buf(t * d)?,

            h_ffn: f32_buf(t * d)?,
            x_ffn: f32_buf(t * d)?,
            router_logits: f32_buf(t * cfg.expert_count)?,
            expert_ids: u32_buf(t * top_k)?,
            expert_weights: f32_buf(t * top_k)?,
            exp_counts: u32_buf(cfg.expert_count)?,
            exp_offsets: u32_buf(cfg.expert_count)?,
            exp_assignments: u32_buf(t * top_k)?,
            moe_hidden: f32_buf(t * top_k * ffn_dim)?,
            moe_partials: f32_buf(t * top_k * d)?,
            moe_out: f32_buf(t * d)?,
            ffn_conv_out: f32_buf(t * d)?,

            h_final: f32_buf(t * d)?,
        })
    }
}

/// Per-visit GPU KV cache + 4 short-conv history buffers (one per logical visit 0..48).
pub struct MetalVisitState {
    pub is_local: bool,
    pub cap: usize,
    pub kv_dim: usize,
    pub kv_k: MtlBuf,       // half (F16) * (cap * kv_dim)
    pub kv_v: MtlBuf,       // half (F16) * (cap * kv_dim)
    pub kv_abs_pos: MtlBuf, // u32 * cap
    pub k_sconv_hist: MtlBuf,
    pub v_sconv_hist: MtlBuf,
    pub attn_post_hist: MtlBuf,
    pub ffn_post_hist: MtlBuf,
    sconv_kv_bytes: usize,
    sconv_d_bytes: usize,
}

impl MetalVisitState {
    pub fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        cfg: &Inkling2Config,
        is_local: bool,
        max_ctx: usize,
    ) -> io::Result<Self> {
        // Extra MAX_PREFILL_CHUNK slots prevent a chunk append from overwriting
        // entries still inside an earlier token's 1,024-token sliding window.
        let cap = if is_local {
            cfg.sliding_window + MAX_PREFILL_CHUNK
        } else {
            max_ctx
        };
        let kv_dim = cfg.head_count_kv[0] * cfg.head_dim;
        let d = cfg.embedding_length;
        let hist_slots = cfg.shortconv_l_cache - 1;
        let sconv_kv_bytes = hist_slots * kv_dim * 4;
        let sconv_d_bytes = hist_slots * d * 4;

        let kv_k = alloc_shared(device, cap * kv_dim * 2)?;
        let kv_v = alloc_shared(device, cap * kv_dim * 2)?;
        let kv_abs_pos = alloc_shared(device, cap * 4)?;
        let k_sconv_hist = alloc_shared(device, sconv_kv_bytes)?;
        let v_sconv_hist = alloc_shared(device, sconv_kv_bytes)?;
        let attn_post_hist = alloc_shared(device, sconv_d_bytes)?;
        let ffn_post_hist = alloc_shared(device, sconv_d_bytes)?;

        let mut st = Self {
            is_local,
            cap,
            kv_dim,
            kv_k,
            kv_v,
            kv_abs_pos,
            k_sconv_hist,
            v_sconv_hist,
            attn_post_hist,
            ffn_post_hist,
            sconv_kv_bytes,
            sconv_d_bytes,
        };
        st.reset();
        Ok(st)
    }

    pub fn reset(&mut self) {
        zero_buf(&self.k_sconv_hist, self.sconv_kv_bytes);
        zero_buf(&self.v_sconv_hist, self.sconv_kv_bytes);
        zero_buf(&self.attn_post_hist, self.sconv_d_bytes);
        zero_buf(&self.ffn_post_hist, self.sconv_d_bytes);
    }
}

fn zero_buf(buf: &ProtocolObject<dyn MTLBuffer>, byte_len: usize) {
    unsafe {
        std::ptr::write_bytes(buf.contents().as_ptr() as *mut u8, 0, byte_len);
    }
}

/// Complete GPU mutable sequence state (KV caches + conv histories + token position).
pub struct MetalState {
    pub visits: Vec<MetalVisitState>,
    pub pos: usize,
    pub max_ctx: usize,
}

impl MetalState {
    pub fn new(device: &ProtocolObject<dyn MTLDevice>, cfg: &Inkling2Config) -> io::Result<Self> {
        Self::with_max_ctx(device, cfg, DEFAULT_MAX_CTX)
    }

    pub fn with_max_ctx(
        device: &ProtocolObject<dyn MTLDevice>,
        cfg: &Inkling2Config,
        max_ctx: usize,
    ) -> io::Result<Self> {
        let schedule = cfg.execution_schedule();
        let mut visits = Vec::with_capacity(schedule.len());
        for &(phys_l, _) in &schedule {
            let is_local = cfg.sliding_window_pattern[phys_l];
            visits.push(MetalVisitState::new(device, cfg, is_local, max_ctx)?);
        }
        Ok(Self {
            visits,
            pos: 0,
            max_ctx,
        })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        for v in &mut self.visits {
            v.reset();
        }
    }
}

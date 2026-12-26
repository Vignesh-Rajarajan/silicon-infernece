//! Encodes the FlashAttention-style decode attention kernels (`fa_*` in
//! `kernels/attention.metal`): a block pass over splits of the KV history, then a merge.

use std::ffi::c_void;
use std::ptr::NonNull;

use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLComputeCommandEncoder, MTLSize};

use super::MetalDevice;

/// Keys per block, and the most splits per head. Mirror `FA_BLOCK` / `FA_MAX_SPLITS`.
pub const FA_BLOCK: usize = 128;
pub const FA_MAX_SPLITS: usize = 64;
const FA_THREADS: usize = 128;

type Buf = ProtocolObject<dyn MTLBuffer>;

/// Splits per head when a chunk of queries already spreads the work over the GPU.
const FA_PREFILL_SPLITS: usize = 8;

/// Size of the per-split partial results for up to `max_queries` queries per head.
pub fn partial_bytes(n_heads: usize, head_dim: usize, max_queries: usize) -> usize {
    let splits = FA_MAX_SPLITS.max(max_queries * FA_PREFILL_SPLITS);
    n_heads * splits * (head_dim + 2) * 4
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FaParams {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    first_key: u32,
    n_keys: u32,
    n_splits: u32,
    blocks_per_split: u32,
    scale: f32,
    pos: u32,
    sliding_window: u32,
    d_rel: u32,
    rel_extent: u32,
}

/// Buffers every variant needs. `partial` holds at least `partial_bytes`.
pub struct DecodeBuffers<'a> {
    pub q: &'a Buf,
    pub kv_k: &'a Buf,
    pub kv_v: &'a Buf,
    pub partial: &'a Buf,
    pub out: &'a Buf,
}

/// Inkling's extra inputs: relative position bias, ring positions, sink and gate.
pub struct RingExtras<'a> {
    pub r: &'a Buf,
    pub kv_abs_pos: &'a Buf,
    pub rel_bias: (&'a Buf, usize),
    pub sink: &'a Buf,
    pub gate: &'a Buf,
    pub pos: usize,
    /// 0 for a global layer.
    pub sliding_window: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct Heads {
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
}

fn params(heads: Heads, first_key: usize, n_keys: usize, max_splits: usize) -> FaParams {
    assert!(n_keys > 0, "attention needs at least one key");
    assert!(heads.head_dim <= 256, "head_dim {} > 256", heads.head_dim);
    let blocks = n_keys.div_ceil(FA_BLOCK);
    let blocks_per_split = blocks.div_ceil(max_splits);
    FaParams {
        n_heads: heads.n_heads as u32,
        n_kv_heads: heads.n_kv_heads as u32,
        head_dim: heads.head_dim as u32,
        first_key: first_key as u32,
        n_keys: n_keys as u32,
        n_splits: blocks.div_ceil(blocks_per_split) as u32,
        blocks_per_split: blocks_per_split as u32,
        scale: 1.0 / (heads.head_dim as f32).sqrt(),
        pos: 0,
        sliding_window: 0,
        d_rel: 0,
        rel_extent: 0,
    }
}

type Enc = ProtocolObject<dyn MTLComputeCommandEncoder>;

fn set_buf(enc: &Enc, buf: &Buf, offset: usize, index: usize) {
    // SAFETY: the buffers outlive the command buffer, and the kernels index within them.
    unsafe { enc.setBuffer_offset_atIndex(Some(buf), offset, index) }
}

fn set_params(enc: &Enc, p: &FaParams, index: usize) {
    let ptr = NonNull::new(p as *const FaParams as *mut c_void).expect("params pointer");
    // SAFETY: `setBytes` copies the struct before returning.
    unsafe { enc.setBytes_length_atIndex(ptr, std::mem::size_of::<FaParams>(), index) }
}

fn dispatch(enc: &Enc, width: usize, height: usize) {
    enc.dispatchThreadgroups_threadsPerThreadgroup(
        MTLSize { width, height, depth: 1 },
        MTLSize { width: FA_THREADS, height: 1, depth: 1 },
    );
}

fn bind_block(enc: &Enc, b: &DecodeBuffers, p: &FaParams) {
    set_buf(enc, b.q, 0, 0);
    set_buf(enc, b.kv_k, 0, 1);
    set_buf(enc, b.kv_v, 0, 2);
    set_buf(enc, b.partial, 0, 3);
    set_params(enc, p, 4);
}

fn bind_merge(enc: &Enc, b: &DecodeBuffers, p: &FaParams) {
    set_buf(enc, b.partial, 0, 0);
    set_buf(enc, b.out, 0, 1);
    set_params(enc, p, 2);
}

/// One query per head over KV positions `[first_key, first_key + n_keys)`. The encoder must be
/// serial: the merge reads what the block pass wrote.
pub fn encode_gqa_decode(
    dev: &MetalDevice,
    enc: &Enc,
    buffers: &DecodeBuffers,
    heads: Heads,
    first_key: usize,
    n_keys: usize,
) {
    let p = params(heads, first_key, n_keys, FA_MAX_SPLITS);
    enc.setComputePipelineState(dev.pipeline("fa_gqa_block_f32"));
    bind_block(enc, buffers, &p);
    dispatch(enc, heads.n_heads, p.n_splits as usize);
    enc.setComputePipelineState(dev.pipeline("fa_merge_f32"));
    bind_merge(enc, buffers, &p);
    dispatch(enc, heads.n_heads, 1);
}

/// Inkling's attention over ring slots `[0, n_entries)`, for `n_queries` positions starting at
/// `extras.pos`. `q`, `r`, `sink`, `gate` and `out` are laid out `[query][head]`.
pub fn encode_ring(
    dev: &MetalDevice,
    enc: &Enc,
    buffers: &DecodeBuffers,
    extras: &RingExtras,
    heads: Heads,
    n_entries: usize,
    n_queries: usize,
) {
    let max_splits = if n_queries == 1 { FA_MAX_SPLITS } else { FA_PREFILL_SPLITS };
    let mut p = params(heads, 0, n_entries, max_splits);
    let units = heads.n_heads * n_queries;
    p.pos = extras.pos as u32;
    p.sliding_window = extras.sliding_window as u32;
    p.d_rel = extras.d_rel as u32;
    p.rel_extent = extras.rel_extent as u32;
    assert!(extras.d_rel <= 64, "d_rel {} > 64", extras.d_rel);
    enc.setComputePipelineState(dev.pipeline("fa_ring_block_f32"));
    bind_block(enc, buffers, &p);
    set_buf(enc, extras.r, 0, 5);
    set_buf(enc, extras.kv_abs_pos, 0, 6);
    set_buf(enc, extras.rel_bias.0, extras.rel_bias.1, 7);
    dispatch(enc, units, p.n_splits as usize);
    enc.setComputePipelineState(dev.pipeline("fa_merge_sink_gate_f32"));
    bind_merge(enc, buffers, &p);
    set_buf(enc, extras.sink, 0, 3);
    set_buf(enc, extras.gate, 0, 4);
    dispatch(enc, units, 1);
}

/// Head sizes the tiled chunk kernel is instantiated for.
pub fn tiled_supports(head_dim: usize) -> bool {
    head_dim == 128 || head_dim == 256
}

#[repr(C)]
struct FaTiledParams {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    start_pos: u32,
    t_len: u32,
    sliding_window: u32,
    total_seq_len: u32,
    scale: f32,
}

/// `t_len` queries per head, the first at position `start_pos`; `total_seq_len > 0` makes every
/// query attend to the whole sequence. `q` and `out` are `[query][head][head_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn encode_gqa_chunk(
    dev: &MetalDevice,
    enc: &Enc,
    [q, kv_k, kv_v, out]: [&Buf; 4],
    heads: Heads,
    start_pos: usize,
    t_len: usize,
    sliding_window: usize,
    total_seq_len: usize,
) {
    assert!(tiled_supports(heads.head_dim), "head_dim {} has no tiled kernel", heads.head_dim);
    let p = FaTiledParams {
        n_heads: heads.n_heads as u32,
        n_kv_heads: heads.n_kv_heads as u32,
        head_dim: heads.head_dim as u32,
        start_pos: start_pos as u32,
        t_len: t_len as u32,
        sliding_window: sliding_window as u32,
        total_seq_len: total_seq_len as u32,
        scale: 1.0 / (heads.head_dim as f32).sqrt(),
    };
    enc.setComputePipelineState(dev.pipeline(&format!("fa_gqa_tiled_{}", heads.head_dim)));
    for (i, buf) in [q, kv_k, kv_v, out].into_iter().enumerate() {
        set_buf(enc, buf, 0, i);
    }
    let ptr = NonNull::new(&p as *const FaTiledParams as *mut c_void).expect("params pointer");
    // SAFETY: `setBytes` copies the struct before returning.
    unsafe { enc.setBytes_length_atIndex(ptr, std::mem::size_of::<FaTiledParams>(), 4) }
    dispatch(enc, heads.n_heads, t_len.div_ceil(8));
}

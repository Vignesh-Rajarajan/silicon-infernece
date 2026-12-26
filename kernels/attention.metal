// ============================================================================
// Fused Decode Attention for Inkling-2-Mini (NoPE + rel bias + sink + gate)
//   1. prepare_qkvr_and_append_kv_f32: L2-clip Q/K/R, unit-RMSNorm V, global
//      log-position scaling, and append K/V + abs_pos to ring/global KV store.
//   2. decode_attention_f32: 1 threadgroup (128 threads = head_dim) per query
//      head, online softmax initialized with the attention sink, relative bias
//      for dist < rel_extent, and fused sigmoid output gate.
// ============================================================================

struct PrepAttnParams {
    uint  n_heads;
    uint  n_kv_heads;
    uint  head_dim;        // 128
    uint  d_rel;           // 16
    uint  is_local;
    uint  sliding_window;  // 1024
    uint  kv_cap;          // sliding_window + MAX_PREFILL_CHUNK for local, max_ctx for global
    uint  pos;
    uint  log_scale_floor; // 8192
    float qk_clip;
    float rel_clip;
    float rms_norm_eps;
    float log_scale_alpha;
    uint  _pad0;
    uint  _pad1;
    uint  _pad2;
};

// Grid: (n_heads + n_kv_heads, 1, 1), TG: (128, 1, 1) = 4 SIMD groups.
// Threadgroups 0..n_heads: prepare Q[h] and R[h].
// Threadgroups n_heads..n_heads+n_kv_heads: prepare K[kh], V[kh] and write to KV cache.
kernel void prepare_qkvr_and_append_kv_f32(
    device float*       q              [[buffer(0)]],
    device float*       k              [[buffer(1)]],
    device float*       v              [[buffer(2)]],
    device float*       r              [[buffer(3)]],
    device const float* q_clip_scale   [[buffer(4)]],
    device const float* rel_clip_scale [[buffer(5)]],
    device half*        kv_k           [[buffer(6)]],
    device half*        kv_v           [[buffer(7)]],
    device uint*        kv_abs_pos     [[buffer(8)]],
    constant PrepAttnParams& p         [[buffer(9)]],
    uint tg_id                         [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint simd_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_sum[4];
    threadgroup float tg_scale;

    if (tg_id < p.n_heads) {
        // --- Query head `h` ---
        uint h = tg_id;
        uint q_off = h * p.head_dim + tid;
        float qv = q[q_off] * q_clip_scale[q_off];
        float s = simd_sum(qv * qv);
        if (lane == 0u) tg_sum[simd_id] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float norm = sqrt(tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3]);
            float factor = min(p.qk_clip / (norm + 1e-6f), 1.0f);
            uint pos1 = p.pos + 1u;
            if (p.is_local == 0u && pos1 > p.log_scale_floor) {
                float tau = 1.0f + p.log_scale_alpha * log(float(pos1) / float(p.log_scale_floor));
                factor *= tau;
            }
            tg_scale = factor;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        q[q_off] = qv * tg_scale;

        // Relative vector R[h] (d_rel = 16, all inside SIMD group 0)
        if (simd_id == 0u) {
            float rv = (lane < p.d_rel) ? (r[h * p.d_rel + lane] * rel_clip_scale[h * p.d_rel + lane]) : 0.0f;
            float r_ss = simd_sum(rv * rv);
            float r_factor = min(p.rel_clip / (sqrt(r_ss) + 1e-6f), 1.0f);
            uint pos1 = p.pos + 1u;
            if (p.is_local == 0u && pos1 > p.log_scale_floor) {
                float tau = 1.0f + p.log_scale_alpha * log(float(pos1) / float(p.log_scale_floor));
                r_factor *= tau;
            }
            if (lane < p.d_rel) {
                r[h * p.d_rel + lane] = rv * r_factor;
            }
        }
    } else {
        // --- KV head `kh` ---
        uint kh = tg_id - p.n_heads;
        uint kv_dim = p.n_kv_heads * p.head_dim;
        uint off = kh * p.head_dim + tid;
        uint slot = (p.is_local != 0u) ? (p.pos % p.kv_cap) : p.pos;

        // 1. L2-clip K (no learned scale)
        float kv = k[off];
        float ks = simd_sum(kv * kv);
        if (lane == 0u) tg_sum[simd_id] = ks;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float norm = sqrt(tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3]);
            tg_scale = min(p.qk_clip / (norm + 1e-6f), 1.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float k_final = kv * tg_scale;
        k[off] = k_final;
        kv_k[uint64_t(slot) * uint64_t(kv_dim) + off] = half(k_final);

        // 2. Unit RMSNorm V (no gamma)
        float vv = v[off];
        float vs = simd_sum(vv * vv);
        if (lane == 0u) tg_sum[simd_id] = vs;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float ss = tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3];
            tg_scale = rsqrt(ss / float(p.head_dim) + p.rms_norm_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float v_final = vv * tg_scale;
        v[off] = v_final;
        kv_v[uint64_t(slot) * uint64_t(kv_dim) + off] = half(v_final);

        if (kh == 0u && tid == 0u) {
            kv_abs_pos[slot] = p.pos;
        }
    }
}

struct DecodeAttnParams {
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;       // 128
    uint d_rel;          // 16
    uint rel_extent;     // 1024
    uint is_local;
    uint sliding_window; // 1024
    uint pos;
    uint n_entries;      // min(pos + 1, sliding_window) for local, pos + 1 for global
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

// Grid: (n_heads, 1, 1), TG: (128, 1, 1) = 4 SIMD groups (1 thread per head_dim element).
// Uses online softmax initialized with the attention sink (value = 0), then applies the
// sigmoid output gate directly before writing `attn_out_heads`.
kernel void decode_attention_f32(
    device const float* q              [[buffer(0)]],
    device const float* r              [[buffer(1)]],
    device const half*  kv_k           [[buffer(2)]],
    device const half*  kv_v           [[buffer(3)]],
    device const uint*  kv_abs_pos     [[buffer(4)]],
    device const float* rel_bias_table [[buffer(5)]],
    device const float* sink_logits    [[buffer(6)]],
    device const float* gate           [[buffer(7)]],
    device float*       out_heads      [[buffer(8)]],
    constant DecodeAttnParams& p       [[buffer(9)]],
    uint h                             [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint simd_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_dot[4];
    threadgroup float tg_rel;
    threadgroup float tg_logit;

    uint group_size = p.n_heads / p.n_kv_heads;
    uint kh = h / group_size;
    uint kv_dim = p.n_kv_heads * p.head_dim;
    uint kv_off = kh * p.head_dim + tid;
    float scale = rsqrt(float(p.head_dim));

    float q_val = q[h * p.head_dim + tid];
    float r_val = (tid < p.d_rel) ? r[h * p.d_rel + tid] : 0.0f;

    // Initialize online softmax with the virtual attention sink (value = 0).
    float m = sink_logits[h];
    float l = 1.0f;
    float acc = 0.0f;

    for (uint slot = 0u; slot < p.n_entries; ++slot) {
        uint abs_p = kv_abs_pos[slot];
        uint dist = p.pos - abs_p;
        if (p.is_local != 0u && dist >= p.sliding_window) {
            continue;
        }

        float k_val = float(kv_k[uint64_t(slot) * uint64_t(kv_dim) + kv_off]);
        float s = simd_sum(q_val * k_val);
        if (lane == 0u) tg_dot[simd_id] = s;

        if (simd_id == 0u) {
            float rb = (dist < p.rel_extent && lane < p.d_rel)
                ? rel_bias_table[dist * p.d_rel + lane]
                : 0.0f;
            float rdot = simd_sum(r_val * rb);
            if (lane == 0u) tg_rel = rdot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float dot = tg_dot[0] + tg_dot[1] + tg_dot[2] + tg_dot[3];
            tg_logit = dot * scale + tg_rel;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float logit = tg_logit;
        float new_m = max(m, logit);
        float alpha = exp(m - new_m);
        float p_w = exp(logit - new_m);
        l = fma(l, alpha, p_w);
        float v_val = float(kv_v[uint64_t(slot) * uint64_t(kv_dim) + kv_off]);
        acc = fma(acc, alpha, p_w * v_val);
        m = new_m;
    }

    float out_val = acc / l;
    float g = gate[h * p.head_dim + tid];
    out_val *= 1.0f / (1.0f + exp(-g));
    out_heads[h * p.head_dim + tid] = out_val;
}

// ----------------------------------------------------------------------------
// FlashAttention-style decode attention (one query per head).
//
// Block pass: grid (n_units, n_splits), TG (128, 1, 1); a unit is one head of one query. A threadgroup walks its share of the
// history in blocks of 128 keys: thread = key computes that key's whole score, the block takes
// one softmax, then thread = output dimension sums the 128 values. Blocks merge online and the
// split's (max, sum, unnormalised acc) goes to `partial`.
// Merge pass: grid (n_units), TG (128, 1, 1), combines the splits.
// Scores below `FA_NONE` mark masked keys; infinities are avoided under fast math.
// Constants mirror `src/metal/attention.rs`.
// ----------------------------------------------------------------------------
constant uint FA_BLOCK = 128u;
constant uint FA_MAX_SPLITS = 64u;
constant float FA_NONE = -1e30f;

struct FaParams {
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;       // <= 256
    uint first_key;      // first KV slot attended to
    uint n_keys;
    uint n_splits;       // <= FA_MAX_SPLITS
    uint blocks_per_split;
    float scale;         // 1 / sqrt(head_dim)
    // Inkling ring cache only.
    uint pos;
    uint sliding_window; // 0 = keep every slot
    uint d_rel;
    uint rel_extent;
};

inline float fa_dot(threadgroup const float4* q, device const half* k, uint hd) {
    device const packed_half4* kv = (device const packed_half4*)k;
    float4 acc = float4(0.0f);
    for (uint c = 0u; c < hd / 4u; ++c) {
        acc += q[c] * float4(half4(kv[c]));
    }
    float s = acc.x + acc.y + acc.z + acc.w;
    for (uint d = hd & ~3u; d < hd; ++d) {
        s += q[d >> 2][d & 3u] * float(k[d]);
    }
    return s;
}

// Folds one block of scores (`tg_s`) and its values into this thread's running (m, l, acc).
// Threads own output dimensions `tid` and `tid + 128`.
inline void fa_fold_block(
    threadgroup float* tg_s,
    threadgroup float* tg_red,
    device const half* v_first,
    uint stride,
    uint hd,
    uint count,
    uint tid,
    uint simd_id,
    uint lane,
    thread float& m,
    thread float& l,
    thread float* acc
) {
    float s = tg_s[tid];
    float simd_top = simd_max(s);
    if (lane == 0u) tg_red[simd_id] = simd_top;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float bm = max(max(tg_red[0], tg_red[1]), max(tg_red[2], tg_red[3]));
    float p = (s > FA_NONE) ? exp(s - bm) : 0.0f;
    tg_s[tid] = p;
    float simd_total = simd_sum(p);
    if (lane == 0u) tg_red[4u + simd_id] = simd_total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (bm <= FA_NONE) return; // every key in the block is masked
    float bl = tg_red[4] + tg_red[5] + tg_red[6] + tg_red[7];

    float nm = max(m, bm);
    float keep = exp(m - nm);
    float add = exp(bm - nm);
    l = l * keep + bl * add;
    m = nm;
    for (uint j = 0u; j < 2u; ++j) {
        uint d = tid + j * 128u;
        if (d >= hd) break;
        float sum = 0.0f;
        for (uint k = 0u; k < count; ++k) {
            sum = fma(tg_s[k], float(v_first[uint64_t(k) * uint64_t(stride) + d]), sum);
        }
        acc[j] = acc[j] * keep + sum * add;
    }
}

inline void fa_write_partial(
    device float* dst, uint hd, uint tid, float m, float l, thread const float* acc
) {
    if (tid == 0u) {
        dst[0] = m;
        dst[1] = l;
    }
    for (uint j = 0u; j < 2u; ++j) {
        uint d = tid + j * 128u;
        if (d < hd) dst[2u + d] = acc[j];
    }
}

// Llama / Qwen: KV slot == position, so the caller's [first_key, first_key + n_keys) is the mask.
kernel void fa_gqa_block_f32(
    device const float*   q       [[buffer(0)]],
    device const half*    kv_k    [[buffer(1)]],
    device const half*    kv_v    [[buffer(2)]],
    device float*         partial [[buffer(3)]],
    constant FaParams&    p       [[buffer(4)]],
    uint2 tg_id                   [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_s[FA_BLOCK];
    threadgroup float tg_red[8];
    threadgroup float4 tg_q[64];

    uint h = tg_id.x;
    uint hd = p.head_dim;
    uint kv_dim = p.n_kv_heads * hd;
    uint kvh = (h * p.n_kv_heads) / p.n_heads;
    device const float* qh = q + h * hd;
    if (tid < (hd + 3u) / 4u) {
        float4 v = float4(0.0f);
        for (uint i = 0u; i < 4u && tid * 4u + i < hd; ++i) v[i] = qh[tid * 4u + i];
        tg_q[tid] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint span = p.blocks_per_split * FA_BLOCK;
    uint begin = tg_id.y * span;
    uint end = min(begin + span, p.n_keys);
    float m = FA_NONE;
    float l = 0.0f;
    float acc[2] = {0.0f, 0.0f};

    for (uint b = begin; b < end; b += FA_BLOCK) {
        uint count = min(FA_BLOCK, end - b);
        uint64_t slot0 = uint64_t(p.first_key + b);
        float s = FA_NONE;
        // `tg_s` is reused: every thread must be done summing the previous block's weights.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < count) {
            device const half* kh = kv_k + (slot0 + tid) * uint64_t(kv_dim) + kvh * hd;
            s = fa_dot(tg_q, kh, hd) * p.scale;
        }
        tg_s[tid] = s;
        device const half* v_first = kv_v + slot0 * uint64_t(kv_dim) + kvh * hd;
        fa_fold_block(tg_s, tg_red, v_first, kv_dim, hd, count, tid, simd_id, lane, m, l, acc);
    }
    fa_write_partial(partial + (h * p.n_splits + tg_id.y) * (hd + 2u), hd, tid, m, l, acc);
}

// Inkling: ring KV cache masked by `kv_abs_pos`, plus relative position bias.
kernel void fa_ring_block_f32(
    device const float*   q              [[buffer(0)]],
    device const half*    kv_k           [[buffer(1)]],
    device const half*    kv_v           [[buffer(2)]],
    device float*         partial        [[buffer(3)]],
    constant FaParams&    p              [[buffer(4)]],
    device const float*   r              [[buffer(5)]],
    device const uint*    kv_abs_pos     [[buffer(6)]],
    device const float*   rel_bias_table [[buffer(7)]],
    uint2 tg_id                          [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint simd_id                         [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_s[FA_BLOCK];
    threadgroup float tg_red[8];
    threadgroup float4 tg_q[64];
    threadgroup float tg_r[64];

    // Unit `h` = query * n_heads + head, matching the flat layout of q, r, sink, gate and out.
    uint h = tg_id.x;
    uint hd = p.head_dim;
    uint kv_dim = p.n_kv_heads * hd;
    uint kvh = (h % p.n_heads) / (p.n_heads / p.n_kv_heads);
    uint cur_pos = p.pos + h / p.n_heads;
    device const float* qh = q + h * hd;
    if (tid < (hd + 3u) / 4u) {
        float4 v = float4(0.0f);
        for (uint i = 0u; i < 4u && tid * 4u + i < hd; ++i) v[i] = qh[tid * 4u + i];
        tg_q[tid] = v;
    }
    if (tid < min(p.d_rel, 64u)) tg_r[tid] = r[h * p.d_rel + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint span = p.blocks_per_split * FA_BLOCK;
    uint begin = tg_id.y * span;
    uint end = min(begin + span, p.n_keys);
    float m = FA_NONE;
    float l = 0.0f;
    float acc[2] = {0.0f, 0.0f};

    for (uint b = begin; b < end; b += FA_BLOCK) {
        uint count = min(FA_BLOCK, end - b);
        uint64_t slot0 = uint64_t(p.first_key + b);
        float s = FA_NONE;
        // `tg_s` is reused: every thread must be done summing the previous block's weights.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < count) {
            uint abs_p = kv_abs_pos[slot0 + tid];
            uint dist = cur_pos - abs_p;
            // Causal: a prefill chunk caches entries newer than its earlier queries.
            if (abs_p <= cur_pos && (p.sliding_window == 0u || dist < p.sliding_window)) {
                device const half* kh = kv_k + (slot0 + tid) * uint64_t(kv_dim) + kvh * hd;
                s = fa_dot(tg_q, kh, hd) * p.scale;
                if (dist < p.rel_extent) {
                    float rel = 0.0f;
                    for (uint d = 0u; d < p.d_rel; ++d) {
                        rel = fma(tg_r[d], rel_bias_table[dist * p.d_rel + d], rel);
                    }
                    s += rel;
                }
            }
        }
        tg_s[tid] = s;
        device const half* v_first = kv_v + slot0 * uint64_t(kv_dim) + kvh * hd;
        fa_fold_block(tg_s, tg_red, v_first, kv_dim, hd, count, tid, simd_id, lane, m, l, acc);
    }
    fa_write_partial(partial + (h * p.n_splits + tg_id.y) * (hd + 2u), hd, tid, m, l, acc);
}

kernel void fa_merge_f32(
    device const float* partial [[buffer(0)]],
    device float*       out     [[buffer(1)]],
    constant FaParams&  p       [[buffer(2)]],
    uint h                      [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    uint hd = p.head_dim;
    device const float* base = partial + h * p.n_splits * (hd + 2u);
    float m = FA_NONE;
    for (uint s = 0u; s < p.n_splits; ++s) m = max(m, base[s * (hd + 2u)]);
    float l = 0.0f;
    for (uint s = 0u; s < p.n_splits; ++s) {
        device const float* part = base + s * (hd + 2u);
        l += part[1] * exp(part[0] - m);
    }
    for (uint d = tid; d < hd; d += 128u) {
        float acc = 0.0f;
        for (uint s = 0u; s < p.n_splits; ++s) {
            device const float* part = base + s * (hd + 2u);
            acc += part[2u + d] * exp(part[0] - m);
        }
        out[h * hd + d] = acc / l;
    }
}

// As `fa_merge_f32`, with Inkling's attention sink (a zero value scored `sink[h]`) and the
// sigmoid output gate.
kernel void fa_merge_sink_gate_f32(
    device const float* partial [[buffer(0)]],
    device float*       out     [[buffer(1)]],
    constant FaParams&  p       [[buffer(2)]],
    device const float* sink    [[buffer(3)]],
    device const float* gate    [[buffer(4)]],
    uint h                      [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    uint hd = p.head_dim;
    device const float* base = partial + h * p.n_splits * (hd + 2u);
    float m = sink[h];
    for (uint s = 0u; s < p.n_splits; ++s) m = max(m, base[s * (hd + 2u)]);
    float l = exp(sink[h] - m);
    for (uint s = 0u; s < p.n_splits; ++s) {
        device const float* part = base + s * (hd + 2u);
        l += part[1] * exp(part[0] - m);
    }
    for (uint d = tid; d < hd; d += 128u) {
        float acc = 0.0f;
        for (uint s = 0u; s < p.n_splits; ++s) {
            device const float* part = base + s * (hd + 2u);
            acc += part[2u + d] * exp(part[0] - m);
        }
        float g = gate[h * hd + d];
        out[h * hd + d] = (acc / l) / (1.0f + exp(-g));
    }
}

// ----------------------------------------------------------------------------
// Tiled attention for a chunk of queries (prefill, bidirectional, small batches).
// One threadgroup = one head x 8 queries, over the whole history in blocks of 64 keys:
//   A. each of 4 simdgroups adds its quarter of head_dim into Q K^T,
//   B. each query row takes its softmax step,
//   C. each simdgroup adds P V into its own quarter of the output (ND 8x8 tiles).
// A query's accumulator is only rescaled when its maximum rises by more than `FA_HEADROOM`.
// Grid: (n_heads, ceil(t_len / 8), 1), TG: (128, 1, 1). head_dim = 32 * ND <= 256.
// ----------------------------------------------------------------------------
constant float FA_HEADROOM = 20.0f;

struct FaTiledParams {
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint start_pos;      // position of the first query
    uint t_len;
    uint sliding_window; // 0 = none
    uint total_seq_len;  // 0 = causal; >0 = every query attends to [0, total_seq_len)
    float scale;
};

template <uint ND>
kernel void fa_gqa_tiled(
    device const float*     q    [[buffer(0)]],
    device const half*      kv_k [[buffer(1)]],
    device const half*      kv_v [[buffer(2)]],
    device float*           out  [[buffer(3)]],
    constant FaTiledParams& p    [[buffer(4)]],
    uint2 tg_id                  [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_q[8 * ND * 32];
    threadgroup float tg_s[4 * 512]; // partial Q K^T per simdgroup, [query][key]; later the output
    threadgroup float tg_p[512];     // [query][key]
    threadgroup float tg_d[64];      // diagonal rescale matrix
    threadgroup float tg_keep[8];
    threadgroup float tg_l[8];
    threadgroup half tg_kpad[8 * ND * 32];
    threadgroup half tg_vpad[8 * ND * 32];

    uint h = tg_id.x;
    uint t0 = tg_id.y * 8u;
    uint hd = ND * 32u;
    uint kv_dim = p.n_kv_heads * hd;
    uint q_dim = p.n_heads * hd;
    uint off = ((h * p.n_kv_heads) / p.n_heads) * hd;
    uint last_t = min(t0 + 7u, p.t_len - 1u);
    // Keys [first, nk) are visible to at least one query of this tile.
    uint nk = p.total_seq_len > 0u ? p.total_seq_len : p.start_pos + last_t + 1u;
    uint seq0 = p.total_seq_len > 0u ? p.total_seq_len : p.start_pos + t0 + 1u;
    uint first = (p.sliding_window > 0u && seq0 > p.sliding_window) ? seq0 - p.sliding_window : 0u;
    first &= ~7u;

    for (uint i = tid; i < 8u * hd; i += 128u) {
        uint t = min(t0 + i / hd, p.t_len - 1u);
        tg_q[i] = q[t * q_dim + h * hd + (i % hd)];
    }
    uint pad_key = nk & ~7u;
    if ((nk & 7u) != 0u) {
        for (uint i = tid; i < 8u * hd; i += 128u) {
            uint key = pad_key + i / hd;
            uint64_t at = uint64_t(key) * uint64_t(kv_dim) + off + (i % hd);
            tg_kpad[i] = key < nk ? kv_k[at] : half(0.0h);
            tg_vpad[i] = key < nk ? kv_v[at] : half(0.0h);
        }
    }

    // Each thread of a simdgroup handles query `qi` and 4 of the 64 keys.
    uint qi = tid >> 4;
    uint kl = tid & 15u;
    uint query = t0 + qi;
    uint seq = p.total_seq_len > 0u ? p.total_seq_len : p.start_pos + query + 1u;
    uint lo_key = (p.sliding_window > 0u && seq > p.sliding_window) ? seq - p.sliding_window : 0u;
    float m = FA_NONE;
    float l = 0.0f;
    // Off-diagonal entries of the rescale matrix stay zero.
    if (tid < 64u) tg_d[tid] = 0.0f;

    uint dims = ND * 4u; // 8-wide dimension tiles
    uint dt_lo = sg * dims / 4u;
    simdgroup_float8x8 o[ND];
    #pragma unroll
    for (uint d = 0u; d < ND; ++d) o[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint kb = first; kb < nk; kb += 64u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // A. Q K^T over this simdgroup's dimensions.
        for (uint j = 0u; j < 8u; ++j) {
            uint k0 = kb + j * 8u;
            if (k0 >= nk) break;
            bool whole = k0 + 8u <= nk;
            simdgroup_float8x8 s = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint dt = dt_lo; dt < dt_lo + ND; ++dt) {
                simdgroup_float8x8 qm;
                simdgroup_half8x8 km;
                simdgroup_load(qm, tg_q + dt * 8u, hd);
                if (whole) {
                    simdgroup_load(km, kv_k + uint64_t(k0) * uint64_t(kv_dim) + off + dt * 8u,
                                   kv_dim, ulong2(0), true);
                } else {
                    simdgroup_load(km, tg_kpad + dt * 8u, hd, ulong2(0), true);
                }
                simdgroup_multiply_accumulate(s, qm, km, s);
            }
            simdgroup_store(s, tg_s + sg * 512u + j * 8u, 64u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // B. Softmax step for query `qi`.
        float sc[4];
        float top = FA_NONE;
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            uint key = kb + kl + c * 16u;
            uint at = qi * 64u + kl + c * 16u;
            sc[c] = FA_NONE;
            if (key < nk && key < seq && key >= lo_key) {
                sc[c] = (tg_s[at] + tg_s[512u + at] + tg_s[1024u + at] + tg_s[1536u + at]) * p.scale;
                top = max(top, sc[c]);
            }
        }
        // The 16 lanes of one query are a contiguous half of the simdgroup.
        top = max(top, simd_shuffle_xor(top, 1u));
        top = max(top, simd_shuffle_xor(top, 2u));
        top = max(top, simd_shuffle_xor(top, 4u));
        top = max(top, simd_shuffle_xor(top, 8u));
        float keep = 1.0f;
        if (top > m + FA_HEADROOM) {
            keep = exp(m - top);
            m = top;
        }
        float add = 0.0f;
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            float w = sc[c] > FA_NONE ? exp(sc[c] - m) : 0.0f;
            tg_p[qi * 64u + kl + c * 16u] = w;
            add += w;
        }
        add += simd_shuffle_xor(add, 1u);
        add += simd_shuffle_xor(add, 2u);
        add += simd_shuffle_xor(add, 4u);
        add += simd_shuffle_xor(add, 8u);
        l = l * keep + add;
        if (kl == 0u) tg_keep[qi] = keep;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // C. O = keep * O + P V over this simdgroup's output tiles.
        bool rescale = false;
        for (uint r = 0u; r < 8u; ++r) rescale = rescale || tg_keep[r] != 1.0f;
        if (rescale) {
            // `rescale` is the same for every thread, so this barrier is safe.
            if (tid < 8u) tg_d[tid * 9u] = tg_keep[tid];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 diag;
            simdgroup_load(diag, tg_d, 8u);
            #pragma unroll
            for (uint d = 0u; d < ND; ++d) {
                simdgroup_float8x8 scaled;
                simdgroup_multiply(scaled, diag, o[d]);
                o[d] = scaled;
            }
        }
        for (uint j = 0u; j < 8u; ++j) {
            uint k0 = kb + j * 8u;
            if (k0 >= nk) break;
            bool whole = k0 + 8u <= nk;
            simdgroup_float8x8 pm;
            simdgroup_load(pm, tg_p + j * 8u, 64u);
            #pragma unroll
            for (uint d = 0u; d < ND; ++d) {
                simdgroup_half8x8 vm;
                uint col = (sg * ND + d) * 8u;
                if (whole) {
                    simdgroup_load(vm, kv_v + uint64_t(k0) * uint64_t(kv_dim) + off + col, kv_dim);
                } else {
                    simdgroup_load(vm, tg_vpad + col, hd);
                }
                simdgroup_multiply_accumulate(o[d], pm, vm, o[d]);
            }
        }
    }

    if (kl == 0u) tg_l[qi] = l;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint d = 0u; d < ND; ++d) {
        simdgroup_store(o[d], tg_s + (sg * ND + d) * 8u, hd);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 8u * hd; i += 128u) {
        uint t = t0 + i / hd;
        if (t < p.t_len) {
            out[t * q_dim + h * hd + (i % hd)] = tg_s[i] / tg_l[i / hd];
        }
    }
}

template [[host_name("fa_gqa_tiled_128")]] kernel void fa_gqa_tiled<4u>(
    device const float*, device const half*, device const half*, device float*,
    constant FaTiledParams&, uint2, uint, uint, uint);
template [[host_name("fa_gqa_tiled_256")]] kernel void fa_gqa_tiled<8u>(
    device const float*, device const half*, device const half*, device float*,
    constant FaTiledParams&, uint2, uint, uint, uint);

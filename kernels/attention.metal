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

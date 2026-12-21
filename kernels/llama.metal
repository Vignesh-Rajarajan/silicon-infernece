// ============================================================================
// Standard Transformer Kernels (Llama / Qwen2 / Qwen3 / Mistral / Phi3)
//   - Optional QKV bias addition (Qwen2)
//   - Per-head RMSNorm for Q/K (Qwen3)
//   - RoPE (interleaved NORM for Llama/Mistral & half-split NEOX for Qwen2/3)
//   - F16 KV cache append (decode & batched prefill)
//   - Causal GQA online-softmax attention (decode & batched prefill)
//   - SwiGLU activation (`silu(gate) * up`)
// ============================================================================

struct BiasParams {
    uint n;
    uint t_len;
};

kernel void add_bias_f32(
    device float*       y    [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant BiasParams& p   [[buffer(2)]],
    uint gid                 [[thread_position_in_grid]]
) {
    uint total = p.n * p.t_len;
    if (gid < total) {
        y[gid] += bias[gid % p.n];
    }
}

struct HeadRmsNormParams {
    uint  n_heads;
    uint  head_dim;
    uint  t_len;
    float eps;
};

// Grid: (n_heads, t_len, 1), TG: (128, 1, 1)
kernel void head_rmsnorm_f32(
    device float*                x      [[buffer(0)]],
    device const float*          weight [[buffer(1)]],
    constant HeadRmsNormParams&  p      [[buffer(2)]],
    uint2 tg_id                         [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]],
    uint simd_id                        [[simdgroup_index_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]]
) {
    uint h = tg_id.x;
    uint t = tg_id.y;
    if (h >= p.n_heads || t >= p.t_len) return;

    threadgroup float tg_sum[4];
    device float* xh = x + (t * p.n_heads + h) * p.head_dim;

    float ss = 0.0f;
    for (uint i = tid; i < p.head_dim; i += 128u) {
        float v = xh[i];
        ss += v * v;
    }
    float s = simd_sum(ss);
    if (lane == 0u) tg_sum[simd_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float total = tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3];
        tg_sum[0] = rsqrt(total / float(p.head_dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = tg_sum[0];
    for (uint i = tid; i < p.head_dim; i += 128u) {
        xh[i] = xh[i] * inv_rms * weight[i];
    }
}

struct RopeParams {
    uint  n_heads;
    uint  head_dim;
    uint  rope_dim;
    uint  start_pos;
    uint  t_len;
    uint  is_neox;          // 0 = Llama/Mistral interleaved (2i, 2i+1), 1 = Qwen/NeoX half-split (i, i+rope_dim/2)
    uint  has_freq_factors; // 1 = divide freq by rope_freqs[i]
    float freq_base;
    uint  yarn_enabled;
    uint  n_ctx_orig;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;
    float corr_dim0;
    float corr_dim1;
    float attn_temp_scale;  // 0 = disabled
    uint  attn_temp_floor;
    uint  apply_attn_temp;  // 1 = scale this tensor after RoPE (Q only)
};

static float yarn_ramp(float low, float high, uint pair_idx) {
    float y = (float(pair_idx) - low) / max(0.001f, high - low);
    return 1.0f - clamp(y, 0.0f, 1.0f);
}

// Grid: (n_heads, t_len, 1), TG: (128, 1, 1)
kernel void rope_f32(
    device float*        x            [[buffer(0)]],
    device const float*  freq_factors [[buffer(1)]],
    constant RopeParams& p            [[buffer(2)]],
    uint2 tg_id                       [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    uint h = tg_id.x;
    uint t = tg_id.y;
    if (h >= p.n_heads || t >= p.t_len) return;

    uint half_rope = p.rope_dim >> 1;
    uint pos = p.start_pos + t;
    device float* xh = x + (t * p.n_heads + h) * p.head_dim;

    for (uint i = tid; i < half_rope; i += 128u) {
        float inv_freq = pow(p.freq_base, -2.0f * float(i) / float(p.rope_dim));
        if (p.has_freq_factors != 0u) {
            inv_freq /= freq_factors[i];
        }
        float theta_extrap = float(pos) * inv_freq;
        float theta = theta_extrap;
        float mscale = 1.0f;
        if (p.yarn_enabled != 0u) {
            float theta_interp = p.freq_scale * theta_extrap;
            theta = theta_interp;
            mscale = p.attn_factor;
            if (p.ext_factor != 0.0f) {
                float ramp_mix = yarn_ramp(p.corr_dim0, p.corr_dim1, i) * p.ext_factor;
                theta = theta_interp * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
                mscale *= 1.0f + 0.1f * log(1.0f / p.freq_scale);
            }
        }
        float c = cos(theta) * mscale;
        float s = sin(theta) * mscale;

        uint idx0 = (p.is_neox != 0u) ? i : (2u * i);
        uint idx1 = (p.is_neox != 0u) ? (i + half_rope) : (2u * i + 1u);
        float x0 = xh[idx0];
        float x1 = xh[idx1];
        xh[idx0] = x0 * c - x1 * s;
        xh[idx1] = x0 * s + x1 * c;
    }

    if (p.apply_attn_temp != 0u && p.attn_temp_scale != 0.0f && p.attn_temp_floor > 0u) {
        float temp = log(floor(float(pos) / float(p.attn_temp_floor)) + 1.0f) * p.attn_temp_scale + 1.0f;
        threadgroup_barrier(mem_flags::mem_device);
        for (uint i = tid; i < p.head_dim; i += 128u) {
            xh[i] *= temp;
        }
    }
}

struct KvAppendParams {
    uint kv_dim;
    uint start_pos;
    uint t_len;
    uint _pad;
};

// Grid: (ceil(kv_dim / 256), t_len, 1), TG: (256, 1, 1)
kernel void kv_append_f16(
    device const float*     k_in [[buffer(0)]],
    device const float*     v_in [[buffer(1)]],
    device half*            kv_k [[buffer(2)]],
    device half*            kv_v [[buffer(3)]],
    constant KvAppendParams& p   [[buffer(4)]],
    uint2 gid                    [[thread_position_in_grid]]
) {
    uint j = gid.x;
    uint t = gid.y;
    if (j >= p.kv_dim || t >= p.t_len) return;
    uint dst_off = (p.start_pos + t) * p.kv_dim + j;
    uint src_off = t * p.kv_dim + j;
    kv_k[dst_off] = half(k_in[src_off]);
    kv_v[dst_off] = half(v_in[src_off]);
}

struct LlamaAttnParams {
    uint  n_heads;
    uint  n_kv_heads;
    uint  head_dim;
    uint  start_pos;      // decode: cur_pos (so seq_len = start_pos + 1); prefill: first token pos
    uint  t_len;          // 1 for decode, T for prefill
    uint  sliding_window; // 0 = full causal attention
    float scale;          // 1 / sqrt(head_dim)
    uint  total_seq_len;  // 0 = causal (cur_pos+1); >0 = bidirectional attend to 0..total_seq_len
};

// Unified GQA online-softmax attention (decode t_len=1, causal prefill, or bidirectional).
// Grid: (n_heads, t_len, 1), TG: (128, 1, 1) = 4 SIMD groups splitting KV positions.
// Supports any head_dim <= 256.
kernel void llama_gqa_attention_f32(
    device const float*       q    [[buffer(0)]],
    device const half*        kv_k [[buffer(1)]],
    device const half*        kv_v [[buffer(2)]],
    device float*             out  [[buffer(3)]],
    constant LlamaAttnParams& p    [[buffer(4)]],
    uint2 tg_id                    [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tg_id.x;
    uint t = tg_id.y;
    if (h >= p.n_heads || t >= p.t_len) return;

    uint hd = p.head_dim;
    uint kv_dim = p.n_kv_heads * hd;
    uint kvh = (h * p.n_kv_heads) / p.n_heads;
    uint cur_pos = p.start_pos + t;
    uint seq_len = (p.total_seq_len > 0u) ? p.total_seq_len : (cur_pos + 1u);
    uint win_start = (p.sliding_window > 0u && seq_len > p.sliding_window)
        ? (seq_len - p.sliding_window)
        : 0u;

    device const float* qh = q + (t * p.n_heads + h) * hd;

    // Cache Q slice in registers (up to 8 elements per lane -> supports head_dim up to 256).
    float q_reg[8];
    float acc_reg[8];
    uint n_chunks = (hd + 31u) >> 5;
    for (uint c = 0u; c < n_chunks; ++c) {
        uint d = c * 32u + lane;
        q_reg[c] = (d < hd) ? qh[d] : 0.0f;
        acc_reg[c] = 0.0f;
    }

    float m = -INFINITY;
    float l = 0.0f;

    for (uint pos = win_start + simd_id; pos < seq_len; pos += 4u) {
        device const half* kh = kv_k + pos * kv_dim + kvh * hd;
        device const half* vh = kv_v + pos * kv_dim + kvh * hd;

        float dot_val = 0.0f;
        for (uint c = 0u; c < n_chunks; ++c) {
            uint d = c * 32u + lane;
            if (d < hd) {
                dot_val = fma(q_reg[c], float(kh[d]), dot_val);
            }
        }
        float score = simd_sum(dot_val) * p.scale;

        float new_m = max(m, score);
        float exp_old = (l > 0.0f) ? exp(m - new_m) : 0.0f;
        float exp_new = exp(score - new_m);
        l = l * exp_old + exp_new;
        m = new_m;

        for (uint c = 0u; c < n_chunks; ++c) {
            uint d = c * 32u + lane;
            if (d < hd) {
                acc_reg[c] = fma(exp_new, float(vh[d]), acc_reg[c] * exp_old);
            }
        }
    }

    // Merge the 4 SIMD groups' online-softmax accumulators via threadgroup memory.
    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    threadgroup float tg_acc[4][256];

    if (lane == 0u) {
        tg_m[simd_id] = m;
        tg_l[simd_id] = l;
    }
    for (uint c = 0u; c < n_chunks; ++c) {
        uint d = c * 32u + lane;
        if (d < hd) {
            tg_acc[simd_id][d] = acc_reg[c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Final reduction across the 4 SIMD slots by the 128 threads.
    float m_all = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
    float w0 = (tg_l[0] > 0.0f) ? exp(tg_m[0] - m_all) : 0.0f;
    float w1 = (tg_l[1] > 0.0f) ? exp(tg_m[1] - m_all) : 0.0f;
    float w2 = (tg_l[2] > 0.0f) ? exp(tg_m[2] - m_all) : 0.0f;
    float w3 = (tg_l[3] > 0.0f) ? exp(tg_m[3] - m_all) : 0.0f;
    float inv_l = 1.0f / (tg_l[0] * w0 + tg_l[1] * w1 + tg_l[2] * w2 + tg_l[3] * w3);

    device float* oh = out + (t * p.n_heads + h) * hd;
    for (uint d = tid; d < hd; d += 128u) {
        float val = tg_acc[0][d] * w0 + tg_acc[1][d] * w1 + tg_acc[2][d] * w2 + tg_acc[3][d] * w3;
        oh[d] = val * inv_l;
    }
}

struct SwiGluParams {
    uint total_n;
    uint _pad;
};

kernel void swiglu_f32(
    device const float*   gate [[buffer(0)]],
    device const float*   up   [[buffer(1)]],
    device float*         out  [[buffer(2)]],
    constant SwiGluParams& p   [[buffer(3)]],
    uint gid                   [[thread_position_in_grid]]
) {
    if (gid < p.total_n) {
        float g = gate[gid];
        float silu = g / (1.0f + exp(-g));
        out[gid] = silu * up[gid];
    }
}

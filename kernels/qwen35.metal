// ============================================================================
// Qwen 3.5 hybrid kernels: Gated DeltaNet + gated full attention.
// Full attention reuses head_rmsnorm_f32, rope_f32, kv_append_f16,
// llama_gqa_attention_f32, swiglu_f32, rmsnorm and the dense GEMMs.
// ============================================================================

struct ConvParams {
    uint channels;
    uint ksize;
    uint t_len;
    uint _pad;
};

// Causal depthwise conv1d + SiLU. One thread owns one channel and rolls the
// (kernel-1) history. Weight layout is [channel, tap] with tap the fast axis.
// kernel must be in 1..=8.
kernel void qwen35_conv1d_silu_f32(
    device const float* x     [[buffer(0)]],
    device const float* w     [[buffer(1)]],
    device float*       state [[buffer(2)]],
    device float*       y     [[buffer(3)]],
    constant ConvParams& p    [[buffer(4)]],
    uint c                    [[thread_position_in_grid]]
) {
    if (c >= p.channels || p.ksize == 0u || p.ksize > 8u) return;
    uint hist_n = p.ksize - 1u;
    float hist[8];
    for (uint i = 0u; i < hist_n; ++i) {
        hist[i] = state[c * hist_n + i];
    }
    device const float* wc = w + c * p.ksize;
    for (uint t = 0u; t < p.t_len; ++t) {
        float acc = 0.0f;
        for (uint i = 0u; i < hist_n; ++i) {
            acc = fma(hist[i], wc[i], acc);
        }
        float xv = x[t * p.channels + c];
        acc = fma(xv, wc[p.ksize - 1u], acc);
        float silu = acc / (1.0f + exp(-acc));
        y[t * p.channels + c] = silu;
        for (uint i = 0u; i + 1u < hist_n; ++i) {
            hist[i] = hist[i + 1u];
        }
        if (hist_n > 0u) {
            hist[hist_n - 1u] = xv;
        }
    }
    for (uint i = 0u; i < hist_n; ++i) {
        state[c * hist_n + i] = hist[i];
    }
}

struct SplitQkvParams {
    uint t_len;
    uint qkv_dim;
    uint key_dim;
    uint value_dim;
};

// conv output is [t, Q | K | V]. Write contiguous Q, K, V for the delta step.
kernel void qwen35_split_qkv_f32(
    device const float* mixed [[buffer(0)]],
    device float*       q     [[buffer(1)]],
    device float*       k     [[buffer(2)]],
    device float*       v     [[buffer(3)]],
    constant SplitQkvParams& p [[buffer(4)]],
    uint gid                   [[thread_position_in_grid]]
) {
    uint total = p.t_len * p.qkv_dim;
    if (gid >= total) return;
    uint t = gid / p.qkv_dim;
    uint c = gid - t * p.qkv_dim;
    float val = mixed[gid];
    if (c < p.key_dim) {
        q[t * p.key_dim + c] = val;
    } else if (c < 2u * p.key_dim) {
        k[t * p.key_dim + (c - p.key_dim)] = val;
    } else {
        v[t * p.value_dim + (c - 2u * p.key_dim)] = val;
    }
}

struct L2Params {
    uint  n_heads;
    uint  head_dim;
    uint  t_len;
    float eps;
};

// Per-head L2 norm (not RMSNorm): x *= 1 / max(||x||, eps).
// Grid: (n_heads, t_len), TG: 128. head_dim <= 256.
kernel void qwen35_l2_norm_f32(
    device float*      x [[buffer(0)]],
    constant L2Params& p [[buffer(1)]],
    uint2 tg_id          [[threadgroup_position_in_grid]],
    uint tid             [[thread_index_in_threadgroup]],
    uint simd_id         [[simdgroup_index_in_threadgroup]],
    uint lane            [[thread_index_in_simdgroup]]
) {
    uint h = tg_id.x;
    uint t = tg_id.y;
    if (h >= p.n_heads || t >= p.t_len) return;

    threadgroup float tg_sum[4];
    device float* xh = x + (t * p.n_heads + h) * p.head_dim;
    float ss = 0.0f;
    for (uint i = tid; i < p.head_dim; i += 128u) {
        float v = xh[i];
        ss = fma(v, v, ss);
    }
    float s = simd_sum(ss);
    if (lane == 0u) tg_sum[simd_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3];
        tg_sum[0] = 1.0f / max(sqrt(total), p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale = tg_sum[0];
    for (uint i = tid; i < p.head_dim; i += 128u) {
        xh[i] *= scale;
    }
}

struct DeltaParams {
    uint n_v_heads;
    uint n_k_heads;
    uint d_state;
    uint t_len;
};

// Coalesced single-pass simdgroup-per-4-rows Gated DeltaNet recurrence.
// Grid: (n_v_heads, ceil(d_state / 16), 1), TG: 128 (4 simdgroups = 16 rows/TG).
// State layout matches ggml: s[j * S + i] = S[i][j]. K/Q head is h % n_k_heads.
// Each lane holds 4 contiguous columns (`float4`) of 4 state rows in registers
// across the entire `t_len` loop: 1 coalesced read + 1 coalesced write of `S`,
// zero threadgroup barriers, and 4x reuse of q/k/decay/beta.
kernel void qwen35_deltanet_f32(
    device const float* q        [[buffer(0)]],
    device const float* k        [[buffer(1)]],
    device const float* v        [[buffer(2)]],
    device const float* alpha    [[buffer(3)]],
    device const float* beta_raw [[buffer(4)]],
    device const float* dt_bias  [[buffer(5)]],
    device const float* ssm_a    [[buffer(6)]],
    device float*       state    [[buffer(7)]],
    device float*       y        [[buffer(8)]],
    constant DeltaParams& p      [[buffer(9)]],
    uint2 tg_id                  [[threadgroup_position_in_grid]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint h = tg_id.x;
    uint S = p.d_state;
    uint j0 = (tg_id.y * 4u + simd_id) * 4u;
    if (h >= p.n_v_heads || j0 >= S || S > 128u) return;

    uint kh = h % p.n_k_heads;
    uint i4 = lane << 2;
    bool active = (i4 < S);
    float out_scale = rsqrt(float(S));
    float dt_b = dt_bias[h];
    float sa = ssm_a[h];

    device float* r0 = state + (h * S + j0) * S;
    device float* r1 = (j0 + 1u < S) ? (r0 + S) : r0;
    device float* r2 = (j0 + 2u < S) ? (r0 + 2u * S) : r0;
    device float* r3 = (j0 + 3u < S) ? (r0 + 3u * S) : r0;

    float4 sv0 = active ? *(device const float4*)(r0 + i4) : float4(0.0f);
    float4 sv1 = active ? *(device const float4*)(r1 + i4) : float4(0.0f);
    float4 sv2 = active ? *(device const float4*)(r2 + i4) : float4(0.0f);
    float4 sv3 = active ? *(device const float4*)(r3 + i4) : float4(0.0f);

    for (uint t = 0u; t < p.t_len; ++t) {
        uint qk_off = (t * p.n_k_heads + kh) * S + i4;
        float4 qv = active ? *(device const float4*)(q + qk_off) : float4(0.0f);
        float4 kv = active ? *(device const float4*)(k + qk_off) : float4(0.0f);
        uint vh_base = (t * p.n_v_heads + h) * S + j0;
        float v0 = v[vh_base];
        float v1 = (j0 + 1u < S) ? v[vh_base + 1u] : 0.0f;
        float v2 = (j0 + 2u < S) ? v[vh_base + 2u] : 0.0f;
        float v3 = (j0 + 3u < S) ? v[vh_base + 3u] : 0.0f;

        float a = alpha[t * p.n_v_heads + h] + dt_b;
        float sp = (a > 20.0f) ? a : ((a < -20.0f) ? exp(a) : log(1.0f + exp(a)));
        float decay = exp(sp * sa);
        float beta = 1.0f / (1.0f + exp(-beta_raw[t * p.n_v_heads + h]));

        sv0 *= decay;
        sv1 *= decay;
        sv2 *= decay;
        sv3 *= decay;
        float d0 = (v0 - simd_sum(dot(sv0, kv))) * beta;
        float d1 = (v1 - simd_sum(dot(sv1, kv))) * beta;
        float d2 = (v2 - simd_sum(dot(sv2, kv))) * beta;
        float d3 = (v3 - simd_sum(dot(sv3, kv))) * beta;
        sv0 = fma(float4(d0), kv, sv0);
        sv1 = fma(float4(d1), kv, sv1);
        sv2 = fma(float4(d2), kv, sv2);
        sv3 = fma(float4(d3), kv, sv3);
        float q0 = simd_sum(dot(sv0, qv));
        float q1 = simd_sum(dot(sv1, qv));
        float q2 = simd_sum(dot(sv2, qv));
        float q3 = simd_sum(dot(sv3, qv));
        if (lane == 0u) {
            y[vh_base] = q0 * out_scale;
            if (j0 + 1u < S) y[vh_base + 1u] = q1 * out_scale;
            if (j0 + 2u < S) y[vh_base + 2u] = q2 * out_scale;
            if (j0 + 3u < S) y[vh_base + 3u] = q3 * out_scale;
        }
    }

    if (active) {
        *(device float4*)(r0 + i4) = sv0;
        if (j0 + 1u < S) *(device float4*)(r1 + i4) = sv1;
        if (j0 + 2u < S) *(device float4*)(r2 + i4) = sv2;
        if (j0 + 3u < S) *(device float4*)(r3 + i4) = sv3;
    }
}

struct GatedRmsParams {
    uint  n_heads;
    uint  head_dim;
    uint  t_len;
    float eps;
};

// Per-head RMSNorm(y) * SiLU(z). Grid: (n_heads, t_len), TG: 128.
kernel void qwen35_gated_rmsnorm_f32(
    device float*            y      [[buffer(0)]],
    device const float*      z      [[buffer(1)]],
    device const float*      weight [[buffer(2)]],
    constant GatedRmsParams& p      [[buffer(3)]],
    uint2 tg_id                     [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint h = tg_id.x;
    uint t = tg_id.y;
    if (h >= p.n_heads || t >= p.t_len) return;

    uint base = (t * p.n_heads + h) * p.head_dim;
    device float* yh = y + base;
    device const float* zh = z + base;

    threadgroup float tg_sum[4];
    float ss = 0.0f;
    for (uint i = tid; i < p.head_dim; i += 128u) {
        float v = yh[i];
        ss = fma(v, v, ss);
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
        float g = zh[i];
        float silu = g / (1.0f + exp(-g));
        yh[i] = yh[i] * inv_rms * weight[i] * silu;
    }
}

struct SplitQgParams {
    uint t_len;
    uint n_heads;
    uint head_dim;
    uint _pad;
};

// attn_q packs [q_h | gate_h] per head. Split into contiguous Q and gate.
kernel void qwen35_split_q_gate_f32(
    device const float* qg [[buffer(0)]],
    device float*       q  [[buffer(1)]],
    device float*       g  [[buffer(2)]],
    constant SplitQgParams& p [[buffer(3)]],
    uint gid               [[thread_position_in_grid]]
) {
    uint q_dim = p.n_heads * p.head_dim;
    uint total = p.t_len * q_dim;
    if (gid >= total) return;
    uint t = gid / q_dim;
    uint rem = gid - t * q_dim;
    uint h = rem / p.head_dim;
    uint i = rem - h * p.head_dim;
    uint src = ((t * p.n_heads + h) * 2u) * p.head_dim + i;
    q[gid] = qg[src];
    g[gid] = qg[src + p.head_dim];
}

struct SigmoidParams {
    uint n;
    uint _pad;
};

kernel void qwen35_mul_sigmoid_gate_f32(
    device float*          y    [[buffer(0)]],
    device const float*    gate [[buffer(1)]],
    constant SigmoidParams& p   [[buffer(2)]],
    uint gid                    [[thread_position_in_grid]]
) {
    if (gid < p.n) {
        float g = gate[gid];
        y[gid] *= 1.0f / (1.0f + exp(-g));
    }
}

// Fused small-N Q8_0 matvec for ssm_alpha + ssm_beta (1 row/simdgroup = 4 rows/TG).
// Grid: ceil((2 * n_out) / 4), TG: 128 -> 24 TGs for n_out=48 instead of 3+3.
kernel void qwen35_alpha_beta_q8_0(
    device const uchar*    w_alpha [[buffer(0)]],
    device const uchar*    w_beta  [[buffer(1)]],
    device const float*    x       [[buffer(2)]],
    device float*          alpha   [[buffer(3)]],
    device float*          beta    [[buffer(4)]],
    constant MatvecParams& p       [[buffer(5)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint row = tg_id * 4u + simd_id;
    uint total = p.n_out * 2u;
    if (row >= total) return;
    bool is_beta = (row >= p.n_out);
    uint local_row = is_beta ? (row - p.n_out) : row;
    device const uchar* ptr = (is_beta ? w_beta : w_alpha) + uint64_t(local_row) * uint64_t(p.row_bytes);

    uint nb = p.n_in >> 5;
    uint q4 = (lane & 7u) << 2;
    float acc = 0.0f;
    for (uint b = (lane >> 3); b < nb; b += 4u) {
        half4 xh = half4(*(device const float4*)(x + (b << 5) + q4));
        device const uchar* blk = ptr + b * 34u;
        float d = load_f16_aligned(blk);
        half4 w = half4(as_type<char4>(load_u32_2aligned(blk + 2u + q4)));
        acc = fma(d, float(dot(w, xh)), acc);
    }
    float sum = simd_sum(acc);
    if (lane == 0u) {
        if (is_beta) {
            beta[local_row] = sum;
        } else {
            alpha[local_row] = sum;
        }
    }
}

// ============================================================================
// GPU-native Sparse MoE kernels (zero CPU readback!)
//   1a. moe_router_scores_f16: 16 TGs x 4 SIMDs x 2 rows = 128 experts across all GPU cores
//   1b. moe_router_top8_select_f32: 1 TG top-8 selection + normalization
//   2.  moe_gate_up_<fmt>: single-pass dual-row gate+up matvec + scale + SiTU
//   3.  moe_down_<fmt>: dual-row (and quad-row Q2_0) per-expert down matvec
//   4.  moe_reduce_topk_f32: sums the top-k expert outputs into moe_out
// ============================================================================

struct MoeRouterParams {
    uint  d_model;
    uint  n_experts;
    uint  top_k;
    float route_scale;
};

// Grid: (ceil(n_experts / 8), 1, 1) = 16 TGs, TG: (128, 1, 1) = 4 SIMDs, 2 experts/SIMD.
// Uses F16 router weights (half the bytes of F32!) and runs across all M2 GPU cores.
kernel void moe_router_scores_f16(
    device const float* x            [[buffer(0)]],
    device const half*  router_w     [[buffer(1)]], // (n_experts, d_model) in f16
    device float*       router_out   [[buffer(2)]], // (n_experts,) logits
    constant MoeRouterParams& p      [[buffer(3)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint e0 = (tg_id * 4u + simd_id) * 2u;
    if (e0 >= p.n_experts) return;
    uint e1 = min(e0 + 1u, p.n_experts - 1u);

    device const float4* x4 = (device const float4*)x;
    device const half4* w0 = (device const half4*)(router_w + e0 * p.d_model);
    device const half4* w1 = (device const half4*)(router_w + e1 * p.d_model);
    uint d4 = p.d_model >> 2;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint i = lane; i < d4; i += 32u) {
        half4 xh = half4(x4[i]);
        acc0 += float(dot(w0[i], xh));
        acc1 += float(dot(w1[i], xh));
    }
    float s0 = simd_sum(acc0);
    float s1 = simd_sum(acc1);
    if (lane == 0u) {
        router_out[e0] = s0;
        if (e0 + 1u < p.n_experts) {
            router_out[e0 + 1u] = s1;
        }
    }
}

// Single 32-lane SIMD group: register-only SIMD-parallel top-8 selection + normalization.
// Replaces 1,024 serial iterations on 1 thread with 8 simd_max/simd_min steps (~50 cycles).
kernel void moe_router_top8_select_f32(
    device const float* router_logits  [[buffer(0)]], // (n_experts,)
    device const float* router_bias    [[buffer(1)]], // (n_experts,)
    device uint*        expert_ids     [[buffer(2)]], // (top_k,)
    device float*       expert_weights [[buffer(3)]], // (top_k,)
    constant MoeRouterParams& p        [[buffer(4)]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    float p_val[4];
    float s_val[4];
    for (uint i = 0u; i < 4u; ++i) {
        uint e = lane + i * 32u;
        if (e < p.n_experts) {
            float pr = 1.0f / (1.0f + exp(-router_logits[e]));
            p_val[i] = pr;
            s_val[i] = pr + router_bias[e];
        } else {
            p_val[i] = 0.0f;
            s_val[i] = -INFINITY;
        }
    }

    uint chosen_e[8];
    float chosen_p[8];
    float sum_prob = 0.0f;

    for (uint k = 0u; k < p.top_k; ++k) {
        float best_s = s_val[0];
        uint best_i = 0u;
        if (s_val[1] > best_s) { best_s = s_val[1]; best_i = 1u; }
        if (s_val[2] > best_s) { best_s = s_val[2]; best_i = 2u; }
        if (s_val[3] > best_s) { best_s = s_val[3]; best_i = 3u; }

        float gmax = simd_max(best_s);
        uint cand_e = (best_s == gmax) ? (lane + best_i * 32u) : 0xffffffffu;
        uint win_e = simd_min(cand_e);
        uint win_lane = win_e & 31u;
        float win_p = simd_broadcast(p_val[best_i], win_lane);

        if (lane == win_lane) {
            s_val[best_i] = -INFINITY;
        }
        if (lane == 0u) {
            chosen_e[k] = win_e;
            chosen_p[k] = win_p;
            sum_prob += win_p;
        }
    }

    if (lane == 0u) {
        float inv_sum = p.route_scale / max(sum_prob, 1e-12f);
        for (uint k = 0u; k < p.top_k; ++k) {
            expert_ids[k] = chosen_e[k];
            expert_weights[k] = chosen_p[k] * inv_sum;
        }
    }
}

struct MoeGateUpParams {
    uint  d_model;
    uint  ffn_dim;
    uint  row_bytes;
    uint  has_scale;
    float situ_beta;
    float situ_linear_beta;
};

// Grid: (ceil(ffn_dim / 4), top_k, 1), TG: (128, 1, 1) = 4 SIMD groups per TG.
// Each SIMD group computes BOTH gate[row] and up[ffn_dim + row] in ONE pass over `x`.
#define DEFINE_MOE_GATE_UP_KERNEL(NAME, DOT2_CALL) \
kernel void NAME( \
    device const uchar*   w          [[buffer(0)]], \
    device const float*   x          [[buffer(1)]], \
    device const uint*    expert_ids [[buffer(2)]], \
    device const float*   exp_scales [[buffer(3)]], \
    device float*         hidden     [[buffer(4)]], \
    device const IqGrids& grids      [[buffer(5)]], \
    constant MoeGateUpParams& p      [[buffer(6)]], \
    uint2 tg_id                      [[threadgroup_position_in_grid]], \
    uint simd_id                     [[simdgroup_index_in_threadgroup]], \
    uint lane                        [[thread_index_in_simdgroup]] \
) { \
    uint row = tg_id.x * 4u + simd_id; \
    if (row >= p.ffn_dim) return; \
    uint slot = tg_id.y; \
    uint exp_id = expert_ids[slot]; \
    uint64_t expert_bytes = uint64_t(2u * p.ffn_dim) * uint64_t(p.row_bytes); \
    device const uchar* exp_base = w + uint64_t(exp_id) * expert_bytes; \
    device const uchar* gate_ptr = exp_base + uint64_t(row) * uint64_t(p.row_bytes); \
    device const uchar* up_ptr   = exp_base + uint64_t(p.ffn_dim + row) * uint64_t(p.row_bytes); \
    float2 gu = DOT2_CALL; \
    if (lane == 0u) { \
        float g = gu.x; \
        float u = gu.y; \
        if (p.has_scale != 0u) { \
            float s = exp_scales[exp_id]; \
            g *= s; \
            u *= s; \
        } \
        float inv_b = 1.0f / p.situ_beta; \
        float inv_lb = 1.0f / p.situ_linear_beta; \
        float g_act = (p.situ_beta * tanh(g * inv_b)) * (1.0f / (1.0f + exp(-g))); \
        float u_act = p.situ_linear_beta * tanh(u * inv_lb); \
        hidden[slot * p.ffn_dim + row] = g_act * u_act; \
    } \
}

inline float situ_act(float g, float u, float inv_b, float inv_lb, float situ_beta, float situ_linear_beta) {
    float g_act = (situ_beta * tanh(g * inv_b)) * (1.0f / (1.0f + exp(-g)));
    float u_act = situ_linear_beta * tanh(u * inv_lb);
    return g_act * u_act;
}

// Quad-row IQ MoE Gate+Up (8 pairs/TG = 16 rows/TG, 2 pairs/SIMD):
// Grid: (ceil(ffn_dim / 8), top_k, 1), TG: (128, 1, 1).
// Amortizes `x` loads across 4 rows (gate0, up0, gate1, up1) in registers with zero TG SRAM copies.
#define DEFINE_MOE_GATE_UP4_KERNEL(NAME, DOT4_CALL) \
kernel void NAME( \
    device const uchar*   w          [[buffer(0)]], \
    device const float*   x          [[buffer(1)]], \
    device const uint*    expert_ids [[buffer(2)]], \
    device const float*   exp_scales [[buffer(3)]], \
    device float*         hidden     [[buffer(4)]], \
    device const IqGrids& grids      [[buffer(5)]], \
    constant MoeGateUpParams& p      [[buffer(6)]], \
    uint2 tg_id                      [[threadgroup_position_in_grid]], \
    uint simd_id                     [[simdgroup_index_in_threadgroup]], \
    uint lane                        [[thread_index_in_simdgroup]] \
) { \
    uint row0 = (tg_id.x * 4u + simd_id) * 2u; \
    if (row0 >= p.ffn_dim) return; \
    uint row1 = min(row0 + 1u, p.ffn_dim - 1u); \
    uint slot = tg_id.y; \
    uint exp_id = expert_ids[slot]; \
    uint64_t rb = uint64_t(p.row_bytes); \
    device const uchar* exp_base = w + uint64_t(exp_id) * uint64_t(2u * p.ffn_dim) * rb; \
    device const uchar* gate0 = exp_base + uint64_t(row0) * rb; \
    device const uchar* up0   = exp_base + uint64_t(p.ffn_dim + row0) * rb; \
    device const uchar* gate1 = exp_base + uint64_t(row1) * rb; \
    device const uchar* up1   = exp_base + uint64_t(p.ffn_dim + row1) * rb; \
    float4 gu = DOT4_CALL; \
    if (lane == 0u) { \
        float s = (p.has_scale != 0u) ? exp_scales[exp_id] : 1.0f; \
        float inv_b = 1.0f / p.situ_beta; \
        float inv_lb = 1.0f / p.situ_linear_beta; \
        hidden[slot * p.ffn_dim + row0] = situ_act(gu.x * s, gu.y * s, inv_b, inv_lb, p.situ_beta, p.situ_linear_beta); \
        if (row0 + 1u < p.ffn_dim) { \
            hidden[slot * p.ffn_dim + row0 + 1u] = situ_act(gu.z * s, gu.w * s, inv_b, inv_lb, p.situ_beta, p.situ_linear_beta); \
        } \
    } \
}

DEFINE_MOE_GATE_UP4_KERNEL(moe_gate_up_iq2_xxs, dot_row4_iq2_xxs_32(gate0, up0, gate1, up1, x, p.d_model, lane, grids))
DEFINE_MOE_GATE_UP4_KERNEL(moe_gate_up_iq2_xs,  dot_row4_iq2_xs_32(gate0, up0, gate1, up1, x, p.d_model, lane, grids))
DEFINE_MOE_GATE_UP4_KERNEL(moe_gate_up_iq2_s,   dot_row4_iq2_s_32(gate0, up0, gate1, up1, x, p.d_model, lane, grids))
DEFINE_MOE_GATE_UP4_KERNEL(moe_gate_up_iq1_s,   dot_row4_iq1_s_32(gate0, up0, gate1, up1, x, p.d_model, lane, grids))

DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_f32,      dot_row2_f32(gate_ptr, up_ptr, x, p.d_model, lane))
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_f16,      dot_row2_f16(gate_ptr, up_ptr, x, p.d_model, lane))
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_bf16,     dot_row2_bf16(gate_ptr, up_ptr, x, p.d_model, lane))
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_q8_0,     dot_row2_q8_0(gate_ptr, up_ptr, x, p.d_model, lane))
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_q2_0,     dot_row2_q2_0(gate_ptr, up_ptr, x, p.d_model, lane))
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_nvfp4,    dot_row2_nvfp4(gate_ptr, up_ptr, x, p.d_model, lane, grids))
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_q4_k,     dot_row2_q4_k(gate_ptr, up_ptr, x, p.d_model, lane))
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_q5_k,     dot_row2_q5_k(gate_ptr, up_ptr, x, p.d_model, lane))
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_q6_k,     dot_row2_q6_k(gate_ptr, up_ptr, x, p.d_model, lane))
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_iq4_xs,   dot_row2_iq4_xs(gate_ptr, up_ptr, x, p.d_model, lane, grids))
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_iq3_xxs,  dot_row2_iq3_xxs(gate_ptr, up_ptr, x, p.d_model, lane, grids))

struct MoeDownParams {
    uint d_model;
    uint ffn_dim;
    uint row_bytes;
    uint has_scale;
};

// Register-only 8-lane/block uint16 Q2_0 MoE Down (45 of 48 MoE down visits):
// Grid: (ceil(d_model / 16), top_k, 1), TG: (128, 1, 1) = 4 SIMDs x 4 rows = 16 rows/TG.
// Zero threadgroup SRAM copies or barriers; `h_slot` (4.5 KB) stays hot in L1 cache.
inline float dot_blk_q2_0_v8(device const uchar* blk, uint byte_off, half4 xh0, half4 xh1) {
    float d = load_f16_aligned(blk);
    uint16_t p16 = load_u16_aligned(blk + 2u + byte_off);
    uchar p0 = uchar(p16 & 0xffu);
    uchar p1 = uchar(p16 >> 8);
    half4 q0 = half4(uchar4(p0 & 3u, (p0 >> 2) & 3u, (p0 >> 4) & 3u, p0 >> 6)) - half4(1.0h);
    half4 q1 = half4(uchar4(p1 & 3u, (p1 >> 2) & 3u, (p1 >> 4) & 3u, p1 >> 6)) - half4(1.0h);
    return d * float(dot(q0, xh0) + dot(q1, xh1));
}

kernel void moe_down_q2_0(
    device const uchar*   w              [[buffer(0)]],
    device const float*   hidden         [[buffer(1)]],
    device const uint*    expert_ids     [[buffer(2)]],
    device const float*   expert_weights [[buffer(3)]],
    device const float*   exp_scales     [[buffer(4)]],
    device float*         partials       [[buffer(5)]],
    device const IqGrids& grids          [[buffer(6)]],
    constant MoeDownParams& p            [[buffer(7)]],
    uint2 tg_id                          [[threadgroup_position_in_grid]],
    uint simd_id                         [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]]
) {
    uint row0 = (tg_id.x * 4u + simd_id) * 4u;
    if (row0 >= p.d_model) return;
    uint row1 = min(row0 + 1u, p.d_model - 1u);
    uint row2 = min(row0 + 2u, p.d_model - 1u);
    uint row3 = min(row0 + 3u, p.d_model - 1u);

    uint slot = tg_id.y;
    uint exp_id = expert_ids[slot];
    uint64_t rb = uint64_t(p.row_bytes);
    device const uchar* exp_base = w + uint64_t(exp_id) * uint64_t(p.d_model) * rb;
    device const uchar* r0 = exp_base + uint64_t(row0) * rb;
    device const uchar* r1 = exp_base + uint64_t(row1) * rb;
    device const uchar* r2 = exp_base + uint64_t(row2) * rb;
    device const uchar* r3 = exp_base + uint64_t(row3) * rb;
    device const float* h_slot = hidden + slot * p.ffn_dim;

    uint nb = p.ffn_dim >> 6;
    uint sub = lane & 7u;
    uint byte_off = sub << 1;
    uint w_off = sub << 3;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint b = (lane >> 3); b < nb; b += 4u) {
        uint x_base = (b << 6) + w_off;
        half4 xh0 = half4(*(device const float4*)(h_slot + x_base));
        half4 xh1 = half4(*(device const float4*)(h_slot + x_base + 4u));
        uint off = b * 18u;
        acc0 += dot_blk_q2_0_v8(r0 + off, byte_off, xh0, xh1);
        acc1 += dot_blk_q2_0_v8(r1 + off, byte_off, xh0, xh1);
        acc2 += dot_blk_q2_0_v8(r2 + off, byte_off, xh0, xh1);
        acc3 += dot_blk_q2_0_v8(r3 + off, byte_off, xh0, xh1);
    }
    float s0 = simd_sum(acc0);
    float s1 = simd_sum(acc1);
    float s2 = simd_sum(acc2);
    float s3 = simd_sum(acc3);
    if (lane == 0u) {
        float scale = expert_weights[slot];
        if (p.has_scale != 0u) {
            scale *= exp_scales[exp_id];
        }
        uint base = slot * p.d_model + row0;
        partials[base] = s0 * scale;
        if (row0 + 1u < p.d_model) partials[base + 1u] = s1 * scale;
        if (row0 + 2u < p.d_model) partials[base + 2u] = s2 * scale;
        if (row0 + 3u < p.d_model) partials[base + 3u] = s3 * scale;
    }
}


// Grid: (ceil(d_model / 8), top_k, 1), TG: (128, 1, 1) = 4 SIMD groups, 2 rows/SIMD = 8 rows/TG.
#define DEFINE_MOE_DOWN_KERNEL(NAME, DOT2_CALL) \
kernel void NAME( \
    device const uchar*   w              [[buffer(0)]], \
    device const float*   hidden         [[buffer(1)]], \
    device const uint*    expert_ids     [[buffer(2)]], \
    device const float*   expert_weights [[buffer(3)]], \
    device const float*   exp_scales     [[buffer(4)]], \
    device float*         partials       [[buffer(5)]], \
    device const IqGrids& grids          [[buffer(6)]], \
    constant MoeDownParams& p            [[buffer(7)]], \
    uint2 tg_id                          [[threadgroup_position_in_grid]], \
    uint simd_id                         [[simdgroup_index_in_threadgroup]], \
    uint lane                            [[thread_index_in_simdgroup]] \
) { \
    uint row0 = (tg_id.x * 4u + simd_id) * 2u; \
    if (row0 >= p.d_model) return; \
    uint row1 = min(row0 + 1u, p.d_model - 1u); \
    uint slot = tg_id.y; \
    uint exp_id = expert_ids[slot]; \
    uint64_t expert_bytes = uint64_t(p.d_model) * uint64_t(p.row_bytes); \
    device const uchar* exp_base = w + uint64_t(exp_id) * expert_bytes; \
    device const uchar* ptr0 = exp_base + uint64_t(row0) * uint64_t(p.row_bytes); \
    device const uchar* ptr1 = exp_base + uint64_t(row1) * uint64_t(p.row_bytes); \
    device const float* h_slot = hidden + slot * p.ffn_dim; \
    float2 sum = DOT2_CALL; \
    if (lane == 0u) { \
        float scale = expert_weights[slot]; \
        if (p.has_scale != 0u) { \
            scale *= exp_scales[exp_id]; \
        } \
        partials[slot * p.d_model + row0] = sum.x * scale; \
        if (row0 + 1u < p.d_model) { \
            partials[slot * p.d_model + row0 + 1u] = sum.y * scale; \
        } \
    } \
}

DEFINE_MOE_DOWN_KERNEL(moe_down_f32,     dot_row2_f32(ptr0, ptr1, h_slot, p.ffn_dim, lane))
DEFINE_MOE_DOWN_KERNEL(moe_down_f16,     dot_row2_f16(ptr0, ptr1, h_slot, p.ffn_dim, lane))
DEFINE_MOE_DOWN_KERNEL(moe_down_bf16,    dot_row2_bf16(ptr0, ptr1, h_slot, p.ffn_dim, lane))
DEFINE_MOE_DOWN_KERNEL(moe_down_q8_0,    dot_row2_q8_0(ptr0, ptr1, h_slot, p.ffn_dim, lane))
DEFINE_MOE_DOWN_KERNEL(moe_down_nvfp4,   dot_row2_nvfp4(ptr0, ptr1, h_slot, p.ffn_dim, lane, grids))
DEFINE_MOE_DOWN_KERNEL(moe_down_q4_k,    dot_row2_q4_k(ptr0, ptr1, h_slot, p.ffn_dim, lane))
DEFINE_MOE_DOWN_KERNEL(moe_down_q5_k,    dot_row2_q5_k(ptr0, ptr1, h_slot, p.ffn_dim, lane))
DEFINE_MOE_DOWN_KERNEL(moe_down_q6_k,    dot_row2_q6_k(ptr0, ptr1, h_slot, p.ffn_dim, lane))
DEFINE_MOE_DOWN_KERNEL(moe_down_iq4_xs,  dot_row2_iq4_xs(ptr0, ptr1, h_slot, p.ffn_dim, lane, grids))
DEFINE_MOE_DOWN_KERNEL(moe_down_iq3_xxs, dot_row2_iq3_xxs(ptr0, ptr1, h_slot, p.ffn_dim, lane, grids))
DEFINE_MOE_DOWN_KERNEL(moe_down_iq2_xxs, dot_row2_iq2_xxs(ptr0, ptr1, h_slot, p.ffn_dim, lane, grids))
DEFINE_MOE_DOWN_KERNEL(moe_down_iq2_xs,  dot_row2_iq2_xs(ptr0, ptr1, h_slot, p.ffn_dim, lane, grids))
DEFINE_MOE_DOWN_KERNEL(moe_down_iq2_s,   dot_row2_iq2_s(ptr0, ptr1, h_slot, p.ffn_dim, lane, grids))
DEFINE_MOE_DOWN_KERNEL(moe_down_iq1_s,   dot_row2_iq1_s(ptr0, ptr1, h_slot, p.ffn_dim, lane, grids))

struct MoeReduceParams {
    uint d_model;
    uint top_k;
};

kernel void moe_reduce_topk_f32(
    device const float* partials [[buffer(0)]],
    device float*       out      [[buffer(1)]],
    constant MoeReduceParams& p  [[buffer(2)]],
    uint gid                     [[thread_position_in_grid]]
) {
    if (gid >= p.d_model) return;
    float acc = 0.0f;
    for (uint s = 0u; s < p.top_k; ++s) {
        acc += partials[s * p.d_model + gid];
    }
    out[gid] = acc;
}

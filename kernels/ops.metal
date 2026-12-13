// ============================================================================
// Small elementwise, normalization, short-conv, AttnRes, and loop-ctrl kernels
// (Concatenated after dequant.metal by build.rs and runtime fallback)
// ============================================================================

struct RmsNormParams {
    uint  n;
    float eps;
};

// Single threadgroup of 256 threads (8 SIMD groups), float4 vectorized.
kernel void rmsnorm_f32(
    device const float* x       [[buffer(0)]],
    device const float* weight  [[buffer(1)]],
    device float*       out     [[buffer(2)]],
    constant RmsNormParams& p   [[buffer(3)]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_sum[8];
    uint n4 = p.n >> 2;
    device const float4* x4 = (device const float4*)x;
    device const float4* w4 = (device const float4*)weight;
    device float4* o4 = (device float4*)out;
    float ss = 0.0f;
    for (uint i = tid; i < n4; i += 256u) {
        float4 v = x4[i];
        ss += dot(v, v);
    }
    float s = simd_sum(ss);
    if (lane == 0u) tg_sum[simd_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float total = simd_sum((lane < 8u) ? tg_sum[lane] : 0.0f);
        if (lane == 0u) tg_sum[0] = rsqrt(total / float(p.n) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = tg_sum[0];
    for (uint i = tid; i < n4; i += 256u) {
        o4[i] = x4[i] * inv_rms * w4[i];
    }
}

struct VecParams {
    uint  n;
    float scalar;
};

kernel void copy_vec_f32(
    device const float* src [[buffer(0)]],
    device float*       dst [[buffer(1)]],
    constant VecParams& p   [[buffer(2)]],
    uint gid                [[thread_position_in_grid]]
) {
    if (gid < p.n) {
        dst[gid] = src[gid];
    }
}

kernel void add_inplace_f32(
    device float*       dst   [[buffer(0)]],
    device const float* delta [[buffer(1)]],
    constant VecParams& p     [[buffer(2)]],
    uint gid                  [[thread_position_in_grid]]
) {
    if (gid < p.n) {
        dst[gid] += delta[gid];
    }
}

kernel void softcap_inplace_f32(
    device float*       logits [[buffer(0)]],
    constant VecParams& p      [[buffer(1)]],
    uint gid                   [[thread_position_in_grid]]
) {
    if (gid < p.n) {
        float cap = p.scalar;
        logits[gid] = cap * tanh(logits[gid] / cap);
    }
}

// ============================================================================
// Causal 4-tap depthwise short convolutions (static & dynamic)
// ============================================================================

struct SconvParams {
    uint channels;
    uint kernel_size; // 4
    uint n_kv_heads;  // used by dynamic
    uint head_dim;    // used by dynamic
};

// Static 4-tap short conv: out[c] = (x[c] + sum_t w[c, t]*hist[t, c] + w[c, 3]*x[c]) / sqrt(5)
// Updates history buffer in-place (shifts left by 1, writes x to newest slot).
kernel void static_sconv_f32(
    device const float* x      [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float*       hist   [[buffer(2)]],
    device float*       out    [[buffer(3)]],
    constant SconvParams& p    [[buffer(4)]],
    uint c                     [[thread_position_in_grid]]
) {
    if (c >= p.channels) return;
    uint k = p.kernel_size;
    uint hist_slots = k - 1u;
    float inv_scale = rsqrt(float(k + 1u));

    float xc = x[c];
    float h0 = hist[0u * p.channels + c];
    float h1 = hist[1u * p.channels + c];
    float h2 = hist[2u * p.channels + c];

    device const float* w = weight + c * k;
    float acc = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * xc;
    out[c] = (xc + acc) * inv_scale;

    // Shift history left by 1 token
    if (hist_slots == 3u) {
        hist[0u * p.channels + c] = h1;
        hist[1u * p.channels + c] = h2;
        hist[2u * p.channels + c] = xc;
    }
}

// Dynamic per-head 4-tap short conv (global layers 5, 11, 17, 23):
// dyn_w is laid out as [h * 4 + lag] where lag=0 is current token, lag=3 is oldest (t-3).
kernel void dynamic_sconv_f32(
    device const float* x        [[buffer(0)]],
    device const float* static_w [[buffer(1)]],
    device const float* dyn_w    [[buffer(2)]],
    device float*       hist     [[buffer(3)]],
    device float*       out      [[buffer(4)]],
    constant SconvParams& p      [[buffer(5)]],
    uint c                       [[thread_position_in_grid]]
) {
    if (c >= p.channels) return;
    uint k = p.kernel_size;
    uint h = c / p.head_dim;
    float inv_scale = rsqrt(float(2u * k + 1u)); // 1/3 for k=4

    float xc = x[c];
    float h0 = hist[0u * p.channels + c]; // t-3 (lag 3)
    float h1 = hist[1u * p.channels + c]; // t-2 (lag 2)
    float h2 = hist[2u * p.channels + c]; // t-1 (lag 1)

    device const float* sw = static_w + c * k;
    device const float* dw = dyn_w + h * k;
    float acc = (sw[3] + dw[0]) * xc
              + (sw[2] + dw[1]) * h2
              + (sw[1] + dw[2]) * h1
              + (sw[0] + dw[3]) * h0;
    out[c] = (xc + acc) * inv_scale;

    hist[0u * p.channels + c] = h1;
    hist[1u * p.channels + c] = h2;
    hist[2u * p.channels + c] = xc;
}

// ============================================================================
// Depth Residual Attention (AttnRes) & Cross-Pass Message Mix
// ============================================================================

struct AttnResParams {
    uint  d_model;
    uint  count; // 1..=6 entries in `bank`
    float eps;
    uint  _pad;
};

// Single threadgroup of 256 threads (8 SIMD groups).
// Computes softmax(query . unorm(bank[k]) / sqrt(d)) * unorm(bank[k]).
kernel void attn_res_mix_f32(
    device const float* bank  [[buffer(0)]],
    device const float* query [[buffer(1)]],
    device float*       out   [[buffer(2)]],
    constant AttnResParams& p [[buffer(3)]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint simd_id              [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_ss[8];
    threadgroup float tg_dot[8];
    threadgroup float tg_inv_rms[8];
    threadgroup float tg_weights[8];

    float inv_sqrt_d = rsqrt(float(p.d_model));
    uint count = p.count;

    uint d4 = p.d_model >> 2;
    device const float4* q4 = (device const float4*)query;
    device float4* o4 = (device float4*)out;

    // 1. For each bank entry, compute inv_rms and dot(query, unorm(entry)) (float4 vectorized)
    for (uint k = 0u; k < count; ++k) {
        device const float4* entry4 = (device const float4*)(bank + k * p.d_model);
        float ss = 0.0f;
        float dt = 0.0f;
        for (uint i = tid; i < d4; i += 256u) {
            float4 v = entry4[i];
            ss += dot(v, v);
            dt += dot(q4[i], v);
        }
        float s_ss = simd_sum(ss);
        float s_dot = simd_sum(dt);
        if (lane == 0u) {
            tg_ss[simd_id] = s_ss;
            tg_dot[simd_id] = s_dot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u) {
            float t_ss = simd_sum((lane < 8u) ? tg_ss[lane] : 0.0f);
            float t_dot = simd_sum((lane < 8u) ? tg_dot[lane] : 0.0f);
            if (lane == 0u) {
                float inv_rms = rsqrt(t_ss / float(p.d_model) + p.eps);
                tg_inv_rms[k] = inv_rms;
                tg_weights[k] = t_dot * inv_rms * inv_sqrt_d;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2. Softmax over `count` logits on thread 0
    if (tid == 0u) {
        float max_v = -INFINITY;
        for (uint k = 0u; k < count; ++k) {
            max_v = max(max_v, tg_weights[k]);
        }
        float sum_e = 0.0f;
        for (uint k = 0u; k < count; ++k) {
            float e = exp(tg_weights[k] - max_v);
            tg_weights[k] = e;
            sum_e += e;
        }
        float inv_sum = 1.0f / sum_e;
        for (uint k = 0u; k < count; ++k) {
            tg_weights[k] = tg_weights[k] * inv_sum * tg_inv_rms[k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Weighted sum of unit-normed bank entries (float4 vectorized)
    for (uint i = tid; i < d4; i += 256u) {
        float4 acc = float4(0.0f);
        for (uint k = 0u; k < count; ++k) {
            device const float4* entry4 = (device const float4*)(bank + k * p.d_model);
            acc = fma(tg_weights[k], entry4[i], acc);
        }
        o4[i] = acc;
    }
}

// ============================================================================
// Rank-64 Loop Message Controller (multi-TG, F16 weights -> half the bytes!)
//   Pass 1 (`loop_ctrl_down_f16`):  16 TGs x 4 SIMDs = 64 rows across all GPU cores
//   Pass 2 (`loop_ctrl_apply_f16`): 18 TGs x 128 threads = 2304 channels across all GPU cores
// ============================================================================

struct LoopCtrlParams {
    uint  d_model;
    uint  rank; // 64
    float eps;
    uint  _pad;
};

kernel void loop_ctrl_down_f16(
    device const float* h        [[buffer(0)]],
    device const float* m        [[buffer(1)]],
    device const half*  w_down   [[buffer(2)]], // (rank, 2*d_model) in f16
    device float*       z_out    [[buffer(3)]], // (rank,)
    constant LoopCtrlParams& p   [[buffer(4)]],
    uint tg_id                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_ss_h[4];
    threadgroup float tg_ss_m[4];
    threadgroup float tg_inv_h;
    threadgroup float tg_inv_m;

    uint d = p.d_model;
    uint d4 = d >> 2;
    device const float4* h4 = (device const float4*)h;
    device const float4* m4 = (device const float4*)m;

    float ss_h = 0.0f;
    float ss_m = 0.0f;
    for (uint i = tid; i < d4; i += 128u) {
        float4 vh = h4[i];
        float4 vm = m4[i];
        ss_h += dot(vh, vh);
        ss_m += dot(vm, vm);
    }
    float sh = simd_sum(ss_h);
    float sm = simd_sum(ss_m);
    if (lane == 0u) {
        tg_ss_h[simd_id] = sh;
        tg_ss_m[simd_id] = sm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float th = tg_ss_h[0] + tg_ss_h[1] + tg_ss_h[2] + tg_ss_h[3];
        float tm = tg_ss_m[0] + tg_ss_m[1] + tg_ss_m[2] + tg_ss_m[3];
        tg_inv_h = rsqrt(th / float(d) + p.eps);
        tg_inv_m = rsqrt(tm / float(d) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint r = tg_id * 4u + simd_id;
    if (r >= p.rank) return;
    float inv_h = tg_inv_h;
    float inv_m = tg_inv_m;

    device const half4* row_h4 = (device const half4*)(w_down + r * (2u * d));
    device const half4* row_m4 = (device const half4*)(w_down + r * (2u * d) + d);
    float acc_h = 0.0f;
    float acc_m = 0.0f;
    for (uint j = lane; j < d4; j += 32u) {
        acc_h += float(dot(row_h4[j], half4(h4[j])));
        acc_m += float(dot(row_m4[j], half4(m4[j])));
    }
    float z_r = simd_sum(acc_h) * inv_h + simd_sum(acc_m) * inv_m;
    if (lane == 0u) {
        z_out[r] = z_r;
    }
}

// Pass 2 (`loop_ctrl_apply_f16`): 4 lanes/channel (32 channels/TG -> 72 TGs),
// 100% coalesced reads across w_forget/w_gain, and in-place update on `h`.
kernel void loop_ctrl_apply_f16(
    device float*       h        [[buffer(0)]],
    device const float* m        [[buffer(1)]],
    device const float* z_in     [[buffer(2)]], // (rank,)
    device const half*  w_forget [[buffer(3)]], // (d_model, rank) in f16
    device const half*  w_gain   [[buffer(4)]], // (d_model, rank) in f16
    constant LoopCtrlParams& p   [[buffer(5)]],
    uint tg_id                   [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    threadgroup half tg_z[64];
    if (tid < p.rank) {
        tg_z[tid] = half(z_in[tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ch = tg_id * 32u + simd_id * 8u + (lane >> 2);
    if (ch >= p.d_model) return;
    uint sub_lane = lane & 3u;
    uint r4 = p.rank >> 2;
    device const half4* f4 = (device const half4*)(w_forget + ch * p.rank);
    device const half4* g4 = (device const half4*)(w_gain + ch * p.rank);

    float f_dot = 0.0f;
    float g_dot = 0.0f;
    for (uint k = sub_lane; k < r4; k += 4u) {
        half4 zv = half4(tg_z[k * 4u], tg_z[k * 4u + 1u], tg_z[k * 4u + 2u], tg_z[k * 4u + 3u]);
        f_dot += float(dot(f4[k], zv));
        g_dot += float(dot(g4[k], zv));
    }
    f_dot += simd_shuffle_xor(f_dot, 1u);
    f_dot += simd_shuffle_xor(f_dot, 2u);
    g_dot += simd_shuffle_xor(g_dot, 1u);
    g_dot += simd_shuffle_xor(g_dot, 2u);

    if (sub_lane == 0u) {
        h[ch] = (1.0f - tanh(f_dot)) * h[ch] + tanh(g_dot) * m[ch];
    }
}

// ============================================================================
// Step 3: Batched / Chunked Metal Prefill Kernels (MAX_PREFILL_CHUNK = 32)
//   - Token-major activation layout: [T, dim]
//   - Bank layout: [n_blocks, T, d_model] (contiguous T*d_model per block)
//   - 4-token-tiled quantized GEMM (dequantizes each weight block ONCE for 4 tokens)
//   - Zero-readback GPU expert-grouped MoE (buckets 128 experts in 1 TG, reads
//     each active expert's weights ONCE per 4 assigned tokens)
//   - Single-dispatch causal 4-tap short convolutions & causal online-softmax attention
// ============================================================================

struct BatchEmbedParams {
    uint t_len;
    uint d_model;
    uint row_bytes;
    uint _pad;
};

// Grid: (d_model / 256, T, 1), TG: (128, 1, 1)
kernel void embed_lookup_batch_iq4_xs(
    device const uchar*    w         [[buffer(0)]],
    device const uint*     token_ids [[buffer(1)]],
    device float*          out       [[buffer(2)]],
    device const IqGrids&  grids     [[buffer(3)]],
    constant BatchEmbedParams& p     [[buffer(4)]],
    uint2 tg_id                      [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    uint b = tg_id.x;
    uint t = tg_id.y;
    if ((b << 8) >= p.d_model || t >= p.t_len) return;
    uint token_id = token_ids[t];
    device const uchar* row_ptr = w + uint64_t(token_id) * uint64_t(p.row_bytes);
    device const uchar* blk = row_ptr + b * 136u;
    float d = load_f16_aligned(blk);
    uint16_t scales_h = load_u16_aligned(blk + 2u);

    uint ib = tid >> 4;
    uint j  = tid & 15u;
    uint lo = (blk[4u + (ib >> 1)] >> (4u * (ib & 1u))) & 0x0fu;
    uint hi = (scales_h >> (2u * ib)) & 0x03u;
    float dl = d * float(int(lo | (hi << 4)) - 32);

    uchar qv = blk[8u + (ib << 4) + j];
    uint base = t * p.d_model + (b << 8) + (ib << 5);
    out[base + j]       = dl * float(grids.kvalues_iq4nl[qv & 0x0fu]);
    out[base + j + 16u] = dl * float(grids.kvalues_iq4nl[qv >> 4]);
}

struct BatchRmsNormParams {
    uint  n;
    uint  t_len;
    float eps;
    uint  _pad;
};

// Grid: (T, 1, 1), TG: (256, 1, 1)
kernel void rmsnorm_batch_f32(
    device const float* x          [[buffer(0)]],
    device const float* weight     [[buffer(1)]],
    device float*       out        [[buffer(2)]],
    constant BatchRmsNormParams& p [[buffer(3)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    if (tg_id >= p.t_len) return;
    threadgroup float tg_sum[8];
    uint n4 = p.n >> 2;
    device const float4* x4 = (device const float4*)(x + tg_id * p.n);
    device const float4* w4 = (device const float4*)weight;
    device float4* o4 = (device float4*)(out + tg_id * p.n);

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

struct BatchSconvParams {
    uint channels;
    uint kernel_size; // 4
    uint n_kv_heads;
    uint head_dim;
    uint t_len;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

// Grid: (ceil(channels / 256), 1, 1), TG: (256, 1, 1)
// Processes all T tokens sequentially per channel in registers; bit-identical to T decode calls.
kernel void static_sconv_batch_f32(
    device const float* x        [[buffer(0)]],
    device const float* weight   [[buffer(1)]],
    device float*       hist     [[buffer(2)]],
    device float*       out      [[buffer(3)]],
    constant BatchSconvParams& p [[buffer(4)]],
    uint c                       [[thread_position_in_grid]]
) {
    if (c >= p.channels) return;
    uint k = p.kernel_size;
    float inv_scale = rsqrt(float(k + 1u));
    device const float* w = weight + c * k;
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];

    float h0 = hist[0u * p.channels + c];
    float h1 = hist[1u * p.channels + c];
    float h2 = hist[2u * p.channels + c];

    for (uint t = 0u; t < p.t_len; ++t) {
        float xc = x[t * p.channels + c];
        float acc = w0 * h0 + w1 * h1 + w2 * h2 + w3 * xc;
        out[t * p.channels + c] = (xc + acc) * inv_scale;
        h0 = h1;
        h1 = h2;
        h2 = xc;
    }

    hist[0u * p.channels + c] = h0;
    hist[1u * p.channels + c] = h1;
    hist[2u * p.channels + c] = h2;
}

// Grid: (ceil(channels / 256), 1, 1), TG: (256, 1, 1)
kernel void dynamic_sconv_batch_f32(
    device const float* x        [[buffer(0)]],
    device const float* static_w [[buffer(1)]],
    device const float* dyn_w    [[buffer(2)]], // [T, n_kv_heads * 4]
    device float*       hist     [[buffer(3)]],
    device float*       out      [[buffer(4)]],
    constant BatchSconvParams& p [[buffer(5)]],
    uint c                       [[thread_position_in_grid]]
) {
    if (c >= p.channels) return;
    uint k = p.kernel_size;
    uint h = c / p.head_dim;
    uint dyn_stride = p.n_kv_heads * k;
    float inv_scale = rsqrt(float(2u * k + 1u));

    device const float* sw = static_w + c * k;
    float sw0 = sw[0], sw1 = sw[1], sw2 = sw[2], sw3 = sw[3];

    float h0 = hist[0u * p.channels + c];
    float h1 = hist[1u * p.channels + c];
    float h2 = hist[2u * p.channels + c];

    for (uint t = 0u; t < p.t_len; ++t) {
        float xc = x[t * p.channels + c];
        device const float* dw = dyn_w + t * dyn_stride + h * k;
        float acc = (sw3 + dw[0]) * xc
                  + (sw2 + dw[1]) * h2
                  + (sw1 + dw[2]) * h1
                  + (sw0 + dw[3]) * h0;
        out[t * p.channels + c] = (xc + acc) * inv_scale;
        h0 = h1;
        h1 = h2;
        h2 = xc;
    }

    hist[0u * p.channels + c] = h0;
    hist[1u * p.channels + c] = h1;
    hist[2u * p.channels + c] = h2;
}

struct BatchAttnResParams {
    uint  d_model;
    uint  count;
    uint  t_len;
    float eps;
};

// Grid: (T, 1, 1), TG: (256, 1, 1)
// Bank is laid out as [count, T, d_model].
kernel void attn_res_mix_batch_f32(
    device const float* bank        [[buffer(0)]],
    device const float* query       [[buffer(1)]],
    device float*       out         [[buffer(2)]],
    constant BatchAttnResParams& p  [[buffer(3)]],
    uint tg_id                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint t = tg_id;
    if (t >= p.t_len) return;
    threadgroup float tg_ss[8];
    threadgroup float tg_dot[8];
    threadgroup float tg_inv_rms[8];
    threadgroup float tg_weights[8];

    float inv_sqrt_d = rsqrt(float(p.d_model));
    uint count = p.count;
    uint d4 = p.d_model >> 2;
    uint block_stride = p.t_len * p.d_model;
    device const float4* q4 = (device const float4*)query;
    device float4* o4 = (device float4*)(out + t * p.d_model);

    for (uint k = 0u; k < count; ++k) {
        device const float4* entry4 = (device const float4*)(bank + k * block_stride + t * p.d_model);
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

    if (tid == 0u) {
        float max_v = -INFINITY;
        for (uint k = 0u; k < count; ++k) max_v = max(max_v, tg_weights[k]);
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

    for (uint i = tid; i < d4; i += 256u) {
        float4 acc = float4(0.0f);
        for (uint k = 0u; k < count; ++k) {
            device const float4* entry4 = (device const float4*)(bank + k * block_stride + t * p.d_model);
            acc = fma(tg_weights[k], entry4[i], acc);
        }
        o4[i] = acc;
    }
}

struct BatchLoopCtrlParams {
    uint  d_model;
    uint  rank;
    uint  t_len;
    float eps;
};

// Grid: (ceil(rank / 4), T, 1), TG: (128, 1, 1)
kernel void loop_ctrl_down_batch_f16(
    device const float* h            [[buffer(0)]],
    device const float* m            [[buffer(1)]],
    device const half*  w_down       [[buffer(2)]],
    device float*       z_out        [[buffer(3)]],
    constant BatchLoopCtrlParams& p  [[buffer(4)]],
    uint2 tg_id                      [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint t = tg_id.y;
    if (t >= p.t_len) return;
    threadgroup float tg_ss_h[4];
    threadgroup float tg_ss_m[4];
    threadgroup float tg_inv_h;
    threadgroup float tg_inv_m;

    uint d = p.d_model;
    uint d4 = d >> 2;
    device const float4* h4 = (device const float4*)(h + t * d);
    device const float4* m4 = (device const float4*)(m + t * d);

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

    uint r = tg_id.x * 4u + simd_id;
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
        z_out[t * p.rank + r] = z_r;
    }
}

// Grid: (ceil(d_model / 32), T, 1), TG: (128, 1, 1)
kernel void loop_ctrl_apply_batch_f16(
    device float*       h            [[buffer(0)]],
    device const float* m            [[buffer(1)]],
    device const float* z_in         [[buffer(2)]],
    device const half*  w_forget     [[buffer(3)]],
    device const half*  w_gain       [[buffer(4)]],
    constant BatchLoopCtrlParams& p  [[buffer(5)]],
    uint2 tg_id                      [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint t = tg_id.y;
    if (t >= p.t_len) return;
    threadgroup half tg_z[64];
    if (tid < p.rank) {
        tg_z[tid] = half(z_in[t * p.rank + tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ch = tg_id.x * 32u + simd_id * 8u + (lane >> 2);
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
        uint idx = t * p.d_model + ch;
        h[idx] = (1.0f - tanh(f_dot)) * h[idx] + tanh(g_dot) * m[idx];
    }
}

// ============================================================================
// 4-Token-Tiled Quantized GEMM Helpers: dequantize weight block ONCE for 4 tokens
// ============================================================================

inline float4 dot_t4_f32(
    device const uchar* row,
    device const float* x0, device const float* x1, device const float* x2, device const float* x3,
    uint n_in, uint lane
) {
    device const float4* w4 = (device const float4*)row;
    device const float4* a0 = (device const float4*)x0;
    device const float4* a1 = (device const float4*)x1;
    device const float4* a2 = (device const float4*)x2;
    device const float4* a3 = (device const float4*)x3;
    uint n4 = n_in >> 2;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint i = lane; i < n4; i += 32u) {
        float4 wv = w4[i];
        s0 += dot(wv, a0[i]);
        s1 += dot(wv, a1[i]);
        s2 += dot(wv, a2[i]);
        s3 += dot(wv, a3[i]);
    }
    return float4(simd_sum(s0), simd_sum(s1), simd_sum(s2), simd_sum(s3));
}

inline float4 dot_t4_f16(
    device const uchar* row,
    device const float* x0, device const float* x1, device const float* x2, device const float* x3,
    uint n_in, uint lane
) {
    device const half4* w4 = (device const half4*)row;
    device const float4* a0 = (device const float4*)x0;
    device const float4* a1 = (device const float4*)x1;
    device const float4* a2 = (device const float4*)x2;
    device const float4* a3 = (device const float4*)x3;
    uint n4 = n_in >> 2;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint i = lane; i < n4; i += 32u) {
        half4 wv = w4[i];
        s0 += float(dot(wv, half4(a0[i])));
        s1 += float(dot(wv, half4(a1[i])));
        s2 += float(dot(wv, half4(a2[i])));
        s3 += float(dot(wv, half4(a3[i])));
    }
    return float4(simd_sum(s0), simd_sum(s1), simd_sum(s2), simd_sum(s3));
}

inline float4 dot_t4_bf16(
    device const uchar* row,
    device const float* x0, device const float* x1, device const float* x2, device const float* x3,
    uint n_in, uint lane
) {
    device const ushort4* w4 = (device const ushort4*)row;
    device const float4* a0 = (device const float4*)x0;
    device const float4* a1 = (device const float4*)x1;
    device const float4* a2 = (device const float4*)x2;
    device const float4* a3 = (device const float4*)x3;
    uint n4 = n_in >> 2;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint i = lane; i < n4; i += 32u) {
        ushort4 u = w4[i];
        float4 wf = float4(bf16_bits_to_f32(u.x), bf16_bits_to_f32(u.y), bf16_bits_to_f32(u.z), bf16_bits_to_f32(u.w));
        s0 += dot(wf, a0[i]);
        s1 += dot(wf, a1[i]);
        s2 += dot(wf, a2[i]);
        s3 += dot(wf, a3[i]);
    }
    return float4(simd_sum(s0), simd_sum(s1), simd_sum(s2), simd_sum(s3));
}

inline float4 dot_t4_q8_0(
    device const uchar* row,
    device const float* x0, device const float* x1, device const float* x2, device const float* x3,
    uint n_in, uint lane
) {
    uint nb = n_in >> 5;
    uint q4 = (lane & 7u) << 2;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint b = (lane >> 3); b < nb; b += 4u) {
        device const uchar* blk = row + b * 34u;
        float d = load_f16_aligned(blk);
        half4 w = half4(as_type<char4>(load_u32_2aligned(blk + 2u + q4)));
        uint off = (b << 5) + q4;
        s0 = fma(d, float(dot(w, half4(*(device const float4*)(x0 + off)))), s0);
        s1 = fma(d, float(dot(w, half4(*(device const float4*)(x1 + off)))), s1);
        s2 = fma(d, float(dot(w, half4(*(device const float4*)(x2 + off)))), s2);
        s3 = fma(d, float(dot(w, half4(*(device const float4*)(x3 + off)))), s3);
    }
    return float4(simd_sum(s0), simd_sum(s1), simd_sum(s2), simd_sum(s3));
}

inline float4 dot_t4_q2_0(
    device const uchar* row,
    device const float* x0, device const float* x1, device const float* x2, device const float* x3,
    uint n_in, uint lane
) {
    uint nb = n_in >> 6;
    uint sub = lane & 7u;
    uint byte_off = sub << 1;
    uint w_off = sub << 3;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint b = (lane >> 3); b < nb; b += 4u) {
        device const uchar* blk = row + b * 18u;
        float d = load_f16_aligned(blk);
        uint16_t p16 = load_u16_aligned(blk + 2u + byte_off);
        uchar p0 = uchar(p16 & 0xffu);
        uchar p1 = uchar(p16 >> 8);
        half4 q0 = half4(uchar4(p0 & 3u, (p0 >> 2) & 3u, (p0 >> 4) & 3u, p0 >> 6)) - half4(1.0h);
        half4 q1 = half4(uchar4(p1 & 3u, (p1 >> 2) & 3u, (p1 >> 4) & 3u, p1 >> 6)) - half4(1.0h);
        uint xb = (b << 6) + w_off;
        s0 = fma(d, float(dot(q0, half4(*(device const float4*)(x0 + xb))) + dot(q1, half4(*(device const float4*)(x0 + xb + 4u)))), s0);
        s1 = fma(d, float(dot(q0, half4(*(device const float4*)(x1 + xb))) + dot(q1, half4(*(device const float4*)(x1 + xb + 4u)))), s1);
        s2 = fma(d, float(dot(q0, half4(*(device const float4*)(x2 + xb))) + dot(q1, half4(*(device const float4*)(x2 + xb + 4u)))), s2);
        s3 = fma(d, float(dot(q0, half4(*(device const float4*)(x3 + xb))) + dot(q1, half4(*(device const float4*)(x3 + xb + 4u)))), s3);
    }
    return float4(simd_sum(s0), simd_sum(s1), simd_sum(s2), simd_sum(s3));
}

inline float4 dot_t4_nvfp4(
    device const uchar* row,
    device const float* x0, device const float* x1, device const float* x2, device const float* x3,
    uint n_in, uint lane, device const IqGrids& grids
) {
    uint nb = n_in >> 6;
    uint s = lane >> 3;
    uint j = lane & 7u;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        device const uchar* blk = row + b * 36u;
        float sc = ue4m3_to_f32_half(blk[s]);
        uchar q = blk[4u + s * 8u + j];
        float w0 = float(grids.kvalues_fp4[q & 0x0fu]);
        float w1 = float(grids.kvalues_fp4[q >> 4]);
        uint base = (b << 6) + (s << 4) + j;
        s0 = fma(sc, fma(w0, x0[base], w1 * x0[base + 8u]), s0);
        s1 = fma(sc, fma(w0, x1[base], w1 * x1[base + 8u]), s1);
        s2 = fma(sc, fma(w0, x2[base], w1 * x2[base + 8u]), s2);
        s3 = fma(sc, fma(w0, x3[base], w1 * x3[base + 8u]), s3);
    }
    return float4(simd_sum(s0), simd_sum(s1), simd_sum(s2), simd_sum(s3));
}

inline float4 dot_t4_q4_k(
    device const uchar* row,
    device const float* x0, device const float* x1, device const float* x2, device const float* x3,
    uint n_in, uint lane
) {
    uint nb = n_in >> 8;
    uint chunk = lane >> 3;
    uint is = chunk << 1;
    uint l_start = (lane & 7u) << 2;
    uint j = chunk << 6;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        device const uchar* blk = row + b * 144u;
        float d = load_f16_aligned(blk);
        float dmin = load_f16_aligned(blk + 2u);
        uint sc1, m1, sc2, m2;
        get_scale_min_k4(is, blk + 4u, sc1, m1);
        get_scale_min_k4(is + 1u, blk + 4u, sc2, m2);
        uchar4 q = as_type<uchar4>(load_u32_2aligned(blk + 16u + (j >> 1) + l_start));
        half4 lo = half4(q & uchar4(0x0fu));
        half4 hi = half4(q >> uchar4(4u));
        float ds1 = d * float(sc1), dm1 = -(dmin * float(m1));
        float ds2 = d * float(sc2), dm2 = -(dmin * float(m2));
        uint xb = (b << 8) + j + l_start;

        float4 a0 = *(device const float4*)(x0 + xb), b0 = *(device const float4*)(x0 + xb + 32u);
        s0 += fma(ds1, float(dot(lo, half4(a0))), dm1 * ((a0.x + a0.y) + (a0.z + a0.w)))
            + fma(ds2, float(dot(hi, half4(b0))), dm2 * ((b0.x + b0.y) + (b0.z + b0.w)));

        float4 a1 = *(device const float4*)(x1 + xb), b1 = *(device const float4*)(x1 + xb + 32u);
        s1 += fma(ds1, float(dot(lo, half4(a1))), dm1 * ((a1.x + a1.y) + (a1.z + a1.w)))
            + fma(ds2, float(dot(hi, half4(b1))), dm2 * ((b1.x + b1.y) + (b1.z + b1.w)));

        float4 a2 = *(device const float4*)(x2 + xb), b2 = *(device const float4*)(x2 + xb + 32u);
        s2 += fma(ds1, float(dot(lo, half4(a2))), dm1 * ((a2.x + a2.y) + (a2.z + a2.w)))
            + fma(ds2, float(dot(hi, half4(b2))), dm2 * ((b2.x + b2.y) + (b2.z + b2.w)));

        float4 a3 = *(device const float4*)(x3 + xb), b3 = *(device const float4*)(x3 + xb + 32u);
        s3 += fma(ds1, float(dot(lo, half4(a3))), dm1 * ((a3.x + a3.y) + (a3.z + a3.w)))
            + fma(ds2, float(dot(hi, half4(b3))), dm2 * ((b3.x + b3.y) + (b3.z + b3.w)));
    }
    return float4(simd_sum(s0), simd_sum(s1), simd_sum(s2), simd_sum(s3));
}

inline float4 dot_t4_q5_k(
    device const uchar* row,
    device const float* x0, device const float* x1, device const float* x2, device const float* x3,
    uint n_in, uint lane
) {
    uint nb = n_in >> 8;
    uint chunk = lane >> 3;
    uint is = chunk << 1;
    uint l_start = (lane & 7u) << 2;
    uint j = chunk << 6;
    uchar u1 = uchar(1u << (chunk << 1));
    uchar u2 = uchar(2u << (chunk << 1));
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        device const uchar* blk = row + b * 176u;
        float d = load_f16_aligned(blk);
        float dmin = load_f16_aligned(blk + 2u);
        uint sc1, m1, sc2, m2;
        get_scale_min_k4(is, blk + 4u, sc1, m1);
        get_scale_min_k4(is + 1u, blk + 4u, sc2, m2);
        uchar4 q = as_type<uchar4>(load_u32_2aligned(blk + 48u + (j >> 1) + l_start));
        uchar4 h = as_type<uchar4>(load_u32_2aligned(blk + 16u + l_start));
        uchar4 hi1 = select(uchar4(0u), uchar4(16u), (h & uchar4(u1)) != uchar4(0u));
        uchar4 hi2 = select(uchar4(0u), uchar4(16u), (h & uchar4(u2)) != uchar4(0u));
        half4 lo = half4((q & uchar4(0x0fu)) + hi1);
        half4 hi = half4((q >> uchar4(4u)) + hi2);
        float ds1 = d * float(sc1), dm1 = -(dmin * float(m1));
        float ds2 = d * float(sc2), dm2 = -(dmin * float(m2));
        uint xb = (b << 8) + j + l_start;

        float4 a0 = *(device const float4*)(x0 + xb), b0 = *(device const float4*)(x0 + xb + 32u);
        s0 += fma(ds1, float(dot(lo, half4(a0))), dm1 * ((a0.x + a0.y) + (a0.z + a0.w)))
            + fma(ds2, float(dot(hi, half4(b0))), dm2 * ((b0.x + b0.y) + (b0.z + b0.w)));

        float4 a1 = *(device const float4*)(x1 + xb), b1 = *(device const float4*)(x1 + xb + 32u);
        s1 += fma(ds1, float(dot(lo, half4(a1))), dm1 * ((a1.x + a1.y) + (a1.z + a1.w)))
            + fma(ds2, float(dot(hi, half4(b1))), dm2 * ((b1.x + b1.y) + (b1.z + b1.w)));

        float4 a2 = *(device const float4*)(x2 + xb), b2 = *(device const float4*)(x2 + xb + 32u);
        s2 += fma(ds1, float(dot(lo, half4(a2))), dm1 * ((a2.x + a2.y) + (a2.z + a2.w)))
            + fma(ds2, float(dot(hi, half4(b2))), dm2 * ((b2.x + b2.y) + (b2.z + b2.w)));

        float4 a3 = *(device const float4*)(x3 + xb), b3 = *(device const float4*)(x3 + xb + 32u);
        s3 += fma(ds1, float(dot(lo, half4(a3))), dm1 * ((a3.x + a3.y) + (a3.z + a3.w)))
            + fma(ds2, float(dot(hi, half4(b3))), dm2 * ((b3.x + b3.y) + (b3.z + b3.w)));
    }
    return float4(simd_sum(s0), simd_sum(s1), simd_sum(s2), simd_sum(s3));
}

inline float4 dot_t4_q6_k(
    device const uchar* row,
    device const float* x0, device const float* x1, device const float* x2, device const float* x3,
    uint n_in, uint lane
) {
    uint nb = n_in >> 8;
    uint half_idx = lane >> 4;
    uint l_start = (lane & 15u) << 1;
    uint is = l_start >> 4;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        device const uchar* blk = row + b * 210u;
        device const uchar* ql_h = blk + half_idx * 64u + l_start;
        device const uchar* qh_h = blk + 128u + half_idx * 32u + l_start;
        device const uchar* sc_h = blk + 192u + half_idx * 8u;
        float d = load_f16_aligned(blk + 208u);

        uchar qha = qh_h[0], qhb = qh_h[1];
        uchar la0 = ql_h[0], lb0 = ql_h[1];
        uchar la1 = ql_h[32], lb1 = ql_h[33];

        half2 q1 = half2(int((la0 & 0x0fu) | (((qha >> 0) & 3u) << 4)) - 32,
                         int((lb0 & 0x0fu) | (((qhb >> 0) & 3u) << 4)) - 32);
        half2 q2 = half2(int((la1 & 0x0fu) | (((qha >> 2) & 3u) << 4)) - 32,
                         int((lb1 & 0x0fu) | (((qhb >> 2) & 3u) << 4)) - 32);
        half2 q3 = half2(int((la0 >> 4)    | (((qha >> 4) & 3u) << 4)) - 32,
                         int((lb0 >> 4)    | (((qhb >> 4) & 3u) << 4)) - 32);
        half2 q4 = half2(int((la1 >> 4)    | (((qha >> 6) & 3u) << 4)) - 32,
                         int((lb1 >> 4)    | (((qhb >> 6) & 3u) << 4)) - 32);
        float c0 = float(int8_t(sc_h[is]));
        float c1 = float(int8_t(sc_h[is + 2u]));
        float c2 = float(int8_t(sc_h[is + 4u]));
        float c3 = float(int8_t(sc_h[is + 6u]));

        uint xb = (b << 8) + (half_idx << 7) + l_start;
        s0 += d * (c0 * float(dot(q1, half2(*(device const float2*)(x0 + xb))))
                 + c1 * float(dot(q2, half2(*(device const float2*)(x0 + xb + 32u))))
                 + c2 * float(dot(q3, half2(*(device const float2*)(x0 + xb + 64u))))
                 + c3 * float(dot(q4, half2(*(device const float2*)(x0 + xb + 96u)))));
        s1 += d * (c0 * float(dot(q1, half2(*(device const float2*)(x1 + xb))))
                 + c1 * float(dot(q2, half2(*(device const float2*)(x1 + xb + 32u))))
                 + c2 * float(dot(q3, half2(*(device const float2*)(x1 + xb + 64u))))
                 + c3 * float(dot(q4, half2(*(device const float2*)(x1 + xb + 96u)))));
        s2 += d * (c0 * float(dot(q1, half2(*(device const float2*)(x2 + xb))))
                 + c1 * float(dot(q2, half2(*(device const float2*)(x2 + xb + 32u))))
                 + c2 * float(dot(q3, half2(*(device const float2*)(x2 + xb + 64u))))
                 + c3 * float(dot(q4, half2(*(device const float2*)(x2 + xb + 96u)))));
        s3 += d * (c0 * float(dot(q1, half2(*(device const float2*)(x3 + xb))))
                 + c1 * float(dot(q2, half2(*(device const float2*)(x3 + xb + 32u))))
                 + c2 * float(dot(q3, half2(*(device const float2*)(x3 + xb + 64u))))
                 + c3 * float(dot(q4, half2(*(device const float2*)(x3 + xb + 96u)))));
    }
    return float4(simd_sum(s0), simd_sum(s1), simd_sum(s2), simd_sum(s3));
}

inline float4 dot_t4_iq4_xs(
    device const uchar* row,
    device const float* x0, device const float* x1, device const float* x2, device const float* x3,
    uint n_in, uint lane, device const IqGrids& grids
) {
    uint nb = n_in >> 8;
    uint ib = lane >> 2;
    uint j_start = (lane & 3u) << 2;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        device const uchar* blk = row + b * 136u;
        float d = load_f16_aligned(blk);
        uint16_t scales_h = load_u16_aligned(blk + 2u);
        uint lo = (blk[4u + (ib >> 1)] >> (4u * (ib & 1u))) & 0x0fu;
        uint hi = (scales_h >> (2u * ib)) & 0x03u;
        float dl = d * float(int(lo | (hi << 4)) - 32);
        device const uchar* q = blk + 8u + (ib << 4) + j_start;
        uchar q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3];
        half4 w0 = half4(grids.kvalues_iq4nl[q0 & 0x0fu], grids.kvalues_iq4nl[q1 & 0x0fu],
                         grids.kvalues_iq4nl[q2 & 0x0fu], grids.kvalues_iq4nl[q3 & 0x0fu]);
        half4 w1 = half4(grids.kvalues_iq4nl[q0 >> 4], grids.kvalues_iq4nl[q1 >> 4],
                         grids.kvalues_iq4nl[q2 >> 4], grids.kvalues_iq4nl[q3 >> 4]);
        uint xb = (b << 8) + (ib << 5) + j_start;
        s0 += dl * float(dot(w0, half4(*(device const float4*)(x0 + xb))) + dot(w1, half4(*(device const float4*)(x0 + xb + 16u))));
        s1 += dl * float(dot(w0, half4(*(device const float4*)(x1 + xb))) + dot(w1, half4(*(device const float4*)(x1 + xb + 16u))));
        s2 += dl * float(dot(w0, half4(*(device const float4*)(x2 + xb))) + dot(w1, half4(*(device const float4*)(x2 + xb + 16u))));
        s3 += dl * float(dot(w0, half4(*(device const float4*)(x3 + xb))) + dot(w1, half4(*(device const float4*)(x3 + xb + 16u))));
    }
    return float4(simd_sum(s0), simd_sum(s1), simd_sum(s2), simd_sum(s3));
}

inline float4 dot_t4_iq3_xxs(
    device const uchar* row,
    device const float* x0, device const float* x1, device const float* x2, device const float* x3,
    uint n_in, uint lane, device const IqGrids& grids
) {
    uint nb = n_in >> 8;
    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        device const uchar* blk = row + b * 98u;
        float d = load_f16_aligned(blk);
        uint32_t aux32 = load_u32_2aligned(blk + 66u + ib32 * 4u);
        float db = d * (0.5f + float(aux32 >> 28)) * 0.5f;
        uint8_t signs = ksign_7to8((aux32 >> (7u * l)) & 127u);
        device const uchar* qs = blk + 2u + ib32 * 8u;
        uint32_t g1 = grids.iq3xxs_grid[qs[2u * l]];
        uint32_t g2 = grids.iq3xxs_grid[qs[2u * l + 1u]];
        uint xb = (b << 8) + (ib32 << 5) + (l << 3);
        s0 = fma(db, dot_grid8_signed_h(g1, g2, signs, half4(*(device const float4*)(x0 + xb)), half4(*(device const float4*)(x0 + xb + 4u))), s0);
        s1 = fma(db, dot_grid8_signed_h(g1, g2, signs, half4(*(device const float4*)(x1 + xb)), half4(*(device const float4*)(x1 + xb + 4u))), s1);
        s2 = fma(db, dot_grid8_signed_h(g1, g2, signs, half4(*(device const float4*)(x2 + xb)), half4(*(device const float4*)(x2 + xb + 4u))), s2);
        s3 = fma(db, dot_grid8_signed_h(g1, g2, signs, half4(*(device const float4*)(x3 + xb)), half4(*(device const float4*)(x3 + xb + 4u))), s3);
    }
    return float4(simd_sum(s0), simd_sum(s1), simd_sum(s2), simd_sum(s3));
}

inline float4 dot_t4_iq2_xxs(
    device const uchar* row,
    device const float* x0, device const float* x1, device const float* x2, device const float* x3,
    uint n_in, uint lane, device const IqGrids& grids
) {
    uint nb = n_in >> 8;
    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        device const uchar* blk = row + b * 66u;
        float d = load_f16_aligned(blk);
        device const uchar* qs = blk + 2u + ib32 * 8u;
        uint32_t aux = load_u32_2aligned(qs + 4u);
        float db = d * (0.5f + float(aux >> 28)) * 0.25f;
        uint64_t g = grids.iq2xxs_grid[qs[l]];
        uint32_t glo = uint32_t(g), ghi = uint32_t(g >> 32);
        uint8_t signs = ksign_7to8((aux >> (7u * l)) & 127u);
        uint xb = (b << 8) + (ib32 << 5) + (l << 3);
        s0 = fma(db, dot_grid8_signed_h(glo, ghi, signs, half4(*(device const float4*)(x0 + xb)), half4(*(device const float4*)(x0 + xb + 4u))), s0);
        s1 = fma(db, dot_grid8_signed_h(glo, ghi, signs, half4(*(device const float4*)(x1 + xb)), half4(*(device const float4*)(x1 + xb + 4u))), s1);
        s2 = fma(db, dot_grid8_signed_h(glo, ghi, signs, half4(*(device const float4*)(x2 + xb)), half4(*(device const float4*)(x2 + xb + 4u))), s2);
        s3 = fma(db, dot_grid8_signed_h(glo, ghi, signs, half4(*(device const float4*)(x3 + xb)), half4(*(device const float4*)(x3 + xb + 4u))), s3);
    }
    return float4(simd_sum(s0), simd_sum(s1), simd_sum(s2), simd_sum(s3));
}

inline float4 dot_t4_iq2_xs(
    device const uchar* row,
    device const float* x0, device const float* x1, device const float* x2, device const float* x3,
    uint n_in, uint lane, device const IqGrids& grids
) {
    uint nb = n_in >> 8;
    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    uint q_off = 2u + (4u * ib32 + l) * 2u;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        device const uchar* blk = row + b * 74u;
        float d = load_f16_aligned(blk);
        uchar sc = blk[66u + ib32];
        float dl = d * (0.5f + float((l < 2u) ? (sc & 0x0fu) : (sc >> 4))) * 0.25f;
        uint16_t q = load_u16_aligned(blk + q_off);
        uint64_t g = grids.iq2xs_grid[q & 511u];
        uint32_t glo = uint32_t(g), ghi = uint32_t(g >> 32);
        uint8_t signs = ksign_7to8(q >> 9);
        uint xb = (b << 8) + (ib32 << 5) + (l << 3);
        s0 = fma(dl, dot_grid8_signed_h(glo, ghi, signs, half4(*(device const float4*)(x0 + xb)), half4(*(device const float4*)(x0 + xb + 4u))), s0);
        s1 = fma(dl, dot_grid8_signed_h(glo, ghi, signs, half4(*(device const float4*)(x1 + xb)), half4(*(device const float4*)(x1 + xb + 4u))), s1);
        s2 = fma(dl, dot_grid8_signed_h(glo, ghi, signs, half4(*(device const float4*)(x2 + xb)), half4(*(device const float4*)(x2 + xb + 4u))), s2);
        s3 = fma(dl, dot_grid8_signed_h(glo, ghi, signs, half4(*(device const float4*)(x3 + xb)), half4(*(device const float4*)(x3 + xb + 4u))), s3);
    }
    return float4(simd_sum(s0), simd_sum(s1), simd_sum(s2), simd_sum(s3));
}

inline float4 dot_t4_iq2_s(
    device const uchar* row,
    device const float* x0, device const float* x1, device const float* x2, device const float* x3,
    uint n_in, uint lane, device const IqGrids& grids
) {
    uint nb = n_in >> 8;
    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    uint q_idx = 2u + ib32 * 4u + l;
    uint s_idx = 34u + ib32 * 4u + l;
    uint hi_shift = 8u - 2u * l;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        device const uchar* blk = row + b * 82u;
        float d = load_f16_aligned(blk);
        uchar sc = blk[74u + ib32];
        float dl = d * (0.5f + float((l < 2u) ? (sc & 0x0fu) : (sc >> 4))) * 0.25f;
        uint64_t g = grids.iq2s_grid[uint(blk[q_idx]) | ((uint(blk[66u + ib32]) << hi_shift) & 0x300u)];
        uint32_t glo = uint32_t(g), ghi = uint32_t(g >> 32);
        uint8_t signs = blk[s_idx];
        uint xb = (b << 8) + (ib32 << 5) + (l << 3);
        s0 = fma(dl, dot_grid8_signed_h(glo, ghi, signs, half4(*(device const float4*)(x0 + xb)), half4(*(device const float4*)(x0 + xb + 4u))), s0);
        s1 = fma(dl, dot_grid8_signed_h(glo, ghi, signs, half4(*(device const float4*)(x1 + xb)), half4(*(device const float4*)(x1 + xb + 4u))), s1);
        s2 = fma(dl, dot_grid8_signed_h(glo, ghi, signs, half4(*(device const float4*)(x2 + xb)), half4(*(device const float4*)(x2 + xb + 4u))), s2);
        s3 = fma(dl, dot_grid8_signed_h(glo, ghi, signs, half4(*(device const float4*)(x3 + xb)), half4(*(device const float4*)(x3 + xb + 4u))), s3);
    }
    return float4(simd_sum(s0), simd_sum(s1), simd_sum(s2), simd_sum(s3));
}

inline float4 dot_t4_iq1_s(
    device const uchar* row,
    device const float* x0, device const float* x1, device const float* x2, device const float* x3,
    uint n_in, uint lane, device const IqGrids& grids
) {
    uint nb = n_in >> 8;
    uint ib = lane >> 2;
    uint l = lane & 3u;
    uint qh_off = 34u + ib * 2u;
    uint qs_off = 2u + ib * 4u + l;
    uint qh_shift = 3u * l;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        device const uchar* blk = row + b * 50u;
        float d = load_f16_aligned(blk);
        uint16_t qh = load_u16_aligned(blk + qh_off);
        float dl = d * float(2u * ((qh >> 12) & 7u) + 1u);
        float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
        uint64_t g = grids.iq1s_grid[uint(blk[qs_off]) | (((uint(qh) >> qh_shift) & 7u) << 8)];
        half4 gv0 = half4(as_type<char4>(uint32_t(g)));
        half4 gv1 = half4(as_type<char4>(uint32_t(g >> 32)));
        uint xb = (b << 8) + (ib << 5) + (l << 3);

        float4 a0 = *(device const float4*)(x0 + xb), b0 = *(device const float4*)(x0 + xb + 4u);
        s0 += dl * fma(delta, (a0.x + a0.y) + (a0.z + a0.w) + (b0.x + b0.y) + (b0.z + b0.w), float(dot(gv0, half4(a0)) + dot(gv1, half4(b0))));

        float4 a1 = *(device const float4*)(x1 + xb), b1 = *(device const float4*)(x1 + xb + 4u);
        s1 += dl * fma(delta, (a1.x + a1.y) + (a1.z + a1.w) + (b1.x + b1.y) + (b1.z + b1.w), float(dot(gv0, half4(a1)) + dot(gv1, half4(b1))));

        float4 a2 = *(device const float4*)(x2 + xb), b2 = *(device const float4*)(x2 + xb + 4u);
        s2 += dl * fma(delta, (a2.x + a2.y) + (a2.z + a2.w) + (b2.x + b2.y) + (b2.z + b2.w), float(dot(gv0, half4(a2)) + dot(gv1, half4(b2))));

        float4 a3 = *(device const float4*)(x3 + xb), b3 = *(device const float4*)(x3 + xb + 4u);
        s3 += dl * fma(delta, (a3.x + a3.y) + (a3.z + a3.w) + (b3.x + b3.y) + (b3.z + b3.w), float(dot(gv0, half4(a3)) + dot(gv1, half4(b3))));
    }
    return float4(simd_sum(s0), simd_sum(s1), simd_sum(s2), simd_sum(s3));
}

struct GemmParams {
    uint n_in;
    uint n_out;
    uint row_bytes;
    uint t_len;
};

// Grid: (ceil(n_out / 4), ceil(T / 4), 1), TG: (128, 1, 1) = 4 SIMDs x 1 row x 4 tokens
#define DEFINE_GEMM_KERNEL(NAME, DOT4T_CALL) \
kernel void NAME( \
    device const uchar*   w     [[buffer(0)]], \
    device const float*   x     [[buffer(1)]], \
    device float*         y     [[buffer(2)]], \
    device const IqGrids& grids [[buffer(3)]], \
    constant GemmParams&  p     [[buffer(4)]], \
    uint2 tg_id                 [[threadgroup_position_in_grid]], \
    uint simd_id                [[simdgroup_index_in_threadgroup]], \
    uint lane                   [[thread_index_in_simdgroup]] \
) { \
    uint row = tg_id.x * 4u + simd_id; \
    uint t0 = tg_id.y * 4u; \
    if (row >= p.n_out || t0 >= p.t_len) return; \
    uint t1 = min(t0 + 1u, p.t_len - 1u); \
    uint t2 = min(t0 + 2u, p.t_len - 1u); \
    uint t3 = min(t0 + 3u, p.t_len - 1u); \
    device const uchar* row_ptr = w + uint64_t(row) * uint64_t(p.row_bytes); \
    device const float* x0 = x + t0 * p.n_in; \
    device const float* x1 = x + t1 * p.n_in; \
    device const float* x2 = x + t2 * p.n_in; \
    device const float* x3 = x + t3 * p.n_in; \
    float4 res = DOT4T_CALL; \
    if (lane == 0u) { \
        y[t0 * p.n_out + row] = res.x; \
        if (t0 + 1u < p.t_len) y[(t0 + 1u) * p.n_out + row] = res.y; \
        if (t0 + 2u < p.t_len) y[(t0 + 2u) * p.n_out + row] = res.z; \
        if (t0 + 3u < p.t_len) y[(t0 + 3u) * p.n_out + row] = res.w; \
    } \
}

DEFINE_GEMM_KERNEL(gemm_f32,     dot_t4_f32(row_ptr, x0, x1, x2, x3, p.n_in, lane))
DEFINE_GEMM_KERNEL(gemm_f16,     dot_t4_f16(row_ptr, x0, x1, x2, x3, p.n_in, lane))
DEFINE_GEMM_KERNEL(gemm_bf16,    dot_t4_bf16(row_ptr, x0, x1, x2, x3, p.n_in, lane))
DEFINE_GEMM_KERNEL(gemm_q8_0,    dot_t4_q8_0(row_ptr, x0, x1, x2, x3, p.n_in, lane))
DEFINE_GEMM_KERNEL(gemm_q2_0,    dot_t4_q2_0(row_ptr, x0, x1, x2, x3, p.n_in, lane))
DEFINE_GEMM_KERNEL(gemm_nvfp4,   dot_t4_nvfp4(row_ptr, x0, x1, x2, x3, p.n_in, lane, grids))
DEFINE_GEMM_KERNEL(gemm_q4_k,    dot_t4_q4_k(row_ptr, x0, x1, x2, x3, p.n_in, lane))
DEFINE_GEMM_KERNEL(gemm_q5_k,    dot_t4_q5_k(row_ptr, x0, x1, x2, x3, p.n_in, lane))
DEFINE_GEMM_KERNEL(gemm_q6_k,    dot_t4_q6_k(row_ptr, x0, x1, x2, x3, p.n_in, lane))
DEFINE_GEMM_KERNEL(gemm_iq4_xs,  dot_t4_iq4_xs(row_ptr, x0, x1, x2, x3, p.n_in, lane, grids))
DEFINE_GEMM_KERNEL(gemm_iq3_xxs, dot_t4_iq3_xxs(row_ptr, x0, x1, x2, x3, p.n_in, lane, grids))
DEFINE_GEMM_KERNEL(gemm_iq2_xxs, dot_t4_iq2_xxs(row_ptr, x0, x1, x2, x3, p.n_in, lane, grids))
DEFINE_GEMM_KERNEL(gemm_iq2_xs,  dot_t4_iq2_xs(row_ptr, x0, x1, x2, x3, p.n_in, lane, grids))
DEFINE_GEMM_KERNEL(gemm_iq2_s,   dot_t4_iq2_s(row_ptr, x0, x1, x2, x3, p.n_in, lane, grids))
DEFINE_GEMM_KERNEL(gemm_iq1_s,   dot_t4_iq1_s(row_ptr, x0, x1, x2, x3, p.n_in, lane, grids))

// ============================================================================
// Zero-Readback GPU Expert-Grouped MoE for Batched Prefill
// ============================================================================

struct BatchMoeRouterParams {
    uint  d_model;
    uint  n_experts;
    uint  top_k;
    uint  t_len;
    float route_scale;
    uint  _pad0;
    uint  _pad1;
    uint  _pad2;
};

// Grid: (ceil(n_experts / 8), T, 1), TG: (128, 1, 1)
kernel void moe_router_scores_batch_f16(
    device const float* x              [[buffer(0)]],
    device const half*  router_w       [[buffer(1)]],
    device float*       router_out     [[buffer(2)]],
    constant BatchMoeRouterParams& p   [[buffer(3)]],
    uint2 tg_id                        [[threadgroup_position_in_grid]],
    uint simd_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    uint t = tg_id.y;
    uint e0 = (tg_id.x * 4u + simd_id) * 2u;
    if (t >= p.t_len || e0 >= p.n_experts) return;
    uint e1 = min(e0 + 1u, p.n_experts - 1u);

    device const float4* x4 = (device const float4*)(x + t * p.d_model);
    device const half4* w0 = (device const half4*)(router_w + e0 * p.d_model);
    device const half4* w1 = (device const half4*)(router_w + e1 * p.d_model);
    uint d4 = p.d_model >> 2;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint i = lane; i < d4; i += 32u) {
        half4 xh = half4(x4[i]);
        acc0 += float(dot(w0[i], xh));
        acc1 += float(dot(w1[i], xh));
    }
    float s0 = simd_sum(acc0);
    float s1 = simd_sum(acc1);
    if (lane == 0u) {
        router_out[t * p.n_experts + e0] = s0;
        if (e0 + 1u < p.n_experts) router_out[t * p.n_experts + e0 + 1u] = s1;
    }
}

// Grid: (T, 1, 1), TG: (32, 1, 1) — 32-lane SIMD top-8 selection per token.
kernel void moe_router_top8_batch_f32(
    device const float* router_logits  [[buffer(0)]],
    device const float* router_bias    [[buffer(1)]],
    device uint*        expert_ids     [[buffer(2)]],
    device float*       expert_weights [[buffer(3)]],
    constant BatchMoeRouterParams& p   [[buffer(4)]],
    uint tg_id                         [[threadgroup_position_in_grid]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    uint t = tg_id;
    if (t >= p.t_len) return;
    device const float* logits = router_logits + t * p.n_experts;

    float p_val[4];
    float s_val[4];
    for (uint i = 0u; i < 4u; ++i) {
        uint e = lane + i * 32u;
        if (e < p.n_experts) {
            float pr = 1.0f / (1.0f + exp(-logits[e]));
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

        if (lane == win_lane) s_val[best_i] = -INFINITY;
        if (lane == 0u) {
            chosen_e[k] = win_e;
            chosen_p[k] = win_p;
            sum_prob += win_p;
        }
    }

    if (lane == 0u) {
        float inv_sum = p.route_scale / max(sum_prob, 1e-12f);
        uint base = t * p.top_k;
        for (uint k = 0u; k < p.top_k; ++k) {
            expert_ids[base + k] = chosen_e[k];
            expert_weights[base + k] = chosen_p[k] * inv_sum;
        }
    }
}

// Grid: (1, 1, 1), TG: (128, 1, 1) — 1 thread per expert (0..127), zero atomics!
// Groups all (t, slot) pairs by expert_id into `exp_assignments` (packed `(t << 3) | slot`).
kernel void moe_build_buckets_u32(
    device const uint* expert_ids      [[buffer(0)]], // [T * top_k]
    device uint*       exp_counts      [[buffer(1)]], // [128]
    device uint*       exp_offsets     [[buffer(2)]], // [128]
    device uint*       exp_assignments [[buffer(3)]], // [T * top_k]
    constant BatchMoeRouterParams& p   [[buffer(4)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint simd_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    threadgroup uint tg_eids[512]; // MAX_PREFILL_CHUNK(64) * top_k(8) = 512
    threadgroup uint tg_simd_totals[4];

    uint n_assign = p.t_len * p.top_k;
    for (uint i = tid; i < n_assign; i += 128u) {
        tg_eids[i] = expert_ids[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint cnt = 0u;
    if (tid < p.n_experts) {
        for (uint i = 0u; i < n_assign; ++i) {
            if (tg_eids[i] == tid) cnt += 1u;
        }
    }

    uint local_off = simd_prefix_exclusive_sum(cnt);
    uint simd_tot = simd_sum(cnt);
    if (lane == 0u) tg_simd_totals[simd_id] = simd_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint base = 0u;
    for (uint s = 0u; s < simd_id; ++s) base += tg_simd_totals[s];
    uint my_off = base + local_off;

    if (tid < p.n_experts) {
        exp_counts[tid] = cnt;
        exp_offsets[tid] = my_off;
        uint cur = my_off;
        for (uint i = 0u; i < n_assign; ++i) {
            if (tg_eids[i] == tid) {
                uint t = i / p.top_k;
                uint slot = i - t * p.top_k;
                exp_assignments[cur++] = (t << 3) | slot;
            }
        }
    }
}

// Grid: (ceil(ffn_dim / 4), n_experts = 128, 1), TG: (128, 1, 1) = 4 SIMDs, 1 (gate,up) pair/SIMD.
// Reads each active expert's weights ONCE for up to 4 tokens routed to that expert!
#define DEFINE_MOE_GATE_UP_GROUPED_KERNEL(NAME, DOT4T_CALL) \
kernel void NAME( \
    device const uchar*   w               [[buffer(0)]], \
    device const float*   x               [[buffer(1)]], \
    device const uint*    exp_counts      [[buffer(2)]], \
    device const uint*    exp_offsets     [[buffer(3)]], \
    device const uint*    exp_assignments [[buffer(4)]], \
    device const float*   exp_scales      [[buffer(5)]], \
    device float*         hidden          [[buffer(6)]], \
    device const IqGrids& grids           [[buffer(7)]], \
    constant MoeGateUpParams& p           [[buffer(8)]], \
    uint2 tg_id                           [[threadgroup_position_in_grid]], \
    uint simd_id                          [[simdgroup_index_in_threadgroup]], \
    uint lane                             [[thread_index_in_simdgroup]] \
) { \
    uint exp_id = tg_id.y; \
    uint cnt = exp_counts[exp_id]; \
    if (cnt == 0u) return; \
    uint row = tg_id.x * 4u + simd_id; \
    if (row >= p.ffn_dim) return; \
    uint off = exp_offsets[exp_id]; \
    uint64_t rb = uint64_t(p.row_bytes); \
    device const uchar* exp_base = w + uint64_t(exp_id) * uint64_t(2u * p.ffn_dim) * rb; \
    device const uchar* g_ptr = exp_base + uint64_t(row) * rb; \
    device const uchar* u_ptr = exp_base + uint64_t(p.ffn_dim + row) * rb; \
    float exp_s = (p.has_scale != 0u) ? exp_scales[exp_id] : 1.0f; \
    float inv_b = 1.0f / p.situ_beta; \
    float inv_lb = 1.0f / p.situ_linear_beta; \
    for (uint k = 0u; k < cnt; k += 4u) { \
        uint a0 = exp_assignments[off + k]; \
        uint a1 = exp_assignments[off + min(k + 1u, cnt - 1u)]; \
        uint a2 = exp_assignments[off + min(k + 2u, cnt - 1u)]; \
        uint a3 = exp_assignments[off + min(k + 3u, cnt - 1u)]; \
        device const float* x0 = x + (a0 >> 3) * p.d_model; \
        device const float* x1 = x + (a1 >> 3) * p.d_model; \
        device const float* x2 = x + (a2 >> 3) * p.d_model; \
        device const float* x3 = x + (a3 >> 3) * p.d_model; \
        float4 g = DOT4T_CALL(g_ptr); \
        float4 u = DOT4T_CALL(u_ptr); \
        if (lane == 0u) { \
            hidden[(((a0 >> 3) * 8u + (a0 & 7u)) * p.ffn_dim) + row] = situ_act(g.x * exp_s, u.x * exp_s, inv_b, inv_lb, p.situ_beta, p.situ_linear_beta); \
            if (k + 1u < cnt) hidden[(((a1 >> 3) * 8u + (a1 & 7u)) * p.ffn_dim) + row] = situ_act(g.y * exp_s, u.y * exp_s, inv_b, inv_lb, p.situ_beta, p.situ_linear_beta); \
            if (k + 2u < cnt) hidden[(((a2 >> 3) * 8u + (a2 & 7u)) * p.ffn_dim) + row] = situ_act(g.z * exp_s, u.z * exp_s, inv_b, inv_lb, p.situ_beta, p.situ_linear_beta); \
            if (k + 3u < cnt) hidden[(((a3 >> 3) * 8u + (a3 & 7u)) * p.ffn_dim) + row] = situ_act(g.w * exp_s, u.w * exp_s, inv_b, inv_lb, p.situ_beta, p.situ_linear_beta); \
        } \
    } \
}

#define GU_T4_F32(P)     dot_t4_f32(P, x0, x1, x2, x3, p.d_model, lane)
#define GU_T4_F16(P)     dot_t4_f16(P, x0, x1, x2, x3, p.d_model, lane)
#define GU_T4_BF16(P)    dot_t4_bf16(P, x0, x1, x2, x3, p.d_model, lane)
#define GU_T4_Q8_0(P)    dot_t4_q8_0(P, x0, x1, x2, x3, p.d_model, lane)
#define GU_T4_Q2_0(P)    dot_t4_q2_0(P, x0, x1, x2, x3, p.d_model, lane)
#define GU_T4_NVFP4(P)   dot_t4_nvfp4(P, x0, x1, x2, x3, p.d_model, lane, grids)
#define GU_T4_Q4_K(P)    dot_t4_q4_k(P, x0, x1, x2, x3, p.d_model, lane)
#define GU_T4_Q5_K(P)    dot_t4_q5_k(P, x0, x1, x2, x3, p.d_model, lane)
#define GU_T4_Q6_K(P)    dot_t4_q6_k(P, x0, x1, x2, x3, p.d_model, lane)
#define GU_T4_IQ4_XS(P)  dot_t4_iq4_xs(P, x0, x1, x2, x3, p.d_model, lane, grids)
#define GU_T4_IQ3_XXS(P) dot_t4_iq3_xxs(P, x0, x1, x2, x3, p.d_model, lane, grids)
#define GU_T4_IQ2_XXS(P) dot_t4_iq2_xxs(P, x0, x1, x2, x3, p.d_model, lane, grids)
#define GU_T4_IQ2_XS(P)  dot_t4_iq2_xs(P, x0, x1, x2, x3, p.d_model, lane, grids)
#define GU_T4_IQ2_S(P)   dot_t4_iq2_s(P, x0, x1, x2, x3, p.d_model, lane, grids)
#define GU_T4_IQ1_S(P)   dot_t4_iq1_s(P, x0, x1, x2, x3, p.d_model, lane, grids)

DEFINE_MOE_GATE_UP_GROUPED_KERNEL(moe_gate_up_grp_f32,     GU_T4_F32)
DEFINE_MOE_GATE_UP_GROUPED_KERNEL(moe_gate_up_grp_f16,     GU_T4_F16)
DEFINE_MOE_GATE_UP_GROUPED_KERNEL(moe_gate_up_grp_bf16,    GU_T4_BF16)
DEFINE_MOE_GATE_UP_GROUPED_KERNEL(moe_gate_up_grp_q8_0,    GU_T4_Q8_0)
DEFINE_MOE_GATE_UP_GROUPED_KERNEL(moe_gate_up_grp_q2_0,    GU_T4_Q2_0)
DEFINE_MOE_GATE_UP_GROUPED_KERNEL(moe_gate_up_grp_nvfp4,   GU_T4_NVFP4)
DEFINE_MOE_GATE_UP_GROUPED_KERNEL(moe_gate_up_grp_q4_k,    GU_T4_Q4_K)
DEFINE_MOE_GATE_UP_GROUPED_KERNEL(moe_gate_up_grp_q5_k,    GU_T4_Q5_K)
DEFINE_MOE_GATE_UP_GROUPED_KERNEL(moe_gate_up_grp_q6_k,    GU_T4_Q6_K)
DEFINE_MOE_GATE_UP_GROUPED_KERNEL(moe_gate_up_grp_iq4_xs,  GU_T4_IQ4_XS)
DEFINE_MOE_GATE_UP_GROUPED_KERNEL(moe_gate_up_grp_iq3_xxs, GU_T4_IQ3_XXS)
DEFINE_MOE_GATE_UP_GROUPED_KERNEL(moe_gate_up_grp_iq2_xxs, GU_T4_IQ2_XXS)
DEFINE_MOE_GATE_UP_GROUPED_KERNEL(moe_gate_up_grp_iq2_xs,  GU_T4_IQ2_XS)
DEFINE_MOE_GATE_UP_GROUPED_KERNEL(moe_gate_up_grp_iq2_s,   GU_T4_IQ2_S)
DEFINE_MOE_GATE_UP_GROUPED_KERNEL(moe_gate_up_grp_iq1_s,   GU_T4_IQ1_S)

// Grid: (ceil(d_model / 4), n_experts = 128, 1), TG: (128, 1, 1) = 4 SIMDs, 1 row/SIMD.
#define DEFINE_MOE_DOWN_GROUPED_KERNEL(NAME, DOT4T_CALL) \
kernel void NAME( \
    device const uchar*   w               [[buffer(0)]], \
    device const float*   hidden          [[buffer(1)]], \
    device const uint*    exp_counts      [[buffer(2)]], \
    device const uint*    exp_offsets     [[buffer(3)]], \
    device const uint*    exp_assignments [[buffer(4)]], \
    device const float*   expert_weights  [[buffer(5)]], \
    device const float*   exp_scales      [[buffer(6)]], \
    device float*         partials        [[buffer(7)]], \
    device const IqGrids& grids           [[buffer(8)]], \
    constant MoeDownParams& p             [[buffer(9)]], \
    uint2 tg_id                           [[threadgroup_position_in_grid]], \
    uint simd_id                          [[simdgroup_index_in_threadgroup]], \
    uint lane                             [[thread_index_in_simdgroup]] \
) { \
    uint exp_id = tg_id.y; \
    uint cnt = exp_counts[exp_id]; \
    if (cnt == 0u) return; \
    uint row = tg_id.x * 4u + simd_id; \
    if (row >= p.d_model) return; \
    uint off = exp_offsets[exp_id]; \
    uint64_t rb = uint64_t(p.row_bytes); \
    device const uchar* row_ptr = w + (uint64_t(exp_id) * uint64_t(p.d_model) + uint64_t(row)) * rb; \
    float exp_s = (p.has_scale != 0u) ? exp_scales[exp_id] : 1.0f; \
    for (uint k = 0u; k < cnt; k += 4u) { \
        uint a0 = exp_assignments[off + k]; \
        uint a1 = exp_assignments[off + min(k + 1u, cnt - 1u)]; \
        uint a2 = exp_assignments[off + min(k + 2u, cnt - 1u)]; \
        uint a3 = exp_assignments[off + min(k + 3u, cnt - 1u)]; \
        uint idx0 = (a0 >> 3) * 8u + (a0 & 7u); \
        uint idx1 = (a1 >> 3) * 8u + (a1 & 7u); \
        uint idx2 = (a2 >> 3) * 8u + (a2 & 7u); \
        uint idx3 = (a3 >> 3) * 8u + (a3 & 7u); \
        device const float* x0 = hidden + idx0 * p.ffn_dim; \
        device const float* x1 = hidden + idx1 * p.ffn_dim; \
        device const float* x2 = hidden + idx2 * p.ffn_dim; \
        device const float* x3 = hidden + idx3 * p.ffn_dim; \
        float4 res = DOT4T_CALL; \
        if (lane == 0u) { \
            partials[idx0 * p.d_model + row] = res.x * (expert_weights[idx0] * exp_s); \
            if (k + 1u < cnt) partials[idx1 * p.d_model + row] = res.y * (expert_weights[idx1] * exp_s); \
            if (k + 2u < cnt) partials[idx2 * p.d_model + row] = res.z * (expert_weights[idx2] * exp_s); \
            if (k + 3u < cnt) partials[idx3 * p.d_model + row] = res.w * (expert_weights[idx3] * exp_s); \
        } \
    } \
}

DEFINE_MOE_DOWN_GROUPED_KERNEL(moe_down_grp_f32,     dot_t4_f32(row_ptr, x0, x1, x2, x3, p.ffn_dim, lane))
DEFINE_MOE_DOWN_GROUPED_KERNEL(moe_down_grp_f16,     dot_t4_f16(row_ptr, x0, x1, x2, x3, p.ffn_dim, lane))
DEFINE_MOE_DOWN_GROUPED_KERNEL(moe_down_grp_bf16,    dot_t4_bf16(row_ptr, x0, x1, x2, x3, p.ffn_dim, lane))
DEFINE_MOE_DOWN_GROUPED_KERNEL(moe_down_grp_q8_0,    dot_t4_q8_0(row_ptr, x0, x1, x2, x3, p.ffn_dim, lane))
DEFINE_MOE_DOWN_GROUPED_KERNEL(moe_down_grp_q2_0,    dot_t4_q2_0(row_ptr, x0, x1, x2, x3, p.ffn_dim, lane))
DEFINE_MOE_DOWN_GROUPED_KERNEL(moe_down_grp_nvfp4,   dot_t4_nvfp4(row_ptr, x0, x1, x2, x3, p.ffn_dim, lane, grids))
DEFINE_MOE_DOWN_GROUPED_KERNEL(moe_down_grp_q4_k,    dot_t4_q4_k(row_ptr, x0, x1, x2, x3, p.ffn_dim, lane))
DEFINE_MOE_DOWN_GROUPED_KERNEL(moe_down_grp_q5_k,    dot_t4_q5_k(row_ptr, x0, x1, x2, x3, p.ffn_dim, lane))
DEFINE_MOE_DOWN_GROUPED_KERNEL(moe_down_grp_q6_k,    dot_t4_q6_k(row_ptr, x0, x1, x2, x3, p.ffn_dim, lane))
DEFINE_MOE_DOWN_GROUPED_KERNEL(moe_down_grp_iq4_xs,  dot_t4_iq4_xs(row_ptr, x0, x1, x2, x3, p.ffn_dim, lane, grids))
DEFINE_MOE_DOWN_GROUPED_KERNEL(moe_down_grp_iq3_xxs, dot_t4_iq3_xxs(row_ptr, x0, x1, x2, x3, p.ffn_dim, lane, grids))
DEFINE_MOE_DOWN_GROUPED_KERNEL(moe_down_grp_iq2_xxs, dot_t4_iq2_xxs(row_ptr, x0, x1, x2, x3, p.ffn_dim, lane, grids))
DEFINE_MOE_DOWN_GROUPED_KERNEL(moe_down_grp_iq2_xs,  dot_t4_iq2_xs(row_ptr, x0, x1, x2, x3, p.ffn_dim, lane, grids))
DEFINE_MOE_DOWN_GROUPED_KERNEL(moe_down_grp_iq2_s,   dot_t4_iq2_s(row_ptr, x0, x1, x2, x3, p.ffn_dim, lane, grids))
DEFINE_MOE_DOWN_GROUPED_KERNEL(moe_down_grp_iq1_s,   dot_t4_iq1_s(row_ptr, x0, x1, x2, x3, p.ffn_dim, lane, grids))

struct BatchMoeReduceParams {
    uint d_model;
    uint top_k;
    uint t_len;
    uint _pad;
};

// Grid: (ceil(d_model / 256), T, 1), TG: (256, 1, 1)
kernel void moe_reduce_topk_batch_f32(
    device const float* partials       [[buffer(0)]],
    device float*       out            [[buffer(1)]],
    constant BatchMoeReduceParams& p   [[buffer(2)]],
    uint2 gid                          [[thread_position_in_grid]]
) {
    uint ch = gid.x;
    uint t = gid.y;
    if (ch >= p.d_model || t >= p.t_len) return;
    float acc = 0.0f;
    uint base = t * p.top_k;
    for (uint s = 0u; s < p.top_k; ++s) {
        acc += partials[(base + s) * p.d_model + ch];
    }
    out[t * p.d_model + ch] = acc;
}

// ============================================================================
// Batched Causal Prefill Attention (NoPE + rel bias + sink + gate)
// ============================================================================

struct BatchPrepAttnParams {
    uint  n_heads;
    uint  n_kv_heads;
    uint  head_dim;
    uint  d_rel;
    uint  is_local;
    uint  sliding_window;
    uint  kv_cap;
    uint  pos_start;
    uint  t_len;
    uint  log_scale_floor;
    float qk_clip;
    float rel_clip;
    float rms_norm_eps;
    float log_scale_alpha;
    uint  _pad0;
    uint  _pad1;
};

// Grid: (n_heads + n_kv_heads, T, 1), TG: (128, 1, 1)
kernel void prepare_qkvr_and_append_kv_batch_f32(
    device float*       q              [[buffer(0)]],
    device float*       k              [[buffer(1)]],
    device float*       v              [[buffer(2)]],
    device float*       r              [[buffer(3)]],
    device const float* q_clip_scale   [[buffer(4)]],
    device const float* rel_clip_scale [[buffer(5)]],
    device float*       kv_k           [[buffer(6)]],
    device float*       kv_v           [[buffer(7)]],
    device uint*        kv_abs_pos     [[buffer(8)]],
    constant BatchPrepAttnParams& p    [[buffer(9)]],
    uint2 tg_id                        [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint simd_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    uint t = tg_id.y;
    if (t >= p.t_len) return;
    uint cur_pos = p.pos_start + t;
    threadgroup float tg_sum[4];
    threadgroup float tg_scale;

    if (tg_id.x < p.n_heads) {
        uint h = tg_id.x;
        uint q_dim = p.n_heads * p.head_dim;
        uint q_local = h * p.head_dim + tid;
        uint q_idx = t * q_dim + q_local;
        float qv = q[q_idx] * q_clip_scale[q_local];
        float s = simd_sum(qv * qv);
        if (lane == 0u) tg_sum[simd_id] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float norm = sqrt(tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3]);
            float factor = min(p.qk_clip / (norm + 1e-6f), 1.0f);
            uint pos1 = cur_pos + 1u;
            if (p.is_local == 0u && pos1 > p.log_scale_floor) {
                float tau = 1.0f + p.log_scale_alpha * log(float(pos1) / float(p.log_scale_floor));
                factor *= tau;
            }
            tg_scale = factor;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        q[q_idx] = qv * tg_scale;

        if (simd_id == 0u) {
            uint rel_dim = p.n_heads * p.d_rel;
            uint r_local = h * p.d_rel + lane;
            uint r_idx = t * rel_dim + r_local;
            float rv = (lane < p.d_rel) ? (r[r_idx] * rel_clip_scale[r_local]) : 0.0f;
            float r_ss = simd_sum(rv * rv);
            float r_factor = min(p.rel_clip / (sqrt(r_ss) + 1e-6f), 1.0f);
            uint pos1 = cur_pos + 1u;
            if (p.is_local == 0u && pos1 > p.log_scale_floor) {
                float tau = 1.0f + p.log_scale_alpha * log(float(pos1) / float(p.log_scale_floor));
                r_factor *= tau;
            }
            if (lane < p.d_rel) {
                r[r_idx] = rv * r_factor;
            }
        }
    } else {
        uint kh = tg_id.x - p.n_heads;
        uint kv_dim = p.n_kv_heads * p.head_dim;
        uint off = kh * p.head_dim + tid;
        uint idx = t * kv_dim + off;
        uint slot = (p.is_local != 0u) ? (cur_pos % p.kv_cap) : cur_pos;

        float kv = k[idx];
        float ks = simd_sum(kv * kv);
        if (lane == 0u) tg_sum[simd_id] = ks;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float norm = sqrt(tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3]);
            tg_scale = min(p.qk_clip / (norm + 1e-6f), 1.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float k_final = kv * tg_scale;
        k[idx] = k_final;
        kv_k[uint64_t(slot) * uint64_t(kv_dim) + off] = k_final;

        float vv = v[idx];
        float vs = simd_sum(vv * vv);
        if (lane == 0u) tg_sum[simd_id] = vs;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float ss = tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3];
            tg_scale = rsqrt(ss / float(p.head_dim) + p.rms_norm_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float v_final = vv * tg_scale;
        v[idx] = v_final;
        kv_v[uint64_t(slot) * uint64_t(kv_dim) + off] = v_final;

        if (kh == 0u && tid == 0u) {
            kv_abs_pos[slot] = cur_pos;
        }
    }
}

struct PrefillAttnParams {
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint d_rel;
    uint rel_extent;
    uint is_local;
    uint sliding_window;
    uint pos_start;
    uint t_len;
    uint n_entries; // min(pos_start + t_len, kv_cap) for local, pos_start + t_len for global
    uint _pad0;
    uint _pad1;
};

// Grid: (n_heads, T, 1), TG: (128, 1, 1)
kernel void prefill_attention_f32(
    device const float* q              [[buffer(0)]],
    device const float* r              [[buffer(1)]],
    device const float* kv_k           [[buffer(2)]],
    device const float* kv_v           [[buffer(3)]],
    device const uint*  kv_abs_pos     [[buffer(4)]],
    device const float* rel_bias_table [[buffer(5)]],
    device const float* sink_logits    [[buffer(6)]],
    device const float* gate           [[buffer(7)]],
    device float*       out_heads      [[buffer(8)]],
    constant PrefillAttnParams& p      [[buffer(9)]],
    uint2 tg_id                        [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint simd_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    uint h = tg_id.x;
    uint t = tg_id.y;
    if (h >= p.n_heads || t >= p.t_len) return;

    threadgroup float tg_dot[4];
    threadgroup float tg_rel;
    threadgroup float tg_logit;

    uint cur_pos = p.pos_start + t;
    uint group_size = p.n_heads / p.n_kv_heads;
    uint kh = h / group_size;
    uint q_dim = p.n_heads * p.head_dim;
    uint kv_dim = p.n_kv_heads * p.head_dim;
    uint rel_dim = p.n_heads * p.d_rel;
    uint kv_off = kh * p.head_dim + tid;
    float scale = rsqrt(float(p.head_dim));

    float q_val = q[t * q_dim + h * p.head_dim + tid];
    float r_val = (tid < p.d_rel) ? r[t * rel_dim + h * p.d_rel + tid] : 0.0f;

    float m = sink_logits[t * p.n_heads + h];
    float l = 1.0f;
    float acc = 0.0f;

    for (uint slot = 0u; slot < p.n_entries; ++slot) {
        uint abs_p = kv_abs_pos[slot];
        if (abs_p > cur_pos) continue; // causal mask!
        uint dist = cur_pos - abs_p;
        if (p.is_local != 0u && dist >= p.sliding_window) continue;

        float k_val = kv_k[uint64_t(slot) * uint64_t(kv_dim) + kv_off];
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
        float v_val = kv_v[uint64_t(slot) * uint64_t(kv_dim) + kv_off];
        acc = fma(acc, alpha, p_w * v_val);
        m = new_m;
    }

    float out_val = acc / l;
    uint out_idx = t * q_dim + h * p.head_dim + tid;
    float g = gate[out_idx];
    out_val *= 1.0f / (1.0f + exp(-g));
    out_heads[out_idx] = out_val;
}

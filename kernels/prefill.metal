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
// Hardware `simdgroup_matrix` 64x32 quantized GEMM (24 GGML formats)
//   - Token-major X[T, n_in] and Y[T, n_out]; weights are row-major [n_out, n_in]
//   - Weights are dequantized once per 32 tokens; zero `simd_sum`s
// ============================================================================

inline half4 dequant4_f32(device const uchar* row, uint k0, uint t8) {
    return half4(*(device const float4*)(row + (k0 + (t8 << 2)) * 4u));
}

inline half4 dequant4_f16(device const uchar* row, uint k0, uint t8) {
    return *(device const half4*)(row + (k0 + (t8 << 2)) * 2u);
}

inline half4 dequant4_bf16(device const uchar* row, uint k0, uint t8) {
    ushort4 u = *(device const ushort4*)(row + (k0 + (t8 << 2)) * 2u);
    return half4(bf16_bits_to_f32(u.x), bf16_bits_to_f32(u.y), bf16_bits_to_f32(u.z), bf16_bits_to_f32(u.w));
}

inline half4 dequant4_q8_0(device const uchar* row, uint k0, uint t8) {
    device const uchar* blk = row + (k0 >> 5) * 34u;
    half d = *(device const half*)blk;
    half4 q = half4(as_type<char4>(load_u32_2aligned(blk + 2u + (t8 << 2))));
    return q * d;
}

inline half4 dequant4_q2_0(device const uchar* row, uint k0, uint t8) {
    device const uchar* blk = row + (k0 >> 6) * 18u;
    half d = *(device const half*)blk;
    uint byte_idx = ((k0 & 32u) >> 2) + t8;
    uchar p = blk[2u + byte_idx];
    half4 q = half4(uchar4(p & 3u, (p >> 2) & 3u, (p >> 4) & 3u, p >> 6)) - half4(1.0h);
    return q * d;
}

inline half4 dequant4_nvfp4(device const uchar* row, uint k0, uint t8, device const IqGrids& grids) {
    device const uchar* blk = row + (k0 >> 6) * 36u;
    uint k_in_64 = (k0 & 32u) + (t8 << 2);
    uint s = k_in_64 >> 4;
    uint pos16 = k_in_64 & 15u;
    uint j0 = pos16 & 7u;
    half sc = half(ue4m3_to_f32_half(blk[s]));
    device const uchar* qp = blk + 4u + (s << 3) + j0;
    if (pos16 < 8u) {
        return half4(
            grids.kvalues_fp4[qp[0] & 0x0fu],
            grids.kvalues_fp4[qp[1] & 0x0fu],
            grids.kvalues_fp4[qp[2] & 0x0fu],
            grids.kvalues_fp4[qp[3] & 0x0fu]
        ) * sc;
    } else {
        return half4(
            grids.kvalues_fp4[qp[0] >> 4],
            grids.kvalues_fp4[qp[1] >> 4],
            grids.kvalues_fp4[qp[2] >> 4],
            grids.kvalues_fp4[qp[3] >> 4]
        ) * sc;
    }
}

inline half4 dequant4_q4_k(device const uchar* row, uint k0, uint t8) {
    device const uchar* blk = row + (k0 >> 8) * 144u;
    uint sub32 = (k0 & 255u) >> 5;
    uint chunk = sub32 >> 1;
    uint hi_half = sub32 & 1u;
    uint sc, m;
    get_scale_min_k4(sub32, blk + 4u, sc, m);
    float ds = load_f16_aligned(blk) * float(sc);
    float dm = load_f16_aligned(blk + 2u) * float(m);
    uchar4 q = as_type<uchar4>(load_u32_2aligned(blk + 16u + (chunk << 5) + (t8 << 2)));
    uchar4 nib = (hi_half == 0u) ? (q & uchar4(0x0fu)) : (q >> uchar4(4u));
    return half4(fma(float4(nib), ds, -dm));
}

inline half4 dequant4_q5_k(device const uchar* row, uint k0, uint t8) {
    device const uchar* blk = row + (k0 >> 8) * 176u;
    uint sub32 = (k0 & 255u) >> 5;
    uint chunk = sub32 >> 1;
    uint hi_half = sub32 & 1u;
    uint sc, m;
    get_scale_min_k4(sub32, blk + 4u, sc, m);
    float ds = load_f16_aligned(blk) * float(sc);
    float dm = load_f16_aligned(blk + 2u) * float(m);
    uchar u_mask = uchar(1u << sub32);
    uchar4 q = as_type<uchar4>(load_u32_2aligned(blk + 48u + (chunk << 5) + (t8 << 2)));
    uchar4 h = as_type<uchar4>(load_u32_2aligned(blk + 16u + (t8 << 2)));
    uchar4 nib = (hi_half == 0u) ? (q & uchar4(0x0fu)) : (q >> uchar4(4u));
    uchar4 hbit = select(uchar4(0u), uchar4(16u), (h & uchar4(u_mask)) != uchar4(0u));
    return half4(fma(float4(nib + hbit), ds, -dm));
}

inline half4 dequant4_q6_k(device const uchar* row, uint k0, uint t8) {
    device const uchar* blk = row + (k0 >> 8) * 210u;
    uint half_idx = (k0 & 128u) >> 7;
    uint quad = (k0 & 96u) >> 5;
    uint l0 = t8 << 2;
    uint is = l0 >> 4;
    device const uchar* ql_h = blk + half_idx * 64u + ((quad & 1u) * 32u) + l0;
    device const uchar* qh_h = blk + 128u + half_idx * 32u + l0;
    device const uchar* sc_h = blk + 192u + half_idx * 8u;
    float d = load_f16_aligned(blk + 208u);
    float sc = float(int8_t(sc_h[is + quad * 2u]));
    uchar4 ql = as_type<uchar4>(load_u32_2aligned(ql_h));
    uchar4 qh = as_type<uchar4>(load_u32_2aligned(qh_h));
    uchar4 lo4 = (quad < 2u) ? (ql & uchar4(0x0fu)) : (ql >> uchar4(4u));
    uchar4 hi2 = (qh >> uchar4(quad * 2u)) & uchar4(3u);
    int4 q = int4(lo4 | (hi2 << uchar4(4u))) - int4(32);
    return half4(float4(q) * (d * sc));
}

inline half4 dequant4_iq4_xs(device const uchar* row, uint k0, uint t8, device const IqGrids& grids) {
    device const uchar* blk = row + (k0 >> 8) * 136u;
    uint ib = (k0 & 255u) >> 5;
    float d = load_f16_aligned(blk);
    uint16_t scales_h = load_u16_aligned(blk + 2u);
    uint lo = (blk[4u + (ib >> 1)] >> (4u * (ib & 1u))) & 0x0fu;
    uint hi = (scales_h >> (2u * ib)) & 0x03u;
    half dl = half(d * float(int(lo | (hi << 4)) - 32));
    uint j0 = (t8 & 3u) << 2;
    device const uchar* q = blk + 8u + (ib << 4) + j0;
    if (t8 < 4u) {
        return half4(
            grids.kvalues_iq4nl[q[0] & 0x0fu],
            grids.kvalues_iq4nl[q[1] & 0x0fu],
            grids.kvalues_iq4nl[q[2] & 0x0fu],
            grids.kvalues_iq4nl[q[3] & 0x0fu]
        ) * dl;
    } else {
        return half4(
            grids.kvalues_iq4nl[q[0] >> 4],
            grids.kvalues_iq4nl[q[1] >> 4],
            grids.kvalues_iq4nl[q[2] >> 4],
            grids.kvalues_iq4nl[q[3] >> 4]
        ) * dl;
    }
}

inline half4 dequant4_iq3_xxs(device const uchar* row, uint k0, uint t8, device const IqGrids& grids) {
    device const uchar* blk = row + (k0 >> 8) * 98u;
    uint ib32 = (k0 & 255u) >> 5;
    uint l = t8 >> 1;
    uint hi4 = t8 & 1u;
    float d = load_f16_aligned(blk);
    uint32_t aux32 = load_u32_2aligned(blk + 66u + ib32 * 4u);
    half db = half(d * (0.5f + float(aux32 >> 28)) * 0.5f);
    uint8_t signs = ksign_7to8((aux32 >> (7u * l)) & 127u);
    uint32_t g = grids.iq3xxs_grid[blk[2u + ib32 * 8u + 2u * l + hi4]];
    half4 m = half4(as_type<uchar4>(g));
    uchar4 sm = (hi4 == 0u) ? uchar4(0x01u, 0x02u, 0x04u, 0x08u) : uchar4(0x10u, 0x20u, 0x40u, 0x80u);
    return select(m, -m, (uchar4(signs) & sm) != uchar4(0u)) * db;
}

inline half4 dequant4_iq2_xxs(device const uchar* row, uint k0, uint t8, device const IqGrids& grids) {
    device const uchar* blk = row + (k0 >> 8) * 66u;
    uint ib32 = (k0 & 255u) >> 5;
    uint l = t8 >> 1;
    uint hi4 = t8 & 1u;
    device const uchar* qs = blk + 2u + ib32 * 8u;
    uint32_t aux = load_u32_2aligned(qs + 4u);
    half db = half(load_f16_aligned(blk) * (0.5f + float(aux >> 28)) * 0.25f);
    uint64_t g64 = grids.iq2xxs_grid[qs[l]];
    uint32_t g32 = (hi4 == 0u) ? uint32_t(g64) : uint32_t(g64 >> 32);
    uint8_t signs = ksign_7to8((aux >> (7u * l)) & 127u);
    half4 m = half4(as_type<uchar4>(g32));
    uchar4 sm = (hi4 == 0u) ? uchar4(0x01u, 0x02u, 0x04u, 0x08u) : uchar4(0x10u, 0x20u, 0x40u, 0x80u);
    return select(m, -m, (uchar4(signs) & sm) != uchar4(0u)) * db;
}

inline half4 dequant4_iq2_xs(device const uchar* row, uint k0, uint t8, device const IqGrids& grids) {
    device const uchar* blk = row + (k0 >> 8) * 74u;
    uint ib32 = (k0 & 255u) >> 5;
    uint l = t8 >> 1;
    uint hi4 = t8 & 1u;
    uchar sc = blk[66u + ib32];
    half dl = half(load_f16_aligned(blk) * (0.5f + float((l < 2u) ? (sc & 0x0fu) : (sc >> 4))) * 0.25f);
    uint16_t q = load_u16_aligned(blk + 2u + (4u * ib32 + l) * 2u);
    uint64_t g64 = grids.iq2xs_grid[q & 511u];
    uint32_t g32 = (hi4 == 0u) ? uint32_t(g64) : uint32_t(g64 >> 32);
    uint8_t signs = ksign_7to8(q >> 9);
    half4 m = half4(as_type<uchar4>(g32));
    uchar4 sm = (hi4 == 0u) ? uchar4(0x01u, 0x02u, 0x04u, 0x08u) : uchar4(0x10u, 0x20u, 0x40u, 0x80u);
    return select(m, -m, (uchar4(signs) & sm) != uchar4(0u)) * dl;
}

inline half4 dequant4_iq2_s(device const uchar* row, uint k0, uint t8, device const IqGrids& grids) {
    device const uchar* blk = row + (k0 >> 8) * 82u;
    uint ib32 = (k0 & 255u) >> 5;
    uint l = t8 >> 1;
    uint hi4 = t8 & 1u;
    uchar sc = blk[74u + ib32];
    half dl = half(load_f16_aligned(blk) * (0.5f + float((l < 2u) ? (sc & 0x0fu) : (sc >> 4))) * 0.25f);
    uint64_t g64 = grids.iq2s_grid[uint(blk[2u + ib32 * 4u + l]) | ((uint(blk[66u + ib32]) << (8u - 2u * l)) & 0x300u)];
    uint32_t g32 = (hi4 == 0u) ? uint32_t(g64) : uint32_t(g64 >> 32);
    uint8_t signs = blk[34u + ib32 * 4u + l];
    half4 m = half4(as_type<uchar4>(g32));
    uchar4 sm = (hi4 == 0u) ? uchar4(0x01u, 0x02u, 0x04u, 0x08u) : uchar4(0x10u, 0x20u, 0x40u, 0x80u);
    return select(m, -m, (uchar4(signs) & sm) != uchar4(0u)) * dl;
}

inline half4 dequant4_iq3_s(device const uchar* row, uint k0, uint t8, device const IqGrids& grids) {
    device const uchar* blk = row + (k0 >> 8) * 110u;
    uint ib32 = (k0 & 255u) >> 5;
    uint l = t8 >> 1;
    uint hi4 = t8 & 1u;
    float d = load_f16_aligned(blk);
    uchar sc = blk[106u + (ib32 >> 1)];
    half db = half(d * float(1u + 2u * (((ib32 & 1u) == 0u) ? (sc & 0x0fu) : (sc >> 4))));
    uchar qh = blk[66u + ib32];
    uchar qs = blk[2u + ib32 * 8u + 2u * l + hi4];
    uint shift = (hi4 == 0u) ? (8u - 2u * l) : (7u - 2u * l);
    uint32_t g = grids.iq3s_grid[uint(qs) | ((uint(qh) << shift) & 256u)];
    half4 m = half4(as_type<uchar4>(g));
    uint8_t signs = blk[74u + ib32 * 4u + l];
    uchar4 sm = (hi4 == 0u) ? uchar4(0x01u, 0x02u, 0x04u, 0x08u) : uchar4(0x10u, 0x20u, 0x40u, 0x80u);
    return select(m, -m, (uchar4(signs) & sm) != uchar4(0u)) * db;
}

inline half4 dequant4_iq1_m(device const uchar* row, uint k0, uint t8, device const IqGrids& grids) {
    device const uchar* blk = row + (k0 >> 8) * 56u;
    uint ib = (k0 & 255u) >> 5;
    uint l = t8 >> 1;
    uint hi4 = t8 & 1u;
    uint16_t sc0 = load_u16_aligned(blk + 48u);
    uint16_t sc1 = load_u16_aligned(blk + 50u);
    uint16_t sc2 = load_u16_aligned(blk + 52u);
    uint16_t sc3 = load_u16_aligned(blk + 54u);
    uint16_t bits = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0u) | ((sc2 >> 4) & 0x0f00u) | (sc3 & 0xf000u);
    float d = float(as_type<half>(bits));
    uchar qh0 = blk[32u + ib * 2u];
    uchar qh1 = blk[33u + ib * 2u];
    uint16_t sc = load_u16_aligned(blk + 48u + (ib >> 1) * 2u);
    uint sh = 6u * (ib & 1u);
    uint sbits = (l < 2u) ? ((uint(sc) >> sh) & 7u) : ((uint(sc) >> (sh + 3u)) & 7u);
    half dl = half(d * float(2u * sbits + 1u));
    uchar qs = blk[ib * 4u + l];
    uint idx;
    half delta;
    if (l == 0u) {
        idx = uint(qs) | ((uint(qh0) << 8) & 0x700u);
        delta = (qh0 & 0x08u) ? -0.125h : 0.125h;
    } else if (l == 1u) {
        idx = uint(qs) | ((uint(qh0) << 4) & 0x700u);
        delta = (qh0 & 0x80u) ? -0.125h : 0.125h;
    } else if (l == 2u) {
        idx = uint(qs) | ((uint(qh1) << 8) & 0x700u);
        delta = (qh1 & 0x08u) ? -0.125h : 0.125h;
    } else {
        idx = uint(qs) | ((uint(qh1) << 4) & 0x700u);
        delta = (qh1 & 0x80u) ? -0.125h : 0.125h;
    }
    uint64_t g64 = grids.iq1s_grid[idx];
    uint32_t g32 = (hi4 == 0u) ? uint32_t(g64) : uint32_t(g64 >> 32);
    half4 gv = half4(as_type<char4>(g32));
    return (gv + half4(delta)) * dl;
}

inline half4 dequant4_iq1_s(device const uchar* row, uint k0, uint t8, device const IqGrids& grids) {
    device const uchar* blk = row + (k0 >> 8) * 50u;
    uint ib = (k0 & 255u) >> 5;
    uint l = t8 >> 1;
    uint hi4 = t8 & 1u;
    uint16_t qh = load_u16_aligned(blk + 34u + ib * 2u);
    half dl = half(load_f16_aligned(blk) * float(2u * ((qh >> 12) & 7u) + 1u));
    half delta = (qh & 0x8000u) ? -0.125h : 0.125h;
    uint64_t g64 = grids.iq1s_grid[uint(blk[2u + ib * 4u + l]) | (((uint(qh) >> (3u * l)) & 7u) << 8)];
    uint32_t g32 = (hi4 == 0u) ? uint32_t(g64) : uint32_t(g64 >> 32);
    half4 gv = half4(as_type<char4>(g32));
    return (gv + half4(delta)) * dl;
}

struct GemmParams {
    uint n_in;
    uint n_out;
    uint row_bytes;
    uint t_len;
};

inline half4 dequant4_q4_0(device const uchar* row, uint k0, uint t8) {
    device const uchar* blk = row + (k0 >> 5) * 18u;
    float d = load_f16_aligned(blk);
    uint j0 = (t8 & 3u) << 2;
    device const uchar* q = blk + 2u + j0;
    if (t8 < 4u) {
        return half4(float4(int4(q[0] & 0x0fu, q[1] & 0x0fu, q[2] & 0x0fu, q[3] & 0x0fu) - int4(8)) * d);
    } else {
        return half4(float4(int4(q[0] >> 4, q[1] >> 4, q[2] >> 4, q[3] >> 4) - int4(8)) * d);
    }
}

inline half4 dequant4_q4_1(device const uchar* row, uint k0, uint t8) {
    device const uchar* blk = row + (k0 >> 5) * 20u;
    float d = load_f16_aligned(blk);
    float m = load_f16_aligned(blk + 2u);
    uint j0 = (t8 & 3u) << 2;
    device const uchar* q = blk + 4u + j0;
    if (t8 < 4u) {
        return half4(fma(float4(q[0] & 0x0fu, q[1] & 0x0fu, q[2] & 0x0fu, q[3] & 0x0fu), d, m));
    } else {
        return half4(fma(float4(q[0] >> 4, q[1] >> 4, q[2] >> 4, q[3] >> 4), d, m));
    }
}

inline half4 dequant4_q5_0(device const uchar* row, uint k0, uint t8) {
    device const uchar* blk = row + (k0 >> 5) * 22u;
    float d = load_f16_aligned(blk);
    uint qh = load_u32_2aligned(blk + 2u);
    uint j0 = (t8 & 3u) << 2;
    device const uchar* q = blk + 6u + j0;
    uint bit_base = (t8 < 4u) ? j0 : (16u + j0);
    uint4 nib = (t8 < 4u)
        ? uint4(q[0] & 0x0fu, q[1] & 0x0fu, q[2] & 0x0fu, q[3] & 0x0fu)
        : uint4(q[0] >> 4,    q[1] >> 4,    q[2] >> 4,    q[3] >> 4);
    uint4 hb = uint4(
        ((qh >> (bit_base + 0u)) & 1u) << 4,
        ((qh >> (bit_base + 1u)) & 1u) << 4,
        ((qh >> (bit_base + 2u)) & 1u) << 4,
        ((qh >> (bit_base + 3u)) & 1u) << 4
    );
    return half4(float4(int4(nib | hb) - int4(16)) * d);
}

inline half4 dequant4_q5_1(device const uchar* row, uint k0, uint t8) {
    device const uchar* blk = row + (k0 >> 5) * 24u;
    float d = load_f16_aligned(blk);
    float m = load_f16_aligned(blk + 2u);
    uint qh = load_u32_2aligned(blk + 4u);
    uint j0 = (t8 & 3u) << 2;
    device const uchar* q = blk + 8u + j0;
    uint bit_base = (t8 < 4u) ? j0 : (16u + j0);
    uint4 nib = (t8 < 4u)
        ? uint4(q[0] & 0x0fu, q[1] & 0x0fu, q[2] & 0x0fu, q[3] & 0x0fu)
        : uint4(q[0] >> 4,    q[1] >> 4,    q[2] >> 4,    q[3] >> 4);
    uint4 hb = uint4(
        ((qh >> (bit_base + 0u)) & 1u) << 4,
        ((qh >> (bit_base + 1u)) & 1u) << 4,
        ((qh >> (bit_base + 2u)) & 1u) << 4,
        ((qh >> (bit_base + 3u)) & 1u) << 4
    );
    return half4(fma(float4(nib | hb), d, m));
}

inline half4 dequant4_iq4_nl(device const uchar* row, uint k0, uint t8, device const IqGrids& grids) {
    device const uchar* blk = row + (k0 >> 5) * 18u;
    half d = half(load_f16_aligned(blk));
    uint j0 = (t8 & 3u) << 2;
    device const uchar* q = blk + 2u + j0;
    if (t8 < 4u) {
        return half4(
            grids.kvalues_iq4nl[q[0] & 0x0fu],
            grids.kvalues_iq4nl[q[1] & 0x0fu],
            grids.kvalues_iq4nl[q[2] & 0x0fu],
            grids.kvalues_iq4nl[q[3] & 0x0fu]
        ) * d;
    } else {
        return half4(
            grids.kvalues_iq4nl[q[0] >> 4],
            grids.kvalues_iq4nl[q[1] >> 4],
            grids.kvalues_iq4nl[q[2] >> 4],
            grids.kvalues_iq4nl[q[3] >> 4]
        ) * d;
    }
}

inline half4 dequant4_q2_k(device const uchar* row, uint k0, uint t8) {
    device const uchar* blk = row + (k0 >> 8) * 84u;
    uint sub32 = (k0 & 255u) >> 5;
    uint half_idx = sub32 >> 2;
    uint chunk = sub32 & 3u;
    uint shift = chunk * 2u;
    uint hi16 = t8 >> 2;
    uint sub16 = sub32 * 2u + hi16;
    uint l0 = (t8 & 3u) << 2;
    uchar sc = blk[sub16];
    float dl = load_f16_aligned(blk + 80u) * float(sc & 0x0fu);
    float ml = load_f16_aligned(blk + 82u) * float(sc >> 4);
    device const uchar* q = blk + 16u + half_idx * 32u + hi16 * 16u + l0;
    float4 qv = float4(
        (q[0] >> shift) & 3u,
        (q[1] >> shift) & 3u,
        (q[2] >> shift) & 3u,
        (q[3] >> shift) & 3u
    );
    return half4(fma(qv, dl, -ml));
}

inline half4 dequant4_q3_k(device const uchar* row, uint k0, uint t8) {
    device const uchar* blk = row + (k0 >> 8) * 110u;
    uint sub32 = (k0 & 255u) >> 5;
    uint half_idx = sub32 >> 2;
    uint chunk = sub32 & 3u;
    uint shift = chunk * 2u;
    uint hi16 = t8 >> 2;
    uint sub16 = sub32 * 2u + hi16;
    uint l0 = (t8 & 3u) << 2;
    uchar hm_bit = uchar(1u << sub32);
    float dl = load_f16_aligned(blk + 108u) * float(q3_k_scale_at(blk + 96u, sub16));
    device const uchar* hm = blk + hi16 * 16u + l0;
    device const uchar* q = blk + 32u + half_idx * 32u + hi16 * 16u + l0;
    int4 qv = int4(
        int((q[0] >> shift) & 3u) - ((hm[0] & hm_bit) ? 0 : 4),
        int((q[1] >> shift) & 3u) - ((hm[1] & hm_bit) ? 0 : 4),
        int((q[2] >> shift) & 3u) - ((hm[2] & hm_bit) ? 0 : 4),
        int((q[3] >> shift) & 3u) - ((hm[3] & hm_bit) ? 0 : 4)
    );
    return half4(float4(qv) * dl);
}

// ----------------------------------------------------------------------------
// `dequant16_*`: the 16 weights `k0 .. k0 + 15` of one row (`k0` a multiple of 16),
// column `i` holding weights `4i .. 4i + 3`. Formats without a dedicated unpacker
// build it from four `dequant4_*` calls.
// ----------------------------------------------------------------------------
#define GEMM_COMMA_GRIDS , grids
#define GEMM_NO_GRIDS
#define GEMM_DEQUANT16_FROM4(FMT, GRIDS_ARG) \
inline half4x4 dequant16_##FMT(device const uchar* row, uint k0, device const IqGrids& grids) { \
    uint k32 = k0 & ~31u; \
    uint t = (k0 >> 2) & 4u; \
    return half4x4( \
        dequant4_##FMT(row, k32, t GRIDS_ARG), \
        dequant4_##FMT(row, k32, t + 1u GRIDS_ARG), \
        dequant4_##FMT(row, k32, t + 2u GRIDS_ARG), \
        dequant4_##FMT(row, k32, t + 3u GRIDS_ARG)); \
}

GEMM_DEQUANT16_FROM4(f32, GEMM_NO_GRIDS)
GEMM_DEQUANT16_FROM4(f16, GEMM_NO_GRIDS)
GEMM_DEQUANT16_FROM4(bf16, GEMM_NO_GRIDS)
GEMM_DEQUANT16_FROM4(q4_0, GEMM_NO_GRIDS)
GEMM_DEQUANT16_FROM4(q4_1, GEMM_NO_GRIDS)
GEMM_DEQUANT16_FROM4(q5_0, GEMM_NO_GRIDS)
GEMM_DEQUANT16_FROM4(q5_1, GEMM_NO_GRIDS)
GEMM_DEQUANT16_FROM4(q8_0, GEMM_NO_GRIDS)
GEMM_DEQUANT16_FROM4(q2_0, GEMM_NO_GRIDS)
GEMM_DEQUANT16_FROM4(nvfp4, GEMM_COMMA_GRIDS)
GEMM_DEQUANT16_FROM4(q3_k, GEMM_NO_GRIDS)
GEMM_DEQUANT16_FROM4(iq4_nl, GEMM_COMMA_GRIDS)
GEMM_DEQUANT16_FROM4(iq4_xs, GEMM_COMMA_GRIDS)
GEMM_DEQUANT16_FROM4(iq3_xxs, GEMM_COMMA_GRIDS)
GEMM_DEQUANT16_FROM4(iq2_xxs, GEMM_COMMA_GRIDS)
GEMM_DEQUANT16_FROM4(iq2_xs, GEMM_COMMA_GRIDS)
GEMM_DEQUANT16_FROM4(iq2_s, GEMM_COMMA_GRIDS)
GEMM_DEQUANT16_FROM4(iq1_s, GEMM_COMMA_GRIDS)
GEMM_DEQUANT16_FROM4(iq1_m, GEMM_COMMA_GRIDS)
GEMM_DEQUANT16_FROM4(iq3_s, GEMM_COMMA_GRIDS)

// 16 bytes from a 2-byte aligned address.
inline uint4 gemm_load16(device const uchar* p) {
    ushort4 a = *(device const packed_ushort4*)p;
    ushort4 b = *(device const packed_ushort4*)(p + 8);
    return uint4(as_type<uint2>(a), as_type<uint2>(b));
}

inline half4x4 gemm_bytes_affine(uint4 v, float ds, float dm) {
    return half4x4(
        half4(fma(float4(as_type<uchar4>(v.x)), ds, -dm)),
        half4(fma(float4(as_type<uchar4>(v.y)), ds, -dm)),
        half4(fma(float4(as_type<uchar4>(v.z)), ds, -dm)),
        half4(fma(float4(as_type<uchar4>(v.w)), ds, -dm)));
}

inline half4x4 dequant16_q2_k(device const uchar* row, uint k0, device const IqGrids&) {
    device const uchar* blk = row + (k0 >> 8) * 84u;
    uint sub32 = (k0 & 255u) >> 5;
    uint h = (k0 >> 4) & 1u;
    uchar sc = blk[sub32 * 2u + h];
    float dl = load_f16_aligned(blk + 80u) * float(sc & 0x0fu);
    float ml = load_f16_aligned(blk + 82u) * float(sc >> 4);
    uint4 q = gemm_load16(blk + 16u + (sub32 >> 2) * 32u + h * 16u);
    uint4 v = (q >> ((sub32 & 3u) * 2u)) & 0x03030303u;
    return gemm_bytes_affine(v, dl, ml);
}

inline half4x4 dequant16_q4_k(device const uchar* row, uint k0, device const IqGrids&) {
    device const uchar* blk = row + (k0 >> 8) * 144u;
    uint sub32 = (k0 & 255u) >> 5;
    uint sc, m;
    get_scale_min_k4(sub32, blk + 4u, sc, m);
    float ds = load_f16_aligned(blk) * float(sc);
    float dm = load_f16_aligned(blk + 2u) * float(m);
    uint4 q = gemm_load16(blk + 16u + (sub32 >> 1) * 32u + (k0 & 16u));
    uint4 v = (q >> ((sub32 & 1u) * 4u)) & 0x0f0f0f0fu;
    return gemm_bytes_affine(v, ds, dm);
}

inline half4x4 dequant16_q5_k(device const uchar* row, uint k0, device const IqGrids&) {
    device const uchar* blk = row + (k0 >> 8) * 176u;
    uint sub32 = (k0 & 255u) >> 5;
    uint sc, m;
    get_scale_min_k4(sub32, blk + 4u, sc, m);
    float ds = load_f16_aligned(blk) * float(sc);
    float dm = load_f16_aligned(blk + 2u) * float(m);
    uint4 q = gemm_load16(blk + 48u + (sub32 >> 1) * 32u + (k0 & 16u));
    uint4 hb = gemm_load16(blk + 16u + (k0 & 16u));
    uint4 v = ((q >> ((sub32 & 1u) * 4u)) & 0x0f0f0f0fu) | (((hb >> sub32) & 0x01010101u) << 4u);
    return gemm_bytes_affine(v, ds, dm);
}

inline half4x4 dequant16_q6_k(device const uchar* row, uint k0, device const IqGrids&) {
    device const uchar* blk = row + (k0 >> 8) * 210u;
    uint half_idx = (k0 >> 7) & 1u;
    uint quad = (k0 >> 5) & 3u;
    uint h = (k0 >> 4) & 1u;
    uint4 ql = gemm_load16(blk + half_idx * 64u + (quad & 1u) * 32u + h * 16u);
    uint4 qh = gemm_load16(blk + 128u + half_idx * 32u + h * 16u);
    float sc = float(int8_t(blk[192u + half_idx * 8u + h + quad * 2u]));
    float ds = load_f16_aligned(blk + 208u) * sc;
    uint4 v = ((ql >> ((quad >> 1) * 4u)) & 0x0f0f0f0fu) | (((qh >> (quad * 2u)) & 0x03030303u) << 4u);
    return gemm_bytes_affine(v, ds, ds * 32.0f);
}

// ----------------------------------------------------------------------------
// One threadgroup = 4 simdgroups = a 64 (output rows) x 32 (tokens) tile of Y.
// Each simdgroup owns 32 rows x 16 tokens in 8 `simdgroup_float8x8` accumulators.
// Each K step covers 32 inputs; both operands are staged as contiguous 8x8 tiles:
//   sh_W[k8][row8] = [k][row], 8 rows/tile group of 64 rows
//   sh_X[tok8][k8] = [token][k]
// Keep the accumulator indices compile-time constant: a runtime-indexed
// `acc[]` spills to thread memory (LEARNINGS 8.3).
// Grid: (ceil(n_out / 64), ceil(t_len / 32), 1), TG: (128, 1, 1).
// Tile constants mirror `GEMM_TILE_*` in `src/metal/device.rs`.
// ----------------------------------------------------------------------------
#define DEFINE_GEMM_SM_KERNEL(NAME, DEQUANT16) \
kernel void NAME( \
    device const uchar*   w     [[buffer(0)]], \
    device const float*   x     [[buffer(1)]], \
    device float*         y     [[buffer(2)]], \
    device const IqGrids& grids [[buffer(3)]], \
    constant GemmParams&  p     [[buffer(4)]], \
    uint2 tg_id                 [[threadgroup_position_in_grid]], \
    uint tid                    [[thread_index_in_threadgroup]], \
    uint simd_id                [[simdgroup_index_in_threadgroup]] \
) { \
    threadgroup float shmem[2048]; \
    threadgroup half* sh_W = (threadgroup half*)shmem; \
    threadgroup half* sh_X = sh_W + 2048; \
    uint r_base = tg_id.x * 64u; \
    uint t_base = tg_id.y * 32u; \
    /* Staging roles. Rows/tokens past the end repeat the last one; never stored. */ \
    uint wr = tid >> 1; \
    uint wh = tid & 1u; \
    uint g_row = min(r_base + wr, p.n_out - 1u); \
    device const uchar* w_row = w + uint64_t(g_row) * uint64_t(p.row_bytes); \
    threadgroup half* w_dst = sh_W + (wh * 16u + (wr >> 3)) * 64u + (wr & 7u); \
    uint xt = tid >> 2; \
    uint xq = tid & 3u; \
    device const float* x_row = x + min(t_base + xt, p.t_len - 1u) * p.n_in + xq * 8u; \
    threadgroup half* x_dst = sh_X + ((xt >> 3) * 4u + xq) * 64u + (xt & 7u) * 8u; \
    /* Compute roles. */ \
    uint sw = simd_id & 1u; \
    uint st = simd_id >> 1; \
    bool active = t_base + st * 16u < p.t_len; \
    simdgroup_float8x8 acc[8]; \
    for (uint i = 0u; i < 8u; ++i) { \
        acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    } \
    for (uint k0 = 0u; k0 < p.n_in; k0 += 32u) { \
        half4x4 wv = DEQUANT16(w_row, k0 + wh * 16u, grids); \
        float4 xa = *(device const float4*)(x_row + k0); \
        float4 xb = *(device const float4*)(x_row + k0 + 4u); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint i = 0u; i < 4u; ++i) { \
            threadgroup half* d = w_dst + (i >> 1) * 512u + (i & 1u) * 32u; \
            for (uint j = 0u; j < 4u; ++j) { \
                d[j * 8u] = wv[i][j]; \
            } \
        } \
        *(threadgroup half4*)x_dst = half4(xa); \
        *(threadgroup half4*)(x_dst + 4) = half4(xb); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (active) { \
            threadgroup const half* lw = sh_W + sw * 256u; \
            threadgroup const half* lx = sh_X + st * 512u; \
            for (uint ks = 0u; ks < 4u; ++ks) { \
                simdgroup_half8x8 mw[4]; \
                simdgroup_half8x8 mx[2]; \
                simdgroup_barrier(mem_flags::mem_none); \
                for (uint i = 0u; i < 4u; ++i) { \
                    simdgroup_load(mw[i], lw + i * 64u, 8u); \
                } \
                simdgroup_barrier(mem_flags::mem_none); \
                for (uint j = 0u; j < 2u; ++j) { \
                    simdgroup_load(mx[j], lx + j * 256u, 8u); \
                } \
                simdgroup_barrier(mem_flags::mem_none); \
                for (uint i = 0u; i < 8u; ++i) { \
                    simdgroup_multiply_accumulate(acc[i], mx[i >> 2], mw[i & 3u], acc[i]); \
                } \
                lw += 512; \
                lx += 64; \
            } \
        } \
    } \
    if (r_base + 64u <= p.n_out && t_base + 32u <= p.t_len) { \
        device float* c = y + (t_base + st * 16u) * p.n_out + r_base + sw * 32u; \
        for (uint i = 0u; i < 8u; ++i) { \
            simdgroup_store(acc[i], c + (i >> 2) * 8u * p.n_out + (i & 3u) * 8u, p.n_out); \
        } \
    } else { \
        /* Edge tile: stage all 32 x 64 outputs, then copy only the in-range ones. */ \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (active) { \
            threadgroup float* c = shmem + st * 1024u + sw * 32u; \
            for (uint i = 0u; i < 8u; ++i) { \
                simdgroup_store(acc[i], c + (i >> 2) * 512u + (i & 3u) * 8u, 64u); \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint idx = tid; idx < 2048u; idx += 128u) { \
            uint t = t_base + (idx >> 6); \
            uint r = r_base + (idx & 63u); \
            if (t < p.t_len && r < p.n_out) { \
                y[t * p.n_out + r] = shmem[idx]; \
            } \
        } \
    } \
}

DEFINE_GEMM_SM_KERNEL(gemm_f32,      dequant16_f32)
DEFINE_GEMM_SM_KERNEL(gemm_f16,      dequant16_f16)
DEFINE_GEMM_SM_KERNEL(gemm_bf16,     dequant16_bf16)
DEFINE_GEMM_SM_KERNEL(gemm_q4_0,     dequant16_q4_0)
DEFINE_GEMM_SM_KERNEL(gemm_q4_1,     dequant16_q4_1)
DEFINE_GEMM_SM_KERNEL(gemm_q5_0,     dequant16_q5_0)
DEFINE_GEMM_SM_KERNEL(gemm_q5_1,     dequant16_q5_1)
DEFINE_GEMM_SM_KERNEL(gemm_q8_0,     dequant16_q8_0)
DEFINE_GEMM_SM_KERNEL(gemm_q2_0,     dequant16_q2_0)
DEFINE_GEMM_SM_KERNEL(gemm_nvfp4,    dequant16_nvfp4)
DEFINE_GEMM_SM_KERNEL(gemm_q2_k,     dequant16_q2_k)
DEFINE_GEMM_SM_KERNEL(gemm_q3_k,     dequant16_q3_k)
DEFINE_GEMM_SM_KERNEL(gemm_q4_k,     dequant16_q4_k)
DEFINE_GEMM_SM_KERNEL(gemm_q5_k,     dequant16_q5_k)
DEFINE_GEMM_SM_KERNEL(gemm_q6_k,     dequant16_q6_k)
DEFINE_GEMM_SM_KERNEL(gemm_iq4_nl,   dequant16_iq4_nl)
DEFINE_GEMM_SM_KERNEL(gemm_iq4_xs,   dequant16_iq4_xs)
DEFINE_GEMM_SM_KERNEL(gemm_iq3_xxs,  dequant16_iq3_xxs)
DEFINE_GEMM_SM_KERNEL(gemm_iq2_xxs,  dequant16_iq2_xxs)
DEFINE_GEMM_SM_KERNEL(gemm_iq2_xs,   dequant16_iq2_xs)
DEFINE_GEMM_SM_KERNEL(gemm_iq2_s,    dequant16_iq2_s)
DEFINE_GEMM_SM_KERNEL(gemm_iq1_s,    dequant16_iq1_s)
DEFINE_GEMM_SM_KERNEL(gemm_iq1_m,    dequant16_iq1_m)
DEFINE_GEMM_SM_KERNEL(gemm_iq3_s,    dequant16_iq3_s)

// ----------------------------------------------------------------------------
// Small-batch GEMM for speculative verification (`t_len <= 8`). One threadgroup =
// 4 simdgroups = a 128 (output rows) x 8 (tokens) tile of Y; each simdgroup owns
// 32 rows x 8 tokens in 4 accumulators, so none idle. Each thread unpacks 32
// weights of one row per K step.
//   sh_W[k8][row8] = [k][row], 16 rows groups per k8
//   sh_X[k8]       = [token][k]
// Buffers and GemmParams match `gemm_*`.
// Grid: (ceil(n_out / 128), ceil(t_len / 8), 1), TG: (128, 1, 1).
// ----------------------------------------------------------------------------
#define DEFINE_GEMM_T8_KERNEL(NAME, DEQUANT16) \
kernel void NAME( \
    device const uchar*   w     [[buffer(0)]], \
    device const float*   x     [[buffer(1)]], \
    device float*         y     [[buffer(2)]], \
    device const IqGrids& grids [[buffer(3)]], \
    constant GemmParams&  p     [[buffer(4)]], \
    uint2 tg_id                 [[threadgroup_position_in_grid]], \
    uint tid                    [[thread_index_in_threadgroup]], \
    uint simd_id                [[simdgroup_index_in_threadgroup]] \
) { \
    /* 4096 half of weights, then 256 half of inputs. */ \
    threadgroup float shmem[2176]; \
    threadgroup half* sh_W = (threadgroup half*)shmem; \
    threadgroup half* sh_X = sh_W + 4096; \
    uint r_base = tg_id.x * 128u; \
    uint t_base = tg_id.y * 8u; \
    uint g_row = min(r_base + tid, p.n_out - 1u); \
    device const uchar* w_row = w + uint64_t(g_row) * uint64_t(p.row_bytes); \
    threadgroup half* w_dst = sh_W + (tid >> 3) * 64u + (tid & 7u); \
    /* Input roles: threads 0..31 each stage 8 inputs of one token. */ \
    uint xt = tid >> 2; \
    uint xq = tid & 3u; \
    bool x_role = tid < 32u; \
    device const float* x_row = x + min(t_base + (xt & 7u), p.t_len - 1u) * p.n_in + xq * 8u; \
    threadgroup half* x_dst = sh_X + xq * 64u + (xt & 7u) * 8u; \
    simdgroup_float8x8 acc[4]; \
    for (uint i = 0u; i < 4u; ++i) { \
        acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    } \
    for (uint k0 = 0u; k0 < p.n_in; k0 += 32u) { \
        half4x4 w0 = DEQUANT16(w_row, k0, grids); \
        half4x4 w1 = DEQUANT16(w_row, k0 + 16u, grids); \
        float4 xa = float4(0.0f); \
        float4 xb = float4(0.0f); \
        if (x_role) { \
            xa = *(device const float4*)(x_row + k0); \
            xb = *(device const float4*)(x_row + k0 + 4u); \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint i = 0u; i < 4u; ++i) { \
            /* Column i holds 4 consecutive k; k8 block = half of the K step, then i / 2. */ \
            threadgroup half* d0 = w_dst + (i >> 1) * 1024u + (i & 1u) * 32u; \
            threadgroup half* d1 = d0 + 2048u; \
            for (uint j = 0u; j < 4u; ++j) { \
                d0[j * 8u] = w0[i][j]; \
                d1[j * 8u] = w1[i][j]; \
            } \
        } \
        if (x_role) { \
            *(threadgroup half4*)x_dst = half4(xa); \
            *(threadgroup half4*)(x_dst + 4) = half4(xb); \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        threadgroup const half* lw = sh_W + simd_id * 256u; \
        threadgroup const half* lx = sh_X; \
        for (uint ks = 0u; ks < 4u; ++ks) { \
            simdgroup_half8x8 mw[4]; \
            simdgroup_half8x8 mx; \
            simdgroup_barrier(mem_flags::mem_none); \
            for (uint i = 0u; i < 4u; ++i) { \
                simdgroup_load(mw[i], lw + i * 64u, 8u); \
            } \
            simdgroup_barrier(mem_flags::mem_none); \
            simdgroup_load(mx, lx, 8u); \
            simdgroup_barrier(mem_flags::mem_none); \
            for (uint i = 0u; i < 4u; ++i) { \
                simdgroup_multiply_accumulate(acc[i], mx, mw[i], acc[i]); \
            } \
            lw += 1024; \
            lx += 64; \
        } \
    } \
    if (r_base + 128u <= p.n_out && t_base + 8u <= p.t_len) { \
        device float* c = y + t_base * p.n_out + r_base + simd_id * 32u; \
        for (uint i = 0u; i < 4u; ++i) { \
            simdgroup_store(acc[i], c + i * 8u, p.n_out); \
        } \
    } else { \
        /* Edge tile: stage all 8 x 128 outputs, then copy only the in-range ones. */ \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint i = 0u; i < 4u; ++i) { \
            simdgroup_store(acc[i], shmem + simd_id * 32u + i * 8u, 128u); \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint idx = tid; idx < 1024u; idx += 128u) { \
            uint t = t_base + (idx >> 7); \
            uint r = r_base + (idx & 127u); \
            if (t < p.t_len && r < p.n_out) { \
                y[t * p.n_out + r] = shmem[idx]; \
            } \
        } \
    } \
}

DEFINE_GEMM_T8_KERNEL(gemm_t8_f32, dequant16_f32)
DEFINE_GEMM_T8_KERNEL(gemm_t8_f16, dequant16_f16)
DEFINE_GEMM_T8_KERNEL(gemm_t8_bf16, dequant16_bf16)
DEFINE_GEMM_T8_KERNEL(gemm_t8_q4_0, dequant16_q4_0)
DEFINE_GEMM_T8_KERNEL(gemm_t8_q4_1, dequant16_q4_1)
DEFINE_GEMM_T8_KERNEL(gemm_t8_q5_0, dequant16_q5_0)
DEFINE_GEMM_T8_KERNEL(gemm_t8_q5_1, dequant16_q5_1)
DEFINE_GEMM_T8_KERNEL(gemm_t8_q8_0, dequant16_q8_0)
DEFINE_GEMM_T8_KERNEL(gemm_t8_q2_0, dequant16_q2_0)
DEFINE_GEMM_T8_KERNEL(gemm_t8_nvfp4, dequant16_nvfp4)
DEFINE_GEMM_T8_KERNEL(gemm_t8_q2_k, dequant16_q2_k)
DEFINE_GEMM_T8_KERNEL(gemm_t8_q3_k, dequant16_q3_k)
DEFINE_GEMM_T8_KERNEL(gemm_t8_q4_k, dequant16_q4_k)
DEFINE_GEMM_T8_KERNEL(gemm_t8_q5_k, dequant16_q5_k)
DEFINE_GEMM_T8_KERNEL(gemm_t8_q6_k, dequant16_q6_k)
DEFINE_GEMM_T8_KERNEL(gemm_t8_iq4_nl, dequant16_iq4_nl)
DEFINE_GEMM_T8_KERNEL(gemm_t8_iq4_xs, dequant16_iq4_xs)
DEFINE_GEMM_T8_KERNEL(gemm_t8_iq3_xxs, dequant16_iq3_xxs)
DEFINE_GEMM_T8_KERNEL(gemm_t8_iq2_xxs, dequant16_iq2_xxs)
DEFINE_GEMM_T8_KERNEL(gemm_t8_iq2_xs, dequant16_iq2_xs)
DEFINE_GEMM_T8_KERNEL(gemm_t8_iq2_s, dequant16_iq2_s)
DEFINE_GEMM_T8_KERNEL(gemm_t8_iq1_s, dequant16_iq1_s)
DEFINE_GEMM_T8_KERNEL(gemm_t8_iq1_m, dequant16_iq1_m)
DEFINE_GEMM_T8_KERNEL(gemm_t8_iq3_s, dequant16_iq3_s)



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

// ============================================================================
// Register-Tiled (4-Token) Expert-Grouped MoE Kernels (1..=64 tokens/expert)
//   - Tiny TG SRAM (512 B) & ZERO K-loop barriers -> maximum M2 occupancy
//   - Explicit scalar float accumulators (`a0..a3`) across entire `b` loop;
//     `simd_sum` called ONLY ONCE per active token AFTER `b` loop finishes!
// ============================================================================

inline void unpack_grid8_signed_h(
    uint32_t lo,
    uint32_t hi,
    uint8_t signs,
    thread half4& w0,
    thread half4& w1
) {
    half4 m0 = half4(as_type<uchar4>(lo));
    half4 m1 = half4(as_type<uchar4>(hi));
    w0 = select(m0, -m0, (uchar4(signs) & uchar4(0x01u, 0x02u, 0x04u, 0x08u)) != uchar4(0u));
    w1 = select(m1, -m1, (uchar4(signs) & uchar4(0x10u, 0x20u, 0x40u, 0x80u)) != uchar4(0u));
}

#define T4_ACC_HALF8(ACC, OFF, D, W0, W1) { \
    device const float* xk = x + (OFF) + xb; \
    (ACC) = fma((D), float(dot((W0), half4(*(device const float4*)xk)) + dot((W1), half4(*(device const float4*)(xk + 4u)))), (ACC)); \
}

#define T4_ACC_GU_HALF8(GACC, UACC, OFF, DG, DU, WG0, WG1, WU0, WU1) { \
    device const float* xk = x + (OFF) + xb; \
    half4 xh0 = half4(*(device const float4*)xk); \
    half4 xh1 = half4(*(device const float4*)(xk + 4u)); \
    (GACC) = fma((DG), float(dot((WG0), xh0) + dot((WG1), xh1)), (GACC)); \
    (UACC) = fma((DU), float(dot((WU0), xh0) + dot((WU1), xh1)), (UACC)); \
}

#define T4_ACC_GU_IQ1S(GACC, UACC, OFF, DLG, DG, DLU, DU, WG0, WG1, WU0, WU1) { \
    device const float* xk = x + (OFF) + xb; \
    float4 av = *(device const float4*)xk; \
    float4 bv = *(device const float4*)(xk + 4u); \
    half4 xh0 = half4(av), xh1 = half4(bv); \
    float xsum = (av.x + av.y) + (av.z + av.w) + (bv.x + bv.y) + (bv.z + bv.w); \
    (GACC) += (DLG) * fma((DG), xsum, float(dot((WG0), xh0) + dot((WG1), xh1))); \
    (UACC) += (DLU) * fma((DU), xsum, float(dot((WU0), xh0) + dot((WU1), xh1))); \
}

inline float4 dot_t4_reg_f32(
    device const uchar* row, device const float* x,
    uint o0, uint o1, uint o2, uint o3, uint n, uint n_in, uint lane
) {
    device const float4* w4 = (device const float4*)row;
    uint n4 = n_in >> 2;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint i = lane; i < n4; i += 32u) {
        float4 wv = w4[i];
        uint xi = i << 2;
        a0 += dot(wv, *(device const float4*)(x + o0 + xi));
        if (n > 1u) a1 += dot(wv, *(device const float4*)(x + o1 + xi));
        if (n > 2u) a2 += dot(wv, *(device const float4*)(x + o2 + xi));
        if (n > 3u) a3 += dot(wv, *(device const float4*)(x + o3 + xi));
    }
    return float4(simd_sum(a0), (n > 1u) ? simd_sum(a1) : 0.0f, (n > 2u) ? simd_sum(a2) : 0.0f, (n > 3u) ? simd_sum(a3) : 0.0f);
}

inline float4 dot_t4_reg_f16(
    device const uchar* row, device const float* x,
    uint o0, uint o1, uint o2, uint o3, uint n, uint n_in, uint lane
) {
    device const half4* w4 = (device const half4*)row;
    uint n4 = n_in >> 2;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint i = lane; i < n4; i += 32u) {
        half4 wv = w4[i];
        uint xi = i << 2;
        a0 += float(dot(wv, half4(*(device const float4*)(x + o0 + xi))));
        if (n > 1u) a1 += float(dot(wv, half4(*(device const float4*)(x + o1 + xi))));
        if (n > 2u) a2 += float(dot(wv, half4(*(device const float4*)(x + o2 + xi))));
        if (n > 3u) a3 += float(dot(wv, half4(*(device const float4*)(x + o3 + xi))));
    }
    return float4(simd_sum(a0), (n > 1u) ? simd_sum(a1) : 0.0f, (n > 2u) ? simd_sum(a2) : 0.0f, (n > 3u) ? simd_sum(a3) : 0.0f);
}

inline float4 dot_t4_reg_bf16(
    device const uchar* row, device const float* x,
    uint o0, uint o1, uint o2, uint o3, uint n, uint n_in, uint lane
) {
    device const ushort4* w4 = (device const ushort4*)row;
    uint n4 = n_in >> 2;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint i = lane; i < n4; i += 32u) {
        ushort4 u = w4[i];
        float4 wf = float4(bf16_bits_to_f32(u.x), bf16_bits_to_f32(u.y), bf16_bits_to_f32(u.z), bf16_bits_to_f32(u.w));
        uint xi = i << 2;
        a0 += dot(wf, *(device const float4*)(x + o0 + xi));
        if (n > 1u) a1 += dot(wf, *(device const float4*)(x + o1 + xi));
        if (n > 2u) a2 += dot(wf, *(device const float4*)(x + o2 + xi));
        if (n > 3u) a3 += dot(wf, *(device const float4*)(x + o3 + xi));
    }
    return float4(simd_sum(a0), (n > 1u) ? simd_sum(a1) : 0.0f, (n > 2u) ? simd_sum(a2) : 0.0f, (n > 3u) ? simd_sum(a3) : 0.0f);
}

inline float4 dot_t4_reg_q8_0(
    device const uchar* row, device const float* x,
    uint o0, uint o1, uint o2, uint o3, uint n, uint n_in, uint lane
) {
    uint nb = n_in >> 5;
    uint q4 = (lane & 7u) << 2;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = (lane >> 3); b < nb; b += 4u) {
        device const uchar* blk = row + b * 34u;
        float d = load_f16_aligned(blk);
        half4 w = half4(as_type<char4>(load_u32_2aligned(blk + 2u + q4)));
        uint xb = (b << 5) + q4;
        a0 = fma(d, float(dot(w, half4(*(device const float4*)(x + o0 + xb)))), a0);
        if (n > 1u) a1 = fma(d, float(dot(w, half4(*(device const float4*)(x + o1 + xb)))), a1);
        if (n > 2u) a2 = fma(d, float(dot(w, half4(*(device const float4*)(x + o2 + xb)))), a2);
        if (n > 3u) a3 = fma(d, float(dot(w, half4(*(device const float4*)(x + o3 + xb)))), a3);
    }
    return float4(simd_sum(a0), (n > 1u) ? simd_sum(a1) : 0.0f, (n > 2u) ? simd_sum(a2) : 0.0f, (n > 3u) ? simd_sum(a3) : 0.0f);
}

inline float4 dot_t4_reg_q2_0(
    device const uchar* row, device const float* x,
    uint o0, uint o1, uint o2, uint o3, uint n, uint n_in, uint lane
) {
    uint nb = n_in >> 6;
    uint sub = lane & 7u;
    uint byte_off = sub << 1;
    uint w_off = sub << 3;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = (lane >> 3); b < nb; b += 4u) {
        device const uchar* blk = row + b * 18u;
        float d = load_f16_aligned(blk);
        uint16_t p16 = load_u16_aligned(blk + 2u + byte_off);
        uchar p0 = uchar(p16 & 0xffu);
        uchar p1 = uchar(p16 >> 8);
        half4 q0 = half4(uchar4(p0 & 3u, (p0 >> 2) & 3u, (p0 >> 4) & 3u, p0 >> 6)) - half4(1.0h);
        half4 q1 = half4(uchar4(p1 & 3u, (p1 >> 2) & 3u, (p1 >> 4) & 3u, p1 >> 6)) - half4(1.0h);
        uint xb = (b << 6) + w_off;
        T4_ACC_HALF8(a0, o0, d, q0, q1);
        if (n > 1u) T4_ACC_HALF8(a1, o1, d, q0, q1);
        if (n > 2u) T4_ACC_HALF8(a2, o2, d, q0, q1);
        if (n > 3u) T4_ACC_HALF8(a3, o3, d, q0, q1);
    }
    return float4(simd_sum(a0), (n > 1u) ? simd_sum(a1) : 0.0f, (n > 2u) ? simd_sum(a2) : 0.0f, (n > 3u) ? simd_sum(a3) : 0.0f);
}

inline float4 dot_t4_reg_nvfp4(
    device const uchar* row, device const float* x,
    uint o0, uint o1, uint o2, uint o3, uint n, uint n_in, uint lane, device const IqGrids& grids
) {
    uint nb = n_in >> 6;
    uint s = lane >> 3;
    uint j = lane & 7u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        device const uchar* blk = row + b * 36u;
        float sc = ue4m3_to_f32_half(blk[s]);
        uchar q = blk[4u + s * 8u + j];
        float w0 = float(grids.kvalues_fp4[q & 0x0fu]);
        float w1 = float(grids.kvalues_fp4[q >> 4]);
        uint base = (b << 6) + (s << 4) + j;
        { device const float* xk = x + o0 + base; a0 = fma(sc, fma(w0, xk[0], w1 * xk[8]), a0); }
        if (n > 1u) { device const float* xk = x + o1 + base; a1 = fma(sc, fma(w0, xk[0], w1 * xk[8]), a1); }
        if (n > 2u) { device const float* xk = x + o2 + base; a2 = fma(sc, fma(w0, xk[0], w1 * xk[8]), a2); }
        if (n > 3u) { device const float* xk = x + o3 + base; a3 = fma(sc, fma(w0, xk[0], w1 * xk[8]), a3); }
    }
    return float4(simd_sum(a0), (n > 1u) ? simd_sum(a1) : 0.0f, (n > 2u) ? simd_sum(a2) : 0.0f, (n > 3u) ? simd_sum(a3) : 0.0f);
}

#define T4_ACC_K45(ACC, OFF) { \
    device const float* xk = x + (OFF) + xb; \
    float4 av = *(device const float4*)xk; \
    float4 bv = *(device const float4*)(xk + 32u); \
    (ACC) += fma(ds1, float(dot(lo, half4(av))), dm1 * ((av.x + av.y) + (av.z + av.w))) \
           + fma(ds2, float(dot(hi, half4(bv))), dm2 * ((bv.x + bv.y) + (bv.z + bv.w))); \
}

inline float4 dot_t4_reg_q4_k(
    device const uchar* row, device const float* x,
    uint o0, uint o1, uint o2, uint o3, uint n, uint n_in, uint lane
) {
    uint nb = n_in >> 8;
    uint chunk = lane >> 3;
    uint is = chunk << 1;
    uint l_start = (lane & 7u) << 2;
    uint j = chunk << 6;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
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
        T4_ACC_K45(a0, o0);
        if (n > 1u) T4_ACC_K45(a1, o1);
        if (n > 2u) T4_ACC_K45(a2, o2);
        if (n > 3u) T4_ACC_K45(a3, o3);
    }
    return float4(simd_sum(a0), (n > 1u) ? simd_sum(a1) : 0.0f, (n > 2u) ? simd_sum(a2) : 0.0f, (n > 3u) ? simd_sum(a3) : 0.0f);
}

inline float4 dot_t4_reg_q5_k(
    device const uchar* row, device const float* x,
    uint o0, uint o1, uint o2, uint o3, uint n, uint n_in, uint lane
) {
    uint nb = n_in >> 8;
    uint chunk = lane >> 3;
    uint is = chunk << 1;
    uint l_start = (lane & 7u) << 2;
    uint j = chunk << 6;
    uchar u1 = uchar(1u << (chunk << 1));
    uchar u2 = uchar(2u << (chunk << 1));
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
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
        T4_ACC_K45(a0, o0);
        if (n > 1u) T4_ACC_K45(a1, o1);
        if (n > 2u) T4_ACC_K45(a2, o2);
        if (n > 3u) T4_ACC_K45(a3, o3);
    }
    return float4(simd_sum(a0), (n > 1u) ? simd_sum(a1) : 0.0f, (n > 2u) ? simd_sum(a2) : 0.0f, (n > 3u) ? simd_sum(a3) : 0.0f);
}

#define T4_ACC_Q6K(ACC, OFF) { \
    device const float* xk = x + (OFF) + xb; \
    (ACC) += d * (c0 * float(dot(q1, half2(*(device const float2*)xk))) \
                + c1 * float(dot(q2, half2(*(device const float2*)(xk + 32u)))) \
                + c2 * float(dot(q3, half2(*(device const float2*)(xk + 64u)))) \
                + c3 * float(dot(q4, half2(*(device const float2*)(xk + 96u))))); \
}

inline float4 dot_t4_reg_q6_k(
    device const uchar* row, device const float* x,
    uint o0, uint o1, uint o2, uint o3, uint n, uint n_in, uint lane
) {
    uint nb = n_in >> 8;
    uint half_idx = lane >> 4;
    uint l_start = (lane & 15u) << 1;
    uint is = l_start >> 4;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        device const uchar* blk = row + b * 210u;
        device const uchar* ql_h = blk + half_idx * 64u + l_start;
        device const uchar* qh_h = blk + 128u + half_idx * 32u + l_start;
        device const uchar* sc_h = blk + 192u + half_idx * 8u;
        float d = load_f16_aligned(blk + 208u);
        uchar qha = qh_h[0], qhb = qh_h[1];
        uchar la0 = ql_h[0], lb0 = ql_h[1];
        uchar la1 = ql_h[32], lb1 = ql_h[33];
        half2 q1 = half2(int((la0 & 0x0fu) | (((qha >> 0) & 3u) << 4)) - 32, int((lb0 & 0x0fu) | (((qhb >> 0) & 3u) << 4)) - 32);
        half2 q2 = half2(int((la1 & 0x0fu) | (((qha >> 2) & 3u) << 4)) - 32, int((lb1 & 0x0fu) | (((qhb >> 2) & 3u) << 4)) - 32);
        half2 q3 = half2(int((la0 >> 4)    | (((qha >> 4) & 3u) << 4)) - 32, int((lb0 >> 4)    | (((qhb >> 4) & 3u) << 4)) - 32);
        half2 q4 = half2(int((la1 >> 4)    | (((qha >> 6) & 3u) << 4)) - 32, int((lb1 >> 4)    | (((qhb >> 6) & 3u) << 4)) - 32);
        float c0 = float(int8_t(sc_h[is])), c1 = float(int8_t(sc_h[is + 2u]));
        float c2 = float(int8_t(sc_h[is + 4u])), c3 = float(int8_t(sc_h[is + 6u]));
        uint xb = (b << 8) + (half_idx << 7) + l_start;
        T4_ACC_Q6K(a0, o0);
        if (n > 1u) T4_ACC_Q6K(a1, o1);
        if (n > 2u) T4_ACC_Q6K(a2, o2);
        if (n > 3u) T4_ACC_Q6K(a3, o3);
    }
    return float4(simd_sum(a0), (n > 1u) ? simd_sum(a1) : 0.0f, (n > 2u) ? simd_sum(a2) : 0.0f, (n > 3u) ? simd_sum(a3) : 0.0f);
}

#define T4_ACC_IQ4XS(ACC, OFF) { \
    device const float* xk = x + (OFF) + xb; \
    (ACC) = fma(dl, float(dot(w0, half4(*(device const float4*)xk)) + dot(w1, half4(*(device const float4*)(xk + 16u)))), (ACC)); \
}

inline float4 dot_t4_reg_iq4_xs(
    device const uchar* row, device const float* x,
    uint o0, uint o1, uint o2, uint o3, uint n, uint n_in, uint lane, device const IqGrids& grids
) {
    uint nb = n_in >> 8;
    uint ib = lane >> 2;
    uint j_start = (lane & 3u) << 2;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        device const uchar* blk = row + b * 136u;
        float d = load_f16_aligned(blk);
        uint16_t scales_h = load_u16_aligned(blk + 2u);
        uint lo = (blk[4u + (ib >> 1)] >> (4u * (ib & 1u))) & 0x0fu;
        uint hi = (scales_h >> (2u * ib)) & 0x03u;
        float dl = d * float(int(lo | (hi << 4)) - 32);
        device const uchar* q = blk + 8u + (ib << 4) + j_start;
        uchar q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3];
        half4 w0 = half4(grids.kvalues_iq4nl[q0 & 0x0fu], grids.kvalues_iq4nl[q1 & 0x0fu], grids.kvalues_iq4nl[q2 & 0x0fu], grids.kvalues_iq4nl[q3 & 0x0fu]);
        half4 w1 = half4(grids.kvalues_iq4nl[q0 >> 4], grids.kvalues_iq4nl[q1 >> 4], grids.kvalues_iq4nl[q2 >> 4], grids.kvalues_iq4nl[q3 >> 4]);
        uint xb = (b << 8) + (ib << 5) + j_start;
        T4_ACC_IQ4XS(a0, o0);
        if (n > 1u) T4_ACC_IQ4XS(a1, o1);
        if (n > 2u) T4_ACC_IQ4XS(a2, o2);
        if (n > 3u) T4_ACC_IQ4XS(a3, o3);
    }
    return float4(simd_sum(a0), (n > 1u) ? simd_sum(a1) : 0.0f, (n > 2u) ? simd_sum(a2) : 0.0f, (n > 3u) ? simd_sum(a3) : 0.0f);
}

inline float4 dot_t4_reg_iq3_xxs(
    device const uchar* row, device const float* x,
    uint o0, uint o1, uint o2, uint o3, uint n, uint n_in, uint lane, device const IqGrids& grids
) {
    uint nb = n_in >> 8;
    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        device const uchar* blk = row + b * 98u;
        float d = load_f16_aligned(blk);
        uint32_t aux32 = load_u32_2aligned(blk + 66u + ib32 * 4u);
        float db = d * (0.5f + float(aux32 >> 28)) * 0.5f;
        uint8_t signs = ksign_7to8((aux32 >> (7u * l)) & 127u);
        device const uchar* qs = blk + 2u + ib32 * 8u;
        half4 w0, w1;
        unpack_grid8_signed_h(grids.iq3xxs_grid[qs[2u * l]], grids.iq3xxs_grid[qs[2u * l + 1u]], signs, w0, w1);
        uint xb = (b << 8) + (ib32 << 5) + (l << 3);
        T4_ACC_HALF8(a0, o0, db, w0, w1);
        if (n > 1u) T4_ACC_HALF8(a1, o1, db, w0, w1);
        if (n > 2u) T4_ACC_HALF8(a2, o2, db, w0, w1);
        if (n > 3u) T4_ACC_HALF8(a3, o3, db, w0, w1);
    }
    return float4(simd_sum(a0), (n > 1u) ? simd_sum(a1) : 0.0f, (n > 2u) ? simd_sum(a2) : 0.0f, (n > 3u) ? simd_sum(a3) : 0.0f);
}

inline float4 dot_t4_reg_iq2_xxs(
    device const uchar* row, device const float* x,
    uint o0, uint o1, uint o2, uint o3, uint n, uint n_in, uint lane, device const IqGrids& grids
) {
    uint nb = n_in >> 8;
    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        device const uchar* blk = row + b * 66u;
        device const uchar* qs = blk + 2u + ib32 * 8u;
        uint32_t aux = load_u32_2aligned(qs + 4u);
        float db = load_f16_aligned(blk) * (0.5f + float(aux >> 28)) * 0.25f;
        uint64_t g = grids.iq2xxs_grid[qs[l]];
        half4 w0, w1;
        unpack_grid8_signed_h(uint32_t(g), uint32_t(g >> 32), ksign_7to8((aux >> (7u * l)) & 127u), w0, w1);
        uint xb = (b << 8) + (ib32 << 5) + (l << 3);
        T4_ACC_HALF8(a0, o0, db, w0, w1);
        if (n > 1u) T4_ACC_HALF8(a1, o1, db, w0, w1);
        if (n > 2u) T4_ACC_HALF8(a2, o2, db, w0, w1);
        if (n > 3u) T4_ACC_HALF8(a3, o3, db, w0, w1);
    }
    return float4(simd_sum(a0), (n > 1u) ? simd_sum(a1) : 0.0f, (n > 2u) ? simd_sum(a2) : 0.0f, (n > 3u) ? simd_sum(a3) : 0.0f);
}

inline float4 dot_t4_reg_iq2_xs(
    device const uchar* row, device const float* x,
    uint o0, uint o1, uint o2, uint o3, uint n, uint n_in, uint lane, device const IqGrids& grids
) {
    uint nb = n_in >> 8;
    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    uint q_off = 2u + (4u * ib32 + l) * 2u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        device const uchar* blk = row + b * 74u;
        uchar sc = blk[66u + ib32];
        float dl = load_f16_aligned(blk) * (0.5f + float((l < 2u) ? (sc & 0x0fu) : (sc >> 4))) * 0.25f;
        uint16_t q = load_u16_aligned(blk + q_off);
        uint64_t g = grids.iq2xs_grid[q & 511u];
        half4 w0, w1;
        unpack_grid8_signed_h(uint32_t(g), uint32_t(g >> 32), ksign_7to8(q >> 9), w0, w1);
        uint xb = (b << 8) + (ib32 << 5) + (l << 3);
        T4_ACC_HALF8(a0, o0, dl, w0, w1);
        if (n > 1u) T4_ACC_HALF8(a1, o1, dl, w0, w1);
        if (n > 2u) T4_ACC_HALF8(a2, o2, dl, w0, w1);
        if (n > 3u) T4_ACC_HALF8(a3, o3, dl, w0, w1);
    }
    return float4(simd_sum(a0), (n > 1u) ? simd_sum(a1) : 0.0f, (n > 2u) ? simd_sum(a2) : 0.0f, (n > 3u) ? simd_sum(a3) : 0.0f);
}

inline float4 dot_t4_reg_iq2_s(
    device const uchar* row, device const float* x,
    uint o0, uint o1, uint o2, uint o3, uint n, uint n_in, uint lane, device const IqGrids& grids
) {
    uint nb = n_in >> 8;
    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    uint q_idx = 2u + ib32 * 4u + l;
    uint s_idx = 34u + ib32 * 4u + l;
    uint hi_shift = 8u - 2u * l;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        device const uchar* blk = row + b * 82u;
        uchar sc = blk[74u + ib32];
        float dl = load_f16_aligned(blk) * (0.5f + float((l < 2u) ? (sc & 0x0fu) : (sc >> 4))) * 0.25f;
        uint64_t g = grids.iq2s_grid[uint(blk[q_idx]) | ((uint(blk[66u + ib32]) << hi_shift) & 0x300u)];
        half4 w0, w1;
        unpack_grid8_signed_h(uint32_t(g), uint32_t(g >> 32), blk[s_idx], w0, w1);
        uint xb = (b << 8) + (ib32 << 5) + (l << 3);
        T4_ACC_HALF8(a0, o0, dl, w0, w1);
        if (n > 1u) T4_ACC_HALF8(a1, o1, dl, w0, w1);
        if (n > 2u) T4_ACC_HALF8(a2, o2, dl, w0, w1);
        if (n > 3u) T4_ACC_HALF8(a3, o3, dl, w0, w1);
    }
    return float4(simd_sum(a0), (n > 1u) ? simd_sum(a1) : 0.0f, (n > 2u) ? simd_sum(a2) : 0.0f, (n > 3u) ? simd_sum(a3) : 0.0f);
}

#define T4_ACC_IQ1S(ACC, OFF) { \
    device const float* xk = x + (OFF) + xb; \
    float4 av = *(device const float4*)xk; \
    float4 bv = *(device const float4*)(xk + 4u); \
    (ACC) += dl * fma(delta, (av.x + av.y) + (av.z + av.w) + (bv.x + bv.y) + (bv.z + bv.w), float(dot(gv0, half4(av)) + dot(gv1, half4(bv)))); \
}

inline float4 dot_t4_reg_iq1_s(
    device const uchar* row, device const float* x,
    uint o0, uint o1, uint o2, uint o3, uint n, uint n_in, uint lane, device const IqGrids& grids
) {
    uint nb = n_in >> 8;
    uint ib = lane >> 2;
    uint l = lane & 3u;
    uint qh_off = 34u + ib * 2u;
    uint qs_off = 2u + ib * 4u + l;
    uint qh_shift = 3u * l;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        device const uchar* blk = row + b * 50u;
        uint16_t qh = load_u16_aligned(blk + qh_off);
        float dl = load_f16_aligned(blk) * float(2u * ((qh >> 12) & 7u) + 1u);
        float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
        uint64_t g = grids.iq1s_grid[uint(blk[qs_off]) | (((uint(qh) >> qh_shift) & 7u) << 8)];
        half4 gv0 = half4(as_type<char4>(uint32_t(g)));
        half4 gv1 = half4(as_type<char4>(uint32_t(g >> 32)));
        uint xb = (b << 8) + (ib << 5) + (l << 3);
        T4_ACC_IQ1S(a0, o0);
        if (n > 1u) T4_ACC_IQ1S(a1, o1);
        if (n > 2u) T4_ACC_IQ1S(a2, o2);
        if (n > 3u) T4_ACC_IQ1S(a3, o3);
    }
    return float4(simd_sum(a0), (n > 1u) ? simd_sum(a1) : 0.0f, (n > 2u) ? simd_sum(a2) : 0.0f, (n > 3u) ? simd_sum(a3) : 0.0f);
}

inline void dot_t4_reg_gu_iq2_xxs(
    device const uchar* g_row, device const uchar* u_row, device const float* x,
    uint o0, uint o1, uint o2, uint o3, uint n, uint n_in, uint lane, device const IqGrids& grids,
    thread float4& out_g, thread float4& out_u
) {
    uint nb = n_in >> 8;
    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        uint boff = b * 66u;
        device const uchar* bg = g_row + boff;
        device const uchar* qsg = bg + 2u + ib32 * 8u;
        uint32_t auxg = load_u32_2aligned(qsg + 4u);
        float dbg = load_f16_aligned(bg) * (0.5f + float(auxg >> 28)) * 0.25f;
        uint64_t gg = grids.iq2xxs_grid[qsg[l]];
        half4 wg0, wg1;
        unpack_grid8_signed_h(uint32_t(gg), uint32_t(gg >> 32), ksign_7to8((auxg >> (7u * l)) & 127u), wg0, wg1);

        device const uchar* bu = u_row + boff;
        device const uchar* qsu = bu + 2u + ib32 * 8u;
        uint32_t auxu = load_u32_2aligned(qsu + 4u);
        float dbu = load_f16_aligned(bu) * (0.5f + float(auxu >> 28)) * 0.25f;
        uint64_t gu = grids.iq2xxs_grid[qsu[l]];
        half4 wu0, wu1;
        unpack_grid8_signed_h(uint32_t(gu), uint32_t(gu >> 32), ksign_7to8((auxu >> (7u * l)) & 127u), wu0, wu1);

        uint xb = (b << 8) + (ib32 << 5) + (l << 3);
        T4_ACC_GU_HALF8(g0, u0, o0, dbg, dbu, wg0, wg1, wu0, wu1);
        if (n > 1u) T4_ACC_GU_HALF8(g1, u1, o1, dbg, dbu, wg0, wg1, wu0, wu1);
        if (n > 2u) T4_ACC_GU_HALF8(g2, u2, o2, dbg, dbu, wg0, wg1, wu0, wu1);
        if (n > 3u) T4_ACC_GU_HALF8(g3, u3, o3, dbg, dbu, wg0, wg1, wu0, wu1);
    }
    out_g = float4(simd_sum(g0), (n > 1u) ? simd_sum(g1) : 0.0f, (n > 2u) ? simd_sum(g2) : 0.0f, (n > 3u) ? simd_sum(g3) : 0.0f);
    out_u = float4(simd_sum(u0), (n > 1u) ? simd_sum(u1) : 0.0f, (n > 2u) ? simd_sum(u2) : 0.0f, (n > 3u) ? simd_sum(u3) : 0.0f);
}

inline void dot_t4_reg_gu_iq2_xs(
    device const uchar* g_row, device const uchar* u_row, device const float* x,
    uint o0, uint o1, uint o2, uint o3, uint n, uint n_in, uint lane, device const IqGrids& grids,
    thread float4& out_g, thread float4& out_u
) {
    uint nb = n_in >> 8;
    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    uint q_off = 2u + (4u * ib32 + l) * 2u;
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        uint boff = b * 74u;
        device const uchar* bg = g_row + boff;
        uchar scg = bg[66u + ib32];
        float dlg = load_f16_aligned(bg) * (0.5f + float((l < 2u) ? (scg & 0x0fu) : (scg >> 4))) * 0.25f;
        uint16_t qg = load_u16_aligned(bg + q_off);
        uint64_t gg = grids.iq2xs_grid[qg & 511u];
        half4 wg0, wg1;
        unpack_grid8_signed_h(uint32_t(gg), uint32_t(gg >> 32), ksign_7to8(qg >> 9), wg0, wg1);

        device const uchar* bu = u_row + boff;
        uchar scu = bu[66u + ib32];
        float dlu = load_f16_aligned(bu) * (0.5f + float((l < 2u) ? (scu & 0x0fu) : (scu >> 4))) * 0.25f;
        uint16_t qu = load_u16_aligned(bu + q_off);
        uint64_t gu = grids.iq2xs_grid[qu & 511u];
        half4 wu0, wu1;
        unpack_grid8_signed_h(uint32_t(gu), uint32_t(gu >> 32), ksign_7to8(qu >> 9), wu0, wu1);

        uint xb = (b << 8) + (ib32 << 5) + (l << 3);
        T4_ACC_GU_HALF8(g0, u0, o0, dlg, dlu, wg0, wg1, wu0, wu1);
        if (n > 1u) T4_ACC_GU_HALF8(g1, u1, o1, dlg, dlu, wg0, wg1, wu0, wu1);
        if (n > 2u) T4_ACC_GU_HALF8(g2, u2, o2, dlg, dlu, wg0, wg1, wu0, wu1);
        if (n > 3u) T4_ACC_GU_HALF8(g3, u3, o3, dlg, dlu, wg0, wg1, wu0, wu1);
    }
    out_g = float4(simd_sum(g0), (n > 1u) ? simd_sum(g1) : 0.0f, (n > 2u) ? simd_sum(g2) : 0.0f, (n > 3u) ? simd_sum(g3) : 0.0f);
    out_u = float4(simd_sum(u0), (n > 1u) ? simd_sum(u1) : 0.0f, (n > 2u) ? simd_sum(u2) : 0.0f, (n > 3u) ? simd_sum(u3) : 0.0f);
}

inline void dot_t4_reg_gu_iq2_s(
    device const uchar* g_row, device const uchar* u_row, device const float* x,
    uint o0, uint o1, uint o2, uint o3, uint n, uint n_in, uint lane, device const IqGrids& grids,
    thread float4& out_g, thread float4& out_u
) {
    uint nb = n_in >> 8;
    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    uint q_idx = 2u + ib32 * 4u + l;
    uint s_idx = 34u + ib32 * 4u + l;
    uint hi_shift = 8u - 2u * l;
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        uint boff = b * 82u;
        device const uchar* bg = g_row + boff;
        uchar scg = bg[74u + ib32];
        float dlg = load_f16_aligned(bg) * (0.5f + float((l < 2u) ? (scg & 0x0fu) : (scg >> 4))) * 0.25f;
        uint64_t gg = grids.iq2s_grid[uint(bg[q_idx]) | ((uint(bg[66u + ib32]) << hi_shift) & 0x300u)];
        half4 wg0, wg1;
        unpack_grid8_signed_h(uint32_t(gg), uint32_t(gg >> 32), bg[s_idx], wg0, wg1);

        device const uchar* bu = u_row + boff;
        uchar scu = bu[74u + ib32];
        float dlu = load_f16_aligned(bu) * (0.5f + float((l < 2u) ? (scu & 0x0fu) : (scu >> 4))) * 0.25f;
        uint64_t gu = grids.iq2s_grid[uint(bu[q_idx]) | ((uint(bu[66u + ib32]) << hi_shift) & 0x300u)];
        half4 wu0, wu1;
        unpack_grid8_signed_h(uint32_t(gu), uint32_t(gu >> 32), bu[s_idx], wu0, wu1);

        uint xb = (b << 8) + (ib32 << 5) + (l << 3);
        T4_ACC_GU_HALF8(g0, u0, o0, dlg, dlu, wg0, wg1, wu0, wu1);
        if (n > 1u) T4_ACC_GU_HALF8(g1, u1, o1, dlg, dlu, wg0, wg1, wu0, wu1);
        if (n > 2u) T4_ACC_GU_HALF8(g2, u2, o2, dlg, dlu, wg0, wg1, wu0, wu1);
        if (n > 3u) T4_ACC_GU_HALF8(g3, u3, o3, dlg, dlu, wg0, wg1, wu0, wu1);
    }
    out_g = float4(simd_sum(g0), (n > 1u) ? simd_sum(g1) : 0.0f, (n > 2u) ? simd_sum(g2) : 0.0f, (n > 3u) ? simd_sum(g3) : 0.0f);
    out_u = float4(simd_sum(u0), (n > 1u) ? simd_sum(u1) : 0.0f, (n > 2u) ? simd_sum(u2) : 0.0f, (n > 3u) ? simd_sum(u3) : 0.0f);
}

inline void dot_t4_reg_gu_iq1_s(
    device const uchar* g_row, device const uchar* u_row, device const float* x,
    uint o0, uint o1, uint o2, uint o3, uint n, uint n_in, uint lane, device const IqGrids& grids,
    thread float4& out_g, thread float4& out_u
) {
    uint nb = n_in >> 8;
    uint ib = lane >> 2;
    uint l = lane & 3u;
    uint qh_off = 34u + ib * 2u;
    uint qs_off = 2u + ib * 4u + l;
    uint qh_shift = 3u * l;
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        uint boff = b * 50u;
        device const uchar* bg = g_row + boff;
        uint16_t qhg = load_u16_aligned(bg + qh_off);
        float dlg = load_f16_aligned(bg) * float(2u * ((qhg >> 12) & 7u) + 1u);
        float dg = (qhg & 0x8000u) ? -0.125f : 0.125f;
        uint64_t gg = grids.iq1s_grid[uint(bg[qs_off]) | (((uint(qhg) >> qh_shift) & 7u) << 8)];
        half4 wg0 = half4(as_type<char4>(uint32_t(gg)));
        half4 wg1 = half4(as_type<char4>(uint32_t(gg >> 32)));

        device const uchar* bu = u_row + boff;
        uint16_t qhu = load_u16_aligned(bu + qh_off);
        float dlu = load_f16_aligned(bu) * float(2u * ((qhu >> 12) & 7u) + 1u);
        float du = (qhu & 0x8000u) ? -0.125f : 0.125f;
        uint64_t gu = grids.iq1s_grid[uint(bu[qs_off]) | (((uint(qhu) >> qh_shift) & 7u) << 8)];
        half4 wu0 = half4(as_type<char4>(uint32_t(gu)));
        half4 wu1 = half4(as_type<char4>(uint32_t(gu >> 32)));

        uint xb = (b << 8) + (ib << 5) + (l << 3);
        T4_ACC_GU_IQ1S(g0, u0, o0, dlg, dg, dlu, du, wg0, wg1, wu0, wu1);
        if (n > 1u) T4_ACC_GU_IQ1S(g1, u1, o1, dlg, dg, dlu, du, wg0, wg1, wu0, wu1);
        if (n > 2u) T4_ACC_GU_IQ1S(g2, u2, o2, dlg, dg, dlu, du, wg0, wg1, wu0, wu1);
        if (n > 3u) T4_ACC_GU_IQ1S(g3, u3, o3, dlg, dg, dlu, du, wg0, wg1, wu0, wu1);
    }
    out_g = float4(simd_sum(g0), (n > 1u) ? simd_sum(g1) : 0.0f, (n > 2u) ? simd_sum(g2) : 0.0f, (n > 3u) ? simd_sum(g3) : 0.0f);
    out_u = float4(simd_sum(u0), (n > 1u) ? simd_sum(u1) : 0.0f, (n > 2u) ? simd_sum(u2) : 0.0f, (n > 3u) ? simd_sum(u3) : 0.0f);
}

#define WRITE_GU_SLOT(KOFF, GV, UV) { \
    uint aa = tg_assign[(KOFF)]; \
    hidden[(((aa >> 3) * 8u + (aa & 7u)) * p.ffn_dim) + row] = situ_act((GV) * exp_s, (UV) * exp_s, inv_b, inv_lb, p.situ_beta, p.situ_linear_beta); \
}

// Grid: (ceil(ffn_dim / 4), n_experts = 128, 1), TG: (128, 1, 1) = 4 SIMDs, 1 (gate,up) pair/SIMD.
#define DEFINE_MOE_GATE_UP_GROUPED_KERNEL(NAME, DOT_T4_CALL) \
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
    uint tid                              [[thread_index_in_threadgroup]], \
    uint simd_id                          [[simdgroup_index_in_threadgroup]], \
    uint lane                             [[thread_index_in_simdgroup]] \
) { \
    uint exp_id = tg_id.y; \
    uint cnt = exp_counts[exp_id]; \
    if (cnt == 0u) return; \
    threadgroup uint tg_assign[64]; \
    threadgroup uint tg_xoff[64]; \
    uint off = exp_offsets[exp_id]; \
    if (tid < cnt) { \
        uint a = exp_assignments[off + tid]; \
        tg_assign[tid] = a; \
        tg_xoff[tid] = (a >> 3) * p.d_model; \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    uint row = tg_id.x * 4u + simd_id; \
    if (row >= p.ffn_dim) return; \
    uint64_t rb = uint64_t(p.row_bytes); \
    device const uchar* exp_base = w + uint64_t(exp_id) * uint64_t(2u * p.ffn_dim) * rb; \
    device const uchar* g_ptr = exp_base + uint64_t(row) * rb; \
    device const uchar* u_ptr = exp_base + uint64_t(p.ffn_dim + row) * rb; \
    float exp_s = (p.has_scale != 0u) ? exp_scales[exp_id] : 1.0f; \
    float inv_b = 1.0f / p.situ_beta; \
    float inv_lb = 1.0f / p.situ_linear_beta; \
    for (uint k0 = 0u; k0 < cnt; k0 += 4u) { \
        uint n = min(4u, cnt - k0); \
        uint o0 = tg_xoff[k0]; \
        uint o1 = (n > 1u) ? tg_xoff[k0 + 1u] : o0; \
        uint o2 = (n > 2u) ? tg_xoff[k0 + 2u] : o0; \
        uint o3 = (n > 3u) ? tg_xoff[k0 + 3u] : o0; \
        float4 gv = DOT_T4_CALL(g_ptr); \
        float4 uv = DOT_T4_CALL(u_ptr); \
        if (lane == 0u) { \
            WRITE_GU_SLOT(k0, gv.x, uv.x); \
            if (n > 1u) WRITE_GU_SLOT(k0 + 1u, gv.y, uv.y); \
            if (n > 2u) WRITE_GU_SLOT(k0 + 2u, gv.z, uv.z); \
            if (n > 3u) WRITE_GU_SLOT(k0 + 3u, gv.w, uv.w); \
        } \
    } \
}

#define DEFINE_MOE_GATE_UP_FUSED_GROUPED_KERNEL(NAME, DOT_T4_GU_CALL) \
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
    uint tid                              [[thread_index_in_threadgroup]], \
    uint simd_id                          [[simdgroup_index_in_threadgroup]], \
    uint lane                             [[thread_index_in_simdgroup]] \
) { \
    uint exp_id = tg_id.y; \
    uint cnt = exp_counts[exp_id]; \
    if (cnt == 0u) return; \
    threadgroup uint tg_assign[64]; \
    threadgroup uint tg_xoff[64]; \
    uint off = exp_offsets[exp_id]; \
    if (tid < cnt) { \
        uint a = exp_assignments[off + tid]; \
        tg_assign[tid] = a; \
        tg_xoff[tid] = (a >> 3) * p.d_model; \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    uint row = tg_id.x * 4u + simd_id; \
    if (row >= p.ffn_dim) return; \
    uint64_t rb = uint64_t(p.row_bytes); \
    device const uchar* exp_base = w + uint64_t(exp_id) * uint64_t(2u * p.ffn_dim) * rb; \
    device const uchar* g_ptr = exp_base + uint64_t(row) * rb; \
    device const uchar* u_ptr = exp_base + uint64_t(p.ffn_dim + row) * rb; \
    float exp_s = (p.has_scale != 0u) ? exp_scales[exp_id] : 1.0f; \
    float inv_b = 1.0f / p.situ_beta; \
    float inv_lb = 1.0f / p.situ_linear_beta; \
    for (uint k0 = 0u; k0 < cnt; k0 += 4u) { \
        uint n = min(4u, cnt - k0); \
        uint o0 = tg_xoff[k0]; \
        uint o1 = (n > 1u) ? tg_xoff[k0 + 1u] : o0; \
        uint o2 = (n > 2u) ? tg_xoff[k0 + 2u] : o0; \
        uint o3 = (n > 3u) ? tg_xoff[k0 + 3u] : o0; \
        float4 gv, uv; \
        DOT_T4_GU_CALL; \
        if (lane == 0u) { \
            WRITE_GU_SLOT(k0, gv.x, uv.x); \
            if (n > 1u) WRITE_GU_SLOT(k0 + 1u, gv.y, uv.y); \
            if (n > 2u) WRITE_GU_SLOT(k0 + 2u, gv.z, uv.z); \
            if (n > 3u) WRITE_GU_SLOT(k0 + 3u, gv.w, uv.w); \
        } \
    } \
}

#define GU_T4_F32(P)     dot_t4_reg_f32(P, x, o0, o1, o2, o3, n, p.d_model, lane)
#define GU_T4_F16(P)     dot_t4_reg_f16(P, x, o0, o1, o2, o3, n, p.d_model, lane)
#define GU_T4_BF16(P)    dot_t4_reg_bf16(P, x, o0, o1, o2, o3, n, p.d_model, lane)
#define GU_T4_Q8_0(P)    dot_t4_reg_q8_0(P, x, o0, o1, o2, o3, n, p.d_model, lane)
#define GU_T4_Q2_0(P)    dot_t4_reg_q2_0(P, x, o0, o1, o2, o3, n, p.d_model, lane)
#define GU_T4_NVFP4(P)   dot_t4_reg_nvfp4(P, x, o0, o1, o2, o3, n, p.d_model, lane, grids)
#define GU_T4_Q4_K(P)    dot_t4_reg_q4_k(P, x, o0, o1, o2, o3, n, p.d_model, lane)
#define GU_T4_Q5_K(P)    dot_t4_reg_q5_k(P, x, o0, o1, o2, o3, n, p.d_model, lane)
#define GU_T4_Q6_K(P)    dot_t4_reg_q6_k(P, x, o0, o1, o2, o3, n, p.d_model, lane)
#define GU_T4_IQ4_XS(P)  dot_t4_reg_iq4_xs(P, x, o0, o1, o2, o3, n, p.d_model, lane, grids)
#define GU_T4_IQ3_XXS(P) dot_t4_reg_iq3_xxs(P, x, o0, o1, o2, o3, n, p.d_model, lane, grids)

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

DEFINE_MOE_GATE_UP_FUSED_GROUPED_KERNEL(moe_gate_up_grp_iq2_xxs, dot_t4_reg_gu_iq2_xxs(g_ptr, u_ptr, x, o0, o1, o2, o3, n, p.d_model, lane, grids, gv, uv))
DEFINE_MOE_GATE_UP_FUSED_GROUPED_KERNEL(moe_gate_up_grp_iq2_xs,  dot_t4_reg_gu_iq2_xs(g_ptr, u_ptr, x, o0, o1, o2, o3, n, p.d_model, lane, grids, gv, uv))
DEFINE_MOE_GATE_UP_FUSED_GROUPED_KERNEL(moe_gate_up_grp_iq2_s,   dot_t4_reg_gu_iq2_s(g_ptr, u_ptr, x, o0, o1, o2, o3, n, p.d_model, lane, grids, gv, uv))
DEFINE_MOE_GATE_UP_FUSED_GROUPED_KERNEL(moe_gate_up_grp_iq1_s,   dot_t4_reg_gu_iq1_s(g_ptr, u_ptr, x, o0, o1, o2, o3, n, p.d_model, lane, grids, gv, uv))

#define Q2_ACC_PAIR(A0, A1, OFF) { \
    device const float* xk = hidden + (OFF) + xb; \
    half4 xh0 = half4(*(device const float4*)xk); \
    half4 xh1 = half4(*(device const float4*)(xk + 4u)); \
    (A0) = fma(d0, float(dot(q00, xh0) + dot(q01, xh1)), (A0)); \
    (A1) = fma(d1, float(dot(q10, xh0) + dot(q11, xh1)), (A1)); \
}

#define Q2_WRITE_PAIR(II, WW, S0, S1) { \
    partials[(II) * p.d_model + row0] = (S0) * (WW); \
    if (has_row1) partials[(II) * p.d_model + row1] = (S1) * (WW); \
}

// Specialized dual-row-per-SIMD 4-token Q2_0 MoE Down kernel (45 of 48 MoE down visits):
// Grid: (ceil(d_model / 8), n_experts = 128, 1), TG: (128, 1, 1) = 4 SIMDs x 2 rows = 8 rows/TG.
kernel void moe_down_grp_q2_0(
    device const uchar*   w               [[buffer(0)]],
    device const float*   hidden          [[buffer(1)]],
    device const uint*    exp_counts      [[buffer(2)]],
    device const uint*    exp_offsets     [[buffer(3)]],
    device const uint*    exp_assignments [[buffer(4)]],
    device const float*   expert_weights  [[buffer(5)]],
    device const float*   exp_scales      [[buffer(6)]],
    device float*         partials        [[buffer(7)]],
    device const IqGrids& grids           [[buffer(8)]],
    constant MoeDownParams& p             [[buffer(9)]],
    uint2 tg_id                           [[threadgroup_position_in_grid]],
    uint tid                              [[thread_index_in_threadgroup]],
    uint simd_id                          [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]]
) {
    uint exp_id = tg_id.y;
    uint cnt = exp_counts[exp_id];
    if (cnt == 0u) return;

    threadgroup uint  tg_idx[64];
    threadgroup float tg_w[64];

    uint off = exp_offsets[exp_id];
    float exp_s = (p.has_scale != 0u) ? exp_scales[exp_id] : 1.0f;
    if (tid < cnt) {
        uint a = exp_assignments[off + tid];
        uint idx = (a >> 3) * 8u + (a & 7u);
        tg_idx[tid] = idx;
        tg_w[tid] = expert_weights[idx] * exp_s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row0 = (tg_id.x * 4u + simd_id) * 2u;
    if (row0 >= p.d_model) return;
    bool has_row1 = (row0 + 1u) < p.d_model;
    uint row1 = has_row1 ? (row0 + 1u) : row0;

    uint64_t rb = uint64_t(p.row_bytes);
    uint64_t exp_row_base = uint64_t(exp_id) * uint64_t(p.d_model);
    device const uchar* r0 = w + (exp_row_base + uint64_t(row0)) * rb;
    device const uchar* r1 = w + (exp_row_base + uint64_t(row1)) * rb;

    uint nb = p.ffn_dim >> 6;
    uint sub = lane & 7u;
    uint byte_off = sub << 1;
    uint w_off = sub << 3;

    for (uint k0 = 0u; k0 < cnt; k0 += 4u) {
        uint n = min(4u, cnt - k0);
        uint i0 = tg_idx[k0];
        uint i1 = (n > 1u) ? tg_idx[k0 + 1u] : i0;
        uint i2 = (n > 2u) ? tg_idx[k0 + 2u] : i0;
        uint i3 = (n > 3u) ? tg_idx[k0 + 3u] : i0;
        uint o0 = i0 * p.ffn_dim, o1 = i1 * p.ffn_dim, o2 = i2 * p.ffn_dim, o3 = i3 * p.ffn_dim;

        float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
        float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;

        for (uint b = (lane >> 3); b < nb; b += 4u) {
            uint boff = b * 18u;
            device const uchar* blk0 = r0 + boff;
            float d0 = load_f16_aligned(blk0);
            uint16_t p16_0 = load_u16_aligned(blk0 + 2u + byte_off);
            uchar c0 = uchar(p16_0 & 0xffu);
            uchar c1 = uchar(p16_0 >> 8);
            half4 q00 = half4(uchar4(c0 & 3u, (c0 >> 2) & 3u, (c0 >> 4) & 3u, c0 >> 6)) - half4(1.0h);
            half4 q01 = half4(uchar4(c1 & 3u, (c1 >> 2) & 3u, (c1 >> 4) & 3u, c1 >> 6)) - half4(1.0h);

            device const uchar* blk1 = r1 + boff;
            float d1 = load_f16_aligned(blk1);
            uint16_t p16_1 = load_u16_aligned(blk1 + 2u + byte_off);
            uchar e0 = uchar(p16_1 & 0xffu);
            uchar e1 = uchar(p16_1 >> 8);
            half4 q10 = half4(uchar4(e0 & 3u, (e0 >> 2) & 3u, (e0 >> 4) & 3u, e0 >> 6)) - half4(1.0h);
            half4 q11 = half4(uchar4(e1 & 3u, (e1 >> 2) & 3u, (e1 >> 4) & 3u, e1 >> 6)) - half4(1.0h);

            uint xb = (b << 6) + w_off;
            Q2_ACC_PAIR(a0_0, a1_0, o0);
            if (n > 1u) Q2_ACC_PAIR(a0_1, a1_1, o1);
            if (n > 2u) Q2_ACC_PAIR(a0_2, a1_2, o2);
            if (n > 3u) Q2_ACC_PAIR(a0_3, a1_3, o3);
        }

        float s0_0 = simd_sum(a0_0), s1_0 = simd_sum(a1_0);
        float s0_1 = (n > 1u) ? simd_sum(a0_1) : 0.0f, s1_1 = (n > 1u) ? simd_sum(a1_1) : 0.0f;
        float s0_2 = (n > 2u) ? simd_sum(a0_2) : 0.0f, s1_2 = (n > 2u) ? simd_sum(a1_2) : 0.0f;
        float s0_3 = (n > 3u) ? simd_sum(a0_3) : 0.0f, s1_3 = (n > 3u) ? simd_sum(a1_3) : 0.0f;

        if (lane == 0u) {
            Q2_WRITE_PAIR(i0, tg_w[k0], s0_0, s1_0);
            if (n > 1u) Q2_WRITE_PAIR(i1, tg_w[k0 + 1u], s0_1, s1_1);
            if (n > 2u) Q2_WRITE_PAIR(i2, tg_w[k0 + 2u], s0_2, s1_2);
            if (n > 3u) Q2_WRITE_PAIR(i3, tg_w[k0 + 3u], s0_3, s1_3);
        }
    }
}

// Grid: (ceil(d_model / 4), n_experts = 128, 1), TG: (128, 1, 1) = 4 SIMDs, 1 row/SIMD.
#define DEFINE_MOE_DOWN_GROUPED_KERNEL(NAME, DOT_T4_CALL) \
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
    uint tid                              [[thread_index_in_threadgroup]], \
    uint simd_id                          [[simdgroup_index_in_threadgroup]], \
    uint lane                             [[thread_index_in_simdgroup]] \
) { \
    uint exp_id = tg_id.y; \
    uint cnt = exp_counts[exp_id]; \
    if (cnt == 0u) return; \
    threadgroup uint  tg_idx[64]; \
    threadgroup float tg_w[64]; \
    uint off = exp_offsets[exp_id]; \
    float exp_s = (p.has_scale != 0u) ? exp_scales[exp_id] : 1.0f; \
    if (tid < cnt) { \
        uint a = exp_assignments[off + tid]; \
        uint idx = (a >> 3) * 8u + (a & 7u); \
        tg_idx[tid] = idx; \
        tg_w[tid] = expert_weights[idx] * exp_s; \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    uint row = tg_id.x * 4u + simd_id; \
    if (row >= p.d_model) return; \
    uint64_t rb = uint64_t(p.row_bytes); \
    device const uchar* row_ptr = w + (uint64_t(exp_id) * uint64_t(p.d_model) + uint64_t(row)) * rb; \
    for (uint k0 = 0u; k0 < cnt; k0 += 4u) { \
        uint n = min(4u, cnt - k0); \
        uint i0 = tg_idx[k0]; \
        uint i1 = (n > 1u) ? tg_idx[k0 + 1u] : i0; \
        uint i2 = (n > 2u) ? tg_idx[k0 + 2u] : i0; \
        uint i3 = (n > 3u) ? tg_idx[k0 + 3u] : i0; \
        uint o0 = i0 * p.ffn_dim, o1 = i1 * p.ffn_dim, o2 = i2 * p.ffn_dim, o3 = i3 * p.ffn_dim; \
        float4 rv = DOT_T4_CALL; \
        if (lane == 0u) { \
            partials[i0 * p.d_model + row] = rv.x * tg_w[k0]; \
            if (n > 1u) partials[i1 * p.d_model + row] = rv.y * tg_w[k0 + 1u]; \
            if (n > 2u) partials[i2 * p.d_model + row] = rv.z * tg_w[k0 + 2u]; \
            if (n > 3u) partials[i3 * p.d_model + row] = rv.w * tg_w[k0 + 3u]; \
        } \
    } \
}

DEFINE_MOE_DOWN_GROUPED_KERNEL(moe_down_grp_f32,     dot_t4_reg_f32(row_ptr, hidden, o0, o1, o2, o3, n, p.ffn_dim, lane))
DEFINE_MOE_DOWN_GROUPED_KERNEL(moe_down_grp_f16,     dot_t4_reg_f16(row_ptr, hidden, o0, o1, o2, o3, n, p.ffn_dim, lane))
DEFINE_MOE_DOWN_GROUPED_KERNEL(moe_down_grp_bf16,    dot_t4_reg_bf16(row_ptr, hidden, o0, o1, o2, o3, n, p.ffn_dim, lane))
DEFINE_MOE_DOWN_GROUPED_KERNEL(moe_down_grp_q8_0,    dot_t4_reg_q8_0(row_ptr, hidden, o0, o1, o2, o3, n, p.ffn_dim, lane))
DEFINE_MOE_DOWN_GROUPED_KERNEL(moe_down_grp_nvfp4,   dot_t4_reg_nvfp4(row_ptr, hidden, o0, o1, o2, o3, n, p.ffn_dim, lane, grids))
DEFINE_MOE_DOWN_GROUPED_KERNEL(moe_down_grp_q4_k,    dot_t4_reg_q4_k(row_ptr, hidden, o0, o1, o2, o3, n, p.ffn_dim, lane))
DEFINE_MOE_DOWN_GROUPED_KERNEL(moe_down_grp_q5_k,    dot_t4_reg_q5_k(row_ptr, hidden, o0, o1, o2, o3, n, p.ffn_dim, lane))
DEFINE_MOE_DOWN_GROUPED_KERNEL(moe_down_grp_q6_k,    dot_t4_reg_q6_k(row_ptr, hidden, o0, o1, o2, o3, n, p.ffn_dim, lane))
DEFINE_MOE_DOWN_GROUPED_KERNEL(moe_down_grp_iq4_xs,  dot_t4_reg_iq4_xs(row_ptr, hidden, o0, o1, o2, o3, n, p.ffn_dim, lane, grids))
DEFINE_MOE_DOWN_GROUPED_KERNEL(moe_down_grp_iq3_xxs, dot_t4_reg_iq3_xxs(row_ptr, hidden, o0, o1, o2, o3, n, p.ffn_dim, lane, grids))
DEFINE_MOE_DOWN_GROUPED_KERNEL(moe_down_grp_iq2_xxs, dot_t4_reg_iq2_xxs(row_ptr, hidden, o0, o1, o2, o3, n, p.ffn_dim, lane, grids))
DEFINE_MOE_DOWN_GROUPED_KERNEL(moe_down_grp_iq2_xs,  dot_t4_reg_iq2_xs(row_ptr, hidden, o0, o1, o2, o3, n, p.ffn_dim, lane, grids))
DEFINE_MOE_DOWN_GROUPED_KERNEL(moe_down_grp_iq2_s,   dot_t4_reg_iq2_s(row_ptr, hidden, o0, o1, o2, o3, n, p.ffn_dim, lane, grids))
DEFINE_MOE_DOWN_GROUPED_KERNEL(moe_down_grp_iq1_s,   dot_t4_reg_iq1_s(row_ptr, hidden, o0, o1, o2, o3, n, p.ffn_dim, lane, grids))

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
    device half*        kv_k           [[buffer(6)]],
    device half*        kv_v           [[buffer(7)]],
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
        kv_k[uint64_t(slot) * uint64_t(kv_dim) + off] = half(k_final);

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
        kv_v[uint64_t(slot) * uint64_t(kv_dim) + off] = half(v_final);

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
    device const half*  kv_k           [[buffer(2)]],
    device const half*  kv_v           [[buffer(3)]],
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
    uint out_idx = t * q_dim + h * p.head_dim + tid;
    float g = gate[out_idx];
    out_val *= 1.0f / (1.0f + exp(-g));
    out_heads[out_idx] = out_val;
}

// ============================================================================
// Multi-vector matvec (prototype: IQ2_XXS). Small batches, as in speculative
// verification: each weight is unpacked once and reused for NT token vectors.
// Same layout as the decode `matvec` kernels: one simdgroup covers 4 rows, lane
// = (ib32, block phase). Tokens past t_len repeat the last one; never stored.
// Grid: (ceil(n_out / 16), ceil(t_len / NT), 1), TG: (128, 1, 1).
// Buffers and GemmParams match the `gemm_*` kernels.
// ============================================================================
#define DEFINE_MULTIVEC_IQ2_XXS(NAME, NT) \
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
    uint row0 = (tg_id.x * 4u + simd_id) * 4u; \
    if (row0 >= p.n_out) return; \
    uint t0 = tg_id.y * NT; \
    uint nb = p.n_in >> 8; \
    uint ib32 = lane & 7u; \
    /* acc[t][r]: token t0 + t, row row0 + r. */ \
    float4 acc[NT]; \
    _Pragma("unroll") \
    for (uint t = 0u; t < NT; ++t) { \
        acc[t] = float4(0.0f); \
    } \
    for (uint b = (lane >> 3); b < nb; b += 4u) { \
        uint xb = (b << 8) + (ib32 << 5); \
        /* This lane's 32 inputs of every token, read once for all 4 rows. */ \
        half4 xh[8 * NT]; \
        _Pragma("unroll") \
        for (uint t = 0u; t < NT; ++t) { \
            device const float4* xv = (device const float4*)(x + min(t0 + t, p.t_len - 1u) * p.n_in + xb); \
            _Pragma("unroll") \
            for (uint k = 0u; k < 8u; ++k) { \
                xh[t * 8u + k] = half4(xv[k]); \
            } \
        } \
        _Pragma("unroll") \
        for (uint r = 0u; r < 4u; ++r) { \
            uint row = min(row0 + r, p.n_out - 1u); \
            device const uchar* blk = w + uint64_t(row) * uint64_t(p.row_bytes) + b * 66u; \
            device const uchar* qs = blk + 2u + ib32 * 8u; \
            uint32_t q4  = load_u32_2aligned(qs); \
            uint32_t aux = load_u32_2aligned(qs + 4u); \
            float db = load_f16_aligned(blk) * (0.5f + float(aux >> 28)) * 0.25f; \
            half4 wv[8]; \
            _Pragma("unroll") \
            for (uint j = 0u; j < 4u; ++j) { \
                uint64_t g = grids.iq2xxs_grid[(q4 >> (8u * j)) & 0xffu]; \
                unpack_grid8_signed_h(uint32_t(g), uint32_t(g >> 32), \
                    ksign_7to8((aux >> (7u * j)) & 127u), wv[2u * j], wv[2u * j + 1u]); \
            } \
            _Pragma("unroll") \
            for (uint t = 0u; t < NT; ++t) { \
                half s = 0.0h; \
                _Pragma("unroll") \
                for (uint k = 0u; k < 8u; ++k) { \
                    s += dot(wv[k], xh[t * 8u + k]); \
                } \
                acc[t][r] += db * float(s); \
            } \
        } \
    } \
    _Pragma("unroll") \
    for (uint i = 0u; i < 4u * NT; ++i) { \
        float total = simd_sum(acc[i % NT][i / NT]); \
        uint r = row0 + i / NT; \
        uint t = t0 + i % NT; \
        if (lane == 0u && r < p.n_out && t < p.t_len) { \
            y[t * p.n_out + r] = total; \
        } \
    } \
}

DEFINE_MULTIVEC_IQ2_XXS(multivec2_iq2_xxs, 2u)
DEFINE_MULTIVEC_IQ2_XXS(multivec4_iq2_xxs, 4u)
DEFINE_MULTIVEC_IQ2_XXS(multivec8_iq2_xxs, 8u)

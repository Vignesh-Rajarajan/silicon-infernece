#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// ============================================================================
// Shared constants, lookup tables, and aligned scalar converters
// ============================================================================

struct IqGrids {
    uint64_t iq2xxs_grid[256];
    uint64_t iq2xs_grid[512];
    uint64_t iq2s_grid[1024];
    uint64_t iq1s_grid[2048];
    uint32_t iq3xxs_grid[256];
    uint8_t  ksigns_iq2xs[128];
    int8_t   kvalues_iq4nl[16];
    int8_t   kvalues_fp4[16];
    uint32_t iq3s_grid[512];
};

struct MatvecParams {
    uint n_in;
    uint n_out;
    uint row_bytes;
    uint _pad;
};

// All GGML super-block sizes (18, 34, 50, 66, 74, 82, 98, 136, 144, 176, 210)
// are multiples of 2 bytes and GGUF tensors are 32-byte aligned -> 2-byte aligned!
inline float load_f16_aligned(device const uchar* p) {
    return float(*(device const half*)p);
}

inline uint16_t load_u16_aligned(device const uchar* p) {
    return *(device const uint16_t*)p;
}

inline uint32_t load_u32_2aligned(device const uchar* p) {
    device const uint16_t* p16 = (device const uint16_t*)p;
    return uint32_t(p16[0]) | (uint32_t(p16[1]) << 16);
}

// Exact 7-bit -> 8-bit even-parity sign expansion (replaces ksigns_iq2xs memory lookup).
inline uint8_t ksign_7to8(uint idx) {
    return uint8_t(idx | ((popcount(idx) & 1u) << 7));
}

inline float bf16_bits_to_f32(uint16_t bits) {
    return as_type<float>(uint32_t(bits) << 16);
}

inline float ue4m3_to_f32_half(uint8_t bits) {
    uint exp = (bits >> 3) & 0x0fu;
    uint mant = bits & 0x07u;
    float raw;
    if (exp == 0u) {
        raw = (mant == 0u) ? 0.0f : float(mant) * (1.0f / 512.0f);
    } else if (exp == 15u && mant == 7u) {
        raw = NAN;
    } else {
        raw = (1.0f + float(mant) * 0.125f) * ldexp(1.0f, int(exp) - 7);
    }
    return raw * 0.5f;
}

inline void get_scale_min_k4(uint j, device const uchar* q, thread uint& sc, thread uint& m) {
    if (j < 4u) {
        sc = q[j] & 63u;
        m  = q[j + 4u] & 63u;
    } else {
        sc = (q[j + 4u] & 0x0fu) | ((q[j - 4u] >> 6) << 4);
        m  = (q[j + 4u] >> 4)    | ((q[j] >> 6) << 4);
    }
}

// ============================================================================
// High-bandwidth / 2x-FP16-ALU dual-row (and quad-row Q2_0) dot-product helpers
//
// Key Apple M2 optimizations:
//   1. `device const IqGrids&` -> L1 data cache instead of uniform constant cache.
//   2. `as_type<uchar4>` / `as_type<char4>` + `half4`/`half2` inner dot products
//      (Apple M2 executes FP16 at 2x FP32 rate: 7.2 vs 3.6 TFLOP/s), while
//      accumulating scaled block totals in FP32 (`float`) to preserve 1.000000 cos.
//   3. Direct 2-byte-aligned `half` / `uint16_t` loads (no byte-by-byte rebuild).
//   4. Dual-row (`dot_row2_*`) and quad-row (`dot_row4_q2_0`) `x` reuse.
// ============================================================================

inline float2 dot_row2_f32(
    device const uchar* row0,
    device const uchar* row1,
    device const float* x,
    uint n_in,
    uint lane
) {
    device const float4* w0 = (device const float4*)row0;
    device const float4* w1 = (device const float4*)row1;
    device const float4* x4 = (device const float4*)x;
    uint n4 = n_in >> 2;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint i = lane; i < n4; i += 32u) {
        float4 xv = x4[i];
        acc0 += dot(w0[i], xv);
        acc1 += dot(w1[i], xv);
    }
    return float2(simd_sum(acc0), simd_sum(acc1));
}

inline float2 dot_row2_f16(
    device const uchar* row0,
    device const uchar* row1,
    device const float* x,
    uint n_in,
    uint lane
) {
    device const half4* w0 = (device const half4*)row0;
    device const half4* w1 = (device const half4*)row1;
    device const float4* x4 = (device const float4*)x;
    uint n4 = n_in >> 2;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint i = lane; i < n4; i += 32u) {
        half4 xh = half4(x4[i]);
        acc0 += float(dot(w0[i], xh));
        acc1 += float(dot(w1[i], xh));
    }
    return float2(simd_sum(acc0), simd_sum(acc1));
}

inline float2 dot_row2_bf16(
    device const uchar* row0,
    device const uchar* row1,
    device const float* x,
    uint n_in,
    uint lane
) {
    device const ushort4* w0 = (device const ushort4*)row0;
    device const ushort4* w1 = (device const ushort4*)row1;
    device const float4* x4 = (device const float4*)x;
    uint n4 = n_in >> 2;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint i = lane; i < n4; i += 32u) {
        float4 xv = x4[i];
        ushort4 u0 = w0[i];
        ushort4 u1 = w1[i];
        float4 f0 = float4(bf16_bits_to_f32(u0.x), bf16_bits_to_f32(u0.y), bf16_bits_to_f32(u0.z), bf16_bits_to_f32(u0.w));
        float4 f1 = float4(bf16_bits_to_f32(u1.x), bf16_bits_to_f32(u1.y), bf16_bits_to_f32(u1.z), bf16_bits_to_f32(u1.w));
        acc0 += dot(f0, xv);
        acc1 += dot(f1, xv);
    }
    return float2(simd_sum(acc0), simd_sum(acc1));
}

// Vectorized Q8_0: 8 lanes/block (4 blocks/iter), 4-byte loads + half4 dot.
inline float2 dot_row2_q8_0(
    device const uchar* row0,
    device const uchar* row1,
    device const float* x,
    uint n_in,
    uint lane
) {
    uint nb = n_in >> 5;
    uint q4 = (lane & 7u) << 2;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint b = (lane >> 3); b < nb; b += 4u) {
        half4 xh = half4(*(device const float4*)(x + (b << 5) + q4));
        uint off = b * 34u;
        device const uchar* b0 = row0 + off;
        device const uchar* b1 = row1 + off;
        float d0 = load_f16_aligned(b0);
        float d1 = load_f16_aligned(b1);
        half4 w0 = half4(as_type<char4>(load_u32_2aligned(b0 + 2u + q4)));
        half4 w1 = half4(as_type<char4>(load_u32_2aligned(b1 + 2u + q4)));
        acc0 = fma(d0, float(dot(w0, xh)), acc0);
        acc1 = fma(d1, float(dot(w1, xh)), acc1);
    }
    return float2(simd_sum(acc0), simd_sum(acc1));
}

inline float4 dot_row4_q8_0(
    device const uchar* row0,
    device const uchar* row1,
    device const uchar* row2,
    device const uchar* row3,
    device const float* x,
    uint n_in,
    uint lane
) {
    uint nb = n_in >> 5;
    uint q4 = (lane & 7u) << 2;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    for (uint b = (lane >> 3); b < nb; b += 4u) {
        half4 xh = half4(*(device const float4*)(x + (b << 5) + q4));
        uint off = b * 34u;
        device const uchar* b0 = row0 + off;
        device const uchar* b1 = row1 + off;
        device const uchar* b2 = row2 + off;
        device const uchar* b3 = row3 + off;
        float d0 = load_f16_aligned(b0);
        float d1 = load_f16_aligned(b1);
        float d2 = load_f16_aligned(b2);
        float d3 = load_f16_aligned(b3);
        half4 w0 = half4(as_type<char4>(load_u32_2aligned(b0 + 2u + q4)));
        half4 w1 = half4(as_type<char4>(load_u32_2aligned(b1 + 2u + q4)));
        half4 w2 = half4(as_type<char4>(load_u32_2aligned(b2 + 2u + q4)));
        half4 w3 = half4(as_type<char4>(load_u32_2aligned(b3 + 2u + q4)));
        acc0 = fma(d0, float(dot(w0, xh)), acc0);
        acc1 = fma(d1, float(dot(w1, xh)), acc1);
        acc2 = fma(d2, float(dot(w2, xh)), acc2);
        acc3 = fma(d3, float(dot(w3, xh)), acc3);
    }
    return float4(simd_sum(acc0), simd_sum(acc1), simd_sum(acc2), simd_sum(acc3));
}

// Vectorized Q2_0: 16 lanes/block (2 blocks/iter), float4 x load + half4 dot.
inline float dot_blk_q2_0_v4(device const uchar* blk, uint byte_idx, half4 xh) {
    float d = load_f16_aligned(blk);
    uchar p = blk[2u + byte_idx];
    half4 q = half4(uchar4(p & 3u, (p >> 2) & 3u, (p >> 4) & 3u, p >> 6)) - half4(1.0h);
    return d * float(dot(q, xh));
}

inline float2 dot_row2_q2_0(
    device const uchar* row0,
    device const uchar* row1,
    device const float* x,
    uint n_in,
    uint lane
) {
    uint nb = n_in >> 6;
    uint byte_idx = lane & 15u;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint b = (lane >> 4); b < nb; b += 2u) {
        half4 xh = half4(*(device const float4*)(x + (b << 6) + (byte_idx << 2)));
        uint off = b * 18u;
        acc0 += dot_blk_q2_0_v4(row0 + off, byte_idx, xh);
        acc1 += dot_blk_q2_0_v4(row1 + off, byte_idx, xh);
    }
    return float2(simd_sum(acc0), simd_sum(acc1));
}

// Quad-row vectorized Q2_0 dot product (45 of 48 MoE down projections).
inline float4 dot_row4_q2_0(
    device const uchar* row0,
    device const uchar* row1,
    device const uchar* row2,
    device const uchar* row3,
    device const float* x,
    uint n_in,
    uint lane
) {
    uint nb = n_in >> 6;
    uint byte_idx = lane & 15u;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    for (uint b = (lane >> 4); b < nb; b += 2u) {
        half4 xh = half4(*(device const float4*)(x + (b << 6) + (byte_idx << 2)));
        uint off = b * 18u;
        acc0 += dot_blk_q2_0_v4(row0 + off, byte_idx, xh);
        acc1 += dot_blk_q2_0_v4(row1 + off, byte_idx, xh);
        acc2 += dot_blk_q2_0_v4(row2 + off, byte_idx, xh);
        acc3 += dot_blk_q2_0_v4(row3 + off, byte_idx, xh);
    }
    return float4(simd_sum(acc0), simd_sum(acc1), simd_sum(acc2), simd_sum(acc3));
}

inline float2 dot_row2_nvfp4(
    device const uchar* row0,
    device const uchar* row1,
    device const float* x,
    uint n_in,
    uint lane,
    device const IqGrids& grids
) {
    uint nb = n_in >> 6;
    uint s = lane >> 3;
    uint j = lane & 7u;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        uint base = (b << 6) + (s << 4) + j;
        float x0 = x[base];
        float x1 = x[base + 8u];

        device const uchar* b0 = row0 + b * 36u;
        float sc0 = ue4m3_to_f32_half(b0[s]);
        uchar q0 = b0[4u + s * 8u + j];
        acc0 = fma(sc0, fma(float(grids.kvalues_fp4[q0 & 0x0fu]), x0, float(grids.kvalues_fp4[q0 >> 4]) * x1), acc0);

        device const uchar* b1 = row1 + b * 36u;
        float sc1 = ue4m3_to_f32_half(b1[s]);
        uchar q1 = b1[4u + s * 8u + j];
        acc1 = fma(sc1, fma(float(grids.kvalues_fp4[q1 & 0x0fu]), x0, float(grids.kvalues_fp4[q1 >> 4]) * x1), acc1);
    }
    return float2(simd_sum(acc0), simd_sum(acc1));
}

inline float dot_blk_q4_k(
    device const uchar* blk,
    uint is,
    uint j,
    uint l_start,
    half4 xh0,
    half4 xh1,
    float sum0,
    float sum1
) {
    float d = load_f16_aligned(blk);
    float dmin = load_f16_aligned(blk + 2u);
    device const uchar* scales = blk + 4u;
    device const uchar* qs = blk + 16u + (j >> 1) + l_start;

    uint sc1, m1, sc2, m2;
    get_scale_min_k4(is, scales, sc1, m1);
    get_scale_min_k4(is + 1u, scales, sc2, m2);

    uchar4 q = as_type<uchar4>(load_u32_2aligned(qs));
    half4 lo = half4(q & uchar4(0x0fu));
    half4 hi = half4(q >> uchar4(4u));
    float p0 = fma(d * float(sc1), float(dot(lo, xh0)), -(dmin * float(m1)) * sum0);
    float p1 = fma(d * float(sc2), float(dot(hi, xh1)), -(dmin * float(m2)) * sum1);
    return p0 + p1;
}

inline float2 dot_row2_q4_k(
    device const uchar* row0,
    device const uchar* row1,
    device const float* x,
    uint n_in,
    uint lane
) {
    uint nb = n_in >> 8;
    uint chunk = lane >> 3;
    uint is = chunk << 1;
    uint l_start = (lane & 7u) << 2;
    uint j = chunk << 6;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        uint x_base = (b << 8) + j + l_start;
        float4 xv0 = *(device const float4*)(x + x_base);
        float4 xv1 = *(device const float4*)(x + x_base + 32u);
        half4 xh0 = half4(xv0);
        half4 xh1 = half4(xv1);
        float sum0 = (xv0.x + xv0.y) + (xv0.z + xv0.w);
        float sum1 = (xv1.x + xv1.y) + (xv1.z + xv1.w);

        acc0 += dot_blk_q4_k(row0 + b * 144u, is, j, l_start, xh0, xh1, sum0, sum1);
        acc1 += dot_blk_q4_k(row1 + b * 144u, is, j, l_start, xh0, xh1, sum0, sum1);
    }
    return float2(simd_sum(acc0), simd_sum(acc1));
}

inline float dot_chunk32_q4_k(
    device const uchar* blk,
    uint chunk,
    uint half_c,
    half4 x0, half4 x1, half4 x2, half4 x3,
    half4 y0, half4 y1, half4 y2, half4 y3,
    float sum0, float sum1
) {
    half2 dm = *(device const half2*)blk;
    float d = float(dm.x);
    float dmin = float(dm.y);
    device const uint32_t* sc32 = (device const uint32_t*)(blk + 4u);
    uint sh = (chunk & 1u) << 4;
    uint32_t w0 = sc32[0] >> sh;
    uint32_t w1 = sc32[1] >> sh;
    uint32_t w2 = sc32[2] >> sh;
    bool lo_c = (chunk < 2u);
    uint sc1 = select((w2 & 15u) | ((w0 >> 2) & 0x30u),         w0 & 63u,        lo_c);
    uint m1  = select(((w2 >> 4) & 15u) | ((w1 >> 2) & 0x30u),  w1 & 63u,        lo_c);
    uint sc2 = select(((w2 >> 8) & 15u) | ((w0 >> 10) & 0x30u), (w0 >> 8) & 63u, lo_c);
    uint m2  = select(((w2 >> 12) & 15u) | ((w1 >> 10) & 0x30u),(w1 >> 8) & 63u, lo_c);
    uint4 q16 = *(device const uint4*)(blk + 16u + (chunk << 5) + (half_c << 4));
    uchar4 q0 = as_type<uchar4>(q16.x);
    uchar4 q1 = as_type<uchar4>(q16.y);
    uchar4 q2 = as_type<uchar4>(q16.z);
    uchar4 q3 = as_type<uchar4>(q16.w);
    half s_lo = dot(half4(q0 & uchar4(0x0fu)), x0) + dot(half4(q1 & uchar4(0x0fu)), x1)
              + dot(half4(q2 & uchar4(0x0fu)), x2) + dot(half4(q3 & uchar4(0x0fu)), x3);
    half s_hi = dot(half4(q0 >> uchar4(4u)), y0) + dot(half4(q1 >> uchar4(4u)), y1)
              + dot(half4(q2 >> uchar4(4u)), y2) + dot(half4(q3 >> uchar4(4u)), y3);
    float p0 = fma(d * float(sc1), float(s_lo), -(dmin * float(m1)) * sum0);
    float p1 = fma(d * float(sc2), float(s_hi), -(dmin * float(m2)) * sum1);
    return p0 + p1;
}

inline float4 dot_row4_q4_k(
    device const uchar* row0,
    device const uchar* row1,
    device const uchar* row2,
    device const uchar* row3,
    device const float* x,
    uint n_in,
    uint lane
) {
    uint nb = n_in >> 8;
    uint lane8 = lane & 7u;
    uint chunk = lane8 >> 1;
    uint half_c = lane8 & 1u;
    uint x_off = (chunk << 6) + (half_c << 4);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint b = (lane >> 3); b < nb; b += 4u) {
        device const float4* xb = (device const float4*)(x + (b << 8) + x_off);
        float4 fx0 = xb[0], fx1 = xb[1], fx2 = xb[2], fx3 = xb[3];
        float4 fy0 = xb[8], fy1 = xb[9], fy2 = xb[10], fy3 = xb[11];
        float4 sx = (fx0 + fx1) + (fx2 + fx3);
        float4 sy = (fy0 + fy1) + (fy2 + fy3);
        float sum0 = (sx.x + sx.y) + (sx.z + sx.w);
        float sum1 = (sy.x + sy.y) + (sy.z + sy.w);
        half4 x0 = half4(fx0), x1 = half4(fx1), x2 = half4(fx2), x3 = half4(fx3);
        half4 y0 = half4(fy0), y1 = half4(fy1), y2 = half4(fy2), y3 = half4(fy3);
        uint off = b * 144u;
        acc0 += dot_chunk32_q4_k(row0 + off, chunk, half_c, x0, x1, x2, x3, y0, y1, y2, y3, sum0, sum1);
        acc1 += dot_chunk32_q4_k(row1 + off, chunk, half_c, x0, x1, x2, x3, y0, y1, y2, y3, sum0, sum1);
        acc2 += dot_chunk32_q4_k(row2 + off, chunk, half_c, x0, x1, x2, x3, y0, y1, y2, y3, sum0, sum1);
        acc3 += dot_chunk32_q4_k(row3 + off, chunk, half_c, x0, x1, x2, x3, y0, y1, y2, y3, sum0, sum1);
    }
    return float4(simd_sum(acc0), simd_sum(acc1), simd_sum(acc2), simd_sum(acc3));
}

inline float dot_blk_q5_k(
    device const uchar* blk,
    uint is,
    uint j,
    uint l_start,
    uchar u1,
    uchar u2,
    half4 xh0,
    half4 xh1,
    float sum0,
    float sum1
) {
    float d = load_f16_aligned(blk);
    float dmin = load_f16_aligned(blk + 2u);
    device const uchar* scales = blk + 4u;
    device const uchar* qh = blk + 16u + l_start;
    device const uchar* qs = blk + 48u + (j >> 1) + l_start;

    uint sc1, m1, sc2, m2;
    get_scale_min_k4(is, scales, sc1, m1);
    get_scale_min_k4(is + 1u, scales, sc2, m2);

    uchar4 q = as_type<uchar4>(load_u32_2aligned(qs));
    uchar4 h = as_type<uchar4>(load_u32_2aligned(qh));
    uchar4 hi1 = select(uchar4(0u), uchar4(16u), (h & uchar4(u1)) != uchar4(0u));
    uchar4 hi2 = select(uchar4(0u), uchar4(16u), (h & uchar4(u2)) != uchar4(0u));
    half4 lo = half4((q & uchar4(0x0fu)) + hi1);
    half4 hi = half4((q >> uchar4(4u)) + hi2);
    float p0 = fma(d * float(sc1), float(dot(lo, xh0)), -(dmin * float(m1)) * sum0);
    float p1 = fma(d * float(sc2), float(dot(hi, xh1)), -(dmin * float(m2)) * sum1);
    return p0 + p1;
}

inline float2 dot_row2_q5_k(
    device const uchar* row0,
    device const uchar* row1,
    device const float* x,
    uint n_in,
    uint lane
) {
    uint nb = n_in >> 8;
    uint chunk = lane >> 3;
    uint is = chunk << 1;
    uint l_start = (lane & 7u) << 2;
    uint j = chunk << 6;
    uchar u1 = uchar(1u << (chunk << 1));
    uchar u2 = uchar(2u << (chunk << 1));
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        uint x_base = (b << 8) + j + l_start;
        float4 xv0 = *(device const float4*)(x + x_base);
        float4 xv1 = *(device const float4*)(x + x_base + 32u);
        half4 xh0 = half4(xv0);
        half4 xh1 = half4(xv1);
        float sum0 = (xv0.x + xv0.y) + (xv0.z + xv0.w);
        float sum1 = (xv1.x + xv1.y) + (xv1.z + xv1.w);

        acc0 += dot_blk_q5_k(row0 + b * 176u, is, j, l_start, u1, u2, xh0, xh1, sum0, sum1);
        acc1 += dot_blk_q5_k(row1 + b * 176u, is, j, l_start, u1, u2, xh0, xh1, sum0, sum1);
    }
    return float2(simd_sum(acc0), simd_sum(acc1));
}

inline float4 dot_row4_q5_k(
    device const uchar* row0,
    device const uchar* row1,
    device const uchar* row2,
    device const uchar* row3,
    device const float* x,
    uint n_in,
    uint lane
) {
    uint nb = n_in >> 8;
    uint chunk = lane >> 3;
    uint is = chunk << 1;
    uint l_start = (lane & 7u) << 2;
    uint j = chunk << 6;
    uchar u1 = uchar(1u << (chunk << 1));
    uchar u2 = uchar(2u << (chunk << 1));
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        uint x_base = (b << 8) + j + l_start;
        float4 xv0 = *(device const float4*)(x + x_base);
        float4 xv1 = *(device const float4*)(x + x_base + 32u);
        half4 xh0 = half4(xv0);
        half4 xh1 = half4(xv1);
        float sum0 = (xv0.x + xv0.y) + (xv0.z + xv0.w);
        float sum1 = (xv1.x + xv1.y) + (xv1.z + xv1.w);
        uint off = b * 176u;
        acc0 += dot_blk_q5_k(row0 + off, is, j, l_start, u1, u2, xh0, xh1, sum0, sum1);
        acc1 += dot_blk_q5_k(row1 + off, is, j, l_start, u1, u2, xh0, xh1, sum0, sum1);
        acc2 += dot_blk_q5_k(row2 + off, is, j, l_start, u1, u2, xh0, xh1, sum0, sum1);
        acc3 += dot_blk_q5_k(row3 + off, is, j, l_start, u1, u2, xh0, xh1, sum0, sum1);
    }
    return float4(simd_sum(acc0), simd_sum(acc1), simd_sum(acc2), simd_sum(acc3));
}

inline float dot_blk_q6_k(
    device const uchar* blk,
    uint half_idx,
    uint l_start,
    uint is,
    half2 x0,
    half2 x1,
    half2 x2,
    half2 x3
) {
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

    float s = float(int8_t(sc_h[is]))       * float(dot(q1, x0))
            + float(int8_t(sc_h[is + 2u]))  * float(dot(q2, x1))
            + float(int8_t(sc_h[is + 4u]))  * float(dot(q3, x2))
            + float(int8_t(sc_h[is + 6u]))  * float(dot(q4, x3));
    return d * s;
}

inline float2 dot_row2_q6_k(
    device const uchar* row0,
    device const uchar* row1,
    device const float* x,
    uint n_in,
    uint lane
) {
    uint nb = n_in >> 8;
    uint half_idx = lane >> 4;
    uint l_start = (lane & 15u) << 1;
    uint is = l_start >> 4;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        uint x_base = (b << 8) + (half_idx << 7) + l_start;
        half2 x0 = half2(*(device const float2*)(x + x_base));
        half2 x1 = half2(*(device const float2*)(x + x_base + 32u));
        half2 x2 = half2(*(device const float2*)(x + x_base + 64u));
        half2 x3 = half2(*(device const float2*)(x + x_base + 96u));

        acc0 += dot_blk_q6_k(row0 + b * 210u, half_idx, l_start, is, x0, x1, x2, x3);
        acc1 += dot_blk_q6_k(row1 + b * 210u, half_idx, l_start, is, x0, x1, x2, x3);
    }
    return float2(simd_sum(acc0), simd_sum(acc1));
}

inline float4 dot_row4_q6_k(
    device const uchar* row0,
    device const uchar* row1,
    device const uchar* row2,
    device const uchar* row3,
    device const float* x,
    uint n_in,
    uint lane
) {
    uint nb = n_in >> 8;
    uint half_idx = lane >> 4;
    uint l_start = (lane & 15u) << 1;
    uint is = l_start >> 4;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        uint x_base = (b << 8) + (half_idx << 7) + l_start;
        half2 x0 = half2(*(device const float2*)(x + x_base));
        half2 x1 = half2(*(device const float2*)(x + x_base + 32u));
        half2 x2 = half2(*(device const float2*)(x + x_base + 64u));
        half2 x3 = half2(*(device const float2*)(x + x_base + 96u));
        uint off = b * 210u;
        acc0 += dot_blk_q6_k(row0 + off, half_idx, l_start, is, x0, x1, x2, x3);
        acc1 += dot_blk_q6_k(row1 + off, half_idx, l_start, is, x0, x1, x2, x3);
        acc2 += dot_blk_q6_k(row2 + off, half_idx, l_start, is, x0, x1, x2, x3);
        acc3 += dot_blk_q6_k(row3 + off, half_idx, l_start, is, x0, x1, x2, x3);
    }
    return float4(simd_sum(acc0), simd_sum(acc1), simd_sum(acc2), simd_sum(acc3));
}

inline float dot_blk_iq4_xs(
    device const uchar* blk,
    uint ib,
    uint j_start,
    half4 xh0,
    half4 xh1,
    device const IqGrids& grids
) {
    float d = load_f16_aligned(blk);
    uint16_t scales_h = load_u16_aligned(blk + 2u);
    uint lo = (blk[4u + (ib >> 1)] >> (4u * (ib & 1u))) & 0x0fu;
    uint hi = (scales_h >> (2u * ib)) & 0x03u;
    float dl = d * float(int(lo | (hi << 4)) - 32);

    device const uchar* q = blk + 8u + (ib << 4) + j_start;
    uchar q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3];
    half4 w0 = half4(
        grids.kvalues_iq4nl[q0 & 0x0fu],
        grids.kvalues_iq4nl[q1 & 0x0fu],
        grids.kvalues_iq4nl[q2 & 0x0fu],
        grids.kvalues_iq4nl[q3 & 0x0fu]
    );
    half4 w1 = half4(
        grids.kvalues_iq4nl[q0 >> 4],
        grids.kvalues_iq4nl[q1 >> 4],
        grids.kvalues_iq4nl[q2 >> 4],
        grids.kvalues_iq4nl[q3 >> 4]
    );
    return dl * float(dot(w0, xh0) + dot(w1, xh1));
}

inline float2 dot_row2_iq4_xs(
    device const uchar* row0,
    device const uchar* row1,
    device const float* x,
    uint n_in,
    uint lane,
    device const IqGrids& grids
) {
    uint nb = n_in >> 8;
    uint ib = lane >> 2;
    uint j_start = (lane & 3u) << 2;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        uint x_base = (b << 8) + (ib << 5) + j_start;
        half4 xh0 = half4(*(device const float4*)(x + x_base));
        half4 xh1 = half4(*(device const float4*)(x + x_base + 16u));

        acc0 += dot_blk_iq4_xs(row0 + b * 136u, ib, j_start, xh0, xh1, grids);
        acc1 += dot_blk_iq4_xs(row1 + b * 136u, ib, j_start, xh0, xh1, grids);
    }
    return float2(simd_sum(acc0), simd_sum(acc1));
}

inline float4 dot_row4_iq4_xs(
    device const uchar* row0,
    device const uchar* row1,
    device const uchar* row2,
    device const uchar* row3,
    device const float* x,
    uint n_in,
    uint lane,
    device const IqGrids& grids
) {
    uint nb = n_in >> 8;
    uint ib = lane >> 2;
    uint j_start = (lane & 3u) << 2;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        uint x_base = (b << 8) + (ib << 5) + j_start;
        half4 xh0 = half4(*(device const float4*)(x + x_base));
        half4 xh1 = half4(*(device const float4*)(x + x_base + 16u));
        uint off = b * 136u;
        acc0 += dot_blk_iq4_xs(row0 + off, ib, j_start, xh0, xh1, grids);
        acc1 += dot_blk_iq4_xs(row1 + off, ib, j_start, xh0, xh1, grids);
        acc2 += dot_blk_iq4_xs(row2 + off, ib, j_start, xh0, xh1, grids);
        acc3 += dot_blk_iq4_xs(row3 + off, ib, j_start, xh0, xh1, grids);
    }
    return float4(simd_sum(acc0), simd_sum(acc1), simd_sum(acc2), simd_sum(acc3));
}

// Branchless FP16 signed-magnitude dot product over 8 grid bytes:
// Uses `as_type<uchar4>` (0 shift/mask ops) + `select` + `half4` dot (2x M2 ALU rate).
inline half dot_grid8_signed_half(uint32_t lo, uint32_t hi, uint8_t signs, half4 xh0, half4 xh1) {
    half4 m0 = half4(as_type<uchar4>(lo));
    half4 m1 = half4(as_type<uchar4>(hi));
    half4 sx0 = select(xh0, -xh0, (uchar4(signs) & uchar4(0x01u, 0x02u, 0x04u, 0x08u)) != uchar4(0u));
    half4 sx1 = select(xh1, -xh1, (uchar4(signs) & uchar4(0x10u, 0x20u, 0x40u, 0x80u)) != uchar4(0u));
    return dot(m0, sx0) + dot(m1, sx1);
}

inline float dot_grid8_signed_h(uint32_t lo, uint32_t hi, uint8_t signs, half4 xh0, half4 xh1) {
    return float(dot_grid8_signed_half(lo, hi, signs, xh0, xh1));
}

inline float dot_blk_iq3_xxs(
    device const uchar* blk,
    uint ib32,
    uint l,
    half4 xh0,
    half4 xh1,
    device const IqGrids& grids
) {
    float d = load_f16_aligned(blk);
    uint32_t aux32 = load_u32_2aligned(blk + 66u + ib32 * 4u);
    float db = d * (0.5f + float(aux32 >> 28)) * 0.5f;
    uint8_t signs = ksign_7to8((aux32 >> (7u * l)) & 127u);

    device const uchar* qs = blk + 2u + ib32 * 8u;
    uint32_t g1 = grids.iq3xxs_grid[qs[2u * l]];
    uint32_t g2 = grids.iq3xxs_grid[qs[2u * l + 1u]];
    return db * dot_grid8_signed_h(g1, g2, signs, xh0, xh1);
}

inline float2 dot_row2_iq3_xxs(
    device const uchar* row0,
    device const uchar* row1,
    device const float* x,
    uint n_in,
    uint lane,
    device const IqGrids& grids
) {
    uint nb = n_in >> 8;
    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        uint x_base = (b << 8) + (ib32 << 5) + (l << 3);
        half4 xh0 = half4(*(device const float4*)(x + x_base));
        half4 xh1 = half4(*(device const float4*)(x + x_base + 4u));

        acc0 += dot_blk_iq3_xxs(row0 + b * 98u, ib32, l, xh0, xh1, grids);
        acc1 += dot_blk_iq3_xxs(row1 + b * 98u, ib32, l, xh0, xh1, grids);
    }
    return float2(simd_sum(acc0), simd_sum(acc1));
}

inline float dot_ib32_iq3_xxs(
    device const uchar* blk,
    uint ib32,
    half4 x0, half4 x1, half4 x2, half4 x3,
    half4 x4, half4 x5, half4 x6, half4 x7,
    device const IqGrids& grids
) {
    uint32_t aux = load_u32_2aligned(blk + 66u + ib32 * 4u);
    float db = load_f16_aligned(blk) * (0.5f + float(aux >> 28)) * 0.5f;
    device const uchar* qs = blk + 2u + ib32 * 8u;
    uint32_t q0 = load_u32_2aligned(qs);
    uint32_t q1 = load_u32_2aligned(qs + 4u);
    half s = dot_grid8_signed_half(grids.iq3xxs_grid[q0 & 0xffu], grids.iq3xxs_grid[(q0 >> 8) & 0xffu], ksign_7to8(aux & 127u), x0, x1)
           + dot_grid8_signed_half(grids.iq3xxs_grid[(q0 >> 16) & 0xffu], grids.iq3xxs_grid[q0 >> 24], ksign_7to8((aux >> 7) & 127u), x2, x3)
           + dot_grid8_signed_half(grids.iq3xxs_grid[q1 & 0xffu], grids.iq3xxs_grid[(q1 >> 8) & 0xffu], ksign_7to8((aux >> 14) & 127u), x4, x5)
           + dot_grid8_signed_half(grids.iq3xxs_grid[(q1 >> 16) & 0xffu], grids.iq3xxs_grid[q1 >> 24], ksign_7to8((aux >> 21) & 127u), x6, x7);
    return db * float(s);
}

inline float4 dot_row4_iq3_xxs(
    device const uchar* row0,
    device const uchar* row1,
    device const uchar* row2,
    device const uchar* row3,
    device const float* x,
    uint n_in,
    uint lane,
    device const IqGrids& grids
) {
    uint nb = n_in >> 8;
    uint ib32 = lane & 7u;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint b = (lane >> 3); b < nb; b += 4u) {
        device const float4* xb = (device const float4*)(x + (b << 8) + (ib32 << 5));
        half4 x0 = half4(xb[0]), x1 = half4(xb[1]), x2 = half4(xb[2]), x3 = half4(xb[3]);
        half4 x4 = half4(xb[4]), x5 = half4(xb[5]), x6 = half4(xb[6]), x7 = half4(xb[7]);
        uint off = b * 98u;
        acc0 += dot_ib32_iq3_xxs(row0 + off, ib32, x0, x1, x2, x3, x4, x5, x6, x7, grids);
        acc1 += dot_ib32_iq3_xxs(row1 + off, ib32, x0, x1, x2, x3, x4, x5, x6, x7, grids);
        acc2 += dot_ib32_iq3_xxs(row2 + off, ib32, x0, x1, x2, x3, x4, x5, x6, x7, grids);
        acc3 += dot_ib32_iq3_xxs(row3 + off, ib32, x0, x1, x2, x3, x4, x5, x6, x7, grids);
    }
    return float4(simd_sum(acc0), simd_sum(acc1), simd_sum(acc2), simd_sum(acc3));
}

inline float2 dot_row2_iq2_xxs(
    device const uchar* row0,
    device const uchar* row1,
    device const float* x,
    uint n_in,
    uint lane,
    device const IqGrids& grids
) {
    uint nb = n_in >> 8;
    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        uint x_base = (b << 8) + (ib32 << 5) + (l << 3);
        half4 xh0 = half4(*(device const float4*)(x + x_base));
        half4 xh1 = half4(*(device const float4*)(x + x_base + 4u));

        device const uchar* b0 = row0 + b * 66u;
        float d0 = load_f16_aligned(b0);
        device const uchar* qs0 = b0 + 2u + ib32 * 8u;
        uint32_t aux0 = load_u32_2aligned(qs0 + 4u);
        float db0 = d0 * (0.5f + float(aux0 >> 28)) * 0.25f;
        uint64_t g0 = grids.iq2xxs_grid[qs0[l]];
        uint8_t s0 = ksign_7to8((aux0 >> (7u * l)) & 127u);
        acc0 = fma(db0, dot_grid8_signed_h(uint32_t(g0), uint32_t(g0 >> 32), s0, xh0, xh1), acc0);

        device const uchar* b1 = row1 + b * 66u;
        float d1 = load_f16_aligned(b1);
        device const uchar* qs1 = b1 + 2u + ib32 * 8u;
        uint32_t aux1 = load_u32_2aligned(qs1 + 4u);
        float db1 = d1 * (0.5f + float(aux1 >> 28)) * 0.25f;
        uint64_t g1 = grids.iq2xxs_grid[qs1[l]];
        uint8_t s1 = ksign_7to8((aux1 >> (7u * l)) & 127u);
        acc1 = fma(db1, dot_grid8_signed_h(uint32_t(g1), uint32_t(g1 >> 32), s1, xh0, xh1), acc1);
    }
    return float2(simd_sum(acc0), simd_sum(acc1));
}

inline float dot_ib32_iq2_xxs(
    device const uchar* blk,
    uint ib32,
    half4 x0, half4 x1, half4 x2, half4 x3,
    half4 x4, half4 x5, half4 x6, half4 x7,
    device const IqGrids& grids
) {
    device const uchar* qs = blk + 2u + ib32 * 8u;
    uint32_t q4  = load_u32_2aligned(qs);
    uint32_t aux = load_u32_2aligned(qs + 4u);
    float db = load_f16_aligned(blk) * (0.5f + float(aux >> 28)) * 0.25f;
    uint64_t g0 = grids.iq2xxs_grid[q4 & 0xffu];
    uint64_t g1 = grids.iq2xxs_grid[(q4 >> 8) & 0xffu];
    uint64_t g2 = grids.iq2xxs_grid[(q4 >> 16) & 0xffu];
    uint64_t g3 = grids.iq2xxs_grid[q4 >> 24];
    half s = dot_grid8_signed_half(uint32_t(g0), uint32_t(g0 >> 32), ksign_7to8(aux & 127u), x0, x1)
           + dot_grid8_signed_half(uint32_t(g1), uint32_t(g1 >> 32), ksign_7to8((aux >> 7) & 127u), x2, x3)
           + dot_grid8_signed_half(uint32_t(g2), uint32_t(g2 >> 32), ksign_7to8((aux >> 14) & 127u), x4, x5)
           + dot_grid8_signed_half(uint32_t(g3), uint32_t(g3 >> 32), ksign_7to8((aux >> 21) & 127u), x6, x7);
    return db * float(s);
}

inline float4 dot_row4_iq2_xxs(
    device const uchar* row0,
    device const uchar* row1,
    device const uchar* row2,
    device const uchar* row3,
    device const float* x,
    uint n_in,
    uint lane,
    device const IqGrids& grids
) {
    uint nb = n_in >> 8;
    uint ib32 = lane & 7u;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint b = (lane >> 3); b < nb; b += 4u) {
        device const float4* xb = (device const float4*)(x + (b << 8) + (ib32 << 5));
        half4 x0 = half4(xb[0]), x1 = half4(xb[1]), x2 = half4(xb[2]), x3 = half4(xb[3]);
        half4 x4 = half4(xb[4]), x5 = half4(xb[5]), x6 = half4(xb[6]), x7 = half4(xb[7]);
        uint off = b * 66u;
        acc0 += dot_ib32_iq2_xxs(row0 + off, ib32, x0, x1, x2, x3, x4, x5, x6, x7, grids);
        acc1 += dot_ib32_iq2_xxs(row1 + off, ib32, x0, x1, x2, x3, x4, x5, x6, x7, grids);
        acc2 += dot_ib32_iq2_xxs(row2 + off, ib32, x0, x1, x2, x3, x4, x5, x6, x7, grids);
        acc3 += dot_ib32_iq2_xxs(row3 + off, ib32, x0, x1, x2, x3, x4, x5, x6, x7, grids);
    }
    return float4(simd_sum(acc0), simd_sum(acc1), simd_sum(acc2), simd_sum(acc3));
}

inline float2 dot_row2_iq2_xs(
    device const uchar* row0,
    device const uchar* row1,
    device const float* x,
    uint n_in,
    uint lane,
    device const IqGrids& grids
) {
    uint nb = n_in >> 8;
    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        uint x_base = (b << 8) + (ib32 << 5) + (l << 3);
        half4 xh0 = half4(*(device const float4*)(x + x_base));
        half4 xh1 = half4(*(device const float4*)(x + x_base + 4u));

        device const uchar* b0 = row0 + b * 74u;
        float d0 = load_f16_aligned(b0);
        uchar sc0 = b0[66u + ib32];
        float dl0 = d0 * (0.5f + float((l < 2u) ? (sc0 & 0x0fu) : (sc0 >> 4))) * 0.25f;
        uint16_t q0 = load_u16_aligned(b0 + 2u + (4u * ib32 + l) * 2u);
        uint64_t g0 = grids.iq2xs_grid[q0 & 511u];
        acc0 = fma(dl0, dot_grid8_signed_h(uint32_t(g0), uint32_t(g0 >> 32), ksign_7to8(q0 >> 9), xh0, xh1), acc0);

        device const uchar* b1 = row1 + b * 74u;
        float d1 = load_f16_aligned(b1);
        uchar sc1 = b1[66u + ib32];
        float dl1 = d1 * (0.5f + float((l < 2u) ? (sc1 & 0x0fu) : (sc1 >> 4))) * 0.25f;
        uint16_t q1 = load_u16_aligned(b1 + 2u + (4u * ib32 + l) * 2u);
        uint64_t g1 = grids.iq2xs_grid[q1 & 511u];
        acc1 = fma(dl1, dot_grid8_signed_h(uint32_t(g1), uint32_t(g1 >> 32), ksign_7to8(q1 >> 9), xh0, xh1), acc1);
    }
    return float2(simd_sum(acc0), simd_sum(acc1));
}

inline float dot_ib32_iq2_xs(
    device const uchar* blk,
    uint ib32,
    half4 x0, half4 x1, half4 x2, half4 x3,
    half4 x4, half4 x5, half4 x6, half4 x7,
    device const IqGrids& grids
) {
    float d = load_f16_aligned(blk);
    uchar sc = blk[66u + ib32];
    float dl0 = d * (0.5f + float(sc & 0x0fu)) * 0.25f;
    float dl1 = d * (0.5f + float(sc >> 4)) * 0.25f;
    device const uint16_t* qs = (device const uint16_t*)(blk + 2u + ib32 * 8u);
    uint16_t q0 = qs[0], q1 = qs[1], q2 = qs[2], q3 = qs[3];
    uint64_t g0 = grids.iq2xs_grid[q0 & 511u];
    uint64_t g1 = grids.iq2xs_grid[q1 & 511u];
    uint64_t g2 = grids.iq2xs_grid[q2 & 511u];
    uint64_t g3 = grids.iq2xs_grid[q3 & 511u];
    half s0 = dot_grid8_signed_half(uint32_t(g0), uint32_t(g0 >> 32), ksign_7to8(q0 >> 9), x0, x1)
            + dot_grid8_signed_half(uint32_t(g1), uint32_t(g1 >> 32), ksign_7to8(q1 >> 9), x2, x3);
    half s1 = dot_grid8_signed_half(uint32_t(g2), uint32_t(g2 >> 32), ksign_7to8(q2 >> 9), x4, x5)
            + dot_grid8_signed_half(uint32_t(g3), uint32_t(g3 >> 32), ksign_7to8(q3 >> 9), x6, x7);
    return fma(dl0, float(s0), dl1 * float(s1));
}

inline float4 dot_row4_iq2_xs(
    device const uchar* row0,
    device const uchar* row1,
    device const uchar* row2,
    device const uchar* row3,
    device const float* x,
    uint n_in,
    uint lane,
    device const IqGrids& grids
) {
    uint nb = n_in >> 8;
    uint ib32 = lane & 7u;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint b = (lane >> 3); b < nb; b += 4u) {
        device const float4* xb = (device const float4*)(x + (b << 8) + (ib32 << 5));
        half4 x0 = half4(xb[0]), x1 = half4(xb[1]), x2 = half4(xb[2]), x3 = half4(xb[3]);
        half4 x4 = half4(xb[4]), x5 = half4(xb[5]), x6 = half4(xb[6]), x7 = half4(xb[7]);
        uint off = b * 74u;
        acc0 += dot_ib32_iq2_xs(row0 + off, ib32, x0, x1, x2, x3, x4, x5, x6, x7, grids);
        acc1 += dot_ib32_iq2_xs(row1 + off, ib32, x0, x1, x2, x3, x4, x5, x6, x7, grids);
        acc2 += dot_ib32_iq2_xs(row2 + off, ib32, x0, x1, x2, x3, x4, x5, x6, x7, grids);
        acc3 += dot_ib32_iq2_xs(row3 + off, ib32, x0, x1, x2, x3, x4, x5, x6, x7, grids);
    }
    return float4(simd_sum(acc0), simd_sum(acc1), simd_sum(acc2), simd_sum(acc3));
}

inline float2 dot_row2_iq2_s(
    device const uchar* row0,
    device const uchar* row1,
    device const float* x,
    uint n_in,
    uint lane,
    device const IqGrids& grids
) {
    uint nb = n_in >> 8;
    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        uint x_base = (b << 8) + (ib32 << 5) + (l << 3);
        half4 xh0 = half4(*(device const float4*)(x + x_base));
        half4 xh1 = half4(*(device const float4*)(x + x_base + 4u));

        device const uchar* b0 = row0 + b * 82u;
        float d0 = load_f16_aligned(b0);
        uchar sc0 = b0[74u + ib32];
        float dl0 = d0 * (0.5f + float((l < 2u) ? (sc0 & 0x0fu) : (sc0 >> 4))) * 0.25f;
        uint hi0 = (uint(b0[66u + ib32]) << (8u - 2u * l)) & 0x300u;
        uint64_t g0 = grids.iq2s_grid[uint(b0[2u + ib32 * 4u + l]) | hi0];
        acc0 = fma(dl0, dot_grid8_signed_h(uint32_t(g0), uint32_t(g0 >> 32), b0[34u + ib32 * 4u + l], xh0, xh1), acc0);

        device const uchar* b1 = row1 + b * 82u;
        float d1 = load_f16_aligned(b1);
        uchar sc1 = b1[74u + ib32];
        float dl1 = d1 * (0.5f + float((l < 2u) ? (sc1 & 0x0fu) : (sc1 >> 4))) * 0.25f;
        uint hi1 = (uint(b1[66u + ib32]) << (8u - 2u * l)) & 0x300u;
        uint64_t g1 = grids.iq2s_grid[uint(b1[2u + ib32 * 4u + l]) | hi1];
        acc1 = fma(dl1, dot_grid8_signed_h(uint32_t(g1), uint32_t(g1 >> 32), b1[34u + ib32 * 4u + l], xh0, xh1), acc1);
    }
    return float2(simd_sum(acc0), simd_sum(acc1));
}

inline float dot_ib32_iq2_s(
    device const uchar* blk,
    uint ib32,
    half4 x0, half4 x1, half4 x2, half4 x3,
    half4 x4, half4 x5, half4 x6, half4 x7,
    device const IqGrids& grids
) {
    float d = load_f16_aligned(blk);
    uchar sc = blk[74u + ib32];
    float dl0 = d * (0.5f + float(sc & 0x0fu)) * 0.25f;
    float dl1 = d * (0.5f + float(sc >> 4)) * 0.25f;
    uint qh = uint(blk[66u + ib32]);
    uint32_t q4 = load_u32_2aligned(blk + 2u + ib32 * 4u);
    uint32_t s4 = load_u32_2aligned(blk + 34u + ib32 * 4u);
    uint64_t g0 = grids.iq2s_grid[(q4 & 0xffu) | ((qh << 8) & 0x300u)];
    uint64_t g1 = grids.iq2s_grid[((q4 >> 8) & 0xffu) | ((qh << 6) & 0x300u)];
    uint64_t g2 = grids.iq2s_grid[((q4 >> 16) & 0xffu) | ((qh << 4) & 0x300u)];
    uint64_t g3 = grids.iq2s_grid[(q4 >> 24) | ((qh << 2) & 0x300u)];
    half s0 = dot_grid8_signed_half(uint32_t(g0), uint32_t(g0 >> 32), uint8_t(s4 & 0xffu), x0, x1)
            + dot_grid8_signed_half(uint32_t(g1), uint32_t(g1 >> 32), uint8_t((s4 >> 8) & 0xffu), x2, x3);
    half s1 = dot_grid8_signed_half(uint32_t(g2), uint32_t(g2 >> 32), uint8_t((s4 >> 16) & 0xffu), x4, x5)
            + dot_grid8_signed_half(uint32_t(g3), uint32_t(g3 >> 32), uint8_t(s4 >> 24), x6, x7);
    return fma(dl0, float(s0), dl1 * float(s1));
}

inline float4 dot_row4_iq2_s(
    device const uchar* row0,
    device const uchar* row1,
    device const uchar* row2,
    device const uchar* row3,
    device const float* x,
    uint n_in,
    uint lane,
    device const IqGrids& grids
) {
    uint nb = n_in >> 8;
    uint ib32 = lane & 7u;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint b = (lane >> 3); b < nb; b += 4u) {
        device const float4* xb = (device const float4*)(x + (b << 8) + (ib32 << 5));
        half4 x0 = half4(xb[0]), x1 = half4(xb[1]), x2 = half4(xb[2]), x3 = half4(xb[3]);
        half4 x4 = half4(xb[4]), x5 = half4(xb[5]), x6 = half4(xb[6]), x7 = half4(xb[7]);
        uint off = b * 82u;
        acc0 += dot_ib32_iq2_s(row0 + off, ib32, x0, x1, x2, x3, x4, x5, x6, x7, grids);
        acc1 += dot_ib32_iq2_s(row1 + off, ib32, x0, x1, x2, x3, x4, x5, x6, x7, grids);
        acc2 += dot_ib32_iq2_s(row2 + off, ib32, x0, x1, x2, x3, x4, x5, x6, x7, grids);
        acc3 += dot_ib32_iq2_s(row3 + off, ib32, x0, x1, x2, x3, x4, x5, x6, x7, grids);
    }
    return float4(simd_sum(acc0), simd_sum(acc1), simd_sum(acc2), simd_sum(acc3));
}

inline float dot_blk_iq1_s(
    device const uchar* blk,
    uint ib,
    uint l,
    half4 xh0,
    half4 xh1,
    float sum_x,
    device const IqGrids& grids
) {
    float d = load_f16_aligned(blk);
    uint16_t qh = load_u16_aligned(blk + 34u + ib * 2u);
    float dl = d * float(2u * ((qh >> 12) & 7u) + 1u);
    float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
    uchar qs = blk[2u + ib * 4u + l];
    uint idx = uint(qs) | (((uint(qh) >> (3u * l)) & 7u) << 8);
    uint64_t grid = grids.iq1s_grid[idx];
    half4 gv0 = half4(as_type<char4>(uint32_t(grid)));
    half4 gv1 = half4(as_type<char4>(uint32_t(grid >> 32)));
    float dot8 = float(dot(gv0, xh0) + dot(gv1, xh1));
    return dl * fma(delta, sum_x, dot8);
}

inline float2 dot_row2_iq1_s(
    device const uchar* row0,
    device const uchar* row1,
    device const float* x,
    uint n_in,
    uint lane,
    device const IqGrids& grids
) {
    uint nb = n_in >> 8;
    uint ib = lane >> 2;
    uint l = lane & 3u;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        uint x_base = (b << 8) + (ib << 5) + (l << 3);
        float4 xv0 = *(device const float4*)(x + x_base);
        float4 xv1 = *(device const float4*)(x + x_base + 4u);
        half4 xh0 = half4(xv0);
        half4 xh1 = half4(xv1);
        float sum_x = (xv0.x + xv0.y) + (xv0.z + xv0.w) + (xv1.x + xv1.y) + (xv1.z + xv1.w);

        acc0 += dot_blk_iq1_s(row0 + b * 50u, ib, l, xh0, xh1, sum_x, grids);
        acc1 += dot_blk_iq1_s(row1 + b * 50u, ib, l, xh0, xh1, sum_x, grids);
    }
    return float2(simd_sum(acc0), simd_sum(acc1));
}

inline float dot_ib32_iq1_s(
    device const uchar* blk,
    uint ib,
    half4 x0, half4 x1, half4 x2, half4 x3,
    half4 x4, half4 x5, half4 x6, half4 x7,
    float sum_x32,
    device const IqGrids& grids
) {
    float d = load_f16_aligned(blk);
    uint16_t qh = load_u16_aligned(blk + 34u + ib * 2u);
    float dl = d * float(2u * ((qh >> 12) & 7u) + 1u);
    float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
    uint32_t q4 = load_u32_2aligned(blk + 2u + ib * 4u);
    uint64_t g0 = grids.iq1s_grid[(q4 & 0xffu) | ((uint(qh) & 7u) << 8)];
    uint64_t g1 = grids.iq1s_grid[((q4 >> 8) & 0xffu) | (((uint(qh) >> 3) & 7u) << 8)];
    uint64_t g2 = grids.iq1s_grid[((q4 >> 16) & 0xffu) | (((uint(qh) >> 6) & 7u) << 8)];
    uint64_t g3 = grids.iq1s_grid[(q4 >> 24) | (((uint(qh) >> 9) & 7u) << 8)];
    half s = dot(half4(as_type<char4>(uint32_t(g0))), x0) + dot(half4(as_type<char4>(uint32_t(g0 >> 32))), x1)
           + dot(half4(as_type<char4>(uint32_t(g1))), x2) + dot(half4(as_type<char4>(uint32_t(g1 >> 32))), x3)
           + dot(half4(as_type<char4>(uint32_t(g2))), x4) + dot(half4(as_type<char4>(uint32_t(g2 >> 32))), x5)
           + dot(half4(as_type<char4>(uint32_t(g3))), x6) + dot(half4(as_type<char4>(uint32_t(g3 >> 32))), x7);
    return dl * fma(delta, sum_x32, float(s));
}

inline float4 dot_row4_iq1_s(
    device const uchar* row0,
    device const uchar* row1,
    device const uchar* row2,
    device const uchar* row3,
    device const float* x,
    uint n_in,
    uint lane,
    device const IqGrids& grids
) {
    uint nb = n_in >> 8;
    uint ib = lane & 7u;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint b = (lane >> 3); b < nb; b += 4u) {
        device const float4* xb = (device const float4*)(x + (b << 8) + (ib << 5));
        float4 f0 = xb[0], f1 = xb[1], f2 = xb[2], f3 = xb[3];
        float4 f4 = xb[4], f5 = xb[5], f6 = xb[6], f7 = xb[7];
        float4 fs = (f0 + f1) + (f2 + f3) + (f4 + f5) + (f6 + f7);
        float sum_x32 = (fs.x + fs.y) + (fs.z + fs.w);
        half4 x0 = half4(f0), x1 = half4(f1), x2 = half4(f2), x3 = half4(f3);
        half4 x4 = half4(f4), x5 = half4(f5), x6 = half4(f6), x7 = half4(f7);
        uint off = b * 50u;
        acc0 += dot_ib32_iq1_s(row0 + off, ib, x0, x1, x2, x3, x4, x5, x6, x7, sum_x32, grids);
        acc1 += dot_ib32_iq1_s(row1 + off, ib, x0, x1, x2, x3, x4, x5, x6, x7, sum_x32, grids);
        acc2 += dot_ib32_iq1_s(row2 + off, ib, x0, x1, x2, x3, x4, x5, x6, x7, sum_x32, grids);
        acc3 += dot_ib32_iq1_s(row3 + off, ib, x0, x1, x2, x3, x4, x5, x6, x7, sum_x32, grids);
    }
    return float4(simd_sum(acc0), simd_sum(acc1), simd_sum(acc2), simd_sum(acc3));
}

// 32-lanes-per-block quad-row IQ variants for MoE (where nb=d_model/256 may not be a multiple of 4, e.g. Inkling nb=9).
inline float4 dot_row4_iq2_xxs_32(
    device const uchar* row0, device const uchar* row1, device const uchar* row2, device const uchar* row3,
    device const float* x, uint n_in, uint lane, device const IqGrids& grids
) {
    uint nb = n_in >> 8;
    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        uint x_base = (b << 8) + (ib32 << 5) + (l << 3);
        half4 xh0 = half4(*(device const float4*)(x + x_base));
        half4 xh1 = half4(*(device const float4*)(x + x_base + 4u));
        uint off = b * 66u;
        device const uchar* b0 = row0 + off; device const uchar* b1 = row1 + off;
        device const uchar* b2 = row2 + off; device const uchar* b3 = row3 + off;
        device const uchar* qs0 = b0 + 2u + ib32 * 8u; device const uchar* qs1 = b1 + 2u + ib32 * 8u;
        device const uchar* qs2 = b2 + 2u + ib32 * 8u; device const uchar* qs3 = b3 + 2u + ib32 * 8u;
        uint32_t aux0 = load_u32_2aligned(qs0 + 4u), aux1 = load_u32_2aligned(qs1 + 4u);
        uint32_t aux2 = load_u32_2aligned(qs2 + 4u), aux3 = load_u32_2aligned(qs3 + 4u);
        uint64_t g0 = grids.iq2xxs_grid[qs0[l]], g1 = grids.iq2xxs_grid[qs1[l]];
        uint64_t g2 = grids.iq2xxs_grid[qs2[l]], g3 = grids.iq2xxs_grid[qs3[l]];
        float db0 = load_f16_aligned(b0) * (0.5f + float(aux0 >> 28)) * 0.25f;
        float db1 = load_f16_aligned(b1) * (0.5f + float(aux1 >> 28)) * 0.25f;
        float db2 = load_f16_aligned(b2) * (0.5f + float(aux2 >> 28)) * 0.25f;
        float db3 = load_f16_aligned(b3) * (0.5f + float(aux3 >> 28)) * 0.25f;
        acc0 = fma(db0, dot_grid8_signed_h(uint32_t(g0), uint32_t(g0 >> 32), ksign_7to8((aux0 >> (7u * l)) & 127u), xh0, xh1), acc0);
        acc1 = fma(db1, dot_grid8_signed_h(uint32_t(g1), uint32_t(g1 >> 32), ksign_7to8((aux1 >> (7u * l)) & 127u), xh0, xh1), acc1);
        acc2 = fma(db2, dot_grid8_signed_h(uint32_t(g2), uint32_t(g2 >> 32), ksign_7to8((aux2 >> (7u * l)) & 127u), xh0, xh1), acc2);
        acc3 = fma(db3, dot_grid8_signed_h(uint32_t(g3), uint32_t(g3 >> 32), ksign_7to8((aux3 >> (7u * l)) & 127u), xh0, xh1), acc3);
    }
    return float4(simd_sum(acc0), simd_sum(acc1), simd_sum(acc2), simd_sum(acc3));
}

inline float4 dot_row4_iq2_xs_32(
    device const uchar* row0, device const uchar* row1, device const uchar* row2, device const uchar* row3,
    device const float* x, uint n_in, uint lane, device const IqGrids& grids
) {
    uint nb = n_in >> 8;
    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    uint q_off = 2u + (4u * ib32 + l) * 2u;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        uint x_base = (b << 8) + (ib32 << 5) + (l << 3);
        half4 xh0 = half4(*(device const float4*)(x + x_base));
        half4 xh1 = half4(*(device const float4*)(x + x_base + 4u));
        uint off = b * 74u;
        device const uchar* b0 = row0 + off; device const uchar* b1 = row1 + off;
        device const uchar* b2 = row2 + off; device const uchar* b3 = row3 + off;
        uint16_t q0 = load_u16_aligned(b0 + q_off), q1 = load_u16_aligned(b1 + q_off);
        uint16_t q2 = load_u16_aligned(b2 + q_off), q3 = load_u16_aligned(b3 + q_off);
        uint64_t g0 = grids.iq2xs_grid[q0 & 511u], g1 = grids.iq2xs_grid[q1 & 511u];
        uint64_t g2 = grids.iq2xs_grid[q2 & 511u], g3 = grids.iq2xs_grid[q3 & 511u];
        uchar sc0 = b0[66u + ib32], sc1 = b1[66u + ib32], sc2 = b2[66u + ib32], sc3 = b3[66u + ib32];
        float dl0 = load_f16_aligned(b0) * (0.5f + float((l < 2u) ? (sc0 & 0x0fu) : (sc0 >> 4))) * 0.25f;
        float dl1 = load_f16_aligned(b1) * (0.5f + float((l < 2u) ? (sc1 & 0x0fu) : (sc1 >> 4))) * 0.25f;
        float dl2 = load_f16_aligned(b2) * (0.5f + float((l < 2u) ? (sc2 & 0x0fu) : (sc2 >> 4))) * 0.25f;
        float dl3 = load_f16_aligned(b3) * (0.5f + float((l < 2u) ? (sc3 & 0x0fu) : (sc3 >> 4))) * 0.25f;
        acc0 = fma(dl0, dot_grid8_signed_h(uint32_t(g0), uint32_t(g0 >> 32), ksign_7to8(q0 >> 9), xh0, xh1), acc0);
        acc1 = fma(dl1, dot_grid8_signed_h(uint32_t(g1), uint32_t(g1 >> 32), ksign_7to8(q1 >> 9), xh0, xh1), acc1);
        acc2 = fma(dl2, dot_grid8_signed_h(uint32_t(g2), uint32_t(g2 >> 32), ksign_7to8(q2 >> 9), xh0, xh1), acc2);
        acc3 = fma(dl3, dot_grid8_signed_h(uint32_t(g3), uint32_t(g3 >> 32), ksign_7to8(q3 >> 9), xh0, xh1), acc3);
    }
    return float4(simd_sum(acc0), simd_sum(acc1), simd_sum(acc2), simd_sum(acc3));
}

inline float4 dot_row4_iq2_s_32(
    device const uchar* row0, device const uchar* row1, device const uchar* row2, device const uchar* row3,
    device const float* x, uint n_in, uint lane, device const IqGrids& grids
) {
    uint nb = n_in >> 8;
    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    uint q_idx = 2u + ib32 * 4u + l;
    uint s_idx = 34u + ib32 * 4u + l;
    uint hi_shift = 8u - 2u * l;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        uint x_base = (b << 8) + (ib32 << 5) + (l << 3);
        half4 xh0 = half4(*(device const float4*)(x + x_base));
        half4 xh1 = half4(*(device const float4*)(x + x_base + 4u));
        uint off = b * 82u;
        device const uchar* b0 = row0 + off; device const uchar* b1 = row1 + off;
        device const uchar* b2 = row2 + off; device const uchar* b3 = row3 + off;
        uint64_t g0 = grids.iq2s_grid[uint(b0[q_idx]) | ((uint(b0[66u + ib32]) << hi_shift) & 0x300u)];
        uint64_t g1 = grids.iq2s_grid[uint(b1[q_idx]) | ((uint(b1[66u + ib32]) << hi_shift) & 0x300u)];
        uint64_t g2 = grids.iq2s_grid[uint(b2[q_idx]) | ((uint(b2[66u + ib32]) << hi_shift) & 0x300u)];
        uint64_t g3 = grids.iq2s_grid[uint(b3[q_idx]) | ((uint(b3[66u + ib32]) << hi_shift) & 0x300u)];
        uchar sc0 = b0[74u + ib32], sc1 = b1[74u + ib32], sc2 = b2[74u + ib32], sc3 = b3[74u + ib32];
        float dl0 = load_f16_aligned(b0) * (0.5f + float((l < 2u) ? (sc0 & 0x0fu) : (sc0 >> 4))) * 0.25f;
        float dl1 = load_f16_aligned(b1) * (0.5f + float((l < 2u) ? (sc1 & 0x0fu) : (sc1 >> 4))) * 0.25f;
        float dl2 = load_f16_aligned(b2) * (0.5f + float((l < 2u) ? (sc2 & 0x0fu) : (sc2 >> 4))) * 0.25f;
        float dl3 = load_f16_aligned(b3) * (0.5f + float((l < 2u) ? (sc3 & 0x0fu) : (sc3 >> 4))) * 0.25f;
        acc0 = fma(dl0, dot_grid8_signed_h(uint32_t(g0), uint32_t(g0 >> 32), b0[s_idx], xh0, xh1), acc0);
        acc1 = fma(dl1, dot_grid8_signed_h(uint32_t(g1), uint32_t(g1 >> 32), b1[s_idx], xh0, xh1), acc1);
        acc2 = fma(dl2, dot_grid8_signed_h(uint32_t(g2), uint32_t(g2 >> 32), b2[s_idx], xh0, xh1), acc2);
        acc3 = fma(dl3, dot_grid8_signed_h(uint32_t(g3), uint32_t(g3 >> 32), b3[s_idx], xh0, xh1), acc3);
    }
    return float4(simd_sum(acc0), simd_sum(acc1), simd_sum(acc2), simd_sum(acc3));
}

inline float4 dot_row4_iq1_s_32(
    device const uchar* row0, device const uchar* row1, device const uchar* row2, device const uchar* row3,
    device const float* x, uint n_in, uint lane, device const IqGrids& grids
) {
    uint nb = n_in >> 8;
    uint ib = lane >> 2;
    uint l = lane & 3u;
    uint qh_off = 34u + ib * 2u;
    uint qs_off = 2u + ib * 4u + l;
    uint qh_shift = 3u * l;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        uint x_base = (b << 8) + (ib << 5) + (l << 3);
        float4 xv0 = *(device const float4*)(x + x_base);
        float4 xv1 = *(device const float4*)(x + x_base + 4u);
        half4 xh0 = half4(xv0);
        half4 xh1 = half4(xv1);
        float sum_x = (xv0.x + xv0.y) + (xv0.z + xv0.w) + (xv1.x + xv1.y) + (xv1.z + xv1.w);
        uint off = b * 50u;
        device const uchar* b0 = row0 + off; device const uchar* b1 = row1 + off;
        device const uchar* b2 = row2 + off; device const uchar* b3 = row3 + off;
        uint16_t qh0 = load_u16_aligned(b0 + qh_off), qh1 = load_u16_aligned(b1 + qh_off);
        uint16_t qh2 = load_u16_aligned(b2 + qh_off), qh3 = load_u16_aligned(b3 + qh_off);
        uint64_t g0 = grids.iq1s_grid[uint(b0[qs_off]) | (((uint(qh0) >> qh_shift) & 7u) << 8)];
        uint64_t g1 = grids.iq1s_grid[uint(b1[qs_off]) | (((uint(qh1) >> qh_shift) & 7u) << 8)];
        uint64_t g2 = grids.iq1s_grid[uint(b2[qs_off]) | (((uint(qh2) >> qh_shift) & 7u) << 8)];
        uint64_t g3 = grids.iq1s_grid[uint(b3[qs_off]) | (((uint(qh3) >> qh_shift) & 7u) << 8)];
        float dl0 = load_f16_aligned(b0) * float(2u * ((qh0 >> 12) & 7u) + 1u);
        float dl1 = load_f16_aligned(b1) * float(2u * ((qh1 >> 12) & 7u) + 1u);
        float dl2 = load_f16_aligned(b2) * float(2u * ((qh2 >> 12) & 7u) + 1u);
        float dl3 = load_f16_aligned(b3) * float(2u * ((qh3 >> 12) & 7u) + 1u);
        float dlt0 = (qh0 & 0x8000u) ? -0.125f : 0.125f;
        float dlt1 = (qh1 & 0x8000u) ? -0.125f : 0.125f;
        float dlt2 = (qh2 & 0x8000u) ? -0.125f : 0.125f;
        float dlt3 = (qh3 & 0x8000u) ? -0.125f : 0.125f;
        acc0 += dl0 * fma(dlt0, sum_x, float(dot(half4(as_type<char4>(uint32_t(g0))), xh0) + dot(half4(as_type<char4>(uint32_t(g0 >> 32))), xh1)));
        acc1 += dl1 * fma(dlt1, sum_x, float(dot(half4(as_type<char4>(uint32_t(g1))), xh0) + dot(half4(as_type<char4>(uint32_t(g1 >> 32))), xh1)));
        acc2 += dl2 * fma(dlt2, sum_x, float(dot(half4(as_type<char4>(uint32_t(g2))), xh0) + dot(half4(as_type<char4>(uint32_t(g2 >> 32))), xh1)));
        acc3 += dl3 * fma(dlt3, sum_x, float(dot(half4(as_type<char4>(uint32_t(g3))), xh0) + dot(half4(as_type<char4>(uint32_t(g3 >> 32))), xh1)));
    }
    return float4(simd_sum(acc0), simd_sum(acc1), simd_sum(acc2), simd_sum(acc3));
}

// ============================================================================
// Matrix-vector kernels (dual-row = 8 rows/TG, quad-row = 16 rows/TG)
// ============================================================================

#define DEFINE_MATVEC_KERNEL(NAME, DOT2_CALL) \
kernel void NAME( \
    device const uchar*   w     [[buffer(0)]], \
    device const float*   x     [[buffer(1)]], \
    device float*         y     [[buffer(2)]], \
    device const IqGrids& grids [[buffer(3)]], \
    constant MatvecParams& p    [[buffer(4)]], \
    uint tg_id                  [[threadgroup_position_in_grid]], \
    uint simd_id                [[simdgroup_index_in_threadgroup]], \
    uint lane                   [[thread_index_in_simdgroup]] \
) { \
    uint row0 = (tg_id * 4u + simd_id) * 2u; \
    if (row0 >= p.n_out) return; \
    uint row1 = min(row0 + 1u, p.n_out - 1u); \
    device const uchar* ptr0 = w + uint64_t(row0) * uint64_t(p.row_bytes); \
    device const uchar* ptr1 = w + uint64_t(row1) * uint64_t(p.row_bytes); \
    float2 sum = DOT2_CALL; \
    if (lane == 0u) { \
        y[row0] = sum.x; \
        if (row0 + 1u < p.n_out) { \
            y[row0 + 1u] = sum.y; \
        } \
    } \
}

#define DEFINE_MATVEC4_KERNEL(NAME, DOT4_CALL) \
kernel void NAME( \
    device const uchar*   w     [[buffer(0)]], \
    device const float*   x     [[buffer(1)]], \
    device float*         y     [[buffer(2)]], \
    device const IqGrids& grids [[buffer(3)]], \
    constant MatvecParams& p    [[buffer(4)]], \
    uint tg_id                  [[threadgroup_position_in_grid]], \
    uint simd_id                [[simdgroup_index_in_threadgroup]], \
    uint lane                   [[thread_index_in_simdgroup]] \
) { \
    uint row0 = (tg_id * 4u + simd_id) * 4u; \
    if (row0 >= p.n_out) return; \
    uint row1 = min(row0 + 1u, p.n_out - 1u); \
    uint row2 = min(row0 + 2u, p.n_out - 1u); \
    uint row3 = min(row0 + 3u, p.n_out - 1u); \
    uint64_t rb = uint64_t(p.row_bytes); \
    device const uchar* ptr0 = w + uint64_t(row0) * rb; \
    device const uchar* ptr1 = w + uint64_t(row1) * rb; \
    device const uchar* ptr2 = w + uint64_t(row2) * rb; \
    device const uchar* ptr3 = w + uint64_t(row3) * rb; \
    float4 sum = DOT4_CALL; \
    if (lane == 0u) { \
        y[row0] = sum.x; \
        if (row0 + 1u < p.n_out) y[row0 + 1u] = sum.y; \
        if (row0 + 2u < p.n_out) y[row0 + 2u] = sum.z; \
        if (row0 + 3u < p.n_out) y[row0 + 3u] = sum.w; \
    } \
}

// ---- Q4_0 / Q4_1 / Q5_0 / Q5_1 / IQ4_NL / Q2_K / Q3_K (standard open-model GGUF formats) ----

inline int q3_k_scale_at(device const uchar* scales_raw, uint is) {
    uint q = is >> 2;
    uint k = is & 3u;
    uint base_idx = (q & 1u) * 4u + k;
    uint lo = (q < 2u) ? (uint(scales_raw[base_idx]) & 0x0fu) : (uint(scales_raw[base_idx]) >> 4);
    uint hi = (uint(scales_raw[8u + k]) >> (q * 2u)) & 3u;
    return int(lo | (hi << 4)) - 32;
}

inline float2 dot_row2_q4_0(
    device const uchar* row0, device const uchar* row1,
    device const float* x, uint n_in, uint lane
) {
    uint nb = n_in >> 5;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = lane; b < nb; b += 32u) {
        device const uchar* b0 = row0 + b * 18u;
        device const uchar* b1 = row1 + b * 18u;
        device const float* xb = x + (b << 5);
        float d0 = load_f16_aligned(b0);
        float d1 = load_f16_aligned(b1);
        float s0 = 0.0f, s1 = 0.0f;
        for (uint j = 0u; j < 16u; ++j) {
            float xlo = xb[j];
            float xhi = xb[j + 16u];
            uchar q0 = b0[2u + j];
            uchar q1 = b1[2u + j];
            s0 = fma(float(int(q0 & 0x0fu) - 8), xlo, fma(float(int(q0 >> 4) - 8), xhi, s0));
            s1 = fma(float(int(q1 & 0x0fu) - 8), xlo, fma(float(int(q1 >> 4) - 8), xhi, s1));
        }
        a0 = fma(d0, s0, a0);
        a1 = fma(d1, s1, a1);
    }
    return float2(simd_sum(a0), simd_sum(a1));
}

inline float2 dot_row2_q4_1(
    device const uchar* row0, device const uchar* row1,
    device const float* x, uint n_in, uint lane
) {
    uint nb = n_in >> 5;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = lane; b < nb; b += 32u) {
        device const uchar* b0 = row0 + b * 20u;
        device const uchar* b1 = row1 + b * 20u;
        device const float* xb = x + (b << 5);
        float d0 = load_f16_aligned(b0), m0 = load_f16_aligned(b0 + 2u);
        float d1 = load_f16_aligned(b1), m1 = load_f16_aligned(b1 + 2u);
        float s0 = 0.0f, s1 = 0.0f, sx = 0.0f;
        for (uint j = 0u; j < 16u; ++j) {
            float xlo = xb[j];
            float xhi = xb[j + 16u];
            sx += xlo + xhi;
            uchar q0 = b0[4u + j];
            uchar q1 = b1[4u + j];
            s0 = fma(float(q0 & 0x0fu), xlo, fma(float(q0 >> 4), xhi, s0));
            s1 = fma(float(q1 & 0x0fu), xlo, fma(float(q1 >> 4), xhi, s1));
        }
        a0 = fma(d0, s0, fma(m0, sx, a0));
        a1 = fma(d1, s1, fma(m1, sx, a1));
    }
    return float2(simd_sum(a0), simd_sum(a1));
}

inline float2 dot_row2_q5_0(
    device const uchar* row0, device const uchar* row1,
    device const float* x, uint n_in, uint lane
) {
    uint nb = n_in >> 5;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = lane; b < nb; b += 32u) {
        device const uchar* b0 = row0 + b * 22u;
        device const uchar* b1 = row1 + b * 22u;
        device const float* xb = x + (b << 5);
        float d0 = load_f16_aligned(b0);
        float d1 = load_f16_aligned(b1);
        uint qh0 = load_u32_2aligned(b0 + 2u);
        uint qh1 = load_u32_2aligned(b1 + 2u);
        float s0 = 0.0f, s1 = 0.0f;
        for (uint j = 0u; j < 16u; ++j) {
            float xlo = xb[j];
            float xhi = xb[j + 16u];
            uchar q0 = b0[6u + j];
            uchar q1 = b1[6u + j];
            int v0l = int((uint(q0 & 0x0fu) | (((qh0 >> j) & 1u) << 4))) - 16;
            int v0h = int((uint(q0 >> 4)    | (((qh0 >> (j + 16u)) & 1u) << 4))) - 16;
            int v1l = int((uint(q1 & 0x0fu) | (((qh1 >> j) & 1u) << 4))) - 16;
            int v1h = int((uint(q1 >> 4)    | (((qh1 >> (j + 16u)) & 1u) << 4))) - 16;
            s0 = fma(float(v0l), xlo, fma(float(v0h), xhi, s0));
            s1 = fma(float(v1l), xlo, fma(float(v1h), xhi, s1));
        }
        a0 = fma(d0, s0, a0);
        a1 = fma(d1, s1, a1);
    }
    return float2(simd_sum(a0), simd_sum(a1));
}

inline float2 dot_row2_q5_1(
    device const uchar* row0, device const uchar* row1,
    device const float* x, uint n_in, uint lane
) {
    uint nb = n_in >> 5;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = lane; b < nb; b += 32u) {
        device const uchar* b0 = row0 + b * 24u;
        device const uchar* b1 = row1 + b * 24u;
        device const float* xb = x + (b << 5);
        float d0 = load_f16_aligned(b0), m0 = load_f16_aligned(b0 + 2u);
        float d1 = load_f16_aligned(b1), m1 = load_f16_aligned(b1 + 2u);
        uint qh0 = load_u32_2aligned(b0 + 4u);
        uint qh1 = load_u32_2aligned(b1 + 4u);
        float s0 = 0.0f, s1 = 0.0f, sx = 0.0f;
        for (uint j = 0u; j < 16u; ++j) {
            float xlo = xb[j];
            float xhi = xb[j + 16u];
            sx += xlo + xhi;
            uchar q0 = b0[8u + j];
            uchar q1 = b1[8u + j];
            uint v0l = uint(q0 & 0x0fu) | (((qh0 >> j) & 1u) << 4);
            uint v0h = uint(q0 >> 4)    | (((qh0 >> (j + 16u)) & 1u) << 4);
            uint v1l = uint(q1 & 0x0fu) | (((qh1 >> j) & 1u) << 4);
            uint v1h = uint(q1 >> 4)    | (((qh1 >> (j + 16u)) & 1u) << 4);
            s0 = fma(float(v0l), xlo, fma(float(v0h), xhi, s0));
            s1 = fma(float(v1l), xlo, fma(float(v1h), xhi, s1));
        }
        a0 = fma(d0, s0, fma(m0, sx, a0));
        a1 = fma(d1, s1, fma(m1, sx, a1));
    }
    return float2(simd_sum(a0), simd_sum(a1));
}

inline float2 dot_row2_iq4_nl(
    device const uchar* row0, device const uchar* row1,
    device const float* x, uint n_in, uint lane, device const IqGrids& grids
) {
    uint nb = n_in >> 5;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = lane; b < nb; b += 32u) {
        device const uchar* b0 = row0 + b * 18u;
        device const uchar* b1 = row1 + b * 18u;
        device const float* xb = x + (b << 5);
        float d0 = load_f16_aligned(b0);
        float d1 = load_f16_aligned(b1);
        float s0 = 0.0f, s1 = 0.0f;
        for (uint j = 0u; j < 16u; ++j) {
            float xlo = xb[j];
            float xhi = xb[j + 16u];
            uchar q0 = b0[2u + j];
            uchar q1 = b1[2u + j];
            s0 = fma(float(grids.kvalues_iq4nl[q0 & 0x0fu]), xlo, fma(float(grids.kvalues_iq4nl[q0 >> 4]), xhi, s0));
            s1 = fma(float(grids.kvalues_iq4nl[q1 & 0x0fu]), xlo, fma(float(grids.kvalues_iq4nl[q1 >> 4]), xhi, s1));
        }
        a0 = fma(d0, s0, a0);
        a1 = fma(d1, s1, a1);
    }
    return float2(simd_sum(a0), simd_sum(a1));
}

inline float2 dot_row2_q2_k(
    device const uchar* row0, device const uchar* row1,
    device const float* x, uint n_in, uint lane
) {
    uint nb = n_in >> 8;
    uint sub16 = lane >> 1;
    uint half_idx = sub16 >> 3;
    uint chunk = (sub16 >> 1) & 3u;
    uint shift = chunk * 2u;
    uint hi16 = sub16 & 1u;
    uint l0 = (lane & 1u) << 3;
    uint q_off = 16u + half_idx * 32u + hi16 * 16u + l0;
    uint x_off = sub16 * 16u + l0;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        device const uchar* b0 = row0 + b * 84u;
        device const uchar* b1 = row1 + b * 84u;
        device const float* xb = x + (b << 8) + x_off;

        uchar sc0 = b0[sub16], sc1 = b1[sub16];
        float dl0 = load_f16_aligned(b0 + 80u) * float(sc0 & 0x0fu);
        float ml0 = load_f16_aligned(b0 + 82u) * float(sc0 >> 4);
        float dl1 = load_f16_aligned(b1 + 80u) * float(sc1 & 0x0fu);
        float ml1 = load_f16_aligned(b1 + 82u) * float(sc1 >> 4);

        float s0 = 0.0f, s1 = 0.0f, sx = 0.0f;
        for (uint j = 0u; j < 8u; ++j) {
            float xv = xb[j];
            sx += xv;
            s0 = fma(float((b0[q_off + j] >> shift) & 3u), xv, s0);
            s1 = fma(float((b1[q_off + j] >> shift) & 3u), xv, s1);
        }
        a0 = fma(dl0, s0, fma(-ml0, sx, a0));
        a1 = fma(dl1, s1, fma(-ml1, sx, a1));
    }
    return float2(simd_sum(a0), simd_sum(a1));
}

inline float2 dot_row2_q3_k(
    device const uchar* row0, device const uchar* row1,
    device const float* x, uint n_in, uint lane
) {
    uint nb = n_in >> 8;
    uint sub16 = lane >> 1;
    uint sub32 = sub16 >> 1;
    uint half_idx = sub32 >> 2;
    uint chunk = sub32 & 3u;
    uint shift = chunk * 2u;
    uint hi16 = sub16 & 1u;
    uint l0 = (lane & 1u) << 3;
    uchar hmask_bit = uchar(1u << sub32);
    uint hm_off = hi16 * 16u + l0;
    uint q_off = 32u + half_idx * 32u + hi16 * 16u + l0;
    uint x_off = sub16 * 16u + l0;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        device const uchar* b0 = row0 + b * 110u;
        device const uchar* b1 = row1 + b * 110u;
        device const float* xb = x + (b << 8) + x_off;

        float dl0 = load_f16_aligned(b0 + 108u) * float(q3_k_scale_at(b0 + 96u, sub16));
        float dl1 = load_f16_aligned(b1 + 108u) * float(q3_k_scale_at(b1 + 96u, sub16));

        float s0 = 0.0f, s1 = 0.0f;
        for (uint j = 0u; j < 8u; ++j) {
            float xv = xb[j];
            int v0 = int((b0[q_off + j] >> shift) & 3u) - ((b0[hm_off + j] & hmask_bit) ? 0 : 4);
            int v1 = int((b1[q_off + j] >> shift) & 3u) - ((b1[hm_off + j] & hmask_bit) ? 0 : 4);
            s0 = fma(float(v0), xv, s0);
            s1 = fma(float(v1), xv, s1);
        }
        a0 = fma(dl0, s0, a0);
        a1 = fma(dl1, s1, a1);
    }
    return float2(simd_sum(a0), simd_sum(a1));
}

DEFINE_MATVEC_KERNEL(matvec_f32,     dot_row2_f32(ptr0, ptr1, x, p.n_in, lane))
DEFINE_MATVEC_KERNEL(matvec_f16,     dot_row2_f16(ptr0, ptr1, x, p.n_in, lane))
DEFINE_MATVEC_KERNEL(matvec_bf16,    dot_row2_bf16(ptr0, ptr1, x, p.n_in, lane))
DEFINE_MATVEC_KERNEL(matvec_q4_0,    dot_row2_q4_0(ptr0, ptr1, x, p.n_in, lane))
DEFINE_MATVEC_KERNEL(matvec_q4_1,    dot_row2_q4_1(ptr0, ptr1, x, p.n_in, lane))
DEFINE_MATVEC_KERNEL(matvec_q5_0,    dot_row2_q5_0(ptr0, ptr1, x, p.n_in, lane))
DEFINE_MATVEC_KERNEL(matvec_q5_1,    dot_row2_q5_1(ptr0, ptr1, x, p.n_in, lane))
DEFINE_MATVEC4_KERNEL(matvec_q8_0,   dot_row4_q8_0(ptr0, ptr1, ptr2, ptr3, x, p.n_in, lane))
DEFINE_MATVEC_KERNEL(matvec_q2_0,    dot_row2_q2_0(ptr0, ptr1, x, p.n_in, lane))
DEFINE_MATVEC_KERNEL(matvec_nvfp4,   dot_row2_nvfp4(ptr0, ptr1, x, p.n_in, lane, grids))
inline float dot_chunk32_q2_k(
    device const uchar* blk,
    uint half_idx,
    uint chunk,
    half4 x0, half4 x1, half4 x2, half4 x3,
    half4 y0, half4 y1, half4 y2, half4 y3,
    float sum0, float sum1
) {
    half2 dm = *(device const half2*)(blk + 80u);
    float d = float(dm.x);
    float dmin = float(dm.y);
    uint sub16 = (half_idx << 3) + (chunk << 1);
    uchar sc0 = blk[sub16];
    uchar sc1 = blk[sub16 + 1u];
    uchar shift = uchar(chunk << 1);
    device const uint32_t* q = (device const uint32_t*)(blk + 16u + (half_idx << 5));
    half s0 = dot(half4((as_type<uchar4>(q[0]) >> uchar4(shift)) & uchar4(3u)), x0)
            + dot(half4((as_type<uchar4>(q[1]) >> uchar4(shift)) & uchar4(3u)), x1)
            + dot(half4((as_type<uchar4>(q[2]) >> uchar4(shift)) & uchar4(3u)), x2)
            + dot(half4((as_type<uchar4>(q[3]) >> uchar4(shift)) & uchar4(3u)), x3);
    half s1 = dot(half4((as_type<uchar4>(q[4]) >> uchar4(shift)) & uchar4(3u)), y0)
            + dot(half4((as_type<uchar4>(q[5]) >> uchar4(shift)) & uchar4(3u)), y1)
            + dot(half4((as_type<uchar4>(q[6]) >> uchar4(shift)) & uchar4(3u)), y2)
            + dot(half4((as_type<uchar4>(q[7]) >> uchar4(shift)) & uchar4(3u)), y3);
    float p0 = fma(d * float(sc0 & 0x0fu), float(s0), -(dmin * float(sc0 >> 4)) * sum0);
    float p1 = fma(d * float(sc1 & 0x0fu), float(s1), -(dmin * float(sc1 >> 4)) * sum1);
    return p0 + p1;
}

inline float4 dot_row4_q2_k(
    device const uchar* row0,
    device const uchar* row1,
    device const uchar* row2,
    device const uchar* row3,
    device const float* x,
    uint n_in,
    uint lane
) {
    uint nb = n_in >> 8;
    uint ib = lane & 7u;
    uint half_idx = ib >> 2;
    uint chunk = ib & 3u;
    uint x_off = (half_idx << 7) + (chunk << 5);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint b = (lane >> 3); b < nb; b += 4u) {
        device const float4* xb = (device const float4*)(x + (b << 8) + x_off);
        float4 fx0 = xb[0], fx1 = xb[1], fx2 = xb[2], fx3 = xb[3];
        float4 fy0 = xb[4], fy1 = xb[5], fy2 = xb[6], fy3 = xb[7];
        float4 sx = (fx0 + fx1) + (fx2 + fx3);
        float4 sy = (fy0 + fy1) + (fy2 + fy3);
        float sum0 = (sx.x + sx.y) + (sx.z + sx.w);
        float sum1 = (sy.x + sy.y) + (sy.z + sy.w);
        half4 x0 = half4(fx0), x1 = half4(fx1), x2 = half4(fx2), x3 = half4(fx3);
        half4 y0 = half4(fy0), y1 = half4(fy1), y2 = half4(fy2), y3 = half4(fy3);
        uint off = b * 84u;
        acc0 += dot_chunk32_q2_k(row0 + off, half_idx, chunk, x0, x1, x2, x3, y0, y1, y2, y3, sum0, sum1);
        acc1 += dot_chunk32_q2_k(row1 + off, half_idx, chunk, x0, x1, x2, x3, y0, y1, y2, y3, sum0, sum1);
        acc2 += dot_chunk32_q2_k(row2 + off, half_idx, chunk, x0, x1, x2, x3, y0, y1, y2, y3, sum0, sum1);
        acc3 += dot_chunk32_q2_k(row3 + off, half_idx, chunk, x0, x1, x2, x3, y0, y1, y2, y3, sum0, sum1);
    }
    return float4(simd_sum(acc0), simd_sum(acc1), simd_sum(acc2), simd_sum(acc3));
}

DEFINE_MATVEC4_KERNEL(matvec_q2_k,   dot_row4_q2_k(ptr0, ptr1, ptr2, ptr3, x, p.n_in, lane))
DEFINE_MATVEC_KERNEL(matvec_q3_k,    dot_row2_q3_k(ptr0, ptr1, x, p.n_in, lane))
DEFINE_MATVEC4_KERNEL(matvec_q4_k,   dot_row4_q4_k(ptr0, ptr1, ptr2, ptr3, x, p.n_in, lane))
DEFINE_MATVEC4_KERNEL(matvec_q5_k,   dot_row4_q5_k(ptr0, ptr1, ptr2, ptr3, x, p.n_in, lane))
DEFINE_MATVEC4_KERNEL(matvec_q6_k,   dot_row4_q6_k(ptr0, ptr1, ptr2, ptr3, x, p.n_in, lane))
DEFINE_MATVEC_KERNEL(matvec_iq4_nl,  dot_row2_iq4_nl(ptr0, ptr1, x, p.n_in, lane, grids))
DEFINE_MATVEC4_KERNEL(matvec_iq4_xs, dot_row4_iq4_xs(ptr0, ptr1, ptr2, ptr3, x, p.n_in, lane, grids))
DEFINE_MATVEC4_KERNEL(matvec_iq3_xxs, dot_row4_iq3_xxs(ptr0, ptr1, ptr2, ptr3, x, p.n_in, lane, grids))
DEFINE_MATVEC4_KERNEL(matvec_iq2_xxs, dot_row4_iq2_xxs(ptr0, ptr1, ptr2, ptr3, x, p.n_in, lane, grids))
DEFINE_MATVEC4_KERNEL(matvec_iq2_xs,  dot_row4_iq2_xs(ptr0, ptr1, ptr2, ptr3, x, p.n_in, lane, grids))
DEFINE_MATVEC4_KERNEL(matvec_iq2_s,   dot_row4_iq2_s(ptr0, ptr1, ptr2, ptr3, x, p.n_in, lane, grids))
DEFINE_MATVEC4_KERNEL(matvec_iq1_s,   dot_row4_iq1_s(ptr0, ptr1, ptr2, ptr3, x, p.n_in, lane, grids))

inline float iq1m_block_d(device const uchar* blk) {
    uint16_t sc0 = load_u16_aligned(blk + 48u);
    uint16_t sc1 = load_u16_aligned(blk + 50u);
    uint16_t sc2 = load_u16_aligned(blk + 52u);
    uint16_t sc3 = load_u16_aligned(blk + 54u);
    uint16_t bits = (sc0 >> 12)
        | ((sc1 >> 8) & 0x00f0u)
        | ((sc2 >> 4) & 0x0f00u)
        | (sc3 & 0xf000u);
    return float(as_type<half>(bits));
}

inline void iq1m_lane(device const uchar* blk, uint ib, uint l, thread float& dl, thread float& delta, thread uint& idx) {
    float d = iq1m_block_d(blk);
    uchar qh0 = blk[32u + ib * 2u];
    uchar qh1 = blk[33u + ib * 2u];
    uint16_t sc = load_u16_aligned(blk + 48u + (ib >> 1) * 2u);
    uint sh = 6u * (ib & 1u);
    uint sbits = (l < 2u) ? ((uint(sc) >> sh) & 7u) : ((uint(sc) >> (sh + 3u)) & 7u);
    dl = d * float(2u * sbits + 1u);
    uchar qs = blk[ib * 4u + l];
    if (l == 0u) {
        idx = uint(qs) | ((uint(qh0) << 8) & 0x700u);
        delta = (qh0 & 0x08u) ? -0.125f : 0.125f;
    } else if (l == 1u) {
        idx = uint(qs) | ((uint(qh0) << 4) & 0x700u);
        delta = (qh0 & 0x80u) ? -0.125f : 0.125f;
    } else if (l == 2u) {
        idx = uint(qs) | ((uint(qh1) << 8) & 0x700u);
        delta = (qh1 & 0x08u) ? -0.125f : 0.125f;
    } else {
        idx = uint(qs) | ((uint(qh1) << 4) & 0x700u);
        delta = (qh1 & 0x80u) ? -0.125f : 0.125f;
    }
}

inline float dot_blk_iq1_m(
    device const uchar* blk,
    uint ib,
    uint l,
    half4 xh0,
    half4 xh1,
    float sum_x,
    device const IqGrids& grids
) {
    float dl, delta;
    uint idx;
    iq1m_lane(blk, ib, l, dl, delta, idx);
    uint64_t grid = grids.iq1s_grid[idx];
    half4 gv0 = half4(as_type<char4>(uint32_t(grid)));
    half4 gv1 = half4(as_type<char4>(uint32_t(grid >> 32)));
    float dot8 = float(dot(gv0, xh0) + dot(gv1, xh1));
    return dl * fma(delta, sum_x, dot8);
}

inline float2 dot_row2_iq1_m(
    device const uchar* row0,
    device const uchar* row1,
    device const float* x,
    uint n_in,
    uint lane,
    device const IqGrids& grids
) {
    uint nb = n_in >> 8;
    uint ib = lane >> 2;
    uint l = lane & 3u;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        uint x_base = (b << 8) + (ib << 5) + (l << 3);
        float4 xv0 = *(device const float4*)(x + x_base);
        float4 xv1 = *(device const float4*)(x + x_base + 4u);
        half4 xh0 = half4(xv0);
        half4 xh1 = half4(xv1);
        float sum_x = (xv0.x + xv0.y) + (xv0.z + xv0.w) + (xv1.x + xv1.y) + (xv1.z + xv1.w);
        acc0 += dot_blk_iq1_m(row0 + b * 56u, ib, l, xh0, xh1, sum_x, grids);
        acc1 += dot_blk_iq1_m(row1 + b * 56u, ib, l, xh0, xh1, sum_x, grids);
    }
    return float2(simd_sum(acc0), simd_sum(acc1));
}

inline float dot_blk_iq3_s(
    device const uchar* blk,
    uint ib32,
    uint l,
    half4 xh0,
    half4 xh1,
    device const IqGrids& grids
) {
    float d = load_f16_aligned(blk);
    uchar sc = blk[106u + (ib32 >> 1)];
    float db = d * float(1u + 2u * (((ib32 & 1u) == 0u) ? (sc & 0x0fu) : (sc >> 4)));
    uchar qh = blk[66u + ib32];
    uchar qs0 = blk[2u + ib32 * 8u + 2u * l];
    uchar qs1 = blk[3u + ib32 * 8u + 2u * l];
    uint idx0 = uint(qs0) | ((uint(qh) << (8u - 2u * l)) & 256u);
    uint idx1 = uint(qs1) | ((uint(qh) << (7u - 2u * l)) & 256u);
    uchar signs = blk[74u + ib32 * 4u + l];
    return db * dot_grid8_signed_h(grids.iq3s_grid[idx0], grids.iq3s_grid[idx1], signs, xh0, xh1);
}

inline float2 dot_row2_iq3_s(
    device const uchar* row0,
    device const uchar* row1,
    device const float* x,
    uint n_in,
    uint lane,
    device const IqGrids& grids
) {
    uint nb = n_in >> 8;
    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        uint x_base = (b << 8) + (ib32 << 5) + (l << 3);
        half4 xh0 = half4(*(device const float4*)(x + x_base));
        half4 xh1 = half4(*(device const float4*)(x + x_base + 4u));
        acc0 += dot_blk_iq3_s(row0 + b * 110u, ib32, l, xh0, xh1, grids);
        acc1 += dot_blk_iq3_s(row1 + b * 110u, ib32, l, xh0, xh1, grids);
    }
    return float2(simd_sum(acc0), simd_sum(acc1));
}

inline float dot_ib32_iq1_m(
    device const uchar* blk,
    uint ib,
    half4 x0, half4 x1, half4 x2, half4 x3,
    half4 x4, half4 x5, half4 x6, half4 x7,
    float s0, float s1, float s2, float s3,
    device const IqGrids& grids
) {
    float d = iq1m_block_d(blk);
    uint16_t sc = load_u16_aligned(blk + 48u + (ib >> 1) * 2u);
    uint sh = 6u * (ib & 1u);
    float dl0 = d * float(2u * ((uint(sc) >> sh) & 7u) + 1u);
    float dl1 = d * float(2u * ((uint(sc) >> (sh + 3u)) & 7u) + 1u);
    uint16_t qh = load_u16_aligned(blk + 32u + ib * 2u);
    uint qh0 = uint(qh & 0xffu);
    uint qh1 = uint(qh >> 8);
    uint32_t q4 = load_u32_2aligned(blk + ib * 4u);
    uint64_t g0 = grids.iq1s_grid[(q4 & 0xffu) | ((qh0 << 8) & 0x700u)];
    uint64_t g1 = grids.iq1s_grid[((q4 >> 8) & 0xffu) | ((qh0 << 4) & 0x700u)];
    uint64_t g2 = grids.iq1s_grid[((q4 >> 16) & 0xffu) | ((qh1 << 8) & 0x700u)];
    uint64_t g3 = grids.iq1s_grid[(q4 >> 24) | ((qh1 << 4) & 0x700u)];
    half d0 = dot(half4(as_type<char4>(uint32_t(g0))), x0) + dot(half4(as_type<char4>(uint32_t(g0 >> 32))), x1);
    half d1 = dot(half4(as_type<char4>(uint32_t(g1))), x2) + dot(half4(as_type<char4>(uint32_t(g1 >> 32))), x3);
    half d2 = dot(half4(as_type<char4>(uint32_t(g2))), x4) + dot(half4(as_type<char4>(uint32_t(g2 >> 32))), x5);
    half d3 = dot(half4(as_type<char4>(uint32_t(g3))), x6) + dot(half4(as_type<char4>(uint32_t(g3 >> 32))), x7);
    float dt0 = fma((qh0 & 0x08u) ? -0.125f : 0.125f, s0, float(d0))
              + fma((qh0 & 0x80u) ? -0.125f : 0.125f, s1, float(d1));
    float dt1 = fma((qh1 & 0x08u) ? -0.125f : 0.125f, s2, float(d2))
              + fma((qh1 & 0x80u) ? -0.125f : 0.125f, s3, float(d3));
    return fma(dl0, dt0, dl1 * dt1);
}

inline float4 dot_row4_iq1_m(
    device const uchar* row0,
    device const uchar* row1,
    device const uchar* row2,
    device const uchar* row3,
    device const float* x,
    uint n_in,
    uint lane,
    device const IqGrids& grids
) {
    uint nb = n_in >> 8;
    uint ib = lane & 7u;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint b = (lane >> 3); b < nb; b += 4u) {
        device const float4* xb = (device const float4*)(x + (b << 8) + (ib << 5));
        float4 f0 = xb[0], f1 = xb[1], f2 = xb[2], f3 = xb[3];
        float4 f4 = xb[4], f5 = xb[5], f6 = xb[6], f7 = xb[7];
        float4 p0 = f0 + f1, p1 = f2 + f3, p2 = f4 + f5, p3 = f6 + f7;
        float s0 = (p0.x + p0.y) + (p0.z + p0.w);
        float s1 = (p1.x + p1.y) + (p1.z + p1.w);
        float s2 = (p2.x + p2.y) + (p2.z + p2.w);
        float s3 = (p3.x + p3.y) + (p3.z + p3.w);
        half4 x0 = half4(f0), x1 = half4(f1), x2 = half4(f2), x3 = half4(f3);
        half4 x4 = half4(f4), x5 = half4(f5), x6 = half4(f6), x7 = half4(f7);
        uint off = b * 56u;
        acc0 += dot_ib32_iq1_m(row0 + off, ib, x0, x1, x2, x3, x4, x5, x6, x7, s0, s1, s2, s3, grids);
        acc1 += dot_ib32_iq1_m(row1 + off, ib, x0, x1, x2, x3, x4, x5, x6, x7, s0, s1, s2, s3, grids);
        acc2 += dot_ib32_iq1_m(row2 + off, ib, x0, x1, x2, x3, x4, x5, x6, x7, s0, s1, s2, s3, grids);
        acc3 += dot_ib32_iq1_m(row3 + off, ib, x0, x1, x2, x3, x4, x5, x6, x7, s0, s1, s2, s3, grids);
    }
    return float4(simd_sum(acc0), simd_sum(acc1), simd_sum(acc2), simd_sum(acc3));
}

inline float dot_ib32_iq3_s(
    device const uchar* blk,
    uint ib32,
    half4 x0, half4 x1, half4 x2, half4 x3,
    half4 x4, half4 x5, half4 x6, half4 x7,
    device const IqGrids& grids
) {
    uchar sc = blk[106u + (ib32 >> 1)];
    float db = load_f16_aligned(blk) * float(1u + 2u * (((ib32 & 1u) == 0u) ? (sc & 0x0fu) : (sc >> 4)));
    uint qh = uint(blk[66u + ib32]);
    uint32_t s4 = load_u32_2aligned(blk + 74u + ib32 * 4u);
    device const uchar* qs = blk + 2u + ib32 * 8u;
    uint32_t q0 = load_u32_2aligned(qs);
    uint32_t q1 = load_u32_2aligned(qs + 4u);
    half s = dot_grid8_signed_half(grids.iq3s_grid[(q0 & 0xffu) | ((qh << 8) & 256u)], grids.iq3s_grid[((q0 >> 8) & 0xffu) | ((qh << 7) & 256u)], uint8_t(s4 & 0xffu), x0, x1)
           + dot_grid8_signed_half(grids.iq3s_grid[((q0 >> 16) & 0xffu) | ((qh << 6) & 256u)], grids.iq3s_grid[(q0 >> 24) | ((qh << 5) & 256u)], uint8_t((s4 >> 8) & 0xffu), x2, x3)
           + dot_grid8_signed_half(grids.iq3s_grid[(q1 & 0xffu) | ((qh << 4) & 256u)], grids.iq3s_grid[((q1 >> 8) & 0xffu) | ((qh << 3) & 256u)], uint8_t((s4 >> 16) & 0xffu), x4, x5)
           + dot_grid8_signed_half(grids.iq3s_grid[((q1 >> 16) & 0xffu) | ((qh << 2) & 256u)], grids.iq3s_grid[(q1 >> 24) | ((qh << 1) & 256u)], uint8_t(s4 >> 24), x6, x7);
    return db * float(s);
}

inline float4 dot_row4_iq3_s(
    device const uchar* row0,
    device const uchar* row1,
    device const uchar* row2,
    device const uchar* row3,
    device const float* x,
    uint n_in,
    uint lane,
    device const IqGrids& grids
) {
    uint nb = n_in >> 8;
    uint ib32 = lane & 7u;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint b = (lane >> 3); b < nb; b += 4u) {
        device const float4* xb = (device const float4*)(x + (b << 8) + (ib32 << 5));
        half4 x0 = half4(xb[0]), x1 = half4(xb[1]), x2 = half4(xb[2]), x3 = half4(xb[3]);
        half4 x4 = half4(xb[4]), x5 = half4(xb[5]), x6 = half4(xb[6]), x7 = half4(xb[7]);
        uint off = b * 110u;
        acc0 += dot_ib32_iq3_s(row0 + off, ib32, x0, x1, x2, x3, x4, x5, x6, x7, grids);
        acc1 += dot_ib32_iq3_s(row1 + off, ib32, x0, x1, x2, x3, x4, x5, x6, x7, grids);
        acc2 += dot_ib32_iq3_s(row2 + off, ib32, x0, x1, x2, x3, x4, x5, x6, x7, grids);
        acc3 += dot_ib32_iq3_s(row3 + off, ib32, x0, x1, x2, x3, x4, x5, x6, x7, grids);
    }
    return float4(simd_sum(acc0), simd_sum(acc1), simd_sum(acc2), simd_sum(acc3));
}

DEFINE_MATVEC4_KERNEL(matvec_iq1_m,  dot_row4_iq1_m(ptr0, ptr1, ptr2, ptr3, x, p.n_in, lane, grids))
DEFINE_MATVEC4_KERNEL(matvec_iq3_s,  dot_row4_iq3_s(ptr0, ptr1, ptr2, ptr3, x, p.n_in, lane, grids))

// Fused FFN gate + up + SwiGLU decode kernel (8 output rows/TG = 2 pairs/simdgroup).
#define DEFINE_MATVEC_GATE_UP_SWIGLU_KERNEL(NAME, DOT4_CALL) \
kernel void NAME( \
    device const uchar*   w_gate [[buffer(0)]], \
    device const uchar*   w_up   [[buffer(1)]], \
    device const float*   x      [[buffer(2)]], \
    device float*         y      [[buffer(3)]], \
    device const IqGrids& grids  [[buffer(4)]], \
    constant MatvecParams& p     [[buffer(5)]], \
    uint tg_id                   [[threadgroup_position_in_grid]], \
    uint simd_id                 [[simdgroup_index_in_threadgroup]], \
    uint lane                    [[thread_index_in_simdgroup]] \
) { \
    uint row0 = (tg_id * 4u + simd_id) * 2u; \
    if (row0 >= p.n_out) return; \
    uint row1 = min(row0 + 1u, p.n_out - 1u); \
    uint64_t rb = uint64_t(p.row_bytes); \
    device const uchar* ptr0 = w_gate + uint64_t(row0) * rb; \
    device const uchar* ptr1 = w_up   + uint64_t(row0) * rb; \
    device const uchar* ptr2 = w_gate + uint64_t(row1) * rb; \
    device const uchar* ptr3 = w_up   + uint64_t(row1) * rb; \
    float4 sum = DOT4_CALL; \
    if (lane == 0u) { \
        y[row0] = (sum.x / (1.0f + exp(-sum.x))) * sum.y; \
        if (row0 + 1u < p.n_out) { \
            y[row0 + 1u] = (sum.z / (1.0f + exp(-sum.z))) * sum.w; \
        } \
    } \
}

DEFINE_MATVEC_GATE_UP_SWIGLU_KERNEL(matvec_gu_swiglu_q4_k,    dot_row4_q4_k(ptr0, ptr1, ptr2, ptr3, x, p.n_in, lane))
DEFINE_MATVEC_GATE_UP_SWIGLU_KERNEL(matvec_gu_swiglu_q6_k,    dot_row4_q6_k(ptr0, ptr1, ptr2, ptr3, x, p.n_in, lane))
DEFINE_MATVEC_GATE_UP_SWIGLU_KERNEL(matvec_gu_swiglu_iq4_xs,  dot_row4_iq4_xs(ptr0, ptr1, ptr2, ptr3, x, p.n_in, lane, grids))
DEFINE_MATVEC_GATE_UP_SWIGLU_KERNEL(matvec_gu_swiglu_iq3_xxs, dot_row4_iq3_xxs(ptr0, ptr1, ptr2, ptr3, x, p.n_in, lane, grids))
DEFINE_MATVEC_GATE_UP_SWIGLU_KERNEL(matvec_gu_swiglu_iq3_s,   dot_row4_iq3_s(ptr0, ptr1, ptr2, ptr3, x, p.n_in, lane, grids))
DEFINE_MATVEC_GATE_UP_SWIGLU_KERNEL(matvec_gu_swiglu_iq2_xxs, dot_row4_iq2_xxs(ptr0, ptr1, ptr2, ptr3, x, p.n_in, lane, grids))
DEFINE_MATVEC_GATE_UP_SWIGLU_KERNEL(matvec_gu_swiglu_iq2_xs,  dot_row4_iq2_xs(ptr0, ptr1, ptr2, ptr3, x, p.n_in, lane, grids))
DEFINE_MATVEC_GATE_UP_SWIGLU_KERNEL(matvec_gu_swiglu_iq2_s,   dot_row4_iq2_s(ptr0, ptr1, ptr2, ptr3, x, p.n_in, lane, grids))
DEFINE_MATVEC_GATE_UP_SWIGLU_KERNEL(matvec_gu_swiglu_iq1_s,   dot_row4_iq1_s(ptr0, ptr1, ptr2, ptr3, x, p.n_in, lane, grids))
DEFINE_MATVEC_GATE_UP_SWIGLU_KERNEL(matvec_gu_swiglu_iq1_m,   dot_row4_iq1_m(ptr0, ptr1, ptr2, ptr3, x, p.n_in, lane, grids))

// Embedding lookup for IQ4_XS (Inkling-2-Mini's token_embd.weight format).
struct EmbedParams {
    uint token_id;
    uint d_model;
    uint row_bytes;
    uint _pad;
};

kernel void embed_lookup_iq4_xs(
    device const uchar*   w     [[buffer(0)]],
    device float*         out   [[buffer(1)]],
    device const IqGrids& grids [[buffer(2)]],
    constant EmbedParams& p     [[buffer(3)]],
    uint tg_id                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    uint b = tg_id;
    if ((b << 8) >= p.d_model) return;
    device const uchar* row_ptr = w + uint64_t(p.token_id) * uint64_t(p.row_bytes);
    device const uchar* blk = row_ptr + b * 136u;
    float d = load_f16_aligned(blk);
    uint16_t scales_h = load_u16_aligned(blk + 2u);

    uint ib = tid >> 4;   // 0..7
    uint j  = tid & 15u;  // 0..15
    uint lo = (blk[4u + (ib >> 1)] >> (4u * (ib & 1u))) & 0x0fu;
    uint hi = (scales_h >> (2u * ib)) & 0x03u;
    float dl = d * float(int(lo | (hi << 4)) - 32);

    uchar qv = blk[8u + (ib << 4) + j];
    uint base = (b << 8) + (ib << 5);
    out[base + j]       = dl * float(grids.kvalues_iq4nl[qv & 0x0fu]);
    out[base + j + 16u] = dl * float(grids.kvalues_iq4nl[qv >> 4]);
}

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
    uint chunk = lane >> 3;
    uint is = chunk << 1;
    uint l_start = (lane & 7u) << 2;
    uint j = chunk << 6;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        uint x_base = (b << 8) + j + l_start;
        float4 xv0 = *(device const float4*)(x + x_base);
        float4 xv1 = *(device const float4*)(x + x_base + 32u);
        half4 xh0 = half4(xv0);
        half4 xh1 = half4(xv1);
        float sum0 = (xv0.x + xv0.y) + (xv0.z + xv0.w);
        float sum1 = (xv1.x + xv1.y) + (xv1.z + xv1.w);
        uint off = b * 144u;
        acc0 += dot_blk_q4_k(row0 + off, is, j, l_start, xh0, xh1, sum0, sum1);
        acc1 += dot_blk_q4_k(row1 + off, is, j, l_start, xh0, xh1, sum0, sum1);
        acc2 += dot_blk_q4_k(row2 + off, is, j, l_start, xh0, xh1, sum0, sum1);
        acc3 += dot_blk_q4_k(row3 + off, is, j, l_start, xh0, xh1, sum0, sum1);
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
inline float dot_grid8_signed_h(uint32_t lo, uint32_t hi, uint8_t signs, half4 xh0, half4 xh1) {
    half4 m0 = half4(as_type<uchar4>(lo));
    half4 m1 = half4(as_type<uchar4>(hi));
    half4 sx0 = select(xh0, -xh0, (uchar4(signs) & uchar4(0x01u, 0x02u, 0x04u, 0x08u)) != uchar4(0u));
    half4 sx1 = select(xh1, -xh1, (uchar4(signs) & uchar4(0x10u, 0x20u, 0x40u, 0x80u)) != uchar4(0u));
    return float(dot(m0, sx0) + dot(m1, sx1));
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
    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        uint x_base = (b << 8) + (ib32 << 5) + (l << 3);
        half4 xh0 = half4(*(device const float4*)(x + x_base));
        half4 xh1 = half4(*(device const float4*)(x + x_base + 4u));
        uint off = b * 66u;
        device const uchar* b0 = row0 + off;
        device const uchar* b1 = row1 + off;
        device const uchar* b2 = row2 + off;
        device const uchar* b3 = row3 + off;
        device const uchar* qs0 = b0 + 2u + ib32 * 8u;
        device const uchar* qs1 = b1 + 2u + ib32 * 8u;
        device const uchar* qs2 = b2 + 2u + ib32 * 8u;
        device const uchar* qs3 = b3 + 2u + ib32 * 8u;
        uint32_t aux0 = load_u32_2aligned(qs0 + 4u);
        uint32_t aux1 = load_u32_2aligned(qs1 + 4u);
        uint32_t aux2 = load_u32_2aligned(qs2 + 4u);
        uint32_t aux3 = load_u32_2aligned(qs3 + 4u);
        uint64_t g0 = grids.iq2xxs_grid[qs0[l]];
        uint64_t g1 = grids.iq2xxs_grid[qs1[l]];
        uint64_t g2 = grids.iq2xxs_grid[qs2[l]];
        uint64_t g3 = grids.iq2xxs_grid[qs3[l]];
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
    uint ib32 = lane >> 2;
    uint l = lane & 3u;
    uint q_off = 2u + (4u * ib32 + l) * 2u;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        uint x_base = (b << 8) + (ib32 << 5) + (l << 3);
        half4 xh0 = half4(*(device const float4*)(x + x_base));
        half4 xh1 = half4(*(device const float4*)(x + x_base + 4u));
        uint off = b * 74u;
        device const uchar* b0 = row0 + off;
        device const uchar* b1 = row1 + off;
        device const uchar* b2 = row2 + off;
        device const uchar* b3 = row3 + off;
        uint16_t q0 = load_u16_aligned(b0 + q_off);
        uint16_t q1 = load_u16_aligned(b1 + q_off);
        uint16_t q2 = load_u16_aligned(b2 + q_off);
        uint16_t q3 = load_u16_aligned(b3 + q_off);
        uint64_t g0 = grids.iq2xs_grid[q0 & 511u];
        uint64_t g1 = grids.iq2xs_grid[q1 & 511u];
        uint64_t g2 = grids.iq2xs_grid[q2 & 511u];
        uint64_t g3 = grids.iq2xs_grid[q3 & 511u];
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
        device const uchar* b0 = row0 + off;
        device const uchar* b1 = row1 + off;
        device const uchar* b2 = row2 + off;
        device const uchar* b3 = row3 + off;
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
        device const uchar* b0 = row0 + off;
        device const uchar* b1 = row1 + off;
        device const uchar* b2 = row2 + off;
        device const uchar* b3 = row3 + off;
        uint16_t qh0 = load_u16_aligned(b0 + qh_off);
        uint16_t qh1 = load_u16_aligned(b1 + qh_off);
        uint16_t qh2 = load_u16_aligned(b2 + qh_off);
        uint16_t qh3 = load_u16_aligned(b3 + qh_off);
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

DEFINE_MATVEC_KERNEL(matvec_f32,     dot_row2_f32(ptr0, ptr1, x, p.n_in, lane))
DEFINE_MATVEC_KERNEL(matvec_f16,     dot_row2_f16(ptr0, ptr1, x, p.n_in, lane))
DEFINE_MATVEC_KERNEL(matvec_bf16,    dot_row2_bf16(ptr0, ptr1, x, p.n_in, lane))
DEFINE_MATVEC4_KERNEL(matvec_q8_0,   dot_row4_q8_0(ptr0, ptr1, ptr2, ptr3, x, p.n_in, lane))
DEFINE_MATVEC_KERNEL(matvec_q2_0,    dot_row2_q2_0(ptr0, ptr1, x, p.n_in, lane))
DEFINE_MATVEC_KERNEL(matvec_nvfp4,   dot_row2_nvfp4(ptr0, ptr1, x, p.n_in, lane, grids))
DEFINE_MATVEC4_KERNEL(matvec_q4_k,   dot_row4_q4_k(ptr0, ptr1, ptr2, ptr3, x, p.n_in, lane))
DEFINE_MATVEC4_KERNEL(matvec_q5_k,   dot_row4_q5_k(ptr0, ptr1, ptr2, ptr3, x, p.n_in, lane))
DEFINE_MATVEC4_KERNEL(matvec_q6_k,   dot_row4_q6_k(ptr0, ptr1, ptr2, ptr3, x, p.n_in, lane))
DEFINE_MATVEC4_KERNEL(matvec_iq4_xs, dot_row4_iq4_xs(ptr0, ptr1, ptr2, ptr3, x, p.n_in, lane, grids))
DEFINE_MATVEC_KERNEL(matvec_iq3_xxs, dot_row2_iq3_xxs(ptr0, ptr1, x, p.n_in, lane, grids))
DEFINE_MATVEC_KERNEL(matvec_iq2_xxs, dot_row2_iq2_xxs(ptr0, ptr1, x, p.n_in, lane, grids))
DEFINE_MATVEC_KERNEL(matvec_iq2_xs,  dot_row2_iq2_xs(ptr0, ptr1, x, p.n_in, lane, grids))
DEFINE_MATVEC_KERNEL(matvec_iq2_s,   dot_row2_iq2_s(ptr0, ptr1, x, p.n_in, lane, grids))
DEFINE_MATVEC_KERNEL(matvec_iq1_s,   dot_row2_iq1_s(ptr0, ptr1, x, p.n_in, lane, grids))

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

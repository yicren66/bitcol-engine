#pragma once
// AVX2 PSHUFB 4-bit Nibble LUT MaxSim Kernel & Bit-Serial Hardware POPCNT MaxSim Kernel.

#include "wht_rotate.hpp"
#include "residual_1bit_pack.hpp"
#include <immintrin.h>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <vector>

namespace bitcol {

// L1-Cache-Resident 4-bit Nibble LUT for ONE rotated query token (512B LUT + provable FP64 L1 bound)
struct alignas(32) QueryTokenLUT {
    __m256i pair[CODE_BYTES]; // pair[b]: Lane 0 = L_{2b}[0..15] (int8), Lane 1 = L_{2b+1}[0..15] (int8)
    float inv_delta;          // 1 / delta_j to convert int16 sum back to exact float inner product
    double l1_lut_bound;      // Provable IEEE-754 upper bound on FP32 LUT dot product: inv_delta * max_int_sum * (1 + 6*u32)
};

// Build AVX2 PSHUFB LUT for one rotated query token q_rot [128]
inline void build_query_token_lut(const float* q_rot, QueryTokenLUT& out) {
    float raw_lut[NIBBLES][16];
    float max_abs = 1e-6f;

    for (int p = 0; p < NIBBLES; ++p) {
        const float q0 = q_rot[p * 4 + 0];
        const float q1 = q_rot[p * 4 + 1];
        const float q2 = q_rot[p * 4 + 2];
        const float q3 = q_rot[p * 4 + 3];
        for (int v = 0; v < 16; ++v) {
            float s = ((v & 1) ? q0 : -q0)
                    + ((v & 2) ? q1 : -q1)
                    + ((v & 4) ? q2 : -q2)
                    + ((v & 8) ? q3 : -q3);
            raw_lut[p][v] = s;
            float a = std::fabs(s);
            if (a > max_abs) max_abs = a;
        }
    }

    const float delta = 127.0f / max_abs;
    out.inv_delta = max_abs / 127.0f;

    int32_t max_int_sum = 0;
    alignas(32) int8_t tmp[32];
    for (int b = 0; b < CODE_BYTES; ++b) {
        int8_t max_lo = -128, max_hi = -128;
        for (int v = 0; v < 16; ++v) {
            int iv0 = static_cast<int>(std::lrintf(raw_lut[2 * b][v] * delta));
            iv0 = std::clamp(iv0, -127, 127);
            tmp[v] = static_cast<int8_t>(iv0);
            if (tmp[v] > max_lo) max_lo = tmp[v];

            int iv1 = static_cast<int>(std::lrintf(raw_lut[2 * b + 1][v] * delta));
            iv1 = std::clamp(iv1, -127, 127);
            tmp[16 + v] = static_cast<int8_t>(iv1);
            if (tmp[16 + v] > max_hi) max_hi = tmp[16 + v];
        }
        max_int_sum += static_cast<int32_t>(max_lo) + static_cast<int32_t>(max_hi);
        out.pair[b] = _mm256_load_si256(reinterpret_cast<const __m256i*>(tmp));
    }
    // Provable IEEE-754 binary32 multiplicative rounding bound (u32 = 2^-24):
    // Covers sc = fl32(s_q * inv_delta) and d * sc for both Tier-1 and Tier-2.
    constexpr double U32 = 5.9604644775390625e-8; // 2^-24
    out.l1_lut_bound = static_cast<double>(max_int_sum) * static_cast<double>(out.inv_delta) * (1.0 + 6.0 * U32);
}

// Compute 16 x int16 raw LUT dot products for a 16-token transposed strip (256B = 4 cache lines)
inline __m256i eval_strip16_raw_avx2(const uint8_t* strip_ptr, const QueryTokenLUT& qlut) {
    __m256i acc = _mm256_setzero_si256();
    const __m128i mask_0f = _mm_set1_epi8(0x0F);

    for (int b = 0; b < CODE_BYTES; ++b) {
        __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(strip_ptr + b * 16));
        __m128i lo = _mm_and_si128(raw, mask_0f);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f);
        __m256i idx = _mm256_set_m128i(hi, lo);
        __m256i lut = _mm256_load_si256(&qlut.pair[b]);
        __m256i res = _mm256_shuffle_epi8(lut, idx);
        __m256i v0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(res));
        __m256i v1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(res, 1));
        acc = _mm256_add_epi16(acc, _mm256_add_epi16(v0, v1));
    }
    return acc;
}

// Compute 8 x int16 raw LUT dot products (in low 128-bit lane) for an 8-token tail strip (128B = 2 cache lines)
inline __m128i eval_strip8_raw_avx2(const uint8_t* strip_ptr, const QueryTokenLUT& qlut) {
    __m128i acc = _mm_setzero_si128();
    const __m128i mask_0f = _mm_set1_epi8(0x0F);

    for (int b = 0; b < CODE_BYTES; ++b) {
        __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(strip_ptr + b * 8));
        __m128i lo = _mm_and_si128(raw, mask_0f);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f);
        __m256i idx = _mm256_set_m128i(hi, lo);
        __m256i lut = _mm256_load_si256(&qlut.pair[b]);
        __m256i res = _mm256_shuffle_epi8(lut, idx);
        // Low 8 bytes of lane 0 & low 8 bytes of lane 1 -> widen to 8 x int16 each!
        __m128i v0 = _mm_cvtepi8_epi16(_mm256_castsi256_si128(res));
        __m128i v1 = _mm_cvtepi8_epi16(_mm256_extracti128_si256(res, 1));
        acc = _mm_add_epi16(acc, _mm_add_epi16(v0, v1));
    }
    return acc;
}

inline float hmax_avx2(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}

// Mask out inactive tail lanes [valid..7] to -1e9f (zero-overhead for full interior strips;
// supports full uint16 centroid range K = 65,536 without any sentinel ID collision!)
inline __m256 mask_tail8_avx2(__m256 v, int valid) {
    if (valid >= 8) return v;
    if (valid <= 0) return _mm256_set1_ps(-1e9f);
    alignas(32) static constexpr int32_t lane_idx[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    __m256i cmp = _mm256_cmpgt_epi32(
        _mm256_set1_epi32(valid),
        _mm256_load_si256(reinterpret_cast<const __m256i*>(lane_idx))
    );
    return _mm256_blendv_ps(_mm256_set1_ps(-1e9f), v, _mm256_castsi256_ps(cmp));
}

// Evaluate exact MaxSim of ONE query token j against ONE contiguous 64B-aligned document block!
// Piggybacks exact centroid max M_j = max_{t < L} T_row[cids[t]] into *out_cmax at ~0 extra cost!
// T_row: centroid similarity row T[j, 0..K-1] (full uint16 range K <= 65,536 supported natively!).
inline float score_doc_qtoken_avx2(
    const uint8_t* blk_ptr,
    int L,
    int k2,
    const QueryTokenLUT& qlut,
    const float* T_row,
    float* out_cmax = nullptr
) {
    if (L <= 0) {
        if (out_cmax) *out_cmax = -1e9f;
        return -1e9f;
    }
    const int L_pad = BitColIndex::pad_tokens_8(L);
    const uint16_t* cids = reinterpret_cast<const uint16_t*>(blk_ptr);
    const uint16_t* scales1_f16 = cids + L_pad;

    const size_t meta_bytes = ((static_cast<size_t>(L_pad) * 4) + 31ULL) & ~31ULL;
    const uint8_t* t1_ptr = blk_ptr + meta_bytes;

    const int n_full16 = L / 16;
    const int rem = L % 16;
    const int n_strips16 = n_full16 + (rem > 8 ? 1 : 0);
    const bool has_tail8 = (rem > 0 && rem <= 8);

    // Optional Tier-2 pointers (for first k2 highest-energy tokens!)
    const uint16_t* scales2_f16 = nullptr;
    const uint8_t* t2_ptr = nullptr;
    int k2_strips16 = 0;
    bool k2_tail8 = false;
    if (k2 > 0) {
        const size_t t1_bytes = static_cast<size_t>(n_strips16) * 256ULL + (has_tail8 ? 128ULL : 0ULL);
        const int k2_pad = BitColIndex::pad_tokens_8(k2);
        const size_t t2_meta_bytes = ((static_cast<size_t>(k2_pad) * 2) + 31ULL) & ~31ULL;
        scales2_f16 = reinterpret_cast<const uint16_t*>(t1_ptr + t1_bytes);
        t2_ptr = reinterpret_cast<const uint8_t*>(scales2_f16) + t2_meta_bytes;
        const int k2_full16 = k2 / 16;
        const int k2_rem = k2 % 16;
        k2_strips16 = k2_full16 + (k2_rem > 8 ? 1 : 0);
        k2_tail8 = (k2_rem > 0 && k2_rem <= 8);
    }

    const __m256 v_inv_delta = _mm256_set1_ps(qlut.inv_delta);
    const __m256 v_one = _mm256_set1_ps(1.0f);
    __m256 v_max = _mm256_set1_ps(-1e9f);
    __m256 v_cmax = _mm256_set1_ps(-1e9f);

    // Helper to gather 8 centroid scores from T_row
    auto gather8_T = [&](const uint16_t* c) -> __m256 {
        return _mm256_set_ps(
            T_row[c[7]], T_row[c[6]], T_row[c[5]], T_row[c[4]],
            T_row[c[3]], T_row[c[2]], T_row[c[1]], T_row[c[0]]
        );
    };

    // Process 16-token strips
    for (int s = 0; s < n_strips16; ++s) {
        __m256i acc1 = eval_strip16_raw_avx2(t1_ptr + static_cast<size_t>(s) * 256ULL, qlut);
        int base = s * 16;

        __m256 d_lo = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc1)));
        __m256 d_hi = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc1, 1)));

        __m256 sc_lo = _mm256_mul_ps(load8_fp16_to_ps(scales1_f16 + base), v_inv_delta);
        __m256 sc_hi = _mm256_mul_ps(load8_fp16_to_ps(scales1_f16 + base + 8), v_inv_delta);

        __m256 t_lo = gather8_T(cids + base);
        __m256 t_hi = gather8_T(cids + base + 8);
        const bool is_partial_tail = (base + 16 > L);
        if (is_partial_tail) {
            t_lo = mask_tail8_avx2(t_lo, L - base);
            t_hi = mask_tail8_avx2(t_hi, L - (base + 8));
        }
        if (out_cmax) {
            v_cmax = _mm256_max_ps(v_cmax, _mm256_max_ps(t_lo, t_hi));
        }

        __m256 s_lo = _mm256_fmadd_ps(d_lo, sc_lo, t_lo);
        __m256 s_hi = _mm256_fmadd_ps(d_hi, sc_hi, t_hi);

        // Add Tier-2 refinement if this strip overlaps [0, k2)
        if (k2 > 0 && base < k2) {
            if (s < k2_strips16) {
                __m256i acc2 = eval_strip16_raw_avx2(t2_ptr + static_cast<size_t>(s) * 256ULL, qlut);
                __m256 d2_lo = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(acc2)));
                __m256 d2_hi = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(acc2, 1)));
                __m256 sc2_lo = _mm256_mul_ps(load8_fp16_to_ps(scales2_f16 + base), v_inv_delta);
                __m256 sc2_hi = _mm256_mul_ps(load8_fp16_to_ps(scales2_f16 + base + 8), v_inv_delta);
                s_lo = _mm256_fmadd_ps(d2_lo, sc2_lo, s_lo);
                s_hi = _mm256_fmadd_ps(d2_hi, sc2_hi, s_hi);
            } else if (k2_tail8 && s == k2_strips16) {
                __m128i acc2 = eval_strip8_raw_avx2(t2_ptr + static_cast<size_t>(s) * 256ULL, qlut);
                __m256 d2_lo = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(acc2));
                __m256 sc2_lo = _mm256_mul_ps(load8_fp16_to_ps(scales2_f16 + base), v_inv_delta);
                s_lo = _mm256_fmadd_ps(d2_lo, sc2_lo, s_lo);
            }
        }

        if (is_partial_tail) {
            s_lo = mask_tail8_avx2(s_lo, L - base);
            s_hi = mask_tail8_avx2(s_hi, L - (base + 8));
        }
        s_lo = _mm256_min_ps(s_lo, v_one);
        s_hi = _mm256_min_ps(s_hi, v_one);
        v_max = _mm256_max_ps(v_max, _mm256_max_ps(s_lo, s_hi));
    }

    // Optional 8-token tail strip
    if (has_tail8) {
        int base = n_strips16 * 16;
        int valid = L - base;
        __m128i acc1 = eval_strip8_raw_avx2(t1_ptr + static_cast<size_t>(n_strips16) * 256ULL, qlut);
        __m256 d_lo = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(acc1));
        __m256 sc_lo = _mm256_mul_ps(load8_fp16_to_ps(scales1_f16 + base), v_inv_delta);
        __m256 t_lo = mask_tail8_avx2(gather8_T(cids + base), valid);
        if (out_cmax) {
            v_cmax = _mm256_max_ps(v_cmax, t_lo);
        }
        __m256 s_lo = _mm256_fmadd_ps(d_lo, sc_lo, t_lo);

        if (k2 > 0 && base < k2 && k2_tail8 && n_strips16 == k2_strips16) {
            __m128i acc2 = eval_strip8_raw_avx2(t2_ptr + static_cast<size_t>(k2_strips16) * 256ULL, qlut);
            __m256 d2_lo = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(acc2));
            __m256 sc2_lo = _mm256_mul_ps(load8_fp16_to_ps(scales2_f16 + base), v_inv_delta);
            s_lo = _mm256_fmadd_ps(d2_lo, sc2_lo, s_lo);
        }
        s_lo = mask_tail8_avx2(s_lo, valid);
        s_lo = _mm256_min_ps(s_lo, v_one);
        v_max = _mm256_max_ps(v_max, s_lo);
    }

    if (out_cmax) *out_cmax = hmax_avx2(v_cmax);
    return hmax_avx2(v_max);
}

// Bit-Serial 4-bit Query Quantized Hardware POPCNT kernel (for micro-benchmark comparison vs PSHUFB LUT!)
struct QueryTokenBitSerial4 {
    uint64_t planes[4][2]; // 4 bit-planes x 128 bits (2 x uint64)
    float q_min;
    float q_step;
    float q_sum;
};

inline void build_query_token_bitserial4(const float* q_rot, QueryTokenBitSerial4& out) {
    float mn = q_rot[0], mx = q_rot[0], sm = 0.0f;
    for (int d = 0; d < DIM; ++d) {
        if (q_rot[d] < mn) mn = q_rot[d];
        if (q_rot[d] > mx) mx = q_rot[d];
        sm += q_rot[d];
    }
    out.q_min = mn;
    out.q_step = (mx - mn) / 15.0f;
    out.q_sum = sm;
    float inv_step = (out.q_step > 1e-8f) ? (1.0f / out.q_step) : 0.0f;
    for (int p = 0; p < 4; ++p) { out.planes[p][0] = 0; out.planes[p][1] = 0; }
    for (int d = 0; d < DIM; ++d) {
        int qi = static_cast<int>(std::lrintf((q_rot[d] - mn) * inv_step));
        qi = std::clamp(qi, 0, 15);
        int word = d >> 6;
        uint64_t bit = 1ULL << (d & 63);
        for (int p = 0; p < 4; ++p) {
            if (qi & (1 << p)) out.planes[p][word] |= bit;
        }
    }
}

inline float dot128_bitserial4_popcnt(const uint64_t* u_bits, const QueryTokenBitSerial4& qb) {
    // sum_d (q_min + q_step * qi_d) * (2*u_d - 1) = 2 * (q_min * popcnt(u) + q_step * sum_p 2^p popcnt(q_p & u)) - q_sum
    int pop_u = __builtin_popcountll(u_bits[0]) + __builtin_popcountll(u_bits[1]);
    int weighted = 0;
    for (int p = 0; p < 4; ++p) {
        int c = __builtin_popcountll(qb.planes[p][0] & u_bits[0])
              + __builtin_popcountll(qb.planes[p][1] & u_bits[1]);
        weighted += (c << p);
    }
    return 2.0f * (qb.q_min * static_cast<float>(pop_u) + qb.q_step * static_cast<float>(weighted)) - qb.q_sum;
}

} // namespace bitcol

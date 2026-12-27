// Rigorous C++20 Unit Test for P0-1 (Full K_c = 65,536 uint16 Tail Masking)
// and P0-2 (Provable Upward-Rounded FP16 Metadata & IEEE-754 Theorem 1 Ordered Exactness).

#include "wht_rotate.hpp"
#include "token_pruner.hpp"
#include "residual_1bit_pack.hpp"
#include "simd_maxsim.hpp"
#include "safe_early_stop.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <algorithm>
#include <iostream>

using namespace bitcol;

// Independent scalar reference for score_doc_qtoken_avx2 (no SIMD, no padding shortcuts!)
static float scalar_ref_doc_qtoken(
    const uint8_t* blk_ptr, int L, int k2,
    const QueryTokenLUT& qlut, const float* T_row, float* out_cmax
) {
    const int L_pad = BitColIndex::pad_tokens_8(L);
    const uint16_t* cids = reinterpret_cast<const uint16_t*>(blk_ptr);
    const uint16_t* scales1_f16 = cids + L_pad;
    const size_t meta_bytes = ((static_cast<size_t>(L_pad) * 4) + 31ULL) & ~31ULL;
    const uint8_t* t1_ptr = blk_ptr + meta_bytes;

    const int n_full16 = L / 16;
    const int rem = L % 16;
    const int n_strips16 = n_full16 + (rem > 8 ? 1 : 0);
    const bool has_tail8 = (rem > 0 && rem <= 8);

    const uint16_t* scales2_f16 = nullptr;
    const uint8_t* t2_ptr = nullptr;
    int k2_strips16 = 0;
    if (k2 > 0) {
        const size_t t1_bytes = static_cast<size_t>(n_strips16) * 256ULL + (has_tail8 ? 128ULL : 0ULL);
        const int k2_pad = BitColIndex::pad_tokens_8(k2);
        const size_t t2_meta_bytes = ((static_cast<size_t>(k2_pad) * 2) + 31ULL) & ~31ULL;
        scales2_f16 = reinterpret_cast<const uint16_t*>(t1_ptr + t1_bytes);
        t2_ptr = reinterpret_cast<const uint8_t*>(scales2_f16) + t2_meta_bytes;
        const int k2_rem = k2 % 16;
        k2_strips16 = (k2 / 16) + (k2_rem > 8 ? 1 : 0);
    }

    // Extract raw LUT bytes
    alignas(32) int8_t lut_bytes[CODE_BYTES][32];
    for (int b = 0; b < CODE_BYTES; ++b) {
        _mm256_store_si256(reinterpret_cast<__m256i*>(lut_bytes[b]), qlut.pair[b]);
    }

    auto read_code_byte = [](const uint8_t* base_ptr, int s16_cnt, int tok, int b) -> uint8_t {
        if (tok < s16_cnt * 16) {
            int s = tok / 16;
            int lane = tok % 16;
            return base_ptr[static_cast<size_t>(s) * 256ULL + b * 16 + lane];
        } else {
            int lane = tok - s16_cnt * 16;
            return base_ptr[static_cast<size_t>(s16_cnt) * 256ULL + b * 8 + lane];
        }
    };

    float best_s = -1e9f;
    float best_c = -1e9f;
    for (int t = 0; t < L; ++t) {
        float tc = T_row[cids[t]];
        if (tc > best_c) best_c = tc;

        int32_t acc1 = 0;
        for (int b = 0; b < CODE_BYTES; ++b) {
            uint8_t raw = read_code_byte(t1_ptr, n_strips16, t, b);
            acc1 += static_cast<int32_t>(lut_bytes[b][raw & 0x0F]);
            acc1 += static_cast<int32_t>(lut_bytes[b][16 + ((raw >> 4) & 0x0F)]);
        }
        float sc1 = fp16_to_float(scales1_f16[t]) * qlut.inv_delta;
        float s = std::fma(static_cast<float>(acc1), sc1, tc);
        if (t < k2) {
            int32_t acc2 = 0;
            for (int b = 0; b < CODE_BYTES; ++b) {
                uint8_t raw2 = read_code_byte(t2_ptr, k2_strips16, t, b);
                acc2 += static_cast<int32_t>(lut_bytes[b][raw2 & 0x0F]);
                acc2 += static_cast<int32_t>(lut_bytes[b][16 + ((raw2 >> 4) & 0x0F)]);
            }
            float sc2 = fp16_to_float(scales2_f16[t]) * qlut.inv_delta;
            s = std::fma(static_cast<float>(acc2), sc2, s);
        }
        if (s > 1.0f) s = 1.0f;
        if (s > best_s) best_s = s;
    }
    if (out_cmax) *out_cmax = best_c;
    return best_s;
}

int main() {
    std::mt19937_64 rng(20271212ULL);
    std::normal_distribution<float> norm_dist(0.0f, 1.0f);
    std::uniform_real_distribution<double> udist(0.0, 5.0);

    // ------------------------------------------------------------------
    // Test 1: double_to_fp16_ceil upward rounding invariant (100,000 samples)
    // ------------------------------------------------------------------
    int ceil_violations = 0;
    double max_overshoot_rel = 0.0;
    for (int i = 0; i < 100000; ++i) {
        double x = (i < 1000) ? (1e-7 * i) : udist(rng);
        uint16_t h = double_to_fp16_ceil(x);
        double decoded = static_cast<double>(fp16_to_float(h));
        if (decoded < x) ceil_violations++;
        if (x > 1e-3) {
            double rel = (decoded - x) / x;
            if (rel > max_overshoot_rel) max_overshoot_rel = rel;
        }
    }
    std::printf("[Test 1] double_to_fp16_ceil (100K samples): violations=%d, max_rel_overshoot=%.6f\n",
                ceil_violations, max_overshoot_rel);
    if (ceil_violations != 0) return 1;

    // ------------------------------------------------------------------
    // Test 2: Full K_c = 65,536 uint16 Centroid Range + Tail Masking vs Scalar Ref
    // ------------------------------------------------------------------
    const int K = 65536;
    const int N_docs = 70; // covers every L in 1..35 twice (pure 1b + hybrid 1+2b!)
    std::vector<float> centroids(static_cast<size_t>(K) * DIM);
    for (int k = 0; k < K; ++k) {
        float n2 = 0.0f;
        for (int d = 0; d < DIM; ++d) {
            float v = norm_dist(rng);
            centroids[static_cast<size_t>(k) * DIM + d] = v;
            n2 += v * v;
        }
        float inv = 1.0f / std::sqrt(n2);
        for (int d = 0; d < DIM; ++d) centroids[static_cast<size_t>(k) * DIM + d] *= inv;
    }

    // Build documents with every remainder L in 1..35; force adversarial tokens near centroid 0 AND centroid 65535!
    std::vector<int32_t> doc_lens(N_docs);
    size_t total_toks = 0;
    for (int di = 0; di < N_docs; ++di) {
        doc_lens[di] = (di % 35) + 1;
        total_toks += doc_lens[di];
    }
    std::vector<uint16_t> raw_f16(total_toks * DIM);
    std::vector<int32_t> orig_cids(total_toks);
    size_t off = 0;
    for (int di = 0; di < N_docs; ++di) {
        for (int t = 0; t < doc_lens[di]; ++t) {
            // Explicitly stress-test centroid 0 (where old uint16(65536) collided!) and 65535 (max uint16)!
            int target_c = (t == 0) ? 65535 : ((t == 1) ? 0 : static_cast<int>(rng() % K));
            orig_cids[off] = target_c;
            float tmp[DIM];
            float n2 = 0.0f;
            for (int d = 0; d < DIM; ++d) {
                // Small perturbation around target_c so nearest centroid stays target_c!
                tmp[d] = centroids[static_cast<size_t>(target_c) * DIM + d] + 0.01f * norm_dist(rng);
                n2 += tmp[d] * tmp[d];
            }
            float inv = 1.0f / std::sqrt(n2);
            for (int d = 0; d < DIM; ++d) {
                raw_f16[off * DIM + d] = float_to_fp16(tmp[d] * inv);
            }
            off++;
        }
    }

    for (float t2_frac : {0.0f, 0.25f}) {
        BitColIndex idx;
        PruneConfig pcfg;
        pcfg.keep_ratio = 1.0f; // test exact lengths L = 1..35!
        pcfg.method = PruneMethod::TEPF_FOLD;
        idx.build(raw_f16.data(), doc_lens.data(), N_docs, centroids.data(), K, orig_cids.data(),
                  pcfg, true, false, t2_frac, 4);

        // Verify metadata ceil invariants AND centroid 65535 presence!
        int seen_65535 = 0, seen_0 = 0, meta_violations = 0;
        for (int di = 0; di < N_docs; ++di) {
            const DocMeta& dm = idx.doc_meta[di];
            const uint8_t* blk = idx.blocks_arena + dm.byte_offset;
            const int L = dm.num_tokens;
            const int k2 = dm.num_tier2;
            const int L_pad = BitColIndex::pad_tokens_8(L);
            const uint16_t* cids = reinterpret_cast<const uint16_t*>(blk);
            const uint16_t* sc1 = cids + L_pad;
            const size_t meta_bytes = ((static_cast<size_t>(L_pad) * 4) + 31ULL) & ~31ULL;
            const int n_strips16 = (L / 16) + ((L % 16) > 8 ? 1 : 0);
            const bool has_tail8 = ((L % 16) > 0 && (L % 16) <= 8);
            const uint16_t* sc2 = nullptr;
            if (k2 > 0) {
                const size_t t1_bytes = static_cast<size_t>(n_strips16) * 256ULL + (has_tail8 ? 128ULL : 0ULL);
                sc2 = reinterpret_cast<const uint16_t*>(blk + meta_bytes + t1_bytes);
            }
            double alpha_dec = static_cast<double>(fp16_to_float(dm.alpha_max_f16));
            for (int t = 0; t < L; ++t) {
                if (cids[t] == 65535) seen_65535++;
                if (cids[t] == 0) seen_0++;
                double s_sum = static_cast<double>(fp16_to_float(sc1[t])) +
                               ((t < k2) ? static_cast<double>(fp16_to_float(sc2[t])) : 0.0);
                if (alpha_dec < s_sum) meta_violations++;
            }
        }

        // Verify scalar ref vs SIMD across 8 adversarial queries (query token 0 == centroid 0 -> T_row[0] = +1.0!
        // Under old uint16(65536)==0 bug, padded lanes would score +1.0 and CORRUPT every doc without centroid 0!)
        const int nq = 16;
        const int qlen = 32;
        std::vector<float> queries(static_cast<size_t>(nq) * qlen * DIM);
        for (int qi = 0; qi < nq; ++qi) {
            for (int j = 0; j < qlen; ++j) {
                float* q = queries.data() + (static_cast<size_t>(qi) * qlen + j) * DIM;
                if (j == 0) {
                    // Adversarial: exact centroid 0!
                    std::memcpy(q, centroids.data(), sizeof(float) * DIM);
                } else if (j == 1) {
                    // Adversarial: exact centroid 65535!
                    std::memcpy(q, centroids.data() + static_cast<size_t>(65535) * DIM, sizeof(float) * DIM);
                } else {
                    float n2 = 0.0f;
                    for (int d = 0; d < DIM; ++d) { q[d] = norm_dist(rng); n2 += q[d] * q[d]; }
                    float inv = 1.0f / std::sqrt(n2);
                    for (int d = 0; d < DIM; ++d) q[d] *= inv;
                }
            }
        }

        // Per-document scalar vs SIMD check (with T_row[0] = +1.0!)
        double max_simd_err = 0.0, max_cmax_err = 0.0;
        SearchWorkspace ws;
        ws.ensure(N_docs, K, qlen);
        for (int j = 0; j < qlen; ++j) {
            idx.rotator.rotate(queries.data() + static_cast<size_t>(j) * DIM, ws.q_rot.data() + static_cast<size_t>(j) * DIM);
            build_query_token_lut(ws.q_rot.data() + static_cast<size_t>(j) * DIM, ws.q_luts[j]);
        }
        compute_centroid_table_tiled_avx2(ws.q_rot.data(), qlen, idx.centroids_rot.data(), K, ws.T.data(), K);

        for (int di = 0; di < N_docs; ++di) {
            const DocMeta& dm = idx.doc_meta[di];
            const uint8_t* blk = idx.blocks_arena + dm.byte_offset;
            for (int j = 0; j < qlen; ++j) {
                const float* T_row = ws.T.data() + static_cast<size_t>(j) * K;
                float c_simd = 0.0f, c_ref = 0.0f;
                float s_simd = score_doc_qtoken_avx2(blk, dm.num_tokens, dm.num_tier2, ws.q_luts[j], T_row, &c_simd);
                float s_ref  = scalar_ref_doc_qtoken(blk, dm.num_tokens, dm.num_tier2, ws.q_luts[j], T_row, &c_ref);
                max_simd_err = std::max(max_simd_err, std::fabs(static_cast<double>(s_simd) - static_cast<double>(s_ref)));
                max_cmax_err = std::max(max_cmax_err, std::fabs(static_cast<double>(c_simd) - static_cast<double>(c_ref)));
            }
        }

        // End-to-end Theorem 1 Ordered-ID + Set + Score check at K_c = 65,536!
        int set_mm = 0, ord_mm = 0;
        double max_es_diff = 0.0;
        const int topk = 10;
        std::vector<int32_t> ids_es(nq * topk), ids_no(nq * topk);
        std::vector<float> sc_es(nq * topk), sc_no(nq * topk);
        SearchParams p_es{topk, 32, 64, true, true, 1};
        SearchParams p_no{topk, 32, 64, false, true, 1};
        search_batch(idx, queries.data(), nullptr, nq, qlen, p_es, ids_es.data(), sc_es.data(), nullptr);
        search_batch(idx, queries.data(), nullptr, nq, qlen, p_no, ids_no.data(), sc_no.data(), nullptr);
        for (int qi = 0; qi < nq; ++qi) {
            std::vector<int32_t> a(ids_es.begin() + qi * topk, ids_es.begin() + (qi + 1) * topk);
            std::vector<int32_t> b(ids_no.begin() + qi * topk, ids_no.begin() + (qi + 1) * topk);
            if (a != b) ord_mm++;
            std::sort(a.begin(), a.end());
            std::sort(b.begin(), b.end());
            if (a != b) set_mm++;
            for (int r = 0; r < topk; ++r) {
                max_es_diff = std::max(max_es_diff, std::fabs(static_cast<double>(sc_es[qi * topk + r]) - static_cast<double>(sc_no[qi * topk + r])));
            }
        }

        std::printf("[Test 2 K=65536 t2=%.2f] seen_0=%d seen_65535=%d meta_viol=%d | scalar_vs_simd=%.2e cmax_err=%.2e | Thm1 set_mm=%d ord_mm=%d score_diff=%.2e\n",
                    t2_frac, seen_0, seen_65535, meta_violations, max_simd_err, max_cmax_err, set_mm, ord_mm, max_es_diff);
        if (meta_violations != 0 || max_simd_err > 1e-6 || max_cmax_err > 1e-7 || set_mm != 0 || ord_mm != 0 || max_es_diff > 1e-6) {
            return 2;
        }
    }
    std::printf("ALL P0 UNIT TESTS PASSED!\n");
    return 0;
}

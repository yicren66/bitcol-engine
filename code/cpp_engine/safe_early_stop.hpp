#pragma once
// Theorem 1: Zero-Block-Read Level-1 + Piggybacked Zero-Overhead Level-2 Safe Upper-Bound Early Termination
// + Register-Tiled AVX2 Stage-1A Centroid GEMM + Multi-Threaded Query Executor.

#include "wht_rotate.hpp"
#include "residual_1bit_pack.hpp"
#include "simd_maxsim.hpp"

#include <vector>
#include <queue>
#include <chrono>
#include <thread>
#include <atomic>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <cstring>

namespace bitcol {

struct SearchParams {
    int topk = 100;
    int nprobe = 16;             // coarse centroids probed per query token
    int ncandidates = 512;       // top centroid-interaction candidates sent to Stage 2
    bool enable_early_stop = true;
    bool enable_prefetch = true;
    int num_threads = 1;
};

struct QueryStats {
    double latency_us = 0.0;
    uint64_t rdtsc_cycles = 0;
    uint64_t stage1_candidates = 0;
    uint64_t docs_scored = 0;
    uint64_t docs_skipped_l1 = 0;
    uint64_t qtoks_evaluated = 0;
    uint64_t qtoks_skipped_l2 = 0;
    uint64_t bytes_touched = 0;
};

// Single-cache-line Stage-1B accumulator (12B AoS instead of 4 scattered arrays -> 4x fewer L3 misses at 500K+!)
struct DocAccum {
    uint16_t stamp = 0;
    uint16_t qstamp = 0;
    float total = 0.0f;
    float qmax = 0.0f;
};

struct SearchWorkspace {
    std::vector<float> q_rot;             // [max_q * 128]
    std::vector<QueryTokenLUT> q_luts;    // [max_q]
    std::vector<float> T;                 // [max_q * (K + 1)]
    std::vector<float> theta_probe;       // [max_q] nprobe-th largest centroid similarity per q token
    std::vector<int> q_order;             // [max_q]

    // Compact AoS stamp-array accumulator for Stage 1B IVF Centroid Interaction
    std::vector<DocAccum> doc_acc;        // [N]
    std::vector<uint32_t> touched_docs;
    uint16_t cur_stamp = 1;
    uint16_t cur_qstamp = 1;

    std::vector<std::pair<float, uint32_t>> cand_pairs;
    std::vector<std::pair<float, int32_t>> probe_buf;

    void ensure(int N, int K, int max_q) {
        if (static_cast<int>(doc_acc.size()) < N) {
            doc_acc.assign(N, DocAccum{});
            touched_docs.reserve(std::min(N, 65536));
        }
        if (static_cast<int>(T.size()) < max_q * (K + 1)) {
            T.resize(static_cast<size_t>(max_q) * (K + 1));
        }
        if (static_cast<int>(q_rot.size()) < max_q * DIM) {
            q_rot.resize(static_cast<size_t>(max_q) * DIM);
            q_luts.resize(max_q);
            theta_probe.resize(max_q);
            q_order.resize(max_q);
        }
        if (static_cast<int>(probe_buf.size()) < K) {
            probe_buf.resize(K);
        }
    }
};

// Register-tiled 4-query-at-once AVX2 GEMM: T[j..j+3, k] = dot(Q[j..j+3], C[k])
// Streams the centroid matrix C ONLY q_len/4 times instead of q_len times (4x less cache traffic!)
inline void compute_centroid_table_tiled_avx2(
    const float* Q, int q_len,
    const float* C, int K,
    float* T, int stride_T
) {
    auto hsum8 = [](__m256 v) -> float {
        __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        return _mm_cvtss_f32(s);
    };

    int j = 0;
    for (; j + 4 <= q_len; j += 4) {
        const float* q0 = Q + static_cast<size_t>(j + 0) * DIM;
        const float* q1 = Q + static_cast<size_t>(j + 1) * DIM;
        const float* q2 = Q + static_cast<size_t>(j + 2) * DIM;
        const float* q3 = Q + static_cast<size_t>(j + 3) * DIM;
        float* t0 = T + static_cast<size_t>(j + 0) * stride_T;
        float* t1 = T + static_cast<size_t>(j + 1) * stride_T;
        float* t2 = T + static_cast<size_t>(j + 2) * stride_T;
        float* t3 = T + static_cast<size_t>(j + 3) * stride_T;

        for (int k = 0; k < K; ++k) {
            const float* ck = C + static_cast<size_t>(k) * DIM;
            __m256 a0 = _mm256_setzero_ps();
            __m256 a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps();
            __m256 a3 = _mm256_setzero_ps();
            for (int d = 0; d < DIM; d += 8) {
                __m256 c = _mm256_loadu_ps(ck + d);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d), c, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d), c, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + d), c, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + d), c, a3);
            }
            t0[k] = hsum8(a0);
            t1[k] = hsum8(a1);
            t2[k] = hsum8(a2);
            t3[k] = hsum8(a3);
        }
        if (stride_T > K) { t0[K] = -1e9f; t1[K] = -1e9f; t2[K] = -1e9f; t3[K] = -1e9f; }
    }
    for (; j < q_len; ++j) {
        const float* qj = Q + static_cast<size_t>(j) * DIM;
        float* tj = T + static_cast<size_t>(j) * stride_T;
        for (int k = 0; k < K; ++k) {
            tj[k] = dot128_avx2(qj, C + static_cast<size_t>(k) * DIM);
        }
        if (stride_T > K) tj[K] = -1e9f;
    }
}

// Execute a single query on BitColIndex and fill out_doc_ids[topk], out_scores[topk].
inline void search_single_query(
    const BitColIndex& idx,
    const float* query_embs,   // [q_len, 128]
    int q_len,
    const SearchParams& params,
    SearchWorkspace& ws,
    int32_t* out_doc_ids,
    float* out_scores,
    QueryStats* stats_out = nullptr
) {
    const int N = idx.num_docs;
    const int K = idx.num_centroids;
    const int topk = std::min(params.topk, N);
    const int nprobe = std::max(1, std::min(params.nprobe, K));

    ws.ensure(N, K, q_len);
    auto t_start = std::chrono::steady_clock::now();
    uint64_t c_start = __rdtsc();

    // ------------------------------------------------------------------
    // Stage 1A: Rotate Queries + Build L1-Resident AVX2 LUTs + Tiled GEMM T = Q @ C^T
    // ------------------------------------------------------------------
    const int stride_T = K;
    for (int j = 0; j < q_len; ++j) {
        float* qr = ws.q_rot.data() + static_cast<size_t>(j) * DIM;
        if (idx.use_wht) {
            idx.rotator.rotate(query_embs + static_cast<size_t>(j) * DIM, qr);
        } else {
            std::memcpy(qr, query_embs + static_cast<size_t>(j) * DIM, sizeof(float) * DIM);
        }
        build_query_token_lut(qr, ws.q_luts[j]);
    }
    compute_centroid_table_tiled_avx2(ws.q_rot.data(), q_len, idx.centroids_rot.data(), K, ws.T.data(), stride_T);

    // ------------------------------------------------------------------
    // Stage 1B: Coarse IVF Centroid Interaction with Exact Floor theta_j_probe!
    // Track max_abs_T for provable IEEE-754 Theorem 1 rounding margin.
    // ------------------------------------------------------------------
    ws.cur_stamp++;
    if (ws.cur_stamp == 0) {
        for (auto& a : ws.doc_acc) a.stamp = 0;
        ws.cur_stamp = 1;
    }
    const uint16_t stamp = ws.cur_stamp;
    ws.touched_docs.clear();

    uint64_t bytes_touched = static_cast<uint64_t>(q_len / 4 + 1) * K * DIM * sizeof(float);
    double max_abs_T = 1.0;
    const bool exhaustive_mode = (params.ncandidates >= N || params.ncandidates <= 0);

    if (exhaustive_mode) {
        ws.cand_pairs.resize(N);
        for (int i = 0; i < N; ++i) ws.cand_pairs[i] = {0.0f, static_cast<uint32_t>(i)};
        for (int j = 0; j < q_len; ++j) {
            const float* T_row = ws.T.data() + static_cast<size_t>(j) * stride_T;
            float mx = T_row[0];
            for (int k = 0; k < K; ++k) {
                if (T_row[k] > mx) mx = T_row[k];
                double ab = std::fabs(static_cast<double>(T_row[k]));
                if (ab > max_abs_T) max_abs_T = ab;
            }
            ws.theta_probe[j] = mx;
        }
    } else {
        DocAccum* acc_ptr = ws.doc_acc.data();
        for (int j = 0; j < q_len; ++j) {
            const float* T_row = ws.T.data() + static_cast<size_t>(j) * stride_T;
            for (int k = 0; k < K; ++k) {
                ws.probe_buf[k] = {T_row[k], k};
                double ab = std::fabs(static_cast<double>(T_row[k]));
                if (ab > max_abs_T) max_abs_T = ab;
            }
            // Find top `nprobe` centroids; probe_buf[nprobe - 1] is the nprobe-th largest!
            std::nth_element(
                ws.probe_buf.begin(), ws.probe_buf.begin() + (nprobe - 1), ws.probe_buf.begin() + K,
                [](const auto& a, const auto& b) { return a.first > b.first; }
            );
            const float theta_j = ws.probe_buf[nprobe - 1].first;
            ws.theta_probe[j] = theta_j;

            ws.cur_qstamp++;
            if (ws.cur_qstamp == 0) {
                for (auto& a : ws.doc_acc) a.qstamp = 0;
                ws.cur_qstamp = 1;
            }
            const uint16_t qstamp = ws.cur_qstamp;

            for (int p = 0; p < nprobe; ++p) {
                const float excess = std::max(0.0f, ws.probe_buf[p].first - theta_j);
                const int cid = ws.probe_buf[p].second;
                const uint64_t beg = idx.ivf_offsets[cid];
                const uint64_t end = idx.ivf_offsets[cid + 1];
                const uint32_t* dlist = idx.ivf_doc_ids.data();
                bytes_touched += (end - beg) * sizeof(uint32_t);

                for (uint64_t pos = beg; pos < end; ++pos) {
                    const uint32_t di = dlist[pos];
                    DocAccum& slot = acc_ptr[di];
                    if (slot.stamp != stamp) {
                        slot.stamp = stamp;
                        slot.qstamp = qstamp;
                        slot.qmax = excess;
                        slot.total = excess;
                        ws.touched_docs.push_back(di);
                    } else if (slot.qstamp != qstamp) {
                        slot.qstamp = qstamp;
                        slot.qmax = excess;
                        slot.total += excess;
                    } else if (excess > slot.qmax) {
                        slot.total += (excess - slot.qmax);
                        slot.qmax = excess;
                    }
                }
            }
        }

        ws.cand_pairs.resize(ws.touched_docs.size());
        for (size_t i = 0; i < ws.touched_docs.size(); ++i) {
            uint32_t di = ws.touched_docs[i];
            ws.cand_pairs[i] = {acc_ptr[di].total, di};
        }
        const size_t nc = std::min(static_cast<size_t>(params.ncandidates), ws.cand_pairs.size());
        if (ws.cand_pairs.size() > nc) {
            std::nth_element(
                ws.cand_pairs.begin(), ws.cand_pairs.begin() + nc, ws.cand_pairs.end(),
                [](const auto& a, const auto& b) { return a.first > b.first; }
            );
            ws.cand_pairs.resize(nc);
        }
        // Sort candidates descending by Stage-1 centroid score (tie-break ascending doc_id for determinism!)
        std::sort(
            ws.cand_pairs.begin(), ws.cand_pairs.end(),
            [](const auto& a, const auto& b) {
                return (a.first > b.first) || (a.first == b.first && a.second < b.second);
            }
        );
    }

    // ------------------------------------------------------------------
    // Stage 2: Cache-Aligned AVX2 1-Bit MaxSim + Provable IEEE-754 Theorem 1 Safe Early Termination
    // ------------------------------------------------------------------
    // Order query tokens by ASCENDING theta_probe[j] (= DESCENDING query-token IDF specificity)
    for (int j = 0; j < q_len; ++j) ws.q_order[j] = j;
    std::sort(ws.q_order.begin(), ws.q_order.begin() + q_len, [&](int a, int b) {
        return (ws.theta_probe[a] < ws.theta_probe[b]) ||
               (ws.theta_probe[a] == ws.theta_probe[b] && a < b);
    });

    // Deterministic Top-K min-heap in FP64 (double): smaller score is worse; on exact score ties, larger doc_id is worse!
    using Pair = std::pair<double, uint32_t>;
    auto better_than = [](double s_a, uint32_t id_a, double s_b, uint32_t id_b) -> bool {
        return (s_a > s_b) || (s_a == s_b && id_a < id_b);
    };
    struct MinCmp {
        bool operator()(const Pair& a, const Pair& b) const {
            // Return true if `a` is better than `b` so priority_queue puts the WORST item at top()!
            return (a.first > b.first) || (a.first == b.first && a.second < b.second);
        }
    };
    std::priority_queue<Pair, std::vector<Pair>, MinCmp> heap;

    uint64_t docs_scored = 0;
    uint64_t docs_skipped_l1 = 0;
    uint64_t qtoks_evaluated = 0;
    uint64_t qtoks_skipped_l2 = 0;

    constexpr double U32 = 5.9604644775390625e-8; // IEEE-754 binary32 unit roundoff 2^-24
    const size_t num_cands = ws.cand_pairs.size();
    const bool use_es = params.enable_early_stop;
    const bool use_pf = params.enable_prefetch;

    for (size_t ci = 0; ci < num_cands; ++ci) {
        const double cand_excess = static_cast<double>(ws.cand_pairs[ci].first);
        const uint32_t di = ws.cand_pairs[ci].second;

        if (use_pf && ci + 2 < num_cands) {
            const uint32_t next_di = ws.cand_pairs[ci + 2].second;
            const uint8_t* next_blk = idx.blocks_arena + idx.doc_meta[next_di].byte_offset;
            _mm_prefetch(reinterpret_cast<const char*>(next_blk), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(next_blk + 64), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(next_blk + 128), _MM_HINT_T0);
        }

        const DocMeta& dm = idx.doc_meta[di];
        const int L = dm.num_tokens;
        const int k2 = dm.num_tier2;
        const uint8_t* blk_ptr = idx.blocks_arena + dm.byte_offset;
        const int L_pad = BitColIndex::pad_tokens_8(L);
        const size_t meta_bytes = ((static_cast<size_t>(L_pad) * 4) + 31ULL) & ~31ULL;

        const bool heap_full = (static_cast<int>(heap.size()) >= topk);
        const double tau_k = heap_full ? heap.top().first : -1e18;
        const uint32_t tau_id = heap_full ? heap.top().second : UINT32_MAX;

        if (use_es && heap_full) {
            // ----------------------------------------------------------
            // Theorem 1 Level-1 (Clamped Zero-Block-Read Bound in FP64):
            // Upward-rounded FP16 alpha_max >= s1_q + s2_q for all tokens;
            // Conservative IEEE-754 rounding margin:
            //   eps_fp(m, E_hat, T_max) = u32 * (2*m*E_hat + 8*m*max(1, T_max))
            // covers Stage-1B FP32 excess summation + Stage-2 FMA rounding + FP64 permutation drift!
            // ----------------------------------------------------------
            const double alpha_max = static_cast<double>(fp16_to_float(dm.alpha_max_f16));
            const double eps_fp = U32 * (2.0 * static_cast<double>(q_len) * cand_excess +
                                         8.0 * static_cast<double>(q_len) * max_abs_T);
            double U_curr = cand_excess + eps_fp;
            for (int j = 0; j < q_len; ++j) {
                U_curr += std::min(1.0, static_cast<double>(ws.theta_probe[j]) + alpha_max * ws.q_luts[j].l1_lut_bound);
            }

            if (U_curr < tau_k) {
                docs_skipped_l1++;
                qtoks_skipped_l2 += q_len;
                continue;
            }

            // ----------------------------------------------------------
            // Theorem 1 Level-2 (Zero extra memory reads! Piggybacks M_j onto score_doc_qtoken_avx2!)
            // ----------------------------------------------------------
            const int n_full16 = L / 16;
            const int rem = L % 16;
            const int n_strips16 = n_full16 + (rem > 8 ? 1 : 0);
            const bool has_tail8 = (rem > 0 && rem <= 8);
            bytes_touched += meta_bytes + static_cast<size_t>(n_strips16) * 256ULL + (has_tail8 ? 128ULL : 0ULL);

            docs_scored++;
            double total_score = 0.0;
            bool aborted = false;

            for (int s = 0; s < q_len; ++s) {
                const int j = ws.q_order[s];
                const float* T_row = ws.T.data() + static_cast<size_t>(j) * stride_T;
                float cmax_j = -1e9f;
                const double m_j = static_cast<double>(score_doc_qtoken_avx2(blk_ptr, L, k2, ws.q_luts[j], T_row, &cmax_j));
                qtoks_evaluated++;
                total_score += m_j;

                const double th_j = static_cast<double>(ws.theta_probe[j]);
                const double u_base = std::min(1.0, th_j + alpha_max * ws.q_luts[j].l1_lut_bound);
                const double u_j_contrib = u_base + std::max(0.0, static_cast<double>(cmax_j) - th_j);
                U_curr -= (u_j_contrib - m_j);
                if (U_curr < tau_k) {
                    qtoks_skipped_l2 += static_cast<uint64_t>(q_len - 1 - s);
                    aborted = true;
                    break;
                }
            }

            if (!aborted && better_than(total_score, di, tau_k, tau_id)) {
                heap.pop();
                heap.push({total_score, di});
            }
        } else {
            const int n_full16 = L / 16;
            const int rem = L % 16;
            const int n_strips16 = n_full16 + (rem > 8 ? 1 : 0);
            const bool has_tail8 = (rem > 0 && rem <= 8);
            bytes_touched += meta_bytes + static_cast<size_t>(n_strips16) * 256ULL + (has_tail8 ? 128ULL : 0ULL);

            docs_scored++;
            double total_score = 0.0;
            for (int j = 0; j < q_len; ++j) {
                const float* T_row = ws.T.data() + static_cast<size_t>(j) * stride_T;
                total_score += static_cast<double>(score_doc_qtoken_avx2(blk_ptr, L, k2, ws.q_luts[j], T_row, nullptr));
                qtoks_evaluated++;
            }
            if (static_cast<int>(heap.size()) < topk) {
                heap.push({total_score, di});
            } else if (better_than(total_score, di, tau_k, tau_id)) {
                heap.pop();
                heap.push({total_score, di});
            }
        }
    }

    const int n_res = static_cast<int>(heap.size());
    for (int i = n_res - 1; i >= 0; --i) {
        out_doc_ids[i] = static_cast<int32_t>(heap.top().second);
        out_scores[i] = static_cast<float>(heap.top().first);
        heap.pop();
    }
    for (int i = n_res; i < topk; ++i) {
        out_doc_ids[i] = -1;
        out_scores[i] = -1e9f;
    }

    uint64_t c_end = __rdtsc();
    auto t_end = std::chrono::steady_clock::now();

    if (stats_out) {
        stats_out->latency_us = std::chrono::duration<double, std::micro>(t_end - t_start).count();
        stats_out->rdtsc_cycles = (c_end >= c_start) ? (c_end - c_start) : 0ULL;
        stats_out->stage1_candidates = num_cands;
        stats_out->docs_scored = docs_scored;
        stats_out->docs_skipped_l1 = docs_skipped_l1;
        stats_out->qtoks_evaluated = qtoks_evaluated;
        stats_out->qtoks_skipped_l2 = qtoks_skipped_l2;
        stats_out->bytes_touched = bytes_touched;
    }
}

// Multi-threaded batch query execution returning wall-clock seconds + per-query stats
inline double search_batch(
    const BitColIndex& idx,
    const float* queries,       // [num_queries, q_stride, 128]
    const int32_t* q_lengths,   // [num_queries] (or nullptr -> fixed q_stride)
    int num_queries,
    int q_stride,
    const SearchParams& params,
    int32_t* out_doc_ids,       // [num_queries, topk]
    float* out_scores,          // [num_queries, topk]
    QueryStats* out_stats       // [num_queries] (optional)
) {
    const int topk = std::min(params.topk, idx.num_docs);
    const int n_thr = std::max(1, std::min(params.num_threads, num_queries));

    auto t0 = std::chrono::steady_clock::now();
    if (n_thr == 1) {
        SearchWorkspace ws;
        for (int qi = 0; qi < num_queries; ++qi) {
            int ql = q_lengths ? q_lengths[qi] : q_stride;
            search_single_query(
                idx, queries + static_cast<size_t>(qi) * q_stride * DIM, ql, params, ws,
                out_doc_ids + static_cast<size_t>(qi) * topk,
                out_scores + static_cast<size_t>(qi) * topk,
                out_stats ? (out_stats + qi) : nullptr
            );
        }
    } else {
        std::atomic<int> next_q{0};
        auto worker = [&]() {
            SearchWorkspace ws;
            while (true) {
                int qi = next_q.fetch_add(1);
                if (qi >= num_queries) break;
                int ql = q_lengths ? q_lengths[qi] : q_stride;
                search_single_query(
                    idx, queries + static_cast<size_t>(qi) * q_stride * DIM, ql, params, ws,
                    out_doc_ids + static_cast<size_t>(qi) * topk,
                    out_scores + static_cast<size_t>(qi) * topk,
                    out_stats ? (out_stats + qi) : nullptr
                );
            }
        };
        std::vector<std::thread> threads;
        for (int t = 0; t < n_thr; ++t) threads.emplace_back(worker);
        for (auto& th : threads) th.join();
    }
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(t1 - t0).count();
}

} // namespace bitcol

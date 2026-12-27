#pragma once
// Authentic C++20 AVX2 Multi-Vector Baselines on identical hardware & thread model:
//   1. ExactFP16Index     : Exact FP16 AVX2-FMA MaxSim Oracle (exhaustive or candidate-rerank)
//   2. PLAIDIndex         : Faithful CIKM'22 PLAID (4-stage centroid interaction + scattered 2-bit residual decompression + AVX2 MaxSim)
//   3. MVIVFIndex         : VLDB'25/26-style Token-Level Inverted File (FP16 or SQ8 scattered centroid posting lists)
//   4. Scattered1BitIndex : Layout-Ablation baseline (same pruned 1-bit WHT math, scattered by centroid with pointer indirection)
//   5. Naive1BitBQIndex   : Unpruned direct 1-bit sign binary quantization (no residual, no WHT)

#include "wht_rotate.hpp"
#include "residual_1bit_pack.hpp"
#include "simd_maxsim.hpp"
#include "safe_early_stop.hpp"

#include <vector>
#include <queue>
#include <thread>
#include <atomic>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace bitcol {

// =========================================================================
// 1. ExactFP16Index (Exact Multi-Vector Oracle)
// =========================================================================
struct ExactFP16Index {
    int32_t num_docs = 0;
    uint64_t total_tokens = 0;
    std::vector<uint64_t> doc_offsets;
    std::vector<uint16_t> tokens_f16; // [total_tokens * 128]

    size_t total_bytes() const {
        return doc_offsets.size() * sizeof(uint64_t) + tokens_f16.size() * sizeof(uint16_t);
    }

    void build(const uint16_t* raw_f16, const int32_t* doc_lengths, int32_t N) {
        num_docs = N;
        doc_offsets.assign(N + 1, 0);
        for (int i = 0; i < N; ++i) doc_offsets[i + 1] = doc_offsets[i] + static_cast<uint64_t>(doc_lengths[i]);
        total_tokens = doc_offsets[N];
        tokens_f16.assign(raw_f16, raw_f16 + total_tokens * DIM);
    }

    double search_batch(
        const float* queries, const int32_t* q_lengths, int num_queries, int q_stride,
        int topk, int num_threads, int32_t* out_ids, float* out_scores, QueryStats* out_stats
    ) const {
        const int K_out = std::min(topk, num_docs);
        const int n_thr = std::max(1, std::min(num_threads, num_queries));
        auto t0 = std::chrono::steady_clock::now();
        std::atomic<int> next_q{0};

        auto worker = [&]() {
            using Pair = std::pair<float, int32_t>;
            struct MinCmp { bool operator()(const Pair& a, const Pair& b) const { return a.first > b.first; } };
            while (true) {
                int qi = next_q.fetch_add(1);
                if (qi >= num_queries) break;
                auto qs0 = std::chrono::steady_clock::now();
                uint64_t c0 = __rdtsc();
                int ql = q_lengths ? q_lengths[qi] : q_stride;
                const float* Q = queries + static_cast<size_t>(qi) * q_stride * DIM;
                std::priority_queue<Pair, std::vector<Pair>, MinCmp> heap;

                for (int di = 0; di < num_docs; ++di) {
                    uint64_t a = doc_offsets[di];
                    uint64_t z = doc_offsets[di + 1];
                    float score = 0.0f;
                    for (int j = 0; j < ql; ++j) {
                        const float* qj = Q + static_cast<size_t>(j) * DIM;
                        float mx = -1e9f;
                        for (uint64_t t = a; t < z; ++t) {
                            float s = dot128_fp16_f32_avx2(tokens_f16.data() + t * DIM, qj);
                            if (s > mx) mx = s;
                        }
                        score += mx;
                    }
                    if (static_cast<int>(heap.size()) < K_out) heap.push({score, di});
                    else if (score > heap.top().first) { heap.pop(); heap.push({score, di}); }
                }
                int32_t* oid = out_ids + static_cast<size_t>(qi) * K_out;
                float* osc = out_scores + static_cast<size_t>(qi) * K_out;
                for (int i = static_cast<int>(heap.size()) - 1; i >= 0; --i) {
                    oid[i] = heap.top().second;
                    osc[i] = heap.top().first;
                    heap.pop();
                }
                uint64_t c1 = __rdtsc();
                auto qs1 = std::chrono::steady_clock::now();
                if (out_stats) {
                    out_stats[qi].latency_us = std::chrono::duration<double, std::micro>(qs1 - qs0).count();
                    out_stats[qi].rdtsc_cycles = (c1 >= c0) ? (c1 - c0) : 0ULL;
                    out_stats[qi].stage1_candidates = num_docs;
                    out_stats[qi].docs_scored = num_docs;
                    out_stats[qi].bytes_touched = total_tokens * DIM * sizeof(uint16_t);
                }
            }
        };
        if (n_thr == 1) worker();
        else {
            std::vector<std::thread> ths;
            for (int t = 0; t < n_thr; ++t) ths.emplace_back(worker);
            for (auto& th : ths) th.join();
        }
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double>(t1 - t0).count();
    }
};

// =========================================================================
// 2. PLAIDIndex (Faithful CIKM 2022 2-bit Residual + Centroid Interaction + Scattered Decompression)
// =========================================================================
struct PLAIDProfile {
    double stage1_centroid_us = 0.0;
    double stage2_gather_decomp_us = 0.0;
    double stage3_maxsim_us = 0.0;
};

struct PLAIDIndex {
    int32_t num_docs = 0;
    int32_t num_centroids = 0;
    uint64_t total_tokens = 0;

    // 4-level (2-bit) scalar residual quantizer bucket weights & thresholds (learned from corpus residuals)
    float bucket_weights[4] = {-0.06f, -0.02f, 0.02f, 0.06f};
    float bucket_cutoffs[3] = {-0.04f, 0.0f, 0.04f};

    std::vector<float> centroids;           // [K, 128]
    // Deduplicated doc-level IVF (Stage 1)
    std::vector<uint64_t> ivf_offsets;      // [K + 1]
    std::vector<uint32_t> ivf_doc_ids;

    // Scattered centroid-bucketed 2-bit token storage (faithful to PLAID's compressed storage + doc indirection)
    std::vector<uint16_t> pool_cids;        // [total_tokens]
    std::vector<uint8_t> pool_2bit_codes;   // [total_tokens * 32] (128 dims * 2 bits = 32B/token)

    // Per-document indirect token pointers into centroid-ordered pool
    std::vector<uint64_t> doc_ptr_offsets;  // [N + 1]
    std::vector<uint32_t> doc_token_ptrs;   // [total_tokens]

    size_t total_bytes() const {
        return centroids.size() * sizeof(float)
             + ivf_offsets.size() * sizeof(uint64_t)
             + ivf_doc_ids.size() * sizeof(uint32_t)
             + pool_cids.size() * sizeof(uint16_t)
             + pool_2bit_codes.size() * sizeof(uint8_t)
             + doc_ptr_offsets.size() * sizeof(uint64_t)
             + doc_token_ptrs.size() * sizeof(uint32_t);
    }

    void build(
        const uint16_t* raw_f16, const int32_t* doc_lengths, int32_t N,
        const float* centroids_in, int32_t K, const int32_t* token_cids
    ) {
        num_docs = N;
        num_centroids = K;
        centroids.assign(centroids_in, centroids_in + static_cast<size_t>(K) * DIM);

        doc_ptr_offsets.assign(N + 1, 0);
        for (int i = 0; i < N; ++i) doc_ptr_offsets[i + 1] = doc_ptr_offsets[i] + static_cast<uint64_t>(doc_lengths[i]);
        total_tokens = doc_ptr_offsets[N];

        // Learn exact empirical 2-bit residual quantiles (12.5%, 37.5%, 62.5%, 87.5%) on a sample of residuals!
        std::vector<float> res_sample;
        const uint64_t sample_toks = std::min<uint64_t>(total_tokens, 50000ULL);
        const uint64_t step = std::max<uint64_t>(1ULL, total_tokens / std::max<uint64_t>(1ULL, sample_toks));
        res_sample.reserve(sample_toks * 16);
        for (uint64_t t = 0; t < total_tokens; t += step) {
            const float* c = centroids.data() + static_cast<size_t>(token_cids[t]) * DIM;
            const uint16_t* v = raw_f16 + t * DIM;
            for (int d = 0; d < DIM; d += 8) {
                res_sample.push_back(fp16_to_float(v[d]) - c[d]);
            }
        }
        if (res_sample.size() >= 16) {
            std::sort(res_sample.begin(), res_sample.end());
            size_t m = res_sample.size();
            bucket_weights[0] = res_sample[m * 1 / 8];
            bucket_weights[1] = res_sample[m * 3 / 8];
            bucket_weights[2] = res_sample[m * 5 / 8];
            bucket_weights[3] = res_sample[m * 7 / 8];
            bucket_cutoffs[0] = 0.5f * (bucket_weights[0] + bucket_weights[1]);
            bucket_cutoffs[1] = 0.5f * (bucket_weights[1] + bucket_weights[2]);
            bucket_cutoffs[2] = 0.5f * (bucket_weights[2] + bucket_weights[3]);
        }

        // Group tokens in pool by centroid ID (produces realistic centroid-ordered memory layout!)
        std::vector<uint64_t> c_counts(K, 0);
        for (uint64_t t = 0; t < total_tokens; ++t) c_counts[token_cids[t]]++;
        std::vector<uint64_t> c_offsets(K + 1, 0);
        for (int k = 0; k < K; ++k) c_offsets[k + 1] = c_offsets[k] + c_counts[k];
        std::vector<uint64_t> c_cursor = c_offsets;

        pool_cids.resize(total_tokens);
        pool_2bit_codes.assign(total_tokens * 32ULL, 0);
        doc_token_ptrs.resize(total_tokens);

        // Also build doc-level deduplicated IVF
        std::vector<std::vector<uint32_t>> ivf_tmp(K);
        std::vector<uint16_t> doc_c;

        for (int32_t di = 0; di < N; ++di) {
            uint64_t a = doc_ptr_offsets[di], z = doc_ptr_offsets[di + 1];
            doc_c.clear();
            doc_c.reserve(z - a);
            for (uint64_t t = a; t < z; ++t) {
                int cid = token_cids[t];
                uint32_t slot = static_cast<uint32_t>(c_cursor[cid]++);
                doc_token_ptrs[t] = slot;
                pool_cids[slot] = static_cast<uint16_t>(cid);
                doc_c.push_back(static_cast<uint16_t>(cid));

                // Quantize 128-dim residual to 2-bit packed bytes (4 dims per byte -> 32 bytes)
                const float* c = centroids.data() + static_cast<size_t>(cid) * DIM;
                const uint16_t* v = raw_f16 + t * DIM;
                uint8_t* dst = pool_2bit_codes.data() + static_cast<size_t>(slot) * 32ULL;
                for (int b = 0; b < 32; ++b) {
                    uint8_t packed = 0;
                    for (int sub = 0; sub < 4; ++sub) {
                        int d = b * 4 + sub;
                        float r = fp16_to_float(v[d]) - c[d];
                        uint8_t q = (r < bucket_cutoffs[1])
                            ? ((r < bucket_cutoffs[0]) ? 0u : 1u)
                            : ((r < bucket_cutoffs[2]) ? 2u : 3u);
                        packed |= static_cast<uint8_t>(q << (2 * sub));
                    }
                    dst[b] = packed;
                }
            }
            std::sort(doc_c.begin(), doc_c.end());
            doc_c.erase(std::unique(doc_c.begin(), doc_c.end()), doc_c.end());
            for (uint16_t cid : doc_c) ivf_tmp[cid].push_back(static_cast<uint32_t>(di));
        }

        ivf_offsets.assign(K + 1, 0);
        for (int k = 0; k < K; ++k) ivf_offsets[k + 1] = ivf_offsets[k] + ivf_tmp[k].size();
        ivf_doc_ids.resize(ivf_offsets[K]);
        for (int k = 0; k < K; ++k) {
            if (!ivf_tmp[k].empty()) {
                std::memcpy(ivf_doc_ids.data() + ivf_offsets[k], ivf_tmp[k].data(), ivf_tmp[k].size() * sizeof(uint32_t));
            }
        }
    }

    double search_batch(
        const float* queries, const int32_t* q_lengths, int num_queries, int q_stride,
        int topk, int nprobe, int ncandidates, int num_threads,
        int32_t* out_ids, float* out_scores, QueryStats* out_stats, PLAIDProfile* prof_out = nullptr
    ) const {
        const int K_out = std::min(topk, num_docs);
        const int K = num_centroids;
        const int np = std::max(1, std::min(nprobe, K));
        const int n_thr = std::max(1, std::min(num_threads, num_queries));

        auto t0 = std::chrono::steady_clock::now();
        std::atomic<int> next_q{0};
        std::vector<PLAIDProfile> thr_profs(n_thr);

        auto worker = [&](int tid) {
            std::vector<float> T(static_cast<size_t>(q_stride) * K);
            std::vector<std::pair<float, int32_t>> probe_buf(K);
            std::vector<uint32_t> doc_stamp(num_docs, 0), doc_qstamp(num_docs, 0);
            std::vector<float> doc_tot(num_docs, 0.0f), doc_qmax(num_docs, 0.0f);
            std::vector<uint32_t> touched;
            touched.reserve(std::min(num_docs, 65536));
            std::vector<std::pair<float, uint32_t>> cands;
            std::vector<float> decomp_buf; // [max_doc_len * 128]
            uint32_t cur_stamp = 1, cur_qstamp = 1;

            using Pair = std::pair<float, int32_t>;
            struct MinCmp { bool operator()(const Pair& a, const Pair& b) const { return a.first > b.first; } };

            while (true) {
                int qi = next_q.fetch_add(1);
                if (qi >= num_queries) break;

                auto qs0 = std::chrono::steady_clock::now();
                uint64_t c0 = __rdtsc();
                int ql = q_lengths ? q_lengths[qi] : q_stride;
                const float* Q = queries + static_cast<size_t>(qi) * q_stride * DIM;

                // Stage 1: Centroid interaction (tiled AVX2 GEMM + excess-over-floor matching BitCol!)
                auto s1_0 = std::chrono::steady_clock::now();
                compute_centroid_table_tiled_avx2(Q, ql, centroids.data(), K, T.data(), K);

                cur_stamp++;
                if (cur_stamp == 0) { std::fill(doc_stamp.begin(), doc_stamp.end(), 0); cur_stamp = 1; }
                touched.clear();
                uint64_t bytes_touched = static_cast<uint64_t>(ql / 4 + 1) * K * DIM * sizeof(float);

                if (ncandidates >= num_docs || ncandidates <= 0) {
                    cands.resize(num_docs);
                    for (int i = 0; i < num_docs; ++i) cands[i] = {0.0f, static_cast<uint32_t>(i)};
                } else {
                    for (int j = 0; j < ql; ++j) {
                        const float* Trow = T.data() + static_cast<size_t>(j) * K;
                        for (int k = 0; k < K; ++k) probe_buf[k] = {Trow[k], k};
                        std::nth_element(probe_buf.begin(), probe_buf.begin() + (np - 1), probe_buf.end(),
                                         [](const auto& a, const auto& b) { return a.first > b.first; });
                        float theta_j = probe_buf[np - 1].first;
                        cur_qstamp++;
                        if (cur_qstamp == 0) { std::fill(doc_qstamp.begin(), doc_qstamp.end(), 0); cur_qstamp = 1; }
                        for (int p = 0; p < np; ++p) {
                            float sc = std::max(0.0f, probe_buf[p].first - theta_j);
                            int cid = probe_buf[p].second;
                            uint64_t beg = ivf_offsets[cid], end = ivf_offsets[cid + 1];
                            bytes_touched += (end - beg) * sizeof(uint32_t);
                            for (uint64_t pos = beg; pos < end; ++pos) {
                                uint32_t di = ivf_doc_ids[pos];
                                if (doc_stamp[di] != cur_stamp) {
                                    doc_stamp[di] = cur_stamp;
                                    doc_qstamp[di] = cur_qstamp;
                                    doc_qmax[di] = sc;
                                    doc_tot[di] = sc;
                                    touched.push_back(di);
                                } else if (doc_qstamp[di] != cur_qstamp) {
                                    doc_qstamp[di] = cur_qstamp;
                                    doc_qmax[di] = sc;
                                    doc_tot[di] += sc;
                                } else if (sc > doc_qmax[di]) {
                                    doc_tot[di] += (sc - doc_qmax[di]);
                                    doc_qmax[di] = sc;
                                }
                            }
                        }
                    }
                    cands.resize(touched.size());
                    for (size_t i = 0; i < touched.size(); ++i) cands[i] = {doc_tot[touched[i]], touched[i]};
                    size_t nc = std::min(static_cast<size_t>(ncandidates), cands.size());
                    if (cands.size() > nc) {
                        std::nth_element(cands.begin(), cands.begin() + nc, cands.end(),
                                         [](const auto& a, const auto& b) { return a.first > b.first; });
                        cands.resize(nc);
                    }
                }
                auto s1_1 = std::chrono::steady_clock::now();

                // Stage 2 & 3: Scattered Gather + 2-bit Residual Decompression + AVX2 MaxSim
                std::priority_queue<Pair, std::vector<Pair>, MinCmp> heap;
                double t_decomp = 0.0, t_maxsim = 0.0;

                for (const auto& cp : cands) {
                    uint32_t di = cp.second;
                    uint64_t a = doc_ptr_offsets[di], z = doc_ptr_offsets[di + 1];
                    int L = static_cast<int>(z - a);
                    decomp_buf.resize(static_cast<size_t>(L) * DIM);

                    auto d0 = std::chrono::steady_clock::now();
                    for (int t = 0; t < L; ++t) {
                        uint32_t slot = doc_token_ptrs[a + t];
                        uint16_t cid = pool_cids[slot];
                        const float* c = centroids.data() + static_cast<size_t>(cid) * DIM;
                        const uint8_t* code = pool_2bit_codes.data() + static_cast<size_t>(slot) * 32ULL;
                        float* dst = decomp_buf.data() + static_cast<size_t>(t) * DIM;
                        for (int b = 0; b < 32; ++b) {
                            uint8_t byte = code[b];
                            int d = b * 4;
                            dst[d + 0] = c[d + 0] + bucket_weights[(byte >> 0) & 3u];
                            dst[d + 1] = c[d + 1] + bucket_weights[(byte >> 2) & 3u];
                            dst[d + 2] = c[d + 2] + bucket_weights[(byte >> 4) & 3u];
                            dst[d + 3] = c[d + 3] + bucket_weights[(byte >> 6) & 3u];
                        }
                    }
                    // Each scattered token fetch touches a 64B cache line in pool_2bit_codes + 64B in centroids
                    bytes_touched += static_cast<uint64_t>(L) * (4 + 2 + 64);
                    auto d1 = std::chrono::steady_clock::now();

                    float score = 0.0f;
                    for (int j = 0; j < ql; ++j) {
                        const float* qj = Q + static_cast<size_t>(j) * DIM;
                        float mx = -1e9f;
                        for (int t = 0; t < L; ++t) {
                            float s = dot128_avx2(qj, decomp_buf.data() + static_cast<size_t>(t) * DIM);
                            if (s > mx) mx = s;
                        }
                        score += mx;
                    }
                    auto d2 = std::chrono::steady_clock::now();
                    if (prof_out) {
                        t_decomp += std::chrono::duration<double, std::micro>(d1 - d0).count();
                        t_maxsim += std::chrono::duration<double, std::micro>(d2 - d1).count();
                    }

                    if (static_cast<int>(heap.size()) < K_out) heap.push({score, static_cast<int32_t>(di)});
                    else if (score > heap.top().first) { heap.pop(); heap.push({score, static_cast<int32_t>(di)}); }
                }

                if (prof_out) {
                    thr_profs[tid].stage1_centroid_us += std::chrono::duration<double, std::micro>(s1_1 - s1_0).count();
                    thr_profs[tid].stage2_gather_decomp_us += t_decomp;
                    thr_profs[tid].stage3_maxsim_us += t_maxsim;
                }

                int32_t* oid = out_ids + static_cast<size_t>(qi) * K_out;
                float* osc = out_scores + static_cast<size_t>(qi) * K_out;
                int n_res = static_cast<int>(heap.size());
                for (int i = n_res - 1; i >= 0; --i) {
                    oid[i] = heap.top().second;
                    osc[i] = heap.top().first;
                    heap.pop();
                }
                for (int i = n_res; i < K_out; ++i) { oid[i] = -1; osc[i] = -1e9f; }

                uint64_t c1 = __rdtsc();
                auto qs1 = std::chrono::steady_clock::now();
                if (out_stats) {
                    out_stats[qi].latency_us = std::chrono::duration<double, std::micro>(qs1 - qs0).count();
                    out_stats[qi].rdtsc_cycles = (c1 >= c0) ? (c1 - c0) : 0ULL;
                    out_stats[qi].stage1_candidates = cands.size();
                    out_stats[qi].docs_scored = cands.size();
                    out_stats[qi].bytes_touched = bytes_touched;
                }
            }
        };

        if (n_thr == 1) worker(0);
        else {
            std::vector<std::thread> ths;
            for (int t = 0; t < n_thr; ++t) ths.emplace_back(worker, t);
            for (auto& th : ths) th.join();
        }
        if (prof_out) {
            prof_out->stage1_centroid_us = 0.0;
            prof_out->stage2_gather_decomp_us = 0.0;
            prof_out->stage3_maxsim_us = 0.0;
            for (const auto& tp : thr_profs) {
                prof_out->stage1_centroid_us += tp.stage1_centroid_us;
                prof_out->stage2_gather_decomp_us += tp.stage2_gather_decomp_us;
                prof_out->stage3_maxsim_us += tp.stage3_maxsim_us;
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double>(t1 - t0).count();
    }
};

// =========================================================================
// 3. MVIVFIndex (VLDB 2025/2026-style Token-Cluster Inverted File, FP16 / SQ8)
// =========================================================================
struct MVIVFIndex {
    int32_t num_docs = 0;
    int32_t num_centroids = 0;
    uint64_t total_tokens = 0;
    bool use_sq8 = true; // true = SQ8 (132B/tok + 4B doc_id), false = FP16 (256B/tok + 4B doc_id)

    std::vector<float> centroids;           // [K, 128]
    std::vector<uint64_t> list_offsets;     // [K + 1]
    std::vector<uint32_t> list_doc_ids;     // [total_tokens]
    std::vector<uint16_t> list_vecs_f16;    // if !use_sq8: [total_tokens * 128]
    std::vector<int8_t> list_vecs_sq8;      // if use_sq8: [total_tokens * 128]
    std::vector<float> list_scales_sq8;     // if use_sq8: [total_tokens]

    size_t total_bytes() const {
        return centroids.size() * sizeof(float)
             + list_offsets.size() * sizeof(uint64_t)
             + list_doc_ids.size() * sizeof(uint32_t)
             + list_vecs_f16.size() * sizeof(uint16_t)
             + list_vecs_sq8.size() * sizeof(int8_t)
             + list_scales_sq8.size() * sizeof(float);
    }

    void build(
        const uint16_t* raw_f16, const int32_t* doc_lengths, int32_t N,
        const float* centroids_in, int32_t K, const int32_t* token_cids,
        bool sq8_mode = true
    ) {
        num_docs = N;
        num_centroids = K;
        use_sq8 = sq8_mode;
        centroids.assign(centroids_in, centroids_in + static_cast<size_t>(K) * DIM);

        std::vector<uint64_t> doc_off(N + 1, 0);
        for (int i = 0; i < N; ++i) doc_off[i + 1] = doc_off[i] + static_cast<uint64_t>(doc_lengths[i]);
        total_tokens = doc_off[N];

        std::vector<uint64_t> counts(K, 0);
        for (uint64_t t = 0; t < total_tokens; ++t) counts[token_cids[t]]++;
        list_offsets.assign(K + 1, 0);
        for (int k = 0; k < K; ++k) list_offsets[k + 1] = list_offsets[k] + counts[k];
        std::vector<uint64_t> cursor = list_offsets;

        list_doc_ids.resize(total_tokens);
        list_vecs_f16.clear();
        list_vecs_sq8.clear();
        list_scales_sq8.clear();
        if (use_sq8) {
            list_vecs_sq8.resize(total_tokens * DIM);
            list_scales_sq8.resize(total_tokens);
        } else {
            list_vecs_f16.resize(total_tokens * DIM);
        }

        for (int32_t di = 0; di < N; ++di) {
            for (uint64_t t = doc_off[di]; t < doc_off[di + 1]; ++t) {
                int cid = token_cids[t];
                uint64_t pos = cursor[cid]++;
                list_doc_ids[pos] = static_cast<uint32_t>(di);
                const uint16_t* src = raw_f16 + t * DIM;
                if (use_sq8) {
                    float tmp[DIM];
                    float mx = 1e-6f;
                    for (int d = 0; d < DIM; ++d) {
                        tmp[d] = fp16_to_float(src[d]);
                        float a = std::fabs(tmp[d]);
                        if (a > mx) mx = a;
                    }
                    float inv = 127.0f / mx;
                    list_scales_sq8[pos] = mx / 127.0f;
                    int8_t* dst = list_vecs_sq8.data() + pos * DIM;
                    for (int d = 0; d < DIM; ++d) {
                        dst[d] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lrintf(tmp[d] * inv)), -127, 127));
                    }
                } else {
                    std::memcpy(list_vecs_f16.data() + pos * DIM, src, sizeof(uint16_t) * DIM);
                }
            }
        }
    }

    static inline float dot128_sq8_f32_avx2(const int8_t* a, float scale_a, const float* b) {
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        for (int i = 0; i < 128; i += 16) {
            __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
            __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(raw));
            __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(raw, 8)));
            acc0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(b + i), acc0);
            acc1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(b + i + 8), acc1);
        }
        __m256 sum = _mm256_add_ps(acc0, acc1);
        __m128 s = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        return _mm_cvtss_f32(s) * scale_a;
    }

    double search_batch(
        const float* queries, const int32_t* q_lengths, int num_queries, int q_stride,
        int topk, int nprobe, int num_threads,
        int32_t* out_ids, float* out_scores, QueryStats* out_stats
    ) const {
        const int K_out = std::min(topk, num_docs);
        const int K = num_centroids;
        const int np = std::max(1, std::min(nprobe, K));
        const int n_thr = std::max(1, std::min(num_threads, num_queries));

        auto t0 = std::chrono::steady_clock::now();
        std::atomic<int> next_q{0};

        auto worker = [&]() {
            std::vector<std::pair<float, int32_t>> probe_buf(K);
            std::vector<uint32_t> doc_stamp(num_docs, 0), doc_qstamp(num_docs, 0);
            std::vector<float> doc_tot(num_docs, 0.0f), doc_qmax(num_docs, 0.0f);
            std::vector<uint32_t> touched;
            touched.reserve(std::min(num_docs, 65536));
            uint32_t cur_stamp = 1, cur_qstamp = 1;

            using Pair = std::pair<float, int32_t>;
            struct MinCmp { bool operator()(const Pair& a, const Pair& b) const { return a.first > b.first; } };

            while (true) {
                int qi = next_q.fetch_add(1);
                if (qi >= num_queries) break;

                auto qs0 = std::chrono::steady_clock::now();
                uint64_t c0 = __rdtsc();
                int ql = q_lengths ? q_lengths[qi] : q_stride;
                const float* Q = queries + static_cast<size_t>(qi) * q_stride * DIM;

                cur_stamp++;
                if (cur_stamp == 0) { std::fill(doc_stamp.begin(), doc_stamp.end(), 0); cur_stamp = 1; }
                touched.clear();
                uint64_t bytes_touched = static_cast<uint64_t>(ql) * K * DIM * sizeof(float);
                uint64_t toks_scanned = 0;

                for (int j = 0; j < ql; ++j) {
                    const float* qj = Q + static_cast<size_t>(j) * DIM;
                    for (int k = 0; k < K; ++k) {
                        probe_buf[k] = {dot128_avx2(qj, centroids.data() + static_cast<size_t>(k) * DIM), k};
                    }
                    std::nth_element(probe_buf.begin(), probe_buf.begin() + np, probe_buf.end(),
                                     [](const auto& a, const auto& b) { return a.first > b.first; });

                    cur_qstamp++;
                    if (cur_qstamp == 0) { std::fill(doc_qstamp.begin(), doc_qstamp.end(), 0); cur_qstamp = 1; }

                    for (int p = 0; p < np; ++p) {
                        int cid = probe_buf[p].second;
                        uint64_t beg = list_offsets[cid], end = list_offsets[cid + 1];
                        toks_scanned += (end - beg);
                        bytes_touched += (end - beg) * (use_sq8 ? 136ULL : 260ULL);
                        for (uint64_t pos = beg; pos < end; ++pos) {
                            uint32_t di = list_doc_ids[pos];
                            float s = use_sq8
                                ? dot128_sq8_f32_avx2(list_vecs_sq8.data() + pos * DIM, list_scales_sq8[pos], qj)
                                : dot128_fp16_f32_avx2(list_vecs_f16.data() + pos * DIM, qj);
                            if (doc_stamp[di] != cur_stamp) {
                                doc_stamp[di] = cur_stamp;
                                doc_qstamp[di] = cur_qstamp;
                                doc_qmax[di] = s;
                                doc_tot[di] = s;
                                touched.push_back(di);
                            } else if (doc_qstamp[di] != cur_qstamp) {
                                doc_qstamp[di] = cur_qstamp;
                                doc_qmax[di] = s;
                                doc_tot[di] += s;
                            } else if (s > doc_qmax[di]) {
                                doc_tot[di] += (s - doc_qmax[di]);
                                doc_qmax[di] = s;
                            }
                        }
                    }
                }

                std::priority_queue<Pair, std::vector<Pair>, MinCmp> heap;
                for (uint32_t di : touched) {
                    float sc = doc_tot[di];
                    if (static_cast<int>(heap.size()) < K_out) heap.push({sc, static_cast<int32_t>(di)});
                    else if (sc > heap.top().first) { heap.pop(); heap.push({sc, static_cast<int32_t>(di)}); }
                }
                int32_t* oid = out_ids + static_cast<size_t>(qi) * K_out;
                float* osc = out_scores + static_cast<size_t>(qi) * K_out;
                int n_res = static_cast<int>(heap.size());
                for (int i = n_res - 1; i >= 0; --i) {
                    oid[i] = heap.top().second;
                    osc[i] = heap.top().first;
                    heap.pop();
                }
                for (int i = n_res; i < K_out; ++i) { oid[i] = -1; osc[i] = -1e9f; }

                uint64_t c1 = __rdtsc();
                auto qs1 = std::chrono::steady_clock::now();
                if (out_stats) {
                    out_stats[qi].latency_us = std::chrono::duration<double, std::micro>(qs1 - qs0).count();
                    out_stats[qi].rdtsc_cycles = (c1 >= c0) ? (c1 - c0) : 0ULL;
                    out_stats[qi].stage1_candidates = touched.size();
                    out_stats[qi].docs_scored = touched.size();
                    out_stats[qi].qtoks_evaluated = toks_scanned;
                    out_stats[qi].bytes_touched = bytes_touched;
                }
            }
        };

        if (n_thr == 1) worker();
        else {
            std::vector<std::thread> ths;
            for (int t = 0; t < n_thr; ++t) ths.emplace_back(worker);
            for (auto& th : ths) th.join();
        }
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double>(t1 - t0).count();
    }
};

// =========================================================================
// 4. Scattered1BitIndex (Layout-Ablation: same pruned WHT 1-bit math, scattered in centroid pool!)
// =========================================================================
struct Scattered1BitIndex {
    int32_t num_docs = 0;
    int32_t num_centroids = 0;
    uint64_t total_kept_tokens = 0;

    WHTRotator rotator;
    std::vector<float> centroids_rot;
    std::vector<uint64_t> ivf_offsets;
    std::vector<uint32_t> ivf_doc_ids;

    // Scattered token pool ordered by centroid ID (NOT doc-contiguous, NOT transposed!)
    std::vector<uint16_t> pool_cids;
    std::vector<uint16_t> pool_scales_f16;
    std::vector<uint8_t> pool_bits;        // [total_kept_tokens * 16]
    std::vector<uint64_t> doc_ptr_offsets; // [N + 1]
    std::vector<uint32_t> doc_token_ptrs;  // [total_kept_tokens]

    size_t total_bytes() const {
        return centroids_rot.size() * sizeof(float)
             + ivf_offsets.size() * sizeof(uint64_t) + ivf_doc_ids.size() * sizeof(uint32_t)
             + pool_cids.size() * sizeof(uint16_t) + pool_scales_f16.size() * sizeof(uint16_t)
             + pool_bits.size() * sizeof(uint8_t)
             + doc_ptr_offsets.size() * sizeof(uint64_t) + doc_token_ptrs.size() * sizeof(uint32_t);
    }

    // Construct directly from an already-built BitColIndex (guarantees 100% identical pruned tokens & 1-bit codes!)
    void build_from_bitcol(const BitColIndex& bc) {
        num_docs = bc.num_docs;
        num_centroids = bc.num_centroids;
        total_kept_tokens = bc.total_kept_tokens;
        rotator = bc.rotator;
        centroids_rot = bc.centroids_rot;
        ivf_offsets = bc.ivf_offsets;
        ivf_doc_ids = bc.ivf_doc_ids;

        // First count tokens per centroid
        std::vector<uint64_t> c_counts(num_centroids, 0);
        doc_ptr_offsets.assign(num_docs + 1, 0);
        for (int di = 0; di < num_docs; ++di) {
            int L = bc.doc_meta[di].num_tokens;
            doc_ptr_offsets[di + 1] = doc_ptr_offsets[di] + L;
            const uint16_t* cids = reinterpret_cast<const uint16_t*>(bc.blocks_arena + bc.doc_meta[di].byte_offset);
            for (int t = 0; t < L; ++t) c_counts[cids[t]]++;
        }
        std::vector<uint64_t> c_off(num_centroids + 1, 0);
        for (int k = 0; k < num_centroids; ++k) c_off[k + 1] = c_off[k] + c_counts[k];
        std::vector<uint64_t> c_cur = c_off;

        pool_cids.resize(total_kept_tokens);
        pool_scales_f16.resize(total_kept_tokens);
        pool_bits.resize(total_kept_tokens * CODE_BYTES);
        doc_token_ptrs.resize(total_kept_tokens);

        for (int di = 0; di < num_docs; ++di) {
            const DocMeta& dm = bc.doc_meta[di];
            int L = dm.num_tokens;
            int L_pad = BitColIndex::pad_tokens_8(L);
            const uint8_t* blk = bc.blocks_arena + dm.byte_offset;
            const uint16_t* cids = reinterpret_cast<const uint16_t*>(blk);
            const uint16_t* scales = cids + L_pad;
            size_t meta_bytes = ((static_cast<size_t>(L_pad) * 4) + 31ULL) & ~31ULL;
            const uint8_t* t1 = blk + meta_bytes;
            int n_full16 = L / 16, rem = L % 16;
            int n_strips16 = n_full16 + (rem > 8 ? 1 : 0);

            for (int t = 0; t < L; ++t) {
                uint16_t cid = cids[t];
                uint32_t slot = static_cast<uint32_t>(c_cur[cid]++);
                doc_token_ptrs[doc_ptr_offsets[di] + t] = slot;
                pool_cids[slot] = cid;
                pool_scales_f16[slot] = scales[t];

                // Untranspose bits back to per-token 16 bytes
                uint8_t* dst = pool_bits.data() + static_cast<size_t>(slot) * CODE_BYTES;
                int s = t / 16;
                int lane = t % 16;
                if (s < n_strips16) {
                    const uint8_t* strip = t1 + static_cast<size_t>(s) * 256ULL;
                    for (int b = 0; b < CODE_BYTES; ++b) dst[b] = strip[b * 16 + lane];
                } else {
                    const uint8_t* strip = t1 + static_cast<size_t>(n_strips16) * 256ULL;
                    for (int b = 0; b < CODE_BYTES; ++b) dst[b] = strip[b * 8 + lane];
                }
            }
        }
    }

    // Score one token using scalar nibble lookup from scattered pool (authentic scattered access pattern!)
    static inline float eval_single_token_lut(const uint8_t* code16, const int8_t* lut32x16, float inv_delta) {
        int32_t sum = 0;
        for (int b = 0; b < CODE_BYTES; ++b) {
            uint8_t byte = code16[b];
            sum += lut32x16[(2 * b) * 16 + (byte & 0x0F)];
            sum += lut32x16[(2 * b + 1) * 16 + ((byte >> 4) & 0x0F)];
        }
        return static_cast<float>(sum) * inv_delta;
    }

    double search_batch(
        const float* queries, const int32_t* q_lengths, int num_queries, int q_stride,
        int topk, int nprobe, int ncandidates, int num_threads,
        int32_t* out_ids, float* out_scores, QueryStats* out_stats
    ) const {
        const int K_out = std::min(topk, num_docs);
        const int K = num_centroids;
        const int np = std::max(1, std::min(nprobe, K));
        const int n_thr = std::max(1, std::min(num_threads, num_queries));

        auto t0 = std::chrono::steady_clock::now();
        std::atomic<int> next_q{0};

        auto worker = [&]() {
            std::vector<float> q_rot(static_cast<size_t>(q_stride) * DIM);
            std::vector<QueryTokenLUT> q_luts(q_stride);
            std::vector<int8_t> flat_luts(static_cast<size_t>(q_stride) * 32 * 16);
            std::vector<float> T(static_cast<size_t>(q_stride) * K);
            std::vector<std::pair<float, int32_t>> probe_buf(K);
            std::vector<uint32_t> doc_stamp(num_docs, 0), doc_qstamp(num_docs, 0);
            std::vector<float> doc_tot(num_docs, 0.0f), doc_qmax(num_docs, 0.0f);
            std::vector<uint32_t> touched;
            std::vector<std::pair<float, uint32_t>> cands;
            uint32_t cur_stamp = 1, cur_qstamp = 1;

            using Pair = std::pair<float, int32_t>;
            struct MinCmp { bool operator()(const Pair& a, const Pair& b) const { return a.first > b.first; } };

            while (true) {
                int qi = next_q.fetch_add(1);
                if (qi >= num_queries) break;
                auto qs0 = std::chrono::steady_clock::now();
                uint64_t c0 = __rdtsc();
                int ql = q_lengths ? q_lengths[qi] : q_stride;
                const float* Q = queries + static_cast<size_t>(qi) * q_stride * DIM;

                for (int j = 0; j < ql; ++j) {
                    float* qr = q_rot.data() + static_cast<size_t>(j) * DIM;
                    rotator.rotate(Q + static_cast<size_t>(j) * DIM, qr);
                    build_query_token_lut(qr, q_luts[j]);
                    int8_t* fl = flat_luts.data() + static_cast<size_t>(j) * 512;
                    for (int b = 0; b < CODE_BYTES; ++b) {
                        alignas(32) int8_t tmp[32];
                        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), q_luts[j].pair[b]);
                        std::memcpy(fl + (2 * b) * 16, tmp, 16);
                        std::memcpy(fl + (2 * b + 1) * 16, tmp + 16, 16);
                    }
                }
                compute_centroid_table_tiled_avx2(q_rot.data(), ql, centroids_rot.data(), K, T.data(), K);

                cur_stamp++;
                if (cur_stamp == 0) { std::fill(doc_stamp.begin(), doc_stamp.end(), 0); cur_stamp = 1; }
                touched.clear();
                uint64_t bytes_touched = static_cast<uint64_t>(ql / 4 + 1) * K * DIM * sizeof(float);

                if (ncandidates >= num_docs || ncandidates <= 0) {
                    cands.resize(num_docs);
                    for (int i = 0; i < num_docs; ++i) cands[i] = {0.0f, static_cast<uint32_t>(i)};
                } else {
                    for (int j = 0; j < ql; ++j) {
                        const float* Trow = T.data() + static_cast<size_t>(j) * K;
                        for (int k = 0; k < K; ++k) probe_buf[k] = {Trow[k], k};
                        std::nth_element(probe_buf.begin(), probe_buf.begin() + (np - 1), probe_buf.end(),
                                         [](const auto& a, const auto& b) { return a.first > b.first; });
                        float theta_j = probe_buf[np - 1].first;
                        cur_qstamp++;
                        if (cur_qstamp == 0) { std::fill(doc_qstamp.begin(), doc_qstamp.end(), 0); cur_qstamp = 1; }
                        for (int p = 0; p < np; ++p) {
                            float sc = std::max(0.0f, probe_buf[p].first - theta_j);
                            int cid = probe_buf[p].second;
                            uint64_t beg = ivf_offsets[cid], end = ivf_offsets[cid + 1];
                            bytes_touched += (end - beg) * sizeof(uint32_t);
                            for (uint64_t pos = beg; pos < end; ++pos) {
                                uint32_t di = ivf_doc_ids[pos];
                                if (doc_stamp[di] != cur_stamp) {
                                    doc_stamp[di] = cur_stamp; doc_qstamp[di] = cur_qstamp;
                                    doc_qmax[di] = sc; doc_tot[di] = sc; touched.push_back(di);
                                } else if (doc_qstamp[di] != cur_qstamp) {
                                    doc_qstamp[di] = cur_qstamp; doc_qmax[di] = sc; doc_tot[di] += sc;
                                } else if (sc > doc_qmax[di]) {
                                    doc_tot[di] += (sc - doc_qmax[di]); doc_qmax[di] = sc;
                                }
                            }
                        }
                    }
                    cands.resize(touched.size());
                    for (size_t i = 0; i < touched.size(); ++i) cands[i] = {doc_tot[touched[i]], touched[i]};
                    size_t nc = std::min(static_cast<size_t>(ncandidates), cands.size());
                    if (cands.size() > nc) {
                        std::nth_element(cands.begin(), cands.begin() + nc, cands.end(),
                                         [](const auto& a, const auto& b) { return a.first > b.first; });
                        cands.resize(nc);
                    }
                }

                std::priority_queue<Pair, std::vector<Pair>, MinCmp> heap;
                for (const auto& cp : cands) {
                    uint32_t di = cp.second;
                    uint64_t a = doc_ptr_offsets[di], z = doc_ptr_offsets[di + 1];
                    // Scattered token pool access: each random token touch brings in a 64B cache line!
                    bytes_touched += (z - a) * (4 + 64);
                    float score = 0.0f;
                    for (int j = 0; j < ql; ++j) {
                        const float* Trow = T.data() + static_cast<size_t>(j) * K;
                        const int8_t* fl = flat_luts.data() + static_cast<size_t>(j) * 512;
                        float inv_d = q_luts[j].inv_delta;
                        float mx = -1e9f;
                        for (uint64_t p = a; p < z; ++p) {
                            uint32_t slot = doc_token_ptrs[p];
                            float s = Trow[pool_cids[slot]]
                                    + fp16_to_float(pool_scales_f16[slot])
                                    * eval_single_token_lut(pool_bits.data() + static_cast<size_t>(slot) * CODE_BYTES, fl, inv_d);
                            s = std::min(1.0f, s);
                            if (s > mx) mx = s;
                        }
                        score += mx;
                    }
                    if (static_cast<int>(heap.size()) < K_out) heap.push({score, static_cast<int32_t>(di)});
                    else if (score > heap.top().first) { heap.pop(); heap.push({score, static_cast<int32_t>(di)}); }
                }

                int32_t* oid = out_ids + static_cast<size_t>(qi) * K_out;
                float* osc = out_scores + static_cast<size_t>(qi) * K_out;
                int n_res = static_cast<int>(heap.size());
                for (int i = n_res - 1; i >= 0; --i) {
                    oid[i] = heap.top().second; osc[i] = heap.top().first; heap.pop();
                }
                for (int i = n_res; i < K_out; ++i) { oid[i] = -1; osc[i] = -1e9f; }

                uint64_t c1 = __rdtsc();
                auto qs1 = std::chrono::steady_clock::now();
                if (out_stats) {
                    out_stats[qi].latency_us = std::chrono::duration<double, std::micro>(qs1 - qs0).count();
                    out_stats[qi].rdtsc_cycles = (c1 >= c0) ? (c1 - c0) : 0ULL;
                    out_stats[qi].stage1_candidates = cands.size();
                    out_stats[qi].docs_scored = cands.size();
                    out_stats[qi].bytes_touched = bytes_touched;
                }
            }
        };

        if (n_thr == 1) worker();
        else {
            std::vector<std::thread> ths;
            for (int t = 0; t < n_thr; ++t) ths.emplace_back(worker);
            for (auto& th : ths) th.join();
        }
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double>(t1 - t0).count();
    }
};

// =========================================================================
// 5. Naive1BitBQIndex (Direct Sign 1-Bit Binary Quantization, No Residual, No WHT, No Pruning)
// =========================================================================
struct Naive1BitBQIndex {
    int32_t num_docs = 0;
    uint64_t total_tokens = 0;
    std::vector<uint64_t> doc_offsets;
    std::vector<uint64_t> bits_u64; // [total_tokens * 2] (16 bytes/token)

    size_t total_bytes() const {
        return doc_offsets.size() * sizeof(uint64_t) + bits_u64.size() * sizeof(uint64_t);
    }

    void build(const uint16_t* raw_f16, const int32_t* doc_lengths, int32_t N) {
        num_docs = N;
        doc_offsets.assign(N + 1, 0);
        for (int i = 0; i < N; ++i) doc_offsets[i + 1] = doc_offsets[i] + static_cast<uint64_t>(doc_lengths[i]);
        total_tokens = doc_offsets[N];
        bits_u64.assign(total_tokens * 2ULL, 0ULL);
        for (uint64_t t = 0; t < total_tokens; ++t) {
            const uint16_t* v = raw_f16 + t * DIM;
            uint64_t w0 = 0, w1 = 0;
            for (int d = 0; d < 64; ++d) if (fp16_to_float(v[d]) >= 0.0f) w0 |= (1ULL << d);
            for (int d = 0; d < 64; ++d) if (fp16_to_float(v[64 + d]) >= 0.0f) w1 |= (1ULL << d);
            bits_u64[t * 2 + 0] = w0;
            bits_u64[t * 2 + 1] = w1;
        }
    }

    double search_batch(
        const float* queries, const int32_t* q_lengths, int num_queries, int q_stride,
        int topk, int num_threads, int32_t* out_ids, float* out_scores, QueryStats* out_stats
    ) const {
        const int K_out = std::min(topk, num_docs);
        const int n_thr = std::max(1, std::min(num_threads, num_queries));
        auto t0 = std::chrono::steady_clock::now();
        std::atomic<int> next_q{0};

        auto worker = [&]() {
            using Pair = std::pair<float, int32_t>;
            struct MinCmp { bool operator()(const Pair& a, const Pair& b) const { return a.first > b.first; } };
            std::vector<uint64_t> q_bits(static_cast<size_t>(q_stride) * 2);

            while (true) {
                int qi = next_q.fetch_add(1);
                if (qi >= num_queries) break;
                auto qs0 = std::chrono::steady_clock::now();
                uint64_t c0 = __rdtsc();
                int ql = q_lengths ? q_lengths[qi] : q_stride;
                const float* Q = queries + static_cast<size_t>(qi) * q_stride * DIM;
                for (int j = 0; j < ql; ++j) {
                    const float* qj = Q + static_cast<size_t>(j) * DIM;
                    uint64_t w0 = 0, w1 = 0;
                    for (int d = 0; d < 64; ++d) if (qj[d] >= 0.0f) w0 |= (1ULL << d);
                    for (int d = 0; d < 64; ++d) if (qj[64 + d] >= 0.0f) w1 |= (1ULL << d);
                    q_bits[j * 2 + 0] = w0;
                    q_bits[j * 2 + 1] = w1;
                }

                std::priority_queue<Pair, std::vector<Pair>, MinCmp> heap;
                for (int di = 0; di < num_docs; ++di) {
                    uint64_t a = doc_offsets[di], z = doc_offsets[di + 1];
                    int total_score = 0;
                    for (int j = 0; j < ql; ++j) {
                        uint64_t qw0 = q_bits[j * 2 + 0], qw1 = q_bits[j * 2 + 1];
                        int best_ham = 128;
                        for (uint64_t t = a; t < z; ++t) {
                            int h = __builtin_popcountll(qw0 ^ bits_u64[t * 2 + 0])
                                  + __builtin_popcountll(qw1 ^ bits_u64[t * 2 + 1]);
                            if (h < best_ham) best_ham = h;
                        }
                        total_score += (128 - 2 * best_ham);
                    }
                    float sc = static_cast<float>(total_score) / 128.0f;
                    if (static_cast<int>(heap.size()) < K_out) heap.push({sc, di});
                    else if (sc > heap.top().first) { heap.pop(); heap.push({sc, di}); }
                }

                int32_t* oid = out_ids + static_cast<size_t>(qi) * K_out;
                float* osc = out_scores + static_cast<size_t>(qi) * K_out;
                for (int i = static_cast<int>(heap.size()) - 1; i >= 0; --i) {
                    oid[i] = heap.top().second; osc[i] = heap.top().first; heap.pop();
                }
                uint64_t c1 = __rdtsc();
                auto qs1 = std::chrono::steady_clock::now();
                if (out_stats) {
                    out_stats[qi].latency_us = std::chrono::duration<double, std::micro>(qs1 - qs0).count();
                    out_stats[qi].rdtsc_cycles = (c1 >= c0) ? (c1 - c0) : 0ULL;
                    out_stats[qi].docs_scored = num_docs;
                    out_stats[qi].bytes_touched = total_tokens * 16ULL;
                }
            }
        };

        if (n_thr == 1) worker();
        else {
            std::vector<std::thread> ths;
            for (int t = 0; t < n_thr; ++t) ths.emplace_back(worker);
            for (auto& th : ths) th.join();
        }
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double>(t1 - t0).count();
    }
};

} // namespace bitcol

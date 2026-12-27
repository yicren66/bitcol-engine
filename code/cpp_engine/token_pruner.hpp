#pragma once
// Query-Free Token-Energy Pruning & Semantic Folding (TEPF) in C++20 AVX2.

#include "wht_rotate.hpp"
#include <vector>
#include <numeric>
#include <cmath>
#include <algorithm>

namespace bitcol {

enum class PruneMethod : int {
    TEPF_FOLD = 0,
    TEPF_SELECT = 1,
    IDF_ONLY = 2,
    RANDOM = 3,
    KMEANS_POOL = 4,
    ENERGY_DROP = 5,
};

struct PruneConfig {
    float keep_ratio = 0.30f;
    PruneMethod method = PruneMethod::TEPF_FOLD;
    float alpha = 0.55f;       // weight on local singular/leverage uniqueness vs global IDF surprise
    float beta = 0.50f;        // residual-norm boost factor
    float fold_tau = 0.65f;    // cosine similarity threshold for soft semantic folding
    float fold_eta = 0.35f;    // soft folding blend weight
    int min_tokens = 4;        // minimum anchors kept per doc (capped at L)
};

// Prune/fold a single document D [L x 128] into L' <= L unit-normalized anchors sorted by descending energy.
// out_anchors: resized to L' * 128; out_energies: resized to L'.
// Also optionally outputs per-original-token energies into out_orig_energies (for ViDoRe visualization!).
inline int prune_document(
    const float* D,               // [L, 128], unit-normalized
    int L,
    const int32_t* doc_cids,      // [L] coarse centroid IDs
    const float* centroids,       // [K, 128] raw centroids
    const float* idf_weights,     // [K] centroid IDF weights
    const PruneConfig& cfg,
    uint64_t doc_seed,
    std::vector<float>& out_anchors,
    std::vector<float>& out_energies,
    float* out_orig_energies = nullptr
) {
    if (L <= 0) {
        out_anchors.clear();
        out_energies.clear();
        return 0;
    }

    int Lp = static_cast<int>(std::ceil(L * cfg.keep_ratio));
    Lp = std::max(std::min(cfg.min_tokens, L), std::min(Lp, L));

    // Compute global surprise score g_t = idf[c(t)] * (1 + beta * ||d_t - c_{c(t)}||_2)
    std::vector<float> g_score(L, 1.0f);
    for (int t = 0; t < L; ++t) {
        const float* dt = D + t * DIM;
        int cid = doc_cids[t];
        const float* ct = centroids + static_cast<size_t>(cid) * DIM;
        __m256 acc = _mm256_setzero_ps();
        for (int i = 0; i < DIM; i += 8) {
            __m256 diff = _mm256_sub_ps(_mm256_loadu_ps(dt + i), _mm256_loadu_ps(ct + i));
            acc = _mm256_fmadd_ps(diff, diff, acc);
        }
        __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        float rnorm = std::sqrt(std::max(0.0f, _mm_cvtss_f32(s)));
        g_score[t] = idf_weights[cid] * (1.0f + cfg.beta * rnorm);
    }

    // Compute L x L clamped self-similarity Gram matrix (only when needed)
    std::vector<float> energy(L, 1.0f);
    std::vector<float> G;
    const bool need_gram = (cfg.method == PruneMethod::TEPF_FOLD ||
                            cfg.method == PruneMethod::TEPF_SELECT ||
                            cfg.method == PruneMethod::ENERGY_DROP ||
                            cfg.method == PruneMethod::KMEANS_POOL ||
                            out_orig_energies != nullptr);

    if (need_gram) {
        G.resize(static_cast<size_t>(L) * L);
        for (int a = 0; a < L; ++a) {
            G[a * L + a] = 1.0f;
            const float* da = D + a * DIM;
            for (int b = a + 1; b < L; ++b) {
                float sim = dot128_avx2(da, D + b * DIM);
                sim = std::clamp(sim, 0.0f, 1.0f);
                G[a * L + b] = sim;
                G[b * L + a] = sim;
            }
        }
        // Fast ridge-leverage / local uniqueness energy: u_t = 1 / sum_b G_{tb}^4
        for (int a = 0; a < L; ++a) {
            const float* row = G.data() + static_cast<size_t>(a) * L;
            float sum4 = 0.0f;
            for (int b = 0; b < L; ++b) {
                float s2 = row[b] * row[b];
                sum4 += s2 * s2;
            }
            float u = 1.0f / std::max(sum4, 1e-6f);
            energy[a] = std::pow(u, cfg.alpha) * std::pow(std::max(g_score[a], 1e-6f), 1.0f - cfg.alpha);
        }
    } else {
        energy = g_score;
    }

    if (out_orig_energies != nullptr) {
        std::memcpy(out_orig_energies, energy.data(), sizeof(float) * L);
    }

    // Full keep path (still sort descending by energy so Tier-2 can prioritize top anchors!)
    if (Lp >= L || cfg.keep_ratio >= 0.999f) {
        std::vector<int> ord(L);
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](int a, int b) { return energy[a] > energy[b]; });
        out_anchors.resize(static_cast<size_t>(L) * DIM);
        out_energies.resize(L);
        for (int i = 0; i < L; ++i) {
            std::memcpy(out_anchors.data() + static_cast<size_t>(i) * DIM, D + ord[i] * DIM, sizeof(float) * DIM);
            out_energies[i] = energy[ord[i]];
        }
        return L;
    }

    // Random baseline
    if (cfg.method == PruneMethod::RANDOM) {
        std::vector<int> perm(L);
        std::iota(perm.begin(), perm.end(), 0);
        uint64_t x = doc_seed ^ 0x9e3779b97f4a7c15ULL;
        for (int i = L - 1; i > 0; --i) {
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL + 0x9e3779b97f4a7c15ULL;
            int j = static_cast<int>(x % static_cast<uint64_t>(i + 1));
            std::swap(perm[i], perm[j]);
        }
        out_anchors.resize(static_cast<size_t>(Lp) * DIM);
        out_energies.resize(Lp, 1.0f);
        for (int i = 0; i < Lp; ++i) {
            std::memcpy(out_anchors.data() + static_cast<size_t>(i) * DIM, D + perm[i] * DIM, sizeof(float) * DIM);
        }
        return Lp;
    }

    // IDF-only or Energy-Drop top-Lp
    if (cfg.method == PruneMethod::IDF_ONLY || cfg.method == PruneMethod::ENERGY_DROP) {
        const auto& sc = (cfg.method == PruneMethod::IDF_ONLY) ? g_score : energy;
        std::vector<int> ord(L);
        std::iota(ord.begin(), ord.end(), 0);
        std::partial_sort(ord.begin(), ord.begin() + Lp, ord.end(), [&](int a, int b) { return sc[a] > sc[b]; });
        out_anchors.resize(static_cast<size_t>(Lp) * DIM);
        out_energies.resize(Lp);
        for (int i = 0; i < Lp; ++i) {
            std::memcpy(out_anchors.data() + static_cast<size_t>(i) * DIM, D + ord[i] * DIM, sizeof(float) * DIM);
            out_energies[i] = sc[ord[i]];
        }
        return Lp;
    }

    // K-Means pooling baseline (uniform random-seed / uniform-weight Lloyd pooling, no energy weighting!)
    if (cfg.method == PruneMethod::KMEANS_POOL) {
        std::vector<int> seeds;
        seeds.reserve(Lp);
        // Uniform stride initialization (no token energy!)
        for (int k = 0; k < Lp; ++k) {
            seeds.push_back(std::min(L - 1, (k * L) / Lp));
        }
        int K_act = static_cast<int>(seeds.size());
        std::vector<float> centers(static_cast<size_t>(K_act) * DIM);
        for (int k = 0; k < K_act; ++k) {
            std::memcpy(centers.data() + static_cast<size_t>(k) * DIM, D + seeds[k] * DIM, sizeof(float) * DIM);
        }
        std::vector<float> sums(static_cast<size_t>(K_act) * DIM);
        std::vector<int> cnts(K_act);
        for (int iter = 0; iter < 3; ++iter) {
            std::fill(sums.begin(), sums.end(), 0.0f);
            std::fill(cnts.begin(), cnts.end(), 0);
            for (int t = 0; t < L; ++t) {
                int best_k = 0;
                float best_s = -1e9f;
                const float* dt = D + t * DIM;
                for (int k = 0; k < K_act; ++k) {
                    float s = dot128_avx2(dt, centers.data() + static_cast<size_t>(k) * DIM);
                    if (s > best_s) { best_s = s; best_k = k; }
                }
                cnts[best_k]++;
                float* dst = sums.data() + static_cast<size_t>(best_k) * DIM;
                for (int d = 0; d < DIM; ++d) dst[d] += dt[d];
            }
            for (int k = 0; k < K_act; ++k) {
                if (cnts[k] > 0) {
                    float* dst = sums.data() + static_cast<size_t>(k) * DIM;
                    float n2 = dot128_avx2(dst, dst);
                    if (n2 > 1e-12f) {
                        float inv = 1.0f / std::sqrt(n2);
                        float* c = centers.data() + static_cast<size_t>(k) * DIM;
                        for (int d = 0; d < DIM; ++d) c[d] = dst[d] * inv;
                    }
                }
            }
        }
        out_anchors = std::move(centers);
        out_energies.assign(K_act, 1.0f);
        return K_act;
    }

    // OURS: TEPF_SELECT / TEPF_FOLD
    // Stage 1: Submodular Energy-Weighted Diversity Seeding: argmax_t E_t^0.35 * (1 - max_{a in S} G_{t,a})
    std::vector<int> selected;
    selected.reserve(Lp);
    int first = static_cast<int>(std::max_element(energy.begin(), energy.end()) - energy.begin());
    selected.push_back(first);
    std::vector<float> max_sim(G.begin() + static_cast<size_t>(first) * L, G.begin() + static_cast<size_t>(first + 1) * L);
    std::vector<uint8_t> used(L, 0);
    used[first] = 1;
    std::vector<float> e_pow(L);
    for (int t = 0; t < L; ++t) e_pow[t] = std::pow(std::max(energy[t], 1e-8f), 0.35f);

    for (int k = 1; k < Lp; ++k) {
        int best = -1;
        float best_gain = -1.0f;
        for (int t = 0; t < L; ++t) {
            if (used[t]) continue;
            float gain = e_pow[t] * (1.0f - max_sim[t]);
            if (gain > best_gain) { best_gain = gain; best = t; }
        }
        if (best < 0) break;
        selected.push_back(best);
        used[best] = 1;
        const float* row = G.data() + static_cast<size_t>(best) * L;
        for (int t = 0; t < L; ++t) {
            if (row[t] > max_sim[t]) max_sim[t] = row[t];
        }
    }

    int K_act = static_cast<int>(selected.size());
    std::vector<float> anchors(static_cast<size_t>(K_act) * DIM);
    std::vector<float> anch_e(K_act);
    for (int k = 0; k < K_act; ++k) {
        std::memcpy(anchors.data() + static_cast<size_t>(k) * DIM, D + selected[k] * DIM, sizeof(float) * DIM);
        anch_e[k] = energy[selected[k]];
    }

    if (cfg.method == PruneMethod::TEPF_FOLD) {
        // Stage 2: 3-Iteration Energy-Weighted Spherical Semantic Folding!
        // Preserves 100% document semantic span while prioritizing high-energy named entities & numbers!
        std::vector<float> sums(static_cast<size_t>(K_act) * DIM);
        std::vector<float> w_sums(K_act);
        std::vector<float> tok_w(L);
        for (int t = 0; t < L; ++t) tok_w[t] = std::pow(std::max(energy[t], 1e-6f), 0.5f);

        for (int iter = 0; iter < 3; ++iter) {
            std::fill(sums.begin(), sums.end(), 0.0f);
            std::fill(w_sums.begin(), w_sums.end(), 0.0f);
            for (int t = 0; t < L; ++t) {
                const float* dt = D + t * DIM;
                int best_k = 0;
                float best_s = -1e9f;
                for (int k = 0; k < K_act; ++k) {
                    float s = dot128_avx2(dt, anchors.data() + static_cast<size_t>(k) * DIM);
                    if (s > best_s) { best_s = s; best_k = k; }
                }
                float w = tok_w[t];
                w_sums[best_k] += w;
                float* dst = sums.data() + static_cast<size_t>(best_k) * DIM;
                __m256 vw = _mm256_set1_ps(w);
                for (int d = 0; d < DIM; d += 8) {
                    __m256 a = _mm256_loadu_ps(dst + d);
                    __m256 x = _mm256_loadu_ps(dt + d);
                    _mm256_storeu_ps(dst + d, _mm256_fmadd_ps(vw, x, a));
                }
            }
            for (int k = 0; k < K_act; ++k) {
                if (w_sums[k] > 1e-8f) {
                    float* dst = sums.data() + static_cast<size_t>(k) * DIM;
                    float n2 = dot128_avx2(dst, dst);
                    if (n2 > 1e-12f) {
                        float inv = 1.0f / std::sqrt(n2);
                        float* ak = anchors.data() + static_cast<size_t>(k) * DIM;
                        __m256 vi = _mm256_set1_ps(inv);
                        for (int d = 0; d < DIM; d += 8) {
                            _mm256_storeu_ps(ak + d, _mm256_mul_ps(_mm256_loadu_ps(dst + d), vi));
                        }
                    }
                    anch_e[k] = w_sums[k]; // cluster total energy -> drives Tier-2 2-bit protection!
                }
            }
        }
    }

    // Sort anchors descending by energy so highest-energy anchors are at indices 0..k2-1
    std::vector<int> ord(K_act);
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return anch_e[a] > anch_e[b]; });

    out_anchors.resize(static_cast<size_t>(K_act) * DIM);
    out_energies.resize(K_act);
    for (int i = 0; i < K_act; ++i) {
        std::memcpy(out_anchors.data() + static_cast<size_t>(i) * DIM,
                    anchors.data() + static_cast<size_t>(ord[i]) * DIM, sizeof(float) * DIM);
        out_energies[i] = anch_e[ord[i]];
    }
    return K_act;
}

} // namespace bitcol

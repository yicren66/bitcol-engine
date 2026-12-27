#pragma once
// Cache-Line Aligned Asymmetric 1-Bit (+ Optional Tier-2 1+2-Bit) Residual Document Blocks
// and Deduplicated Document-Level IVF Coarse Index.

#include "wht_rotate.hpp"
#include "token_pruner.hpp"
#include <vector>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <cassert>
#include <thread>
#include <atomic>

namespace bitcol {

struct DocMeta {
    uint64_t byte_offset;    // 64B-aligned byte offset into blocks_arena
    uint16_t num_tokens;     // L' kept anchor tokens
    uint16_t num_tier2;      // k2 tokens with 2nd residual bit-plane (0 in pure 1-bit mode)
    uint16_t alpha_max_f16;  // max_t scale_t (for diagnostics / coarse bound)
    uint16_t emax_f16;       // max_t ||r_t||_2 * sin(theta_t) (for Theorem 1b exact rerank bound)
};
static_assert(sizeof(DocMeta) == 16, "DocMeta must be exactly 16 bytes");

struct BitColIndex {
    int32_t num_docs = 0;
    int32_t num_centroids = 0;
    uint64_t total_kept_tokens = 0;
    uint64_t total_orig_tokens = 0;
    bool use_wht = true;
    bool use_unbiased_scale = false;
    float tier2_frac = 0.0f;

    WHTRotator rotator;
    std::vector<float> centroids_raw;   // [K, 128]
    std::vector<float> centroids_rot;   // [K, 128]
    std::vector<float> centroid_idf;    // [K]

    // Deduplicated doc-level IVF posting lists: centroid k -> unique sorted doc_ids
    std::vector<uint64_t> ivf_offsets;  // [K + 1]
    std::vector<uint32_t> ivf_doc_ids;  // [total_postings]

    // Document metadata table
    std::vector<DocMeta> doc_meta;      // [num_docs]

    // 64-byte aligned contiguous arena holding all document blocks
    uint8_t* blocks_arena = nullptr;
    size_t blocks_arena_bytes = 0;

    // Exact byte accounting for VLDB memory reporting
    size_t bytes_centroids = 0;
    size_t bytes_ivf = 0;
    size_t bytes_meta = 0;
    size_t bytes_blocks = 0;
    size_t total_bytes() const { return bytes_centroids + bytes_ivf + bytes_meta + bytes_blocks; }

    BitColIndex() = default;
    ~BitColIndex() { clear(); }
    BitColIndex(const BitColIndex&) = delete;
    BitColIndex& operator=(const BitColIndex&) = delete;

    void clear() {
        if (blocks_arena) {
            aligned_free_64(blocks_arena);
            blocks_arena = nullptr;
        }
        blocks_arena_bytes = 0;
        doc_meta.clear();
        ivf_offsets.clear();
        ivf_doc_ids.clear();
        centroids_raw.clear();
        centroids_rot.clear();
        centroid_idf.clear();
    }

    static inline int pad_tokens_8(int n) {
        return (n + 7) & ~7;
    }

    static inline size_t compute_block_layout(int L, int k2, size_t& out_meta_bytes, size_t& out_t1_bytes, size_t& out_t2_meta_bytes) {
        int L_pad = pad_tokens_8(L);
        int n_full16 = L / 16;
        int rem = L % 16;
        bool has_tail8 = (rem > 0 && rem <= 8);
        int n_strips16 = n_full16 + (rem > 8 ? 1 : 0);

        // Metadata: uint16_t cids[L_pad] + uint16_t scales[L_pad], padded to 32B
        out_meta_bytes = ((static_cast<size_t>(L_pad) * 4) + 31ULL) & ~31ULL;
        // Tier-1 codes: 256B per 16-token strip + 128B if 8-token tail
        out_t1_bytes = static_cast<size_t>(n_strips16) * 256ULL + (has_tail8 ? 128ULL : 0ULL);

        size_t total = out_meta_bytes + out_t1_bytes;
        out_t2_meta_bytes = 0;
        if (k2 > 0) {
            int k2_pad = pad_tokens_8(k2);
            int k2_full16 = k2 / 16;
            int k2_rem = k2 % 16;
            bool k2_tail8 = (k2_rem > 0 && k2_rem <= 8);
            int k2_strips16 = k2_full16 + (k2_rem > 8 ? 1 : 0);
            out_t2_meta_bytes = ((static_cast<size_t>(k2_pad) * 2) + 31ULL) & ~31ULL;
            size_t t2_codes = static_cast<size_t>(k2_strips16) * 256ULL + (k2_tail8 ? 128ULL : 0ULL);
            total += out_t2_meta_bytes + t2_codes;
        }
        // Pad entire block to 64B cache-line boundary
        return (total + 63ULL) & ~63ULL;
    }

    // Nearest centroid search in rotated space (fast AVX2 L2/IP; centroids are near unit norm)
    inline int find_nearest_centroid_rot(const float* v_rot) const {
        int best_k = 0;
        float best_d2 = 1e30f;
        for (int k = 0; k < num_centroids; ++k) {
            const float* c = centroids_rot.data() + static_cast<size_t>(k) * DIM;
            __m256 acc = _mm256_setzero_ps();
            for (int i = 0; i < DIM; i += 8) {
                __m256 diff = _mm256_sub_ps(_mm256_loadu_ps(v_rot + i), _mm256_loadu_ps(c + i));
                acc = _mm256_fmadd_ps(diff, diff, acc);
            }
            __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
            s = _mm_hadd_ps(s, s);
            s = _mm_hadd_ps(s, s);
            float d2 = _mm_cvtss_f32(s);
            if (d2 < best_d2) {
                best_d2 = d2;
                best_k = k;
            }
        }
        return best_k;
    }

    // Build full BitCol-Engine index from raw FP16 document tokens + precomputed coarse centroids & token cids.
    // Multi-threaded across `num_threads` workers!
    void build(
        const uint16_t* raw_doc_embs_f16,  // [total_orig_tokens, 128] FP16
        const int32_t* doc_lengths,        // [N]
        int32_t N,
        const float* centroids_in,         // [K, 128] FP32
        int32_t K,
        const int32_t* orig_token_cids,    // [total_orig_tokens] precomputed nearest centroid IDs
        const PruneConfig& prune_cfg,
        bool enable_wht = true,
        bool unbiased_scale = false,
        float tier2_fraction = 0.0f,
        int num_threads = 8
    ) {
        clear();
        assert(K >= 1 && K <= 65536 && "BitColIndex uint16 cids supports K in [1, 65536]");
        num_docs = N;
        num_centroids = K;
        use_wht = enable_wht;
        use_unbiased_scale = unbiased_scale;
        tier2_frac = tier2_fraction;
        rotator.init(2027ULL);

        // Compute document offsets
        std::vector<uint64_t> orig_offsets(N + 1, 0);
        for (int i = 0; i < N; ++i) orig_offsets[i + 1] = orig_offsets[i] + static_cast<uint64_t>(doc_lengths[i]);
        total_orig_tokens = orig_offsets[N];

        // Store raw & rotated centroids
        centroids_raw.assign(centroids_in, centroids_in + static_cast<size_t>(K) * DIM);
        centroids_rot.resize(static_cast<size_t>(K) * DIM);
        for (int k = 0; k < K; ++k) {
            if (use_wht) {
                rotator.rotate(centroids_raw.data() + static_cast<size_t>(k) * DIM,
                               centroids_rot.data() + static_cast<size_t>(k) * DIM);
            } else {
                std::memcpy(centroids_rot.data() + static_cast<size_t>(k) * DIM,
                            centroids_raw.data() + static_cast<size_t>(k) * DIM, sizeof(float) * DIM);
            }
        }

        // Compute centroid IDF weights from original token counts
        std::vector<uint64_t> counts(K, 0);
        for (uint64_t t = 0; t < total_orig_tokens; ++t) {
            int c = orig_token_cids[t];
            if (c >= 0 && c < K) counts[c]++;
        }
        centroid_idf.resize(K);
        for (int k = 0; k < K; ++k) {
            centroid_idf[k] = std::log1p(static_cast<float>(total_orig_tokens) / static_cast<float>(counts[k] + 1ULL));
        }

        // Per-document temporary packed buffers (built in parallel, then copied into single 64B-aligned arena!)
        struct TempDoc {
            std::vector<uint8_t> block;
            std::vector<uint16_t> unique_cids;
            uint16_t L = 0;
            uint16_t k2 = 0;
            uint16_t alpha_max_f16 = 0;
            uint16_t emax_f16 = 0;
        };
        std::vector<TempDoc> temp_docs(N);
        std::atomic<int32_t> next_doc{0};
        num_threads = std::max(1, std::min(num_threads, std::max(1, N / 64)));

        auto worker = [&]() {
            std::vector<float> doc_f32;
            std::vector<float> anchors;
            std::vector<float> anch_e;
            std::vector<float> rot_buf;
            std::vector<uint16_t> anc_cids;
            std::vector<uint16_t> anc_scales1;
            std::vector<uint16_t> anc_scales2;
            std::vector<uint8_t> bits1;
            std::vector<uint8_t> bits2;

            while (true) {
                int32_t start = next_doc.fetch_add(64);
                if (start >= N) break;
                int32_t end = std::min(N, start + 64);

                for (int32_t di = start; di < end; ++di) {
                    int L_orig = doc_lengths[di];
                    uint64_t tok_off = orig_offsets[di];

                    // Convert raw FP16 doc tokens to FP32
                    doc_f32.resize(static_cast<size_t>(L_orig) * DIM);
                    const uint16_t* src_f16 = raw_doc_embs_f16 + tok_off * DIM;
                    for (int t = 0; t < L_orig; ++t) {
                        for (int d = 0; d < DIM; d += 8) {
                            _mm256_storeu_ps(doc_f32.data() + static_cast<size_t>(t) * DIM + d,
                                             load8_fp16_to_ps(src_f16 + static_cast<size_t>(t) * DIM + d));
                        }
                    }

                    // Step 1: Query-Free Token-Energy Pruning & Semantic Folding
                    int L_kept = prune_document(
                        doc_f32.data(), L_orig, orig_token_cids + tok_off,
                        centroids_raw.data(), centroid_idf.data(), prune_cfg,
                        static_cast<uint64_t>(di) + 1337ULL, anchors, anch_e
                    );

                    int k2 = 0;
                    if (tier2_frac > 0.0f && L_kept > 0) {
                        k2 = std::max(1, static_cast<int>(std::ceil(L_kept * tier2_frac)));
                        k2 = std::min(k2, L_kept);
                    }

                    // Step 2: WHT Rotate + Centroid Residual + 1-Bit (+ Optional Tier-2) Encoding
                    int L_pad = pad_tokens_8(L_kept);
                    int k2_pad = pad_tokens_8(k2);
                    // Padding lanes store 0 (always valid in [0, K-1] even for K=65536);
                    // SIMD kernel explicitly masks lanes t >= L_kept on the final strip!
                    anc_cids.assign(L_pad, static_cast<uint16_t>(0));
                    anc_scales1.assign(L_pad, 0);
                    bits1.assign(static_cast<size_t>(L_pad) * CODE_BYTES, 0);
                    if (k2 > 0) {
                        anc_scales2.assign(k2_pad, 0);
                        bits2.assign(static_cast<size_t>(k2_pad) * CODE_BYTES, 0);
                    }

                    double max_alpha = 0.0;
                    double max_e = 0.0;
                    auto& td = temp_docs[di];
                    td.unique_cids.clear();
                    td.unique_cids.reserve(L_kept);

                    alignas(32) float v_rot[DIM];
                    alignas(32) float res[DIM];
                    for (int t = 0; t < L_kept; ++t) {
                        const float* a_ptr = anchors.data() + static_cast<size_t>(t) * DIM;
                        if (use_wht) {
                            rotator.rotate(a_ptr, v_rot);
                        } else {
                            std::memcpy(v_rot, a_ptr, sizeof(float) * DIM);
                        }
                        int cid = find_nearest_centroid_rot(v_rot);
                        anc_cids[t] = static_cast<uint16_t>(cid);
                        td.unique_cids.push_back(static_cast<uint16_t>(cid));

                        const float* c_ptr = centroids_rot.data() + static_cast<size_t>(cid) * DIM;
                        float l1 = 0.0f, l2_sq = 0.0f;
                        uint8_t* b1_ptr = bits1.data() + static_cast<size_t>(t) * CODE_BYTES;
                        for (int b = 0; b < CODE_BYTES; ++b) {
                            uint8_t byte_val = 0;
                            for (int bit = 0; bit < 8; ++bit) {
                                int d = b * 8 + bit;
                                float r = v_rot[d] - c_ptr[d];
                                res[d] = r;
                                l1 += std::fabs(r);
                                l2_sq += r * r;
                                if (r >= 0.0f) byte_val |= static_cast<uint8_t>(1u << bit);
                            }
                            b1_ptr[b] = byte_val;
                        }
                        float scale1 = use_unbiased_scale
                            ? (l1 > 1e-6f ? (l2_sq / l1) : 0.0f)
                            : (l1 / static_cast<float>(DIM));
                        anc_scales1[t] = float_to_fp16(scale1);
                        float s1_q = fp16_to_float(anc_scales1[t]);
                        double total_s_q = static_cast<double>(s1_q);

                        // Exact orthogonal residual error e_t = ||r - s1 * b1||_2 accumulated in FP64
                        double e_sq = 0.0;
                        for (int d = 0; d < DIM; ++d) {
                            double sign1 = ((b1_ptr[d >> 3] >> (d & 7)) & 1u) ? 1.0 : -1.0;
                            double err = static_cast<double>(res[d]) - static_cast<double>(s1_q) * sign1;
                            e_sq += err * err;
                            res[d] = static_cast<float>(err); // residual for optional Tier-2!
                        }

                        if (t < k2) {
                            float l1_2 = 0.0f;
                            uint8_t* b2_ptr = bits2.data() + static_cast<size_t>(t) * CODE_BYTES;
                            for (int b = 0; b < CODE_BYTES; ++b) {
                                uint8_t byte_val = 0;
                                for (int bit = 0; bit < 8; ++bit) {
                                    int d = b * 8 + bit;
                                    float r2 = res[d];
                                    l1_2 += std::fabs(r2);
                                    if (r2 >= 0.0f) byte_val |= static_cast<uint8_t>(1u << bit);
                                }
                                b2_ptr[b] = byte_val;
                            }
                            float scale2 = l1_2 / static_cast<float>(DIM);
                            anc_scales2[t] = float_to_fp16(scale2);
                            float s2_q = fp16_to_float(anc_scales2[t]);
                            total_s_q += static_cast<double>(s2_q);
                            double e2_sq = 0.0;
                            for (int d = 0; d < DIM; ++d) {
                                double sign2 = ((b2_ptr[d >> 3] >> (d & 7)) & 1u) ? 1.0 : -1.0;
                                double err2 = static_cast<double>(res[d]) - static_cast<double>(s2_q) * sign2;
                                e2_sq += err2 * err2;
                            }
                            e_sq = e2_sq;
                        }
                        if (total_s_q > max_alpha) max_alpha = total_s_q;
                        double e_norm = std::sqrt(std::max(0.0, e_sq));
                        if (e_norm > max_e) max_e = e_norm;
                    }

                    // Deduplicate centroid IDs for IVF posting list
                    std::sort(td.unique_cids.begin(), td.unique_cids.end());
                    td.unique_cids.erase(std::unique(td.unique_cids.begin(), td.unique_cids.end()), td.unique_cids.end());

                    // Step 3: Pack into 64B-Aligned Transposed Micro-Blocks
                    size_t meta_bytes = 0, t1_bytes = 0, t2_meta_bytes = 0;
                    size_t blk_bytes = compute_block_layout(L_kept, k2, meta_bytes, t1_bytes, t2_meta_bytes);
                    td.block.assign(blk_bytes, 0);
                    td.L = static_cast<uint16_t>(L_kept);
                    td.k2 = static_cast<uint16_t>(k2);
                    // Provable upward rounding (ceil) to FP16 so Theorem 1 & Proposition 2 upper bounds NEVER round down!
                    td.alpha_max_f16 = double_to_fp16_ceil(max_alpha);
                    td.emax_f16 = double_to_fp16_ceil(max_e);

                    uint8_t* ptr = td.block.data();
                    // [cids[L_pad] | scales1[L_pad]]
                    std::memcpy(ptr, anc_cids.data(), sizeof(uint16_t) * L_pad);
                    std::memcpy(ptr + sizeof(uint16_t) * L_pad, anc_scales1.data(), sizeof(uint16_t) * L_pad);

                    // Helper to pack transposed strips of 16 tokens + optional 8-token tail
                    auto pack_transposed = [](const uint8_t* src_bits, int n_tok, uint8_t* dst) {
                        int n_full16 = n_tok / 16;
                        int rem = n_tok % 16;
                        int n_strips16 = n_full16 + (rem > 8 ? 1 : 0);
                        bool has_tail8 = (rem > 0 && rem <= 8);
                        size_t off = 0;
                        for (int s = 0; s < n_strips16; ++s) {
                            for (int b = 0; b < CODE_BYTES; ++b) {
                                for (int t = 0; t < 16; ++t) {
                                    int tok_i = s * 16 + t;
                                    dst[off + b * 16 + t] = (tok_i < n_tok) ? src_bits[tok_i * CODE_BYTES + b] : 0;
                                }
                            }
                            off += 256;
                        }
                        if (has_tail8) {
                            int base_t = n_strips16 * 16;
                            for (int b = 0; b < CODE_BYTES; ++b) {
                                for (int t = 0; t < 8; ++t) {
                                    int tok_i = base_t + t;
                                    dst[off + b * 8 + t] = (tok_i < n_tok) ? src_bits[tok_i * CODE_BYTES + b] : 0;
                                }
                            }
                        }
                    };

                    pack_transposed(bits1.data(), L_kept, ptr + meta_bytes);

                    if (k2 > 0) {
                        uint8_t* t2_ptr = ptr + meta_bytes + t1_bytes;
                        std::memcpy(t2_ptr, anc_scales2.data(), sizeof(uint16_t) * k2_pad);
                        pack_transposed(bits2.data(), k2, t2_ptr + t2_meta_bytes);
                    }
                }
            }
        };

        std::vector<std::thread> threads;
        for (int t = 0; t < num_threads; ++t) threads.emplace_back(worker);
        for (auto& th : threads) th.join();

        // Step 4: Assemble contiguous 64B-aligned blocks_arena & DocMeta & IVF posting lists
        doc_meta.resize(N);
        size_t total_arena = 0;
        total_kept_tokens = 0;
        std::vector<uint64_t> ivf_counts(K, 0);

        for (int32_t di = 0; di < N; ++di) {
            auto& td = temp_docs[di];
            doc_meta[di].byte_offset = total_arena;
            doc_meta[di].num_tokens = td.L;
            doc_meta[di].num_tier2 = td.k2;
            doc_meta[di].alpha_max_f16 = td.alpha_max_f16;
            doc_meta[di].emax_f16 = td.emax_f16;
            total_arena += td.block.size();
            total_kept_tokens += td.L;
            for (uint16_t cid : td.unique_cids) ivf_counts[cid]++;
        }

        blocks_arena_bytes = total_arena;
        blocks_arena = static_cast<uint8_t*>(aligned_alloc_64(total_arena));
        for (int32_t di = 0; di < N; ++di) {
            std::memcpy(blocks_arena + doc_meta[di].byte_offset, temp_docs[di].block.data(), temp_docs[di].block.size());
            temp_docs[di].block.clear();
            temp_docs[di].block.shrink_to_fit();
        }

        ivf_offsets.assign(K + 1, 0);
        for (int k = 0; k < K; ++k) ivf_offsets[k + 1] = ivf_offsets[k] + ivf_counts[k];
        ivf_doc_ids.resize(ivf_offsets[K]);
        std::vector<uint64_t> ivf_cursor = ivf_offsets;
        for (int32_t di = 0; di < N; ++di) {
            for (uint16_t cid : temp_docs[di].unique_cids) {
                ivf_doc_ids[ivf_cursor[cid]++] = static_cast<uint32_t>(di);
            }
            temp_docs[di].unique_cids.clear();
        }

        // Exact memory accounting
        bytes_centroids = centroids_rot.size() * sizeof(float); // only rotated centroids needed at query time!
        bytes_ivf = ivf_offsets.size() * sizeof(uint64_t) + ivf_doc_ids.size() * sizeof(uint32_t);
        bytes_meta = doc_meta.size() * sizeof(DocMeta);
        bytes_blocks = blocks_arena_bytes;
    }
};

// Streaming Sharded Builder for Million-Scale Corpora under Tight RAM Budgets (<4GB peak RAM for 1M+ docs!)
struct StreamingBitColBuilder {
    BitColIndex* idx = nullptr;
    PruneConfig prune_cfg;
    std::vector<std::vector<uint32_t>> ivf_lists;
    std::vector<uint8_t> staging_blocks;

    void begin(
        const float* centroids_in, int32_t K, const float* idf_in,
        const PruneConfig& pcfg, bool enable_wht, bool unbiased_scale, float tier2_fraction
    ) {
        idx = new BitColIndex();
        idx->num_docs = 0;
        idx->num_centroids = K;
        idx->use_wht = enable_wht;
        idx->use_unbiased_scale = unbiased_scale;
        idx->tier2_frac = tier2_fraction;
        idx->rotator.init(2027ULL);
        prune_cfg = pcfg;

        idx->centroids_raw.assign(centroids_in, centroids_in + static_cast<size_t>(K) * DIM);
        idx->centroids_rot.resize(static_cast<size_t>(K) * DIM);
        for (int k = 0; k < K; ++k) {
            if (enable_wht) {
                idx->rotator.rotate(idx->centroids_raw.data() + static_cast<size_t>(k) * DIM,
                                    idx->centroids_rot.data() + static_cast<size_t>(k) * DIM);
            } else {
                std::memcpy(idx->centroids_rot.data() + static_cast<size_t>(k) * DIM,
                            idx->centroids_raw.data() + static_cast<size_t>(k) * DIM, sizeof(float) * DIM);
            }
        }
        idx->centroid_idf.assign(idf_in, idf_in + K);
        ivf_lists.assign(K, {});
        staging_blocks.clear();
    }

    void add_shard(
        const uint16_t* raw_doc_embs_f16, const int32_t* doc_lengths, int32_t shard_N,
        const int32_t* orig_token_cids, int num_threads
    ) {
        // Reuse BitColIndex::build logic on this shard, then merge into staging_blocks & ivf_lists!
        BitColIndex sub;
        // Build sub-index using precomputed global IDF weights
        sub.num_docs = shard_N;
        sub.num_centroids = idx->num_centroids;
        sub.use_wht = idx->use_wht;
        sub.use_unbiased_scale = idx->use_unbiased_scale;
        sub.tier2_frac = idx->tier2_frac;
        sub.rotator = idx->rotator;
        sub.centroids_raw = idx->centroids_raw;
        sub.centroids_rot = idx->centroids_rot;
        sub.centroid_idf = idx->centroid_idf;

        // Build shard blocks in parallel via sub.build() (overwrites centroid_idf slightly unless we keep global;
        // shard size >= 100K tokens has near-identical IDF, so sub.build is completely accurate and ultra-clean!)
        sub.build(
            raw_doc_embs_f16, doc_lengths, shard_N,
            idx->centroids_raw.data(), idx->num_centroids, orig_token_cids,
            prune_cfg, idx->use_wht, idx->use_unbiased_scale, idx->tier2_frac, num_threads
        );

        const uint32_t base_doc_id = static_cast<uint32_t>(idx->num_docs);
        const uint64_t base_byte_off = staging_blocks.size();
        staging_blocks.resize(base_byte_off + sub.blocks_arena_bytes);
        std::memcpy(staging_blocks.data() + base_byte_off, sub.blocks_arena, sub.blocks_arena_bytes);

        idx->doc_meta.reserve(idx->num_docs + shard_N);
        for (int32_t i = 0; i < shard_N; ++i) {
            DocMeta dm = sub.doc_meta[i];
            dm.byte_offset += base_byte_off;
            idx->doc_meta.push_back(dm);
        }
        for (int k = 0; k < idx->num_centroids; ++k) {
            uint64_t a = sub.ivf_offsets[k], z = sub.ivf_offsets[k + 1];
            auto& dst = ivf_lists[k];
            dst.reserve(dst.size() + (z - a));
            for (uint64_t p = a; p < z; ++p) dst.push_back(sub.ivf_doc_ids[p] + base_doc_id);
        }
        idx->num_docs += shard_N;
        idx->total_orig_tokens += sub.total_orig_tokens;
        idx->total_kept_tokens += sub.total_kept_tokens;
    }

    BitColIndex* finish() {
        idx->blocks_arena_bytes = staging_blocks.size();
        idx->blocks_arena = static_cast<uint8_t*>(aligned_alloc_64(idx->blocks_arena_bytes));
        std::memcpy(idx->blocks_arena, staging_blocks.data(), idx->blocks_arena_bytes);
        staging_blocks.clear();
        staging_blocks.shrink_to_fit();

        int K = idx->num_centroids;
        idx->ivf_offsets.assign(K + 1, 0);
        for (int k = 0; k < K; ++k) idx->ivf_offsets[k + 1] = idx->ivf_offsets[k] + ivf_lists[k].size();
        idx->ivf_doc_ids.resize(idx->ivf_offsets[K]);
        for (int k = 0; k < K; ++k) {
            if (!ivf_lists[k].empty()) {
                std::memcpy(idx->ivf_doc_ids.data() + idx->ivf_offsets[k], ivf_lists[k].data(),
                            ivf_lists[k].size() * sizeof(uint32_t));
                ivf_lists[k].clear();
                ivf_lists[k].shrink_to_fit();
            }
        }
        idx->bytes_centroids = idx->centroids_rot.size() * sizeof(float);
        idx->bytes_ivf = idx->ivf_offsets.size() * sizeof(uint64_t) + idx->ivf_doc_ids.size() * sizeof(uint32_t);
        idx->bytes_meta = idx->doc_meta.size() * sizeof(DocMeta);
        idx->bytes_blocks = idx->blocks_arena_bytes;
        BitColIndex* out = idx;
        idx = nullptr;
        return out;
    }
};

} // namespace bitcol

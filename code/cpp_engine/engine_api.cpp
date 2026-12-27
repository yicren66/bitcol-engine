// Clean C ABI for BitCol-Engine & all C++20 AVX2 Baselines (compiled to bitcol_engine.dll / .so)

#include "wht_rotate.hpp"
#include "token_pruner.hpp"
#include "residual_1bit_pack.hpp"
#include "simd_maxsim.hpp"
#include "safe_early_stop.hpp"
#include "baselines_cpp.hpp"

#include <chrono>
#include <cstring>
#include <vector>

#ifdef _WIN32
#define BITCOL_API extern "C" __declspec(dllexport)
#else
#define BITCOL_API extern "C" __attribute__((visibility("default")))
#endif

using namespace bitcol;

// C-compatible summary struct returned from build & search calls
struct CIndexMemoryInfo {
    uint64_t total_bytes;
    uint64_t bytes_centroids;
    uint64_t bytes_ivf;
    uint64_t bytes_meta;
    uint64_t bytes_blocks;
    uint64_t total_orig_tokens;
    uint64_t total_kept_tokens;
    double build_time_sec;
};

struct CQueryStats {
    double latency_us;
    uint64_t rdtsc_cycles;
    uint64_t stage1_candidates;
    uint64_t docs_scored;
    uint64_t docs_skipped_l1;
    uint64_t qtoks_evaluated;
    uint64_t qtoks_skipped_l2;
    uint64_t bytes_touched;
};

static_assert(sizeof(CQueryStats) == sizeof(QueryStats), "QueryStats ABI layout mismatch");

// =========================================================================
// BitCol-Engine API
// =========================================================================

BITCOL_API void* bitcol_create_and_build(
    const uint16_t* raw_doc_embs_f16,
    const int32_t* doc_lengths,
    int32_t num_docs,
    const float* centroids,
    int32_t num_centroids,
    const int32_t* orig_token_cids,
    float keep_ratio,
    int32_t prune_method,
    int32_t enable_wht,
    int32_t unbiased_scale,
    float tier2_fraction,
    int32_t num_threads,
    CIndexMemoryInfo* mem_out
) {
    auto t0 = std::chrono::steady_clock::now();
    auto* idx = new BitColIndex();
    PruneConfig pcfg;
    pcfg.keep_ratio = keep_ratio;
    pcfg.method = static_cast<PruneMethod>(prune_method);
    idx->build(
        raw_doc_embs_f16, doc_lengths, num_docs,
        centroids, num_centroids, orig_token_cids,
        pcfg, enable_wht != 0, unbiased_scale != 0, tier2_fraction, num_threads
    );
    auto t1 = std::chrono::steady_clock::now();
    if (mem_out) {
        mem_out->total_bytes = idx->total_bytes();
        mem_out->bytes_centroids = idx->bytes_centroids;
        mem_out->bytes_ivf = idx->bytes_ivf;
        mem_out->bytes_meta = idx->bytes_meta;
        mem_out->bytes_blocks = idx->bytes_blocks;
        mem_out->total_orig_tokens = idx->total_orig_tokens;
        mem_out->total_kept_tokens = idx->total_kept_tokens;
        mem_out->build_time_sec = std::chrono::duration<double>(t1 - t0).count();
    }
    return idx;
}

BITCOL_API void bitcol_destroy(void* handle) {
    delete static_cast<BitColIndex*>(handle);
}

BITCOL_API void* bitcol_stream_begin(
    const float* centroids, int32_t K, const float* idf_weights,
    float keep_ratio, int32_t prune_method, int32_t enable_wht,
    int32_t unbiased_scale, float tier2_fraction
) {
    auto* b = new StreamingBitColBuilder();
    PruneConfig pcfg;
    pcfg.keep_ratio = keep_ratio;
    pcfg.method = static_cast<PruneMethod>(prune_method);
    b->begin(centroids, K, idf_weights, pcfg, enable_wht != 0, unbiased_scale != 0, tier2_fraction);
    return b;
}

BITCOL_API void bitcol_stream_add_shard(
    void* builder_handle, const uint16_t* raw_f16, const int32_t* doc_lengths,
    int32_t shard_N, const int32_t* orig_token_cids, int32_t num_threads
) {
    static_cast<StreamingBitColBuilder*>(builder_handle)->add_shard(
        raw_f16, doc_lengths, shard_N, orig_token_cids, num_threads
    );
}

BITCOL_API void* bitcol_stream_finish(void* builder_handle, CIndexMemoryInfo* mem_out) {
    auto* b = static_cast<StreamingBitColBuilder*>(builder_handle);
    BitColIndex* idx = b->finish();
    delete b;
    if (mem_out) {
        mem_out->total_bytes = idx->total_bytes();
        mem_out->bytes_centroids = idx->bytes_centroids;
        mem_out->bytes_ivf = idx->bytes_ivf;
        mem_out->bytes_meta = idx->bytes_meta;
        mem_out->bytes_blocks = idx->bytes_blocks;
        mem_out->total_orig_tokens = idx->total_orig_tokens;
        mem_out->total_kept_tokens = idx->total_kept_tokens;
        mem_out->build_time_sec = 0.0;
    }
    return idx;
}

BITCOL_API double bitcol_search(
    void* handle,
    const float* queries,
    const int32_t* q_lengths,
    int32_t num_queries,
    int32_t q_stride,
    int32_t topk,
    int32_t nprobe,
    int32_t ncandidates,
    int32_t enable_early_stop,
    int32_t enable_prefetch,
    int32_t num_threads,
    int32_t* out_doc_ids,
    float* out_scores,
    CQueryStats* out_stats
) {
    const auto* idx = static_cast<const BitColIndex*>(handle);
    SearchParams sp;
    sp.topk = topk;
    sp.nprobe = nprobe;
    sp.ncandidates = ncandidates;
    sp.enable_early_stop = (enable_early_stop != 0);
    sp.enable_prefetch = (enable_prefetch != 0);
    sp.num_threads = num_threads;
    return search_batch(
        *idx, queries, q_lengths, num_queries, q_stride, sp,
        out_doc_ids, out_scores, reinterpret_cast<QueryStats*>(out_stats)
    );
}

// Compute per-token TEPF energies for a single document (for ViDoRe visual PDF heatmap!)
BITCOL_API void bitcol_compute_doc_token_energies(
    const float* doc_embs_f32,
    int32_t L,
    const int32_t* doc_cids,
    const float* centroids,
    const float* idf_weights,
    float* out_energies
) {
    PruneConfig cfg;
    cfg.keep_ratio = 1.0f;
    cfg.method = PruneMethod::TEPF_FOLD;
    std::vector<float> anc, ae;
    prune_document(doc_embs_f32, L, doc_cids, centroids, idf_weights, cfg, 42ULL, anc, ae, out_energies);
}

// =========================================================================
// ExactFP16 Baseline API
// =========================================================================
BITCOL_API void* exact_create_and_build(
    const uint16_t* raw_f16, const int32_t* doc_lengths, int32_t N, CIndexMemoryInfo* mem_out
) {
    auto t0 = std::chrono::steady_clock::now();
    auto* idx = new ExactFP16Index();
    idx->build(raw_f16, doc_lengths, N);
    auto t1 = std::chrono::steady_clock::now();
    if (mem_out) {
        std::memset(mem_out, 0, sizeof(CIndexMemoryInfo));
        mem_out->total_bytes = idx->total_bytes();
        mem_out->total_orig_tokens = idx->total_tokens;
        mem_out->total_kept_tokens = idx->total_tokens;
        mem_out->build_time_sec = std::chrono::duration<double>(t1 - t0).count();
    }
    return idx;
}

BITCOL_API void exact_destroy(void* h) { delete static_cast<ExactFP16Index*>(h); }

BITCOL_API double exact_search(
    void* h, const float* queries, const int32_t* q_lengths, int32_t nq, int32_t q_stride,
    int32_t topk, int32_t num_threads, int32_t* out_ids, float* out_scores, CQueryStats* out_stats
) {
    return static_cast<const ExactFP16Index*>(h)->search_batch(
        queries, q_lengths, nq, q_stride, topk, num_threads,
        out_ids, out_scores, reinterpret_cast<QueryStats*>(out_stats)
    );
}

// =========================================================================
// PLAID Baseline API
// =========================================================================
BITCOL_API void* plaid_create_and_build(
    const uint16_t* raw_f16, const int32_t* doc_lengths, int32_t N,
    const float* centroids, int32_t K, const int32_t* token_cids, CIndexMemoryInfo* mem_out
) {
    auto t0 = std::chrono::steady_clock::now();
    auto* idx = new PLAIDIndex();
    idx->build(raw_f16, doc_lengths, N, centroids, K, token_cids);
    auto t1 = std::chrono::steady_clock::now();
    if (mem_out) {
        std::memset(mem_out, 0, sizeof(CIndexMemoryInfo));
        mem_out->total_bytes = idx->total_bytes();
        mem_out->total_orig_tokens = idx->total_tokens;
        mem_out->total_kept_tokens = idx->total_tokens;
        mem_out->build_time_sec = std::chrono::duration<double>(t1 - t0).count();
    }
    return idx;
}

BITCOL_API void plaid_destroy(void* h) { delete static_cast<PLAIDIndex*>(h); }

BITCOL_API double plaid_search(
    void* h, const float* queries, const int32_t* q_lengths, int32_t nq, int32_t q_stride,
    int32_t topk, int32_t nprobe, int32_t ncandidates, int32_t num_threads,
    int32_t* out_ids, float* out_scores, CQueryStats* out_stats,
    double* out_stage1_us, double* out_stage2_us, double* out_stage3_us
) {
    PLAIDProfile prof;
    double sec = static_cast<const PLAIDIndex*>(h)->search_batch(
        queries, q_lengths, nq, q_stride, topk, nprobe, ncandidates, num_threads,
        out_ids, out_scores, reinterpret_cast<QueryStats*>(out_stats),
        (out_stage1_us != nullptr) ? &prof : nullptr
    );
    if (out_stage1_us) *out_stage1_us = prof.stage1_centroid_us;
    if (out_stage2_us) *out_stage2_us = prof.stage2_gather_decomp_us;
    if (out_stage3_us) *out_stage3_us = prof.stage3_maxsim_us;
    return sec;
}

// =========================================================================
// MV-IVF Baseline API
// =========================================================================
BITCOL_API void* mvivf_create_and_build(
    const uint16_t* raw_f16, const int32_t* doc_lengths, int32_t N,
    const float* centroids, int32_t K, const int32_t* token_cids,
    int32_t sq8_mode, CIndexMemoryInfo* mem_out
) {
    auto t0 = std::chrono::steady_clock::now();
    auto* idx = new MVIVFIndex();
    idx->build(raw_f16, doc_lengths, N, centroids, K, token_cids, sq8_mode != 0);
    auto t1 = std::chrono::steady_clock::now();
    if (mem_out) {
        std::memset(mem_out, 0, sizeof(CIndexMemoryInfo));
        mem_out->total_bytes = idx->total_bytes();
        mem_out->total_orig_tokens = idx->total_tokens;
        mem_out->total_kept_tokens = idx->total_tokens;
        mem_out->build_time_sec = std::chrono::duration<double>(t1 - t0).count();
    }
    return idx;
}

BITCOL_API void mvivf_destroy(void* h) { delete static_cast<MVIVFIndex*>(h); }

BITCOL_API double mvivf_search(
    void* h, const float* queries, const int32_t* q_lengths, int32_t nq, int32_t q_stride,
    int32_t topk, int32_t nprobe, int32_t num_threads,
    int32_t* out_ids, float* out_scores, CQueryStats* out_stats
) {
    return static_cast<const MVIVFIndex*>(h)->search_batch(
        queries, q_lengths, nq, q_stride, topk, nprobe, num_threads,
        out_ids, out_scores, reinterpret_cast<QueryStats*>(out_stats)
    );
}

// =========================================================================
// Scattered-1Bit Layout Ablation API
// =========================================================================
BITCOL_API void* scattered1bit_create_from_bitcol(void* bitcol_handle, CIndexMemoryInfo* mem_out) {
    auto t0 = std::chrono::steady_clock::now();
    auto* idx = new Scattered1BitIndex();
    idx->build_from_bitcol(*static_cast<const BitColIndex*>(bitcol_handle));
    auto t1 = std::chrono::steady_clock::now();
    if (mem_out) {
        std::memset(mem_out, 0, sizeof(CIndexMemoryInfo));
        mem_out->total_bytes = idx->total_bytes();
        mem_out->total_kept_tokens = idx->total_kept_tokens;
        mem_out->build_time_sec = std::chrono::duration<double>(t1 - t0).count();
    }
    return idx;
}

BITCOL_API void scattered1bit_destroy(void* h) { delete static_cast<Scattered1BitIndex*>(h); }

BITCOL_API double scattered1bit_search(
    void* h, const float* queries, const int32_t* q_lengths, int32_t nq, int32_t q_stride,
    int32_t topk, int32_t nprobe, int32_t ncandidates, int32_t num_threads,
    int32_t* out_ids, float* out_scores, CQueryStats* out_stats
) {
    return static_cast<const Scattered1BitIndex*>(h)->search_batch(
        queries, q_lengths, nq, q_stride, topk, nprobe, ncandidates, num_threads,
        out_ids, out_scores, reinterpret_cast<QueryStats*>(out_stats)
    );
}

// =========================================================================
// Naive 1-Bit BQ Baseline API
// =========================================================================
BITCOL_API void* naive1bit_create_and_build(
    const uint16_t* raw_f16, const int32_t* doc_lengths, int32_t N, CIndexMemoryInfo* mem_out
) {
    auto t0 = std::chrono::steady_clock::now();
    auto* idx = new Naive1BitBQIndex();
    idx->build(raw_f16, doc_lengths, N);
    auto t1 = std::chrono::steady_clock::now();
    if (mem_out) {
        std::memset(mem_out, 0, sizeof(CIndexMemoryInfo));
        mem_out->total_bytes = idx->total_bytes();
        mem_out->total_orig_tokens = idx->total_tokens;
        mem_out->total_kept_tokens = idx->total_tokens;
        mem_out->build_time_sec = std::chrono::duration<double>(t1 - t0).count();
    }
    return idx;
}

BITCOL_API void naive1bit_destroy(void* h) { delete static_cast<Naive1BitBQIndex*>(h); }

BITCOL_API double naive1bit_search(
    void* h, const float* queries, const int32_t* q_lengths, int32_t nq, int32_t q_stride,
    int32_t topk, int32_t num_threads, int32_t* out_ids, float* out_scores, CQueryStats* out_stats
) {
    return static_cast<const Naive1BitBQIndex*>(h)->search_batch(
        queries, q_lengths, nq, q_stride, topk, num_threads,
        out_ids, out_scores, reinterpret_cast<QueryStats*>(out_stats)
    );
}

// =========================================================================
// Kernel Micro-Benchmark: AVX2 PSHUFB 4-bit LUT vs Bit-Serial POPCNT vs AVX2 FP16 FMA
// =========================================================================
BITCOL_API void microbench_kernels(
    int32_t num_iters,
    double* out_ns_per_tok_fp16,
    double* out_ns_per_tok_popcnt,
    double* out_ns_per_tok_pshufb
) {
    constexpr int NT = 1024; // 64 strips of 16 tokens
    std::vector<uint16_t> f16_toks(NT * DIM, float_to_fp16(0.05f));
    std::vector<uint64_t> bit_toks(NT * 2, 0xA5A55A5AA5A55A5AULL);
    std::vector<uint8_t> strips((NT / 16) * 256, 0x5A);
    alignas(32) float q[DIM];
    for (int i = 0; i < DIM; ++i) q[i] = ((i % 2) ? 0.088f : -0.088f);

    QueryTokenLUT qlut;
    build_query_token_lut(q, qlut);
    QueryTokenBitSerial4 qbs;
    build_query_token_bitserial4(q, qbs);

    volatile float sink = 0.0f;
    // 1. FP16 FMA
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < num_iters; ++it) {
        float acc = 0.0f;
        for (int t = 0; t < NT; ++t) acc += dot128_fp16_f32_avx2(f16_toks.data() + t * DIM, q);
        sink += acc;
    }
    auto t1 = std::chrono::steady_clock::now();
    *out_ns_per_tok_fp16 = std::chrono::duration<double, std::nano>(t1 - t0).count() / (static_cast<double>(num_iters) * NT);

    // 2. Bit-Serial 4-bit POPCNT
    t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < num_iters; ++it) {
        float acc = 0.0f;
        for (int t = 0; t < NT; ++t) acc += dot128_bitserial4_popcnt(bit_toks.data() + t * 2, qbs);
        sink += acc;
    }
    t1 = std::chrono::steady_clock::now();
    *out_ns_per_tok_popcnt = std::chrono::duration<double, std::nano>(t1 - t0).count() / (static_cast<double>(num_iters) * NT);

    // 3. AVX2 PSHUFB 4-bit Nibble LUT (16 tokens/strip!)
    t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < num_iters; ++it) {
        __m256i acc = _mm256_setzero_si256();
        for (int s = 0; s < NT / 16; ++s) {
            acc = _mm256_add_epi16(acc, eval_strip16_raw_avx2(strips.data() + s * 256, qlut));
        }
        sink += static_cast<float>(_mm256_extract_epi16(acc, 0));
    }
    t1 = std::chrono::steady_clock::now();
    *out_ns_per_tok_pshufb = std::chrono::duration<double, std::nano>(t1 - t0).count() / (static_cast<double>(num_iters) * NT);
}

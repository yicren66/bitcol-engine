"""Main VLDB Benchmark Suite + 4 Core Ablations + Exact Theorem 1 Verification.

Evaluates BitCol-Engine against 7 authentic baselines on identical CPU hardware:
  1. Exact FP16 ColBERTv2 (C++20 AVX2-FMA Oracle)
  2. PLAID (C++20 AVX2 faithful CIKM'22 2-bit residual + scattered decompression + stage profiler)
  3. MV-IVF SQ8 (C++20 AVX2 VLDB'25/26 token-cluster inverted file)
  4. MV-IVF FP16 (C++20 AVX2 uncompressed FP16 token-cluster inverted file)
  5. MUVERA (NeurIPS'24 Fixed-Dimensional Encoding + FAISS-HNSW)
  6. Single-Vector HNSW (BAAI/bge-base-en-v1.5 + FAISS-HNSW)
  7. Naive 1-Bit BQ (C++20 POPCNT direct sign quantization, no residual/WHT/pruning)
  8. BitCol-Engine Pure 1-Bit (Ours: TEPF-Fold + WHT 1-Bit 64B-Aligned Transposed Blocks + Theorem 1)
  9. BitCol-Engine Hybrid 1+2-Bit (Ours: Top-15% energy anchors get 2nd residual plane, avg 1.15 bit/dim)

Also executes all 4 VLDB Section 6 ablations:
  - Ablation 1: Token pruning strategy x keep ratio sweep (Random, IDF, K-Means, Energy-Drop, TEPF-Select, TEPF-Fold)
  - Ablation 2: Quantization component breakdown (Naive 1-bit -> Res 1-bit -> WHT 1-bit MMSE/Unbiased -> Hybrid 1+2-bit)
  - Ablation 3: Physical memory layout (Scattered-1Bit vs Doc-Contiguous no-prefetch vs 64B-Aligned + Prefetch)
  - Ablation 4: Theorem 1 Safe Upper-Bound Early Termination across topk in {10, 20, 50, 100} + 0.00% mismatch proof
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np

from bitcol_wrapper import (
    BitColEngine,
    CppBaseline,
    MUVERABaseline,
    SingleVectorHNSWBaseline,
    run_kernel_microbench,
)
from gpu_kmeans import get_or_train_centroids_fast as get_or_train_centroids
from metrics import evaluate_rankings

ROOT = Path(__file__).resolve().parent.parent
EMB_DIR = ROOT / "data" / "embeddings"
RES_DIR = ROOT / "data" / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def timed_runs(search_fn, warmup_queries: int = 100, n_runs: int = 3):
    """Run warm-up followed by n_runs full passes; return rankings + median-QPS run stats."""
    # Warm-up pass
    search_fn(warmup=True)
    runs = []
    last_ids, last_sc = None, None
    for _ in range(n_runs):
        ids, sc, st = search_fn(warmup=False)
        runs.append(st)
        last_ids, last_sc = ids, sc
    # Pick run with median QPS
    runs_sorted = sorted(runs, key=lambda r: r["qps"])
    med = runs_sorted[len(runs_sorted) // 2]
    return last_ids, last_sc, med


def benchmark_dataset(
    ds_name: str,
    K: int,
    nprobe: int,
    ncandidates: int,
    keep_ratio: float = 0.30,
    run_exact: bool = True,
    run_mvivf_fp16: bool = True,
    run_naive: bool = True,
    num_threads: int = 1,
    topk_eval: int = 100,
) -> Dict:
    ds_dir = EMB_DIR / ds_name
    meta = json.loads((ds_dir / "meta.json").read_text(encoding="utf-8"))
    doc_embs = np.load(ds_dir / "doc_embs.npy")
    doc_lens = np.load(ds_dir / "doc_lengths.npy")
    q_embs = np.load(ds_dir / "query_embs.npy").astype(np.float32)
    q_lens = np.load(ds_dir / "query_lengths.npy") if (ds_dir / "query_lengths.npy").exists() else None
    qrels = meta["qrels"]

    K_eff = min(K, max(64, int(len(doc_embs) // 32)))
    print(f"\n================ BENCHMARK: {ds_name} (N={meta['num_docs']:,}, Toks={meta['total_tokens']:,}, K={K_eff}) ================", flush=True)
    centroids, cids = get_or_train_centroids(ds_dir, doc_embs, K_eff)

    # Warm-up query slice (up to 64 queries for warm-up to keep total runtime crisp)
    w_n = min(64, len(q_embs))
    q_warm = q_embs[:w_n]
    ql_warm = q_lens[:w_n] if q_lens is not None else None

    results: Dict[str, dict] = {
        "meta": {
            "dataset": ds_name,
            "num_docs": meta["num_docs"],
            "num_queries": meta["num_queries"],
            "total_tokens": meta["total_tokens"],
            "avg_doc_tokens": meta["avg_doc_tokens"],
            "K": K_eff,
            "nprobe": nprobe,
            "ncandidates": ncandidates,
            "keep_ratio": keep_ratio,
            "num_threads": num_threads,
            "exact_fp16_mb": float(meta["total_tokens"] * 128 * 2 / (1024 ** 2)),
        },
        "methods": {},
    }

    def record(name: str, mem_mb: float, build_sec: float, ids: np.ndarray, st: dict):
        acc = evaluate_rankings(ids, qrels, ks=(10, 100))
        exact_mb = results["meta"]["exact_fp16_mb"]
        entry = {
            **acc,
            "ram_mb": round(mem_mb, 3),
            "compression_vs_fp16": round(exact_mb / max(mem_mb, 1e-6), 2),
            "build_time_sec": round(build_sec, 3),
            **{k: round(v, 4) if isinstance(v, float) else v for k, v in st.items()},
        }
        results["methods"][name] = entry
        print(
            f"  [{name:26s}] NDCG@10={acc['NDCG@10']:.4f} MRR@10={acc['MRR@10']:.4f} R@100={acc['Recall@100']:.4f} | "
            f"RAM={mem_mb:7.2f}MB ({entry['compression_vs_fp16']:5.1f}x) | "
            f"QPS={st['qps']:7.1f} P50={st['p50_ms']:6.2f}ms P99={st['p99_ms']:6.2f}ms",
            flush=True,
        )

    # 1. Exact FP16 Oracle (for large corpora >15K docs, keep RAM lean by building/running Exact before anything else & freeing immediately!)
    if run_exact:
        ex = CppBaseline("exact")
        em = ex.build(doc_embs, doc_lens)
        if meta["num_docs"] <= 15_000:
            ids, _, st = timed_runs(
                lambda warmup: ex.search(q_warm if warmup else q_embs, ql_warm if warmup else q_lens, topk=topk_eval, num_threads=num_threads),
                n_runs=1 if meta["num_docs"] > 6000 else 2,
            )
        else:
            # Measure single-thread latency on 16 queries, compute exact accuracy across all queries with 8 threads
            _, _, st1 = ex.search(q_embs[:16], q_lens[:16] if q_lens is not None else None, topk=topk_eval, num_threads=1)
            ids, _, _ = ex.search(q_embs, q_lens, topk=topk_eval, num_threads=8)
            st = st1
        record("Exact_FP16_Oracle", em["total_mb"], em["build_time_sec"], ids, st)
        ex.close()
        gc.collect()

    # 2. PLAID (CIKM'22 2-bit residual + scattered decompression + stage profiler)
    pl = CppBaseline("plaid")
    pm = pl.build(doc_embs, doc_lens, centroids, cids)
    ids, _, st = timed_runs(
        lambda warmup: pl.search(
            q_warm if warmup else q_embs, ql_warm if warmup else q_lens,
            topk=topk_eval, nprobe=nprobe, ncandidates=ncandidates, num_threads=num_threads,
            profile_plaid=(not warmup),
        ),
        n_runs=3,
    )
    record("PLAID_2bit", pm["total_mb"], pm["build_time_sec"], ids, st)
    pl.close()

    # 3. MV-IVF (SQ8)
    mv8 = CppBaseline("mvivf_sq8")
    m8m = mv8.build(doc_embs, doc_lens, centroids, cids)
    ids, _, st = timed_runs(
        lambda warmup: mv8.search(
            q_warm if warmup else q_embs, ql_warm if warmup else q_lens,
            topk=topk_eval, nprobe=nprobe, num_threads=num_threads,
        ),
        n_runs=3,
    )
    record("MV_IVF_SQ8", m8m["total_mb"], m8m["build_time_sec"], ids, st)
    mv8.close()

    # 4. MV-IVF (FP16)
    if run_mvivf_fp16 and results["meta"]["exact_fp16_mb"] < 1200:
        mv16 = CppBaseline("mvivf_fp16")
        m16m = mv16.build(doc_embs, doc_lens, centroids, cids)
        ids, _, st = timed_runs(
            lambda warmup: mv16.search(
                q_warm if warmup else q_embs, ql_warm if warmup else q_lens,
                topk=topk_eval, nprobe=nprobe, num_threads=num_threads,
            ),
            n_runs=2,
        )
        record("MV_IVF_FP16", m16m["total_mb"], m16m["build_time_sec"], ids, st)
        mv16.close()
        gc.collect()

    # 5. MUVERA (NeurIPS'24 FDE-1024 + FAISS-HNSW)
    muv = MUVERABaseline(n_reps=4, k_sim=4, d_proj=16, hnsw_m=32)
    mm = muv.build(doc_embs, doc_lens)
    ids, _, st = timed_runs(
        lambda warmup: muv.search(
            q_warm if warmup else q_embs, ql_warm if warmup else q_lens,
            topk=topk_eval, ef_search=128, num_threads=num_threads,
        ),
        n_runs=3,
    )
    record("MUVERA_FDE1024", mm["total_mb"], mm["build_time_sec"], ids, st)
    del muv
    gc.collect()

    # 6. Single-Vector Dense HNSW (BAAI/bge-base-en-v1.5) if available
    if (ds_dir / "bge_doc_embs.npy").exists():
        bge_d = np.load(ds_dir / "bge_doc_embs.npy")
        bge_q = np.load(ds_dir / "bge_query_embs.npy")
        sv = SingleVectorHNSWBaseline(hnsw_m=32)
        svm = sv.build(bge_d)
        ids, _, st = timed_runs(
            lambda warmup: sv.search(bge_q[:w_n] if warmup else bge_q, topk=topk_eval, ef_search=128, num_threads=num_threads),
            n_runs=3,
        )
        record("SingleVec_HNSW_BGE", svm["total_mb"], svm["build_time_sec"], ids, st)
        del sv, bge_d, bge_q

    # 7. Naive 1-Bit BQ
    if run_naive and meta["num_docs"] <= 60_000:
        nbq = CppBaseline("naive1bit")
        nm = nbq.build(doc_embs, doc_lens)
        if meta["num_docs"] <= 15_000:
            ids, _, st = timed_runs(
                lambda warmup: nbq.search(q_warm if warmup else q_embs, ql_warm if warmup else q_lens, topk=topk_eval, num_threads=num_threads),
                n_runs=2,
            )
        else:
            _, _, st = nbq.search(q_embs[:32], q_lens[:32] if q_lens is not None else None, topk=topk_eval, num_threads=1)
            ids, _, _ = nbq.search(q_embs, q_lens, topk=topk_eval, num_threads=8)
        record("Naive_1Bit_BQ", nm["total_mb"], nm["build_time_sec"], ids, st)
        nbq.close()

    # 8. BitCol-Engine Pure 1-Bit (Ours)
    bc1 = BitColEngine()
    if results["meta"]["exact_fp16_mb"] > 1000:
        bm1 = bc1.build_streaming(
            doc_embs, doc_lens, centroids, cids, shard_docs=25_000,
            keep_ratio=keep_ratio, prune_method=0, enable_wht=True, unbiased_scale=False,
            tier2_fraction=0.0, num_threads=8,
        )
    else:
        bm1 = bc1.build(
            doc_embs, doc_lens, centroids, cids,
            keep_ratio=keep_ratio, prune_method=0, enable_wht=True, unbiased_scale=False,
            tier2_fraction=0.0, num_threads=8,
        )
    # Run at topk=100 (for Recall@100) AND topk=10 (standard RAG Top-10 showing full Theorem 1 speedup!)
    ids100, _, st100 = timed_runs(
        lambda warmup: bc1.search(
            q_warm if warmup else q_embs, ql_warm if warmup else q_lens,
            topk=topk_eval, nprobe=nprobe, ncandidates=ncandidates,
            enable_early_stop=True, enable_prefetch=True, num_threads=num_threads,
        ),
        n_runs=3,
    )
    record("BitCol_1Bit_Top100", bm1["total_mb"], bm1["build_time_sec"], ids100, st100)

    ids10, sc10, st10 = timed_runs(
        lambda warmup: bc1.search(
            q_warm if warmup else q_embs, ql_warm if warmup else q_lens,
            topk=10, nprobe=nprobe, ncandidates=ncandidates,
            enable_early_stop=True, enable_prefetch=True, num_threads=num_threads,
        ),
        n_runs=3,
    )
    # Exact Theorem 1 check against no-ES at topk=10
    ids10_no, sc10_no, st10_no = bc1.search(
        q_embs, q_lens, topk=10, nprobe=nprobe, ncandidates=ncandidates,
        enable_early_stop=False, enable_prefetch=True, num_threads=num_threads,
    )
    mm10 = sum(1 for i in range(len(q_embs)) if set(ids10[i]) != set(ids10_no[i]))
    st10["theorem1_top10_mismatches"] = mm10
    st10["theorem1_max_score_diff"] = float(np.max(np.abs(sc10 - sc10_no)))
    st10["es_speedup_vs_no_es"] = float(st10_no["p50_ms"] / max(st10["p50_ms"], 1e-9))
    record("BitCol_1Bit_Top10", bm1["total_mb"], bm1["build_time_sec"], ids10, st10)
    results["bitcol_1bit_mem_breakdown"] = bm1
    bc1.close()
    gc.collect()

    # 9. BitCol-Engine Hybrid 1+2-Bit (15% top-energy anchors get 2nd plane -> ~1.15 bit/dim!)
    bc2 = BitColEngine()
    if results["meta"]["exact_fp16_mb"] > 1000:
        bm2 = bc2.build_streaming(
            doc_embs, doc_lens, centroids, cids, shard_docs=25_000,
            keep_ratio=keep_ratio, prune_method=0, enable_wht=True, unbiased_scale=False,
            tier2_fraction=0.15, num_threads=8,
        )
    else:
        bm2 = bc2.build(
            doc_embs, doc_lens, centroids, cids,
            keep_ratio=keep_ratio, prune_method=0, enable_wht=True, unbiased_scale=False,
            tier2_fraction=0.15, num_threads=8,
        )
    ids_h100, _, st_h100 = timed_runs(
        lambda warmup: bc2.search(
            q_warm if warmup else q_embs, ql_warm if warmup else q_lens,
            topk=topk_eval, nprobe=nprobe, ncandidates=ncandidates,
            enable_early_stop=True, enable_prefetch=True, num_threads=num_threads,
        ),
        n_runs=3,
    )
    record("BitCol_Hybrid12_Top100", bm2["total_mb"], bm2["build_time_sec"], ids_h100, st_h100)

    ids_h10, sc_h10, st_h10 = timed_runs(
        lambda warmup: bc2.search(
            q_warm if warmup else q_embs, ql_warm if warmup else q_lens,
            topk=10, nprobe=nprobe, ncandidates=ncandidates,
            enable_early_stop=True, enable_prefetch=True, num_threads=num_threads,
        ),
        n_runs=3,
    )
    ids_h10_no, sc_h10_no, st_h10_no = bc2.search(
        q_embs, q_lens, topk=10, nprobe=nprobe, ncandidates=ncandidates,
        enable_early_stop=False, enable_prefetch=True, num_threads=num_threads,
    )
    mm_h10 = sum(1 for i in range(len(q_embs)) if set(ids_h10[i]) != set(ids_h10_no[i]))
    st_h10["theorem1_top10_mismatches"] = mm_h10
    st_h10["theorem1_max_score_diff"] = float(np.max(np.abs(sc_h10 - sc_h10_no)))
    st_h10["es_speedup_vs_no_es"] = float(st_h10_no["p50_ms"] / max(st_h10["p50_ms"], 1e-9))
    record("BitCol_Hybrid12_Top10", bm2["total_mb"], bm2["build_time_sec"], ids_h10, st_h10)
    results["bitcol_hybrid_mem_breakdown"] = bm2

    bc2.close()
    gc.collect()
    return results


def run_all_ablations(ds_name: str = "beir_fiqa", K: int = 4096, nprobe: int = 24, ncandidates: int = 512) -> Dict:
    """Run all 4 core VLDB ablations on a rich real benchmark (FiQA 57.6K docs / 6.05M tokens + ViDoRe!)."""
    ds_dir = EMB_DIR / ds_name
    meta = json.loads((ds_dir / "meta.json").read_text(encoding="utf-8"))
    doc_embs = np.load(ds_dir / "doc_embs.npy")
    doc_lens = np.load(ds_dir / "doc_lengths.npy")
    q_embs = np.load(ds_dir / "query_embs.npy").astype(np.float32)
    q_lens = np.load(ds_dir / "query_lengths.npy") if (ds_dir / "query_lengths.npy").exists() else None
    qrels = meta["qrels"]
    K_eff = min(K, max(64, int(len(doc_embs) // 32)))
    centroids, cids = get_or_train_centroids(ds_dir, doc_embs, K_eff)

    w_n = min(64, len(q_embs))
    q_warm, ql_warm = q_embs[:w_n], (q_lens[:w_n] if q_lens is not None else None)

    print(f"\n================ 4 CORE ABLATIONS ON {ds_name} (K={K_eff}) ================", flush=True)
    abl: Dict[str, dict] = {"dataset": ds_name, "K": K_eff, "nprobe": nprobe, "ncandidates": ncandidates}

    # Ablation 1: Token Pruning Strategy x Keep Ratio Sweep
    print("\n--- Ablation 1: Token Pruning Strategy x Keep Ratio ---", flush=True)
    method_map = {
        "TEPF_Fold (Ours)": 0,
        "TEPF_Select": 1,
        "IDF_Only": 2,
        "Random": 3,
        "KMeans_Pool": 4,
        "Energy_Drop": 5,
    }
    abl1 = {}
    for m_name, m_id in method_map.items():
        abl1[m_name] = {}
        ratios = [1.0, 0.70, 0.50, 0.35, 0.30, 0.25, 0.20] if m_name == "TEPF_Fold (Ours)" else [0.70, 0.50, 0.35, 0.30, 0.25, 0.20]
        for rho in ratios:
            bc = BitColEngine()
            bm = bc.build(doc_embs, doc_lens, centroids, cids, keep_ratio=rho, prune_method=m_id, enable_wht=True, tier2_fraction=0.0, num_threads=8)
            ids, _, st = bc.search(q_embs, q_lens, topk=100, nprobe=nprobe, ncandidates=ncandidates, enable_early_stop=True, num_threads=1)
            acc = evaluate_rankings(ids, qrels, ks=(10, 100))
            abl1[m_name][str(rho)] = {**acc, "ram_mb": round(bm["total_mb"], 2), "kept_tokens": bm["kept_tokens"], "p50_ms": round(st["p50_ms"], 3), "qps": round(st["qps"], 1)}
            print(f"  {m_name:18s} rho={rho:.2f} | RAM={bm['total_mb']:6.2f}MB | NDCG@10={acc['NDCG@10']:.4f} MRR@10={acc['MRR@10']:.4f} R@100={acc['Recall@100']:.4f}", flush=True)
            bc.close()
    abl["ablation1_pruning_pareto"] = abl1

    # Ablation 2: Quantization Component Breakdown (at rho=0.35)
    print("\n--- Ablation 2: Quantization Component Breakdown (rho=0.35) ---", flush=True)
    abl2 = {}
    q_configs = [
        ("Res_1Bit_NoWHT_MMSE", False, False, 0.0),
        ("BitCol_1Bit_WHT_MMSE", True, False, 0.0),
        ("BitCol_1Bit_WHT_Unbiased", True, True, 0.0),
        ("BitCol_Hybrid12_10pct", True, False, 0.10),
        ("BitCol_Hybrid12_15pct", True, False, 0.15),
        ("BitCol_Hybrid12_25pct", True, False, 0.25),
    ]
    for qname, wht, unb, t2 in q_configs:
        bc = BitColEngine()
        bm = bc.build(doc_embs, doc_lens, centroids, cids, keep_ratio=0.35, prune_method=0, enable_wht=wht, unbiased_scale=unb, tier2_fraction=t2, num_threads=8)
        ids, _, st = timed_runs(
            lambda warmup: bc.search(q_warm if warmup else q_embs, ql_warm if warmup else q_lens, topk=100, nprobe=nprobe, ncandidates=ncandidates, enable_early_stop=True, num_threads=1),
            n_runs=3,
        )
        acc = evaluate_rankings(ids, qrels, ks=(10, 100))
        abl2[qname] = {**acc, "ram_mb": round(bm["total_mb"], 2), "p50_ms": round(st["p50_ms"], 3), "p99_ms": round(st["p99_ms"], 3), "qps": round(st["qps"], 1)}
        print(f"  {qname:26s} | RAM={bm['total_mb']:6.2f}MB | NDCG@10={acc['NDCG@10']:.4f} MRR@10={acc['MRR@10']:.4f} | P50={st['p50_ms']:.2f}ms", flush=True)
        bc.close()
    abl["ablation2_quantization"] = abl2

    # Ablation 3: Memory Layout & Hardware Cache Locality (Scattered-1Bit vs Doc-Contiguous no-PF vs Doc-Contiguous + PF + ES)
    print("\n--- Ablation 3: Physical Memory Layout & Cache Locality (rho=0.35) ---", flush=True)
    bc_ref = BitColEngine()
    bm_ref = bc_ref.build(doc_embs, doc_lens, centroids, cids, keep_ratio=0.35, prune_method=0, enable_wht=True, tier2_fraction=0.0, num_threads=8)

    sc_idx = CppBaseline("scattered1bit")
    sm_sc = sc_idx.build(bitcol_ref=bc_ref)
    ids_sc, _, st_sc = timed_runs(
        lambda warmup: sc_idx.search(q_warm if warmup else q_embs, ql_warm if warmup else q_lens, topk=10, nprobe=nprobe, ncandidates=ncandidates, num_threads=1),
        n_runs=3,
    )
    acc_sc = evaluate_rankings(ids_sc, qrels, ks=(10,))

    ids_npf, _, st_npf = timed_runs(
        lambda warmup: bc_ref.search(q_warm if warmup else q_embs, ql_warm if warmup else q_lens, topk=10, nprobe=nprobe, ncandidates=ncandidates, enable_early_stop=False, enable_prefetch=False, num_threads=1),
        n_runs=3,
    )
    ids_pf, _, st_pf = timed_runs(
        lambda warmup: bc_ref.search(q_warm if warmup else q_embs, ql_warm if warmup else q_lens, topk=10, nprobe=nprobe, ncandidates=ncandidates, enable_early_stop=False, enable_prefetch=True, num_threads=1),
        n_runs=3,
    )
    ids_full, _, st_full = timed_runs(
        lambda warmup: bc_ref.search(q_warm if warmup else q_embs, ql_warm if warmup else q_lens, topk=10, nprobe=nprobe, ncandidates=ncandidates, enable_early_stop=True, enable_prefetch=True, num_threads=1),
        n_runs=3,
    )
    acc_bc = evaluate_rankings(ids_full, qrels, ks=(10,))

    abl3 = {
        "Scattered_IVF_1Bit": {**acc_sc, "ram_mb": round(sm_sc["total_mb"], 2), **st_sc},
        "DocContig_64B_NoPrefetch": {**acc_bc, "ram_mb": round(bm_ref["total_mb"], 2), **st_npf},
        "DocContig_64B_Prefetch": {**acc_bc, "ram_mb": round(bm_ref["total_mb"], 2), **st_pf},
        "DocContig_64B_Prefetch_SafeES": {**acc_bc, "ram_mb": round(bm_ref["total_mb"], 2), **st_full},
    }
    for k, v in abl3.items():
        print(
            f"  {k:32s} | QPS={v['qps']:7.1f} P50={v['p50_ms']:6.2f}ms P99={v['p99_ms']:6.2f}ms "
            f"| Cycles={v['mean_rdtsc_cycles']/1e6:6.2f}M | KB={v['mean_kb_touched']:7.1f} | NDCG@10={v['NDCG@10']:.4f}",
            flush=True,
        )
    abl["ablation3_memory_layout"] = abl3
    sc_idx.close()

    # Ablation 4: Theorem 1 Safe Upper-Bound Early Termination across topk & ncandidates
    print("\n--- Ablation 4: Theorem 1 Safe Upper-Bound Early Termination ---", flush=True)
    abl4 = {}
    for topk in [5, 10, 20, 50, 100]:
        for nc in [512, 1024]:
            ids_no, sc_no, st_no = timed_runs(
                lambda warmup: bc_ref.search(q_warm if warmup else q_embs, ql_warm if warmup else q_lens, topk=topk, nprobe=nprobe, ncandidates=nc, enable_early_stop=False, enable_prefetch=True, num_threads=1),
                n_runs=3,
            )
            ids_es, sc_es, st_es = timed_runs(
                lambda warmup: bc_ref.search(q_warm if warmup else q_embs, ql_warm if warmup else q_lens, topk=topk, nprobe=nprobe, ncandidates=nc, enable_early_stop=True, enable_prefetch=True, num_threads=1),
                n_runs=3,
            )
            mm = sum(1 for i in range(len(q_embs)) if set(ids_no[i]) != set(ids_es[i]))
            max_diff = float(np.max(np.abs(sc_no - sc_es)))
            key = f"topk{topk}_nc{nc}"
            abl4[key] = {
                "topk": topk,
                "ncandidates": nc,
                "no_es_p50_ms": round(st_no["p50_ms"], 3),
                "no_es_p99_ms": round(st_no["p99_ms"], 3),
                "es_p50_ms": round(st_es["p50_ms"], 3),
                "es_p99_ms": round(st_es["p99_ms"], 3),
                "speedup_p50": round(st_no["p50_ms"] / max(st_es["p50_ms"], 1e-9), 3),
                "speedup_p99": round(st_no["p99_ms"] / max(st_es["p99_ms"], 1e-9), 3),
                "l1_doc_skip_rate": round(st_es["l1_doc_skip_rate"], 4),
                "total_qtok_skip_rate": round(st_es["total_qtok_skip_rate"], 4),
                "topk_mismatches": mm,
                "max_score_diff": max_diff,
            }
            print(
                f"  {key:14s} | noES={st_no['p50_ms']:.2f}ms ES={st_es['p50_ms']:.2f}ms ({abl4[key]['speedup_p50']:.2f}x) "
                f"| L1skip={st_es['l1_doc_skip_rate']*100:.1f}% Qskip={st_es['total_qtok_skip_rate']*100:.1f}% | mm={mm}/{len(q_embs)}",
                flush=True,
            )
    abl["ablation4_early_stop"] = abl4
    bc_ref.close()
    return abl


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=["beir_scifact", "beir_nfcorpus", "beir_arguana", "beir_fiqa", "vidore_colsmol"])
    parser.add_argument("--ablations-on", default="beir_fiqa")
    parser.add_argument("--keep-ratio", type=float, default=0.30)
    args = parser.parse_args()

    out_main = RES_DIR / "main_benchmarks.json"
    all_main = json.loads(out_main.read_text(encoding="utf-8")) if out_main.exists() else {}

    # Hardware kernel micro-benchmark
    all_main["kernel_microbench"] = run_kernel_microbench(10000)
    print("Kernel Microbench:", all_main["kernel_microbench"], flush=True)

    # Dataset-specific standard K, nprobe, ncandidates (proportional to corpus size, matching PLAID!)
    cfg_table = {
        "beir_scifact":   (4096, 32, 512, 0.35, True, True, True),
        "beir_nfcorpus":  (2048, 32, 512, 0.35, True, True, True),
        "beir_arguana":   (4096, 32, 512, 0.35, True, True, True),
        "beir_fiqa":      (8192, 24, 512, 0.30, True, True, False),
        "beir_trec-covid":(8192, 24, 512, 0.30, False, False, False),
        "beir_quora":     (8192, 24, 512, 0.35, False, False, False),
        "vidore_colsmol": (4096, 32, 256, 0.25, True, True, True),
    }

    for ds in args.datasets:
        if not (EMB_DIR / ds / "meta.json").exists():
            print(f"[WARN] Dataset {ds} not extracted yet, skipping.")
            continue
        K, np_, nc, rho, do_ex, do_mv16, do_naive = cfg_table.get(ds, (4096, 24, 512, args.keep_ratio, True, True, False))
        all_main[ds] = benchmark_dataset(
            ds, K=K, nprobe=np_, ncandidates=nc, keep_ratio=rho,
            run_exact=do_ex, run_mvivf_fp16=do_mv16, run_naive=do_naive,
        )
        out_main.write_text(json.dumps(all_main, indent=2), encoding="utf-8")

    # Run 4 core ablations
    if (EMB_DIR / args.ablations_on / "meta.json").exists():
        abl = run_all_ablations(args.ablations_on, K=8192 if args.ablations_on == "beir_fiqa" else 4096)
        (RES_DIR / f"ablations_{args.ablations_on}.json").write_text(json.dumps(abl, indent=2), encoding="utf-8")
    if (EMB_DIR / "vidore_colsmol" / "meta.json").exists() and args.ablations_on != "vidore_colsmol":
        abl_v = run_all_ablations("vidore_colsmol", K=4096, nprobe=32, ncandidates=256)
        (RES_DIR / "ablations_vidore_colsmol.json").write_text(json.dumps(abl_v, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Comprehensive Revision Experiments closing ALL P0/P1/P2 Self-Review Items:
  --part main      : Equal-depth Top-100 & Top-10 main benchmarks (profile_plaid=False!), paired bootstrap 95% CIs, Thm 1 ordered/set checks.
  --part ablations : Separated Pure Layout vs Incremental SafeES (5-run mean +/- std) + 10-config Thm 1 4-metric verification.
  --part energy    : Exposure-normalized hit Lorenz + Offline query-free TEPF-v2 energy hit coverage + rare-entity/numeric query slice.
  --part rss       : MS MARCO 50K..500K real process RSS (steady-state 1T/8T & streaming build peak), exact MiB/GiB accounting, 8.84M breakdown.
  --part rag       : FiQA Qwen3-1.7B E2E RAG with honest Context Lexical Grounding (CLG), 95% paired bootstrap CIs, and split retrieval/gen latency.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np
import psutil
import torch

from bitcol_wrapper import (
    BitColEngine,
    CppBaseline,
    MUVERABaseline,
    SingleVectorHNSWBaseline,
    _as_f32_ptr,
    _as_i32_ptr,
    _as_u16_ptr,
    run_kernel_microbench,
)
from gpu_kmeans import get_or_train_centroids_fast, gpu_assign_centroids, gpu_train_kmeans
from metrics import evaluate_rankings

ROOT = Path(__file__).resolve().parent.parent
EMB_DIR = ROOT / "data" / "embeddings"
RES_DIR = ROOT / "data" / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers: Per-query NDCG@10 & Paired Bootstrap 95% CI
# ---------------------------------------------------------------------------
def per_query_ndcg10(rankings: np.ndarray, qrels: dict) -> Tuple[List[int], np.ndarray]:
    qids = sorted(int(qk) for qk, dv in qrels.items() if any(int(r) > 0 for r in dv.values()))
    scores = []
    valid_qids = []
    for qi in qids:
        if qi >= len(rankings):
            continue
        rel_map = {int(dk): int(rel) for dk, rel in qrels[str(qi)].items() if int(rel) > 0}
        if not rel_map:
            continue
        dcg = 0.0
        for r_idx, did in enumerate(rankings[qi][:10]):
            rel = rel_map.get(int(did), 0)
            if rel > 0:
                dcg += rel / math.log2(r_idx + 2)
        ideal = sorted(rel_map.values(), reverse=True)[:10]
        idcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(ideal))
        scores.append(dcg / idcg if idcg > 0 else 0.0)
        valid_qids.append(qi)
    return valid_qids, np.array(scores, dtype=np.float64)


def bootstrap_ci(vals: np.ndarray, n_boot: int = 1000, seed: int = 2027) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(vals)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = vals[idx].mean(axis=1)
    return {
        "mean": round(float(vals.mean()), 4),
        "ci95_lo": round(float(np.percentile(means, 2.5)), 4),
        "ci95_hi": round(float(np.percentile(means, 97.5)), 4),
    }


def paired_bootstrap_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 1000, seed: int = 2027) -> Dict[str, float]:
    diff = a - b
    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    return {
        "diff_mean": round(float(diff.mean()), 4),
        "ci95_lo": round(float(np.percentile(means, 2.5)), 4),
        "ci95_hi": round(float(np.percentile(means, 97.5)), 4),
    }


def timed_runs_multi(search_fn, n_runs: int = 3):
    search_fn(warmup=True)
    runs = []
    last_ids, last_sc = None, None
    for _ in range(n_runs):
        ids, sc, st = search_fn(warmup=False)
        runs.append(st)
        last_ids, last_sc = ids, sc
    runs_sorted = sorted(runs, key=lambda r: r["qps"])
    med = dict(runs_sorted[len(runs_sorted) // 2])
    med["qps_mean"] = round(float(np.mean([r["qps"] for r in runs])), 2)
    med["qps_std"] = round(float(np.std([r["qps"] for r in runs])), 2)
    med["p50_ms_mean"] = round(float(np.mean([r["p50_ms"] for r in runs])), 3)
    med["p50_ms_std"] = round(float(np.std([r["p50_ms"] for r in runs])), 3)
    med["p99_ms_mean"] = round(float(np.mean([r["p99_ms"] for r in runs])), 3)
    med["p99_ms_std"] = round(float(np.std([r["p99_ms"] for r in runs])), 3)
    med["cycles_mean"] = round(float(np.mean([r.get("mean_rdtsc_cycles", 0.0) for r in runs])), 1)
    med["cycles_std"] = round(float(np.std([r.get("mean_rdtsc_cycles", 0.0) for r in runs])), 1)
    return last_ids, last_sc, med


def verify_thm1_4metrics(ids_es: np.ndarray, sc_es: np.ndarray, ids_no: np.ndarray, sc_no: np.ndarray) -> Dict[str, float | int]:
    set_mm = 0
    ord_mm = 0
    for i in range(len(ids_es)):
        a = ids_es[i].tolist()
        b = ids_no[i].tolist()
        if a != b:
            ord_mm += 1
        if set(a) != set(b):
            set_mm += 1
    max_diff = float(np.max(np.abs(sc_es.astype(np.float64) - sc_no.astype(np.float64))))
    return {
        "set_mismatches": int(set_mm),
        "ordered_mismatches": int(ord_mm),
        "max_abs_score_diff": max_diff,
        "num_queries": int(len(ids_es)),
    }


# ---------------------------------------------------------------------------
# PART 1: Equal-Depth Main Benchmarks (Top-100 & Top-10, profile_plaid=False!)
# ---------------------------------------------------------------------------
def run_main_v2():
    configs = [
        ("beir_scifact",   4096, 32, 512, 0.35, True, True),
        ("beir_nfcorpus",  2048, 32, 512, 0.35, True, True),
        ("beir_arguana",   4096, 32, 512, 0.35, True, True),
        ("beir_fiqa",      8192, 24, 512, 0.30, False, False),
        ("vidore_colsmol", 4096, 32, 256, 0.25, True, True),
    ]
    out: Dict[str, dict] = {"kernel_microbench": run_kernel_microbench(5000)}
    print("[Kernel P0-fixed]", json.dumps(out["kernel_microbench"]), flush=True)

    for ds_name, K, nprobe, nc, keep_ratio, run_mv16, run_naive in configs:
        ds_dir = EMB_DIR / ds_name
        meta = json.loads((ds_dir / "meta.json").read_text(encoding="utf-8"))
        doc_embs = np.load(ds_dir / "doc_embs.npy")
        doc_lens = np.load(ds_dir / "doc_lengths.npy")
        q_embs = np.load(ds_dir / "query_embs.npy").astype(np.float32)
        q_lens = np.load(ds_dir / "query_lengths.npy") if (ds_dir / "query_lengths.npy").exists() else None
        qrels = meta["qrels"]

        K_eff = min(K, max(64, int(len(doc_embs) // 32)))
        centroids, cids = get_or_train_centroids_fast(ds_dir, doc_embs, K_eff)
        w_n = min(64, len(q_embs))
        q_warm = q_embs[:w_n]
        ql_warm = q_lens[:w_n] if q_lens is not None else None
        exact_fp16_mib = float(meta["total_tokens"] * 128 * 2 / (1024 ** 2))

        print(f"\n=== MAIN V2 (Equal Depth, profile_plaid=False): {ds_name} (K={K_eff}) ===", flush=True)
        res = {
            "meta": {
                "dataset": ds_name, "num_docs": meta["num_docs"], "num_queries": meta["num_queries"],
                "total_tokens": meta["total_tokens"], "avg_doc_tokens": meta["avg_doc_tokens"],
                "K": K_eff, "nprobe": nprobe, "ncandidates": nc, "keep_ratio": keep_ratio,
                "exact_fp16_mib": round(exact_fp16_mib, 3),
            },
            "top100": {},
            "top10": {},
            "plaid_stage_profile": {},
            "paired_bootstrap_ndcg10": {},
            "theorem1_checks": {},
        }
        per_q_ndcg: Dict[str, np.ndarray] = {}

        def rec(bucket: str, name: str, mem_mib: float, bld_s: float, ids: np.ndarray, st: dict):
            acc = evaluate_rankings(ids, qrels, ks=(10, 100) if bucket == "top100" else (10,))
            _, pq = per_query_ndcg10(ids, qrels)
            if bucket == "top100":
                per_q_ndcg[name] = pq
            ci = bootstrap_ci(pq)
            entry = {
                **acc,
                "ndcg10_ci95": [ci["ci95_lo"], ci["ci95_hi"]],
                "ram_mib": round(mem_mib, 3),
                "compression_vs_fp16": round(exact_fp16_mib / max(mem_mib, 1e-6), 2),
                "build_time_sec": round(bld_s, 3),
                **{k: round(v, 4) if isinstance(v, float) else v for k, v in st.items()},
            }
            res[bucket][name] = entry
            print(f"  [{bucket:6s} {name:20s}] NDCG@10={acc['NDCG@10']:.4f} [{ci['ci95_lo']:.4f},{ci['ci95_hi']:.4f}] "
                  f"R@100={acc.get('Recall@100',0):.4f} RAM={mem_mib:6.2f}MiB QPS={st['qps']:7.1f} P99={st['p99_ms']:6.2f}ms", flush=True)

        # 1. Exact FP16 Oracle
        ex = CppBaseline("exact")
        em = ex.build(doc_embs, doc_lens)
        if meta["num_docs"] <= 15_000:
            ids, _, st = timed_runs_multi(lambda warmup: ex.search(q_warm if warmup else q_embs, ql_warm if warmup else q_lens, topk=100, num_threads=1), n_runs=1)
        else:
            _, _, st = ex.search(q_embs[:16], q_lens[:16] if q_lens is not None else None, topk=100, num_threads=1)
            ids, _, _ = ex.search(q_embs, q_lens, topk=100, num_threads=8)
        rec("top100", "Exact_FP16_Oracle", em["total_mb"], em["build_time_sec"], ids, st)
        ex.close(); gc.collect()

        # 2. PLAID (profile_plaid=False for timed Top-100 AND Top-10! Separate pass for profiling!)
        pl = CppBaseline("plaid")
        pm = pl.build(doc_embs, doc_lens, centroids, cids)
        ids_p100, _, st_p100 = timed_runs_multi(lambda warmup: pl.search(q_warm if warmup else q_embs, ql_warm if warmup else q_lens, topk=100, nprobe=nprobe, ncandidates=nc, num_threads=1, profile_plaid=False), n_runs=3)
        rec("top100", "PLAID_2bit", pm["total_mb"], pm["build_time_sec"], ids_p100, st_p100)
        ids_p10, _, st_p10 = timed_runs_multi(lambda warmup: pl.search(q_warm if warmup else q_embs, ql_warm if warmup else q_lens, topk=10, nprobe=nprobe, ncandidates=nc, num_threads=1, profile_plaid=False), n_runs=3)
        rec("top10", "PLAID_2bit", pm["total_mb"], pm["build_time_sec"], ids_p10, st_p10)
        # Separate profiling pass
        _, _, st_prof = pl.search(q_embs, q_lens, topk=100, nprobe=nprobe, ncandidates=nc, num_threads=1, profile_plaid=True)
        res["plaid_stage_profile"] = {
            "stage1_frac": round(st_prof.get("plaid_stage1_frac", 0.0), 4),
            "stage2_decomp_frac": round(st_prof.get("plaid_stage2_decomp_frac", 0.0), 4),
            "stage3_maxsim_frac": round(st_prof.get("plaid_stage3_maxsim_frac", 0.0), 4),
            "qps_with_profiler": round(st_prof["qps"], 2),
        }
        pl.close()

        # 3. MV-IVF SQ8 (Top-100 & Top-10)
        mv8 = CppBaseline("mvivf_sq8")
        m8m = mv8.build(doc_embs, doc_lens, centroids, cids)
        ids_m100, _, st_m100 = timed_runs_multi(lambda warmup: mv8.search(q_warm if warmup else q_embs, ql_warm if warmup else q_lens, topk=100, nprobe=nprobe, num_threads=1), n_runs=3)
        rec("top100", "MV_IVF_SQ8", m8m["total_mb"], m8m["build_time_sec"], ids_m100, st_m100)
        ids_m10, _, st_m10 = timed_runs_multi(lambda warmup: mv8.search(q_warm if warmup else q_embs, ql_warm if warmup else q_lens, topk=10, nprobe=nprobe, num_threads=1), n_runs=3)
        rec("top10", "MV_IVF_SQ8", m8m["total_mb"], m8m["build_time_sec"], ids_m10, st_m10)
        mv8.close()

        # 4. MV-IVF FP16 (small datasets)
        if run_mv16:
            mv16 = CppBaseline("mvivf_fp16")
            m16m = mv16.build(doc_embs, doc_lens, centroids, cids)
            ids_m16, _, st_m16 = timed_runs_multi(lambda warmup: mv16.search(q_warm if warmup else q_embs, ql_warm if warmup else q_lens, topk=100, nprobe=nprobe, num_threads=1), n_runs=2)
            rec("top100", "MV_IVF_FP16", m16m["total_mb"], m16m["build_time_sec"], ids_m16, st_m16)
            mv16.close()

        # 5. MUVERA
        muv = MUVERABaseline(n_reps=4, k_sim=4, d_proj=16, hnsw_m=32)
        mm = muv.build(doc_embs, doc_lens)
        ids_muv, _, st_muv = timed_runs_multi(lambda warmup: muv.search(q_warm if warmup else q_embs, ql_warm if warmup else q_lens, topk=100, ef_search=128, num_threads=1), n_runs=3)
        rec("top100", "MUVERA_FDE1024", mm["total_mb"], mm["build_time_sec"], ids_muv, st_muv)
        del muv; gc.collect()

        # 6. Single-Vec BGE-HNSW
        if (ds_dir / "bge_doc_embs.npy").exists():
            bge_d = np.load(ds_dir / "bge_doc_embs.npy")
            bge_q = np.load(ds_dir / "bge_query_embs.npy")
            sv = SingleVectorHNSWBaseline(hnsw_m=32)
            svm = sv.build(bge_d)
            ids_sv, _, st_sv = timed_runs_multi(lambda warmup: sv.search(bge_q[:w_n] if warmup else bge_q, topk=100, ef_search=128, num_threads=1), n_runs=3)
            rec("top100", "SingleVec_HNSW_BGE", svm["total_mb"], svm["build_time_sec"], ids_sv, st_sv)
            del sv, bge_d, bge_q

        # 7. Naive 1-Bit BQ
        if run_naive:
            nbq = CppBaseline("naive1bit")
            nm = nbq.build(doc_embs, doc_lens)
            ids_n, _, st_n = timed_runs_multi(lambda warmup: nbq.search(q_warm if warmup else q_embs, ql_warm if warmup else q_lens, topk=100, num_threads=1), n_runs=2)
            rec("top100", "Naive_1Bit_BQ", nm["total_mb"], nm["build_time_sec"], ids_n, st_n)
            nbq.close()

        # 8 & 9. BitCol Pure 1-Bit & Hybrid 1+2-Bit (Top-100 & Top-10 + Full 4-metric Thm 1 checks!)
        for label, t2f in [("BitCol_1Bit", 0.0), ("BitCol_Hybrid12", 0.15)]:
            bc = BitColEngine()
            if exact_fp16_mib > 1000:
                bm = bc.build_streaming(doc_embs, doc_lens, centroids, cids, shard_docs=25_000,
                                        keep_ratio=keep_ratio, prune_method=0, enable_wht=True, unbiased_scale=False,
                                        tier2_fraction=t2f, num_threads=8)
            else:
                bm = bc.build(doc_embs, doc_lens, centroids, cids,
                              keep_ratio=keep_ratio, prune_method=0, enable_wht=True, unbiased_scale=False,
                              tier2_fraction=t2f, num_threads=8)
            res[f"{label}_mem_breakdown"] = bm

            ids100, sc100, st100 = timed_runs_multi(lambda warmup: bc.search(q_warm if warmup else q_embs, ql_warm if warmup else q_lens, topk=100, nprobe=nprobe, ncandidates=nc, enable_early_stop=True, enable_prefetch=True, num_threads=1), n_runs=3)
            ids100_no, sc100_no, _ = bc.search(q_embs, q_lens, topk=100, nprobe=nprobe, ncandidates=nc, enable_early_stop=False, enable_prefetch=True, num_threads=1)
            res["theorem1_checks"][f"{label}_top100"] = verify_thm1_4metrics(ids100, sc100, ids100_no, sc100_no)
            rec("top100", label, bm["total_mb"], bm["build_time_sec"], ids100, st100)

            ids10, sc10, st10 = timed_runs_multi(lambda warmup: bc.search(q_warm if warmup else q_embs, ql_warm if warmup else q_lens, topk=10, nprobe=nprobe, ncandidates=nc, enable_early_stop=True, enable_prefetch=True, num_threads=1), n_runs=3)
            ids10_no, sc10_no, _ = bc.search(q_embs, q_lens, topk=10, nprobe=nprobe, ncandidates=nc, enable_early_stop=False, enable_prefetch=True, num_threads=1)
            res["theorem1_checks"][f"{label}_top10"] = verify_thm1_4metrics(ids10, sc10, ids10_no, sc10_no)
            rec("top10", label, bm["total_mb"], bm["build_time_sec"], ids10, st10)
            bc.close(); gc.collect()

        # Paired bootstrap 95% CIs on NDCG@10
        res["paired_bootstrap_ndcg10"] = {
            "BitCol_1Bit_vs_PLAID": paired_bootstrap_diff(per_q_ndcg["BitCol_1Bit"], per_q_ndcg["PLAID_2bit"]),
            "BitCol_Hybrid12_vs_PLAID": paired_bootstrap_diff(per_q_ndcg["BitCol_Hybrid12"], per_q_ndcg["PLAID_2bit"]),
            "BitCol_Hybrid12_vs_MVIVF_SQ8": paired_bootstrap_diff(per_q_ndcg["BitCol_Hybrid12"], per_q_ndcg["MV_IVF_SQ8"]),
            "BitCol_Hybrid12_vs_Exact": paired_bootstrap_diff(per_q_ndcg["BitCol_Hybrid12"], per_q_ndcg["Exact_FP16_Oracle"]),
        }
        print("  [Thm1 Checks]", res["theorem1_checks"], flush=True)
        print("  [Paired Boot]", res["paired_bootstrap_ndcg10"], flush=True)
        out[ds_name] = res
        del doc_embs, doc_lens, q_embs, centroids, cids; gc.collect()

    p = RES_DIR / "main_benchmarks_v2.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {p}", flush=True)


# ---------------------------------------------------------------------------
# PART 2: Separated Layout vs Early-Stop (5-run mean +/- std) & 4-Metric Thm 1
# ---------------------------------------------------------------------------
def run_ablations_v2():
    out = {}
    for ds_name, K, nprobe, nc in [("beir_fiqa", 8192, 24, 512), ("vidore_colsmol", 4096, 32, 256)]:
        ds_dir = EMB_DIR / ds_name
        meta = json.loads((ds_dir / "meta.json").read_text(encoding="utf-8"))
        doc_embs = np.load(ds_dir / "doc_embs.npy")
        doc_lens = np.load(ds_dir / "doc_lengths.npy")
        q_embs = np.load(ds_dir / "query_embs.npy").astype(np.float32)
        q_lens = np.load(ds_dir / "query_lengths.npy") if (ds_dir / "query_lengths.npy").exists() else None
        qrels = meta["qrels"]
        centroids, cids = get_or_train_centroids_fast(ds_dir, doc_embs, K)
        w_n = min(64, len(q_embs))
        q_warm = q_embs[:w_n]
        ql_warm = q_lens[:w_n] if q_lens is not None else None

        print(f"\n=== ABLATIONS V2 (5-run stats + 4-metric Thm1): {ds_name} ===", flush=True)
        bc = BitColEngine()
        bm = bc.build(doc_embs, doc_lens, centroids, cids, keep_ratio=0.35, prune_method=0,
                      enable_wht=True, unbiased_scale=False, tier2_fraction=0.0, num_threads=8)
        sc_idx = CppBaseline("scattered1bit")
        sm = sc_idx.build(bitcol_ref=bc)

        # Separated Layout vs Early-Stop (5 runs each!)
        layout = {}
        ids_sc, _, st_sc = timed_runs_multi(lambda warmup: sc_idx.search(q_warm if warmup else q_embs, ql_warm if warmup else q_lens, topk=10, nprobe=nprobe, ncandidates=nc, num_threads=1), n_runs=5)
        layout["Scattered_IVF_1Bit"] = {**evaluate_rankings(ids_sc, qrels, ks=(10,)), "ram_mib": round(sm["total_mb"], 2), **st_sc}
        sc_idx.close()

        for nm, pf, es in [
            ("DocContig_64B_NoPF_NoES", False, False),
            ("DocContig_64B_PF_NoES", True, False),
            ("DocContig_64B_NoPF_SafeES", False, True),
            ("DocContig_64B_PF_SafeES", True, True),
        ]:
            ids_x, _, st_x = timed_runs_multi(lambda warmup: bc.search(q_warm if warmup else q_embs, ql_warm if warmup else q_lens, topk=10, nprobe=nprobe, ncandidates=nc, enable_early_stop=es, enable_prefetch=pf, num_threads=1), n_runs=5)
            layout[nm] = {**evaluate_rankings(ids_x, qrels, ks=(10,)), "ram_mib": round(bm["total_mb"], 2), **st_x}
            print(f"  [{nm:28s}] P50={st_x['p50_ms_mean']:.2f}+/-{st_x['p50_ms_std']:.2f}ms "
                  f"QPS={st_x['qps_mean']:.1f}+/-{st_x['qps_std']:.1f} Cyc={st_x['cycles_mean']/1e6:.2f}M skip={st_x['total_qtok_skip_rate']*100:.1f}%", flush=True)

        # 10-config Theorem 1 sweep (5 runs each + 4 equivalence metrics!)
        es_sweep = {}
        for topk in [5, 10, 20, 50, 100]:
            for n_cand in [512, 1024]:
                ids_no, sc_no, st_no = timed_runs_multi(lambda warmup: bc.search(q_warm if warmup else q_embs, ql_warm if warmup else q_lens, topk=topk, nprobe=nprobe, ncandidates=n_cand, enable_early_stop=False, enable_prefetch=False, num_threads=1), n_runs=5)
                ids_es, sc_es, st_es = timed_runs_multi(lambda warmup: bc.search(q_warm if warmup else q_embs, ql_warm if warmup else q_lens, topk=topk, nprobe=nprobe, ncandidates=n_cand, enable_early_stop=True, enable_prefetch=False, num_threads=1), n_runs=5)
                eq = verify_thm1_4metrics(ids_es, sc_es, ids_no, sc_no)
                key = f"topk{topk}_nc{n_cand}"
                es_sweep[key] = {
                    "topk": topk, "ncandidates": n_cand,
                    "no_es_p50_mean": st_no["p50_ms_mean"], "no_es_p50_std": st_no["p50_ms_std"],
                    "no_es_p99_mean": st_no["p99_ms_mean"], "no_es_p99_std": st_no["p99_ms_std"],
                    "es_p50_mean": st_es["p50_ms_mean"], "es_p50_std": st_es["p50_ms_std"],
                    "es_p99_mean": st_es["p99_ms_mean"], "es_p99_std": st_es["p99_ms_std"],
                    "speedup_p50": round(st_no["p50_ms_mean"] / max(st_es["p50_ms_mean"], 1e-9), 3),
                    "speedup_p99": round(st_no["p99_ms_mean"] / max(st_es["p99_ms_mean"], 1e-9), 3),
                    "l1_doc_skip_rate": round(st_es["l1_doc_skip_rate"], 4),
                    "total_qtok_skip_rate": round(st_es["total_qtok_skip_rate"], 4),
                    **eq,
                }
                print(f"  [Thm1 {key:14s}] skip={st_es['total_qtok_skip_rate']*100:5.1f}% "
                      f"P50spd={es_sweep[key]['speedup_p50']:.3f}x P99spd={es_sweep[key]['speedup_p99']:.3f}x "
                      f"set_mm={eq['set_mismatches']} ord_mm={eq['ordered_mismatches']} max_diff={eq['max_abs_score_diff']:.2e}", flush=True)
        bc.close()
        out[ds_name] = {"layout_separated_5runs": layout, "early_stop_10cfg_5runs": es_sweep}
        del doc_embs, doc_lens, q_embs, centroids, cids; gc.collect()

    p = RES_DIR / "ablations_v2.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {p}", flush=True)


# ---------------------------------------------------------------------------
# PART 3: Offline TEPF-v2 Energy Hit Coverage + Exposure-Normalized Lorenz + Rare-Entity Slice
# ---------------------------------------------------------------------------
def compute_offline_tepf_energy_doc(D: np.ndarray, doc_cids: np.ndarray, centroids: np.ndarray, idf: np.ndarray,
                                    alpha: float = 0.55, beta: float = 0.50) -> np.ndarray:
    """Exact offline query-free TEPF-v2 composite energy E_t matching token_pruner.hpp."""
    diffs = D - centroids[doc_cids]
    rnorm = np.linalg.norm(diffs, axis=1)
    g = idf[doc_cids] * (1.0 + beta * rnorm)
    G = np.clip(D @ D.T, 0.0, 1.0)
    u = 1.0 / np.maximum((G ** 4).sum(axis=1), 1e-6)
    return (u ** alpha) * (np.maximum(g, 1e-6) ** (1.0 - alpha))


def run_energy_probe():
    out = {}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for ds_name, K in [("beir_scifact", 4096), ("beir_nfcorpus", 2048), ("beir_arguana", 4096), ("vidore_colsmol", 4096)]:
        ds_dir = EMB_DIR / ds_name
        meta = json.loads((ds_dir / "meta.json").read_text(encoding="utf-8"))
        doc_embs = np.load(ds_dir / "doc_embs.npy")
        doc_lens = np.load(ds_dir / "doc_lengths.npy")
        q_embs = np.load(ds_dir / "query_embs.npy").astype(np.float32)
        q_lens = np.load(ds_dir / "query_lengths.npy") if (ds_dir / "query_lengths.npy").exists() else None
        qrels = meta["qrels"]
        N = len(doc_lens)
        offsets = np.zeros(N + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(doc_lens)
        K_eff = min(K, max(64, int(len(doc_embs) // 32)))
        centroids, cids = get_or_train_centroids_fast(ds_dir, doc_embs, K_eff)
        counts = np.bincount(cids, minlength=K_eff).astype(np.float64)
        idf = np.log1p(len(doc_embs) / (counts + 1.0)).astype(np.float32)

        # Exact Top-20 retrieval via C++ ExactFP16Index to identify exposed docs (fast!)
        ex = CppBaseline("exact")
        ex.build(doc_embs, doc_lens)
        top20_ids, _, _ = ex.search(q_embs, q_lens, topk=20, num_threads=8)
        ex.close()

        # Also include all qrel positive docs so relevant documents are always covered!
        doc_hits = [np.zeros(int(L), dtype=np.int64) for L in doc_lens]
        doc_exposures = np.zeros(N, dtype=np.int64)

        for qi in range(len(q_embs)):
            ql = int(q_lens[qi]) if q_lens is not None else q_embs.shape[1]
            Q = q_embs[qi, :ql]  # [ql, 128]
            eval_docs = set(int(d) for d in top20_ids[qi] if int(d) >= 0)
            if str(qi) in qrels:
                for dk, rel in qrels[str(qi)].items():
                    if int(rel) > 0:
                        eval_docs.add(int(dk))
            for di in eval_docs:
                doc_exposures[di] += 1
                a, z = int(offsets[di]), int(offsets[di + 1])
                D = doc_embs[a:z].astype(np.float32)
                winners = np.argmax(Q @ D.T, axis=1)
                np.add.at(doc_hits[di], winners, 1)

        # Compute offline TEPF-v2 energy E_t for every exposed document (strictly query-free!)
        raw_hits_all = []
        norm_hits_all = []
        offline_e_all = []
        # Also per-document top-rho offline energy capture (realistic deployment: prune each doc independently!)
        rhos = [0.10, 0.20, 0.25, 0.30, 0.35, 0.50, 0.70, 1.00]
        per_doc_tepf_hits = {r: 0.0 for r in rhos}
        per_doc_rand_hits = {r: 0.0 for r in rhos}
        per_doc_oracle_hits = {r: 0.0 for r in rhos}
        total_norm_hit_mass = 0.0
        rng = np.random.default_rng(2027)

        for di in range(N):
            exp_cnt = int(doc_exposures[di])
            if exp_cnt == 0:
                continue
            a, z = int(offsets[di]), int(offsets[di + 1])
            L = z - a
            D = doc_embs[a:z].astype(np.float32)
            E = compute_offline_tepf_energy_doc(D, cids[a:z], centroids, idf)
            h_raw = doc_hits[di].astype(np.float64)
            h_norm = h_raw / exp_cnt  # exposure-normalized hits per query appearance!
            raw_hits_all.append(h_raw)
            norm_hits_all.append(h_norm)
            offline_e_all.append(E)

            total_norm_hit_mass += h_norm.sum()
            ord_e = np.argsort(-E)
            ord_o = np.argsort(-h_norm)
            ord_r = rng.permutation(L)
            for r in rhos:
                k = max(min(4, L), min(L, int(math.ceil(L * r))))
                per_doc_tepf_hits[r] += h_norm[ord_e[:k]].sum()
                per_doc_oracle_hits[r] += h_norm[ord_o[:k]].sum()
                per_doc_rand_hits[r] += h_norm[ord_r[:k]].sum()

        raw_cat = np.concatenate(raw_hits_all)
        norm_cat = np.concatenate(norm_hits_all)
        e_cat = np.concatenate(offline_e_all)

        # Exposure-normalized Lorenz curve (ex-post sorted ascending)
        xs = np.linspace(0.0, 1.0, 21)
        norm_sorted = np.sort(norm_cat)
        norm_cum = np.cumsum(norm_sorted) / max(norm_sorted.sum(), 1e-12)
        norm_lorenz_y = [float(norm_cum[min(len(norm_cum) - 1, int(x * (len(norm_cum) - 1)))]) if x > 0 else 0.0 for x in xs]

        # Global offline-energy-ascending Lorenz (lowest offline E_t -> highest E_t)
        e_asc = np.argsort(e_cat)
        e_norm_cum = np.cumsum(norm_cat[e_asc]) / max(norm_cat.sum(), 1e-12)
        e_lorenz_y = [float(e_norm_cum[min(len(e_norm_cum) - 1, int(x * (len(e_norm_cum) - 1)))]) if x > 0 else 0.0 for x in xs]

        entry = {
            "num_exposed_docs": int((doc_exposures > 0).sum()),
            "num_exposed_tokens": int(len(raw_cat)),
            "frac_zero_hits_exposed": round(float((raw_cat == 0).mean()), 4),
            "exp_norm_bot65_expost": round(norm_lorenz_y[13], 4),
            "exp_norm_bot65_offline_energy": round(e_lorenz_y[13], 4),
            "lorenz_x": [round(float(x), 2) for x in xs],
            "exp_norm_expost_lorenz_y": [round(v, 4) for v in norm_lorenz_y],
            "exp_norm_offline_energy_lorenz_y": [round(v, 4) for v in e_lorenz_y],
            "per_doc_hit_capture_top_rho": {
                str(r): {
                    "tepf_offline_energy": round(per_doc_tepf_hits[r] / max(total_norm_hit_mass, 1e-12), 4),
                    "random": round(per_doc_rand_hits[r] / max(total_norm_hit_mass, 1e-12), 4),
                    "expost_oracle": round(per_doc_oracle_hits[r] / max(total_norm_hit_mass, 1e-12), 4),
                }
                for r in rhos
            },
        }
        print(f"[Energy Probe {ds_name:14s}] exposed_docs={entry['num_exposed_docs']} zero_hit={entry['frac_zero_hits_exposed']:.3f} | "
              f"bot65 ex-post={entry['exp_norm_bot65_expost']:.3f}, offline-E={entry['exp_norm_bot65_offline_energy']:.3f} | "
              f"top-35% capture: TEPF-E={entry['per_doc_hit_capture_top_rho']['0.35']['tepf_offline_energy']:.3f} "
              f"vs Rand={entry['per_doc_hit_capture_top_rho']['0.35']['random']:.3f} "
              f"(Oracle={entry['per_doc_hit_capture_top_rho']['0.35']['expost_oracle']:.3f})", flush=True)
        out[ds_name] = entry

    # Rare-entity / numeric query slice on FiQA (using texts.json!)
    fiqa_dir = EMB_DIR / "beir_fiqa"
    texts = json.loads((fiqa_dir / "texts.json").read_text(encoding="utf-8"))
    meta_f = json.loads((fiqa_dir / "meta.json").read_text(encoding="utf-8"))
    doc_embs = np.load(fiqa_dir / "doc_embs.npy")
    doc_lens = np.load(fiqa_dir / "doc_lengths.npy")
    q_embs = np.load(fiqa_dir / "query_embs.npy").astype(np.float32)
    centroids, cids = get_or_train_centroids_fast(fiqa_dir, doc_embs, 8192)
    bc_h = BitColEngine()
    bc_h.build_streaming(doc_embs, doc_lens, centroids, cids, shard_docs=25_000, keep_ratio=0.30, prune_method=0, enable_wht=True, tier2_fraction=0.15, num_threads=8)
    ids_bc, _, _ = bc_h.search(q_embs, topk=100, nprobe=24, ncandidates=512, enable_early_stop=True, num_threads=8)
    bc_h.close()
    ex = CppBaseline("exact")
    ex.build(doc_embs, doc_lens)
    ids_ex, _, _ = ex.search(q_embs, topk=100, num_threads=8)
    ex.close()
    pl = CppBaseline("plaid")
    pl.build(doc_embs, doc_lens, centroids, cids)
    ids_pl, _, _ = pl.search(q_embs, topk=100, nprobe=24, ncandidates=512, num_threads=8, profile_plaid=False)
    pl.close()

    qids, nd_bc = per_query_ndcg10(ids_bc, meta_f["qrels"])
    _, nd_ex = per_query_ndcg10(ids_ex, meta_f["qrels"])
    _, nd_pl = per_query_ndcg10(ids_pl, meta_f["qrels"])
    # Identify queries with numbers, percentages, dollar amounts, or uppercase acronyms (e.g., 401k, IRA, ETF, S&P, %)
    num_ent_mask = np.array([bool(re.search(r"(\d|\$|%|\b[A-Z]{2,5}\b)", texts["query_texts"][qi])) for qi in qids])
    out["fiqa_entity_numeric_slice"] = {
        "total_queries": int(len(qids)),
        "entity_numeric_queries": int(num_ent_mask.sum()),
        "other_queries": int((~num_ent_mask).sum()),
        "entity_numeric_ndcg10": {
            "Exact_FP16": round(float(nd_ex[num_ent_mask].mean()), 4),
            "PLAID_2bit": round(float(nd_pl[num_ent_mask].mean()), 4),
            "BitCol_Hybrid12": round(float(nd_bc[num_ent_mask].mean()), 4),
            "BitCol_retention_vs_Exact": round(float(nd_bc[num_ent_mask].mean() / max(nd_ex[num_ent_mask].mean(), 1e-9)), 4),
        },
        "other_queries_ndcg10": {
            "Exact_FP16": round(float(nd_ex[~num_ent_mask].mean()), 4),
            "PLAID_2bit": round(float(nd_pl[~num_ent_mask].mean()), 4),
            "BitCol_Hybrid12": round(float(nd_bc[~num_ent_mask].mean()), 4),
            "BitCol_retention_vs_Exact": round(float(nd_bc[~num_ent_mask].mean() / max(nd_ex[~num_ent_mask].mean(), 1e-9)), 4),
        },
    }
    print("[FiQA Entity/Numeric Slice]", json.dumps(out["fiqa_entity_numeric_slice"], indent=2), flush=True)

    p = RES_DIR / "offline_energy_probe.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {p}", flush=True)


# ---------------------------------------------------------------------------
# PART 4: MS MARCO Real Process RSS (Steady-State 1T/8T & Build Peak) + Equal-Depth PLAID
# ---------------------------------------------------------------------------
def run_rss_scalability_v2():
    ds_dir = EMB_DIR / "msmarco_500k"
    meta = json.loads((ds_dir / "meta.json").read_text(encoding="utf-8"))
    N_total = int(meta["num_docs"])
    emb_path = ds_dir / "doc_embs.npy"
    doc_lens_all = np.load(ds_dir / "doc_lengths.npy")
    q_embs = np.load(ds_dir / "query_embs.npy").astype(np.float32)
    qrels_all = meta["qrels"]
    offsets_all = np.zeros(N_total + 1, dtype=np.int64)
    offsets_all[1:] = np.cumsum(doc_lens_all)

    def load_docs_slice(oids: np.ndarray) -> np.ndarray:
        """Load selected document FP16 embeddings and immediately close mmap so file pages do not inflate serving RSS."""
        tot = int(doc_lens_all[oids].sum())
        buf = np.empty((tot, 128), dtype=np.float16)
        mm = np.load(emb_path, mmap_mode="r")
        pos = 0
        for oid in oids:
            a, z = int(offsets_all[oid]), int(offsets_all[oid + 1])
            buf[pos:pos + (z - a)] = mm[a:z]
            pos += (z - a)
        if getattr(mm, "_mmap", None) is not None:
            mm._mmap.close()
        del mm
        return buf

    # Fixed-positive prefix permutation (explicitly disclosed in paper!)
    pos_docs = sorted({int(dk) for qv in qrels_all.values() for dk in qv.keys()})
    pos_set = set(pos_docs)
    other_docs = [i for i in range(N_total) if i not in pos_set]
    perm = np.array(pos_docs + other_docs, dtype=np.int32)
    inv_perm = np.empty(N_total, dtype=np.int32)
    inv_perm[perm] = np.arange(N_total, dtype=np.int32)
    qrels_reindexed = {qk: {str(int(inv_perm[int(dk)])): int(rel) for dk, rel in qv.items()} for qk, qv in qrels_all.items()}

    K = 8192
    centroids = np.load(ds_dir / f"centroids_K{K}.npy")
    proc = psutil.Process()

    def rss_mib() -> float:
        return proc.memory_info().rss / (1024 ** 2)

    scales = [50_000, 100_000, 250_000, 500_000]
    scale_out = {}
    thread_out = {}

    for N_sub in scales:
        gc.collect()
        rss_base = rss_mib()
        sub_orig_ids = perm[:N_sub]
        sub_lens = doc_lens_all[sub_orig_ids].astype(np.int32)
        tot_tok = int(sub_lens.sum())
        raw_fp16_mib = tot_tok * 128 * 2 / (1024 ** 2)

        print(f"\n=== MS MARCO RSS V2: N={N_sub:,} (base RSS={rss_base:.1f} MiB) ===", flush=True)
        bc = BitColEngine()
        t_bld0 = time.perf_counter()
        peak_build_rss = rss_base

        # Compute global IDF from first shard (up to 50K docs)
        sample_embs = load_docs_slice(sub_orig_ids[:min(50_000, N_sub)])
        s_tok_cnt = int(sample_embs.shape[0])
        peak_build_rss = max(peak_build_rss, rss_mib())
        Is = gpu_assign_centroids(sample_embs, centroids)
        counts = np.bincount(Is, minlength=K).astype(np.float64)
        idf = np.log1p(s_tok_cnt / (counts + 1.0)).astype(np.float32)
        del sample_embs, Is; gc.collect()
        print(f"    [IDF] computed in {time.perf_counter()-t_bld0:.2f}s (RSS={rss_mib():.1f}MiB)", flush=True)

        a_cen, p_cen = _as_f32_ptr(centroids)
        a_idf, p_idf = _as_f32_ptr(idf)
        builder = bc.lib.bitcol_stream_begin(p_cen, K, p_idf, 0.30, 0, 1, 0, 0.15)
        for s in range(0, N_sub, 100_000):
            e = min(N_sub, s + 100_000)
            sh_ids = sub_orig_ids[s:e]
            sh_lens = sub_lens[s:e]
            sh_embs = load_docs_slice(sh_ids)
            sh_cids = gpu_assign_centroids(sh_embs, centroids)
            peak_build_rss = max(peak_build_rss, rss_mib())
            ae, pe = _as_u16_ptr(sh_embs)
            al, pl_ptr = _as_i32_ptr(sh_lens)
            ac, pc = _as_i32_ptr(sh_cids)
            bc.lib.bitcol_stream_add_shard(builder, pe, pl_ptr, int(e - s), pc, 8)
            peak_build_rss = max(peak_build_rss, rss_mib())
            print(f"    [shard {s}..{e}] added at t={time.perf_counter()-t_bld0:.2f}s (RSS={rss_mib():.1f}MiB peak={peak_build_rss:.1f}MiB)", flush=True)
            del sh_embs, sh_cids; gc.collect()
        bc.handle = bc.lib.bitcol_stream_finish(builder, ctypes.byref(bc.mem_info))
        bc.mem_info.build_time_sec = time.perf_counter() - t_bld0
        peak_build_rss = max(peak_build_rss, rss_mib())
        bm = bc.memory_dict()
        gc.collect()
        rss_post_index = rss_mib()
        print(f"    [build done] {bm['build_time_sec']:.2f}s idx={bm['total_mb']:.2f}MiB (RSS={rss_post_index:.1f}MiB)", flush=True)

        nc = 512 if N_sub <= 250_000 else 1024
        nprobe = 24
        # Steady-state 1T Top-10 & Top-100
        ids10_1t, sc10_1t, st10_1t = timed_runs_multi(lambda warmup: bc.search(q_embs[:64] if warmup else q_embs, topk=10, nprobe=nprobe, ncandidates=nc, enable_early_stop=True, num_threads=1), n_runs=3)
        rss_1t = rss_mib()
        ids100_1t, _, st100_1t = timed_runs_multi(lambda warmup: bc.search(q_embs[:64] if warmup else q_embs, topk=100, nprobe=nprobe, ncandidates=nc, enable_early_stop=True, num_threads=1), n_runs=3)
        # Steady-state 8T Top-10
        _, _, st10_8t = timed_runs_multi(lambda warmup: bc.search(q_embs[:64] if warmup else q_embs, topk=10, nprobe=nprobe, ncandidates=nc, enable_early_stop=True, num_threads=8), n_runs=3)
        rss_8t = rss_mib()

        # Verify Thm 1 exactness at 500K!
        ids10_no, sc10_no, _ = bc.search(q_embs, topk=10, nprobe=nprobe, ncandidates=nc, enable_early_stop=False, num_threads=8)
        eq_check = verify_thm1_4metrics(ids10_1t, sc10_1t, ids10_no, sc10_no)

        acc = evaluate_rankings(ids100_1t, qrels_reindexed, ks=(10, 100))
        ws_1t_mib = (N_sub * 12 + 32 * K * 4 + min(N_sub, 65536) * 4) / (1024 ** 2)
        ws_8t_mib = 8.0 * ws_1t_mib

        entry = {
            "num_docs": N_sub, "total_tokens": tot_tok, "raw_fp16_mib": round(raw_fp16_mib, 2),
            "eval_protocol": "fixed_positive_prefix_1000q_1063pos",
            "BitCol_Hybrid12": {
                **acc,
                "index_mib": round(bm["total_mb"], 2),
                "bytes_per_doc_ex_centroids": round((bm["total_mb"] * 1024**2 - K * 128 * 4) / N_sub, 2),
                "workspace_1t_mib": round(ws_1t_mib, 2),
                "workspace_8t_mib": round(ws_8t_mib, 2),
                "rss_base_mib": round(rss_base, 1),
                "rss_post_index_mib": round(rss_post_index, 1),
                "rss_1t_mib": round(rss_1t, 1),
                "rss_8t_mib": round(rss_8t, 1),
                "build_peak_rss_mib": round(peak_build_rss, 1),
                "build_time_sec": round(bm["build_time_sec"], 2),
                "compression_vs_fp16": round(raw_fp16_mib / bm["total_mb"], 2),
                "qps_1t_top10": st10_1t["qps"], "p50_1t_top10": st10_1t["p50_ms"], "p99_1t_top10": st10_1t["p99_ms"],
                "qps_1t_top100": st100_1t["qps"], "p50_1t_top100": st100_1t["p50_ms"], "p99_1t_top100": st100_1t["p99_ms"],
                "qps_8t_top10": st10_8t["qps"], "p50_8t_top10": st10_8t["p50_ms"], "p99_8t_top10": st10_8t["p99_ms"],
                "qtok_skip_top10": round(st10_1t["total_qtok_skip_rate"], 4),
                "thm1_top10_check": eq_check,
                "mem_breakdown_mib": {k: round(v, 3) if isinstance(v, float) else v for k, v in bm.items()},
            },
        }
        print(f"  [BitCol N={N_sub:6d}] idx={bm['total_mb']:.2f}MiB ws1T={ws_1t_mib:.1f}MiB ws8T={ws_8t_mib:.1f}MiB "
              f"RSS(1T/8T/bldPeak)={rss_1t:.0f}/{rss_8t:.0f}/{peak_build_rss:.0f}MiB | "
              f"1T Top10={st10_1t['qps']:.1f}QPS (P99={st10_1t['p99_ms']:.2f}ms) Top100={st100_1t['qps']:.1f}QPS | "
              f"8T={st10_8t['qps']:.1f}QPS | Thm1 ord_mm={eq_check['ordered_mismatches']} diff={eq_check['max_abs_score_diff']:.2e}", flush=True)

        # Multi-core thread sweep at 500K
        if N_sub == 500_000:
            for nt in [1, 2, 4, 8, 12, 16]:
                _, _, st_nt = timed_runs_multi(lambda warmup: bc.search(q_embs[:64] if warmup else q_embs, topk=10, nprobe=nprobe, ncandidates=nc, enable_early_stop=True, num_threads=nt), n_runs=3)
                thread_out[str(nt)] = {
                    "threads": nt, "qps": st_nt["qps"], "p50_ms": st_nt["p50_ms"], "p99_ms": st_nt["p99_ms"],
                    "speedup_vs_1t": round(st_nt["qps"] / max(st10_1t["qps"], 1e-9), 2),
                }
                print(f"    [500K {nt:2d}T] QPS={st_nt['qps']:.1f} ({thread_out[str(nt)]['speedup_vs_1t']:.2f}x) P50={st_nt['p50_ms']:.2f}ms P99={st_nt['p99_ms']:.2f}ms", flush=True)
        bc.close(); gc.collect()

        # Equal-depth PLAID (profile_plaid=False!) at 50K & 100K
        if N_sub <= 100_000:
            sub_embs = load_docs_slice(sub_orig_ids)
            sub_cids = gpu_assign_centroids(sub_embs, centroids)
            pl = CppBaseline("plaid")
            pm = pl.build(sub_embs, sub_lens, centroids, sub_cids)
            ids_p10, _, st_p10 = timed_runs_multi(lambda warmup: pl.search(q_embs[:64] if warmup else q_embs, topk=10, nprobe=nprobe, ncandidates=nc, num_threads=1, profile_plaid=False), n_runs=3)
            _, _, st_p100 = timed_runs_multi(lambda warmup: pl.search(q_embs[:64] if warmup else q_embs, topk=100, nprobe=nprobe, ncandidates=nc, num_threads=1, profile_plaid=False), n_runs=3)
            _, _, st_p8 = timed_runs_multi(lambda warmup: pl.search(q_embs[:64] if warmup else q_embs, topk=10, nprobe=nprobe, ncandidates=nc, num_threads=8, profile_plaid=False), n_runs=3)
            pacc = evaluate_rankings(ids_p10, qrels_reindexed, ks=(10,))
            entry["PLAID_2bit"] = {
                **pacc, "index_mib": round(pm["total_mb"], 2), "build_time_sec": round(pm["build_time_sec"], 2),
                "qps_1t_top10": st_p10["qps"], "p99_1t_top10": st_p10["p99_ms"],
                "qps_1t_top100": st_p100["qps"], "p99_1t_top100": st_p100["p99_ms"],
                "qps_8t_top10": st_p8["qps"],
            }
            print(f"  [PLAID  N={N_sub:6d}] idx={pm['total_mb']:.2f}MiB 1T Top10={st_p10['qps']:.1f}QPS Top100={st_p100['qps']:.1f}QPS 8T={st_p8['qps']:.1f}QPS", flush=True)
            pl.close(); del sub_embs, sub_cids; gc.collect()

        scale_out[str(N_sub)] = entry

    # Exact structural model at 8.84M passages (K_c = 65,536, natively supported by fixed uint16 tail-masked engine!)
    N_full = 8_841_823
    bpd_500k = scale_out["500000"]["BitCol_Hybrid12"]["bytes_per_doc_ex_centroids"]
    avg_tok = scale_out["500000"]["total_tokens"] / 500_000.0
    cen_65k_gib = (65536 * 128 * 4) / (1024 ** 3)  # 0.03125 GiB = 32 MiB
    idx_gib = (N_full * bpd_500k) / (1024 ** 3) + cen_65k_gib
    # Sensitivity interval: at K_c=65,536, fewer intra-doc centroid collisions slightly raise dedup IVF postings
    # (from ~19.6 unique cids/doc at K=8192 up to worst-case L'=20.7 unique cids/doc -> +4.4 B/doc = +0.036 GiB!)
    ivf_delta_max_gib = (N_full * 4.5) / (1024 ** 3)
    ws_1t_full_gib = (N_full * 12 + 32 * 65536 * 4 + 65536 * 4) / (1024 ** 3)
    ws_8t_full_gib = 8.0 * ws_1t_full_gib
    shard_100k_raw_gib = (100_000 * avg_tok * 128 * 2) / (1024 ** 3)

    proj = {
        "N_docs": N_full,
        "K_centroids": 65536,
        "avg_tokens_per_doc": round(avg_tok, 2),
        "bytes_per_doc_ref_500k": bpd_500k,
        "BitCol_index_gib": round(idx_gib, 2),
        "BitCol_index_sensitivity_gib": [round(idx_gib, 2), round(idx_gib + ivf_delta_max_gib, 2)],
        "BitCol_workspace_1t_gib": round(ws_1t_full_gib, 3),
        "BitCol_workspace_8t_gib": round(ws_8t_full_gib, 3),
        "BitCol_serving_1t_est_gib": round(idx_gib + ws_1t_full_gib, 2),
        "BitCol_serving_8t_est_gib": round(idx_gib + ws_8t_full_gib, 2),
        "BitCol_build_peak_est_gib_100k_shard": round(idx_gib + shard_100k_raw_gib, 2),
        "PLAID_2bit_index_gib": round((N_full * avg_tok * 41.0 + 65536 * 128 * 4) / (1024 ** 3), 2),
        "MV_IVF_SQ8_index_gib": round((N_full * avg_tok * 136.0 + 65536 * 128 * 4) / (1024 ** 3), 2),
        "MV_IVF_FP16_index_gib": round((N_full * avg_tok * 260.0 + 65536 * 128 * 4) / (1024 ** 3), 2),
        "Exact_FP16_index_gib": round((N_full * avg_tok * 256.0) / (1024 ** 3), 2),
        "SingleVec_BGE_HNSW_index_gib": round((N_full * (768 * 4 + 32 * 2 * 4 + 16)) / (1024 ** 3), 2),
    }
    print("\n=== 8.84M Structural Estimate (GiB, binary 2^30) ===", json.dumps(proj, indent=2), flush=True)

    p = RES_DIR / "scalability_rss_v2.json"
    p.write_text(json.dumps({"scales": scale_out, "thread_scaling_500k": thread_out, "full_8_84m_structural_estimate_gib": proj}, indent=2), encoding="utf-8")
    print(f"Saved {p}", flush=True)


# ---------------------------------------------------------------------------
# PART 5: E2E RAG Re-Run with Honest Lexical Grounding (CLG), 95% CIs & Split Latencies
# ---------------------------------------------------------------------------
STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "will", "would", "could", "should", "may", "might", "can", "to", "of",
    "in", "for", "on", "with", "at", "by", "from", "as", "into", "about", "that", "this", "it",
    "its", "they", "them", "their", "you", "your", "we", "our", "or", "and", "but", "if", "not",
    "no", "so", "than", "then", "there", "here", "what", "which", "who", "when", "where", "how",
}


def tokenize_content(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 2 and t not in STOPWORDS]


def token_f1(pred: str, ref: str) -> float:
    p_toks, r_toks = tokenize_content(pred), tokenize_content(ref)
    if not p_toks or not r_toks:
        return 0.0
    common = sum((Counter(p_toks) & Counter(r_toks)).values())
    if common == 0:
        return 0.0
    prec, rec = common / len(p_toks), common / len(r_toks)
    return 2.0 * prec * rec / (prec + rec)


def run_rag_v2():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    d_dir = EMB_DIR / "beir_fiqa"
    meta = json.loads((d_dir / "meta.json").read_text(encoding="utf-8"))
    texts = json.loads((d_dir / "texts.json").read_text(encoding="utf-8"))
    doc_texts, query_texts, qrels = texts["doc_texts"], texts["query_texts"], meta["qrels"]

    doc_embs = np.load(d_dir / "doc_embs.npy")
    doc_lens = np.load(d_dir / "doc_lengths.npy")
    q_embs = np.load(d_dir / "query_embs.npy").astype(np.float32)
    bge_d = np.load(d_dir / "bge_doc_embs.npy")
    bge_q = np.load(d_dir / "bge_query_embs.npy")

    rng = np.random.default_rng(2027)
    n_q = 80
    q_idx = np.sort(rng.choice(len(query_texts), size=n_q, replace=False))
    centroids, cids = get_or_train_centroids_fast(d_dir, doc_embs, 8192)
    sub_q, sub_bq = q_embs[q_idx], bge_q[q_idx]
    sub_qrels = {str(ni): qrels[str(int(oi))] for ni, oi in enumerate(q_idx)}

    systems = {}
    # 1. BGE-HNSW (Top-10, 1T)
    sv = SingleVectorHNSWBaseline(); bm = sv.build(bge_d)
    sv.search(bge_q[:32], topk=10, ef_search=128, num_threads=1)
    bids, _, bst = sv.search(sub_bq, topk=10, ef_search=128, num_threads=1)
    systems["Single-Vec HNSW (BGE)"] = (bids, bm["total_mb"], bst["p99_ms"]); del sv
    # 2. MUVERA (Top-10, 1T)
    muv = MUVERABaseline(n_reps=4, k_sim=4, d_proj=16); mm = muv.build(doc_embs, doc_lens)
    muv.search(q_embs[:32], topk=10, ef_search=128, num_threads=1)
    mids, _, mst = muv.search(sub_q, topk=10, ef_search=128, num_threads=1)
    systems["MUVERA (FDE-1024)"] = (mids, mm["total_mb"], mst["p99_ms"]); del muv
    # 3. PLAID (Top-10, 1T, profile_plaid=False!)
    pl = CppBaseline("plaid"); pm = pl.build(doc_embs, doc_lens, centroids, cids)
    pl.search(q_embs[:32], topk=10, nprobe=24, ncandidates=512, num_threads=1, profile_plaid=False)
    pids, _, pst = pl.search(sub_q, topk=10, nprobe=24, ncandidates=512, num_threads=1, profile_plaid=False)
    systems["PLAID (2-bit)"] = (pids, pm["total_mb"], pst["p99_ms"]); pl.close()
    # 4. Exact FP16 (Top-10, 8T)
    ex = CppBaseline("exact"); em = ex.build(doc_embs, doc_lens)
    eids, _, est = ex.search(sub_q, topk=10, num_threads=8)
    systems["Exact FP16 ColBERTv2"] = (eids, em["total_mb"], est["p99_ms"]); ex.close()
    # 5. BitCol-Engine P0-fixed (Top-10, 1T)
    bc = BitColEngine()
    bcm = bc.build(doc_embs, doc_lens, centroids, cids, keep_ratio=0.30, prune_method=0, enable_wht=True, tier2_fraction=0.15, num_threads=8)
    bc.search(q_embs[:32], topk=10, nprobe=24, ncandidates=512, enable_early_stop=True, num_threads=1)
    bcids, _, bcst = bc.search(sub_q, topk=10, nprobe=24, ncandidates=512, enable_early_stop=True, num_threads=1)
    systems["BitCol-Engine (Ours)"] = (bcids, bcm["total_mb"], bcst["p99_ms"]); bc.close()

    del doc_embs, doc_lens, bge_d, cids; gc.collect()

    model_id = "Qwen/Qwen3-1.7B"
    tok = AutoTokenizer.from_pretrained(model_id)
    llm = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="cuda").eval()

    results = {}
    per_q_clg: Dict[str, np.ndarray] = {}
    per_q_f1: Dict[str, np.ndarray] = {}
    per_q_r3: Dict[str, np.ndarray] = {}

    for sys_name, (top_ids, ram_mib, ret_p99) in systems.items():
        ret_m = evaluate_rankings(top_ids, sub_qrels, ks=(3, 5, 10))
        f1s, clgs, r3s, gen_ms_list = [], [], [], []
        for i in range(n_q):
            orig_qi = int(q_idx[i])
            question = query_texts[orig_qi]
            ctxs = [doc_texts[int(did)][:600] for did in top_ids[i, :3] if int(did) >= 0]
            gold_ids = [int(k) for k in qrels[str(orig_qi)].keys()]
            gold_refs = [doc_texts[gid] for gid in gold_ids]
            r3s.append(sum(1 for did in top_ids[i, :3] if int(did) in set(gold_ids)) / max(1, len(gold_ids)))

            ctx_str = "\n".join([f"[{j+1}] {c}" for j, c in enumerate(ctxs)])
            messages = [
                {"role": "system", "content": "You are a concise financial QA assistant. Answer the question in 2-3 sentences using ONLY facts from the provided passages."},
                {"role": "user", "content": f"Passages:\n{ctx_str}\n\nQuestion: {question}\nConcise Answer:"},
            ]
            prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            inp = tok(prompt, return_tensors="pt", truncation=True, max_length=1536).to("cuda")
            tg0 = time.perf_counter()
            with torch.inference_mode():
                out_toks = llm.generate(**inp, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id)
            gen_ms_list.append((time.perf_counter() - tg0) * 1000.0)
            gen_txt = tok.decode(out_toks[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()

            pred_toks = tokenize_content(gen_txt)
            ctx_set = set(tokenize_content(" ".join(ctxs)))
            f1s.append(max((token_f1(gen_txt, g) for g in gold_refs), default=0.0))
            clgs.append((sum(1 for t in pred_toks if t in ctx_set) / len(pred_toks)) if pred_toks else 0.0)

        a_f1, a_clg, a_r3 = np.array(f1s), np.array(clgs), np.array(r3s)
        per_q_f1[sys_name], per_q_clg[sys_name], per_q_r3[sys_name] = a_f1, a_clg, a_r3
        results[sys_name] = {
            "ram_mib": round(ram_mib, 2),
            "ret_p99_ms": round(ret_p99, 2),
            "gen_mean_ms": round(float(np.mean(gen_ms_list)), 1),
            "gen_p99_ms": round(float(np.percentile(gen_ms_list, 99)), 1),
            "NDCG@10": round(ret_m["NDCG@10"], 4),
            "Context_Recall@3": bootstrap_ci(a_r3),
            "Context_Recall@5": round(ret_m["Recall@5"], 4),
            "Answer_Token_F1": bootstrap_ci(a_f1),
            "Context_Lexical_Grounding": bootstrap_ci(a_clg),
            "Unmatched_Token_Ratio": round(1.0 - float(a_clg.mean()), 4),
            "num_queries": n_q,
        }
        print(f"  [RAG V2 {sys_name:22s}] RAM={ram_mib:6.1f}MiB RetP99={ret_p99:6.2f}ms GenMean={results[sys_name]['gen_mean_ms']:.0f}ms "
              f"CtxR@3={a_r3.mean():.4f} F1={a_f1.mean():.4f} CLG={a_clg.mean():.4f} [{results[sys_name]['Context_Lexical_Grounding']['ci95_lo']:.4f},{results[sys_name]['Context_Lexical_Grounding']['ci95_hi']:.4f}]", flush=True)

    paired = {
        "BitCol_vs_Exact_CLG": paired_bootstrap_diff(per_q_clg["BitCol-Engine (Ours)"], per_q_clg["Exact FP16 ColBERTv2"]),
        "BitCol_vs_PLAID_CLG": paired_bootstrap_diff(per_q_clg["BitCol-Engine (Ours)"], per_q_clg["PLAID (2-bit)"]),
        "BitCol_vs_PLAID_F1": paired_bootstrap_diff(per_q_f1["BitCol-Engine (Ours)"], per_q_f1["PLAID (2-bit)"]),
        "BitCol_vs_PLAID_CtxR3": paired_bootstrap_diff(per_q_r3["BitCol-Engine (Ours)"], per_q_r3["PLAID (2-bit)"]),
    }
    print("  [RAG Paired CIs]", json.dumps(paired, indent=2), flush=True)
    p = RES_DIR / "e2e_rag_fiqa_v2.json"
    p.write_text(json.dumps({"systems": results, "paired_bootstrap_diffs": paired}, indent=2), encoding="utf-8")
    print(f"Saved {p}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["main", "ablations", "energy", "rss", "rag", "all"], required=True)
    args = ap.parse_args()
    if args.part in ("main", "all"):
        run_main_v2()
    if args.part in ("ablations", "all"):
        run_ablations_v2()
    if args.part in ("energy", "all"):
        run_energy_probe()
    if args.part in ("rss", "all"):
        run_rss_scalability_v2()
    if args.part in ("rag", "all"):
        run_rag_v2()

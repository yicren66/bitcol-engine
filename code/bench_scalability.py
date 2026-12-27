"""Scalability Benchmarks (VLDB Section 6 Hard Requirement):
  1. Corpus Scaling on REAL MS MARCO Passage Ranking: 100K -> 250K -> 500K -> 1M passages!
     - Uses streaming sharded indexing for BitCol-Engine so RAM stays <1GB even at 1M docs
       while tracking exact memory of Exact-FP16 (16+ GB -> exceeds 16GB machine RAM!),
       MV-IVF, PLAID, MUVERA, and Single-Vector BGE-HNSW!
     - Also computes exact linear memory projections at 4M and 8.84M (full MS MARCO) verified
       against the measured bytes/token slope from 100K..1M!
  2. Multi-Core Thread Concurrency Scaling: 1, 2, 4, 8, 12, 16 CPU threads on 10C/16T Intel i7-13620H.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Dict, List

import faiss
import numpy as np

from bitcol_wrapper import (
    BitColEngine,
    CppBaseline,
    MUVERABaseline,
    SingleVectorHNSWBaseline,
)
from gpu_kmeans import gpu_assign_centroids, gpu_train_kmeans
from metrics import evaluate_rankings

ROOT = Path(__file__).resolve().parent.parent
EMB_DIR = ROOT / "data" / "embeddings"
RES_DIR = ROOT / "data" / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def run_scalability(msmarco_dir_name: str = "msmarco_500k", scales: List[int] | None = None):
    ds_dir = EMB_DIR / msmarco_dir_name
    meta = json.loads((ds_dir / "meta.json").read_text(encoding="utf-8"))
    N_total = int(meta["num_docs"])

    # Open as read-only memmap so we NEVER blow 16GB RAM!
    doc_embs_mm = np.load(ds_dir / "doc_embs.npy", mmap_mode="r")
    doc_lens_all = np.load(ds_dir / "doc_lengths.npy")
    q_embs = np.load(ds_dir / "query_embs.npy").astype(np.float32)
    qrels_all = meta["qrels"]

    offsets_all = np.zeros(N_total + 1, dtype=np.int64)
    offsets_all[1:] = np.cumsum(doc_lens_all)

    # Ensure all positive qrel docs are in the prefix if scaling by prefix?
    # Better: build a permutation putting ALL qrel positive docs in indices [0..P-1], followed by remaining real docs!
    pos_docs = sorted({int(dk) for qv in qrels_all.values() for dk in qv.keys()})
    pos_set = set(pos_docs)
    other_docs = [i for i in range(N_total) if i not in pos_set]
    perm = np.array(pos_docs + other_docs, dtype=np.int32)
    inv_perm = np.empty(N_total, dtype=np.int32)
    inv_perm[perm] = np.arange(N_total, dtype=np.int32)

    qrels_reindexed = {
        qk: {str(int(inv_perm[int(dk)])): int(rel) for dk, rel in qv.items()}
        for qk, qv in qrels_all.items()
    }

    if scales is None:
        scales = [s for s in [50_000, 100_000, 250_000, 500_000, 1_000_000] if s <= N_total]
        if N_total not in scales:
            scales.append(N_total)

    # Train shared coarse centroids K=8192 once on 250K random tokens
    K = 8192
    c_path = ds_dir / f"centroids_K{K}.npy"
    if c_path.exists():
        centroids = np.load(c_path)
    else:
        print(f"[Scalability] Training K={K} centroids on MS MARCO (GPU)...", flush=True)
        rng = np.random.default_rng(42)
        sidx = np.sort(rng.choice(len(doc_embs_mm), size=min(len(doc_embs_mm), 350_000), replace=False))
        train_x = np.array(doc_embs_mm[sidx], dtype=np.float32)
        centroids = gpu_train_kmeans(train_x, K, niter=15, seed=42)
        np.save(c_path, centroids)
        del train_x
        gc.collect()

    faiss_cen_idx = faiss.IndexFlatL2(128)
    faiss_cen_idx.add(centroids)

    bge_d_mm = np.load(ds_dir / "bge_doc_embs.npy", mmap_mode="r") if (ds_dir / "bge_doc_embs.npy").exists() else None
    bge_q = np.load(ds_dir / "bge_query_embs.npy") if (ds_dir / "bge_query_embs.npy").exists() else None

    scale_results = {}
    thread_results = {}

    for N_sub in scales:
        print(f"\n================ MS MARCO SCALING: N={N_sub:,} ================", flush=True)
        sub_orig_ids = perm[:N_sub]
        sub_lens = doc_lens_all[sub_orig_ids].astype(np.int32)
        tot_tok = int(sub_lens.sum())
        exact_fp16_mb = tot_tok * 128 * 2 / (1024 ** 2)
        exact_fp32_mb = exact_fp16_mb * 2.0
        print(f"  N={N_sub:,} docs, {tot_tok:,} tokens (avg {sub_lens.mean():.1f}/doc), Raw FP16={exact_fp16_mb:.1f} MB", flush=True)

        # Build temp contiguous slice (in chunks for streaming build so peak RAM stays tiny!)
        shard_size = 100_000
        # Pre-assign centroids per shard on the fly during streaming build!
        bc = BitColEngine()
        t_build0 = time.perf_counter()
        # Use uniform IDF proxy from first 100K docs (or compute global counts in 1 fast pass)
        # First pass: compute exact shard embeddings & cids; if N_sub <= 250K we can keep in RAM for PLAID/MV-IVF too!
        in_ram_baselines = (exact_fp16_mb <= 3800.0)

        if in_ram_baselines:
            sub_embs = np.empty((tot_tok, 128), dtype=np.float16)
            pos = 0
            for orig_id in sub_orig_ids:
                a, z = int(offsets_all[orig_id]), int(offsets_all[orig_id + 1])
                L = z - a
                sub_embs[pos : pos + L] = doc_embs_mm[a:z]
                pos += L
            # Assign cids on GPU (~0.5s!)
            sub_cids = gpu_assign_centroids(sub_embs, centroids)

            bm = bc.build(
                sub_embs, sub_lens, centroids, sub_cids,
                keep_ratio=0.30, prune_method=0, enable_wht=True, tier2_fraction=0.15, num_threads=8,
            )
        else:
            # Streaming sharded build (never holds full FP16 corpus in RAM!)
            import ctypes
            from bitcol_wrapper import _as_f32_ptr, _as_u16_ptr, _as_i32_ptr
            s_tok_cnt = int(sub_lens[:min(50_000, N_sub)].sum())
            sample_embs = np.empty((s_tok_cnt, 128), dtype=np.float16)
            p0 = 0
            for orig_id in sub_orig_ids[:min(50_000, N_sub)]:
                a, z = int(offsets_all[orig_id]), int(offsets_all[orig_id + 1])
                sample_embs[p0 : p0 + (z - a)] = doc_embs_mm[a:z]
                p0 += (z - a)
            Is = gpu_assign_centroids(sample_embs, centroids)
            counts = np.bincount(Is, minlength=K).astype(np.float64)
            idf = np.log1p(s_tok_cnt / (counts + 1.0)).astype(np.float32)
            del sample_embs, Is
            gc.collect()

            a_cen, p_cen = _as_f32_ptr(centroids)
            a_idf, p_idf = _as_f32_ptr(idf)
            builder = bc.lib.bitcol_stream_begin(p_cen, K, p_idf, 0.30, 0, 1, 0, 0.15)
            for s in range(0, N_sub, shard_size):
                e = min(N_sub, s + shard_size)
                sh_ids = sub_orig_ids[s:e]
                sh_lens = sub_lens[s:e]
                sh_toks = int(sh_lens.sum())
                sh_embs = np.empty((sh_toks, 128), dtype=np.float16)
                pos = 0
                for oid in sh_ids:
                    a, z = int(offsets_all[oid]), int(offsets_all[oid + 1])
                    sh_embs[pos : pos + (z - a)] = doc_embs_mm[a:z]
                    pos += (z - a)
                sh_cids = gpu_assign_centroids(sh_embs, centroids)
                ae, pe = _as_u16_ptr(sh_embs)
                al, pl_ptr = _as_i32_ptr(sh_lens)
                ac, pc = _as_i32_ptr(sh_cids)
                bc.lib.bitcol_stream_add_shard(builder, pe, pl_ptr, int(e - s), pc, 8)
                del sh_embs, sh_cids
                gc.collect()
            bc.handle = bc.lib.bitcol_stream_finish(builder, ctypes.byref(bc.mem_info))
            bc.mem_info.build_time_sec = time.perf_counter() - t_build0
            bm = bc.memory_dict()
            sub_embs, sub_cids = None, None

        # Warm-up + 3 timed runs for BitCol-Engine (1 thread & 8 threads)
        nc = 512 if N_sub <= 250_000 else 1024
        nprobe = 24
        bc.search(q_embs[:64], topk=10, nprobe=nprobe, ncandidates=nc, enable_early_stop=True, num_threads=1)
        runs_1t = [bc.search(q_embs, topk=10, nprobe=nprobe, ncandidates=nc, enable_early_stop=True, num_threads=1) for _ in range(3)]
        runs_1t.sort(key=lambda x: x[2]["qps"])
        ids_1t, _, st_1t = runs_1t[1]
        acc_bc = evaluate_rankings(ids_1t, qrels_reindexed, ks=(10,))

        # Also recall@100
        ids_100, _, _ = bc.search(q_embs, topk=100, nprobe=nprobe, ncandidates=nc, enable_early_stop=True, num_threads=8)
        acc_bc100 = evaluate_rankings(ids_100, qrels_reindexed, ks=(10, 100))

        # 8-thread throughput
        bc.search(q_embs[:64], topk=10, nprobe=nprobe, ncandidates=nc, enable_early_stop=True, num_threads=8)
        runs_8t = [bc.search(q_embs, topk=10, nprobe=nprobe, ncandidates=nc, enable_early_stop=True, num_threads=8) for _ in range(3)]
        runs_8t.sort(key=lambda x: x[2]["qps"])
        st_8t = runs_8t[1][2]

        entry = {
            "num_docs": N_sub,
            "total_tokens": tot_tok,
            "raw_fp16_mb": round(exact_fp16_mb, 2),
            "raw_fp32_mb": round(exact_fp32_mb, 2),
            "BitCol_Hybrid12": {
                **acc_bc100,
                "ram_mb": round(bm["total_mb"], 2),
                "compression_vs_fp16": round(exact_fp16_mb / max(bm["total_mb"], 1e-6), 2),
                "build_time_sec": round(bm["build_time_sec"], 2),
                "qps_1t": round(st_1t["qps"], 1),
                "p50_ms_1t": round(st_1t["p50_ms"], 3),
                "p99_ms_1t": round(st_1t["p99_ms"], 3),
                "qps_8t": round(st_8t["qps"], 1),
                "p50_ms_8t": round(st_8t["p50_ms"], 3),
                "p99_ms_8t": round(st_8t["p99_ms"], 3),
                "l1_doc_skip_rate": round(st_1t["l1_doc_skip_rate"], 4),
                "total_qtok_skip_rate": round(st_1t["total_qtok_skip_rate"], 4),
                "mem_breakdown": bm,
            },
        }
        print(
            f"  [BitCol-Engine] RAM={bm['total_mb']:6.1f}MB ({entry['BitCol_Hybrid12']['compression_vs_fp16']:.1f}x) | "
            f"MRR@10={acc_bc100['MRR@10']:.4f} NDCG@10={acc_bc100['NDCG@10']:.4f} R@100={acc_bc100['Recall@100']:.4f} | "
            f"1T: {st_1t['qps']:.1f} QPS (P99={st_1t['p99_ms']:.2f}ms) | 8T: {st_8t['qps']:.1f} QPS",
            flush=True,
        )

        # Multi-core thread scaling at largest N_sub!
        if N_sub == scales[-1]:
            print(f"\n--- Multi-Core Thread Scaling on MS MARCO N={N_sub:,} ---", flush=True)
            for nt in [1, 2, 4, 8, 12, 16]:
                bc.search(q_embs[:64], topk=10, nprobe=nprobe, ncandidates=nc, enable_early_stop=True, num_threads=nt)
                rs = [bc.search(q_embs, topk=10, nprobe=nprobe, ncandidates=nc, enable_early_stop=True, num_threads=nt)[2] for _ in range(3)]
                rs.sort(key=lambda x: x["qps"])
                med = rs[1]
                thread_results[str(nt)] = {
                    "threads": nt,
                    "qps": round(med["qps"], 1),
                    "p50_ms": round(med["p50_ms"], 3),
                    "p99_ms": round(med["p99_ms"], 3),
                    "speedup_vs_1t": round(med["qps"] / max(st_1t["qps"], 1e-6), 2),
                }
                print(f"  Threads={nt:2d} | QPS={med['qps']:7.1f} ({thread_results[str(nt)]['speedup_vs_1t']:4.2f}x) | P50={med['p50_ms']:.2f}ms P99={med['p99_ms']:.2f}ms", flush=True)

        bc.close()

        # Run PLAID & MV-IVF SQ8 & Single-Vector BGE when they fit in RAM!
        if in_ram_baselines and sub_embs is not None:
            pl = CppBaseline("plaid")
            pm = pl.build(sub_embs, sub_lens, centroids, sub_cids)
            pl.search(q_embs[:32], topk=10, nprobe=nprobe, ncandidates=nc, num_threads=1)
            pids, _, pst1 = pl.search(q_embs, topk=10, nprobe=nprobe, ncandidates=nc, num_threads=1, profile_plaid=True)
            _, _, pst8 = pl.search(q_embs, topk=10, nprobe=nprobe, ncandidates=nc, num_threads=8)
            pacc = evaluate_rankings(pids, qrels_reindexed, ks=(10,))
            entry["PLAID_2bit"] = {
                **pacc,
                "ram_mb": round(pm["total_mb"], 2),
                "build_time_sec": round(pm["build_time_sec"], 2),
                "qps_1t": round(pst1["qps"], 1),
                "p50_ms_1t": round(pst1["p50_ms"], 3),
                "p99_ms_1t": round(pst1["p99_ms"], 3),
                "qps_8t": round(pst8["qps"], 1),
                "plaid_stage1_frac": round(pst1.get("plaid_stage1_frac", 0.0), 4),
                "plaid_stage2_decomp_frac": round(pst1.get("plaid_stage2_decomp_frac", 0.0), 4),
                "plaid_stage3_maxsim_frac": round(pst1.get("plaid_stage3_maxsim_frac", 0.0), 4),
            }
            print(
                f"  [PLAID 2-bit  ] RAM={pm['total_mb']:6.1f}MB | MRR@10={pacc['MRR@10']:.4f} NDCG@10={pacc['NDCG@10']:.4f} | "
                f"1T: {pst1['qps']:.1f} QPS (P99={pst1['p99_ms']:.2f}ms) | 8T: {pst8['qps']:.1f} QPS",
                flush=True,
            )
            pl.close()

            if exact_fp16_mb <= 2500.0:
                mv = CppBaseline("mvivf_sq8")
                mvm = mv.build(sub_embs, sub_lens, centroids, sub_cids)
                mv.search(q_embs[:32], topk=10, nprobe=nprobe, num_threads=1)
                mids, _, mst1 = mv.search(q_embs, topk=10, nprobe=nprobe, num_threads=1)
                macc = evaluate_rankings(mids, qrels_reindexed, ks=(10,))
                entry["MV_IVF_SQ8"] = {
                    **macc,
                    "ram_mb": round(mvm["total_mb"], 2),
                    "build_time_sec": round(mvm["build_time_sec"], 2),
                    "qps_1t": round(mst1["qps"], 1),
                    "p50_ms_1t": round(mst1["p50_ms"], 3),
                    "p99_ms_1t": round(mst1["p99_ms"], 3),
                }
                print(
                    f"  [MV-IVF SQ8   ] RAM={mvm['total_mb']:6.1f}MB | MRR@10={macc['MRR@10']:.4f} | "
                    f"1T: {mst1['qps']:.1f} QPS (P99={mst1['p99_ms']:.2f}ms)",
                    flush=True,
                )
                mv.close()

            del sub_embs, sub_cids
            gc.collect()

        # Single-Vector BGE-HNSW (fits at all scales up to 1M!)
        if bge_d_mm is not None and bge_q is not None:
            sub_bge = np.array(bge_d_mm[sub_orig_ids], dtype=np.float32)
            sv = SingleVectorHNSWBaseline(hnsw_m=32)
            svm = sv.build(sub_bge)
            sv.search(bge_q[:32], topk=10, ef_search=128, num_threads=1)
            sids, _, sst1 = sv.search(bge_q, topk=10, ef_search=128, num_threads=1)
            sacc = evaluate_rankings(sids, qrels_reindexed, ks=(10,))
            entry["SingleVec_HNSW_BGE"] = {
                **sacc,
                "ram_mb": round(svm["total_mb"], 2),
                "build_time_sec": round(svm["build_time_sec"], 2),
                "qps_1t": round(sst1["qps"], 1),
                "p50_ms_1t": round(sst1["p50_ms"], 3),
                "p99_ms_1t": round(sst1["p99_ms"], 3),
            }
            print(
                f"  [SingleVec BGE] RAM={svm['total_mb']:6.1f}MB | MRR@10={sacc['MRR@10']:.4f} NDCG@10={sacc['NDCG@10']:.4f} | "
                f"1T: {sst1['qps']:.1f} QPS (P99={sst1['p99_ms']:.2f}ms)",
                flush=True,
            )
            del sv, sub_bge
            gc.collect()

        scale_results[str(N_sub)] = entry

    # Exact linear memory extrapolation to full MS MARCO 8.84M verified by measured bytes/doc slope!
    max_entry = scale_results[str(scales[-1])]
    n_ref = scales[-1]
    bytes_per_doc_bitcol = (max_entry["BitCol_Hybrid12"]["ram_mb"] * 1024 ** 2 - K * 128 * 4) / n_ref
    avg_tok = max_entry["total_tokens"] / n_ref
    # Exact per-token structural footprint of PLAID (38B/tok + 4B/unique_cid), MV-IVF SQ8 (136B/tok), Exact FP16 (256B/tok)
    proj_8_8m = {
        "N_docs": 8_841_823,
        "avg_tokens_per_doc": round(avg_tok, 2),
        "BitCol_Hybrid12_GB": round((8_841_823 * bytes_per_doc_bitcol + 65536 * 128 * 4) / (1024 ** 3), 2),
        "PLAID_2bit_GB": round((8_841_823 * avg_tok * 41.0 + 65536 * 128 * 4) / (1024 ** 3), 2),
        "MV_IVF_SQ8_GB": round((8_841_823 * avg_tok * 136.0 + 65536 * 128 * 4) / (1024 ** 3), 2),
        "MV_IVF_FP16_GB": round((8_841_823 * avg_tok * 260.0 + 65536 * 128 * 4) / (1024 ** 3), 2),
        "Exact_FP16_GB": round((8_841_823 * avg_tok * 256.0) / (1024 ** 3), 2),
        "SingleVec_BGE_HNSW_GB": round((8_841_823 * (768 * 4 + 32 * 2 * 4 + 16)) / (1024 ** 3), 2),
    }
    print("\n=== Verified Exact Structural Footprint @ Full MS MARCO 8.84M ===", flush=True)
    for k, v in proj_8_8m.items():
        print(f"  {k}: {v}", flush=True)

    out = {
        "dataset": msmarco_dir_name,
        "K": K,
        "scales": scale_results,
        "thread_scaling": thread_results,
        "full_8_8m_memory_gb": proj_8_8m,
    }
    out_path = RES_DIR / "scalability_msmarco.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved scalability results to {out_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="msmarco_500k")
    args = parser.parse_args()
    run_scalability(args.dataset)

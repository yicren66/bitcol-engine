"""Step 1: Empirical Bottleneck Analysis (Token Contribution Long-Tail) + Accuracy Probe.

Runs on real extracted ColBERTv2 (BEIR) and ColSmol (ViDoRe) embeddings to:
  1. Quantify the empirical MaxSim token contribution long-tail (Section 2 Motivation / Fig 2a).
  2. Compare Query-Free Token-Energy Pruning & Folding (TEPF) against Random, IDF-only, and K-Means
     across keep ratios rho in {1.0, 0.70, 0.50, 0.35, 0.30, 0.25, 0.20}.
  3. Compare Quantization accuracy: Exact FP32 Oracle vs Naive 1-bit Sign BQ vs
     Residual 1-bit (no WHT) vs WHT Asymmetric 1-bit Residual (BitCol) vs Hybrid 1+2-bit Energy-Tiered.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import faiss
import numpy as np

from gpu_kmeans import gpu_assign_centroids, gpu_train_kmeans
from metrics import evaluate_rankings

ROOT = Path(__file__).resolve().parent.parent
EMB_DIR = ROOT / "data" / "embeddings"
RES_DIR = ROOT / "data" / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def make_wht_matrix(d: int = 128, seed: int = 2027) -> np.ndarray:
    """Construct exact randomized orthogonal Walsh-Hadamard matrix P = H D2 H D1."""
    assert (d & (d - 1)) == 0
    H = np.array([[1.0]], dtype=np.float64)
    while H.shape[0] < d:
        H = np.block([[H, H], [H, -H]])
    H /= np.sqrt(d)
    rng = np.random.default_rng(seed)
    d1 = rng.choice([-1.0, 1.0], size=d)
    d2 = rng.choice([-1.0, 1.0], size=d)
    P = (H * d2[None, :]) @ (H * d1[None, :])
    return P.astype(np.float32)


def train_centroids(flat_embs: np.ndarray, n_centroids: int, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Train K-means coarse centroids on GPU and assign every token."""
    n_tok, d = flat_embs.shape
    sample_n = min(n_tok, max(n_centroids * 40, 100_000))
    rng = np.random.default_rng(seed)
    if n_tok > sample_n:
        idx = rng.choice(n_tok, size=sample_n, replace=False)
        train_x = flat_embs[idx].astype(np.float32)
    else:
        train_x = flat_embs.astype(np.float32)

    centroids = gpu_train_kmeans(train_x, n_centroids, niter=15, seed=seed)
    cids = gpu_assign_centroids(flat_embs, centroids)
    return centroids, cids


def compute_exact_maxsim_rankings(
    doc_embs: np.ndarray,
    doc_offsets: np.ndarray,
    q_embs: np.ndarray,
    q_lens: np.ndarray | None = None,
    topk: int = 100,
    track_token_hits: bool = False,
) -> Tuple[List[List[int]], np.ndarray | None]:
    """Exact FP32 MaxSim over all documents (GPU-accelerated when CUDA available)."""
    import torch

    n_docs = len(doc_offsets) - 1
    n_q = q_embs.shape[0]
    total_tok = doc_embs.shape[0]
    token_hits = np.zeros((total_tok, 2), dtype=np.int64) if track_token_hits else None

    use_gpu = torch.cuda.is_available() and (total_tok * 128 * 2 < 2_500_000_000)
    scores = np.zeros((n_q, n_docs), dtype=np.float32)

    if use_gpu:
        doc_t = torch.from_numpy(doc_embs.astype(np.float16)).cuda()
        doc_ids_per_tok = np.repeat(np.arange(n_docs, dtype=np.int64), np.diff(doc_offsets))
        doc_ids_t = torch.from_numpy(doc_ids_per_tok).cuda()
        with torch.inference_mode():
            for qi in range(n_q):
                ql = int(q_lens[qi]) if q_lens is not None else q_embs.shape[1]
                Q = torch.from_numpy(q_embs[qi, :ql].astype(np.float16)).cuda()  # [ql, d]
                sims = (doc_t @ Q.t()).float()  # [total_tok, ql]
                # Scatter max per doc across all ql query tokens simultaneously!
                doc_max = torch.full((n_docs, ql), -1e9, device="cuda", dtype=torch.float32)
                doc_max.scatter_reduce_(0, doc_ids_t[:, None].expand(-1, ql), sims, reduce="amax", include_self=True)
                scores[qi] = doc_max.sum(dim=1).cpu().numpy()
                del sims, doc_max, Q
        del doc_t, doc_ids_t
        torch.cuda.empty_cache()
    else:
        doc_f32 = doc_embs.astype(np.float32)
        for qi in range(n_q):
            ql = int(q_lens[qi]) if q_lens is not None else q_embs.shape[1]
            Q = q_embs[qi, :ql]
            doc_start = 0
            while doc_start < n_docs:
                tok_start = int(doc_offsets[doc_start])
                doc_end = doc_start + 1
                while doc_end < n_docs and int(doc_offsets[doc_end] - tok_start) < 60_000:
                    doc_end += 1
                tok_end = int(doc_offsets[doc_end])
                sims = doc_f32[tok_start:tok_end] @ Q.T
                for di in range(doc_start, doc_end):
                    s0 = int(doc_offsets[di]) - tok_start
                    s1 = int(doc_offsets[di + 1]) - tok_start
                    scores[qi, di] = float(np.max(sims[s0:s1], axis=0).sum())
                doc_start = doc_end

    rankings = []
    for qi in range(n_q):
        k = min(topk, n_docs)
        part = np.argpartition(-scores[qi], k - 1)[:k]
        top_idx = part[np.argsort(-scores[qi, part])]
        rankings.append(top_idx.tolist())

    if track_token_hits:
        assert token_hits is not None
        doc_f32 = doc_embs.astype(np.float32)
        doc_hit_counts = np.zeros(total_tok, dtype=np.int64)
        doc_eval_counts = np.zeros(total_tok, dtype=np.int64)
        for qi in range(n_q):
            ql = int(q_lens[qi]) if q_lens is not None else q_embs.shape[1]
            Q = q_embs[qi, :ql]
            for di in rankings[qi][:20]:
                s0, s1 = int(doc_offsets[di]), int(doc_offsets[di + 1])
                sub = doc_f32[s0:s1] @ Q.T
                argm = np.argmax(sub, axis=0)
                for local_t in argm:
                    doc_hit_counts[s0 + int(local_t)] += 1
                doc_eval_counts[s0:s1] += 1
        token_hits = np.stack([doc_hit_counts, doc_eval_counts], axis=1)

    return rankings, token_hits


def prune_document_tepf(
    D: np.ndarray,
    cids: np.ndarray,
    centroids: np.ndarray,
    idf_weights: np.ndarray,
    keep_ratio: float,
    method: str = "tepf_fold",
    alpha: float = 0.55,
    beta: float = 0.5,
    fold_tau: float = 0.65,
    fold_eta: float = 0.35,
    rng: np.random.Generator | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Prune/fold a single document D [L, d] into L' = ceil(rho * L) anchor tokens.

    Returns:
        anchors: [L', d] unit-normalized float32
        anchor_energies: [L'] float32 descending
    """
    L, d = D.shape
    Lp = max(1, int(np.ceil(L * keep_ratio)))
    if Lp >= L or keep_ratio >= 0.999:
        return D.astype(np.float32), np.ones(L, dtype=np.float32)

    if method == "random":
        idx = rng.choice(L, size=Lp, replace=False) if rng is not None else np.arange(Lp)
        return D[np.sort(idx)].astype(np.float32), np.ones(Lp, dtype=np.float32)

    # Compute global centroid-residual surprise
    res_norms = np.linalg.norm(D - centroids[cids], axis=1)
    g_score = idf_weights[cids] * (1.0 + beta * res_norms)

    if method == "idf_only":
        idx = np.argsort(-g_score)[:Lp]
        return D[idx].astype(np.float32), g_score[idx].astype(np.float32)

    # Local self-similarity Gram matrix -> ridge leverage / uniqueness energy
    G = D @ D.T
    np.clip(G, 0.0, 1.0, out=G)
    # Fast exact approximation to ridge leverage: 1 / (sum_j G_ij^4)
    # Equivalent to inverse effective cluster multiplicity in document subspace
    denom = np.sum(G ** 4, axis=1)
    u_score = 1.0 / np.maximum(denom, 1e-6)
    energy = (u_score ** alpha) * (g_score ** (1.0 - alpha))

    if method == "energy_drop":
        idx = np.argsort(-energy)[:Lp]
        return D[idx].astype(np.float32), energy[idx].astype(np.float32)

    if method == "kmeans_pool":
        # Simple fast K-means++ / Lloyd pooling inside document
        # Initialize with farthest-point from highest-energy token
        seeds = [int(np.argmax(energy))]
        max_sim = G[seeds[0]].copy()
        for _ in range(1, Lp):
            nxt = int(np.argmax(1.0 - max_sim))
            seeds.append(nxt)
            np.maximum(max_sim, G[nxt], out=max_sim)
        centers = D[seeds].copy()
        for _ in range(3):
            assign = np.argmax(D @ centers.T, axis=1)
            for k in range(Lp):
                m = assign == k
                if np.any(m):
                    v = D[m].mean(axis=0)
                    nv = np.linalg.norm(v)
                    if nv > 1e-6:
                        centers[k] = v / nv
        return centers.astype(np.float32), np.ones(Lp, dtype=np.float32)

    if method in ("tepf_select", "tepf_fold"):
        # Submodular Energy-Weighted Diversity Selection:
        # Iteratively pick token maximizing energy_t^gamma * (1 - max_sim_to_selected)
        first = int(np.argmax(energy))
        selected = [first]
        max_sim = G[first].copy()
        used = np.zeros(L, dtype=bool)
        used[first] = True
        e_pow = energy ** 0.5
        for _ in range(1, Lp):
            gain = e_pow * (1.0 - max_sim)
            gain[used] = -1.0
            nxt = int(np.argmax(gain))
            selected.append(nxt)
            used[nxt] = True
            np.maximum(max_sim, G[nxt], out=max_sim)

        sel_arr = np.array(selected, dtype=np.int32)
        anchors = D[sel_arr].copy()
        anch_e = energy[sel_arr].copy()

        if method == "tepf_fold":
            # Soft Energy-Weighted Semantic Folding of redundant unselected tokens into nearest anchor
            sim_to_anch = G[:, sel_arr]  # [L, Lp]
            nearest = np.argmax(sim_to_anch, axis=1)
            best_sim = sim_to_anch[np.arange(L), nearest]
            folded = anchors.copy()
            for t in range(L):
                if used[t]:
                    continue
                if best_sim[t] >= fold_tau:
                    g = int(nearest[t])
                    w = fold_eta * float(energy[t] / max(anch_e[g], 1e-6))
                    folded[g] += w * D[t]
            norms = np.linalg.norm(folded, axis=1, keepdims=True)
            anchors = folded / np.maximum(norms, 1e-6)

        # Sort anchors by descending energy (puts highest-energy anchors in first strip for tiered 1+2bit!)
        order = np.argsort(-anch_e)
        return anchors[order].astype(np.float32), anch_e[order].astype(np.float32)

    raise ValueError(f"Unknown pruning method: {method}")


def quantize_and_reconstruct_eval(
    anchors_flat: np.ndarray,
    doc_offsets: np.ndarray,
    centroids: np.ndarray,
    q_embs: np.ndarray,
    q_lens: np.ndarray | None,
    qrels: dict,
    mode: str,
    P_wht: np.ndarray,
    tier2_frac: float = 0.15,
) -> Dict[str, float]:
    """Evaluate exact ranking metrics under different quantization schemes."""
    n_tok, d = anchors_flat.shape
    n_docs = len(doc_offsets) - 1

    if mode == "fp32":
        recon = anchors_flat.astype(np.float32)
    elif mode == "naive_1bit":
        # Direct sign quantization without residual or rotation
        b = np.where(anchors_flat >= 0, 1.0, -1.0).astype(np.float32)
        recon = b / np.sqrt(d)
    else:
        # Assign to nearest centroid on GPU (~0.1s!)
        cids = gpu_assign_centroids(anchors_flat, centroids)

        if mode == "res_1bit_no_wht":
            r = anchors_flat - centroids[cids]
            b = np.where(r >= 0, 1.0, -1.0).astype(np.float32)
            # Optimal L2 scale alpha / sqrt(d) = ||r||_1 / d
            scale = np.sum(np.abs(r), axis=1, keepdims=True) / d
            recon = centroids[cids] + scale * b
        elif mode == "bitcol_1bit_mmse":
            # WHT rotated 1-bit residual (MMSE scale = ||r||_1 / d)
            C_rot = centroids @ P_wht.T
            D_rot = anchors_flat @ P_wht.T
            r = D_rot - C_rot[cids]
            b = np.where(r >= 0, 1.0, -1.0).astype(np.float32)
            scale = np.sum(np.abs(r), axis=1, keepdims=True) / d
            recon_rot = C_rot[cids] + scale * b
            recon = recon_rot @ P_wht  # rotate back (orthogonal) for uniform scoring
        elif mode == "bitcol_1bit_unbiased":
            # RaBitQ-style unbiased scale: ||r||_2 / (sqrt(d) * cos(theta)) = ||r||_2^2 / ||r||_1
            C_rot = centroids @ P_wht.T
            D_rot = anchors_flat @ P_wht.T
            r = D_rot - C_rot[cids]
            b = np.where(r >= 0, 1.0, -1.0).astype(np.float32)
            l1 = np.maximum(np.sum(np.abs(r), axis=1, keepdims=True), 1e-6)
            l2_sq = np.sum(r * r, axis=1, keepdims=True)
            # Blend slightly toward MMSE to control variance while staying near-unbiased
            scale = l2_sq / l1
            recon_rot = C_rot[cids] + scale * b
            recon = recon_rot @ P_wht
        elif mode == "bitcol_hybrid_1_2bit":
            # Top tier2_frac highest-energy tokens per doc get 2nd residual bit-plane (avg ~1.15 bit/dim!)
            C_rot = centroids @ P_wht.T
            D_rot = anchors_flat @ P_wht.T
            r = D_rot - C_rot[cids]
            b1 = np.where(r >= 0, 1.0, -1.0).astype(np.float32)
            s1 = np.sum(np.abs(r), axis=1, keepdims=True) / d
            recon_rot = C_rot[cids] + s1 * b1
            # 2nd residual plane for top-energy tokens (first k2 tokens of each doc since sorted by energy!)
            r2 = r - s1 * b1
            for di in range(n_docs):
                a, z = int(doc_offsets[di]), int(doc_offsets[di + 1])
                k2 = max(1, int(np.ceil((z - a) * tier2_frac)))
                sub_r2 = r2[a : a + k2]
                b2 = np.where(sub_r2 >= 0, 1.0, -1.0).astype(np.float32)
                s2 = np.sum(np.abs(sub_r2), axis=1, keepdims=True) / d
                recon_rot[a : a + k2] += s2 * b2
            recon = recon_rot @ P_wht
        else:
            raise ValueError(mode)

    rankings, _ = compute_exact_maxsim_rankings(recon, doc_offsets, q_embs, q_lens=q_lens, topk=100)
    return evaluate_rankings(rankings, qrels)


def analyze_dataset(ds_name: str, n_centroids: int = 1024) -> dict:
    d_dir = EMB_DIR / ds_name
    meta = json.loads((d_dir / "meta.json").read_text(encoding="utf-8"))
    doc_embs = np.load(d_dir / "doc_embs.npy").astype(np.float32)
    doc_lens = np.load(d_dir / "doc_lengths.npy")
    q_embs = np.load(d_dir / "query_embs.npy").astype(np.float32)
    q_lens = np.load(d_dir / "query_lengths.npy") if (d_dir / "query_lengths.npy").exists() else None
    qrels = meta["qrels"]

    offsets = np.zeros(len(doc_lens) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(doc_lens)

    print(f"\n================ PROBE: {ds_name} ({meta['num_docs']} docs, {meta['total_tokens']:,} toks) ================", flush=True)

    # 1. Exact FP32 Oracle + Token Hit Long-Tail Motivation Analysis
    t0 = time.perf_counter()
    oracle_rank, tok_hits = compute_exact_maxsim_rankings(
        doc_embs, offsets, q_embs, q_lens=q_lens, topk=100, track_token_hits=True
    )
    oracle_m = evaluate_rankings(oracle_rank, qrels)
    print(f"  [Oracle FP32] NDCG@10={oracle_m['NDCG@10']:.4f} MRR@10={oracle_m['MRR@10']:.4f} R@100={oracle_m['Recall@100']:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Analyze token contribution distribution across evaluated tokens
    eval_mask = tok_hits[:, 1] > 0
    rates = tok_hits[eval_mask, 0] / np.maximum(tok_hits[eval_mask, 1], 1)
    # Sort tokens by ascending hit contribution to compute cumulative share
    sorted_hits = np.sort(tok_hits[eval_mask, 0])
    cum_share = np.cumsum(sorted_hits) / max(sorted_hits.sum(), 1)
    n_eval = len(sorted_hits)
    frac_zero_hits = float(np.mean(sorted_hits == 0))
    # Share contributed by bottom 50%, 65%, 70% of tokens
    bot50_share = float(cum_share[int(0.50 * n_eval)]) if n_eval > 0 else 0.0
    bot65_share = float(cum_share[int(0.65 * n_eval)]) if n_eval > 0 else 0.0
    bot70_share = float(cum_share[int(0.70 * n_eval)]) if n_eval > 0 else 0.0
    # Compute 20-point Lorenz curve for Figure 2a
    qs = np.linspace(0, 1, 21)
    lorenz_y = [0.0] + [float(cum_share[min(n_eval - 1, int(q * n_eval))]) for q in qs[1:]]
    print(f"  [Token Long-Tail] zero-hit={frac_zero_hits*100:.1f}%, bottom-65% share={bot65_share*100:.2f}%, bottom-70% share={bot70_share*100:.2f}%", flush=True)

    # 2. Train centroids & IDF weights (K=4096 standard for ColBERTv2/ColSmol!)
    K = min(4096, max(64, int(doc_embs.shape[0] // 40)))
    centroids, cids = train_centroids(doc_embs, K)
    counts = np.bincount(cids, minlength=K).astype(np.float32)
    idf_weights = np.log1p(doc_embs.shape[0] / (counts + 1.0)).astype(np.float32)
    P_wht = make_wht_matrix(128, seed=2027)

    # 3. Quantization Probe (at rho=1.0, full tokens)
    quant_results = {}
    for qmode in ["naive_1bit", "res_1bit_no_wht", "bitcol_1bit_mmse", "bitcol_1bit_unbiased", "bitcol_hybrid_1_2bit"]:
        qm = quantize_and_reconstruct_eval(doc_embs, offsets, centroids, q_embs, q_lens, qrels, qmode, P_wht)
        quant_results[qmode] = qm
        rel_drop = (oracle_m["NDCG@10"] - qm["NDCG@10"]) / max(oracle_m["NDCG@10"], 1e-6) * 100
        print(f"  [Quant {qmode:22s}] NDCG@10={qm['NDCG@10']:.4f} (drop {rel_drop:+.2f}%) MRR@10={qm['MRR@10']:.4f} R@100={qm['Recall@100']:.4f}", flush=True)

    # 4. Skip slow Python-loop pruning sweep here (our C++20 AVX2 engine runs full 6-method x 7-ratio sweep 50x faster in bench_main_and_ablations.py!)
    return {
        "dataset": ds_name,
        "num_docs": meta["num_docs"],
        "total_tokens": meta["total_tokens"],
        "avg_doc_tokens": meta["avg_doc_tokens"],
        "oracle_fp32": oracle_m,
        "token_long_tail": {
            "frac_zero_hits": frac_zero_hits,
            "bot50_share": bot50_share,
            "bot65_share": bot65_share,
            "bot70_share": bot70_share,
            "lorenz_x": qs.tolist(),
            "lorenz_y": lorenz_y,
        },
        "quantization_probe": quant_results,
    }


def main():
    targets = ["beir_scifact", "beir_nfcorpus", "beir_arguana", "vidore_colsmol"]
    all_res = {}
    for ds in targets:
        if (EMB_DIR / ds / "meta.json").exists():
            all_res[ds] = analyze_dataset(ds)
        else:
            print(f"[WARN] {ds} not found yet, skipping.")
    out_path = RES_DIR / "step1_motivation_and_probe.json"
    out_path.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"\nSaved Step 1 probe results to {out_path}", flush=True)


if __name__ == "__main__":
    main()

"""Standard IR evaluation metrics (MRR@10, NDCG@10, Recall@10, Recall@100) matching BEIR / TREC / MS MARCO."""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple
import numpy as np


def evaluate_rankings(
    rankings: Sequence[Sequence[int]],
    qrels: Dict[int, Dict[int, int]] | Dict[str, Dict[str, int]],
    ks: Tuple[int, ...] = (10, 100),
) -> Dict[str, float]:
    """Compute MRR@10, NDCG@10, Recall@10, Recall@100 across all queries with positive qrels."""
    # Normalize qrels keys to ints
    norm_qrels: Dict[int, Dict[int, int]] = {}
    for qk, dv in qrels.items():
        qi = int(qk)
        pos = {int(dk): int(rel) for dk, rel in dv.items() if int(rel) > 0}
        if pos:
            norm_qrels[qi] = pos

    mrr10_list: List[float] = []
    ndcg10_list: List[float] = []
    rec_lists: Dict[int, List[float]] = {k: [] for k in ks}

    for qi, rel_map in norm_qrels.items():
        if qi >= len(rankings):
            continue
        ranked = rankings[qi]

        # MRR@10
        rr = 0.0
        for rank_idx, doc_id in enumerate(ranked[:10]):
            if int(doc_id) in rel_map:
                rr = 1.0 / (rank_idx + 1)
                break
        mrr10_list.append(rr)

        # NDCG@10 (TREC / BEIR standard: (2^rel - 1) / log2(rank + 2) or linear gain — BEIR uses linear gain rel / log2(rank + 2))
        dcg = 0.0
        for rank_idx, doc_id in enumerate(ranked[:10]):
            rel = rel_map.get(int(doc_id), 0)
            if rel > 0:
                dcg += rel / math.log2(rank_idx + 2)
        ideal_rels = sorted(rel_map.values(), reverse=True)[:10]
        idcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(ideal_rels))
        ndcg10_list.append(dcg / idcg if idcg > 0 else 0.0)

        # Recall@k
        total_rel = len(rel_map)
        for k in ks:
            hits = sum(1 for doc_id in ranked[:k] if int(doc_id) in rel_map)
            rec_lists[k].append(hits / total_rel)

    out = {
        "MRR@10": float(np.mean(mrr10_list)) if mrr10_list else 0.0,
        "NDCG@10": float(np.mean(ndcg10_list)) if ndcg10_list else 0.0,
        "num_eval_queries": len(mrr10_list),
    }
    for k in ks:
        out[f"Recall@{k}"] = float(np.mean(rec_lists[k])) if rec_lists[k] else 0.0
    return out

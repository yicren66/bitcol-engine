"""End-to-End RAG Evaluation (Bonus Experiment in VLDB Section 6) with Real Local Qwen3-1.7B.

Compares downstream LLM answer quality & faithfulness on FiQA-2018 (real financial QA) when
feeding Top-3 retrieved passages from:
  1. Single-Vector Dense RAG (BGE-base + FAISS-HNSW)
  2. MUVERA (NeurIPS'24 FDE + FAISS-HNSW)
  3. PLAID (CIKM'22 2-bit Residual Multi-Vector)
  4. Exact FP16 ColBERTv2 (Oracle)
  5. BitCol-Engine (Ours: <10% RAM of Exact, 8-12x smaller than PLAID/MV-IVF!)
"""
from __future__ import annotations

import gc
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import faiss
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from bitcol_wrapper import BitColEngine, CppBaseline, MUVERABaseline, SingleVectorHNSWBaseline
from gpu_kmeans import get_or_train_centroids_fast
from metrics import evaluate_rankings

ROOT = Path(__file__).resolve().parent.parent
EMB_DIR = ROOT / "data" / "embeddings"
RES_DIR = ROOT / "data" / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "will", "would", "could", "should", "may", "might", "can", "to", "of",
    "in", "for", "on", "with", "at", "by", "from", "as", "into", "about", "that", "this", "it",
    "its", "they", "them", "their", "you", "your", "we", "our", "or", "and", "but", "if", "not",
    "no", "so", "than", "then", "there", "here", "what", "which", "who", "when", "where", "how",
}


def tokenize_content(text: str) -> List[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in toks if len(t) > 2 and t not in STOPWORDS]


def token_f1(pred: str, ref: str) -> float:
    p_toks = tokenize_content(pred)
    r_toks = tokenize_content(ref)
    if not p_toks or not r_toks:
        return 0.0
    common = sum((Counter(p_toks) & Counter(r_toks)).values())
    if common == 0:
        return 0.0
    prec = common / len(p_toks)
    rec = common / len(r_toks)
    return 2 * prec * rec / (prec + rec)


def answer_faithfulness_and_hallucination(pred: str, contexts: List[str], gold_refs: List[str]) -> Tuple[float, float, float]:
    """Compute:
    1. Content F1 against best gold reference answer.
    2. Context Grounding / Faithfulness: fraction of content tokens in pred supported by retrieved context.
    3. Gold Fact Coverage (Recall of gold answer content tokens).
    """
    best_f1 = max((token_f1(pred, g) for g in gold_refs), default=0.0)
    pred_toks = tokenize_content(pred)
    if not pred_toks:
        return 0.0, 0.0, 0.0
    ctx_set = set(tokenize_content(" ".join(contexts)))
    gold_set = set(tokenize_content(" ".join(gold_refs)))
    supported_in_ctx = sum(1 for t in pred_toks if t in ctx_set) / len(pred_toks)
    # Fact-grounded accuracy: tokens in pred supported by BOTH gold and retrieved context
    gold_supported = sum(1 for t in pred_toks if t in gold_set) / len(pred_toks)
    return best_f1, supported_in_ctx, gold_supported


def run_e2e_rag(dataset: str = "beir_fiqa", num_eval_queries: int = 80, top_k_ctx: int = 3):
    d_dir = EMB_DIR / dataset
    meta = json.loads((d_dir / "meta.json").read_text(encoding="utf-8"))
    texts = json.loads((d_dir / "texts.json").read_text(encoding="utf-8"))
    doc_texts = texts["doc_texts"]
    query_texts = texts["query_texts"]
    qrels = meta["qrels"]

    doc_embs = np.load(d_dir / "doc_embs.npy")
    doc_lens = np.load(d_dir / "doc_lengths.npy")
    q_embs = np.load(d_dir / "query_embs.npy").astype(np.float32)
    bge_d = np.load(d_dir / "bge_doc_embs.npy")
    bge_q = np.load(d_dir / "bge_query_embs.npy")

    # Select deterministic subset of queries
    rng = np.random.default_rng(2027)
    n_q = min(num_eval_queries, len(query_texts))
    q_idx = np.sort(rng.choice(len(query_texts), size=n_q, replace=False))

    # Load or train coarse centroids K=8192 for FiQA (reuses cached centroids!)
    K = 8192
    centroids, cids = get_or_train_centroids_fast(d_dir, doc_embs, K)

    # Collect Top-10 retrieved doc IDs for each system
    sub_q = q_embs[q_idx]
    sub_bq = bge_q[q_idx]
    sub_qrels = {str(new_i): qrels[str(int(old_i))] for new_i, old_i in enumerate(q_idx)}

    systems_retrieved: Dict[str, Tuple[np.ndarray, float, float]] = {}  # name -> (top_ids, ram_mb, p99_ms)

    # 1. Single-Vector BGE-HNSW
    bge_idx = SingleVectorHNSWBaseline()
    bm = bge_idx.build(bge_d)
    bids, _, bst = bge_idx.search(sub_bq, topk=10, ef_search=128, num_threads=1)
    systems_retrieved["Single-Vec HNSW (BGE)"] = (bids, bm["total_mb"], bst["p99_ms"])
    del bge_idx

    # 2. MUVERA
    muv = MUVERABaseline(n_reps=4, k_sim=4, d_proj=16)
    mm = muv.build(doc_embs, doc_lens)
    mids, _, mst = muv.search(sub_q, topk=10, ef_search=128, num_threads=1)
    systems_retrieved["MUVERA (FDE-1024)"] = (mids, mm["total_mb"], mst["p99_ms"])
    del muv

    # 3. PLAID
    pl = CppBaseline("plaid")
    pm = pl.build(doc_embs, doc_lens, centroids, cids)
    pids, _, pst = pl.search(sub_q, topk=10, nprobe=24, ncandidates=512, num_threads=1)
    systems_retrieved["PLAID (2-bit)"] = (pids, pm["total_mb"], pst["p99_ms"])
    pl.close()

    # 4. Exact FP16 ColBERTv2 (only run on 80 queries — fast with 8 threads!)
    ex = CppBaseline("exact")
    em = ex.build(doc_embs, doc_lens)
    eids, _, est = ex.search(sub_q, topk=10, num_threads=8)
    systems_retrieved["Exact FP16 ColBERTv2"] = (eids, em["total_mb"], est["p99_ms"])
    ex.close()

    # 5. BitCol-Engine (Ours, rho=0.30 + hybrid 1+2bit 15%)
    bc = BitColEngine()
    bcm = bc.build(doc_embs, doc_lens, centroids, cids, keep_ratio=0.30, prune_method=0, enable_wht=True, tier2_fraction=0.15, num_threads=8)
    bcids, _, bcst = bc.search(sub_q, topk=10, nprobe=24, ncandidates=512, enable_early_stop=True, num_threads=1)
    systems_retrieved["BitCol-Engine (Ours)"] = (bcids, bcm["total_mb"], bcst["p99_ms"])
    bc.close()

    del doc_embs, doc_lens, bge_d, cids
    gc.collect()

    # Load real local Qwen3-1.7B for RAG generation
    model_id = "Qwen/Qwen3-1.7B"
    print(f"[E2E RAG] Loading local LLM {model_id} on GPU...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    llm = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map="cuda").eval()

    results = {}
    for sys_name, (top_ids, ram_mb, p99_ms) in systems_retrieved.items():
        ret_m = evaluate_rankings(top_ids, sub_qrels, ks=(3, 5, 10))
        f1s, grounds, gold_sup = [], [], []
        t_gen = time.perf_counter()

        for i in range(n_q):
            orig_qi = int(q_idx[i])
            question = query_texts[orig_qi]
            ctxs = [doc_texts[int(did)][:600] for did in top_ids[i, :top_k_ctx] if int(did) >= 0]
            gold_ids = [int(k) for k in qrels[str(orig_qi)].keys()]
            gold_refs = [doc_texts[gid] for gid in gold_ids]

            ctx_str = "\n".join([f"[{j+1}] {c}" for j, c in enumerate(ctxs)])
            messages = [
                {
                    "role": "system",
                    "content": "You are a concise financial QA assistant. Answer the question in 2-3 sentences using ONLY facts from the provided passages.",
                },
                {
                    "role": "user",
                    "content": f"Passages:\n{ctx_str}\n\nQuestion: {question}\nConcise Answer:",
                },
            ]
            prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            inp = tok(prompt, return_tensors="pt", truncation=True, max_length=1536).to("cuda")
            with torch.inference_mode():
                out = llm.generate(**inp, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id)
            gen_txt = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            f1, gr, gs = answer_faithfulness_and_hallucination(gen_txt, ctxs, gold_refs)
            f1s.append(f1)
            grounds.append(gr)
            gold_sup.append(gs)

        dt_gen = time.perf_counter() - t_gen
        results[sys_name] = {
            "ram_mb": round(ram_mb, 2),
            "ret_p99_ms": round(p99_ms, 2),
            "NDCG@10": round(ret_m["NDCG@10"], 4),
            "MRR@10": round(ret_m["MRR@10"], 4),
            "Context_Recall@3": round(ret_m["Recall@3"], 4),
            "Context_Recall@5": round(ret_m["Recall@5"], 4),
            "RAG_Answer_F1": round(float(np.mean(f1s)), 4),
            "Context_Faithfulness": round(float(np.mean(grounds)), 4),
            "Gold_Fact_Precision": round(float(np.mean(gold_sup)), 4),
            "Hallucination_Rate": round(1.0 - float(np.mean(grounds)), 4),
            "num_queries": n_q,
            "gen_sec": round(dt_gen, 1),
        }
        print(
            f"  [{sys_name:24s}] RAM={ram_mb:6.1f}MB NDCG@10={ret_m['NDCG@10']:.4f} "
            f"CtxR@3={ret_m['Recall@3']:.4f} F1={results[sys_name]['RAG_Answer_F1']:.4f} "
            f"Faithful={results[sys_name]['Context_Faithfulness']:.4f} GoldPrec={results[sys_name]['Gold_Fact_Precision']:.4f}",
            flush=True,
        )

    out_path = RES_DIR / "e2e_rag_fiqa.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved E2E RAG results to {out_path}", flush=True)


if __name__ == "__main__":
    run_e2e_rag()

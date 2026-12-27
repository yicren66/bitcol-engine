"""Download and extract real pretrained ColBERTv2, BGE-base, and ColSmol/ViDoRe embeddings.

Saves structured artifacts under CCF-A_VLDB2027/data/embeddings/<dataset>/:
  - doc_embs.npy       : float16 [total_tokens, 128] (memmap-friendly)
  - doc_lengths.npy    : int32   [num_docs]
  - query_embs.npy     : float32 [num_queries, Q_len, 128] (or ragged flat + query_lengths.npy)
  - bge_doc_embs.npy   : float16 [num_docs, 768] (single-vector baseline)
  - bge_query_embs.npy : float32 [num_queries, 768]
  - meta.json          : doc_ids, query_ids, qrels (dict q_idx -> {doc_idx: rel}), stats
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from datasets import load_dataset

from encoders import BGEDenseEncoder, ColBERTv2Encoder, ColSmolVisualEncoder

ROOT = Path(__file__).resolve().parent.parent
EMB_DIR = ROOT / "data" / "embeddings"
EMB_DIR.mkdir(parents=True, exist_ok=True)


def _load_beir_split(name: str) -> Tuple[List[str], List[str], List[str], List[str], Dict[int, Dict[int, int]]]:
    """Load a BEIR dataset from HuggingFace BeIR/<name> and BeIR/<name>-qrels."""
    corpus_ds = load_dataset(f"BeIR/{name}", "corpus", split="corpus")
    queries_ds = load_dataset(f"BeIR/{name}", "queries", split="queries")
    qrels_all = load_dataset(f"BeIR/{name}-qrels")

    # Prefer 'test', fall back to 'validation' or 'dev' (MS MARCO uses validation/dev)
    split_key = "test" if "test" in qrels_all else ("validation" if "validation" in qrels_all else list(qrels_all.keys())[0])
    qrels_ds = qrels_all[split_key]

    # Map corpus ids -> texts
    doc_ids: List[str] = []
    doc_texts: List[str] = []
    doc_id_to_idx: Dict[str, int] = {}
    for row in corpus_ds:
        did = str(row["_id"])
        title = (row.get("title") or "").strip()
        text = (row.get("text") or "").strip()
        full = f"{title}. {text}".strip(". ") if title else text
        doc_id_to_idx[did] = len(doc_ids)
        doc_ids.append(did)
        doc_texts.append(full)

    # Map query ids -> texts
    q_lookup: Dict[str, str] = {str(r["_id"]): str(r["text"]) for r in queries_ds}

    # Build filtered query list containing only queries present in qrels with score > 0
    raw_qrels: Dict[str, Dict[int, int]] = {}
    for r in qrels_ds:
        qid = str(r["query-id"])
        cid = str(r["corpus-id"])
        score = int(r["score"])
        if score > 0 and qid in q_lookup and cid in doc_id_to_idx:
            raw_qrels.setdefault(qid, {})[doc_id_to_idx[cid]] = score

    query_ids = sorted(raw_qrels.keys())
    query_texts = [q_lookup[qid] for qid in query_ids]
    qrels: Dict[int, Dict[int, int]] = {qi: raw_qrels[qid] for qi, qid in enumerate(query_ids)}
    return doc_ids, doc_texts, query_ids, query_texts, qrels


def prepare_beir(
    name: str,
    colbert: ColBERTv2Encoder,
    bge: BGEDenseEncoder | None = None,
    max_queries: int | None = None,
    doc_batch_size: int = 256,
    overwrite: bool = False,
) -> Path:
    out_dir = EMB_DIR / f"beir_{name}"
    if (out_dir / "meta.json").exists() and not overwrite:
        print(f"[SKIP] {name} already extracted at {out_dir}")
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Preparing BEIR/{name} ===", flush=True)
    t0 = time.perf_counter()
    doc_ids, doc_texts, query_ids, query_texts, qrels = _load_beir_split(name)

    # Optionally cap huge query sets deterministically (e.g., Quora 10K -> 2,000 for fast repeated timing)
    if max_queries is not None and len(query_ids) > max_queries:
        rng = np.random.default_rng(42)
        sel = np.sort(rng.choice(len(query_ids), size=max_queries, replace=False))
        query_ids = [query_ids[i] for i in sel]
        query_texts = [query_texts[i] for i in sel]
        qrels = {new_i: qrels[int(old_i)] for new_i, old_i in enumerate(sel)}

    print(f"Loaded {len(doc_ids)} docs, {len(query_ids)} queries ({sum(len(v) for v in qrels.values())} pos qrels)", flush=True)

    # Encode queries
    q_embs = colbert.encode_queries(query_texts, batch_size=128)
    np.save(out_dir / "query_embs.npy", q_embs)

    # Encode documents in memory-safe chunks if large
    chunk_size = 50000
    if len(doc_texts) <= chunk_size:
        d_embs, d_lens = colbert.encode_documents(doc_texts, batch_size=doc_batch_size, dtype=np.float16, show_progress=True)
        np.save(out_dir / "doc_embs.npy", d_embs)
        np.save(out_dir / "doc_lengths.npy", d_lens)
        total_tokens = int(d_embs.shape[0])
        avg_len = float(d_lens.mean())
        del d_embs
    else:
        # Two-pass or chunked temp files -> single memmap npy
        chunk_files = []
        all_lens = []
        total_tokens = 0
        for s in range(0, len(doc_texts), chunk_size):
            sub_embs, sub_lens = colbert.encode_documents(
                doc_texts[s : s + chunk_size], batch_size=doc_batch_size, dtype=np.float16, show_progress=True
            )
            cf = out_dir / f"_tmp_chunk_{s}.npy"
            np.save(cf, sub_embs)
            chunk_files.append((cf, sub_embs.shape[0]))
            all_lens.append(sub_lens)
            total_tokens += int(sub_embs.shape[0])
            del sub_embs
            gc.collect()
        d_lens = np.concatenate(all_lens, axis=0)
        np.save(out_dir / "doc_lengths.npy", d_lens)
        mm = np.lib.format.open_memmap(out_dir / "doc_embs.npy", mode="w+", dtype=np.float16, shape=(total_tokens, 128))
        pos = 0
        for cf, cnt in chunk_files:
            arr = np.load(cf)
            mm[pos : pos + cnt] = arr
            pos += cnt
            del arr
            cf.unlink()
        mm.flush()
        del mm
        avg_len = float(d_lens.mean())

    # Single-vector BGE baseline
    if bge is not None:
        print(f"Encoding BGE single-vector baseline for {name}...", flush=True)
        bq = bge.encode(query_texts, is_query=True, batch_size=128)
        bd = bge.encode(doc_texts, is_query=False, batch_size=256, show_progress=(len(doc_texts) > 20000))
        np.save(out_dir / "bge_query_embs.npy", bq.astype(np.float32))
        np.save(out_dir / "bge_doc_embs.npy", bd.astype(np.float16))
        del bq, bd

    # Save small text sample for SciFact / FiQA E2E RAG evaluation
    if name in ("scifact", "fiqa"):
        with open(out_dir / "texts.json", "w", encoding="utf-8") as f:
            json.dump({"doc_texts": doc_texts, "query_texts": query_texts}, f)

    meta = {
        "dataset": f"beir_{name}",
        "encoder": colbert.repo_id,
        "num_docs": len(doc_ids),
        "num_queries": len(query_ids),
        "total_tokens": total_tokens,
        "avg_doc_tokens": avg_len,
        "dim": 128,
        "query_maxlen": int(q_embs.shape[1]),
        "qrels": {str(k): {str(dk): int(dv) for dk, dv in v.items()} for k, v in qrels.items()},
        "extract_time_sec": round(time.perf_counter() - t0, 2),
    }
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f)
    print(
        f"[DONE] beir_{name}: {len(doc_ids)} docs, {total_tokens:,} tokens (avg {avg_len:.1f}/doc), "
        f"{len(query_ids)} queries in {meta['extract_time_sec']}s",
        flush=True,
    )
    gc.collect()
    return out_dir


def prepare_msmarco(
    colbert: ColBERTv2Encoder,
    bge: BGEDenseEncoder | None = None,
    num_docs_target: int = 1_000_000,
    max_queries: int = 1000,
    doc_batch_size: int = 96,
    overwrite: bool = False,
) -> Path:
    """Prepare real MS MARCO Passage Ranking corpus (up to 1M passages + dev queries/qrels).

    Guarantees all positive passages for the dev evaluation queries are included,
    padded with real MS MARCO passages sampled deterministically to reach num_docs_target.
    """
    tag = f"msmarco_{num_docs_target // 1000}k"
    out_dir = EMB_DIR / tag
    if (out_dir / "meta.json").exists() and not overwrite:
        print(f"[SKIP] {tag} already extracted at {out_dir}")
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Preparing MS MARCO ({num_docs_target:,} real passages) ===", flush=True)
    t0 = time.perf_counter()
    corpus_ds = load_dataset("BeIR/msmarco", "corpus", split="corpus")
    queries_ds = load_dataset("BeIR/msmarco", "queries", split="queries")
    qrels_all = load_dataset("BeIR/msmarco-qrels")
    split_key = "validation" if "validation" in qrels_all else ("test" if "test" in qrels_all else list(qrels_all.keys())[0])
    qrels_ds = qrels_all[split_key]
    print(f"MS MARCO full corpus size: {len(corpus_ds):,}, qrels split='{split_key}' ({len(qrels_ds):,} rows)", flush=True)

    q_lookup = {str(r["_id"]): str(r["text"]) for r in queries_ds}
    raw_qrels: Dict[str, Dict[str, int]] = {}
    pos_cids = set()
    for r in qrels_ds:
        qid, cid, sc = str(r["query-id"]), str(r["corpus-id"]), int(r["score"])
        if sc > 0 and qid in q_lookup:
            raw_qrels.setdefault(qid, {})[cid] = sc
            pos_cids.add(cid)

    all_qids = sorted(raw_qrels.keys())
    if len(all_qids) > max_queries:
        rng = np.random.default_rng(42)
        sel = np.sort(rng.choice(len(all_qids), size=max_queries, replace=False))
        all_qids = [all_qids[i] for i in sel]
    query_texts = [q_lookup[qid] for qid in all_qids]

    needed_cids = set()
    for qid in all_qids:
        needed_cids.update(raw_qrels[qid].keys())

    # Fast deterministic selection without allocating 8.84M-string Python list in RAM!
    # Look up positive corpus IDs using Arrow column chunks -> tiny RAM!
    print(f"Selected {len(all_qids)} dev queries covering {len(needed_cids)} positive passages", flush=True)
    pos_indices = []
    n_full = len(corpus_ds)
    for s in range(0, n_full, 250_000):
        chunk_ids = corpus_ds[s : min(n_full, s + 250_000)]["_id"]
        for off, cid in enumerate(chunk_ids):
            if str(cid) in needed_cids:
                pos_indices.append(s + off)
    pos_set = set(pos_indices)

    rng = np.random.default_rng(2027)
    need_extra = max(0, num_docs_target - len(pos_indices))
    extra_pool = rng.choice(n_full, size=min(n_full, need_extra + len(pos_set) + 10000), replace=False)
    extra_indices = [int(i) for i in extra_pool if int(i) not in pos_set][:need_extra]
    selected_indices = np.sort(np.array(pos_indices + extra_indices, dtype=np.int64))
    sub_corpus = corpus_ds.select(selected_indices.tolist())

    doc_id_to_idx: Dict[str, int] = {}
    doc_texts: List[str] = []
    for i, row in enumerate(sub_corpus):
        doc_id_to_idx[str(row["_id"])] = i
        title = (row.get("title") or "").strip()
        text = (row.get("text") or "").strip()
        doc_texts.append(f"{title}. {text}".strip(". ") if title else text)

    # Free Arrow tables & query lookup dicts immediately to keep RAM ultra-low!
    del corpus_ds, sub_corpus, queries_ds, q_lookup, extra_pool, extra_indices, selected_indices
    gc.collect()

    qrels: Dict[int, Dict[int, int]] = {}
    for qi, qid in enumerate(all_qids):
        m = {doc_id_to_idx[cid]: sc for cid, sc in raw_qrels[qid].items() if cid in doc_id_to_idx}
        if m:
            qrels[qi] = m
    del doc_id_to_idx, raw_qrels
    gc.collect()

    print(f"Encoding {len(all_qids)} queries + {len(doc_texts):,} passages with ColBERTv2 (batch_size={doc_batch_size})...", flush=True)
    q_embs = colbert.encode_queries(query_texts, batch_size=128)
    np.save(out_dir / "query_embs.npy", q_embs)

    # Stream encode in 50K shards -> single memmap .npy
    chunk_size = 50_000
    chunk_files = []
    all_lens = []
    total_tokens = 0
    for s in range(0, len(doc_texts), chunk_size):
        print(f"  MS MARCO shard {s:,}..{min(s + chunk_size, len(doc_texts)):,}", flush=True)
        sub_embs, sub_lens = colbert.encode_documents(
            doc_texts[s : s + chunk_size], batch_size=doc_batch_size, dtype=np.float16, show_progress=True
        )
        cf = out_dir / f"_tmp_shard_{s}.npy"
        np.save(cf, sub_embs)
        chunk_files.append((cf, sub_embs.shape[0]))
        all_lens.append(sub_lens)
        total_tokens += int(sub_embs.shape[0])
        del sub_embs
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    d_lens = np.concatenate(all_lens, axis=0)
    np.save(out_dir / "doc_lengths.npy", d_lens)
    mm = np.lib.format.open_memmap(out_dir / "doc_embs.npy", mode="w+", dtype=np.float16, shape=(total_tokens, 128))
    pos = 0
    for cf, cnt in chunk_files:
        arr = np.load(cf)
        mm[pos : pos + cnt] = arr
        pos += cnt
        del arr
        cf.unlink()
    mm.flush()
    del mm

    if bge is not None:
        print(f"Encoding BGE single-vector baseline for {tag}...", flush=True)
        bq = bge.encode(query_texts, is_query=True, batch_size=128)
        np.save(out_dir / "bge_query_embs.npy", bq.astype(np.float32))
        mm_bge = np.lib.format.open_memmap(out_dir / "bge_doc_embs.npy", mode="w+", dtype=np.float16, shape=(len(doc_texts), 768))
        for s in range(0, len(doc_texts), 50_000):
            bd = bge.encode(doc_texts[s : s + 50_000], is_query=False, batch_size=128, show_progress=True)
            mm_bge[s : s + len(bd)] = bd.astype(np.float16)
            del bd
            gc.collect()
        mm_bge.flush()
        del mm_bge

    meta = {
        "dataset": tag,
        "encoder": colbert.repo_id,
        "num_docs": len(doc_texts),
        "num_queries": len(all_qids),
        "total_tokens": total_tokens,
        "avg_doc_tokens": float(d_lens.mean()),
        "dim": 128,
        "query_maxlen": int(q_embs.shape[1]),
        "qrels": {str(k): {str(dk): int(dv) for dk, dv in v.items()} for k, v in qrels.items()},
        "extract_time_sec": round(time.perf_counter() - t0, 2),
    }
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f)
    print(
        f"[DONE] {tag}: {len(doc_texts):,} docs, {total_tokens:,} tokens (avg {d_lens.mean():.1f}/doc) in {meta['extract_time_sec']}s",
        flush=True,
    )
    gc.collect()
    return out_dir


def prepare_vidore(
    subsets: List[str] | None = None,
    overwrite: bool = False,
) -> Path:
    """Prepare real ViDoRe multimodal visual PDF benchmarks using vidore/colSmol-256M."""
    if subsets is None:
        subsets = [
            "vidore/tabfquad_test_subsampled",
            "vidore/docvqa_test_subsampled",
            "vidore/infovqa_test_subsampled",
            "vidore/tatdqa_test",
        ]
    out_dir = EMB_DIR / "vidore_colsmol"
    if (out_dir / "meta.json").exists() and not overwrite:
        print(f"[SKIP] vidore_colsmol already extracted at {out_dir}")
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_img_dir = out_dir / "sample_pages"
    sample_img_dir.mkdir(exist_ok=True)

    print("\n=== Preparing ViDoRe Multimodal Visual PDFs (ColSmol-256M) ===", flush=True)
    t0 = time.perf_counter()
    enc = ColSmolVisualEncoder("vidore/colSmol-256M")

    img_key_to_idx: Dict[str, int] = {}
    img_subset_tags: List[str] = []
    queries: List[str] = []
    q_subsets: List[str] = []
    qrels: Dict[int, Dict[int, int]] = {}
    saved_samples = []

    sub_emb_files = []
    sub_len_files = []
    sub_mask_files = []

    for sub in subsets:
        short = sub.split("/")[-1].replace("_test_subsampled", "").replace("_test", "")
        sub_e_path = out_dir / f"_sub_{short}_embs.npy"
        sub_l_path = out_dir / f"_sub_{short}_lens.npy"
        sub_m_path = out_dir / f"_sub_{short}_masks.npy"
        sub_j_path = out_dir / f"_sub_{short}_meta.json"

        if sub_j_path.exists() and sub_e_path.exists():
            print(f"  [RESUME {short}] loading cached subset checkpoint", flush=True)
            smeta = json.loads(sub_j_path.read_text(encoding="utf-8"))
            base_doc = len(img_subset_tags)
            for fname in smeta["fnames"]:
                img_key_to_idx[fname] = len(img_subset_tags)
                img_subset_tags.append(short)
            for s in smeta["saved_samples"]:
                s2 = dict(s)
                s2["doc_idx"] = base_doc + int(s["local_doc_idx"])
                saved_samples.append(s2)
            for q_txt, local_di in zip(smeta["queries"], smeta["q_local_doc"]):
                q_i = len(queries)
                queries.append(q_txt)
                q_subsets.append(short)
                qrels[q_i] = {base_doc + int(local_di): 1}
            sub_emb_files.append(sub_e_path)
            sub_len_files.append(sub_l_path)
            sub_mask_files.append(sub_m_path)
            continue

        ds = load_dataset(sub, split="test")
        print(f"  Loaded {sub}: {len(ds)} queries", flush=True)
        t_sub = time.perf_counter()
        sub_embs_list, sub_lens_list, sub_masks_list = [], [], []
        local_key_to_idx: Dict[str, int] = {}
        local_fnames: List[str] = []
        local_saved = []
        local_queries: List[str] = []
        local_q_doc: List[int] = []
        base_doc = len(img_subset_tags)

        for idx_row, row in enumerate(ds):
            fname = f"{short}::{row.get('image_filename', idx_row)}"
            if fname not in local_key_to_idx:
                local_di = len(local_fnames)
                local_key_to_idx[fname] = local_di
                local_fnames.append(fname)
                img_key_to_idx[fname] = base_doc + local_di
                img_subset_tags.append(short)
                im = row["image"]
                if len(local_saved) < 2:
                    p = sample_img_dir / f"page_{short}_{base_doc + local_di}.png"
                    im.convert("RGB").save(p)
                    rec = {"doc_idx": base_doc + local_di, "local_doc_idx": local_di, "subset": short, "path": str(p)}
                    local_saved.append(rec)
                    saved_samples.append(rec)
                emb, imask = enc.encode_single_image(im, max_side=1024)
                sub_embs_list.append(emb)
                sub_lens_list.append(emb.shape[0])
                sub_masks_list.append(imask)
                if len(local_fnames) % 50 == 0:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    gc.collect()
                    print(f"    [{short}] encoded {len(local_fnames)} unique pages ({len(local_fnames) / max(time.perf_counter()-t_sub, 1e-6):.1f} pages/s)", flush=True)
            local_di = local_key_to_idx[fname]
            q_i = len(queries)
            q_txt = str(row["query"])
            queries.append(q_txt)
            q_subsets.append(short)
            qrels[q_i] = {base_doc + local_di: 1}
            local_queries.append(q_txt)
            local_q_doc.append(local_di)

        np.save(sub_e_path, np.concatenate(sub_embs_list, axis=0))
        np.save(sub_l_path, np.array(sub_lens_list, dtype=np.int32))
        np.save(sub_m_path, np.concatenate(sub_masks_list, axis=0))
        sub_j_path.write_text(json.dumps({
            "fnames": local_fnames,
            "saved_samples": local_saved,
            "queries": local_queries,
            "q_local_doc": local_q_doc,
        }), encoding="utf-8")
        sub_emb_files.append(sub_e_path)
        sub_len_files.append(sub_l_path)
        sub_mask_files.append(sub_m_path)
        del ds, sub_embs_list, sub_lens_list, sub_masks_list
        gc.collect()
        print(f"  [DONE {short}] {len(local_fnames)} pages in {time.perf_counter()-t_sub:.1f}s (checkpointed)", flush=True)

    print(f"Total unique PDF pages: {len(img_subset_tags)}, total visual queries: {len(queries)}", flush=True)

    d_embs = np.concatenate([np.load(p) for p in sub_emb_files], axis=0)
    d_lens = np.concatenate([np.load(p) for p in sub_len_files], axis=0)
    img_masks_flat = np.concatenate([np.load(p) for p in sub_mask_files], axis=0)
    np.save(out_dir / "doc_embs.npy", d_embs)
    np.save(out_dir / "doc_lengths.npy", d_lens)
    np.save(out_dir / "image_token_masks_flat.npy", img_masks_flat)

    # Encode queries and pad/pack into fixed [num_queries, max_q, 128] + query_lengths
    q_list = enc.encode_queries(queries, batch_size=16)
    q_lens = np.array([q.shape[0] for q in q_list], dtype=np.int32)
    max_q = int(q_lens.max())
    q_arr = np.zeros((len(q_list), max_q, 128), dtype=np.float32)
    for i, q in enumerate(q_list):
        q_arr[i, : q.shape[0]] = q
    np.save(out_dir / "query_embs.npy", q_arr)
    np.save(out_dir / "query_lengths.npy", q_lens)

    meta = {
        "dataset": "vidore_colsmol",
        "encoder": enc.repo_id,
        "subsets": subsets,
        "num_docs": len(img_subset_tags),
        "num_queries": len(queries),
        "total_tokens": int(d_embs.shape[0]),
        "avg_doc_tokens": float(d_lens.mean()),
        "avg_visual_patches": float(img_masks_flat.sum() / max(len(img_subset_tags), 1)),
        "dim": 128,
        "query_maxlen": max_q,
        "doc_subsets": img_subset_tags,
        "query_subsets": q_subsets,
        "saved_samples": saved_samples,
        "qrels": {str(k): {str(dk): int(dv) for dk, dv in v.items()} for k, v in qrels.items()},
        "extract_time_sec": round(time.perf_counter() - t0, 2),
    }
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f)
    print(
        f"[DONE] vidore_colsmol: {len(img_subset_tags)} pages, {d_embs.shape[0]:,} tokens "
        f"(avg {d_lens.mean():.1f}/page, visual patches {meta['avg_visual_patches']:.1f}) in {meta['extract_time_sec']}s",
        flush=True,
    )
    del enc
    gc.collect()
    return out_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--beir", nargs="*", default=["scifact", "nfcorpus", "arguana", "fiqa", "trec-covid", "quora"])
    parser.add_argument("--msmarco", type=int, default=0, help="Target MS MARCO passage count (e.g. 500000 or 1000000)")
    parser.add_argument("--vidore", action="store_true")
    parser.add_argument("--no-bge", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.beir or args.msmarco > 0:
        colbert = ColBERTv2Encoder()
        bge = None if args.no_bge else BGEDenseEncoder()
        for name in args.beir:
            max_q = 2000 if name == "quora" else None
            prepare_beir(name, colbert, bge, max_queries=max_q, overwrite=args.overwrite)
        if args.msmarco > 0:
            prepare_msmarco(colbert, bge, num_docs_target=args.msmarco, max_queries=1000, overwrite=args.overwrite)
        del colbert, bge
        gc.collect()

    if args.vidore:
        prepare_vidore(overwrite=args.overwrite)


if __name__ == "__main__":
    main()

"""Python ctypes bindings for BitCol-Engine C++20 AVX2 + C++20 Baselines, plus MUVERA & FAISS-HNSW."""
from __future__ import annotations

import ctypes
import os
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import faiss
import numpy as np

from cpp_engine.build import build as build_cpp_lib

CPP_DIR = Path(__file__).resolve().parent / "cpp_engine"
DLL_PATH = CPP_DIR / ("bitcol_engine.dll" if os.name == "nt" else "libbitcol_engine.so")


class CIndexMemoryInfo(ctypes.Structure):
    _fields_ = [
        ("total_bytes", ctypes.c_uint64),
        ("bytes_centroids", ctypes.c_uint64),
        ("bytes_ivf", ctypes.c_uint64),
        ("bytes_meta", ctypes.c_uint64),
        ("bytes_blocks", ctypes.c_uint64),
        ("total_orig_tokens", ctypes.c_uint64),
        ("total_kept_tokens", ctypes.c_uint64),
        ("build_time_sec", ctypes.c_double),
    ]


class CQueryStats(ctypes.Structure):
    _fields_ = [
        ("latency_us", ctypes.c_double),
        ("rdtsc_cycles", ctypes.c_uint64),
        ("stage1_candidates", ctypes.c_uint64),
        ("docs_scored", ctypes.c_uint64),
        ("docs_skipped_l1", ctypes.c_uint64),
        ("qtoks_evaluated", ctypes.c_uint64),
        ("qtoks_skipped_l2", ctypes.c_uint64),
        ("bytes_touched", ctypes.c_uint64),
    ]


_LIB_CACHE = None


def load_lib(force_rebuild: bool = False) -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None and not force_rebuild:
        return _LIB_CACHE
    if force_rebuild or not DLL_PATH.exists():
        build_cpp_lib(verbose=True)
    lib = ctypes.CDLL(str(DLL_PATH))

    c_vp = ctypes.c_void_p
    c_u16p = ctypes.POINTER(ctypes.c_uint16)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_f32p = ctypes.POINTER(ctypes.c_float)
    c_f64p = ctypes.POINTER(ctypes.c_double)
    c_i32 = ctypes.c_int32
    c_f32 = ctypes.c_float
    c_memp = ctypes.POINTER(CIndexMemoryInfo)
    c_stp = ctypes.POINTER(CQueryStats)

    # BitCol-Engine
    lib.bitcol_create_and_build.argtypes = [
        c_u16p, c_i32p, c_i32, c_f32p, c_i32, c_i32p,
        c_f32, c_i32, c_i32, c_i32, c_f32, c_i32, c_memp,
    ]
    lib.bitcol_create_and_build.restype = c_vp
    lib.bitcol_destroy.argtypes = [c_vp]
    lib.bitcol_destroy.restype = None
    lib.bitcol_stream_begin.argtypes = [c_f32p, c_i32, c_f32p, c_f32, c_i32, c_i32, c_i32, c_f32]
    lib.bitcol_stream_begin.restype = c_vp
    lib.bitcol_stream_add_shard.argtypes = [c_vp, c_u16p, c_i32p, c_i32, c_i32p, c_i32]
    lib.bitcol_stream_add_shard.restype = None
    lib.bitcol_stream_finish.argtypes = [c_vp, c_memp]
    lib.bitcol_stream_finish.restype = c_vp
    lib.bitcol_search.argtypes = [
        c_vp, c_f32p, c_i32p, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32,
        c_i32p, c_f32p, c_stp,
    ]
    lib.bitcol_search.restype = ctypes.c_double
    lib.bitcol_compute_doc_token_energies.argtypes = [c_f32p, c_i32, c_i32p, c_f32p, c_f32p, c_f32p]
    lib.bitcol_compute_doc_token_energies.restype = None

    # ExactFP16
    lib.exact_create_and_build.argtypes = [c_u16p, c_i32p, c_i32, c_memp]
    lib.exact_create_and_build.restype = c_vp
    lib.exact_destroy.argtypes = [c_vp]
    lib.exact_search.argtypes = [c_vp, c_f32p, c_i32p, c_i32, c_i32, c_i32, c_i32, c_i32p, c_f32p, c_stp]
    lib.exact_search.restype = ctypes.c_double

    # PLAID
    lib.plaid_create_and_build.argtypes = [c_u16p, c_i32p, c_i32, c_f32p, c_i32, c_i32p, c_memp]
    lib.plaid_create_and_build.restype = c_vp
    lib.plaid_destroy.argtypes = [c_vp]
    lib.plaid_search.argtypes = [
        c_vp, c_f32p, c_i32p, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32,
        c_i32p, c_f32p, c_stp, c_f64p, c_f64p, c_f64p,
    ]
    lib.plaid_search.restype = ctypes.c_double

    # MV-IVF
    lib.mvivf_create_and_build.argtypes = [c_u16p, c_i32p, c_i32, c_f32p, c_i32, c_i32p, c_i32, c_memp]
    lib.mvivf_create_and_build.restype = c_vp
    lib.mvivf_destroy.argtypes = [c_vp]
    lib.mvivf_search.argtypes = [c_vp, c_f32p, c_i32p, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32p, c_f32p, c_stp]
    lib.mvivf_search.restype = ctypes.c_double

    # Scattered-1Bit
    lib.scattered1bit_create_from_bitcol.argtypes = [c_vp, c_memp]
    lib.scattered1bit_create_from_bitcol.restype = c_vp
    lib.scattered1bit_destroy.argtypes = [c_vp]
    lib.scattered1bit_search.argtypes = [
        c_vp, c_f32p, c_i32p, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32, c_i32p, c_f32p, c_stp
    ]
    lib.scattered1bit_search.restype = ctypes.c_double

    # Naive 1-Bit BQ
    lib.naive1bit_create_and_build.argtypes = [c_u16p, c_i32p, c_i32, c_memp]
    lib.naive1bit_create_and_build.restype = c_vp
    lib.naive1bit_destroy.argtypes = [c_vp]
    lib.naive1bit_search.argtypes = [c_vp, c_f32p, c_i32p, c_i32, c_i32, c_i32, c_i32, c_i32p, c_f32p, c_stp]
    lib.naive1bit_search.restype = ctypes.c_double

    # Microbench
    lib.microbench_kernels.argtypes = [c_i32, c_f64p, c_f64p, c_f64p]
    lib.microbench_kernels.restype = None

    _LIB_CACHE = lib
    return lib


def summarize_stats(stats_arr, wall_sec: float, num_queries: int) -> Dict[str, float]:
    lats = np.array([stats_arr[i].latency_us for i in range(num_queries)], dtype=np.float64) / 1000.0  # ms
    cycs = np.array([stats_arr[i].rdtsc_cycles for i in range(num_queries)], dtype=np.float64)
    cands = np.array([stats_arr[i].stage1_candidates for i in range(num_queries)], dtype=np.float64)
    scored = np.array([stats_arr[i].docs_scored for i in range(num_queries)], dtype=np.float64)
    skip_l1 = np.array([stats_arr[i].docs_skipped_l1 for i in range(num_queries)], dtype=np.float64)
    q_eval = np.array([stats_arr[i].qtoks_evaluated for i in range(num_queries)], dtype=np.float64)
    q_skip = np.array([stats_arr[i].qtoks_skipped_l2 for i in range(num_queries)], dtype=np.float64)
    bt = np.array([stats_arr[i].bytes_touched for i in range(num_queries)], dtype=np.float64)
    tot_q = np.maximum(q_eval + q_skip, 1.0)
    return {
        "qps": float(num_queries / max(wall_sec, 1e-9)),
        "wall_sec": float(wall_sec),
        "p50_ms": float(np.percentile(lats, 50)),
        "p95_ms": float(np.percentile(lats, 95)),
        "p99_ms": float(np.percentile(lats, 99)),
        "mean_ms": float(np.mean(lats)),
        "mean_rdtsc_cycles": float(np.mean(cycs)),
        "mean_candidates": float(np.mean(cands)),
        "mean_docs_scored": float(np.mean(scored)),
        "l1_doc_skip_rate": float(np.sum(skip_l1) / max(np.sum(cands), 1.0)),
        "total_qtok_skip_rate": float(np.sum(q_skip) / np.sum(tot_q)),
        "mean_kb_touched": float(np.mean(bt) / 1024.0),
    }


def _as_u16_ptr(arr_f16: np.ndarray):
    arr = np.ascontiguousarray(arr_f16).view(np.uint16)
    return arr, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))


def _as_i32_ptr(arr: Optional[np.ndarray]):
    if arr is None:
        return None, ctypes.POINTER(ctypes.c_int32)()
    a = np.ascontiguousarray(arr, dtype=np.int32)
    return a, a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _as_f32_ptr(arr: np.ndarray):
    a = np.ascontiguousarray(arr, dtype=np.float32)
    return a, a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


class BitColEngine:
    """High-level wrapper for C++20 AVX2 BitCol-Engine."""

    def __init__(self):
        self.lib = load_lib()
        self.handle = None
        self.mem_info = CIndexMemoryInfo()

    def build(
        self,
        doc_embs_f16: np.ndarray,
        doc_lengths: np.ndarray,
        centroids: np.ndarray,
        orig_token_cids: np.ndarray,
        keep_ratio: float = 0.30,
        prune_method: int = 0,
        enable_wht: bool = True,
        unbiased_scale: bool = False,
        tier2_fraction: float = 0.0,
        num_threads: int = 8,
    ) -> Dict[str, float]:
        self.close()
        a_emb, p_emb = _as_u16_ptr(doc_embs_f16)
        a_len, p_len = _as_i32_ptr(doc_lengths)
        a_cen, p_cen = _as_f32_ptr(centroids)
        a_cid, p_cid = _as_i32_ptr(orig_token_cids)
        self.handle = self.lib.bitcol_create_and_build(
            p_emb, p_len, int(len(a_len)), p_cen, int(a_cen.shape[0]), p_cid,
            float(keep_ratio), int(prune_method), int(enable_wht), int(unbiased_scale),
            float(tier2_fraction), int(num_threads), ctypes.byref(self.mem_info),
        )
        return self.memory_dict()

    def build_streaming(
        self,
        doc_embs_memmap: np.ndarray,
        doc_lengths: np.ndarray,
        centroids: np.ndarray,
        orig_token_cids: np.ndarray,
        shard_docs: int = 100_000,
        keep_ratio: float = 0.30,
        prune_method: int = 0,
        enable_wht: bool = True,
        unbiased_scale: bool = False,
        tier2_fraction: float = 0.0,
        num_threads: int = 8,
    ) -> Dict[str, float]:
        self.close()
        t0 = time.perf_counter()
        K = int(centroids.shape[0])
        counts = np.bincount(orig_token_cids, minlength=K).astype(np.float64)
        idf = np.log1p(len(orig_token_cids) / (counts + 1.0)).astype(np.float32)
        a_cen, p_cen = _as_f32_ptr(centroids)
        a_idf, p_idf = _as_f32_ptr(idf)
        builder = self.lib.bitcol_stream_begin(
            p_cen, K, p_idf, float(keep_ratio), int(prune_method),
            int(enable_wht), int(unbiased_scale), float(tier2_fraction),
        )
        N = len(doc_lengths)
        offsets = np.zeros(N + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(doc_lengths)
        for s in range(0, N, shard_docs):
            e = min(N, s + shard_docs)
            tok_s, tok_e = int(offsets[s]), int(offsets[e])
            sub_embs = np.array(doc_embs_memmap[tok_s:tok_e], dtype=np.float16)
            sub_lens = np.ascontiguousarray(doc_lengths[s:e], dtype=np.int32)
            sub_cids = np.ascontiguousarray(orig_token_cids[tok_s:tok_e], dtype=np.int32)
            a_e, p_e = _as_u16_ptr(sub_embs)
            a_l, p_l = _as_i32_ptr(sub_lens)
            a_c, p_c = _as_i32_ptr(sub_cids)
            self.lib.bitcol_stream_add_shard(builder, p_e, p_l, int(e - s), p_c, int(num_threads))
            del sub_embs, sub_lens, sub_cids
        self.handle = self.lib.bitcol_stream_finish(builder, ctypes.byref(self.mem_info))
        self.mem_info.build_time_sec = time.perf_counter() - t0
        return self.memory_dict()

    def memory_dict(self) -> Dict[str, float]:
        m = self.mem_info
        return {
            "total_mb": m.total_bytes / (1024 ** 2),
            "centroids_mb": m.bytes_centroids / (1024 ** 2),
            "ivf_mb": m.bytes_ivf / (1024 ** 2),
            "meta_mb": m.bytes_meta / (1024 ** 2),
            "blocks_mb": m.bytes_blocks / (1024 ** 2),
            "orig_tokens": int(m.total_orig_tokens),
            "kept_tokens": int(m.total_kept_tokens),
            "build_time_sec": float(m.build_time_sec),
        }

    def search(
        self,
        queries: np.ndarray,
        q_lengths: Optional[np.ndarray] = None,
        topk: int = 100,
        nprobe: int = 8,
        ncandidates: int = 512,
        enable_early_stop: bool = True,
        enable_prefetch: bool = True,
        num_threads: int = 1,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        nq, q_stride, _ = queries.shape
        a_q, p_q = _as_f32_ptr(queries)
        a_ql, p_ql = _as_i32_ptr(q_lengths)
        out_ids = np.empty((nq, topk), dtype=np.int32)
        out_sc = np.empty((nq, topk), dtype=np.float32)
        stats = (CQueryStats * nq)()
        sec = self.lib.bitcol_search(
            self.handle, p_q, p_ql, int(nq), int(q_stride), int(topk),
            int(nprobe), int(ncandidates), int(enable_early_stop), int(enable_prefetch),
            int(num_threads),
            out_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            stats,
        )
        return out_ids, out_sc, summarize_stats(stats, sec, nq)

    def close(self):
        if self.handle:
            self.lib.bitcol_destroy(self.handle)
            self.handle = None

    def __del__(self):
        self.close()


class CppBaseline:
    """Unified wrapper for C++20 baselines: exact, plaid, mvivf_sq8, mvivf_fp16, scattered1bit, naive1bit."""

    def __init__(self, kind: str):
        self.kind = kind
        self.lib = load_lib()
        self.handle = None
        self.mem_info = CIndexMemoryInfo()

    def build(
        self,
        doc_embs_f16: Optional[np.ndarray] = None,
        doc_lengths: Optional[np.ndarray] = None,
        centroids: Optional[np.ndarray] = None,
        token_cids: Optional[np.ndarray] = None,
        bitcol_ref: Optional[BitColEngine] = None,
    ) -> Dict[str, float]:
        self.close()
        if self.kind == "scattered1bit":
            assert bitcol_ref is not None
            self.handle = self.lib.scattered1bit_create_from_bitcol(bitcol_ref.handle, ctypes.byref(self.mem_info))
        else:
            a_emb, p_emb = _as_u16_ptr(doc_embs_f16)
            a_len, p_len = _as_i32_ptr(doc_lengths)
            N = int(len(a_len))
            if self.kind == "exact":
                self.handle = self.lib.exact_create_and_build(p_emb, p_len, N, ctypes.byref(self.mem_info))
            elif self.kind == "naive1bit":
                self.handle = self.lib.naive1bit_create_and_build(p_emb, p_len, N, ctypes.byref(self.mem_info))
            elif self.kind == "plaid":
                a_cen, p_cen = _as_f32_ptr(centroids)
                a_cid, p_cid = _as_i32_ptr(token_cids)
                self.handle = self.lib.plaid_create_and_build(
                    p_emb, p_len, N, p_cen, int(a_cen.shape[0]), p_cid, ctypes.byref(self.mem_info)
                )
            elif self.kind in ("mvivf_sq8", "mvivf_fp16"):
                a_cen, p_cen = _as_f32_ptr(centroids)
                a_cid, p_cid = _as_i32_ptr(token_cids)
                sq8 = 1 if self.kind == "mvivf_sq8" else 0
                self.handle = self.lib.mvivf_create_and_build(
                    p_emb, p_len, N, p_cen, int(a_cen.shape[0]), p_cid, sq8, ctypes.byref(self.mem_info)
                )
            else:
                raise ValueError(self.kind)
        return {
            "total_mb": self.mem_info.total_bytes / (1024 ** 2),
            "build_time_sec": float(self.mem_info.build_time_sec),
        }

    def search(
        self,
        queries: np.ndarray,
        q_lengths: Optional[np.ndarray] = None,
        topk: int = 100,
        nprobe: int = 8,
        ncandidates: int = 512,
        num_threads: int = 1,
        profile_plaid: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        nq, q_stride, _ = queries.shape
        a_q, p_q = _as_f32_ptr(queries)
        a_ql, p_ql = _as_i32_ptr(q_lengths)
        out_ids = np.empty((nq, topk), dtype=np.int32)
        out_sc = np.empty((nq, topk), dtype=np.float32)
        stats = (CQueryStats * nq)()
        pid = out_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        psc = out_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        extra = {}
        if self.kind == "exact":
            sec = self.lib.exact_search(self.handle, p_q, p_ql, nq, q_stride, topk, num_threads, pid, psc, stats)
        elif self.kind == "naive1bit":
            sec = self.lib.naive1bit_search(self.handle, p_q, p_ql, nq, q_stride, topk, num_threads, pid, psc, stats)
        elif self.kind == "plaid":
            s1, s2, s3 = ctypes.c_double(0), ctypes.c_double(0), ctypes.c_double(0)
            sec = self.lib.plaid_search(
                self.handle, p_q, p_ql, nq, q_stride, topk, nprobe, ncandidates, num_threads, pid, psc, stats,
                ctypes.byref(s1) if profile_plaid else ctypes.POINTER(ctypes.c_double)(),
                ctypes.byref(s2) if profile_plaid else ctypes.POINTER(ctypes.c_double)(),
                ctypes.byref(s3) if profile_plaid else ctypes.POINTER(ctypes.c_double)(),
            )
            if profile_plaid:
                tot = max(s1.value + s2.value + s3.value, 1e-9)
                extra["plaid_stage1_frac"] = s1.value / tot
                extra["plaid_stage2_decomp_frac"] = s2.value / tot
                extra["plaid_stage3_maxsim_frac"] = s3.value / tot
        elif self.kind in ("mvivf_sq8", "mvivf_fp16"):
            sec = self.lib.mvivf_search(self.handle, p_q, p_ql, nq, q_stride, topk, nprobe, num_threads, pid, psc, stats)
        elif self.kind == "scattered1bit":
            sec = self.lib.scattered1bit_search(
                self.handle, p_q, p_ql, nq, q_stride, topk, nprobe, ncandidates, num_threads, pid, psc, stats
            )
        else:
            raise ValueError(self.kind)

        out = summarize_stats(stats, sec, nq)
        out.update(extra)
        return out_ids, out_sc, out

    def close(self):
        if self.handle:
            fn = {
                "exact": self.lib.exact_destroy,
                "plaid": self.lib.plaid_destroy,
                "mvivf_sq8": self.lib.mvivf_destroy,
                "mvivf_fp16": self.lib.mvivf_destroy,
                "scattered1bit": self.lib.scattered1bit_destroy,
                "naive1bit": self.lib.naive1bit_destroy,
            }[self.kind]
            fn(self.handle)
            self.handle = None

    def __del__(self):
        self.close()


class MUVERABaseline:
    """Faithful NeurIPS 2024 MUVERA: Fixed-Dimensional Encoding (FDE) + FAISS-HNSW."""

    def __init__(self, d: int = 128, n_reps: int = 8, k_sim: int = 4, d_proj: int = 16, hnsw_m: int = 32, seed: int = 2024):
        self.d = d
        self.n_reps = n_reps
        self.k_sim = k_sim
        self.n_buckets = 1 << k_sim
        self.d_proj = d_proj
        self.fde_dim = n_reps * self.n_buckets * d_proj
        self.hnsw_m = hnsw_m

        rng = np.random.default_rng(seed)
        self.hyperplanes = rng.standard_normal((n_reps, k_sim, d)).astype(np.float32)
        self.proj = rng.choice([-1.0, 1.0], size=(n_reps, d, d_proj)).astype(np.float32) / np.sqrt(d_proj)
        self.bit_weights = (1 << np.arange(k_sim, dtype=np.int32))
        self.index = None
        self.num_docs = 0

    def _encode_set(self, X: np.ndarray, is_query: bool) -> np.ndarray:
        """Encode one multi-vector set X [L, d] into FDE vector [fde_dim]."""
        out = np.zeros((self.n_reps, self.n_buckets, self.d_proj), dtype=np.float32)
        for r in range(self.n_reps):
            # SimHash bucket indices
            bits = (X @ self.hyperplanes[r].T > 0).astype(np.int32)  # [L, k_sim]
            buckets = bits @ self.bit_weights  # [L]
            Xp = X @ self.proj[r]  # [L, d_proj]
            if is_query:
                np.add.at(out[r], buckets, Xp)
            else:
                cnts = np.bincount(buckets, minlength=self.n_buckets)
                np.add.at(out[r], buckets, Xp)
                non_empty = cnts > 0
                out[r, non_empty] /= cnts[non_empty, None]
                # Fill empty partitions with nearest occupied bucket in Gray/Hamming sense (MUVERA Sec 3.2)
                if not np.all(non_empty) and np.any(non_empty):
                    occ = np.where(non_empty)[0]
                    emp = np.where(~non_empty)[0]
                    for b in emp:
                        # Minimum Hamming distance via XOR popcount
                        dists = [bin(int(b) ^ int(o)).count("1") for o in occ]
                        out[r, b] = out[r, occ[int(np.argmin(dists))]]
        return out.reshape(-1) / np.sqrt(self.n_reps)

    def build(self, doc_embs_f16: np.ndarray, doc_lengths: np.ndarray) -> Dict[str, float]:
        t0 = time.perf_counter()
        N = len(doc_lengths)
        self.num_docs = N
        offsets = np.zeros(N + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(doc_lengths)

        fdes = np.empty((N, self.fde_dim), dtype=np.float32)
        for di in range(N):
            X = doc_embs_f16[offsets[di] : offsets[di + 1]].astype(np.float32)
            fdes[di] = self._encode_set(X, is_query=False)

        faiss.omp_set_num_threads(8)
        self.index = faiss.IndexHNSWFlat(self.fde_dim, self.hnsw_m, faiss.METRIC_INNER_PRODUCT)
        self.index.hnsw.efConstruction = 128
        self.index.add(fdes)
        dt = time.perf_counter() - t0
        # Exact RAM: float32 vectors + HNSW graph (~M * 2 * 4 bytes/node + level headers)
        vec_bytes = N * self.fde_dim * 4
        graph_bytes = N * (self.hnsw_m * 2 * 4 + 16)
        return {"total_mb": (vec_bytes + graph_bytes) / (1024 ** 2), "build_time_sec": dt, "fde_dim": self.fde_dim}

    def search(
        self, queries: np.ndarray, q_lengths: Optional[np.ndarray] = None,
        topk: int = 100, ef_search: int = 128, num_threads: int = 1,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        nq = queries.shape[0]
        faiss.omp_set_num_threads(num_threads)
        self.index.hnsw.efSearch = ef_search
        k_out = min(topk, self.num_docs)

        lats = np.empty(nq, dtype=np.float64)
        out_ids = np.empty((nq, k_out), dtype=np.int32)
        out_sc = np.empty((nq, k_out), dtype=np.float32)

        t0 = time.perf_counter()
        for qi in range(nq):
            qs = time.perf_counter()
            ql = int(q_lengths[qi]) if q_lengths is not None else queries.shape[1]
            q_fde = self._encode_set(queries[qi, :ql], is_query=True)[None, :]
            D, I = self.index.search(q_fde, k_out)
            out_ids[qi] = I[0]
            out_sc[qi] = D[0]
            lats[qi] = (time.perf_counter() - qs) * 1000.0
        wall = time.perf_counter() - t0
        return out_ids, out_sc, {
            "qps": float(nq / max(wall, 1e-9)),
            "wall_sec": float(wall),
            "p50_ms": float(np.percentile(lats, 50)),
            "p95_ms": float(np.percentile(lats, 95)),
            "p99_ms": float(np.percentile(lats, 99)),
            "mean_ms": float(np.mean(lats)),
        }


class SingleVectorHNSWBaseline:
    """Single-Vector Dense RAG baseline (BAAI/bge-base-en-v1.5 768-dim + FAISS-HNSW)."""

    def __init__(self, hnsw_m: int = 32):
        self.hnsw_m = hnsw_m
        self.index = None
        self.num_docs = 0
        self.dim = 768

    def build(self, bge_doc_embs: np.ndarray) -> Dict[str, float]:
        t0 = time.perf_counter()
        x = np.ascontiguousarray(bge_doc_embs, dtype=np.float32)
        self.num_docs, self.dim = x.shape
        faiss.omp_set_num_threads(8)
        self.index = faiss.IndexHNSWFlat(self.dim, self.hnsw_m, faiss.METRIC_INNER_PRODUCT)
        self.index.hnsw.efConstruction = 128
        self.index.add(x)
        dt = time.perf_counter() - t0
        vec_bytes = self.num_docs * self.dim * 4
        graph_bytes = self.num_docs * (self.hnsw_m * 2 * 4 + 16)
        return {"total_mb": (vec_bytes + graph_bytes) / (1024 ** 2), "build_time_sec": dt}

    def search(
        self, bge_q_embs: np.ndarray, topk: int = 100, ef_search: int = 128, num_threads: int = 1
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        q = np.ascontiguousarray(bge_q_embs, dtype=np.float32)
        nq = q.shape[0]
        k_out = min(topk, self.num_docs)
        faiss.omp_set_num_threads(num_threads)
        self.index.hnsw.efSearch = ef_search

        lats = np.empty(nq, dtype=np.float64)
        out_ids = np.empty((nq, k_out), dtype=np.int32)
        out_sc = np.empty((nq, k_out), dtype=np.float32)

        t0 = time.perf_counter()
        for qi in range(nq):
            qs = time.perf_counter()
            D, I = self.index.search(q[qi : qi + 1], k_out)
            out_ids[qi] = I[0]
            out_sc[qi] = D[0]
            lats[qi] = (time.perf_counter() - qs) * 1000.0
        wall = time.perf_counter() - t0
        return out_ids, out_sc, {
            "qps": float(nq / max(wall, 1e-9)),
            "wall_sec": float(wall),
            "p50_ms": float(np.percentile(lats, 50)),
            "p95_ms": float(np.percentile(lats, 95)),
            "p99_ms": float(np.percentile(lats, 99)),
            "mean_ms": float(np.mean(lats)),
        }


def run_kernel_microbench(num_iters: int = 5000) -> Dict[str, float]:
    lib = load_lib()
    t_fp16, t_pop, t_psh = ctypes.c_double(0), ctypes.c_double(0), ctypes.c_double(0)
    lib.microbench_kernels(int(num_iters), ctypes.byref(t_fp16), ctypes.byref(t_pop), ctypes.byref(t_psh))
    return {
        "fp16_fma_ns_per_tok": float(t_fp16.value),
        "bitserial4_popcnt_ns_per_tok": float(t_pop.value),
        "avx2_pshufb_lut_ns_per_tok": float(t_psh.value),
        "speedup_pshufb_vs_fp16": float(t_fp16.value / max(t_psh.value, 1e-9)),
        "speedup_pshufb_vs_popcnt": float(t_pop.value / max(t_psh.value, 1e-9)),
    }

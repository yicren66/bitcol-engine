# BitCol-Engine: Sub-10 GiB In-Memory Multi-Vector RAG Indexing

Official reproducibility artifact for the PVLDB Vol. 20 (VLDB 2027) submission:  
**"BitCol-Engine: Sub-10 GiB In-Memory Multi-Vector RAG Indexing via Token-Energy Pruning and Asymmetric 1-Bit Residual Blocks."**

---

## 1. Repository Structure

```text
.
├── code/
│   ├── cpp_engine/                    # Pure C++20 AVX2/FMA/F16C/POPCNT/BMI2 engine & baselines
│   │   ├── wht_rotate.hpp             # 2-round FWHT (P = H D2 H D1) + double_to_fp16_ceil()
│   │   ├── token_pruner.hpp           # Query-free TEPF-v2 pruning & weighted spherical folding
│   │   ├── residual_1bit_pack.hpp     # 64B cache-line aligned 1(+2)-bit transposed blocks + StreamingBitColBuilder
│   │   ├── simd_maxsim.hpp            # L1-resident AVX2 PSHUFB nibble-LUT kernel + tail masking (K_c <= 65,536)
│   │   ├── safe_early_stop.hpp        # Stage-1A tiled GEMM, 12B AoS DocAccum, Theorem 1 FP64 safe early stop
│   │   ├── baselines_cpp.hpp          # Native C++20 Exact FP16, PLAID-C++, MV-IVF (SQ8/FP16), Scattered-1b, Naive-1b
│   │   ├── engine_api.cpp             # C ABI exports + kernel micro-benchmark
│   │   ├── build.py                   # Cross-platform C++20 build script (Linux .so / Windows .dll)
│   │   └── test_p0_bounds_k65536.cpp  # Standalone unit tests: fp16_ceil (100K) & K_c=65,536 tail-masked Thm. 1
│   ├── bitcol_wrapper.py              # Python ctypes wrapper + FAISS-HNSW & MUVERA FDE baselines
│   ├── encoders.py                    # Frozen ColBERTv2, BGE-base-en-v1.5, and ColSmol-256M extractors
│   ├── gpu_kmeans.py                  # Fast PyTorch/FAISS coarse k-means clustering & assignment
│   ├── metrics.py                     # NDCG@10, MRR@10, Recall@K evaluation
│   ├── prepare_datasets.py            # Automated BEIR, ViDoRe PDFs, and MS MARCO 500K preparation
│   ├── analyze_motivation_and_probe.py# Unpruned quantization probe (Table 2)
│   ├── bench_main_and_ablations.py    # Initial main benchmark & pruning/quantization Pareto sweeps (Table 7)
│   ├── bench_scalability.py           # MS MARCO 50K--500K scaling benchmark utilities
│   ├── bench_e2e_rag.py               # Qwen3-1.7B end-to-end RAG evaluation utilities
│   ├── run_revision_experiments.py    # Unified benchmark runner (--part main|ablations|energy|rss|rag)
│   ├── plot_flowcharts_v2.py          # Generates Fig. 3 (Offline TEPF-v2) & Fig. 6 (Online Thm. 1)
│   ├── plot_vldb_figs_v2.py           # Generates Figs. 1, 2, 5, 7 from verified raw JSONs
│   └── plot_vldb_figs.py              # Generates Fig. 4 (ViDoRe PDF patch-energy heatmaps)
├── data/
│   └── results/                       # Verified raw JSON outputs tracing 100% of paper tables & figures
│       ├── main_benchmarks_v2.json    # Table 4, Fig. 1, Fig. 2(c), Fig. 5(d)
│       ├── ablations_v2.json          # Table 6 (Layout 5-run), Table 8 (20-cfg Thm. 1), Fig. 5(b–c)
│       ├── offline_energy_probe.json  # Fig. 2(a–b), Sec. 3.3 FiQA entity/numeric slice
│       ├── scalability_rss_v2.json    # Table 9, Fig. 7(a, b, d)
│       ├── e2e_rag_fiqa_v2.json       # Table 10 (Qwen3-1.7B Context Lexical Grounding + 95% CIs)
│       ├── step1_motivation_and_probe.json  # Table 2
│       ├── ablations_beir_fiqa.json   # Table 6 (Quant), Table 7 (FiQA), Fig. 7(c)
│       └── ablations_vidore_colsmol.json    # Table 6 (Quant), Table 7 (ViDoRe)
├── requirements.txt
└── LICENSE
```

---

## 2. Hardware & Software Requirements

- **CPU:** x86-64 processor with `AVX2`, `FMA`, `F16C`, `POPCNT`, and `BMI2` (paper host: Intel Core i7-13620H, 10C/16T, 48 KiB L1d/P-core, 24 MiB L3, 16 GiB RAM).
- **C++ Compiler:** Clang 16+ (paper: Clang 22.1.8) or GCC 11+ supporting `-std=c++20 -O3 -mavx2 -mfma -mpopcnt -mbmi2 -mf16c` (or zero-config `pip install ziglang` fallback on Windows/Linux).
- **Python:** Python 3.10+ (`pip install -r requirements.txt`).
- **GPU (Optional):** Used *only* for offline embedding extraction (`prepare_datasets.py`), coarse $k$-means (`gpu_kmeans.py`), and local `Qwen/Qwen3-1.7B` RAG generation (`--part rag`); all retrieval indexing and query serving run strictly on CPU.

---

## 3. Quick Verification (< 1 Minute, No Dataset Download Required)

### 3.1 Build C++20 Engine & Run P0 Bounds / $K_c = 65{,}536$ Unit Tests
```bash
# One-command build (.so on Linux / .dll on Windows) + standalone P0 unit tests:
#   - 100K samples verifying double_to_fp16_ceil() has 0 downward rounding violations
#   - Full K_c = 65,536 test (tier2=0.0 and tier2=0.25) verifying 0 sentinel collisions,
#     0.0 SIMD-vs-scalar drift, and 0/0 Theorem 1 set/ordered mismatches
python code/cpp_engine/build.py --test
```
*(Alternatively, on Linux/macOS with system Clang/GCC, you may compile `code/cpp_engine/test_p0_bounds_k65536.cpp` directly via `clang++ -std=c++20 -O3 -mavx2 -mfma -mpopcnt -mbmi2 -mf16c -Icode/cpp_engine code/cpp_engine/test_p0_bounds_k65536.cpp -o test_p0_bounds_k65536 && ./test_p0_bounds_k65536`.)*

Expected output ends with: `ALL P0 UNIT TESTS PASSED!`

### 3.2 Regenerate All Paper Flowcharts & Result Figures from Verified JSONs
```bash
python code/plot_flowcharts_v2.py
python code/plot_vldb_figs_v2.py
```
Outputs vector PDFs (TrueType embedded, 0 Type 3 fonts) and 300-DPI PNGs into `image/`.

---

## 4. Full End-to-End Benchmark Reproduction

### 4.1 Prepare Datasets & Extract Frozen Embeddings
Downloads public BEIR (`scifact`, `nfcorpus`, `arguana`, `fiqa`), ViDoRe PDFs (`tabfquad`, `docvqa`, `infovqa`, `tatdqa`), and MS MARCO 500K passages, extracting embeddings using frozen `colbert-ir/colbertv2.0`, `BAAI/bge-base-en-v1.5`, and `vidore/colSmol-256M`:
```bash
python code/prepare_datasets.py --datasets scifact nfcorpus arguana fiqa vidore msmarco500k
```

### 4.2 Run All Paper Experiment Suites
```bash
# Unpruned quantization probe (Table 2)
python code/analyze_motivation_and_probe.py

# Main equal-depth Top-100 & Top-10 benchmarks + paired bootstrap 95% CIs + kernel microbench (Table 4, Fig. 1, Fig. 2c, Fig. 5d)
python code/run_revision_experiments.py --part main

# Separated 5-run layout vs. SafeES ablations + 20-config Theorem 1 verification (Tables 6, 8; Fig. 5b–c)
python code/run_revision_experiments.py --part ablations

# Exposure-normalized Lorenz, offline TEPF-v2 energy hit capture, FiQA entity/numeric slice (Fig. 2a–b, Sec. 3.3)
python code/run_revision_experiments.py --part energy

# MS MARCO 50K--500K streaming build, RSS accounting, 1--16T thread scaling & 8.84M structural model (Table 9, Fig. 7)
python code/run_revision_experiments.py --part rss

# End-to-end FiQA RAG with local Qwen/Qwen3-1.7B: Context Lexical Grounding (CLG) & 95% paired CIs (Table 10)
python code/run_revision_experiments.py --part rag
```

---

## 5. Paper-to-Artifact Traceability Map

| Paper Element | Raw Data Source | Generating Script |
| :--- | :--- | :--- |
| **Table 2** (Quantization probe) | `data/results/step1_motivation_and_probe.json` | `code/analyze_motivation_and_probe.py` |
| **Table 4 & Fig. 1** (Equal-depth main results) | `data/results/main_benchmarks_v2.json` | `code/run_revision_experiments.py --part main`, `code/plot_vldb_figs_v2.py` |
| **Fig. 2(a–b)** & Sec. 3.3 entity slice | `data/results/offline_energy_probe.json` | `code/run_revision_experiments.py --part energy`, `code/plot_vldb_figs_v2.py` |
| **Fig. 2(c)** (Separate-pass PLAID-C++ stages) | `data/results/main_benchmarks_v2.json` | `code/run_revision_experiments.py --part main`, `code/plot_vldb_figs_v2.py` |
| **Fig. 3 & Fig. 6** (Offline/Online flowcharts) | Architecture + Algs. 1–3 | `code/plot_flowcharts_v2.py` |
| **Fig. 4** (ViDoRe PDF patch energy heatmaps) | Real ViDoRe PDFs + `bitcol_compute_doc_token_energies` | `code/plot_vldb_figs.py` |
| **Table 6, Table 8 & Fig. 5** (Layout, SafeES, Kernel) | `data/results/ablations_v2.json`, `main_benchmarks_v2.json`, `ablations_beir_fiqa.json`, `ablations_vidore_colsmol.json` | `code/run_revision_experiments.py --part ablations`, `code/plot_vldb_figs_v2.py` |
| **Table 7 & Fig. 7(c)** (Pruning Pareto) | `data/results/ablations_beir_fiqa.json`, `ablations_vidore_colsmol.json` | `code/bench_main_and_ablations.py`, `code/plot_vldb_figs_v2.py` |
| **Table 9 & Fig. 7(a,b,d)** (MS MARCO scaling & RSS) | `data/results/scalability_rss_v2.json` | `code/run_revision_experiments.py --part rss`, `code/plot_vldb_figs_v2.py` |
| **Table 10** (End-to-end Qwen3-1.7B RAG CLG) | `data/results/e2e_rag_fiqa_v2.json` | `code/run_revision_experiments.py --part rag` |

---

## 6. License

Released under the **MIT License** (see [LICENSE](LICENSE)).

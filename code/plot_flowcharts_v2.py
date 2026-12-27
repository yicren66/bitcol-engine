"""Generate publication-grade vector flowcharts for BitCol-Engine (PVLDB 2027).

Follows sci-skills-scientific-figures visual standards:
  - Colorblind-safe Okabe-Ito / PVLDB semantic palette
  - Embedded TrueType fonts (pdf.fonttype=42), >=7pt effective print size at 7.0in width
  - Explicit orthogonal arrow routing with zero box/text overlaps
  - Generates both vector PDF (for LaTeX) and 300-DPI PNG (for Visual QA)

Outputs:
  1) image/fig_flow_offline_tepf.{pdf,png}   -- Offline Streaming Build & TEPF-v2 Pipeline (Sec. 3)
  2) image/fig_flow_online_earlystop.{pdf,png} -- Online Two-Stage Query & Theorem 1 Flowchart (Sec. 5)
"""
from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, FancyArrowPatch

ROOT = Path(__file__).resolve().parent.parent
IMG_DIR = ROOT / "image"
PAPER_FIG_DIR = ROOT / "paper" / "bitcol_vldb2027" / "figures"
IMG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.fontset": "dejavusans",
})

# Colorblind-safe semantic palette (high contrast, subtle fills)
PAL = {
    "slate":   ("#F1F5F9", "#475569", "#0F172A"),
    "amber":   ("#FFFBEB", "#B45309", "#78350F"),
    "coral":   ("#FEF2F2", "#B91C1C", "#7F1D1D"),
    "purple":  ("#F5F3FF", "#6D28D9", "#4C1D95"),
    "blue":    ("#EFF6FF", "#1D4ED8", "#1E3A8A"),
    "emerald": ("#ECFDF5", "#047857", "#064E3B"),
    "teal":    ("#F0FDFA", "#0F766E", "#134E4A"),
}


def draw_band(ax, x, y, w, h, title, bg="#F8FAFC", edge="#CBD5E1", title_color="#334155", title_pos="top", title_xoff=0.14):
    rect = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
        facecolor=bg, edgecolor=edge, linewidth=1.0, linestyle="--", zorder=1
    )
    ax.add_patch(rect)
    if title_pos == "bottom":
        ax.text(
            x + title_xoff, y + 0.08, title,
            fontsize=8.2, fontweight="bold", color=title_color,
            ha="left", va="bottom", zorder=2
        )
    else:
        ax.text(
            x + title_xoff, y + h - 0.11, title,
            fontsize=8.2, fontweight="bold", color=title_color,
            ha="left", va="top", zorder=2
        )


def draw_box(ax, x, y, w, h, title, subtitle="", style="blue", lw=1.3, title_fs=8.4, sub_fs=7.1):
    fc, ec, tc = PAL[style]
    box = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.10",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(box)
    cx, cy = x + w / 2.0, y + h / 2.0
    if subtitle:
        ax.text(cx, cy + h * 0.17, title, fontsize=title_fs, fontweight="bold",
                color=tc, ha="center", va="center", zorder=4)
        ax.text(cx, cy - h * 0.20, subtitle, fontsize=sub_fs,
                color="#1E293B", ha="center", va="center", linespacing=1.18, zorder=4)
    else:
        ax.text(cx, cy, title, fontsize=title_fs, fontweight="bold",
                color=tc, ha="center", va="center", zorder=4)


def draw_diamond(ax, cx, cy, w, h, title, subtitle="", style="emerald", lw=1.4, title_fs=7.9, sub_fs=6.8):
    fc, ec, tc = PAL[style]
    pts = [(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)]
    poly = Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3)
    ax.add_patch(poly)
    if subtitle:
        ax.text(cx, cy + h * 0.11, title, fontsize=title_fs, fontweight="bold",
                color=tc, ha="center", va="center", zorder=4)
        ax.text(cx, cy - h * 0.14, subtitle, fontsize=sub_fs,
                color="#1E293B", ha="center", va="center", linespacing=1.12, zorder=4)
    else:
        ax.text(cx, cy, title, fontsize=title_fs, fontweight="bold",
                color=tc, ha="center", va="center", zorder=4)


def draw_arrow(ax, p1, p2, color="#334155", lw=1.25, ls="-", rad=0.0, label="", lpos=0.5, loff=(0, 0.08), lfs=7.0):
    arr = FancyArrowPatch(
        p1, p2,
        arrowstyle="-|>,head_length=5.0,head_width=3.0",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=5,
        shrinkA=0, shrinkB=0,
    )
    ax.add_patch(arr)
    if label:
        lx = p1[0] + (p2[0] - p1[0]) * lpos + loff[0]
        ly = p1[1] + (p2[1] - p1[1]) * lpos + loff[1]
        ax.text(lx, ly, label, fontsize=lfs, fontweight="bold", color=color,
                ha="center", va="center", zorder=6,
                bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.85))


def draw_poly_arrow(ax, pts, color="#334155", lw=1.25, ls="-", label="", lpt=None, lfs=7.0):
    xs = [p[0] for p in pts[:-1]]
    ys = [p[1] for p in pts[:-1]]
    if len(pts) >= 2:
        ax.plot([p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]],
                color=color, linewidth=lw, linestyle=ls, solid_capstyle="round", solid_joinstyle="round", zorder=5)
        draw_arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls)
    if label and lpt is not None:
        ax.text(lpt[0], lpt[1], label, fontsize=lfs, fontweight="bold", color=color,
                ha="center", va="center", zorder=6,
                bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.88))


# =============================================================================
# FLOWCHART 1: Offline Streaming Build & TEPF-v2 Pipeline (Section 3)
# =============================================================================
def build_flowchart_offline():
    fig, ax = plt.subplots(figsize=(10.2, 4.15))
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 4.15)
    ax.axis("off")

    # Background phase bands
    draw_band(ax, 0.12, 1.38, 2.18, 2.66, "1. Streaming Corpus Prep", bg="#FFFDF7", edge="#E2B96F", title_color="#92400E")
    draw_band(ax, 2.44, 1.38, 4.16, 2.66, "2. Query-Free TEPF-v2 Pruning & Folding (Per Doc, Parallel)", bg="#FFF9F9", edge="#E5989B", title_color="#991B1B")
    draw_band(ax, 6.74, 1.38, 3.34, 2.66, "3. WHT + Asymmetric 1(+2)b Packing", bg="#F9F8FF", edge="#B49DF2", title_color="#5B21B6")
    draw_band(ax, 0.12, 0.06, 9.96, 1.14, "4. Compact In-Memory Index Store  (Measured: 4.5-364 MiB; Structural 8.84M Est.: 6.24 GiB Index / 7.10 GiB 8T Serving)", bg="#F4F8FF", edge="#93C5FD", title_color="#1E3A8A", title_pos="bottom")

    # Band 1: Corpus Prep
    draw_box(ax, 0.26, 2.86, 1.90, 0.84,
             "FP16 Token Shards", "Disk memmap (25K-100K docs)\n$D_i \\in \\mathbb{R}^{L_i \\times 128}$; free after pack",
             style="slate", title_fs=8.1, sub_fs=6.8)
    draw_box(ax, 0.26, 1.56, 1.90, 0.94,
             "Coarse k-Means & IDF", "Train $K_c \\leq 65{,}536$ centroids $\\mathcal{C}$\n$\\mathrm{idf}_k = \\ln(1 + M/(n_k{+}1))$\nRotate $\\tilde{\\mathcal{C}} = P\\mathcal{C}$; drop $\\mathcal{C}$",
             style="amber", title_fs=8.1, sub_fs=6.7)
    draw_arrow(ax, (1.21, 2.86), (1.21, 2.52), color="#92400E")

    # Band 2: TEPF-v2
    draw_box(ax, 2.58, 2.92, 1.82, 0.78,
             "Global IDF Surprise $g_t$", "$\\mathrm{idf}_{c(t)}(1 + \\beta\\|d_t - c_{c(t)}\\|_2)$\nFlags rare entities & numbers",
             style="coral", title_fs=8.0, sub_fs=6.7)
    draw_box(ax, 2.58, 1.96, 1.82, 0.78,
             "4th-Order Gram Uniq. $u_t$", "$u_t = (\\sum_b \\mathrm{clip}(\\langle d_t,d_b\\rangle,0,1)^4)^{-1}$\n$O(L^2)$ leverage proxy (AVX2)",
             style="coral", title_fs=8.0, sub_fs=6.7)
    draw_box(ax, 4.66, 2.86, 1.80, 0.84,
             "Energy & Seeding", "$E_t = u_t^{0.55} g_t^{0.45}$ (query-free)\nSubmodular greedy ($\\gamma{=}0.35$)\nto select $L'_i = \\lceil\\rho L_i\\rceil$ seeds",
             style="coral", title_fs=8.0, sub_fs=6.7)
    draw_box(ax, 4.66, 1.56, 1.80, 0.96,
             "Spherical Folding & Sort", "$I{=}3$ iters $\\sqrt{E_t}$-weighted k-means\non $\\mathbb{S}^{d-1}$; sort desc. by $\\tilde{E}_k$\nTop-$k_2$ placed at $0..k_2{-}1$",
             style="coral", title_fs=8.0, sub_fs=6.7)

    # Arrows Band 1 -> Band 2
    draw_poly_arrow(ax, [(2.16, 3.28), (2.56, 3.28)], color="#475569")
    draw_poly_arrow(ax, [(2.16, 2.04), (2.34, 2.04), (2.34, 3.16), (2.56, 3.16)], color="#B45309", ls="--")
    draw_poly_arrow(ax, [(2.16, 3.12), (2.40, 3.12), (2.40, 2.35), (2.56, 2.35)], color="#475569")
    # Arrows inside Band 2
    draw_arrow(ax, (4.40, 3.30), (4.64, 3.30), color="#B91C1C")
    draw_poly_arrow(ax, [(4.40, 2.35), (4.53, 2.35), (4.53, 3.10), (4.64, 3.10)], color="#B91C1C")
    draw_arrow(ax, (5.56, 2.86), (5.56, 2.54), color="#B91C1C")

    # Band 3: WHT + Quantization + 64B Packing
    draw_box(ax, 6.88, 2.86, 3.06, 0.84,
             "2-Round FWHT & MMSE 1(+2)b", "$\\tilde{a}_t = H D_2 H D_1 a_t$ ($O(d\\log d)$); $r_t = \\tilde{a}_t - \\tilde{c}_{c(t)}$\n$b_t^{(1)}{=}\\mathrm{sign}(r_t),\\; \\hat{s}_t^{(1)}{=}\\|r_t\\|_1/d$ (+ Tier-2 on $t{<}k_2$)",
             style="purple", title_fs=8.0, sub_fs=6.7)
    draw_box(ax, 6.88, 1.56, 3.06, 0.96,
             "64B Transposed Pack & Ceil Bounds", "256B 16-tok strips + 128B 8-tok tail (no sentinel!)\nuint16 cids $\\in [0,K_c{-}1]$ ($K_c{\\leq}65{,}536$ supported)\nFP64 -> fp16_ceil($\\alpha_{\\max}$), fp16_ceil($e_{\\max}$)",
             style="purple", title_fs=8.0, sub_fs=6.7)

    # Band 2 -> Band 3
    draw_poly_arrow(ax, [(6.46, 2.04), (6.64, 2.04), (6.64, 3.28), (6.86, 3.28)], color="#6D28D9")
    draw_arrow(ax, (8.41, 2.86), (8.41, 2.54), color="#6D28D9")

    # Band 4: In-Memory Store (4 aligned artifacts, placed cleanly above bottom-left band title)
    draw_box(ax, 0.26, 0.36, 2.08, 0.68,
             "Rotated Centroids $\\tilde{\\mathcal{C}}$", "FP32 $[K_c \\times 128]$ (2-32 MiB)",
             style="blue", title_fs=8.0, sub_fs=6.8)
    draw_box(ax, 2.56, 0.36, 2.28, 0.68,
             "Dedup Doc-IVF (CSR)", "Sorted unique uint32 doc IDs\n4 B per unique $(k, D_i)$ pair",
             style="blue", title_fs=8.0, sub_fs=6.8)
    draw_box(ax, 5.06, 0.36, 2.34, 0.68,
             "DocMeta Array (16 B/doc)", "[off (8B), $L'$, $k_2$, $\\alpha_{\\max}^{\\mathrm{ceil}}$, $e_{\\max}^{\\mathrm{ceil}}$]",
             style="blue", title_fs=8.0, sub_fs=6.8)
    draw_box(ax, 7.62, 0.36, 2.32, 0.68,
             "64B blocks_arena", "Contiguous cache-aligned blocks\n(~80% of total index bytes)",
             style="blue", title_fs=8.0, sub_fs=6.8)

    # Arrows into Band 4 (clean routing in the gap y=1.18..1.38, ZERO text crossing!)
    draw_arrow(ax, (1.21, 1.56), (1.21, 1.06), color="#1D4ED8", ls="--")
    draw_poly_arrow(ax, [(7.55, 1.56), (7.55, 1.29), (3.70, 1.29), (3.70, 1.06)], color="#1D4ED8", ls="--")
    draw_poly_arrow(ax, [(8.41, 1.56), (8.41, 1.24), (6.23, 1.24), (6.23, 1.06)], color="#1D4ED8", ls="--")
    draw_poly_arrow(ax, [(9.20, 1.56), (9.20, 1.29), (8.78, 1.29), (8.78, 1.06)], color="#1D4ED8", ls="--")

    plt.tight_layout(pad=0.15)
    for ext in ("pdf", "png"):
        out = IMG_DIR / f"fig_flow_offline_tepf.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
    if PAPER_FIG_DIR.is_dir():
        shutil.copy2(IMG_DIR / "fig_flow_offline_tepf.pdf", PAPER_FIG_DIR / "fig_flow_offline_tepf.pdf")
    plt.close(fig)
    print("Saved fig_flow_offline_tepf.{pdf,png}")


# =============================================================================
# FLOWCHART 2: Online Two-Stage Query & Theorem 1 Safe Early Termination (Sec. 5)
# =============================================================================
def build_flowchart_online():
    fig, ax = plt.subplots(figsize=(10.4, 5.0))
    ax.set_xlim(0, 10.4)
    ax.set_ylim(0, 5.0)
    ax.axis("off")

    # Background stage bands (ample vertical separation so ZERO text overlaps!)
    draw_band(ax, 0.12, 2.98, 4.18, 1.90, "Stage 1A: Query Rotation, L1 LUTs & Tiled Centroid GEMM", bg="#F9F8FF", edge="#B49DF2", title_color="#5B21B6")
    draw_band(ax, 4.46, 2.98, 5.82, 1.90, "Stage 1B: Coarse IVF Probing & 12B AoS DocAccum (Lemma 1)", bg="#FFFDF7", edge="#E2B96F", title_color="#92400E")
    draw_band(ax, 0.12, 0.08, 10.16, 2.58, "Stage 2: Decompression-Free AVX2 Scoring & Theorem 1 Safe Early Termination (FP64 Accum + Deterministic Ties)", bg="#F2FBF7", edge="#6EE7B7", title_color="#065F46", title_xoff=1.05)

    # Stage 1A boxes (shifted +0.44)
    draw_box(ax, 0.26, 3.60, 1.18, 0.92,
             "Query $Q$", "$m$ FP32 toks\nRotate $\\tilde{Q}{=}QP^\\top$",
             style="slate", title_fs=8.1, sub_fs=6.8)
    draw_box(ax, 1.66, 3.92, 2.48, 0.68,
             "L1-Resident Nibble LUTs", "32x16 int8 LUTs (512B/tok, 16 KiB L1)\nFP64 $B_j^{\\mathrm{LUT}} \\cdot (1 + 6u_{32})$ exact bound",
             style="purple", title_fs=7.9, sub_fs=6.6)
    draw_box(ax, 1.66, 3.10, 2.48, 0.68,
             "4-Query Tiled AVX2 GEMM", "$T = \\tilde{Q}\\tilde{\\mathcal{C}}^\\top$ (4x less centroid traffic)\nStride $K_c$; track $T_{\\max} = \\max(1,|T_{j,k}|)$",
             style="purple", title_fs=7.9, sub_fs=6.6)

    draw_poly_arrow(ax, [(1.44, 4.18), (1.64, 4.18)], color="#6D28D9")
    draw_poly_arrow(ax, [(1.44, 3.90), (1.54, 3.90), (1.54, 3.44), (1.64, 3.44)], color="#6D28D9")

    # Stage 1B boxes (shifted +0.44)
    draw_box(ax, 4.62, 3.18, 1.72, 1.34,
             "Top-$n_p$ Partition", "nth_element on $T_j$\nProbed set $\\mathcal{P}_j$ and\nfloor $\\theta_j$ ($T_{j,k}{\\leq}\\theta_j\\;\\forall k{\\notin}\\mathcal{P}_j$)",
             style="amber", title_fs=8.0, sub_fs=6.7)
    draw_box(ax, 6.56, 3.18, 1.74, 1.34,
             "12B AoS DocAccum", "Scatter $\\delta_{j,k}{=}T_{j,k}{-}\\theta_j$\nover dedup CSR IVF\n1 cache line/update;\nexact excess $E(D_i)$",
             style="amber", title_fs=8.0, sub_fs=6.7)
    draw_box(ax, 8.52, 3.18, 1.62, 1.34,
             "Rank & Order", "Top-$n_c$ pool $\\mathcal{S}(Q)$\nsorted desc. by $E(D_i)$;\nSort query $\\pi$ by\nascending $\\theta_j$ (desc. IDF)",
             style="amber", title_fs=8.0, sub_fs=6.7)

    draw_poly_arrow(ax, [(4.14, 3.44), (4.60, 3.44)], color="#B45309")
    draw_arrow(ax, (6.34, 3.85), (6.54, 3.85), color="#B45309")
    draw_arrow(ax, (8.30, 3.85), (8.50, 3.85), color="#B45309")

    # Connector from Stage 1B to Stage 2 (cleanly in gap y=2.82!)
    draw_poly_arrow(ax, [(9.33, 3.18), (9.33, 2.82), (0.98, 2.82), (0.98, 1.98)], color="#047857",
                    label="Candidate stream $(E_i, i) \\in \\mathcal{S}(Q)$ + query order $\\pi$", lpt=(5.2, 2.82), lfs=6.9)

    # Stage 2 flow (main lane y=1.12..2.02, loop-back cleanly at y=2.24 well below title at y=2.55!)
    draw_box(ax, 0.26, 1.18, 1.46, 0.78,
             "1. Level-1 Bound", "Read 16B DocMeta\nFP64 $U^{(0)} = E_i + \\epsilon_{\\mathrm{fp}}$\n$+\\sum u_j^{\\mathrm{base}}$ (0 block B)",
             style="emerald", title_fs=7.8, sub_fs=6.5)

    draw_diamond(ax, 2.48, 1.57, 1.24, 0.92,
                 "L1 Prune?", "$U^{(0)} < \\tau_K$",
                 style="emerald", title_fs=7.6, sub_fs=6.7)

    draw_box(ax, 3.44, 1.12, 2.40, 0.90,
             "2. AVX2 PSHUFB Kernel (tok $j{=}\\pi[s]$)", "32 nibble lookups/slice -> int16 acc\nTail-mask $t{\\geq}L'$ to $-10^9$ (no sentinel!)\nFuse scales (+T2), clamp $\\leq 1$; return $(m_j, M_j)$",
             style="coral", title_fs=7.8, sub_fs=6.5)

    draw_box(ax, 6.10, 1.18, 1.56, 0.78,
             "3. Level-2 Update", "Piggybacked $M_j$ (0 reads)\n$U^{(s)} \\!-\\!= (u_j - m_j)$\nFP64 score $\\!+\\!= m_j$",
             style="emerald", title_fs=7.8, sub_fs=6.5)

    draw_diamond(ax, 8.32, 1.57, 1.14, 0.90,
                 "L2 Abort?", "$U^{(s)} < \\tau_K$",
                 style="emerald", title_fs=7.5, sub_fs=6.6)

    draw_box(ax, 9.26, 1.14, 0.90, 0.86,
             "Top-$K$\nHeap $\\mathcal{H}$", "FP64 score;\nmin doc_id\ntie-break",
             style="blue", title_fs=7.7, sub_fs=6.4)

    # Bottom outcome strip inside Stage 2
    draw_box(ax, 1.72, 0.22, 1.52, 0.56,
             "Skip Block (Next Doc)", "Zero arena bytes read",
             style="slate", title_fs=7.4, sub_fs=6.4)
    draw_box(ax, 7.50, 0.22, 1.64, 0.56,
             "Abort Early (Next Doc)", "Skips 11%-26% q-tok evals\n0/0 Thm. 1 mismatches",
             style="slate", title_fs=7.4, sub_fs=6.4)

    # Main arrows in Stage 2
    draw_arrow(ax, (1.72, 1.57), (1.86, 1.57), color="#047857")
    draw_arrow(ax, (3.10, 1.57), (3.42, 1.57), color="#047857", label="No", lpos=0.45, loff=(0, 0.13), lfs=6.8)
    draw_arrow(ax, (2.48, 1.11), (2.48, 0.80), color="#B91C1C", label="Yes", lpos=0.5, loff=(0.20, 0), lfs=6.8)
    draw_arrow(ax, (5.84, 1.57), (6.08, 1.57), color="#B91C1C")
    draw_arrow(ax, (7.66, 1.57), (7.75, 1.57), color="#047857")
    draw_arrow(ax, (8.32, 1.12), (8.32, 0.80), color="#B91C1C", label="Yes", lpos=0.5, loff=(0.21, 0), lfs=6.8)
    draw_arrow(ax, (8.89, 1.57), (9.24, 1.57), color="#1D4ED8", label="s=m", lpos=0.45, loff=(0, 0.16), lfs=6.6)

    # Loop-back arrow cleanly at y=2.22 (0.33 in below Stage 2 band header!)
    draw_poly_arrow(
        ax,
        [(8.32, 2.02), (8.32, 2.23), (4.64, 2.23), (4.64, 2.04)],
        color="#0F766E", lw=1.25,
        label="No & $s < m$: next query token $j = \\pi[s{+}1]$",
        lpt=(6.48, 2.23), lfs=6.8
    )

    # Subtle read/bound footnote inside Stage 2
    ax.text(4.64, 0.48,
            "Reads: L1 LUTs (16 KiB) + row $T_j$ + 64B blocks_arena\n"
            "Derived FP margin: $\\epsilon_{\\mathrm{fp}} = u_{32}(2m E_i + 8m T_{\\max})$",
            fontsize=6.7, color="#334155", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CBD5E1", linewidth=0.8))

    plt.tight_layout(pad=0.15)
    for ext in ("pdf", "png"):
        out = IMG_DIR / f"fig_flow_online_earlystop.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
    if PAPER_FIG_DIR.is_dir():
        shutil.copy2(IMG_DIR / "fig_flow_online_earlystop.pdf", PAPER_FIG_DIR / "fig_flow_online_earlystop.pdf")
    plt.close(fig)
    print("Saved fig_flow_online_earlystop.{pdf,png}")


if __name__ == "__main__":
    build_flowchart_offline()
    build_flowchart_online()

"""Generate publication-grade vector PDF figures for the CogSci 2027 paper
directly from verified JSON outputs of Unified Two-Tree SNML TRELLIS.

All figures are sized 1:1 to CogSci text width (7.00 in) with rendered font
sizes >= 7.0-9.0 pt and legends placed clear of all data points and bars.

Produces:
  - figures/fig1_architecture.pdf   (Full-width 3-panel TRELLIS-v1-style infographic)
  - figures/fig2_grammar_curves.pdf (2-panel: G1/G2 Parse F1 & Production curves, n=12 blind)
  - figures/fig3_chess_cs73.pdf     (2-panel: Unified 2-Tree Chase & Simon curves + Master controls)
  - figures/fig4_psych_profiles.pdf (3-panel: Saffran 2001, T&N 2007 pattern, cross-paradigm ablations)
"""
from __future__ import annotations

import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
RES = os.path.join(ROOT, "experiments", "v3", "results", "snml_v2")
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "font.size": 8.2,
    "axes.titlesize": 8.3,
    "axes.labelsize": 7.8,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# TRELLIS v1 infographic palette (exact visual lineage)
PRIM_FILL  = "#f3a9a4"
PRIM_EDGE  = "#8a4844"
CHUNK_FILL = "#a8c5f0"
CHUNK_EDGE = "#3a5e8a"
CAND_FILL  = "#b69ecf"
CAND_EDGE  = "#5d3f7d"
CTX_DARK   = "#1f6f4a"
CTX_FILL   = "#d4efe0"
CNT_DARK   = "#245d9b"
CNT_FILL   = "#d5e6f8"
GOLD_DARK  = "#a85d17"
GOLD_FILL  = "#fef0d5"

C_BLUE   = "#1f5aa6"
C_TEAL   = "#0e8a7d"
C_ORANGE = "#d96b1f"
C_PURPLE = "#6f42c1"
C_RED    = "#c0392b"
C_GRAY   = "#6c757d"
C_DARK   = "#222222"


def _panel_box(ax, x, y, w, h, number, title):
    """TRELLIS-v1 style bordered panel with dark header bar and numbered white badge."""
    hdr_h = 0.44
    # Outer white panel
    ax.add_patch(mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.08",
        facecolor="white", edgecolor="#333333", linewidth=1.05, zorder=1
    ))
    # Dark header bar
    ax.add_patch(mpatches.FancyBboxPatch(
        (x + 0.04, y + h - hdr_h - 0.04), w - 0.08, hdr_h,
        boxstyle="round,pad=0.0,rounding_size=0.06",
        facecolor="#191919", edgecolor="#191919", linewidth=0.5, zorder=2
    ))
    # White number circle
    cx = x + 0.28
    cy = y + h - hdr_h / 2 - 0.04
    ax.add_patch(mpatches.Circle((cx, cy), 0.145, facecolor="white", edgecolor="none", zorder=3))
    ax.text(cx, cy - 0.005, str(number), ha="center", va="center",
            fontsize=8.2, fontweight="bold", color="#191919", family="sans-serif", zorder=4)
    ax.text(cx + 0.22, cy, title, ha="left", va="center",
            fontsize=8.0, fontweight="bold", color="white", family="serif", zorder=4)
    return (x, y, w, h - hdr_h - 0.08)


def _mini_tree(ax, cx, cy, scale, title, title_color, hi_path=(), basic_nodes=(), shape="left"):
    """Crisp 4-level Cobweb tree silhouette matching TRELLIS v1."""
    s = scale
    if shape == "right":
        nodes = {
            "r": (cx, cy + 1.15 * s),
            "L": (cx - 0.68 * s, cy + 0.58 * s),
            "R": (cx + 0.68 * s, cy + 0.58 * s),
            "LL": (cx - 1.05 * s, cy),
            "LR": (cx - 0.35 * s, cy),
            "RL": (cx + 0.35 * s, cy),
            "RR": (cx + 1.05 * s, cy),
            "RRL": (cx + 0.80 * s, cy - 0.55 * s),
            "RRR": (cx + 1.30 * s, cy - 0.55 * s),
        }
        edges = [("r", "L"), ("r", "R"), ("L", "LL"), ("L", "LR"), ("R", "RL"), ("R", "RR"), ("RR", "RRL"), ("RR", "RRR")]
    else:
        nodes = {
            "r": (cx, cy + 1.15 * s),
            "L": (cx - 0.68 * s, cy + 0.58 * s),
            "R": (cx + 0.68 * s, cy + 0.58 * s),
            "LL": (cx - 1.05 * s, cy),
            "LR": (cx - 0.35 * s, cy),
            "RL": (cx + 0.35 * s, cy),
            "RR": (cx + 1.05 * s, cy),
            "LLL": (cx - 1.30 * s, cy - 0.55 * s),
            "LLR": (cx - 0.80 * s, cy - 0.55 * s),
        }
        edges = [("r", "L"), ("r", "R"), ("L", "LL"), ("L", "LR"), ("R", "RL"), ("R", "RR"), ("LL", "LLL"), ("LL", "LLR")]

    for a, b in edges:
        ax.add_line(Line2D([nodes[a][0], nodes[b][0]], [nodes[a][1], nodes[b][1]],
                           color="#555555", lw=0.85, zorder=2))
    rad = 0.145 * s
    for k, (nx, ny) in nodes.items():
        fc = "#c4c4c4" if k in hi_path else "white"
        ax.add_patch(mpatches.Circle((nx, ny), rad, facecolor=fc, edgecolor="#333333", lw=0.95, zorder=3))
        if k in basic_nodes:
            ax.add_patch(mpatches.Circle((nx, ny), rad * 1.65, facecolor="none", edgecolor="#c0392b",
                                         lw=1.1, ls="--", zorder=4))
    ax.text(cx, cy + 1.48 * s, title, ha="center", va="bottom",
            fontsize=8.0, fontweight="bold", color=title_color, family="serif", zorder=4)
    return nodes


def _prim_box(ax, cx, cy, w, h, text, fs=7.3):
    ax.add_patch(mpatches.FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.05",
        facecolor=PRIM_FILL, edgecolor=PRIM_EDGE, lw=1.0, zorder=3
    ))
    ax.text(cx, cy - 0.008, text, ha="center", va="center", fontsize=fs, color="#1a1a1a", zorder=4)


def _chunk_circ(ax, cx, cy, r, label="", fill=CHUNK_FILL, edge=CHUNK_EDGE, fs=7.1):
    ax.add_patch(mpatches.Circle((cx, cy), r, facecolor=fill, edgecolor=edge, lw=1.2, zorder=4))
    if label:
        ax.text(cx, cy - 0.005, label, ha="center", va="center", fontsize=fs, fontweight="bold", color="#1a1a1a", zorder=5)


def make_fig1():
    """Fig 1: Full-width (7.00 in) 3-panel TRELLIS-v1-style unified 1D/2D infographic."""
    fig, ax = plt.subplots(figsize=(7.00, 2.24))
    ax.set_xlim(0.0, 14.0)
    ax.set_ylim(0.0, 4.76)
    ax.axis("off")

    PY, PH = 0.08, 4.60
    # 3 equal panels with clean arrow gaps
    pw1, pw2, pw3 = 4.35, 4.70, 4.35
    x1 = 0.06
    x2 = x1 + pw1 + 0.24
    x3 = x2 + pw2 + 0.24

    # ------------------------------------------------------------------
    # Panel 1: Categorize outer context (T_ctx)
    # ------------------------------------------------------------------
    p1 = _panel_box(ax, x1, PY, pw1, PH, 1, "Categorize context ($T_{\\mathrm{ctx}}$)")
    cx0, cy0, cw, ch = p1
    _mini_tree(ax, cx0 + cw * 0.50, cy0 + 2.60, scale=0.66,
               title="Context Cobweb Tree ($T_{\\mathrm{ctx}}$)", title_color=CTX_DARK,
               hi_path=("r", "R", "RL"), basic_nodes=("R", "LL"), shape="right")
    ax.text(cx0 + cw * 0.50, cy0 + 2.00, "basic-level category cut",
            ha="center", va="center", fontsize=6.6, style="italic", color="#555555", zorder=4)

    # Divider into 1D (left) and 2D (right) inputs feeding T_ctx
    ax.add_line(Line2D([cx0 + 0.16, cx0 + cw - 0.16], [cy0 + 1.76, cy0 + 1.76],
                       color="#dddddd", lw=0.8, zorder=2))

    # 1D sequence snippet (left half)
    ax.text(cx0 + cw * 0.27, cy0 + 1.56, "1D: context & anchors", ha="center", va="center",
            fontsize=5.8, fontweight="bold", color=CTX_DARK, zorder=4)
    w_xs = [cx0 + 0.52, cx0 + 1.18, cx0 + 1.84]
    for wx, wd in zip(w_xs, ["the", "big", "boy"]):
        _prim_box(ax, wx, cy0 + 1.12, 0.56, 0.36, wd, fs=6.9)
    # Closure pills beneath
    ax.add_patch(mpatches.FancyBboxPatch(
        (cx0 + 0.12, cy0 + 0.28), 2.12, 0.44,
        boxstyle="round,pad=0.0,rounding_size=0.05",
        facecolor=CTX_FILL, edgecolor=CTX_DARK, lw=0.85, zorder=3
    ))
    ax.text(cx0 + 1.18, cy0 + 0.50, "opener $<0 \\;\\to\\;$ closer $>0$",
            ha="center", va="center", fontsize=5.35, color="#1a1a1a", zorder=4)

    # Vertical dotted split
    ax.add_line(Line2D([cx0 + cw * 0.545, cx0 + cw * 0.545], [cy0 + 0.20, cy0 + 1.66],
                       color="#dddddd", lw=0.8, ls=":", zorder=2))

    # 2D 3x3 chess corner (right half)
    ax.text(cx0 + cw * 0.775, cy0 + 1.56, "2D: 8-nbr surround", ha="center", va="center",
            fontsize=5.8, fontweight="bold", color=CTX_DARK, zorder=4)
    gx0, gy0, gsz = cx0 + cw * 0.59, cy0 + 0.28, 0.38
    grid_pcs = {(0, 0): "R", (1, 0): "K", (0, 1): "P", (1, 1): "P", (2, 1): "P", (0, 2): "N"}
    for r in range(3):
        for c in range(3):
            fc = "#eef6f1" if (r + c) % 2 == 0 else "#d3e6dc"
            ax.add_patch(mpatches.Rectangle((gx0 + c * gsz, gy0 + r * gsz), gsz, gsz,
                                            facecolor=fc, edgecolor="#6a8a77", lw=0.6, zorder=3))
            pc = grid_pcs.get((c, r))
            if pc:
                col_t = CNT_DARK if pc != "N" else GOLD_DARK
                ax.text(gx0 + (c + 0.5) * gsz, gy0 + (r + 0.5) * gsz, pc,
                        ha="center", va="center", fontsize=6.9, fontweight="bold", color=col_t, zorder=4)
    # Tiny 8-neighbor arrows from center (1,1)
    ax.annotate("", xy=(gx0 + 0.5 * gsz, gy0 + 2.3 * gsz), xytext=(gx0 + 1.3 * gsz, gy0 + 1.7 * gsz),
                arrowprops=dict(arrowstyle="-|>,head_width=0.10,head_length=0.10", lw=0.75, color=GOLD_DARK), zorder=5)

    # ------------------------------------------------------------------
    # Panel 2: Compose chunks & store templates (T_cnt)
    # ------------------------------------------------------------------
    p2 = _panel_box(ax, x2, PY, pw2, PH, 2, "Compose & store ($T_{\\mathrm{cnt}}$)")
    cx0, cy0, cw, ch = p2

    # Left half: concrete 1D parse tree in exact TRELLIS v1 style!
    lx = [cx0 + 0.42 + 0.56 * i for i in range(5)]
    ly_leaf = cy0 + 1.25
    ly_np = cy0 + 2.18
    ly_cand = cy0 + 3.08
    words = ["the", "boy", "eats", "a", "cake"]
    np1_x = (lx[0] + lx[1]) / 2
    # Edges for committed NP
    for ex in (lx[0], lx[1]):
        ax.add_line(Line2D([np1_x, ex], [ly_np - 0.20, ly_leaf + 0.19], color="#555555", lw=0.9, zorder=2))
    # Dotted candidate edges
    fx = [np1_x, lx[2], lx[3], lx[4]]
    fy = [ly_np, ly_leaf, ly_leaf, ly_leaf]
    cxs = [(fx[i] + fx[i + 1]) / 2 for i in range(3)]
    for i, ccx in enumerate(cxs):
        for j in (i, i + 1):
            ax.add_line(Line2D([ccx, fx[j]], [ly_cand - 0.18, fy[j] + 0.19],
                               color=CAND_EDGE, lw=0.85, ls=":", zorder=2))
        _chunk_circ(ax, ccx, ly_cand, 0.175, fill=CAND_FILL, edge=CAND_EDGE)
    for wx, wd in zip(lx, words):
        _prim_box(ax, wx, ly_leaf, 0.49, 0.36, wd, fs=6.5)
    _chunk_circ(ax, np1_x, ly_np, 0.20, label="NP", fs=6.7)
    ax.text(cx0 + 1.54, cy0 + 3.60, "1D Closure Merge", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color=CAND_EDGE, zorder=4)

    # Closure score pill at bottom-left
    ax.add_patch(mpatches.FancyBboxPatch(
        (cx0 + 0.16, cy0 + 0.26), 2.68, 0.60,
        boxstyle="round,pad=0.0,rounding_size=0.05",
        facecolor="#f7f4fb", edgecolor=CAND_EDGE, lw=0.9, zorder=3
    ))
    ax.text(cx0 + 1.50, cy0 + 0.56,
            "local closure gain $> 0$\ncommitted chunks $\\to T_{\\mathrm{cnt}}, T_{\\mathrm{ctx}}$",
            ha="center", va="center", fontsize=6.4, color="#1a1a1a", zorder=4)

    # Right half: T_cnt Cobweb hierarchy (blue) — generous clearance above info box!
    _mini_tree(ax, cx0 + cw * 0.80, cy0 + 2.74, scale=0.52,
               title="Content ($T_{\\mathrm{cnt}}$)", title_color=CNT_DARK,
               hi_path=("r", "L", "LL", "LLR"), basic_nodes=("L",), shape="left")
    ax.add_patch(mpatches.FancyBboxPatch(
        (cx0 + 3.06, cy0 + 0.24), 1.48, 1.32,
        boxstyle="round,pad=0.0,rounding_size=0.05",
        facecolor=CNT_FILL, edgecolor=CNT_DARK, lw=0.9, zorder=3
    ))
    ax.text(cx0 + 3.80, cy0 + 0.90,
            "1D: head partners\n(eat $\\to$ cake)\n\n2D: templates\n(threshold $\\tau{=}30$)",
            ha="center", va="center", fontsize=6.1, color="#1a1a1a", zorder=4)

    # ------------------------------------------------------------------
    # Panel 3: Readout, generation & WM recall
    # ------------------------------------------------------------------
    p3 = _panel_box(ax, x3, PY, pw3, PH, 3, "Generate, recognize & recall")
    cx0, cy0, cw, ch = p3

    # Box A: Language production
    ax.add_patch(mpatches.FancyBboxPatch(
        (cx0 + 0.18, cy0 + 2.74), cw - 0.36, 1.06,
        boxstyle="round,pad=0.0,rounding_size=0.06",
        facecolor=CNT_FILL, edgecolor=CNT_DARK, lw=0.95, zorder=3
    ))
    ax.text(cx0 + 0.32, cy0 + 3.55, "1D Top-Down Generation", ha="left", va="center",
            fontsize=7.3, fontweight="bold", color=CNT_DARK, zorder=4)
    ax.text(cx0 + 0.32, cy0 + 3.12,
            "Expand stored trees (recombine):\n$T_{\\mathrm{ctx}}$ siblings $\\cap$ $T_{\\mathrm{cnt}}$ partners $\\to$ novel",
            ha="left", va="center", fontsize=6.45, color="#1a1a1a", zorder=4)

    # Box B: Human 2AFC readout
    ax.add_patch(mpatches.FancyBboxPatch(
        (cx0 + 0.18, cy0 + 1.50), cw - 0.36, 1.06,
        boxstyle="round,pad=0.0,rounding_size=0.06",
        facecolor=CTX_FILL, edgecolor=CTX_DARK, lw=0.95, zorder=3
    ))
    ax.text(cx0 + 0.32, cy0 + 2.31, "1D Forced-Choice Recognition", ha="left", va="center",
            fontsize=7.3, fontweight="bold", color=CTX_DARK, zorder=4)
    ax.text(cx0 + 0.32, cy0 + 1.88,
            "Context category + committed chunk\nfamiliarity $\\to$ probabilistic choice",
            ha="left", va="center", fontsize=6.45, color="#1a1a1a", zorder=4)

    # Box C: 2D Chess WM Recall (K=4 slots)
    ax.add_patch(mpatches.FancyBboxPatch(
        (cx0 + 0.18, cy0 + 0.22), cw - 0.36, 1.12,
        boxstyle="round,pad=0.0,rounding_size=0.06",
        facecolor=GOLD_FILL, edgecolor=GOLD_DARK, lw=0.95, zorder=3
    ))
    ax.text(cx0 + 0.32, cy0 + 1.12, "2D Board Recall ($K{=}4$ WM slots)", ha="left", va="center",
            fontsize=7.3, fontweight="bold", color=GOLD_DARK, zorder=4)
    # 4 visual WM slot boxes inside Box C!
    sw = 0.88
    for si, slbl in enumerate(["Core+Slot\n(6 pcs)", "Core+Slot\n(5 pcs)", "Core\n(3 pcs)", "Single\n(1 pc)"]):
        sx = cx0 + 0.30 + si * (sw + 0.08)
        fc_s = "#ffffff" if si < 3 else "#f5e3c1"
        ax.add_patch(mpatches.FancyBboxPatch(
            (sx, cy0 + 0.31), sw, 0.58,
            boxstyle="round,pad=0.0,rounding_size=0.04",
            facecolor=fc_s, edgecolor=GOLD_DARK, lw=0.75, zorder=4
        ))
        ax.text(sx + sw / 2, cy0 + 0.60, slbl, ha="center", va="center",
                fontsize=5.9, color="#1a1a1a", zorder=5)

    # Inter-panel arrows (exact TRELLIS v1 style)
    for ax_x in (x1 + pw1 + 0.04, x2 + pw2 + 0.04):
        ax.annotate("", xy=(ax_x + 0.18, PY + PH / 2), xytext=(ax_x - 0.01, PY + PH / 2),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.20", lw=1.3, color="#333333"),
                    zorder=6)

    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    out = os.path.join(OUT, "fig1_architecture.pdf")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("Wrote", out)


def make_fig2():
    """Fig 2: Controlled Grammar Learning Curves (12 blind seeds, mean ± 95% t-CI)."""
    d = json.load(open(os.path.join(RES, "v21_grammar_blind12.json")))
    ckpts = d["ckpts"]
    s1 = d["summary"]["G1"]
    s2 = d["summary"]["G2"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.00, 2.16))

    for label, s, col, mk in [
        ("G1 Simple-Clause (Full)", s1, C_BLUE, "o"),
        ("G2 Complex-Clause (Full)", s2, C_ORANGE, "s"),
    ]:
        ys = np.array([s["curve"][str(k)]["f1"][0] for k in ckpts])
        ci = np.array([s["curve"][str(k)]["f1"][1] for k in ckpts])
        ax1.plot(ckpts, ys, marker=mk, markersize=3.8, lw=1.7, color=col, label=label, zorder=4)
        ax1.fill_between(ckpts, np.clip(ys - ci, 0, 1), np.clip(ys + ci, 0, 1), color=col, alpha=0.15, zorder=3)

    ax1.axhline(s1["baselines_2000"]["true_cat"][0], color=C_BLUE, ls=":", lw=1.0, alpha=0.8)
    ax1.text(2030, s1["baselines_2000"]["true_cat"][0] + 0.012, "G1 Fixed POS (.95)",
             ha="right", va="bottom", fontsize=6.6, color=C_BLUE)

    ax1.axhline(s2["baselines_2000"]["true_cat"][0], color=C_ORANGE, ls=":", lw=1.0, alpha=0.8)
    ax1.text(2030, s2["baselines_2000"]["true_cat"][0] - 0.022, "G2 Fixed POS (.77)",
             ha="right", va="top", fontsize=6.6, color=C_ORANGE)

    ax1.axhline(s2["baselines_2000"]["backward_tp"][0], color=C_GRAY, ls="--", lw=1.0, alpha=0.85)
    ax1.text(2030, s2["baselines_2000"]["backward_tp"][0] + 0.012, "G2 Backward TP (.62)",
             ha="right", va="bottom", fontsize=6.6, color="#444444")

    ax1.axhline(s1["baselines_2000"]["counting"][0], color=C_RED, ls="-.", lw=0.95, alpha=0.75)
    ax1.text(2030, s1["baselines_2000"]["counting"][0] - 0.020, "Counting G1/G2 (.45/.40)",
             ha="right", va="top", fontsize=6.6, color=C_RED)

    ax1.set_title("(a) Unsupervised Parse Recovery (12 Blind Seeds)")
    ax1.set_xlabel("Training utterances observed (online)")
    ax1.set_ylabel("Held-out span $F_1$ ($\\pm$ 95% CI)", fontsize=7.3)
    ax1.set_xlim(0, 2080)
    ax1.set_ylim(0.05, 1.05)
    ax1.grid(axis="y", alpha=0.25, lw=0.6)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#dddddd", bbox_to_anchor=(0.99, 0.02))

    for label, s, key, col, ls, mk in [
        ("G1 Grammatical", s1, "syn", C_BLUE, "-", "o"),
        ("G1 Semantic | Gram.", s1, "sem_given_syn", C_TEAL, "--", "^"),
        ("G2 Grammatical", s2, "syn", C_ORANGE, "-", "s"),
        ("G2 Semantic | Gram.", s2, "sem_given_syn", C_RED, "--", "d"),
    ]:
        ys = np.array([s["curve"][str(k)][key][0] for k in ckpts])
        ci = np.array([s["curve"][str(k)][key][1] for k in ckpts])
        ax2.plot(ckpts, ys, marker=mk, markersize=3.5, lw=1.6, ls=ls, color=col, label=label, zorder=4)
        ax2.fill_between(ckpts, np.clip(ys - ci, 0, 1), np.clip(ys + ci, 0, 1), color=col, alpha=0.12, zorder=3)

    ax2.set_title("(b) Novel Sentence Generation (12 Blind Seeds)")
    ax2.set_xlabel("Training utterances observed (online)")
    ax2.set_ylabel("Novel accuracy ($\\pm$ 95% CI)", fontsize=7.3)
    ax2.set_xlim(0, 2080)
    ax2.set_ylim(0.05, 1.05)
    ax2.grid(axis="y", alpha=0.25, lw=0.6)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#dddddd", ncol=2, fontsize=6.3)

    fig.tight_layout(pad=0.65, w_pad=1.2)
    out = os.path.join(OUT, "fig2_grammar_curves.pdf")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Wrote", out)


def make_fig3():
    """Fig 3: Unified Two-Tree TrellisSNML Chase & Simon (1973) Chess Recall & Master Controls."""
    ch = json.load(open(os.path.join(RES, "chess_cs73_unified_5seed.json")))
    ckpts = ch["checkpoints"]
    S = ch["summary"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.00, 2.48), gridspec_kw={"width_ratios": [1.14, 1.0]})
    xs = [max(k, 10) for k in ckpts]

    def plot_curve(arm, field, label, col, ls="-", mk="o", lw=1.65):
        ys = np.array([S[arm][str(k)][field][0] for k in ckpts])
        ci = np.array([S[arm][str(k)][field][1] for k in ckpts])
        ax1.plot(xs, ys, marker=mk, markersize=3.6, lw=lw, ls=ls, color=col, label=label, zorder=4)
        ax1.fill_between(xs, ys - ci, ys + ci, color=col, alpha=0.14, zorder=3)

    plot_curve("full_2tree", "mid", "Full (Middlegame)", C_BLUE, "-", "o", 1.85)
    plot_curve("full_2tree", "end", "Full (Endgame)", C_TEAL, "-", "^", 1.45)
    plot_curve("full_2tree", "rnd", "Full (Random)", C_BLUE, ":", "s", 1.25)
    plot_curve("cf30", "mid", "Fixed Count (Mid)", C_ORANGE, "--", "d", 1.45)
    plot_curve("cf30", "rnd", "Fixed Count (Rnd)", C_RED, ":", "v", 1.25)
    plot_curve("tcnt_only", "mid", "Content Only (Mid)", C_PURPLE, "-.", "P", 1.35)
    plot_curve("shuffled", "mid", "Shuffled (Mid)", C_GRAY, "-.", "x", 1.15)
    ax1.scatter([25, 300, 27000], [4.0, 8.0, 16.0], marker="*", s=56, color=C_DARK, zorder=6, label="Human Mid (C&S)")

    ax1.set_xscale("log")
    ax1.set_xticks([10, 25, 100, 300, 1000, 3000, 10000, 27000])
    ax1.set_xticklabels(["0", "25", "100", "300", "1k", "3k", "10k", "27k"])
    ax1.set_ylim(2.8, 17.6)
    ax1.set_xlabel("Master games observed (log scale; $K{=}4$ WM slots)")
    ax1.set_ylabel("Trial-1 pieces recalled ($\\pm$ 95% CI)", fontsize=7.3)
    ax1.set_title("(a) Chase & Simon (1973) Expertise Curves (5 Seeds)", pad=44)
    ax1.grid(axis="y", alpha=0.25, lw=0.6)
    # Legend placed cleanly ABOVE Panel (a) -> ZERO overlap with any curve or star!
    ax1.legend(loc="lower center", bbox_to_anchor=(0.48, 1.015), frameon=True,
               framealpha=0.95, edgecolor="#dddddd", fontsize=5.8, ncol=3,
               columnspacing=0.55, handlelength=1.30, handletextpad=0.30)

    # Panel (b): Master (n=27k) Structured Advantage (Mid-Rnd) & All-Pairs Relation Fit r_all
    arms = [
        ("Full\n2-Tree", "full_2tree", C_BLUE),
        ("Shuf.\nCat.", "shuf_cat", "#4a89dc"),
        ("Piece\nType", "piece_type", C_TEAL),
        ("Content\nOnly", "tcnt_only", C_PURPLE),
        ("Fixed\nCount", "cf30", C_ORANGE),
        ("Pair\nChain", "pair30", C_RED),
        ("Shuf.\nBoard", "shuffled", C_GRAY),
    ]
    x = np.arange(len(arms))
    w = 0.37

    adv_m = [S[a]["27000"]["mid_minus_rnd"][0] for _, a, _ in arms]
    adv_c = [S[a]["27000"]["mid_minus_rnd"][1] for _, a, _ in arms]
    ra_m = [S[a]["27000"]["r_all"][0] for _, a, _ in arms]
    ra_c = [S[a]["27000"]["r_all"][1] for _, a, _ in arms]
    ra_null = [S[a]["27000"]["r_all_null"][0] for _, a, _ in arms]

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)

    ax2.bar(x - w / 2, adv_m, w, yerr=adv_c, capsize=1.8,
            color=[c for _, _, c in arms], alpha=0.88, edgecolor="#222222", lw=0.6)
    ax2_r.bar(x + w / 2, ra_m, w, yerr=ra_c, capsize=1.8,
              color="white", hatch="///", edgecolor=[c for _, _, c in arms], lw=0.95)
    # Plot each arm's size-matched random-connected-chunks null as a crisp black tick!
    ax2_r.scatter(x + w / 2, ra_null, marker="_", s=55, lw=1.5, color=C_DARK, zorder=6)

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for lbl, _, _ in arms], fontsize=6.2)
    ax2.set_xlabel("Model or control condition ($K{=}4$ WM slots)")
    ax2.set_ylabel("Mid $-$ Rnd advantage (pieces)", fontsize=7.3)
    ax2_r.set_ylabel("Relation fit $r_{\\mathrm{all}}$ (vs. Human)", fontsize=7.3)
    ax2.set_ylim(0, 13.5)
    ax2_r.set_ylim(0, 0.92)
    ax2.set_title("(b) Master ($27\\mathrm{k}$): Recall Advantage & Chunk Structure", pad=44)
    ax2.grid(axis="y", alpha=0.22, lw=0.6)

    h1 = mpatches.Patch(facecolor=C_BLUE, edgecolor="#222222", label="Mid$-$Rnd (left)")
    h2 = mpatches.Patch(facecolor="white", edgecolor=C_BLUE, hatch="///", label="$r_{\\mathrm{all}}$ (right)")
    h3 = Line2D([0], [0], color=C_DARK, marker="_", ls="none", ms=7, mew=1.6, label="Size-matched null")
    ax2.legend(handles=[h1, h2, h3], loc="lower center", bbox_to_anchor=(0.50, 1.04),
               frameon=True, framealpha=0.95, edgecolor="#dddddd", fontsize=6.0, ncol=3,
               columnspacing=0.6, handletextpad=0.35, handlelength=1.2)

    fig.tight_layout(pad=0.70, w_pad=1.55)
    out = os.path.join(OUT, "fig3_chess_cs73.pdf")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("Wrote", out)


def make_fig4():
    """Fig 4: Human Statistical Learning & Ablations — legends placed ABOVE axes (zero overlap!)."""
    full = json.load(open(os.path.join(RES, "psych_verified.json")))
    cnt = json.load(open(os.path.join(RES, "v21_psych_counting.json")))
    poff = json.load(open(os.path.join(RES, "v21_psych_parse_off.json")))
    soff = json.load(open(os.path.join(RES, "v21_psych_score_off.json")))
    coff = json.load(open(os.path.join(RES, "v21_psych_chunks_off.json")))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.00, 2.26), gridspec_kw={"width_ratios": [1.05, 1.15, 1.05]})

    # Panel (a): Saffran (2001) Hierarchy — show Full, Parse Off, Counting, Chunks Off honestly!
    cats = ["A\n(AP)", "B\n(CP)", "C\n(FP)"]
    x = np.arange(3)
    w = 0.20
    f_s01 = [full["s01"]["adult"]["Frag_phrases"][k]["mean"] for k in ("A", "B", "C")]
    p_s01 = [poff["s01"]["adult"]["Frag_phrases"][k]["mean"] for k in ("A", "B", "C")]
    c_s01 = [cnt["s01"]["adult"]["Frag_phrases"][k]["mean"] for k in ("A", "B", "C")]
    ch_s01 = [coff["s01"]["adult"]["Frag_phrases"][k]["mean"] for k in ("A", "B", "C")]

    ax1.bar(x - 1.5 * w, f_s01, w, color=C_BLUE, label="Full")
    ax1.bar(x - 0.5 * w, p_s01, w, color=C_ORANGE, alpha=0.88, label="Parse Off")
    ax1.bar(x + 0.5 * w, c_s01, w, color=C_RED, alpha=0.84, label="Counting")
    ax1.bar(x + 1.5 * w, ch_s01, w, color=C_GRAY, alpha=0.78, label="Chunks Off")
    ax1.axhline(4.0, color=C_DARK, ls="--", lw=0.9)
    ax1.text(2.42, 4.06, "chance", ha="right", va="bottom", fontsize=5.8, style="italic", color="#444444")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats)
    ax1.set_ylim(2.5, 6.45)
    ax1.set_xlabel("Test phrase type")
    ax1.set_ylabel("Fragments chosen (out of 8)")
    ax1.set_title("(a) Saffran (2001) Phrase Hierarchy", pad=28)
    ax1.grid(axis="y", alpha=0.22, lw=0.6)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), frameon=True,
               framealpha=0.95, edgecolor="#dddddd", fontsize=6.0, ncol=2,
               columnspacing=0.6, handlelength=1.1, handletextpad=0.3)

    # Panel (b): Thompson & Newport (2007) Pattern — legend ABOVE plot (NEVER covers Size point!)
    conds = ["Opt", "Rep", "Move", "Size", "Comb", "C5%"]
    keys = ["Opt", "Rep", "Move", "Size", "Comb", "Comb5%"]
    h_tn = np.array([10.5, 25.5, 21.5, -3.0, 25.5, 36.5])
    f_tn = np.array([full["tn07"]["conditions"][k]["d5_welch"]["diff"] for k in keys])
    c_tn = np.array([cnt["tn07"]["conditions"][k]["d5_welch"]["diff"] for k in keys])

    x2 = np.arange(len(conds))
    ax2.plot(x2, h_tn / h_tn.max(), "o-", color=C_DARK, lw=1.6, ms=4.0, label="Human")
    ax2.plot(x2, f_tn / f_tn.max(), "s-", color=C_BLUE, lw=1.6, ms=3.8, label="Full ($r{=}.91$)")
    ax2.plot(x2, c_tn / c_tn.max(), "^--", color=C_RED, lw=1.35, ms=3.8, label="Count ($r{=}.78$)")
    ax2.axhline(0, color="#888888", lw=0.7, ls=":")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(conds, fontsize=6.8)
    ax2.set_ylim(-0.18, 1.12)
    ax2.set_xlabel("Boundary-cue manipulation")
    ax2.set_ylabel("Normalized Day-5 phrase advantage")
    ax2.set_title("(b) Thompson & Newport (2007) Cues", pad=28)
    ax2.grid(axis="y", alpha=0.22, lw=0.6)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), frameon=True,
               framealpha=0.95, edgecolor="#dddddd", fontsize=5.9, ncol=3,
               columnspacing=0.50, handlelength=1.15, handletextpad=0.25)

    # Panel (c): Cross-Paradigm Ablations — exact distance-to-human fit in [0, 1] (penalizes overshoot!)
    arms_p = [("Full", full, C_BLUE), ("Count", cnt, C_RED), ("Parse Off", poff, C_ORANGE), ("Score Off", soff, C_PURPLE), ("Chunks Off", coff, C_GRAY)]
    metrics = ["Saffran\nRules", "Reeder\nOverlap", "K&S\nChunk"]
    x3 = np.arange(len(metrics))
    w3 = 0.16
    for j, (nm, d_arm, col) in enumerate(arms_p):
        # 1 - |model - human| / scale, clamped to [0, 1]:
        # S01 Rules: human mean 16.55 (chance 12.0 -> scale 4.55)
        rt = 0.5 * (d_arm["s01"]["adult"]["RT1"] + d_arm["s01"]["adult"]["RT2"])
        m1 = max(0.0, 1.0 - abs(rt - 16.55) / 4.55)
        # Reeder FullOv: human mean R=0.08 (scale 0.30)
        r_ov = 0.5 * (d_arm["rna13"]["E1"]["R"] + d_arm["rna13"]["E2"]["R"])
        m2 = max(0.0, 1.0 - abs(r_ov - 0.08) / 0.30)
        # Knowlton & Squire chunk strength: human +9.2 (scale 9.2 -> Counting +31.9 overshoot maps to 0!)
        ks_c = d_arm["ks96"]["H_minus_L"]
        m3 = max(0.0, 1.0 - abs(ks_c - 9.2) / 9.2)
        vals = [m1, m2, m3]
        xs_b = x3 + (j - 2) * w3
        ax3.bar(xs_b, vals, w3, color=col, alpha=0.88, label=nm)
        for xi, vi in zip(xs_b, vals):
            if vi <= 0.005:
                ax3.text(xi, 0.025, "0", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=col)

    ax3.set_xticks(x3)
    ax3.set_xticklabels(metrics, fontsize=6.7)
    ax3.set_ylim(0, 1.12)
    ax3.set_xlabel("Human benchmark signature")
    ax3.set_ylabel("Closeness to human ($1 - |\\Delta|/s$)")
    ax3.set_title("(c) Cross-Paradigm Ablation Fit", pad=28)
    ax3.grid(axis="y", alpha=0.22, lw=0.6)
    ax3.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), frameon=True,
               framealpha=0.95, edgecolor="#dddddd", fontsize=5.4, ncol=3,
               columnspacing=0.40, handlelength=0.95, handletextpad=0.22)

    fig.tight_layout(pad=0.65, w_pad=1.25)
    out = os.path.join(OUT, "fig4_psych_profiles.pdf")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("Wrote", out)


def _draw_chessboard(ax, board_items, chunks, title, subtitle="", piece_fs=6.4, show_coords=True):
    """Draw a clean publication-grade 8x8 chessboard highlighting K=4 WM chunks.
    Solid chunk-colored border = fixed core piece (Content tree);
    Dashed gold border = variable-slot piece (Context tree);
    Dotted gray border = single-piece fallback;
    Unrecalled pieces rendered faded."""
    SLOT_FILLS = ["#b9d6f2", "#bce5d1", "#f8d4b4", "#dfd0f2"]
    SLOT_EDGES = ["#1b4f8a", "#176947", "#b8550d", "#5b32a3"]
    RAW_FILL   = "#e8e8e8"
    RAW_EDGE   = "#666666"

    # Build lookup sq -> (slot_idx, role, kind)
    sq_chunk = {}
    for si, ch in enumerate(chunks):
        for pc in ch["pieces"]:
            sq_chunk[(pc["file"], pc["rank"])] = (si, pc["role"], ch["kind"])

    # Draw 8x8 squares
    for r in range(8):
        for f in range(8):
            is_light = (f + r) % 2 == 1
            base_fc = "#f7f4ec" if is_light else "#dfd8c8"
            info = sq_chunk.get((f, r))
            if info is not None:
                si, role, kind = info
                fc = RAW_FILL if role == "raw" else SLOT_FILLS[si % 4]
            else:
                fc = base_fc
            ax.add_patch(mpatches.Rectangle((f, r), 1.0, 1.0, facecolor=fc, edgecolor="#bdb5a4", lw=0.35, zorder=1))

            if info is not None:
                si, role, kind = info
                if role == "core" or role == "chunk":
                    ec = SLOT_EDGES[si % 4]
                    ax.add_patch(mpatches.Rectangle((f + 0.055, r + 0.055), 0.89, 0.89,
                                                    facecolor="none", edgecolor=ec, lw=1.35, ls="-", zorder=3))
                elif role == "slot":
                    ec = SLOT_EDGES[si % 4]
                    ax.add_patch(mpatches.Rectangle((f + 0.055, r + 0.055), 0.89, 0.89,
                                                    facecolor="none", edgecolor=ec, lw=1.35, ls="--", zorder=3))
                    # Small gold corner marker indicating variable slot
                    ax.add_patch(mpatches.Polygon(
                        [(f + 0.72, r + 0.945), (f + 0.945, r + 0.945), (f + 0.945, r + 0.72)],
                        closed=True, facecolor="#d97706", edgecolor="none", zorder=4
                    ))
                else:
                    ax.add_patch(mpatches.Rectangle((f + 0.06, r + 0.06), 0.88, 0.88,
                                                    facecolor="none", edgecolor=RAW_EDGE, lw=1.05, ls=":", zorder=3))

    # Draw pieces as crisp high-contrast lettered badges (zero missing-glyph risk)
    for item in board_items:
        f, r, p = item["file"], item["rank"], item["piece"]
        is_white = p[0] == "w"
        letter = p[1]
        recalled = (f, r) in sq_chunk
        alpha = 1.0 if recalled else 0.34
        circ_fc = "#ffffff" if is_white else "#222222"
        circ_ec = "#111111" if is_white else "#111111"
        txt_col = "#111111" if is_white else "#ffffff"
        ax.add_patch(mpatches.Circle((f + 0.5, r + 0.5), 0.34, facecolor=circ_fc, edgecolor=circ_ec,
                                     lw=0.85 if recalled else 0.55, alpha=alpha, zorder=5))
        ax.text(f + 0.5, r + 0.485, letter, ha="center", va="center",
                fontsize=piece_fs, fontweight="bold", color=txt_col, alpha=alpha,
                family="sans-serif", zorder=6)

    # Outer board frame
    ax.add_patch(mpatches.Rectangle((0, 0), 8, 8, facecolor="none", edgecolor="#222222", lw=1.0, zorder=7))
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 8)
    ax.set_aspect("equal")
    if show_coords:
        ax.set_xticks([i + 0.5 for i in range(8)])
        ax.set_xticklabels(list("abcdefgh"), fontsize=6.0)
        ax.set_yticks([i + 0.5 for i in range(8)])
        ax.set_yticklabels([str(i + 1) for i in range(8)], fontsize=6.0)
        ax.tick_params(length=0, pad=1.8)
    else:
        ax.set_xticks([])
        ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, fontsize=7.5, fontweight="bold", pad=3.5)
    if subtitle:
        ax.set_xlabel(subtitle, fontsize=6.4, labelpad=2.5)


def make_fig_chess_case():
    """Fig 4 (in-paper, single-column or full-width): Real Master Middlegame vs Random Chess Case Study."""
    cs_path = os.path.join(RES, "case_studies_seed13.json")
    if not os.path.exists(cs_path):
        print("Skipping chess case study (JSON not yet present):", cs_path)
        return
    cs = json.load(open(cs_path))["chess"]
    mid = cs["top_mid_cases"][0]  # Board 12: 24 pcs, Master=17, Class A=9, CF=13
    rnd = cs["top_rnd_cases"][0]  # Random Board 6: 26 pcs, Master=4, CF=5

    # 1) Compact single-column 2-board figure for main 6-page paper (3.42 in wide)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.42, 2.08))
    _draw_chessboard(
        ax1, mid["board"], mid["master_full_chunks"],
        title="Middlegame (17 / 24 pcs)",
        subtitle="4 chunks: 12 core + 5 slot",
        piece_fs=5.4, show_coords=True
    )
    _draw_chessboard(
        ax2, rnd["board"], rnd["master_full_chunks"],
        title="Random Board (4 / 26 pcs)",
        subtitle="4 single-piece fallbacks",
        piece_fs=5.4, show_coords=True
    )
    h_core = mpatches.Patch(facecolor="#b9d6f2", edgecolor="#1b4f8a", lw=1.2, label="Core ($T_{\\mathrm{cnt}}$)")
    h_slot = mpatches.Patch(facecolor="#b9d6f2", edgecolor="#1b4f8a", lw=1.2, ls="--", label="Slot ($T_{\\mathrm{ctx}}$)")
    h_raw  = mpatches.Patch(facecolor="#e8e8e8", edgecolor="#666666", lw=1.0, ls=":", label="Singleton")
    fig.legend(handles=[h_core, h_slot, h_raw], loc="lower center", bbox_to_anchor=(0.51, 0.00),
               ncol=3, frameon=True, framealpha=0.95, edgecolor="#dddddd", fontsize=5.8,
               columnspacing=0.65, handlelength=1.15, handletextpad=0.30)
    fig.tight_layout(pad=0.25, w_pad=0.65, rect=(0, 0.17, 1, 1))
    out = os.path.join(OUT, "fig_chess_case_study.pdf")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Wrote", out)

    # 2) Full-width 3-board progression figure for Appendix (Class A vs Master vs Fixed Counting on Board 12)
    fig, axes = plt.subplots(1, 3, figsize=(7.00, 2.78))
    _draw_chessboard(
        axes[0], mid["board"], mid["class_a_full_chunks"],
        title="(a) Class A: 300 Games (9 / 24 pcs)",
        subtitle="3 small chunks + 1 singleton",
        piece_fs=6.4, show_coords=True
    )
    _draw_chessboard(
        axes[1], mid["board"], mid["master_full_chunks"],
        title="(b) Master: 27k Games (17 / 24 pcs)",
        subtitle="4 templates: 12 core + 5 variable slots",
        piece_fs=6.4, show_coords=True
    )
    _draw_chessboard(
        axes[2], mid["board"], mid["master_cf_chunks"],
        title="(c) Fixed Counting: 27k (13 / 24 pcs)",
        subtitle="Exact-match fragments only (no slots)",
        piece_fs=6.4, show_coords=True
    )
    h_core2 = mpatches.Patch(facecolor="#b9d6f2", edgecolor="#1b4f8a", lw=1.3, label="Fixed core piece (Content tree)")
    h_slot2 = mpatches.Patch(facecolor="#b9d6f2", edgecolor="#1b4f8a", lw=1.3, ls="--", label="Variable slot piece (Context tree, gold corner)")
    h_raw2  = mpatches.Patch(facecolor="#e8e8e8", edgecolor="#666666", lw=1.0, ls=":", label="Single-piece fallback")
    fig.legend(handles=[h_core2, h_slot2, h_raw2], loc="lower center", bbox_to_anchor=(0.50, 0.01),
               ncol=3, frameon=True, framealpha=0.95, edgecolor="#dddddd", fontsize=6.5,
               columnspacing=0.95, handlelength=1.4, handletextpad=0.38)
    fig.tight_layout(pad=0.45, w_pad=0.85, rect=(0, 0.13, 1, 1))
    out2 = os.path.join(OUT, "fig_appendix_chess_prog.pdf")
    fig.savefig(out2, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("Wrote", out2)

    # 3) Second Appendix Board (Board 42: Master 17 pcs vs Random Board 6: 4 pcs)
    mid2 = cs["top_mid_cases"][3]  # Board 42: 25 pcs, Master=17 (7-pc fortress!), Class A=9, CF=14
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.80, 2.90))
    _draw_chessboard(
        ax1, mid2["board"], mid2["master_full_chunks"],
        title="(a) Middlegame Board 42 (17 / 25 pcs)",
        subtitle="7-pc fortress, 5-pc tension, 4-pc shield, 1 singleton",
        piece_fs=6.5, show_coords=True
    )
    _draw_chessboard(
        ax2, rnd["board"], rnd["master_full_chunks"],
        title="(b) Randomized Board 6 (4 / 26 pcs)",
        subtitle="No consolidated templates matched (4 singletons)",
        piece_fs=6.5, show_coords=True
    )
    fig.legend(handles=[h_core2, h_slot2, h_raw2], loc="lower center", bbox_to_anchor=(0.50, 0.01),
               ncol=3, frameon=True, framealpha=0.95, edgecolor="#dddddd", fontsize=6.0,
               columnspacing=0.80, handlelength=1.3, handletextpad=0.35)
    fig.tight_layout(pad=0.45, w_pad=1.0, rect=(0, 0.13, 1, 1))
    out3 = os.path.join(OUT, "fig_appendix_chess_b42.pdf")
    fig.savefig(out3, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("Wrote", out3)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig_chess_case()
    print("ALL FIGURES GENERATED.")

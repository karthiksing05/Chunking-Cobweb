"""Generate publication-grade vector PDF figures for the CogSci 2027 paper
directly from verified JSON outputs of Unified Two-Tree TRELLIS.

Formatted to Princeton Zhuang Liu Lab's Figure & Table Guide:
- Sans-serif typography (Arial / Helvetica / DejaVu Sans) across all figures
- Readable text sizes close to CogSci caption size (>= 6.6-8.2 pt)
- Pure black borders/arrows filling gaps cleanly, light subtle fills
- Landscape aspect ratios, explicit round y-ticks, faint dashed grids, sharp rectangular bars
- Color-blind-safe palettes and zero legend/label overlap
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
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 8.0,
    "axes.titlesize": 8.2,
    "axes.labelsize": 7.6,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#111111",
    "xtick.color": "#111111",
    "ytick.color": "#111111",
    "text.color": "#111111",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Clean academic diagram fills + color-blind-safe plot palette (Zhuang Liu Lab inspired)
PRIM_FILL  = "#f5d0cc"
CHUNK_FILL = "#cfe0f5"
CAND_FILL  = "#dfd3ec"
CTX_FILL   = "#ddf2e7"
CNT_FILL   = "#dce9f8"
GOLD_FILL  = "#fdf1d8"

C_BLUE   = "#1b76d2"
C_PURPLE = "#483e8c"
C_CORAL  = "#dc8969"
C_TEAL   = "#0e8a7d"
C_RED    = "#b83a2d"
C_GOLD   = "#d48806"
C_GRAY   = "#6c757d"
C_BLACK  = "#111111"


def _panel_box(ax, x, y, w, h, number, title):
    """Crisp bordered panel with pure-black header bar and numbered badge."""
    hdr_h = 0.44
    ax.add_patch(mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.06",
        facecolor="white", edgecolor="#111111", linewidth=0.95, zorder=1
    ))
    ax.add_patch(mpatches.FancyBboxPatch(
        (x + 0.03, y + h - hdr_h - 0.03), w - 0.06, hdr_h,
        boxstyle="round,pad=0.0,rounding_size=0.05",
        facecolor="#111111", edgecolor="#111111", linewidth=0.5, zorder=2
    ))
    cx = x + 0.27
    cy = y + h - hdr_h / 2 - 0.03
    ax.add_patch(mpatches.Circle((cx, cy), 0.145, facecolor="white", edgecolor="none", zorder=3))
    ax.text(cx, cy - 0.005, str(number), ha="center", va="center",
            fontsize=8.0, fontweight="bold", color="#111111", zorder=4)
    ax.text(cx + 0.22, cy, title, ha="left", va="center",
            fontsize=7.8, color="white", zorder=4)
    return (x, y, w, h - hdr_h - 0.06)


def _mini_tree(ax, cx, cy, scale, title, hi_path=(), basic_nodes=(), shape="left"):
    """Crisp 4-level Cobweb tree silhouette with pure-black edges and node borders."""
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
                           color="#111111", lw=0.80, zorder=2))
    rad = 0.145 * s
    for k, (nx, ny) in nodes.items():
        fc = "#c8c8c8" if k in hi_path else "white"
        ax.add_patch(mpatches.Circle((nx, ny), rad, facecolor=fc, edgecolor="#111111", lw=0.90, zorder=3))
        if k in basic_nodes:
            ax.add_patch(mpatches.Circle((nx, ny), rad * 1.68, facecolor="none", edgecolor=C_RED,
                                         lw=1.1, ls="--", zorder=4))
    ax.text(cx, cy + 1.46 * s, title, ha="center", va="bottom",
            fontsize=7.6, color="#111111", zorder=4)
    return nodes


def _prim_box(ax, cx, cy, w, h, text, fs=6.9):
    ax.add_patch(mpatches.FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.04",
        facecolor=PRIM_FILL, edgecolor="#111111", lw=0.80, zorder=3
    ))
    ax.text(cx, cy - 0.005, text, ha="center", va="center", fontsize=fs, color="#111111", zorder=4)


def _chunk_circ(ax, cx, cy, r, label="", fill=CHUNK_FILL, fs=6.8):
    ax.add_patch(mpatches.Circle((cx, cy), r, facecolor=fill, edgecolor="#111111", lw=0.95, zorder=4))
    if label:
        ax.text(cx, cy - 0.005, label, ha="center", va="center", fontsize=fs, color="#111111", zorder=5)


def make_fig1():
    """Fig 1: Full-width (7.00 in) 3-panel unified 1D/2D architecture diagram (sans-serif)."""
    fig, ax = plt.subplots(figsize=(7.00, 2.30))
    ax.set_xlim(0.0, 14.0)
    ax.set_ylim(0.0, 4.60)
    ax.axis("off")

    PY, PH = 0.06, 4.48
    pw1, pw2, pw3 = 4.30, 4.68, 4.30
    gap = 0.30
    x1 = 0.06
    x2 = x1 + pw1 + gap
    x3 = x2 + pw2 + gap

    # Panel 1: Categorize outer context (T_ctx)
    p1 = _panel_box(ax, x1, PY, pw1, PH, 1, "Categorize context ($T_{\\mathrm{ctx}}$)")
    cx0, cy0, cw, ch = p1
    _mini_tree(ax, cx0 + cw * 0.50, cy0 + 2.52, scale=0.63,
               title="Context Cobweb tree ($T_{\\mathrm{ctx}}$)",
               hi_path=("r", "R", "RL"), basic_nodes=("R", "LL"), shape="right")
    ax.text(cx0 + cw * 0.50, cy0 + 1.93, "basic-level category cut",
            ha="center", va="center", fontsize=6.8, style="italic", color="#333333", zorder=4)

    # 1D context block (light fill, no harsh divider lines)
    ax.add_patch(mpatches.FancyBboxPatch(
        (cx0 + 0.12, cy0 + 0.16), 2.18, 1.54,
        boxstyle="round,pad=0.0,rounding_size=0.05",
        facecolor=CTX_FILL, edgecolor="#111111", lw=0.70, zorder=2
    ))
    ax.text(cx0 + 1.21, cy0 + 1.50, "1D: context & anchors", ha="center", va="center",
            fontsize=6.2, color="#111111", zorder=4)
    w_xs = [cx0 + 0.52, cx0 + 1.21, cx0 + 1.90]
    for wx, wd in zip(w_xs, ["the", "big", "boy"]):
        _prim_box(ax, wx, cy0 + 1.02, 0.58, 0.38, wd, fs=6.9)
    ax.text(cx0 + 1.21, cy0 + 0.44, "opener $<0 \\;\\to\\;$ closer $>0$",
            ha="center", va="center", fontsize=6.0, color="#111111", zorder=4)

    # 2D 3x3 chess corner block
    ax.add_patch(mpatches.FancyBboxPatch(
        (cx0 + 2.40, cy0 + 0.16), 1.78, 1.54,
        boxstyle="round,pad=0.0,rounding_size=0.05",
        facecolor="#f2f4f7", edgecolor="#111111", lw=0.70, zorder=2
    ))
    ax.text(cx0 + 3.29, cy0 + 1.50, "2D: 8-nbr surround", ha="center", va="center",
            fontsize=6.5, color="#111111", zorder=4)
    gx0, gy0, gsz = cx0 + 2.72, cy0 + 0.24, 0.36
    grid_pcs = {(0, 0): "R", (1, 0): "K", (0, 1): "P", (1, 1): "P", (2, 1): "P", (0, 2): "N"}
    for r in range(3):
        for c in range(3):
            fc = "#ffffff" if (r + c) % 2 == 0 else "#d8e5ee"
            ax.add_patch(mpatches.Rectangle((gx0 + c * gsz, gy0 + r * gsz), gsz, gsz,
                                            facecolor=fc, edgecolor="#444444", lw=0.55, zorder=3))
            pc = grid_pcs.get((c, r))
            if pc:
                ax.text(gx0 + (c + 0.5) * gsz, gy0 + (r + 0.5) * gsz, pc,
                        ha="center", va="center", fontsize=6.8, fontweight="bold",
                        color=C_BLUE if pc != "N" else C_GOLD, zorder=4)
    ax.annotate("", xy=(gx0 + 0.5 * gsz, gy0 + 2.3 * gsz), xytext=(gx0 + 1.3 * gsz, gy0 + 1.7 * gsz),
                arrowprops=dict(arrowstyle="-|>,head_width=0.12,head_length=0.12", lw=0.85, color="#111111"), zorder=5)

    # Panel 2: Compose & store (T_cnt)
    p2 = _panel_box(ax, x2, PY, pw2, PH, 2, "Compose & store ($T_{\\mathrm{cnt}}$)")
    cx0, cy0, cw, ch = p2

    # Left half: concrete 1D parse tree
    lx = [cx0 + 0.42 + 0.56 * i for i in range(5)]
    ly_leaf = cy0 + 1.24
    ly_np = cy0 + 2.12
    ly_cand = cy0 + 2.98
    words = ["the", "boy", "eats", "a", "cake"]
    np1_x = (lx[0] + lx[1]) / 2
    for ex in (lx[0], lx[1]):
        ax.add_line(Line2D([np1_x, ex], [ly_np - 0.19, ly_leaf + 0.19], color="#111111", lw=0.85, zorder=2))
    fx = [np1_x, lx[2], lx[3], lx[4]]
    fy = [ly_np, ly_leaf, ly_leaf, ly_leaf]
    cxs = [(fx[i] + fx[i + 1]) / 2 for i in range(3)]
    for i, ccx in enumerate(cxs):
        for j in (i, i + 1):
            ax.add_line(Line2D([ccx, fx[j]], [ly_cand - 0.17, fy[j] + 0.19],
                               color="#444444", lw=0.80, ls=":", zorder=2))
        _chunk_circ(ax, ccx, ly_cand, 0.17, fill=CAND_FILL)
    for wx, wd in zip(lx, words):
        _prim_box(ax, wx, ly_leaf, 0.50, 0.36, wd, fs=6.7)
    _chunk_circ(ax, np1_x, ly_np, 0.20, label="NP", fs=6.7)
    ax.text(cx0 + 1.54, cy0 + 3.52, "1D closure merge", ha="center", va="center",
            fontsize=7.3, color="#111111", zorder=4)

    ax.add_patch(mpatches.FancyBboxPatch(
        (cx0 + 0.14, cy0 + 0.18), 2.74, 0.66,
        boxstyle="round,pad=0.0,rounding_size=0.05",
        facecolor=CAND_FILL, edgecolor="#111111", lw=0.75, zorder=3
    ))
    ax.text(cx0 + 1.51, cy0 + 0.51,
            "local closure gain $> 0$\ncommitted chunks $\\to T_{\\mathrm{cnt}}, T_{\\mathrm{ctx}}$",
            ha="center", va="center", fontsize=6.6, color="#111111", zorder=4)

    # Right half: T_cnt Cobweb hierarchy
    _mini_tree(ax, cx0 + cw * 0.80, cy0 + 2.66, scale=0.51,
               title="Content ($T_{\\mathrm{cnt}}$)",
               hi_path=("r", "L", "LL", "LLR"), basic_nodes=("L",), shape="left")
    ax.add_patch(mpatches.FancyBboxPatch(
        (cx0 + 3.04, cy0 + 0.18), 1.52, 1.36,
        boxstyle="round,pad=0.0,rounding_size=0.05",
        facecolor=CNT_FILL, edgecolor="#111111", lw=0.75, zorder=3
    ))
    ax.text(cx0 + 3.80, cy0 + 0.86,
            "1D: head partners\n(eat $\\to$ cake)\n\n2D: templates\n($\\tau{=}30$)",
            ha="center", va="center", fontsize=6.3, color="#111111", zorder=4)

    # Panel 3: Generate, recognize & recall
    p3 = _panel_box(ax, x3, PY, pw3, PH, 3, "Generate, recognize & recall")
    cx0, cy0, cw, ch = p3

    ax.add_patch(mpatches.FancyBboxPatch(
        (cx0 + 0.16, cy0 + 2.68), cw - 0.32, 1.06,
        boxstyle="round,pad=0.0,rounding_size=0.05",
        facecolor=CNT_FILL, edgecolor="#111111", lw=0.75, zorder=3
    ))
    ax.text(cx0 + 0.30, cy0 + 3.48, "1D top-down generation", ha="left", va="center",
            fontsize=7.3, fontweight="bold", color="#111111", zorder=4)
    ax.text(cx0 + 0.30, cy0 + 3.04,
            "Expand stored trees (recombine):\n$T_{\\mathrm{ctx}}$ siblings $\\cap$ $T_{\\mathrm{cnt}}$ partners",
            ha="left", va="center", fontsize=6.6, color="#111111", zorder=4)

    ax.add_patch(mpatches.FancyBboxPatch(
        (cx0 + 0.16, cy0 + 1.44), cw - 0.32, 1.06,
        boxstyle="round,pad=0.0,rounding_size=0.05",
        facecolor=CTX_FILL, edgecolor="#111111", lw=0.75, zorder=3
    ))
    ax.text(cx0 + 0.30, cy0 + 2.24, "1D forced-choice recognition", ha="left", va="center",
            fontsize=7.3, fontweight="bold", color="#111111", zorder=4)
    ax.text(cx0 + 0.30, cy0 + 1.80,
            "Context category & committed\nchunk familiarity $\\to$ choice",
            ha="left", va="center", fontsize=6.6, color="#111111", zorder=4)

    ax.add_patch(mpatches.FancyBboxPatch(
        (cx0 + 0.16, cy0 + 0.18), cw - 0.32, 1.08,
        boxstyle="round,pad=0.0,rounding_size=0.05",
        facecolor=GOLD_FILL, edgecolor="#111111", lw=0.75, zorder=3
    ))
    ax.text(cx0 + 0.30, cy0 + 1.04, "2D board recall ($K{=}4$ WM slots)", ha="left", va="center",
            fontsize=7.2, fontweight="bold", color="#111111", zorder=4)
    sw = 0.90
    for si, slbl in enumerate(["Core+slot\n(6 pcs)", "Core+slot\n(5 pcs)", "Core\n(3 pcs)", "Single\n(1 pc)"]):
        sx = cx0 + 0.25 + si * (sw + 0.07)
        fc_s = "#ffffff" if si < 3 else "#f4e3c2"
        ax.add_patch(mpatches.FancyBboxPatch(
            (sx, cy0 + 0.26), sw, 0.56,
            boxstyle="round,pad=0.0,rounding_size=0.03",
            facecolor=fc_s, edgecolor="#111111", lw=0.65, zorder=4
        ))
        ax.text(sx + sw / 2, cy0 + 0.54, slbl, ha="center", va="center",
                fontsize=6.3, color="#111111", zorder=5)

    # Sharp pure-black arrows spanning the full inter-panel gap
    for ax_x in (x1 + pw1, x2 + pw2):
        ax.annotate("", xy=(ax_x + gap - 0.02, PY + PH / 2), xytext=(ax_x + 0.02, PY + PH / 2),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.22", lw=1.35, color="#111111"),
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.00, 2.20))

    for label, s, col, mk in [
        ("G1 simple-clause (Full)", s1, C_BLUE, "o"),
        ("G2 complex-clause (Full)", s2, C_CORAL, "s"),
    ]:
        ys = np.array([s["curve"][str(k)]["f1"][0] for k in ckpts])
        ci = np.array([s["curve"][str(k)]["f1"][1] for k in ckpts])
        ax1.plot(ckpts, ys, marker=mk, markersize=3.8, lw=1.7, color=col, label=label, zorder=4)
        ax1.fill_between(ckpts, np.clip(ys - ci, 0, 1), np.clip(ys + ci, 0, 1), color=col, alpha=0.16, zorder=3)

    ax1.axhline(s1["baselines_2000"]["true_cat"][0], color=C_BLUE, ls=":", lw=1.0, alpha=0.85)
    ax1.text(2030, s1["baselines_2000"]["true_cat"][0] + 0.015, "G1 Fixed POS (.95)",
             ha="right", va="bottom", fontsize=6.8, color=C_BLUE)

    ax1.axhline(s2["baselines_2000"]["true_cat"][0], color="#b55d3c", ls=":", lw=1.0, alpha=0.85)
    ax1.text(2030, s2["baselines_2000"]["true_cat"][0] - 0.022, "G2 Fixed POS (.77)",
             ha="right", va="top", fontsize=6.8, color="#b55d3c")

    ax1.axhline(s2["baselines_2000"]["backward_tp"][0], color=C_GRAY, ls="--", lw=1.0, alpha=0.85)
    ax1.text(2030, s2["baselines_2000"]["backward_tp"][0] + 0.014, "G2 Backward TP (.62)",
             ha="right", va="bottom", fontsize=6.8, color="#444444")

    ax1.axhline(s1["baselines_2000"]["counting"][0], color=C_RED, ls="-.", lw=0.95, alpha=0.78)
    ax1.text(2030, s1["baselines_2000"]["counting"][0] - 0.020, "Counting G1/G2 (.45/.40)",
             ha="right", va="top", fontsize=6.8, color=C_RED)

    ax1.set_title("(a) Unsupervised parse recovery (12 blind seeds)")
    ax1.set_xlabel("Training utterances observed (online)")
    ax1.set_ylabel("Held-out span $F_1$ ($\\pm$ 95% CI)")
    ax1.set_xlim(0, 2080)
    ax1.set_ylim(0.05, 1.06)
    ax1.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.grid(axis="y", ls="--", alpha=0.30, lw=0.6)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#cccccc", bbox_to_anchor=(0.99, 0.02))

    for label, s, key, col, ls, mk in [
        ("G1 grammatical", s1, "syn", C_BLUE, "-", "o"),
        ("G1 semantic | gram.", s1, "sem_given_syn", C_TEAL, "--", "^"),
        ("G2 grammatical", s2, "syn", C_CORAL, "-", "s"),
        ("G2 semantic | gram.", s2, "sem_given_syn", C_PURPLE, "--", "d"),
    ]:
        ys = np.array([s["curve"][str(k)][key][0] for k in ckpts])
        ci = np.array([s["curve"][str(k)][key][1] for k in ckpts])
        ax2.plot(ckpts, ys, marker=mk, markersize=3.5, lw=1.6, ls=ls, color=col, label=label, zorder=4)
        ax2.fill_between(ckpts, np.clip(ys - ci, 0, 1), np.clip(ys + ci, 0, 1), color=col, alpha=0.14, zorder=3)

    ax2.set_title("(b) Novel sentence generation (12 blind seeds)")
    ax2.set_xlabel("Training utterances observed (online)")
    ax2.set_ylabel("Novel accuracy ($\\pm$ 95% CI)")
    ax2.set_xlim(0, 2080)
    ax2.set_ylim(0.05, 1.06)
    ax2.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.grid(axis="y", ls="--", alpha=0.30, lw=0.6)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#cccccc", ncol=2, fontsize=6.4, columnspacing=0.65)

    fig.tight_layout(pad=0.60, w_pad=1.2)
    out = os.path.join(OUT, "fig2_grammar_curves.pdf")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Wrote", out)


def make_fig3():
    """Fig 3: Unified Two-Tree TRELLIS Chase & Simon (1973) Chess Recall & Master Controls."""
    ch = json.load(open(os.path.join(RES, "chess_cs73_unified_5seed.json")))
    ckpts = ch["checkpoints"]
    S = ch["summary"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.00, 2.54), gridspec_kw={"width_ratios": [1.06, 1.04]})
    xs = [max(k, 10) for k in ckpts]

    def plot_curve(arm, field, label, col, ls="-", mk="o", lw=1.65):
        ys = np.array([S[arm][str(k)][field][0] for k in ckpts])
        ci = np.array([S[arm][str(k)][field][1] for k in ckpts])
        ax1.plot(xs, ys, marker=mk, markersize=3.6, lw=lw, ls=ls, color=col, label=label, zorder=4)
        ax1.fill_between(xs, ys - ci, ys + ci, color=col, alpha=0.14, zorder=3)

    plot_curve("full_2tree", "mid", "Full (Mid)", C_BLUE, "-", "o", 1.85)
    plot_curve("full_2tree", "end", "Full (End)", C_TEAL, "-", "^", 1.45)
    plot_curve("full_2tree", "rnd", "Full (Rnd)", C_BLUE, ":", "s", 1.25)
    plot_curve("cf30", "mid", "Fixed Count. (Mid)", C_CORAL, "--", "d", 1.45)
    plot_curve("cf30", "rnd", "Fixed Count. (Rnd)", C_RED, ":", "v", 1.25)
    plot_curve("tcnt_only", "mid", "Content Only (Mid)", C_PURPLE, "-.", "P", 1.35)
    plot_curve("shuffled", "mid", "Shuffled Board", C_GRAY, "-.", "x", 1.15)
    ax1.scatter([25, 300, 27000], [4.0, 8.0, 16.0], marker="*", s=58, color=C_BLACK, zorder=6, label="Human Mid")

    ax1.set_xscale("log")
    ax1.set_xticks([10, 25, 100, 300, 1000, 3000, 10000, 27000])
    ax1.set_xticklabels(["0", "25", "100", "300", "1k", "3k", "10k", "27k"])
    ax1.set_ylim(2.8, 17.6)
    ax1.set_yticks([4, 8, 12, 16])
    ax1.set_xlabel("Master games observed (log scale; $K{=}4$ WM slots)")
    ax1.set_ylabel("Trial-1 pieces recalled ($\\pm$ 95% CI)")
    ax1.set_title("(a) Chase & Simon (1973) expertise curves (5 seeds)", pad=44)
    ax1.grid(axis="y", ls="--", alpha=0.30, lw=0.6)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.48, 1.015), frameon=True,
               framealpha=0.95, edgecolor="#cccccc", fontsize=6.4, ncol=3,
               columnspacing=0.55, handlelength=1.35, handletextpad=0.30)

    arms = [
        ("Full\nTRELLIS", "full_2tree", C_BLUE),
        ("Shuf.\nCat.", "shuf_cat", "#5b9bd5"),
        ("Piece\nType", "piece_type", C_TEAL),
        ("Content\nOnly", "tcnt_only", C_PURPLE),
        ("Fixed\nCount.", "cf30", C_CORAL),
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
            color=[c for _, _, c in arms], alpha=0.90, edgecolor="#111111", lw=0.65)
    ax2_r.bar(x + w / 2, ra_m, w, yerr=ra_c, capsize=1.8,
              color="white", hatch="///", edgecolor=[c for _, _, c in arms], lw=0.95)
    ax2_r.scatter(x + w / 2, ra_null, marker="_", s=55, lw=1.6, color=C_BLACK, zorder=6)

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for lbl, _, _ in arms], fontsize=6.4)
    ax2.set_xlabel("Model or control condition ($K{=}4$ WM slots)")
    ax2.set_ylabel("Mid $-$ Rnd advantage (pieces)")
    ax2_r.set_ylabel("Relation fit $r_{\\mathrm{all}}$ (vs. human)")
    ax2.set_ylim(0, 13.5)
    ax2.set_yticks([0, 4, 8, 12])
    ax2_r.set_ylim(0, 0.90)
    ax2_r.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax2.set_title("(b) Master ($27\\mathrm{k}$): advantage & chunk structure", pad=44)
    ax2.grid(axis="y", ls="--", alpha=0.28, lw=0.6)

    h1 = mpatches.Patch(facecolor=C_BLUE, edgecolor="#111111", label="Mid$-$Rnd (left)")
    h2 = mpatches.Patch(facecolor="white", edgecolor=C_BLUE, hatch="///", label="$r_{\\mathrm{all}}$ (right)")
    h3 = Line2D([0], [0], color=C_BLACK, marker="_", ls="none", ms=7, mew=1.6, label="Size-matched null")
    ax2.legend(handles=[h1, h2, h3], loc="lower center", bbox_to_anchor=(0.50, 1.04),
               frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=6.4, ncol=3,
               columnspacing=0.6, handletextpad=0.32, handlelength=1.2)

    fig.tight_layout(pad=0.65, w_pad=1.45)
    out = os.path.join(OUT, "fig3_chess_cs73.pdf")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("Wrote", out)


def make_fig4():
    """Fig 5 in paper: Human Statistical Learning & Ablations (sans-serif, color-blind-safe)."""
    full = json.load(open(os.path.join(RES, "psych_verified.json")))
    cnt = json.load(open(os.path.join(RES, "v21_psych_counting.json")))
    poff = json.load(open(os.path.join(RES, "v21_psych_parse_off.json")))
    soff = json.load(open(os.path.join(RES, "v21_psych_score_off.json")))
    coff = json.load(open(os.path.join(RES, "v21_psych_chunks_off.json")))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.00, 2.34), gridspec_kw={"width_ratios": [1.02, 1.16, 1.08]})

    # Panel (a): Saffran (2001) Hierarchy
    cats = ["A\n(AP)", "B\n(CP)", "C\n(FP)"]
    x = np.arange(3)
    w = 0.20
    f_s01 = [full["s01"]["adult"]["Frag_phrases"][k]["mean"] for k in ("A", "B", "C")]
    p_s01 = [poff["s01"]["adult"]["Frag_phrases"][k]["mean"] for k in ("A", "B", "C")]
    c_s01 = [cnt["s01"]["adult"]["Frag_phrases"][k]["mean"] for k in ("A", "B", "C")]
    ch_s01 = [coff["s01"]["adult"]["Frag_phrases"][k]["mean"] for k in ("A", "B", "C")]

    ax1.bar(x - 1.5 * w, f_s01, w, color=C_BLUE, edgecolor="#111111", lw=0.45, label="Full")
    ax1.bar(x - 0.5 * w, p_s01, w, color=C_TEAL, edgecolor="#111111", lw=0.45, label="Parse Off")
    ax1.bar(x + 0.5 * w, c_s01, w, color=C_CORAL, edgecolor="#111111", lw=0.45, label="Counting")
    ax1.bar(x + 1.5 * w, ch_s01, w, color=C_GRAY, edgecolor="#111111", lw=0.45, label="Chunks Off")
    ax1.axhline(4.0, color=C_BLACK, ls="--", lw=0.9)
    ax1.text(2.42, 4.08, "chance", ha="right", va="bottom", fontsize=6.5, style="italic", color="#333333")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats)
    ax1.set_ylim(2.5, 6.45)
    ax1.set_yticks([3, 4, 5, 6])
    ax1.set_xlabel("Test phrase type")
    ax1.set_ylabel("Fragments chosen (of 8)")
    ax1.set_title("(a) Saffran (2001) hierarchy", pad=29)
    ax1.grid(axis="y", ls="--", alpha=0.28, lw=0.6)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.50, 1.015), frameon=True,
               framealpha=0.95, edgecolor="#cccccc", fontsize=6.4, ncol=2,
               columnspacing=0.6, handlelength=1.1, handletextpad=0.3)

    # Panel (b): Thompson & Newport (2007) Pattern
    conds = ["Opt", "Rep", "Move", "Size", "Comb", "C5%"]
    keys = ["Opt", "Rep", "Move", "Size", "Comb", "Comb5%"]
    h_tn = np.array([10.5, 25.5, 21.5, -3.0, 25.5, 36.5])
    f_tn = np.array([full["tn07"]["conditions"][k]["d5_welch"]["diff"] for k in keys])
    c_tn = np.array([cnt["tn07"]["conditions"][k]["d5_welch"]["diff"] for k in keys])

    x2 = np.arange(len(conds))
    ax2.plot(x2, h_tn / h_tn.max(), "o-", color=C_BLACK, lw=1.6, ms=4.0, label="Human")
    ax2.plot(x2, f_tn / f_tn.max(), "s-", color=C_BLUE, lw=1.6, ms=3.8, label="Full ($r{=}.91$)")
    ax2.plot(x2, c_tn / c_tn.max(), "^--", color=C_CORAL, lw=1.45, ms=4.0, label="Count ($r{=}.78$)")
    ax2.axhline(0, color="#666666", lw=0.75, ls=":")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(conds, fontsize=6.8)
    ax2.set_ylim(-0.18, 1.12)
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_xlabel("Boundary-cue manipulation")
    ax2.set_ylabel("Normalized Day-5 gain")
    ax2.set_title("(b) Thompson & Newport cues", pad=29)
    ax2.grid(axis="y", ls="--", alpha=0.28, lw=0.6)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.50, 1.015), frameon=True,
               framealpha=0.95, edgecolor="#cccccc", fontsize=6.2, ncol=3,
               columnspacing=0.45, handlelength=1.15, handletextpad=0.22)

    # Panel (c): Cross-Paradigm Ablations — color-blind-safe palette (Blue, Coral, Teal, Purple, Gray)
    arms_p = [
        ("Full", full, C_BLUE),
        ("Count", cnt, C_CORAL),
        ("Parse Off", poff, C_TEAL),
        ("Score Off", soff, C_PURPLE),
        ("Chunks Off", coff, C_GRAY),
    ]
    metrics = ["Saffran\nrules", "Reeder\noverlap", "K&S\nchunk"]
    x3 = np.arange(len(metrics))
    w3 = 0.16
    for j, (nm, d_arm, col) in enumerate(arms_p):
        rt = 0.5 * (d_arm["s01"]["adult"]["RT1"] + d_arm["s01"]["adult"]["RT2"])
        m1 = max(0.0, 1.0 - abs(rt - 16.55) / 4.55)
        r_ov = 0.5 * (d_arm["rna13"]["E1"]["R"] + d_arm["rna13"]["E2"]["R"])
        m2 = max(0.0, 1.0 - abs(r_ov - 0.08) / 0.30)
        ks_c = d_arm["ks96"]["H_minus_L"]
        m3 = max(0.0, 1.0 - abs(ks_c - 9.2) / 9.2)
        vals = [m1, m2, m3]
        xs_b = x3 + (j - 2) * w3
        ax3.bar(xs_b, vals, w3, color=col, edgecolor="#111111", lw=0.40, label=nm)
        for xi, vi in zip(xs_b, vals):
            if vi <= 0.005:
                ax3.text(xi, 0.03, "0", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=col)

    ax3.set_xticks(x3)
    ax3.set_xticklabels(metrics, fontsize=6.8)
    ax3.set_ylim(0, 1.12)
    ax3.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax3.set_xlabel("Human benchmark signature")
    ax3.set_ylabel("Closeness to human ($1 - |\\Delta|/s$)")
    ax3.set_title("(c) Cross-paradigm ablations", pad=29)
    ax3.grid(axis="y", ls="--", alpha=0.28, lw=0.6)
    ax3.legend(loc="lower center", bbox_to_anchor=(0.50, 1.015), frameon=True,
               framealpha=0.95, edgecolor="#cccccc", fontsize=5.8, ncol=3,
               columnspacing=0.40, handlelength=0.95, handletextpad=0.22)

    fig.tight_layout(pad=0.60, w_pad=1.20)
    out = os.path.join(OUT, "fig4_psych_profiles.pdf")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("Wrote", out)


def _draw_chessboard(ax, board_items, chunks, title, subtitle="", piece_fs=6.4, show_coords=True):
    """Draw a clean publication-grade 8x8 chessboard highlighting K=4 WM chunks."""
    SLOT_FILLS = ["#bdd8f2", "#bfe6d5", "#f6d5bc", "#ddd1f0"]
    SLOT_EDGES = ["#1b5ea8", "#117056", "#b85d28", "#483e8c"]
    RAW_FILL   = "#e8e8e8"
    RAW_EDGE   = "#555555"

    sq_chunk = {}
    for si, ch in enumerate(chunks):
        for pc in ch["pieces"]:
            sq_chunk[(pc["file"], pc["rank"])] = (si, pc["role"], ch["kind"])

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
                    ax.add_patch(mpatches.Polygon(
                        [(f + 0.71, r + 0.945), (f + 0.945, r + 0.945), (f + 0.945, r + 0.71)],
                        closed=True, facecolor="#d48806", edgecolor="none", zorder=4
                    ))
                else:
                    ax.add_patch(mpatches.Rectangle((f + 0.06, r + 0.06), 0.88, 0.88,
                                                    facecolor="none", edgecolor=RAW_EDGE, lw=1.05, ls=":", zorder=3))

    for item in board_items:
        f, r, p = item["file"], item["rank"], item["piece"]
        is_white = p[0] == "w"
        letter = p[1]
        recalled = (f, r) in sq_chunk
        alpha = 1.0 if recalled else 0.34
        circ_fc = "#ffffff" if is_white else "#191919"
        txt_col = "#111111" if is_white else "#ffffff"
        ax.add_patch(mpatches.Circle((f + 0.5, r + 0.5), 0.35, facecolor=circ_fc, edgecolor="#111111",
                                     lw=0.85 if recalled else 0.55, alpha=alpha, zorder=5))
        ax.text(f + 0.5, r + 0.485, letter, ha="center", va="center",
                fontsize=piece_fs, fontweight="bold", color=txt_col, alpha=alpha, zorder=6)

    ax.add_patch(mpatches.Rectangle((0, 0), 8, 8, facecolor="none", edgecolor="#111111", lw=1.0, zorder=7))
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 8)
    ax.set_aspect("equal")
    if show_coords:
        ax.set_xticks([i + 0.5 for i in range(8)])
        ax.set_xticklabels(list("abcdefgh"), fontsize=6.5)
        ax.set_yticks([i + 0.5 for i in range(8)])
        ax.set_yticklabels([str(i + 1) for i in range(8)], fontsize=6.5)
        ax.tick_params(length=0, pad=1.8)
    else:
        ax.set_xticks([])
        ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, fontsize=7.6, fontweight="bold", pad=3.5)
    if subtitle:
        ax.set_xlabel(subtitle, fontsize=6.6, labelpad=2.5)


def make_fig_chess_case():
    """Fig 4 (in-paper single-column) + Appendix Figs 1-2: Real Chess Case Studies (sans-serif)."""
    cs_path = os.path.join(RES, "case_studies_seed13.json")
    if not os.path.exists(cs_path):
        print("Skipping chess case study (JSON not yet present):", cs_path)
        return
    cs = json.load(open(cs_path))["chess"]
    mid = cs["top_mid_cases"][0]  # Board 12: 24 pcs, Master=17, Class A=9, CF=13
    rnd = cs["top_rnd_cases"][0]  # Random Board 6: 26 pcs, Master=4, CF=5

    # 1) Main paper single-column 2-board figure (3.42 in wide, larger piece & legend text)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.42, 2.12))
    _draw_chessboard(
        ax1, mid["board"], mid["master_full_chunks"],
        title="Middlegame (17 / 24 pcs)",
        subtitle="4 chunks: 12 core + 5 slot",
        piece_fs=5.9, show_coords=True
    )
    _draw_chessboard(
        ax2, rnd["board"], rnd["master_full_chunks"],
        title="Random board (4 / 26 pcs)",
        subtitle="4 single-piece fallbacks",
        piece_fs=5.9, show_coords=True
    )
    h_core = mpatches.Patch(facecolor="#bdd8f2", edgecolor="#1b5ea8", lw=1.2, label="Core ($T_{\\mathrm{cnt}}$)")
    h_slot = mpatches.Patch(facecolor="#bdd8f2", edgecolor="#1b5ea8", lw=1.2, ls="--", label="Slot ($T_{\\mathrm{ctx}}$)")
    h_raw  = mpatches.Patch(facecolor="#e8e8e8", edgecolor="#555555", lw=1.0, ls=":", label="Singleton")
    fig.legend(handles=[h_core, h_slot, h_raw], loc="lower center", bbox_to_anchor=(0.51, 0.00),
               ncol=3, frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=6.3,
               columnspacing=0.60, handlelength=1.15, handletextpad=0.28)
    fig.tight_layout(pad=0.22, w_pad=0.60, rect=(0, 0.17, 1, 1))
    out = os.path.join(OUT, "fig_chess_case_study.pdf")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Wrote", out)

    # 2) Appendix 3-board progression figure (Board 12)
    fig, axes = plt.subplots(1, 3, figsize=(7.00, 2.82))
    _draw_chessboard(
        axes[0], mid["board"], mid["class_a_full_chunks"],
        title="(a) Class A: 300 games (9 / 24 pcs)",
        subtitle="3 small chunks + 1 singleton",
        piece_fs=6.6, show_coords=True
    )
    _draw_chessboard(
        axes[1], mid["board"], mid["master_full_chunks"],
        title="(b) Master: 27k games (17 / 24 pcs)",
        subtitle="4 templates: 12 core + 5 variable slots",
        piece_fs=6.6, show_coords=True
    )
    _draw_chessboard(
        axes[2], mid["board"], mid["master_cf_chunks"],
        title="(c) Fixed Counting: 27k (13 / 24 pcs)",
        subtitle="Exact-match fragments only (no slots)",
        piece_fs=6.6, show_coords=True
    )
    h_core2 = mpatches.Patch(facecolor="#bdd8f2", edgecolor="#1b5ea8", lw=1.3, label="Fixed core piece (Content tree)")
    h_slot2 = mpatches.Patch(facecolor="#bdd8f2", edgecolor="#1b5ea8", lw=1.3, ls="--", label="Variable slot piece (Context tree, gold corner)")
    h_raw2  = mpatches.Patch(facecolor="#e8e8e8", edgecolor="#555555", lw=1.0, ls=":", label="Single-piece fallback")
    fig.legend(handles=[h_core2, h_slot2, h_raw2], loc="lower center", bbox_to_anchor=(0.50, 0.01),
               ncol=3, frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=6.7,
               columnspacing=0.95, handlelength=1.4, handletextpad=0.38)
    fig.tight_layout(pad=0.45, w_pad=0.85, rect=(0, 0.13, 1, 1))
    out2 = os.path.join(OUT, "fig_appendix_chess_prog.pdf")
    fig.savefig(out2, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("Wrote", out2)

    # 3) Appendix Board 42 vs Random Board 6
    mid2 = cs["top_mid_cases"][3]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.80, 2.94))
    _draw_chessboard(
        ax1, mid2["board"], mid2["master_full_chunks"],
        title="(a) Middlegame Board 42 (17 / 25 pcs)",
        subtitle="7-pc fortress, 5-pc tension, 4-pc shield, 1 singleton",
        piece_fs=6.7, show_coords=True
    )
    _draw_chessboard(
        ax2, rnd["board"], rnd["master_full_chunks"],
        title="(b) Randomized Board 6 (4 / 26 pcs)",
        subtitle="No consolidated templates matched (4 singletons)",
        piece_fs=6.7, show_coords=True
    )
    fig.legend(handles=[h_core2, h_slot2, h_raw2], loc="lower center", bbox_to_anchor=(0.50, 0.01),
               ncol=3, frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=6.4,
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

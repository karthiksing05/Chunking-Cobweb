"""Generate publication-grade vector PDF figures for the CogSci 2027 paper
directly from verified JSON outputs of Zero-Weight Two-Tree SNML TRELLIS.

All figures are sized 1:1 to CogSci column/text widths (3.375 in / 7.00 in)
with rendered font sizes >= 7.2-9.0 pt throughout for crisp legibility.

Produces:
  - figures/fig1_architecture.pdf   (Column-width unified 1D/2D 4-step cycle)
  - figures/fig2_grammar_curves.pdf (2-panel: G1/G2 Parse F1 & Production curves, n=12 blind)
  - figures/fig3_chess_cs73.pdf     (2-panel: Chase & Simon expertise curve + 5-arm Master comparison)
  - figures/fig4_psych_profiles.pdf (3-panel: Saffran 2001, T&N 2007 pattern, cross-paradigm ablations)
"""
from __future__ import annotations

import json
import math
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
RES = os.path.join(ROOT, "experiments", "v3", "results", "snml_v2")
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "font.size": 8.3,
    "axes.titlesize": 8.4,
    "axes.labelsize": 7.9,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

P_CNT_DARK = "#245d9b"
P_CNT_FILL = "#cfe2f7"
P_CTX_DARK = "#1f6f4a"
P_CTX_FILL = "#cdebd9"
P_TOK_DARK = "#9b3d33"
P_TOK_FILL = "#f7d5d1"
P_GOLD_DARK = "#a85d17"
P_GOLD_FILL = "#fce9ca"

C_BLUE   = "#1f5aa6"
C_TEAL   = "#0e8a7d"
C_ORANGE = "#d96b1f"
C_PURPLE = "#6f42c1"
C_RED    = "#c0392b"
C_GRAY   = "#6c757d"
C_DARK   = "#222222"


def make_fig1():
    """Fig 1: Column-width (3.375 in) 4-step incremental cycle schematic."""
    fig, ax = plt.subplots(figsize=(3.375, 2.98))
    ax.set_xlim(0.0, 3.375)
    ax.set_ylim(0.0, 2.98)
    ax.axis("off")

    def draw_card(y0, h, num, title, subtitle, accent_dark):
        ax.add_patch(mpatches.FancyBboxPatch(
            (0.04, y0), 3.295, h,
            boxstyle="round,pad=0.0,rounding_size=0.055",
            facecolor="white", edgecolor="#3a3a3a", linewidth=0.85, zorder=1
        ))
        ax.add_patch(mpatches.FancyBboxPatch(
            (0.04, y0), 0.26, h,
            boxstyle="round,pad=0.0,rounding_size=0.055",
            facecolor=accent_dark, edgecolor=accent_dark, linewidth=0.5, zorder=2
        ))
        ax.text(0.17, y0 + h / 2, str(num), ha="center", va="center",
                fontsize=9.0, fontweight="bold", color="white", family="sans-serif", zorder=3)
        ax.text(0.38, y0 + h - 0.135, title, ha="left", va="center",
                fontsize=8.3, fontweight="bold", color=accent_dark, zorder=3)
        ax.text(0.38, y0 + h - 0.285, subtitle, ha="left", va="center",
                fontsize=7.3, color="#444444", zorder=3)

    def draw_pill(x, y, text, w, h=0.185, fill=P_TOK_FILL, ec=P_TOK_DARK, fs=7.2, bold=False):
        ax.add_patch(mpatches.FancyBboxPatch(
            (x - w / 2, y - h / 2), w, h,
            boxstyle="round,pad=0.0,rounding_size=0.038",
            facecolor=fill, edgecolor=ec, linewidth=0.75, zorder=4
        ))
        ax.text(x, y - 0.004, text, ha="center", va="center",
                fontsize=fs, fontweight=("bold" if bold else "normal"),
                color="#1a1a1a", zorder=5)

    def down_arrow(y_top, y_bot):
        ax.annotate(
            "", xy=(1.69, y_bot), xytext=(1.69, y_top),
            arrowprops=dict(arrowstyle="-|>,head_width=0.17,head_length=0.17",
                            lw=0.95, color="#333333"),
            zorder=6,
        )

    h = 0.635
    gap = 0.125
    ys = [2.98 - 0.03 - h - i * (h + gap) for i in range(4)]

    # Step 1
    y1 = ys[0]
    draw_card(y1, h, 1, "Categorize units ($T_{\\mathrm{ctx}}$, SNML-1)",
              "Shared outer & functional-frame context", P_CTX_DARK)
    draw_pill(0.70, y1 + 0.145, "the, a", 0.48, fill=P_CTX_FILL, ec=P_CTX_DARK)
    draw_pill(1.36, y1 + 0.145, "ripe, big", 0.62, fill=P_CTX_FILL, ec=P_CTX_DARK)
    draw_pill(2.14, y1 + 0.145, "boy, cake", 0.68, fill=P_CTX_FILL, ec=P_CTX_DARK)
    draw_pill(2.90, y1 + 0.145, "eats, runs", 0.64, fill=P_CTX_FILL, ec=P_CTX_DARK)
    down_arrow(y1 - 0.01, ys[1] + h + 0.01)

    # Step 2
    y2 = ys[1]
    draw_card(y2, h, 2, "Compose chunks (Bidirectional Closure)",
              "1D: $\\Delta\\mathrm{cl} - \\mathrm{pull}_R$ + endo  |  2D: 8-nbr grid", P_TOK_DARK)
    draw_pill(0.95, y2 + 0.145, "[the ripe cake]", 0.98, fill=P_TOK_FILL, ec=P_TOK_DARK)
    draw_pill(2.38, y2 + 0.145, "[eats [the cake]]", 1.15, fill=P_TOK_FILL, ec=P_TOK_DARK)
    down_arrow(y2 - 0.01, ys[2] + h + 0.01)

    # Step 3
    y3 = ys[2]
    draw_card(y3, h, 3, "Store content & templates ($T_{\\mathrm{cnt}}$, SNML-1)",
              "1D head partners  |  2D chess templates ($\\tau{=}30$)", P_CNT_DARK)
    draw_pill(1.06, y3 + 0.145, "eat/bake → food", 1.15, fill=P_CNT_FILL, ec=P_CNT_DARK)
    draw_pill(2.47, y3 + 0.145, "K-side castle tpl", 1.18, fill=P_CNT_FILL, ec=P_CNT_DARK)
    down_arrow(y3 - 0.01, ys[3] + h + 0.01)

    # Step 4
    y4 = ys[3]
    draw_card(y4, h, 4, "Zero-weight readout, generation & WM recall",
              "Luce 2AFC  |  top-down trees  |  $K{=}4$ MDL slots", P_GOLD_DARK)
    draw_pill(0.96, y4 + 0.145, "Novel clauses", 0.96, fill=P_GOLD_FILL, ec=P_GOLD_DARK)
    draw_pill(2.26, y4 + 0.145, "Recall ($K{=}4$)", 1.10, fill=P_GOLD_FILL, ec=P_GOLD_DARK)

    # Feedback arrow from Step 3 back to Step 1
    ax.annotate(
        "", xy=(3.31, y1 + h * 0.5), xytext=(3.31, y3 + h * 0.5),
        arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.16",
                        connectionstyle="arc3,rad=0.18", lw=0.9,
                        linestyle="--", color=P_CTX_DARK),
        zorder=7,
    )
    ax.text(3.25, (y1 + y3 + h) / 2, "chunks\n→ $T_{\\mathrm{ctx}}$",
            ha="right", va="center", fontsize=6.7, color=P_CTX_DARK,
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88),
            zorder=8)

    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    out = os.path.join(OUT, "fig1_architecture.pdf")
    fig.savefig(out)
    plt.close(fig)
    print("Wrote", out)


def make_fig2():
    """Fig 2: Controlled Grammar Learning Curves (12 blind seeds, mean ± 95% t-CI)."""
    d = json.load(open(os.path.join(RES, "v21_grammar_blind12.json")))
    ckpts = d["ckpts"]
    s1 = d["summary"]["G1"]
    s2 = d["summary"]["G2"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.00, 2.35), sharey=True)

    # Panel (a): Parse F1 learning curves
    for label, s, col, mk in [
        ("G1 Plain (Full)", s1, C_BLUE, "o"),
        ("G2 Embedded (Full)", s2, C_ORANGE, "s"),
    ]:
        ys = np.array([s["curve"][str(k)]["f1"][0] for k in ckpts])
        ci = np.array([s["curve"][str(k)]["f1"][1] for k in ckpts])
        ax1.plot(ckpts, ys, marker=mk, markersize=3.8, lw=1.7, color=col, label=label, zorder=4)
        ax1.fill_between(ckpts, np.clip(ys - ci, 0, 1), np.clip(ys + ci, 0, 1), color=col, alpha=0.15, zorder=3)

    # Reference lines at n=2,000
    ax1.axhline(s1["baselines_1000"]["true_cat"][0], color=C_BLUE, ls=":", lw=1.0, alpha=0.8)
    ax1.text(2030, s1["baselines_1000"]["true_cat"][0] + 0.015, "G1 True Cat (.95)",
             ha="right", va="bottom", fontsize=6.8, color=C_BLUE)

    ax1.axhline(s2["baselines_2000"]["true_cat"][0], color=C_ORANGE, ls=":", lw=1.0, alpha=0.8)
    ax1.text(2030, s2["baselines_2000"]["true_cat"][0] - 0.025, "G2 True Cat (.77)",
             ha="right", va="top", fontsize=6.8, color=C_ORANGE)

    ax1.axhline(s2["baselines_2000"]["backward_tp"][0], color=C_GRAY, ls="--", lw=1.0, alpha=0.85)
    ax1.text(2030, s2["baselines_2000"]["backward_tp"][0] + 0.015, "G2 Backward TP (.62)",
             ha="right", va="bottom", fontsize=6.8, color="#444444")

    ax1.axhline(s1["baselines_2000"]["counting"][0], color=C_RED, ls="-.", lw=0.95, alpha=0.75)
    ax1.text(2030, s1["baselines_2000"]["counting"][0] - 0.02, "Counting G1/G2 (.45/.40)",
             ha="right", va="top", fontsize=6.8, color=C_RED)

    ax1.set_title("(a) Unsupervised Held-Out Parse F1 (Blind $n=12$)")
    ax1.set_xlabel("Training utterances (strictly incremental)")
    ax1.set_ylabel("Score (mean $\\pm$ 95% $t$ CI)")
    ax1.set_xlim(0, 2080)
    ax1.set_ylim(0.05, 1.04)
    ax1.grid(axis="y", alpha=0.25, lw=0.6)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#dddddd", bbox_to_anchor=(0.99, 0.02))

    # Panel (b): Novel Top-Down Production curves (Syn and Sem|Syn)
    for label, s, key, col, ls, mk in [
        ("G1 Syntax", s1, "syn", C_BLUE, "-", "o"),
        ("G1 Sem | Syn", s1, "sem_given_syn", C_TEAL, "--", "^"),
        ("G2 Syntax", s2, "syn", C_ORANGE, "-", "s"),
        ("G2 Sem | Syn", s2, "sem_given_syn", C_RED, "--", "d"),
    ]:
        ys = np.array([s["curve"][str(k)][key][0] for k in ckpts])
        ci = np.array([s["curve"][str(k)][key][1] for k in ckpts])
        ax2.plot(ckpts, ys, marker=mk, markersize=3.5, lw=1.6, ls=ls, color=col, label=label, zorder=4)
        ax2.fill_between(ckpts, np.clip(ys - ci, 0, 1), np.clip(ys + ci, 0, 1), color=col, alpha=0.12, zorder=3)

    ax2.set_title("(b) Novel Top-Down Production (Blind $n=12$)")
    ax2.set_xlabel("Training utterances (strictly incremental)")
    ax2.set_xlim(0, 2080)
    ax2.grid(axis="y", alpha=0.25, lw=0.6)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#dddddd", ncol=2)

    fig.tight_layout(pad=0.65, w_pad=1.0)
    out = os.path.join(OUT, "fig2_grammar_curves.pdf")
    fig.savefig(out)
    plt.close(fig)
    print("Wrote", out)


def make_fig3():
    """Fig 3: Chase & Simon (1973) Chess Recall Curve & 5-Arm Master Comparison."""
    ch = json.load(open(os.path.join(RES, "chess_cs73_tcnt_5seed.json")))
    ckpts = ch["checkpoints"]  # [0, 25, 100, 300, 1000, 3000, 10000, 27000]
    S = ch["summary"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.00, 2.38), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Use shifted log scale so n=0 plots cleanly at x=10
    xs = [max(k, 10) for k in ckpts]

    def plot_curve(arm, field, label, col, ls="-", mk="o", lw=1.65):
        ys = np.array([S[arm][str(k)][field][0] for k in ckpts])
        ci = np.array([S[arm][str(k)][field][1] for k in ckpts])
        ax1.plot(xs, ys, marker=mk, markersize=3.8, lw=lw, ls=ls, color=col, label=label, zorder=4)
        ax1.fill_between(xs, ys - ci, ys + ci, color=col, alpha=0.14, zorder=3)

    plot_curve("full_tcnt", "mid", "Full $T_{\\mathrm{cnt}}$ (Middle)", C_BLUE, "-", "o", 1.8)
    plot_curve("full_tcnt", "end", "Full $T_{\\mathrm{cnt}}$ (Endgame)", C_TEAL, "-", "^", 1.5)
    plot_curve("full_tcnt", "rnd", "Full $T_{\\mathrm{cnt}}$ (Random)", C_BLUE, ":", "s", 1.3)
    plot_curve("counting_tau", "mid", "Counting$_{\\tau{=}30}$ (Middle)", C_ORANGE, "--", "d", 1.45)
    plot_curve("counting_2", "rnd", "Counting$_{\\geq 2}$ (Random)", C_RED, ":", "v", 1.3)
    plot_curve("shuffled_tcnt", "mid", "Shuffled $T_{\\mathrm{cnt}}$ (Middle)", C_GRAY, "-.", "x", 1.25)

    # Human Chase & Simon (1973) Middlegame benchmarks (Beginner ~4, Class A ~8, Master ~16)
    ax1.scatter([25, 300, 27000], [4.0, 8.0, 16.0], marker="*", s=58, color=C_DARK, zorder=6, label="Human Mid (Beg/A/Mst)")

    ax1.set_xscale("log")
    ax1.set_xticks([10, 25, 100, 300, 1000, 3000, 10000, 27000])
    ax1.set_xticklabels(["0", "25", "100", "300", "1k", "3k", "10k", "27k"])
    ax1.set_ylim(2.8, 19.6)
    ax1.set_xlabel("Master games observed ($K=4$ WM slots, $\\tau=30$)")
    ax1.set_ylabel("Pieces recalled (first trial)")
    ax1.set_title("(a) Chase & Simon (1973) Expertise Curve (5 seeds)")
    ax1.grid(axis="y", alpha=0.25, lw=0.6)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, edgecolor="#dddddd", fontsize=6.4, ncol=2, columnspacing=0.8, handlelength=1.5)

    # Panel (b): Master (n=27,000) Structured Advantage (Mid-Rnd) & Within-Chunk Relation Fit r_within
    arms = [
        ("Full\n$T_{\\mathrm{cnt}}$", "full_tcnt", C_BLUE),
        ("Count\n$\\tau{=}30$", "counting_tau", C_ORANGE),
        ("Count\n$\\geq 2$", "counting_2", C_RED),
        ("Shuf.\n$T_{\\mathrm{cnt}}$", "shuffled_tcnt", C_GRAY),
        ("Chunks\nOff", "chunks_off", "#999999"),
    ]
    x = np.arange(len(arms))
    w = 0.37

    adv_m = [S[a]["27000"]["mid_minus_rnd"][0] for _, a, _ in arms]
    adv_c = [S[a]["27000"]["mid_minus_rnd"][1] for _, a, _ in arms]
    rw_m = [S[a]["27000"]["r_within"][0] for _, a, _ in arms]
    rw_c = [S[a]["27000"]["r_within"][1] for _, a, _ in arms]

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)

    b1 = ax2.bar(x - w / 2, adv_m, w, yerr=adv_c, capsize=2.2,
                 color=[c for _, _, c in arms], alpha=0.88, edgecolor="#222222", lw=0.6, label="Mid $-$ Rnd (pcs)")
    b2 = ax2_r.bar(x + w / 2, rw_m, w, yerr=rw_c, capsize=2.2,
                   color="white", hatch="///", edgecolor=[c for _, _, c in arms], lw=1.0, label="Relation fit $r_{\\mathrm{within}}$")

    ax2_r.axhline(ch["r_adj_base"], color=C_DARK, ls="--", lw=1.0, alpha=0.8)
    ax2_r.text(4.42, ch["r_adj_base"] + 0.025, "8-nbr adj.\n(.626)", ha="right", va="bottom", fontsize=6.6, color=C_DARK)

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for lbl, _, _ in arms], fontsize=7.1)
    ax2.set_ylabel("Structured advantage: Mid $-$ Rnd (pcs)")
    ax2_r.set_ylabel("Within-chunk relation $r$ (16 codes)", color="#333333")
    ax2.set_ylim(0, 10.2)
    ax2_r.set_ylim(0, 1.12)
    ax2.set_title("(b) Master ($n=27\\mathrm{k}$): Advantage & Relation Fit")
    ax2.grid(axis="y", alpha=0.22, lw=0.6)

    # Combined clean legend
    h1 = mpatches.Patch(facecolor=C_BLUE, edgecolor="#222222", label="Mid $-$ Rnd (left)")
    h2 = mpatches.Patch(facecolor="white", edgecolor=C_BLUE, hatch="///", label="$r_{\\mathrm{within}}$ (right)")
    ax2.legend(handles=[h1, h2], loc="upper right", frameon=True, framealpha=0.92, edgecolor="#dddddd", fontsize=6.7)

    fig.tight_layout(pad=0.80, w_pad=1.2)
    out = os.path.join(OUT, "fig3_chess_cs73.pdf")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Wrote", out)


def make_fig4():
    """Fig 4: Human Statistical Learning & Review v21 Controls (3 panels)."""
    full = json.load(open(os.path.join(RES, "psych_verified.json")))
    cnt = json.load(open(os.path.join(RES, "v21_psych_counting.json")))
    poff = json.load(open(os.path.join(RES, "v21_psych_parse_off.json")))
    soff = json.load(open(os.path.join(RES, "v21_psych_score_off.json")))
    coff = json.load(open(os.path.join(RES, "v21_psych_chunks_off.json")))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.00, 2.28), gridspec_kw={"width_ratios": [1.0, 1.18, 1.05]})

    # Panel (a): Saffran (2001) Adult Phrase-Fragment Hierarchy (A < B < C, chance = 4.0)
    cats = ["A\n(AP)", "B\n(CP)", "C\n(FP)"]
    x = np.arange(3)
    w = 0.26
    h_s01 = [3.6, 5.2, 5.6]  # Saffran (2001) Exp 1 adult approximate phrase means (A < B, C; overall 14.4)
    f_s01 = [full["s01"]["adult"]["Frag_phrases"][k]["mean"] for k in ("A", "B", "C")]
    c_s01 = [cnt["s01"]["adult"]["Frag_phrases"][k]["mean"] for k in ("A", "B", "C")]
    ch_s01 = [coff["s01"]["adult"]["Frag_phrases"][k]["mean"] for k in ("A", "B", "C")]

    ax1.bar(x - w, f_s01, w, color=C_BLUE, label="Full (5/5)")
    ax1.bar(x, c_s01, w, color=C_RED, alpha=0.82, label="Counting")
    ax1.bar(x + w, ch_s01, w, color=C_GRAY, alpha=0.75, label="Chunks Off")
    ax1.axhline(4.0, color=C_DARK, ls="--", lw=0.9, label="Chance")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats)
    ax1.set_ylim(2.5, 7.35)
    ax1.set_ylabel("Fragment score (of 8)")
    ax1.set_title("(a) Saffran (2001) Hierarchy")
    ax1.grid(axis="y", alpha=0.22, lw=0.6)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, edgecolor="#dddddd", fontsize=6.3, ncol=2, columnspacing=0.6, handlelength=1.2)

    # Panel (b): Thompson & Newport (2007) Day-5 Phrase Pattern (normalized by own max)
    conds = ["Opt", "Rep", "Move", "Size", "Comb", "C5%"]
    keys = ["Opt", "Rep", "Move", "Size", "Comb", "Comb5%"]
    h_tn = np.array([10.5, 25.5, 21.5, -3.0, 25.5, 36.5])
    f_tn = np.array([full["tn07"]["conditions"][k]["d5_welch"]["diff"] for k in keys])
    c_tn = np.array([cnt["tn07"]["conditions"][k]["d5_welch"]["diff"] for k in keys])

    x2 = np.arange(len(conds))
    ax2.plot(x2, h_tn / h_tn.max(), "o-", color=C_DARK, lw=1.6, ms=4.2, label="Human")
    ax2.plot(x2, f_tn / f_tn.max(), "s-", color=C_BLUE, lw=1.6, ms=4.0, label="Full ($r=.91$)")
    ax2.plot(x2, c_tn / c_tn.max(), "^--", color=C_RED, lw=1.35, ms=3.8, label="Counting ($r=.78$)")
    ax2.axhline(0, color="#888888", lw=0.7, ls=":")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(conds, fontsize=7.0)
    ax2.set_ylim(-0.22, 1.14)
    ax2.set_ylabel("Normalized Day-5 effect")
    ax2.set_title("(b) Thompson & Newport Pattern")
    ax2.grid(axis="y", alpha=0.22, lw=0.6)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#dddddd", fontsize=6.6)

    # Panel (c): Cross-Paradigm Ablation Profiles (normalized 0..1)
    arms_p = [("Full", full, C_BLUE), ("Count", cnt, C_RED), ("P$-$", poff, C_ORANGE), ("S$-$", soff, C_PURPLE), ("Chk$-$", coff, C_GRAY)]
    metrics = ["S01\nRules", "RNA\nFullOv", "K&S\nChunk"]
    x3 = np.arange(len(metrics))
    w3 = 0.16
    for j, (nm, d_arm, col) in enumerate(arms_p):
        # Normalized to 0..1 where higher = closer to human signature:
        # 1) S01 rule gain above chance: (mean(RT1,RT2) - 12) / (17.5 - 12)
        rt = 0.5 * (d_arm["s01"]["adult"]["RT1"] + d_arm["s01"]["adult"]["RT2"])
        m1 = max(0.0, min(1.1, (rt - 12.0) / 5.6))
        # 2) Reeder full-overlap fidelity: 1 - mean(R_E1, R_E2) / 0.40 (human ~ 0.08 -> 0.80)
        r_ov = 0.5 * (d_arm["rna13"]["E1"]["R"] + d_arm["rna13"]["E2"]["R"])
        m2 = max(0.0, 1.0 - r_ov / 0.40)
        # 3) K&S chunk strength / 14.4 (capped at 1.15 for visual clarity; Counting over-shoots to +31.9!)
        ks_c = d_arm["ks96"]["H_minus_L"]
        m3 = max(0.0, min(1.15, ks_c / 14.4))
        ax3.bar(x3 + (j - 2) * w3, [m1, m2, m3], w3, color=col, alpha=0.88, label=nm)

    ax3.set_xticks(x3)
    ax3.set_xticklabels(metrics, fontsize=7.0)
    ax3.set_ylim(0, 1.32)
    ax3.set_ylabel("Normalized human fit")
    ax3.set_title("(c) Ablations & Controls")
    ax3.grid(axis="y", alpha=0.22, lw=0.6)
    ax3.legend(loc="upper center", frameon=True, framealpha=0.94, edgecolor="#dddddd", fontsize=6.0, ncol=3, columnspacing=0.5, handletextpad=0.25, handlelength=1.0)

    fig.tight_layout(pad=0.75, w_pad=1.25)
    out = os.path.join(OUT, "fig4_psych_profiles.pdf")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Wrote", out)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("ALL 4 FIGURES GENERATED.")

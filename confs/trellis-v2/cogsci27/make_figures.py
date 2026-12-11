"""Generate publication-grade vector PDF figures for the CogSci 2027 paper
directly from verified, strictly incremental Zero-Weight Two-Tree SNML TRELLIS outputs.

All figures are sized 1:1 to CogSci column/text widths (3.375 in / 7.00 in)
with rendered font sizes >= 7.3-9.2 pt throughout for crisp legibility.

Produces:
  - figures/fig1_architecture.pdf       (Column-width 4-step incremental cycle)
  - figures/fig2_psych_profiles.pdf     (4-panel: T&N, Reeder, Saffran 2001, Frank 2010)
  - figures/fig3_parsing_production.pdf (3-panel: Human ablations + TRELLIS-v1-style G1/G2 learning curves)
"""
from __future__ import annotations

import json
import os
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "font.size": 8.5,
    "axes.titlesize": 8.6,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Clean academic palette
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


def make_fig1():
    """Fig 1: Column-width (3.375 in) 4-step incremental cycle schematic.
    Sized 1:1 at 3.375 in width so every label renders at 7.5-9.2 pt."""
    fig, ax = plt.subplots(figsize=(3.375, 3.16))
    ax.set_xlim(0.0, 3.375)
    ax.set_ylim(0.0, 3.16)
    ax.axis("off")

    def draw_card(y0, h, num, title, subtitle, accent_dark):
        ax.add_patch(mpatches.FancyBboxPatch(
            (0.04, y0), 3.295, h,
            boxstyle="round,pad=0.0,rounding_size=0.06",
            facecolor="white", edgecolor="#3a3a3a", linewidth=0.9, zorder=1
        ))
        ax.add_patch(mpatches.FancyBboxPatch(
            (0.04, y0), 0.28, h,
            boxstyle="round,pad=0.0,rounding_size=0.06",
            facecolor=accent_dark, edgecolor=accent_dark, linewidth=0.5, zorder=2
        ))
        ax.text(0.18, y0 + h / 2, str(num), ha="center", va="center",
                fontsize=9.2, fontweight="bold", color="white", family="sans-serif", zorder=3)
        ax.text(0.40, y0 + h - 0.14, title, ha="left", va="center",
                fontsize=8.5, fontweight="bold", color=accent_dark, zorder=3)
        ax.text(0.40, y0 + h - 0.295, subtitle, ha="left", va="center",
                fontsize=7.5, color="#444444", zorder=3)

    def draw_pill(x, y, text, w, h=0.195, fill=P_TOK_FILL, ec=P_TOK_DARK, fs=7.5, bold=False):
        ax.add_patch(mpatches.FancyBboxPatch(
            (x - w / 2, y - h / 2), w, h,
            boxstyle="round,pad=0.0,rounding_size=0.04",
            facecolor=fill, edgecolor=ec, linewidth=0.8, zorder=4
        ))
        ax.text(x, y - 0.005, text, ha="center", va="center",
                fontsize=fs, fontweight=("bold" if bold else "normal"),
                color="#1a1a1a", zorder=5)

    def down_arrow(y_top, y_bot):
        ax.annotate(
            "", xy=(1.69, y_bot), xytext=(1.69, y_top),
            arrowprops=dict(arrowstyle="-|>,head_width=0.19,head_length=0.19",
                            lw=1.0, color="#333333"),
            zorder=6,
        )

    h = 0.67
    gap = 0.14
    ys = [3.16 - 0.03 - h - i * (h + gap) for i in range(4)]

    # Step 1
    y1 = ys[0]
    draw_card(y1, h, 1, "Categorize units ($T_{\\mathrm{ctx}}$)",
              "Group words & chunks by outer context", P_CTX_DARK)
    draw_pill(0.71, y1 + 0.16, "the, a", 0.50, fill=P_CTX_FILL, ec=P_CTX_DARK)
    draw_pill(1.41, y1 + 0.16, "boy, girl", 0.66, fill=P_CTX_FILL, ec=P_CTX_DARK)
    draw_pill(2.22, y1 + 0.16, "eats, bakes", 0.74, fill=P_CTX_FILL, ec=P_CTX_DARK)
    draw_pill(2.96, y1 + 0.16, "cake", 0.50, fill=P_CTX_FILL, ec=P_CTX_DARK)
    down_arrow(y1 - 0.01, ys[1] + h + 0.01)

    # Step 2
    y2 = ys[1]
    draw_card(y2, h, 2, "Compose chunks (closure)",
              "Merge rising-closure pairs bottom-up", P_CNT_DARK)
    draw_pill(0.95, y2 + 0.16, "[the boy]", 0.92, fill=P_CNT_FILL, ec=P_CNT_DARK, fs=7.6, bold=True)
    draw_pill(2.38, y2 + 0.16, "[eats [a cake]]", 1.38, fill=P_CNT_FILL, ec=P_CNT_DARK, fs=7.6, bold=True)
    down_arrow(y2 - 0.01, ys[2] + h + 0.01)

    # Step 3
    y3 = ys[2]
    draw_card(y3, h, 3, "Store spans & partners ($T_{\\mathrm{cnt}}$)",
              "Log spans/trees; feed chunks back to $T_{\\mathrm{ctx}}$", P_GOLD_DARK)
    draw_pill(1.15, y3 + 0.16, "spans & trees", 1.16, fill=P_GOLD_FILL, ec=P_GOLD_DARK)
    draw_pill(2.54, y3 + 0.16, "eat \u2192 food ($T_{\\mathrm{cnt}}$)", 1.38, fill=P_GOLD_FILL, ec=P_GOLD_DARK)
    down_arrow(y3 - 0.01, ys[3] + h + 0.01)

    # Step 4
    y4 = ys[3]
    draw_card(y4, h, 4, "Score & generate",
              "Unweighted readout & tree re-expansion", P_TOK_DARK)
    toks = [("the", 0.42, False), ("girl", 0.46, True), ("eats", 0.50, False),
            ("a", 0.30, False), ("pear", 0.52, True)]
    tx = 0.67
    for wt, tw, is_new in toks:
        draw_pill(tx + tw / 2, y4 + 0.16, wt, tw,
                  fill=(P_GOLD_FILL if is_new else P_TOK_FILL),
                  ec=(P_GOLD_DARK if is_new else P_TOK_DARK),
                  fs=7.6, bold=is_new)
        tx += tw + 0.08

    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    fig.savefig(os.path.join(OUT, "fig1_architecture.pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def make_fig2():
    """Fig 2: Four-panel human vs. zero-weight SNML TRELLIS profiles (7.00 in width):
       (a) T&N (2007), (b) Reeder (2013), (c) Saffran (2001), (d) Frank (2010)."""
    rd = lambda rel: open(os.path.join(ROOT, rel), encoding="utf-8").read()
    pv = json.loads(rd("experiments/v3/results/snml_v2/psych_verified.json"))
    pd = json.loads(rd("experiments/v3/results/snml_v2/psych_dissociation.json"))
    tnp = rd("docs/TN07_PROTOCOL.md")
    rnp = rd("docs/RNA13_PROTOCOL.md")

    # (a) TN07 Day-5 phrase effect
    conds = ["Opt", "Rep", "Move", "Size", "Comb", "Comb5%"]
    tn_h = {}
    m = re.search(r"\| Phrase D5 \| ([\d.]+) / ([\d.]+) \| ([\d.]+) / ([\d.]+) \| ([\d.]+) / ([\d.]+) \| ([\d.]+) / ([\d.]+) \|", tnp)
    v = list(map(float, m.groups()))
    for c, i in zip(["Opt", "Rep", "Move", "Size"], range(0, 8, 2)):
        tn_h[c] = v[i] - v[i + 1]
    m = re.search(r"\| Phrase D5 \| (\d+(?:\.\d+)?) / (\d+(?:\.\d+)?) \| (\d+(?:\.\d+)?) / (\d+(?:\.\d+)?) \| 6, 8 \|", tnp)
    a, b, c_, d = map(float, m.groups())
    tn_h["Comb"] = a - b
    tn_h["Comb5%"] = c_ - d
    tn_m = {c: float(pv["tn07"]["conditions"][c]["diff"]) for c in conds}

    # (b) Reeder Exps 1-4 R ratio
    rna_h = []
    for e in range(1, 5):
        mm = re.search(r"^\| %d \|.*\| ([\d.]+)(?: \(SE [\d.]+\))? / ([\d.]+)(?: \([\d.]+\))? / ([\d.]+)" % e, rnp, re.M)
        f, n, u = map(float, mm.groups())
        rna_h.append((f - n) / (f - u))
    rna_m = [float(pv["rna13"][f"E{e}"]["R"]) for e in range(1, 5)]
    rna_nc = [float(pd["arms"]["strict_no_cat"]["rna13_reg"][f"E{e}"]["R"]) for e in range(1, 5)]

    # (c) Saffran (2001) Adults
    s01_h = [16.1, 17.0, 14.4]
    s01_m = [float(pv["s01"]["adult"]["RT1"]), float(pv["s01"]["adult"]["RT2"]), float(pv["s01"]["adult"]["Frag"])]

    # (d) Frank et al. (2010) Exp 2 Exposure
    f2_x = ["48", "100", "300", "600", "900", "1.2k"]
    f2_h = [float(x) for x in pv["frank10"]["f2"]["human_protocol"]]
    f2_m = [float(x) for x in pv["frank10"]["f2"]["model"]]
    f2_r = float(pv["frank10"]["f2"]["r"])

    nz = lambda xs: [x / max(abs(y) for y in xs) for x in xs]
    fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.15),
                            gridspec_kw={"width_ratios": [1.42, 1.05, 0.94, 1.15], "wspace": 0.44})

    # Panel (a) TN07
    ax = axs[0]
    xi = np.arange(len(conds))
    dx = 0.14
    h_n = nz([tn_h[c] for c in conds])
    m_n = nz([tn_m[c] for c in conds])
    ax.axhline(0, color="0.72", lw=0.7, zorder=0)
    for i in xi:
        ax.plot([i - dx, i + dx], [h_n[i], m_n[i]], color="0.78", lw=0.8, zorder=1)
    ax.plot(xi - dx, h_n, "o", ms=4.5, mfc="white", mec=C_BLUE, mew=1.1, ls="none", zorder=3)
    ax.plot(xi + dx, m_n, "s", ms=4.3, color=C_ORANGE, ls="none", zorder=3)
    ax.set_xticks(xi)
    ax.set_xticklabels(conds, rotation=32, ha="right", fontsize=7.5)
    ax.set_xlim(-0.55, len(conds) - 0.45)
    ax.set_ylim(-0.22, 1.18)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.tick_params(axis="y", labelsize=7.5)
    ax.set_title("(a) T&N (2007)", fontweight="bold", fontsize=8.4, pad=5)
    ax.set_ylabel("Effect / max", fontsize=8.0, labelpad=2)
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.annotate("Size null\n(+1.7)", xy=(3.14, m_n[3] + 0.05), xytext=(2.85, 0.72),
                ha="center", va="bottom", fontsize=7.3, color=C_TEAL, fontweight="bold",
                arrowprops=dict(arrowstyle="->", lw=0.8, color=C_TEAL))

    # Panel (b) Reeder
    ax = axs[1]
    xi = np.arange(4)
    ax.axhline(0, color="0.72", lw=0.7, zorder=0)
    ax.plot(xi, rna_h, "o-", ms=4.3, lw=1.1, color=C_BLUE, zorder=3)
    ax.plot(xi, rna_m, "s-", ms=4.1, lw=1.2, color=C_ORANGE, zorder=4)
    ax.plot(xi, rna_nc, "^:", ms=3.9, lw=1.0, color=C_GRAY, zorder=2)
    ax.set_xticks(xi)
    ax.set_xticklabels(["E1", "E2", "E3", "E4"], fontsize=7.5)
    ax.set_xlim(-0.35, 3.35)
    ax.set_ylim(-0.03, 0.46)
    ax.set_yticks([0.0, 0.2, 0.4])
    ax.tick_params(axis="y", labelsize=7.5)
    ax.set_title("(b) Reeder (2013)", fontweight="bold", fontsize=8.4, pad=5)
    ax.set_ylabel("Gap ratio $R$", fontsize=8.0, labelpad=2)
    ax.grid(axis="y", ls=":", alpha=0.45)

    # Panel (c) Saffran (2001)
    ax = axs[2]
    xi = np.arange(3)
    ax.axhline(12.0, color="0.65", lw=0.8, ls="--", zorder=0)
    for i in xi:
        ax.plot([i - dx, i + dx], [s01_h[i], s01_m[i]], color="0.78", lw=0.8, zorder=1)
    ax.plot(xi - dx, s01_h, "o", ms=4.5, color=C_BLUE, ls="none", zorder=3)
    ax.plot(xi + dx, s01_m, "s", ms=4.3, color=C_ORANGE, ls="none", zorder=3)
    ax.set_xticks(xi)
    ax.set_xticklabels(["Rule 1", "Rule 2", "Frag."], rotation=24, ha="right", fontsize=7.5)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(10.5, 20.0)
    ax.set_yticks([12, 16, 20])
    ax.tick_params(axis="y", labelsize=7.5)
    ax.set_title("(c) Saffran (2001)", fontweight="bold", fontsize=8.4, pad=5)
    ax.set_ylabel("Score (/ 24)", fontsize=8.0, labelpad=2)
    ax.grid(axis="y", ls=":", alpha=0.45)

    # Panel (d) Frank et al. (2010)
    ax = axs[3]
    xi = np.arange(len(f2_x))
    ax.axhline(0.5, color="0.65", lw=0.8, ls="--", zorder=0)
    ax.plot(xi, f2_h, "o-", ms=4.1, lw=1.1, mfc="white", mec=C_BLUE, mew=1.1, color=C_BLUE, zorder=3)
    ax.plot(xi, f2_m, "s-", ms=4.0, lw=1.2, color=C_ORANGE, zorder=4)
    ax.set_xticks(xi)
    ax.set_xticklabels(f2_x, rotation=32, ha="right", fontsize=7.4)
    ax.set_xlim(-0.35, len(f2_x) - 0.65)
    ax.set_ylim(0.45, 1.00)
    ax.set_yticks([0.5, 0.7, 0.9])
    ax.tick_params(axis="y", labelsize=7.5)
    ax.set_title("(d) Frank (2010)", fontweight="bold", fontsize=8.4, pad=5)
    ax.set_ylabel("2AFC accuracy", fontsize=8.0, labelpad=2)
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.text(2.45, 0.54, f"$r = {f2_r:.2f}$", fontsize=7.8, fontweight="bold", color=C_ORANGE)

    h_handles = [
        plt.Line2D([0], [0], marker="o", color=C_BLUE, markerfacecolor=C_BLUE, ms=4.6, lw=1.1,
                   label="Human (open = figure-read)"),
        plt.Line2D([0], [0], marker="s", color=C_ORANGE, markerfacecolor=C_ORANGE, ms=4.4, lw=1.1,
                   label="Full TRELLIS"),
        plt.Line2D([0], [0], marker="^", color=C_GRAY, markerfacecolor=C_GRAY, ms=4.2, ls=":", lw=1.0,
                   label="No categories (all)"),
    ]
    fig.legend(handles=h_handles, loc="upper center", bbox_to_anchor=(0.51, 1.02),
               ncol=3, frameon=False, fontsize=7.8, columnspacing=1.2, handletextpad=0.5)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.80, bottom=0.23)
    fig.savefig(os.path.join(OUT, "fig2_psych_profiles.pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def make_fig3():
    """Fig 3: (a) Human parsing-vs-scoring & chunk ablations +
       (b)-(c) TRELLIS-v1-style online grammar learning curves (Parse F1 & Generation accuracy)
       across Blind 12 (with Prior 18 G2 reference in panel b, mean +/- 95% t CI)."""
    rd = lambda rel: open(os.path.join(ROOT, rel), encoding="utf-8").read()
    pd = json.loads(rd("experiments/v3/results/snml_v2/psych_dissociation.json"))
    gc = json.loads(rd("experiments/v3/results/snml_v2/v19_grammar_curves.json"))
    pb = json.loads(rd("experiments/v3/results/snml_v2/parse_baselines.json"))
    v16 = json.loads(rd("experiments/v3/results/snml_v2/v16_tests.json"))

    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.42),
                            gridspec_kw={"width_ratios": [1.18, 1.12, 1.12], "wspace": 0.34})

    # Panel (a): Human ablations
    a_full = pd["arms"]["full"]
    a_score_nc = pd["arms"]["score_no_cat"]
    a_nospan = pd["arms"]["no_span_readout"]
    a_strict_nc = pd["arms"]["strict_no_cat"]
    arms_4 = [
        (a_full, C_BLUE, 0.90, "Full"),
        (a_score_nc, C_PURPLE, 0.84, "Score off"),
        (a_nospan, C_TEAL, 0.82, "Chunks off"),
        (a_strict_nc, C_ORANGE, 0.88, "All cat. off"),
    ]

    ax = axs[0]
    def _a_vals(arm):
        tn = arm["tn07"]["passed"] / 15.0
        sz = 1.0 - max(0.0, arm["tn07"]["size_d5_diff"]) / 20.0
        f2 = arm["frank10"]["E2_r"]
        hl = arm["ks96"]["H_minus_L"] / 15.0
        return [tn, sz, f2, hl]

    a_labels = ["T&N\n(/15)", "Size\nnull", "Exp.\n(r)", "Chunk\nstr."]
    xi1 = np.arange(4)
    w = 0.195
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    ax.axhline(0.0, color="0.55", lw=0.7)
    for off, (arm, col, alp, lbl) in zip(offsets, arms_4):
        ax.bar(xi1 + off, _a_vals(arm), width=w, color=col, alpha=alp, zorder=3)
    ax.plot([3 - 2.0 * w, 3 + 2.0 * w], [14.4 / 15.0, 14.4 / 15.0],
            color="#222222", lw=1.0, ls="--", zorder=4)
    sz_diff = a_strict_nc["tn07"]["size_d5_diff"]
    ax.annotate(f"+{sz_diff:.1f}", xy=(1 + 1.5 * w, _a_vals(a_strict_nc)[1] + 0.03),
                xytext=(1 + 1.5 * w, 0.42), ha="center", va="bottom",
                fontsize=7.3, color=C_ORANGE, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor=C_ORANGE, lw=0.7, alpha=0.95),
                arrowprops=dict(arrowstyle="->", lw=0.8, color=C_ORANGE))
    ax.set_xticks(xi1)
    ax.set_xticklabels(a_labels, fontsize=7.4)
    ax.set_ylim(0.0, 1.12)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.tick_params(axis="y", labelsize=7.4)
    ax.set_ylabel("Normalized score", fontsize=7.9, labelpad=2)
    ax.set_title("(a) Human Ablations", fontweight="bold", fontsize=8.3, pad=5)
    ax.grid(axis="y", ls=":", alpha=0.45)

    # Panels (b) & (c): TRELLIS-v1-style Grammar Learning Curves
    cps = gc["checkpoints"]
    xs = np.array(cps, dtype=float)

    def _get_curve(g, split, metric):
        ms = np.array([gc["summary"][g][split][str(c)][metric]["mean"] for c in cps])
        cis = np.array([gc["summary"][g][split][str(c)][metric]["ci95"] for c in cps])
        return ms, cis

    # Panel (b): Held-out Parse F1 learning curves (G1 Blind, G2 Blind, G2 Prior)
    ax = axs[1]
    g1_f1, g1_f1_ci = _get_curve("G1", "fresh12", "parse_f1")
    g2_f1, g2_f1_ci = _get_curve("G2", "fresh12", "parse_f1")
    g2_p_f1, _ = _get_curve("G2", "prior18", "parse_f1")
    ax.fill_between(xs, np.clip(g1_f1 - g1_f1_ci, 0, 1), np.clip(g1_f1 + g1_f1_ci, 0, 1),
                    color=C_BLUE, alpha=0.15, zorder=1)
    ax.fill_between(xs, np.clip(g2_f1 - g2_f1_ci, 0, 1), np.clip(g2_f1 + g2_f1_ci, 0, 1),
                    color=C_RED, alpha=0.14, zorder=1)
    ax.plot(xs, g1_f1, "o-", ms=3.7, lw=1.35, color=C_BLUE, zorder=4)
    ax.plot(xs, g2_f1, "s-", ms=3.6, lw=1.35, color=C_RED, zorder=4)
    ax.plot(xs, g2_p_f1, "s:", ms=3.2, lw=1.05, mfc="white", mec=C_ORANGE, color=C_ORANGE, zorder=3)
    # Reference lines: True word categories (diagnostic) & G2 Backward TP
    t_g1 = v16["grammars"]["G1"]["fresh12"]["true_cat"]["mean"]
    t_g2 = v16["grammars"]["G2"]["fresh12"]["true_cat"]["mean"]
    btp_g2 = pb["baselines"]["G2"]["fresh12"]["summary"]["btp"][0]
    ax.axhline(t_g1, color=C_BLUE, lw=0.85, ls=":", alpha=0.85, zorder=2)
    ax.axhline(t_g2, color=C_RED, lw=0.85, ls=":", alpha=0.85, zorder=2)
    ax.axhline(btp_g2, color="0.45", lw=0.8, ls="--", alpha=0.8, zorder=2)
    ax.text(985, t_g1 + 0.02, "G1 true", ha="right", va="bottom", fontsize=6.9, color=C_BLUE)
    ax.text(985, t_g2 + 0.015, "G2 true", ha="right", va="bottom", fontsize=6.9, color=C_RED)
    ax.text(30, btp_g2 + 0.025, "G2 BTP", ha="left", va="bottom", fontsize=6.9, color="0.35")
    ax.text(985, 0.595, "G2 Prior", ha="right", va="top", fontsize=6.9, color=C_ORANGE, fontweight="bold")
    ax.set_xlim(0, 1030)
    ax.set_xticks([0, 250, 500, 750, 1000])
    ax.set_xticklabels(["0", "250", "500", "750", "1k"], fontsize=7.4)
    ax.set_ylim(0.0, 1.05)
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.set_yticklabels(["0.0", ".25", ".50", ".75", "1.0"], fontsize=7.4)
    ax.set_xlabel("# training sentences", fontsize=7.8, labelpad=2)
    ax.set_ylabel("Held-out Parse F1", fontsize=7.9, labelpad=2)
    ax.set_title("(b) Parsing Curves", fontweight="bold", fontsize=8.3, pad=5)
    ax.grid(True, ls=":", alpha=0.45)

    # Panel (c): Generation learning curves (Blind 12)
    ax = axs[2]
    g1_syn, g1_syn_ci = _get_curve("G1", "fresh12", "syn")
    g1_sem, g1_sem_ci = _get_curve("G1", "fresh12", "sem_given_syn")
    g2_syn, g2_syn_ci = _get_curve("G2", "fresh12", "syn")
    g2_sem, g2_sem_ci = _get_curve("G2", "fresh12", "sem_given_syn")
    for m_, ci_, col_, ls_, mk_, mfc_ in [
        (g1_syn, g1_syn_ci, C_BLUE, "-", "o", C_BLUE),
        (g1_sem, g1_sem_ci, C_BLUE, "--", "o", "white"),
        (g2_syn, g2_syn_ci, C_RED, "-", "s", C_RED),
        (g2_sem, g2_sem_ci, C_RED, "--", "s", "white"),
    ]:
        ax.fill_between(xs, np.clip(m_ - ci_, 0, 1), np.clip(m_ + ci_, 0, 1),
                        color=col_, alpha=0.11, zorder=1)
        ax.plot(xs, m_, marker=mk_, ls=ls_, ms=3.5, lw=1.25, color=col_,
                mfc=mfc_, mec=col_, mew=0.95, zorder=4)
    ax.set_xlim(0, 1030)
    ax.set_xticks([0, 250, 500, 750, 1000])
    ax.set_xticklabels(["0", "250", "500", "750", "1k"], fontsize=7.4)
    ax.set_ylim(0.0, 1.05)
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.set_yticklabels(["0.0", ".25", ".50", ".75", "1.0"], fontsize=7.4)
    ax.set_xlabel("# training sentences", fontsize=7.8, labelpad=2)
    ax.set_ylabel("Generation accuracy", fontsize=7.9, labelpad=2)
    ax.set_title("(c) Generation Curves (Blind)", fontweight="bold", fontsize=8.3, pad=5)
    ax.grid(True, ls=":", alpha=0.45)

    # Clean non-overlapping top legends outside plots
    ab_handles = [mpatches.Patch(facecolor=col, alpha=alp, label=lbl) for _, col, alp, lbl in arms_4]
    fig.legend(handles=ab_handles, loc="upper left", bbox_to_anchor=(0.04, 1.03),
               ncol=2, frameon=False, fontsize=7.2, columnspacing=0.85, handletextpad=0.35, labelspacing=0.25)

    bc_handles = [
        plt.Line2D([0], [0], color=C_BLUE, marker="o", ms=3.8, lw=1.3, label="G1 Blind (Parse / Syn)"),
        plt.Line2D([0], [0], color=C_RED, marker="s", ms=3.7, lw=1.3, label="G2 Blind (Parse / Syn)"),
        plt.Line2D([0], [0], color=C_BLUE, marker="o", mfc="white", ms=3.8, ls="--", lw=1.2, label="G1 Sem|Syn"),
        plt.Line2D([0], [0], color=C_RED, marker="s", mfc="white", ms=3.7, ls="--", lw=1.2, label="G2 Sem|Syn"),
    ]
    fig.legend(handles=bc_handles, loc="upper right", bbox_to_anchor=(1.00, 1.03),
               ncol=2, frameon=False, fontsize=7.2, columnspacing=0.85, handletextpad=0.35, labelspacing=0.25)

    fig.subplots_adjust(left=0.07, right=0.99, top=0.76, bottom=0.21)
    fig.savefig(os.path.join(OUT, "fig3_parsing_production.pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated all 3 vector PDF figures in", OUT)

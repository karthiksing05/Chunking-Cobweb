"""Generate publication-grade vector PDF figures for the CogSci 2027 paper
directly from verified, strictly incremental Pure Two-Tree SNML TRELLIS v2 outputs.

All figures are sized 1:1 to CogSci column/text widths (3.375 in / 7.00 in)
with rendered font sizes >= 7.5-9.5 pt throughout for crisp legibility.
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
    "axes.titlesize": 8.8,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.6,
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
    Sized 1:1 at 3.375 in width so every label renders at 8.0-9.5 pt."""
    fig, ax = plt.subplots(figsize=(3.375, 3.22))
    ax.set_xlim(0.0, 3.375)
    ax.set_ylim(0.0, 3.22)
    ax.axis("off")

    def draw_card(y0, h, num, title, subtitle, accent_dark, accent_bg):
        ax.add_patch(mpatches.FancyBboxPatch(
            (0.04, y0), 3.295, h,
            boxstyle="round,pad=0.0,rounding_size=0.06",
            facecolor="white", edgecolor="#3a3a3a", linewidth=0.9, zorder=1
        ))
        # Left colored stripe
        ax.add_patch(mpatches.FancyBboxPatch(
            (0.04, y0), 0.28, h,
            boxstyle="round,pad=0.0,rounding_size=0.06",
            facecolor=accent_dark, edgecolor=accent_dark, linewidth=0.5, zorder=2
        ))
        ax.text(0.18, y0 + h / 2, str(num), ha="center", va="center",
                fontsize=9.2, fontweight="bold", color="white", family="sans-serif", zorder=3)
        ax.text(0.40, y0 + h - 0.14, title, ha="left", va="center",
                fontsize=8.5, fontweight="bold", color=accent_dark, zorder=3)
        ax.text(0.40, y0 + h - 0.30, subtitle, ha="left", va="center",
                fontsize=7.5, color="#444444", zorder=3)

    def draw_pill(x, y, text, w, h=0.20, fill=P_TOK_FILL, ec=P_TOK_DARK, fs=7.7, bold=False):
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
            arrowprops=dict(arrowstyle="-|>,head_width=0.20,head_length=0.20",
                            lw=1.05, color="#333333"),
            zorder=6,
        )

    h = 0.68
    gap = 0.145
    ys = [3.22 - 0.03 - h - i * (h + gap) for i in range(4)]

    # Step 1: Categorize units (T_ctx)
    y1 = ys[0]
    draw_card(y1, h, 1, "Categorize units ($T_{\\mathrm{ctx}}$)",
              "Group words & chunks by outer context", P_CTX_DARK, P_CTX_FILL)
    draw_pill(0.71, y1 + 0.16, "the, a", 0.50, fill=P_CTX_FILL, ec=P_CTX_DARK, fs=7.5)
    draw_pill(1.41, y1 + 0.16, "boy, girl", 0.66, fill=P_CTX_FILL, ec=P_CTX_DARK, fs=7.5)
    draw_pill(2.22, y1 + 0.16, "eats, bakes", 0.74, fill=P_CTX_FILL, ec=P_CTX_DARK, fs=7.5)
    draw_pill(2.96, y1 + 0.16, "cake", 0.50, fill=P_CTX_FILL, ec=P_CTX_DARK, fs=7.5)

    down_arrow(y1 - 0.01, ys[1] + h + 0.01)

    # Step 2: Compose chunks via closure
    y2 = ys[1]
    draw_card(y2, h, 2, "Compose chunks (closure)",
              "Merge rising-closure pairs bottom-up", P_CNT_DARK, P_CNT_FILL)
    draw_pill(0.95, y2 + 0.16, "[the boy]", 0.92, fill=P_CNT_FILL, ec=P_CNT_DARK, fs=7.7, bold=True)
    draw_pill(2.38, y2 + 0.16, "[eats [a cake]]", 1.38, fill=P_CNT_FILL, ec=P_CNT_DARK, fs=7.7, bold=True)

    down_arrow(y2 - 0.01, ys[2] + h + 0.01)

    # Step 3: Store spans & partners (T_cnt) + feedback to T_ctx
    y3 = ys[2]
    draw_card(y3, h, 3, "Store spans & partners ($T_{\\mathrm{cnt}}$)",
              "Log spans/trees; feed chunks back to $T_{\\mathrm{ctx}}$", P_GOLD_DARK, P_GOLD_FILL)
    draw_pill(1.15, y3 + 0.16, "spans & trees", 1.16, fill=P_GOLD_FILL, ec=P_GOLD_DARK, fs=7.6)
    draw_pill(2.54, y3 + 0.16, "eat \u2192 food ($T_{\\mathrm{cnt}}$)", 1.38, fill=P_GOLD_FILL, ec=P_GOLD_DARK, fs=7.6)

    down_arrow(y3 - 0.01, ys[3] + h + 0.01)

    # Step 4: Score & generate
    y4 = ys[3]
    draw_card(y4, h, 4, "Score & generate",
              "Unweighted readout & tree re-expansion", P_TOK_DARK, P_TOK_FILL)
    toks = [("the", 0.42, False), ("girl", 0.46, True), ("eats", 0.50, False),
            ("a", 0.30, False), ("pear", 0.52, True)]
    tx = 0.67
    for wt, tw, is_new in toks:
        draw_pill(tx + tw / 2, y4 + 0.16, wt, tw,
                  fill=(P_GOLD_FILL if is_new else P_TOK_FILL),
                  ec=(P_GOLD_DARK if is_new else P_TOK_DARK),
                  fs=7.7, bold=is_new)
        tx += tw + 0.08

    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    fig.savefig(os.path.join(OUT, "fig1_architecture.pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def make_fig2():
    """Fig 2: Four-panel human vs. zero-weight TRELLIS profiles (7.00 in width, 1:1 scale)."""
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
    """Fig 3: Parsing-vs-scoring ablation (panels a-b) + Held-out Parsing F1 (panel c).
    Sized 1:1 at 7.00 in width; all labels >= 7.4 pt; NO in-plot legend in panel (c)."""
    rd = lambda rel: open(os.path.join(ROOT, rel), encoding="utf-8").read()
    pd = json.loads(rd("experiments/v3/results/snml_v2/psych_dissociation.json"))
    hg = json.loads(rd("experiments/v3/results/snml_v2/heldout_g1g2.json"))
    pb = json.loads(rd("experiments/v3/results/snml_v2/parse_baselines.json"))
    v16 = json.loads(rd("experiments/v3/results/snml_v2/v16_tests.json"))

    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.38),
                            gridspec_kw={"width_ratios": [1.22, 1.02, 1.24], "wspace": 0.34})

    a_full = pd["arms"]["full"]
    a_score_nc = pd["arms"]["score_no_cat"]
    a_nospan = pd["arms"]["no_span_readout"]
    a_strict_nc = pd["arms"]["strict_no_cat"]
    arms_4 = [
        (a_full, C_BLUE, 0.90, "Full"),
        (a_score_nc, C_PURPLE, 0.84, "No cat. (score)"),
        (a_nospan, C_TEAL, 0.82, "Chunks off"),
        (a_strict_nc, C_ORANGE, 0.88, "No cat. (all)"),
    ]

    # Panel (a): Parsing-category & chunk signatures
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
                fontsize=7.4, color=C_ORANGE, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=C_ORANGE, lw=0.7, alpha=0.95),
                arrowprops=dict(arrowstyle="->", lw=0.8, color=C_ORANGE))
    ax.set_xticks(xi1)
    ax.set_xticklabels(a_labels, fontsize=7.5)
    ax.set_ylim(0.0, 1.12)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.tick_params(axis="y", labelsize=7.5)
    ax.set_ylabel("Normalized score", fontsize=8.0, labelpad=2)
    ax.set_title("(a) Concepts & Chunks", fontweight="bold", fontsize=8.4, pad=5)
    ax.grid(axis="y", ls=":", alpha=0.45)

    # Panel (b): Transitions vs. Fragments
    ax = axs[1]
    def _b_vals(arm):
        r12 = 0.5 * (arm["rna13_reg"]["E1"]["R"] + arm["rna13_reg"]["E2"]["R"])
        s_rt = 0.5 * (arm["s01"]["RT1"] + arm["s01"]["RT2"]) / 24.0
        s_fr = arm["s01"]["Frag"] / 24.0
        return [1.0 - r12, s_rt, s_fr]

    b_labels = ["Overlap\n(1\u2212R)", "Saffran\nrules", "Saffran\nfrag."]
    b_human = [1.0 - 0.5 * (0.07 + 0.09), 0.5 * (16.1 + 17.0) / 24.0, 14.4 / 24.0]
    xi2 = np.arange(3)
    ax.axhline(0.0, color="0.55", lw=0.7)
    for off, (arm, col, alp, lbl) in zip(offsets, arms_4):
        ax.bar(xi2 + off, _b_vals(arm), width=w, color=col, alpha=alp, zorder=3)
    for i_h, hv in enumerate(b_human):
        ax.plot([i_h - 2.0 * w, i_h + 2.0 * w], [hv, hv],
                color="#222222", lw=1.0, ls="--", zorder=4)
    ax.annotate("fails", xy=(2 + 1.5 * w, _b_vals(a_strict_nc)[2] + 0.03),
                xytext=(2 + 1.2 * w, 0.78), ha="center", va="bottom",
                fontsize=7.4, color=C_ORANGE, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=C_ORANGE, lw=0.7, alpha=0.95),
                arrowprops=dict(arrowstyle="->", lw=0.8, color=C_ORANGE))
    ax.set_xticks(xi2)
    ax.set_xticklabels(b_labels, fontsize=7.5)
    ax.set_ylim(0.0, 1.12)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.tick_params(axis="y", labelsize=7.5)
    ax.set_title("(b) Transitions & Frag.", fontweight="bold", fontsize=8.4, pad=5)
    ax.grid(axis="y", ls=":", alpha=0.45)

    # Panel (c): Held-out parsing F1 (legend placed cleanly ABOVE panel, NOT inside plot)
    ax = axs[2]
    labels = ["G1\nBlind", "G1\nPrior", "G2\nBlind", "G2\nPrior"]
    keys = [("G1", "fresh12"), ("G1", "prior18"), ("G2", "fresh12"), ("G2", "prior18")]
    true_m = [v16["grammars"][g][sp]["true_cat"]["mean"] for g, sp in keys]
    true_ci = [v16["grammars"][g][sp]["true_cat"]["ci95"] for g, sp in keys]
    full_m = [hg[g][sp]["summary"]["parse_f1"][0] for g, sp in keys]
    full_ci = [hg[g][sp]["summary"]["parse_f1"][1] for g, sp in keys]
    wrong_m = [v16["grammars"][g][sp]["wrong_cat"]["mean"] for g, sp in keys]
    wrong_ci = [v16["grammars"][g][sp]["wrong_cat"]["ci95"] for g, sp in keys]
    btp_m = [pb["baselines"][g][sp]["summary"]["btp"][0] for g, sp in keys]
    rb_m = [hg[g][sp]["summary"]["rb_f1"][0] for g, sp in keys]

    xi3 = np.arange(len(labels))
    w3 = 0.165
    ax.bar(xi3 - 2.0 * w3, true_m, width=w3, yerr=true_ci, color=C_TEAL, alpha=0.82, hatch="///",
           edgecolor="#0a5c53", lw=0.45, capsize=1.5, error_kw=dict(lw=0.65, capthick=0.65), zorder=3)
    ax.bar(xi3 - 1.0 * w3, full_m, width=w3, yerr=full_ci, color=C_BLUE, alpha=0.90, capsize=1.5,
           error_kw=dict(lw=0.65, capthick=0.65), zorder=3)
    for idx_k, (g, sp) in enumerate(keys):
        vals = sorted(r["parse_f1"] for r in hg[g][sp]["rows"])
        jits = np.linspace(-0.055, 0.055, len(vals))
        ax.scatter(np.full(len(vals), xi3[idx_k] - 1.0 * w3) + jits, vals,
                   s=4.5, color="#111111", alpha=0.65, zorder=5, linewidths=0)
    ax.bar(xi3 + 0.0 * w3, wrong_m, width=w3, yerr=wrong_ci, color=C_ORANGE, alpha=0.88, capsize=1.5,
           error_kw=dict(lw=0.65, capthick=0.65), zorder=3)
    ax.bar(xi3 + 1.0 * w3, btp_m, width=w3, color=C_RED, alpha=0.75, zorder=3)
    ax.bar(xi3 + 2.0 * w3, rb_m, width=w3, color="#b8bec4", zorder=3)
    ax.axvline(1.5, color="0.72", ls="--", lw=0.8)
    ax.set_xticks(xi3)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(0.0, 1.05)
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.set_yticklabels(["0.0", ".25", ".50", ".75", "1.0"], fontsize=7.5)
    ax.set_ylabel("Parse F1", fontsize=8.0, labelpad=2)
    ax.set_title("(c) Grammar Parsing", fontweight="bold", fontsize=8.4, pad=5)
    ax.grid(axis="y", ls=":", alpha=0.45)

    # Top legends cleanly outside plot areas (2 rows each, >= 7.3 pt)
    ab_handles = [mpatches.Patch(facecolor=col, alpha=alp, label=lbl) for _, col, alp, lbl in arms_4]
    ab_handles.append(plt.Line2D([0], [0], color="#222222", lw=1.0, ls="--", label="Human"))
    fig.legend(handles=ab_handles, loc="upper left", bbox_to_anchor=(0.04, 1.03),
               ncol=3, frameon=False, fontsize=7.3, columnspacing=0.9, handletextpad=0.4, labelspacing=0.3)

    c_handles = [
        mpatches.Patch(facecolor=C_TEAL, alpha=0.82, hatch="///", edgecolor="#0a5c53", lw=0.45, label="True cat."),
        mpatches.Patch(facecolor=C_BLUE, alpha=0.90, label="Full"),
        mpatches.Patch(facecolor=C_ORANGE, alpha=0.88, label="Shuffled"),
        mpatches.Patch(facecolor=C_RED, alpha=0.75, label="Back. TP"),
        mpatches.Patch(facecolor="#b8bec4", label="Right-br."),
    ]
    fig.legend(handles=c_handles, loc="upper right", bbox_to_anchor=(1.00, 1.03),
               ncol=3, frameon=False, fontsize=7.3, columnspacing=0.75, handletextpad=0.4, labelspacing=0.3)

    fig.subplots_adjust(left=0.07, right=0.99, top=0.77, bottom=0.20)
    fig.savefig(os.path.join(OUT, "fig3_parsing_production.pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated all 3 vector PDF figures in", OUT)

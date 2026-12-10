"""Generate publication-grade vector PDF figures for the CogSci 2027 paper
directly from verified, strictly incremental Pure Two-Tree SNML TRELLIS v2 outputs.

Produces:
  - figures/fig1_architecture.pdf       (Paper-1-style pure SNML two-tree cycle diagram)
  - figures/fig2_psych_profiles.pdf     (4-panel human vs. pure SNML TRELLIS v2 profiles)
  - figures/fig3_parsing_production.pdf (3-panel G1/G2 parsing, P3 T_cnt ablation, & Frank 2010)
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
    "font.size": 8.0,
    "axes.titlesize": 8.2,
    "axes.labelsize": 7.6,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Signature Paper-1 palette
P_CNT_DARK = "#245d9b"
P_CNT_FILL = "#9bc0ea"
P_CTX_DARK = "#24734d"
P_CTX_FILL = "#a7d7be"
P_TOK_DARK = "#9b3d33"
P_TOK_FILL = "#f2b8b1"
P_PUR_DARK = "#6b4299"
P_PUR_FILL = "#cbb2e8"
P_GOLD_DARK = "#b5651d"
P_GOLD_FILL = "#f9dfb6"

C_BLUE   = "#1f5aa6"
C_TEAL   = "#0e8a7d"
C_ORANGE = "#d96b1f"
C_PURPLE = "#6f42c1"
C_RED    = "#c0392b"
C_GRAY   = "#6c757d"


def make_fig1():
    """Fig 1: Unified Strictly Incremental Two-Tree SNML TRELLIS Cycle."""
    fig, ax = plt.subplots(figsize=(7.2, 2.08))
    ax.set_xlim(0, 16.0)
    ax.set_ylim(0, 5.05)
    ax.axis("off")

    def draw_panel(x0, w, num, title):
        ax.add_patch(mpatches.FancyBboxPatch(
            (x0, 0.12), w, 4.82, boxstyle="round,pad=0.02,rounding_size=0.14",
            facecolor="white", edgecolor="#333333", linewidth=0.95, zorder=1
        ))
        ax.add_patch(mpatches.FancyBboxPatch(
            (x0 + 0.06, 4.30), w - 0.12, 0.56, boxstyle="round,pad=0.02,rounding_size=0.09",
            facecolor="#161616", edgecolor="#161616", linewidth=0.5, zorder=2
        ))
        cx, cy = x0 + 0.36, 4.58
        ax.add_patch(mpatches.Circle((cx, cy), 0.19, facecolor="white", edgecolor="none", zorder=3))
        ax.text(cx, cy - 0.01, str(num), ha="center", va="center",
                fontsize=7.3, fontweight="bold", color="#161616", family="sans-serif", zorder=4)
        ax.text(x0 + 0.64, cy, title, ha="left", va="center",
                fontsize=6.5, fontweight="bold", color="white", family="serif", zorder=4)

    def draw_tok(x, y, text, w=0.66, h=0.38, fs=5.2, fill=P_TOK_FILL, ec=P_TOK_DARK):
        ax.add_patch(mpatches.FancyBboxPatch(
            (x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.01,rounding_size=0.06",
            facecolor=fill, edgecolor=ec, linewidth=0.85, zorder=5
        ))
        ax.text(x, y, text, ha="center", va="center", fontsize=fs, color="#1a1a1a", family="serif", zorder=6)

    def draw_node(x, y, label="", r=0.22, fill=P_CNT_FILL, ec=P_CNT_DARK, fs=5.5, tc="#111111"):
        ax.add_patch(mpatches.Circle((x, y), r, facecolor=fill, edgecolor=ec, linewidth=1.05, zorder=5))
        if label:
            ax.text(x, y, label, ha="center", va="center", fontsize=fs, fontweight="bold",
                    color=tc, family="serif", zorder=6)

    def draw_mini_tree(cx, top_y, dx, dy, accent_dark, accent_fill, hl_nodes=(), r=0.115):
        pts = {
            "r": (cx, top_y),
            "l": (cx - dx, top_y - dy),
            "m": (cx + dx, top_y - dy),
            "ll": (cx - 1.55 * dx, top_y - 2 * dy),
            "lr": (cx - 0.45 * dx, top_y - 2 * dy),
            "ml": (cx + 0.45 * dx, top_y - 2 * dy),
            "mr": (cx + 1.55 * dx, top_y - 2 * dy),
        }
        for u, v in [("r", "l"), ("r", "m"), ("l", "ll"), ("l", "lr"), ("m", "ml"), ("m", "mr")]:
            ax.plot([pts[u][0], pts[v][0]], [pts[u][1], pts[v][1]], color="#444444", lw=0.85, zorder=3)
        for k, (px, py) in pts.items():
            if k == "r":
                fc, ec = "#d0d4d9", "#444444"
            elif k in hl_nodes:
                fc, ec = accent_fill, accent_dark
            else:
                fc, ec = "white", "#444444"
            ax.add_patch(mpatches.Circle((px, py), r, facecolor=fc, edgecolor=ec, lw=0.95, zorder=5))
        return pts

    pw = 3.74
    gap = 0.28
    xs = [0.10 + i * (pw + gap) for i in range(4)]

    for i in range(3):
        ax.annotate("", xy=(xs[i + 1] - 0.03, 2.50), xytext=(xs[i] + pw + 0.03, 2.50),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.22", lw=1.15, color="#333333"), zorder=6)

    # Panel 1: Step 1 — Shared-context categorization
    x0 = xs[0]
    draw_panel(x0, pw, 1, "Categorize units")
    cx1 = x0 + pw / 2
    ax.text(cx1, 3.98, "Context taxonomy ($T_{\\mathrm{ctx}}$)", ha="center", va="center",
            fontsize=5.4, fontweight="bold", color=P_CTX_DARK)
    pts1 = draw_mini_tree(cx1, 3.58, dx=0.75, dy=0.58, accent_dark=P_CTX_DARK,
                          accent_fill=P_CTX_FILL, hl_nodes=("ll", "lr", "ml", "mr"))
    for k, lbl in [("ll", r"$C_{\mathrm{det}}$"), ("lr", r"$C_{\mathrm{anim}}$"),
                   ("ml", r"$C_{\mathrm{eat}}$"), ("mr", r"$C_{\mathrm{food}}$")]:
        px, py = pts1[k]
        ax.text(px, py - 0.22, lbl, ha="center", va="top", fontsize=5.1,
                color=P_CTX_DARK, fontweight="bold", family="serif", zorder=6)
    xs1 = [x0 + 0.44, x0 + 1.06, x0 + 1.78, x0 + 2.48, x0 + 3.16]
    ws1 = [("the", 0.52), ("boy", 0.52), ("eats", 0.60), ("a", 0.40), ("cake", 0.62)]
    tok_pos1 = {}
    for xi, (w_txt, tw) in zip(xs1, ws1):
        draw_tok(xi, 0.80, w_txt, w=tw, h=0.38, fs=5.2)
        tok_pos1[w_txt] = (xi, 1.00)
    for w_txt, leaf in [("the", "ll"), ("boy", "lr"), ("eats", "ml"), ("cake", "mr")]:
        ax.annotate("", xy=(pts1[leaf][0], pts1[leaf][1] - 0.44), xytext=tok_pos1[w_txt],
                    arrowprops=dict(arrowstyle="-|>,head_width=0.10,head_length=0.14",
                                    lw=0.72, ls=":", color=P_CTX_DARK, alpha=0.85), zorder=4)
    ax.text(cx1, 0.34, "shared outer-context profiles → NIG cut",
            ha="center", va="center", fontsize=4.55, color="#444444", style="italic")

    # Panel 2: Step 2 — Zero-weight bit-level closure parsing
    x0 = xs[1]
    draw_panel(x0, pw, 2, "Compose chunks")
    cx2 = x0 + pw / 2
    ax.text(cx2, 3.98, "Bit-level closure from $T_{\\mathrm{ctx}}$", ha="center", va="center",
            fontsize=5.3, fontweight="bold", color=P_CNT_DARK)
    xs2 = [x0 + 0.44, x0 + 1.06, x0 + 1.78, x0 + 2.48, x0 + 3.16]
    ws2 = [("the", 0.52), ("boy", 0.52), ("eats", 0.60), ("a", 0.40), ("cake", 0.62)]
    for xi, (wt, tw) in zip(xs2, ws2):
        draw_tok(xi, 0.80, wt, w=tw, h=0.38, fs=5.2)
    np1_x, np1_y = (xs2[0] + xs2[1]) / 2, 1.92
    np2_x, np2_y = (xs2[3] + xs2[4]) / 2, 1.92
    for a, b, nx, ny in [(xs2[0], xs2[1], np1_x, np1_y), (xs2[3], xs2[4], np2_x, np2_y)]:
        ax.plot([a, nx], [0.99, ny - 0.23], color="#333333", lw=0.95, zorder=3)
        ax.plot([b, nx], [0.99, ny - 0.23], color="#333333", lw=0.95, zorder=3)
        draw_node(nx, ny, "C", r=0.23, fill=P_CNT_FILL, ec=P_CNT_DARK, fs=5.8)
    vp_x, vp_y = (xs2[2] + np2_x) / 2, 2.95
    ax.plot([xs2[2], vp_x], [0.99, vp_y - 0.22], color=P_PUR_DARK, lw=0.9, ls=":", zorder=3)
    ax.plot([np2_x, vp_x], [np2_y + 0.23, vp_y - 0.22], color=P_PUR_DARK, lw=0.9, ls=":", zorder=3)
    draw_node(vp_x, vp_y, "?", r=0.22, fill=P_PUR_FILL, ec=P_PUR_DARK, fs=6.2, tc=P_PUR_DARK)
    ax.text(np1_x + 0.34, 2.94, r"$H(R_1|C)+P(\mathrm{\$}|C)\log_2|C|$", ha="center", va="center",
            fontsize=4.25, color=P_CNT_DARK, fontweight="bold")
    ax.text(cx2, 0.34, "zero-weight closure gating (phrases & words)",
            ha="center", va="center", fontsize=4.45, color="#444444", style="italic")

    # Panel 3: Step 3 — Uniform re-categorization
    x0 = xs[2]
    draw_panel(x0, pw, 3, "Re-categorize chunks")
    cx3 = x0 + pw / 2
    ax.text(cx3, 3.98, "Chunks & words share $T_{\\mathrm{ctx}}$", ha="center", va="center",
            fontsize=5.4, fontweight="bold", color=P_CTX_DARK)
    draw_mini_tree(x0 + 1.02, 3.55, dx=0.42, dy=0.52, accent_dark=P_CNT_DARK,
                   accent_fill=P_CNT_FILL, hl_nodes=("l", "lr"), r=0.105)
    draw_mini_tree(x0 + 2.72, 3.55, dx=0.42, dy=0.52, accent_dark=P_CTX_DARK,
                   accent_fill=P_CTX_FILL, hl_nodes=("m", "ml"), r=0.105)
    ax.text(x0 + 1.02, 2.28, "Content ($T_{\\mathrm{cnt}}$)", ha="center", va="center", fontsize=4.9, fontweight="bold", color=P_CNT_DARK)
    ax.text(x0 + 2.72, 2.28, "Context ($T_{\\mathrm{ctx}}$)", ha="center", va="center", fontsize=4.9, fontweight="bold", color=P_CTX_DARK)
    ax.annotate("", xy=(x0 + 2.55, 1.85), xytext=(x0 + 1.18, 1.85),
                arrowprops=dict(arrowstyle="<->,head_width=0.12,head_length=0.15", lw=1.0, color=P_GOLD_DARK,
                                connectionstyle="arc3,rad=0.22"), zorder=5)
    ax.text(cx3, 1.48, r"outer context ($T_{\mathrm{ctx}}$) $\leftrightarrow$ content partners ($T_{\mathrm{cnt}}$)", ha="center", va="center",
            fontsize=4.2, fontweight="bold", color=P_GOLD_DARK)
    ax.add_patch(mpatches.FancyBboxPatch(
        (x0 + 0.20, 0.64), pw - 0.40, 0.56, boxstyle="round,pad=0.02,rounding_size=0.07",
        facecolor="#fbf8f1", edgecolor=P_GOLD_DARK, linewidth=0.75, zorder=4
    ))
    ax.text(cx3, 0.92, "[the boy], [NP with PP], [NP that VP] → NP\n" + r"$T_{\mathrm{cnt}}$: [bake/eat/ripe→food], [go/visits→place]",
            ha="center", va="center", fontsize=3.9, color="#333333", linespacing=1.24, zorder=5)
    ax.text(cx3, 0.34, "online per utterance + aux. span/tree stores",
            ha="center", va="center", fontsize=4.35, color="#444444", style="italic")

    # Panel 4: Step 4 — Unified readout & top-down generation
    x0 = xs[3]
    draw_panel(x0, pw, 4, "Score & generate")
    cx4 = x0 + pw / 2
    ax.text(cx4, 3.98, "Two-tree readout & production", ha="center", va="center",
            fontsize=5.2, fontweight="bold", color=P_CNT_DARK)
    g_xs = [x0 + 0.44, x0 + 1.06, x0 + 1.78, x0 + 2.48, x0 + 3.16]
    g_ws = [("the", 0.52), ("girl", 0.52), ("eats", 0.60), ("a", 0.40), ("pear", 0.62)]
    for xi, (wt, tw) in zip(g_xs, g_ws):
        is_new = wt in ("girl", "pear")
        draw_tok(xi, 0.80, wt, w=tw, h=0.38, fs=5.2,
                 fill=(P_GOLD_FILL if is_new else P_TOK_FILL),
                 ec=(P_GOLD_DARK if is_new else P_TOK_DARK))
    n1_x, n1_y = (g_xs[0] + g_xs[1]) / 2, 1.72
    n2_x, n2_y = (g_xs[3] + g_xs[4]) / 2, 1.72
    vp4_x, vp4_y = (g_xs[2] + n2_x) / 2, 2.58
    s4_x, s4_y = (n1_x + vp4_x) / 2, 3.42
    for x1, y1, x2, y2 in [
        (g_xs[0], 0.99, n1_x, n1_y - 0.21), (g_xs[1], 0.99, n1_x, n1_y - 0.21),
        (g_xs[3], 0.99, n2_x, n2_y - 0.21), (g_xs[4], 0.99, n2_x, n2_y - 0.21),
        (g_xs[2], 0.99, vp4_x, vp4_y - 0.21), (n2_x, n2_y + 0.21, vp4_x, vp4_y - 0.21),
        (n1_x, n1_y + 0.21, s4_x, s4_y - 0.22), (vp4_x, vp4_y + 0.21, s4_x, s4_y - 0.22),
    ]:
        ax.plot([x1, x2], [y1, y2], color="#333333", lw=0.9, zorder=3)
    draw_node(n1_x, n1_y, "NP", r=0.21, fill=P_CNT_FILL, ec=P_CNT_DARK, fs=5.2)
    draw_node(n2_x, n2_y, "NP", r=0.21, fill=P_CNT_FILL, ec=P_CNT_DARK, fs=5.2)
    draw_node(vp4_x, vp4_y, "VP", r=0.21, fill=P_GOLD_FILL, ec=P_GOLD_DARK, fs=5.2)
    draw_node(s4_x, s4_y, "S", r=0.23, fill=P_CNT_FILL, ec=P_CNT_DARK, fs=6.0)
    ax.text(cx4, 0.34, r"unweighted $T_{\mathrm{ctx}}+T_{\mathrm{cnt}}$ ($\tau{=}1$) + tree re-expansion",
            ha="center", va="center", fontsize=4.25, color="#444444", style="italic")

    fig.tight_layout(pad=0.08)
    fig.savefig(os.path.join(OUT, "fig1_architecture.pdf"), bbox_inches="tight")
    plt.close(fig)


def make_fig2():
    """Fig 2: Four-panel human vs. pure zero-weight SNML TRELLIS v2 profiles."""
    rd = lambda rel: open(os.path.join(ROOT, rel), encoding="utf-8").read()
    pv = json.loads(rd("experiments/v3/results/snml_v2/psych_verified.json"))
    pd = json.loads(rd("experiments/v3/results/snml_v2/psych_dissociation.json"))
    tnp = rd("docs/TN07_PROTOCOL.md")
    rnp = rd("docs/RNA13_PROTOCOL.md")

    # (a) TN07 Day-5 phrase effect (exp - ctrl, full human N=174)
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

    # (b) RNA13 Exps 1-4 R ratio (+ strict no-categories ablation!)
    rna_h = []
    for e in range(1, 5):
        mm = re.search(r"^\| %d \|.*\| ([\d.]+)(?: \(SE [\d.]+\))? / ([\d.]+)(?: \([\d.]+\))? / ([\d.]+)" % e, rnp, re.M)
        f, n, u = map(float, mm.groups())
        rna_h.append((f - n) / (f - u))
    rna_m = [float(pv["rna13"][f"E{e}"]["R"]) for e in range(1, 5)]
    rna_nc = [float(pd["arms"]["strict_no_cat"]["rna13_reg"][f"E{e}"]["R"]) for e in range(1, 5)]

    # (c) Saffran (2001) Adults (out of 24): RT1, RT2, Frag
    s01_h = [16.1, 17.0, 14.4]
    s01_m = [float(pv["s01"]["adult"]["RT1"]), float(pv["s01"]["adult"]["RT2"]), float(pv["s01"]["adult"]["Frag"])]

    # (d) Frank et al. (2010) Exp 2 Exposure curve (48..1200 tokens; exact SAN96_PROTOCOL.md human curve)
    f2_x = [48, 100, 300, 600, 900, 1200]
    f2_h = [float(x) for x in pv["frank10"]["f2"]["human_protocol"]]
    f2_m = [float(x) for x in pv["frank10"]["f2"]["model"]]
    f2_r = float(pv["frank10"]["f2"]["r"])

    nz = lambda xs: [x / max(abs(y) for y in xs) for x in xs]
    fig, axs = plt.subplots(1, 4, figsize=(7.1, 1.92),
                            gridspec_kw={"width_ratios": [1.42, 1.08, 0.94, 1.15], "wspace": 0.42})

    # Panel (a) TN07
    ax = axs[0]
    xi = np.arange(len(conds))
    dx = 0.14
    h_n = nz([tn_h[c] for c in conds])
    m_n = nz([tn_m[c] for c in conds])
    ax.axhline(0, color="0.72", lw=0.6, zorder=0)
    for i in xi:
        ax.plot([i - dx, i + dx], [h_n[i], m_n[i]], color="0.78", lw=0.7, zorder=1)
    ax.plot(xi - dx, h_n, "o", ms=4.2, mfc="white", mec=C_BLUE, mew=1.0, ls="none", zorder=3)
    ax.plot(xi + dx, m_n, "s", ms=4.0, color=C_ORANGE, ls="none", zorder=3)
    ax.set_xticks(xi)
    ax.set_xticklabels(conds, rotation=30, ha="right", fontsize=6.4)
    ax.set_xlim(-0.55, len(conds) - 0.45)
    ax.set_ylim(-0.22, 1.15)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_title("(a) T&N (2007) Phrase", fontweight="bold", fontsize=7.5, pad=4)
    ax.set_xlabel("Condition", fontsize=6.8, labelpad=2)
    ax.set_ylabel("Effect / own max", fontsize=6.8, labelpad=2)
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.annotate("Size null\n(+1.7, n.s.)", xy=(3.14, m_n[3]), xytext=(3.02, 0.78),
                ha="center", va="bottom", fontsize=4.9, color=C_TEAL, fontweight="bold",
                arrowprops=dict(arrowstyle="->", lw=0.65, color=C_TEAL))

    # Panel (b) Reeder E1-E4 + strict No cat. (all)
    ax = axs[1]
    xi = np.arange(4)
    ax.axhline(0, color="0.72", lw=0.6, zorder=0)
    ax.plot(xi, rna_h, "o-", ms=4.0, lw=1.0, color=C_BLUE, label="Human", zorder=3)
    ax.plot(xi, rna_m, "s-", ms=3.9, lw=1.1, color=C_ORANGE, label="Full", zorder=4)
    ax.plot(xi, rna_nc, "^:", ms=3.6, lw=0.95, color=C_GRAY, label="No cat. (all)", zorder=2)
    ax.set_xticks(xi)
    ax.set_xticklabels(["E1", "E2", "E3", "E4"], fontsize=6.5)
    ax.set_xlim(-0.35, 3.35)
    ax.set_ylim(-0.03, 0.46)
    ax.set_yticks([0.0, 0.2, 0.4])
    ax.set_title(r"(b) Reeder (2013) $R$", fontweight="bold", fontsize=7.5, pad=4)
    ax.set_xlabel("Experiment", fontsize=6.8, labelpad=2)
    ax.set_ylabel(r"Gap ratio $R$", fontsize=6.8, labelpad=2)
    ax.grid(axis="y", ls=":", alpha=0.45)

    # Panel (c) Saffran (2001) Adult
    ax = axs[2]
    xi = np.arange(3)
    ax.axhline(12.0, color="0.65", lw=0.7, ls="--", zorder=0)
    for i in xi:
        ax.plot([i - dx, i + dx], [s01_h[i], s01_m[i]], color="0.78", lw=0.7, zorder=1)
    ax.plot(xi - dx, s01_h, "o", ms=4.2, color=C_BLUE, ls="none", zorder=3)
    ax.plot(xi + dx, s01_m, "s", ms=4.0, color=C_ORANGE, ls="none", zorder=3)
    ax.set_xticks(xi)
    ax.set_xticklabels(["RT1", "RT2", "Frag"], fontsize=6.5)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(10.5, 20.0)
    ax.set_yticks([12, 14, 16, 18, 20])
    ax.set_title("(c) Saffran (2001)", fontweight="bold", fontsize=7.5, pad=4)
    ax.set_xlabel("Test", fontsize=6.8, labelpad=2)
    ax.set_ylabel("Score (/ 24)", fontsize=6.8, labelpad=2)
    ax.grid(axis="y", ls=":", alpha=0.45)

    # Panel (d) Frank et al. (2010) Exp 2 Exposure
    ax = axs[3]
    xi = np.arange(len(f2_x))
    ax.axhline(0.5, color="0.65", lw=0.7, ls="--", zorder=0)
    ax.plot(xi, f2_h, "o-", ms=3.8, lw=1.0, mfc="white", mec=C_BLUE, mew=1.0, color=C_BLUE, zorder=3)
    ax.plot(xi, f2_m, "s-", ms=3.6, lw=1.1, color=C_ORANGE, zorder=4)
    ax.set_xticks(xi)
    ax.set_xticklabels([str(x) for x in f2_x], rotation=30, ha="right", fontsize=5.8)
    ax.set_xlim(-0.35, len(f2_x) - 0.65)
    ax.set_ylim(0.45, 1.00)
    ax.set_yticks([0.5, 0.7, 0.9])
    ax.set_title("(d) Frank (2010) E2", fontweight="bold", fontsize=7.5, pad=4)
    ax.set_xlabel("Exposure (tokens)", fontsize=6.8, labelpad=2)
    ax.set_ylabel("2AFC accuracy", fontsize=6.8, labelpad=2)
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.text(3.15, 0.55, f"$r = {f2_r:.3f}$", fontsize=6.0, fontweight="bold", color=C_ORANGE)

    h_handles = [
        plt.Line2D([0], [0], marker="o", color=C_BLUE, markerfacecolor=C_BLUE, ms=4.3, lw=1.0, label="Human (open circle = figure-read)"),
        plt.Line2D([0], [0], marker="s", color=C_ORANGE, markerfacecolor=C_ORANGE, ms=4.1, lw=1.0, label="Zero-weight SNML TRELLIS"),
        plt.Line2D([0], [0], marker="^", color=C_GRAY, markerfacecolor=C_GRAY, ms=3.8, ls=":", lw=0.95, label="No cat. (all, strict)"),
    ]
    fig.legend(handles=h_handles, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=3, frameon=False, fontsize=6.3)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.81, bottom=0.25)
    fig.savefig(os.path.join(OUT, "fig2_psych_profiles.pdf"), bbox_inches="tight")
    plt.close(fig)


def make_fig3():
    """Fig 3: Strict 2x2 parsing-vs-scoring ablation (panels a-b, identical 4 arms,
    zero clipping) + Unsupervised Parsing F1 (panel c), directly from
    psych_dissociation.json, heldout_g1g2.json, ablations.json, parse_baselines.json."""
    rd = lambda rel: open(os.path.join(ROOT, rel), encoding="utf-8").read()
    pd = json.loads(rd("experiments/v3/results/snml_v2/psych_dissociation.json"))
    hg = json.loads(rd("experiments/v3/results/snml_v2/heldout_g1g2.json"))
    ab = json.loads(rd("experiments/v3/results/snml_v2/ablations.json"))
    pb = json.loads(rd("experiments/v3/results/snml_v2/parse_baselines.json"))

    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.08),
                            gridspec_kw={"width_ratios": [1.22, 1.06, 1.24], "wspace": 0.34})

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

    # Panel (a): Upstream parsing-category & chunk-span signatures (unclipped!)
    # 1) TN07 criteria share (passed / 15)
    # 2) TN07 Size neutrality (1 - Size_d5_diff / 20)
    # 3) Frank E2 exposure r
    # 4) KS96 chunk strength H-L / 15 (unclipped: human = 14.4/15 = 0.96, max bar = 9.03/15 = 0.60)
    ax = axs[0]
    def _a_vals(arm):
        tn = arm["tn07"]["passed"] / 15.0
        sz = 1.0 - max(0.0, arm["tn07"]["size_d5_diff"]) / 20.0
        f2 = arm["frank10"]["E2_r"]
        hl = arm["ks96"]["H_minus_L"] / 15.0
        return [tn, sz, f2, hl]

    a_labels = ["TN07\n(/15)", "TN07 Size\n(null)", "Frank E2\n(r)", "KS96\nH−L (/15)"]
    xi1 = np.arange(4)
    w = 0.195
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    ax.axhline(0.0, color="0.55", lw=0.7)
    for off, (arm, col, alp, lbl) in zip(offsets, arms_4):
        ax.bar(xi1 + off, _a_vals(arm), width=w, color=col, alpha=alp, label=lbl, zorder=3)
    # Human reference tick for KS96 H-L (+14.4 / 15 = 0.96)
    ax.plot([3 - 2.0 * w, 3 + 2.0 * w], [14.4 / 15.0, 14.4 / 15.0],
            color="#222222", lw=0.95, ls="--", zorder=4)
    sz_diff = a_strict_nc["tn07"]["size_d5_diff"]
    ax.annotate(f"M1:\n+{sz_diff:.1f}", xy=(1 + 1.5 * w, _a_vals(a_strict_nc)[1] + 0.02),
                xytext=(1 + 1.5 * w, 0.36), ha="center", va="bottom",
                fontsize=4.5, color=C_ORANGE, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor=C_ORANGE, lw=0.5, alpha=0.92),
                arrowprops=dict(arrowstyle="->", lw=0.6, color=C_ORANGE))
    ax.set_xticks(xi1)
    ax.set_xticklabels(a_labels, fontsize=5.5)
    ax.set_ylim(0.0, 1.15)
    ax.set_yticks([0.0, 0.4, 0.8, 1.1])
    ax.set_yticklabels(["0.0", "0.4", "0.8", "1.1"])
    ax.set_ylabel("Normalized score", fontsize=6.7, labelpad=2)
    ax.set_title("(a) Parsing-Cat. & Chunk Effects", fontweight="bold", fontsize=7.3, pad=4)
    ax.grid(axis="y", ls=":", alpha=0.45)

    # Panel (b): Same 4 arms on transition-sufficient vs. fragment tasks (unclipped!)
    # 1) Reeder E1/E2 overlap gen (1 - mean(R_E1, R_E2))  [human = 0.92]
    # 2) Saffran rules mean(RT1, RT2) / 24                [human = 0.69]
    # 3) Saffran Frag / 24                                [human = 0.60, chance = 0.50]
    ax = axs[1]
    def _b_vals(arm):
        r12 = 0.5 * (arm["rna13_reg"]["E1"]["R"] + arm["rna13_reg"]["E2"]["R"])
        s_rt = 0.5 * (arm["s01"]["RT1"] + arm["s01"]["RT2"]) / 24.0
        s_fr = arm["s01"]["Frag"] / 24.0
        return [1.0 - r12, s_rt, s_fr]

    b_labels = ["Reeder\n(1 − R)", "Saffran\nRules (/24)", "Saffran\nFrag (/24)"]
    b_human = [1.0 - 0.5 * (0.07 + 0.09), 0.5 * (16.1 + 17.0) / 24.0, 14.4 / 24.0]
    xi2 = np.arange(3)
    ax.axhline(0.0, color="0.55", lw=0.7)
    for off, (arm, col, alp, lbl) in zip(offsets, arms_4):
        ax.bar(xi2 + off, _b_vals(arm), width=w, color=col, alpha=alp, zorder=3)
    for i_h, hv in enumerate(b_human):
        ax.plot([i_h - 2.0 * w, i_h + 2.0 * w], [hv, hv],
                color="#222222", lw=0.95, ls="--", zorder=4)
    ax.annotate("S3 fail", xy=(2 + 1.5 * w, _b_vals(a_strict_nc)[2] + 0.02),
                xytext=(2 + 1.15 * w, 0.78), ha="center", va="bottom",
                fontsize=4.5, color=C_ORANGE, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor=C_ORANGE, lw=0.5, alpha=0.92),
                arrowprops=dict(arrowstyle="->", lw=0.6, color=C_ORANGE))
    ax.set_xticks(xi2)
    ax.set_xticklabels(b_labels, fontsize=5.5)
    ax.set_ylim(0.0, 1.15)
    ax.set_yticks([0.0, 0.4, 0.8, 1.1])
    ax.set_yticklabels(["0.0", "0.4", "0.8", "1.1"])
    ax.set_title("(b) Transitions vs. Fragments", fontweight="bold", fontsize=7.3, pad=4)
    ax.grid(axis="y", ls=":", alpha=0.45)

    # Shared legend for Panels (a) and (b) centered above them
    ab_handles = [mpatches.Patch(facecolor=col, alpha=alp, label=lbl) for _, col, alp, lbl in arms_4]
    ab_handles.append(plt.Line2D([0], [0], color="#222222", lw=0.95, ls="--", label="Human"))
    fig.legend(handles=ab_handles, loc="upper left", bbox_to_anchor=(0.06, 1.03),
               ncol=5, frameon=False, fontsize=5.7, columnspacing=0.85, handletextpad=0.4)

    # Panel (c): Held-out parsing F1 across G1 & G2 (Fresh12* first, then Prior18)
    # Shows graded thesis: True cat. (diag.) > Full (learned) > Wrong cat. (shuf.) vs. Backward TP & Right-branch.
    v16 = json.loads(rd("experiments/v3/results/snml_v2/v16_tests.json"))
    ax = axs[2]
    labels = ["G1\nFresh12*", "G1\nPrior18", "G2\nFresh12*", "G2\nPrior18"]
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
           edgecolor="#0a5c53", lw=0.4, capsize=1.2, error_kw=dict(lw=0.5, capthick=0.5), label="True cat. (diag.)", zorder=3)
    ax.bar(xi3 - 1.0 * w3, full_m, width=w3, yerr=full_ci, color=C_BLUE, alpha=0.90, capsize=1.2,
           error_kw=dict(lw=0.5, capthick=0.5), label="Full (learned)", zorder=3)
    for idx_k, (g, sp) in enumerate(keys):
        vals = sorted(r["parse_f1"] for r in hg[g][sp]["rows"])
        jits = np.linspace(-0.055, 0.055, len(vals))
        ax.scatter(np.full(len(vals), xi3[idx_k] - 1.0 * w3) + jits, vals,
                   s=3.2, color="#111111", alpha=0.68, zorder=5, linewidths=0)
    ax.bar(xi3 + 0.0 * w3, wrong_m, width=w3, yerr=wrong_ci, color=C_ORANGE, alpha=0.88, capsize=1.2,
           error_kw=dict(lw=0.5, capthick=0.5), label="Wrong cat. (shuf.)", zorder=3)
    ax.bar(xi3 + 1.0 * w3, btp_m, width=w3, color=C_RED, alpha=0.72, label="Backward TP", zorder=3)
    ax.bar(xi3 + 2.0 * w3, rb_m, width=w3, color="#b8bec4", label="Right-branch.", zorder=3)
    ax.axvline(1.5, color="0.75", ls="--", lw=0.7)
    ax.set_xticks(xi3)
    ax.set_xticklabels(labels, fontsize=5.5)
    ax.set_ylim(0.0, 1.24)
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.set_ylabel("Held-out Parse F1", fontsize=6.7, labelpad=2)
    ax.set_title("(c) Unsupervised Parsing F1", fontweight="bold", fontsize=7.3, pad=4)
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), fontsize=4.15, ncol=2,
              frameon=True, framealpha=0.92, edgecolor="0.85", columnspacing=0.45, handletextpad=0.35)

    fig.subplots_adjust(left=0.07, right=0.99, top=0.83, bottom=0.22)
    fig.savefig(os.path.join(OUT, "fig3_parsing_production.pdf"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated all 3 vector PDF figures in", OUT)

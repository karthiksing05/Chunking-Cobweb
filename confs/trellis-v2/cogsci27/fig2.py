"""Figure 2 (CogSci 2027): model (span_w) vs human, four panels. Run from repo root.
Convention: every series is divided by its own largest absolute effect in the panel (state in caption);
human and model share one unitless y-axis. Prints every number with its source."""
import re, sys, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = "/coc/flash10/ksingara3/Chunking-Cobweb/"
OUT = R + "confs/trellis-v2/cogsci27/"
PS2 = "experiments/v3/results/psych2_readout/summary.txt"
G02S = "experiments/v3/results/psych_g02/summary.txt"
TNP, GGP, RNP, G02P = "docs/TN07_PROTOCOL.md", "docs/GG99_PROTOCOL.md", "docs/RNA13_PROTOCOL.md", "docs/G02_PROTOCOL.md"
rd = lambda p: open(R + p, encoding="utf-8").read()
ps2, g02s, tnp, ggp, rnp, g02p = map(rd, [PS2, G02S, TNP, GGP, RNP, G02P])
rows = []  # (panel, label, who, raw, plotted, source)
def log(panel, label, who, raw, src): rows.append([panel, label, who, raw, None, src])

# ---------- TN07: Day-5 phrase effect (experimental minus control, points) ----------
conds = ["Opt", "Rep", "Move", "Size", "Comb", "Comb5%"]
cmap = {"Opt": "opt", "Rep": "rep", "Move": "mov", "Size": "cls", "Comb": "comb", "Comb5%": "c5"}
tn_h = {}
m = re.search(r"\| Phrase D5 \| ([\d.]+) / ([\d.]+) \| ([\d.]+) / ([\d.]+) \| ([\d.]+) / ([\d.]+) \| ([\d.]+) / ([\d.]+) \|", tnp)
v = list(map(float, m.groups()))
for c, i in zip(["Opt", "Rep", "Move", "Size"], range(0, 8, 2)): tn_h[c] = v[i] - v[i+1]
m = re.search(r"\| Phrase D5 \| (\d+(?:\.\d+)?) / (\d+(?:\.\d+)?) \| (\d+(?:\.\d+)?) / (\d+(?:\.\d+)?) \| 6, 8 \|", tnp)
a, b, c_, d = map(float, m.groups())
tn_h["Comb"] = a - b; tn_h["Comb5%"] = c_ - d
tn_m = {}
for c in conds:
    mm = re.search(r"^\s*%s\s+phrase: span_w D1 [+-][\d.]+; span_w D5 ([+-][\d.]+)" % cmap[c], ps2, re.M)
    tn_m[c] = float(mm.group(1))
for c in conds:
    log("TN07", c, "human", "%.1f pts (Day 5 phrase, exp-ctrl; figure-read +-1.5)" % tn_h[c], TNP + " Phrase D5 bar-height tables")
    log("TN07", c, "model", "%+.1f pts (span_w D5)" % tn_m[c], PS2 + " TN07 block")

# ---------- GG99 ----------
pairs = re.findall(r"([\d.]+) s \(SD [\d.]+\) vs (?:ungrammatical |the other grammar )?([\d.]+) s", ggp)[:3]
gg_h = [float(a) - float(b) for a, b in pairs]
gg_m = [float(x) for x in re.findall(r"span_w full\s+: G [\d.]+ U [\d.]+ diff ([+-][\d.]+)", ps2)[:3]]
assert len(gg_h) == 3 and len(gg_m) == 3, (pairs, gg_m)
gl = ["E1", "E2", "E3"]
for i in range(3):
    log("GG99", gl[i], "human", "%s s vs %s s, diff %.2f s (text)" % (pairs[i][0], pairs[i][1], gg_h[i]), GGP + " Result lines")
    log("GG99", gl[i], "model", "%+.3f (span_w full, G-U)" % gg_m[i], PS2 + " GG99 block")

# ---------- RNA13 R ----------
rl = ["E1", "E2", "E3", "E4"]
rna_h = []
for e in range(1, 5):
    mm = re.search(r"^\| %d \|.*\| ([\d.]+)(?: \(SE [\d.]+\))? / ([\d.]+)(?: \([\d.]+\))? / ([\d.]+)" % e, rnp, re.M)
    f, n, u = map(float, mm.groups()); rna_h.append((f - n) / (f - u))
    log("RNA13", rl[e-1], "human", "R=%.3f from means %s/%s/%s (text; protocol prints .08/.09/.33/.27)" % ((f-n)/(f-u), f, n, u), RNP + " section 1 table")
rna_m = [float(x) for x in re.findall(r"span_w full\s+Exp\d N=\d+: model [\d.]+ / [\d.]+ / [\d.]+ \(R ([\d.-]+)\)", ps2)]
assert len(rna_m) == 4
for i in range(4): log("RNA13", rl[i], "model", "R=%.2f (span_w full)" % rna_m[i], PS2 + " RNA13b block")

# ---------- G02 Exp 1 adults: trained-untrained % endorsement ----------
sec = g02p.split("### Exp 1, adults")[1].split("### Exp 2")[0]
g_h = {int(k): float(d) for k, d in re.findall(r"^\s*- (\d+): \d+ \(\d+\) / \d+ \(\d+\) / (\d+) \(\d+\)", sec, re.M)}
blk = g02s.split("arm full, score span_w (PRIMARY)")[1].split("Exp 2 infants")[0]
g_m = {int(k): float(d) for k, d in re.findall(r"set\s+(\d+): model trained\s+[\d.]+% untrained\s+[\d.]+% D\s+([\d.-]+)", blk)}
gk = [2, 6, 12, 24]
for k in gk:
    log("G02", "set %d" % k, "human", "D=%g pts (trained-untrained endorsement, text)" % g_h[k], G02P + " Exp 1 Table 2")
    log("G02", "set %d" % k, "model", "D=%g pts (span_w full)" % g_m[k], G02S + " arm full span_w Exp 1")

nz = lambda xs: [x / max(abs(y) for y in xs) for x in xs]
P = {
 "TN07": (conds, nz([tn_h[c] for c in conds]), nz([tn_m[c] for c in conds])),
 "GG99": (gl, nz(gg_h), nz(gg_m)),
 "RNA13": (rl, rna_h, rna_m),   # raw R (unitless, shared)
 "G02": (["2", "6", "12", "24"], [g_h[k] for k in gk], [g_m[k] for k in gk]),   # raw % points
}
for r in rows:
    pn, lb, who = r[0], r[1], r[2]
    xs, h, m_ = P[pn]; i = xs.index(lb.replace("set ", ""))
    r[4] = (h if who == "human" else m_)[i]
    print("%-6s %-7s %-6s raw: %-62s plotted %+.3f  src %s" % (r[0], r[1], r[2], r[3], r[4], r[5]))

HC, MC = "#0072B2", "#D55E00"
titles = {"TN07": "TN07 phrase", "GG99": "GG99 looking", "RNA13": "RNA13 gap $R$", "G02": "G02 set size"}
xl = {"TN07": "language", "GG99": "experiment", "RNA13": "experiment", "G02": "set size"}
def panel(ax, key, letter, small):
    xs, h, m_ = P[key]; x = list(range(len(xs))); dx = 0.13
    ax.axhline(0, color="0.7", lw=0.5, zorder=0)
    for i in x: ax.plot([i-dx, i+dx], [h[i], m_[i]], color="0.8", lw=0.6, zorder=1)
    ax.plot([i-dx for i in x], h, "o", ms=3.6, mfc=("white" if key == "TN07" else HC), mec=HC, mew=0.9, ls="none", label="Human", zorder=3)
    ax.plot([i+dx for i in x], m_, "s", ms=3.4, color=MC, ls="none", label="Model", zorder=3)
    ax.set_xticks(x); ax.set_xticklabels(xs, rotation=(35 if key == "TN07" else 0), ha=("right" if key == "TN07" else "center"), rotation_mode="anchor")
    ax.set_xlim(-0.6, len(xs)-0.4)
    if key == "G02": ax.set_ylim(-15, 112); ax.set_yticks([0, 50, 100])
    elif key == "RNA13": ax.set_ylim(-0.2, 1.0); ax.set_yticks([0, 0.5, 1.0])
    else: ax.set_ylim(-0.2, 1.12); ax.set_yticks([0, 0.5, 1.0])
    ax.set_title("(%s) %s" % (letter, titles[key]) + ("\n" if small else ""), loc="left", fontsize=7.5, pad=2) if False else ax.set_title("(%s) %s" % (letter, titles[key]), loc="left", fontsize=7.5, pad=3)
    ax.set_xlabel(xl[key], fontsize=7, labelpad=1)
    ax.grid(axis="y", color="0.92", lw=0.4); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_linewidth(0.5)
    ax.tick_params(width=0.5, length=2, labelsize=7, pad=1.5)
def build(layout):
    plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 7, "pdf.fonttype": 42})
    if layout == "wide":
        fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.2), gridspec_kw={"width_ratios": [1.5, 0.95, 1.05, 1.05], "wspace": 0.42})
    else:
        fig, axs = plt.subplots(2, 2, figsize=(3.4, 3.5), gridspec_kw={"wspace": 0.45, "hspace": 0.9}); axs = axs.ravel()
    for ax, k, l in zip(axs, ["TN07", "GG99", "RNA13", "G02"], "abcd"): panel(ax, k, l, layout != "wide")
    axs[0].set_ylabel("effect / own max", fontsize=7, labelpad=1)
    axs[2].set_ylabel("R" if layout == "wide" else "R (raw)", fontsize=7, labelpad=1)
    axs[3].set_ylabel("points (raw)", fontsize=7, labelpad=1)
    if layout != "wide": axs[2].set_ylabel("R (raw)", fontsize=7, labelpad=1)
    h, l = axs[0].get_legend_handles_labels()
    if layout == "wide":
        fig.legend(h, l, loc="lower center", ncol=2, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.01), handletextpad=0.2, columnspacing=1.2)
        fig.subplots_adjust(left=0.065, right=0.995, top=0.88, bottom=0.30)
    else:
        fig.legend(h, l, loc="lower center", ncol=2, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.005), handletextpad=0.2)
        fig.subplots_adjust(left=0.13, right=0.99, top=0.95, bottom=0.14)
    for ext in ("pdf", "png"): fig.savefig(OUT + "fig2_%s.%s" % (layout, ext), dpi=300)
    plt.close(fig)
build("wide"); build("2x2")
print("wrote", OUT)

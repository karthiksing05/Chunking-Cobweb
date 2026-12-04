"""Deck/site figures for the 4 Dec sync (frame classes, grammar-2 second turn). Every plotted number is read from a results file
and printed. Style follows confs/trellis-v2/cogsci27/fig2.py (serif, model orange #D55E00, others neutral).
-> docs/site/frames_sem.png, docs/site/g2_turn.png"""
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = "experiments/v3/results/story_gen/r240"
OUT = "docs/site"
plt.rcParams.update({"font.family": "serif", "font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
ORANGE, GREY, DARK = "#D55E00", "#9CA3AF", "#4B5563"

# ---- frame classes: semantic share by arm (R22 / R22b) and by edit distance (post hoc semnov)
sn = open(R + "/semnov.txt", encoding="utf-8").read().split("== g2 ==")[0]
bins = {}
for arm in ("base", "fc", "permpos"):
    m = re.search(r"^%s\s+sem share by edit distance: d=1 ([.\d]+).*?d=2 ([.\d]+).*?d=3\+ ([.\d]+)" % arm, sn, re.M)
    bins[arm] = [float(x) for x in m.groups()]
    mm = re.search(r"^\s+%s\s+mean sem share ([.\d]+)" % arm, sn, re.M)
    bins[arm + "_mean"] = float(mm.group(1))
r22 = open(R + "/r22_summary.txt", encoding="utf-8").read()
xperm = float(re.search(r"^\| 1000 \| X-perm \|(?:[^|]*\|){4}\s*([.\d]+)", r22.split("\n\n")[0] if False else r22, re.M).group(1))
arms = [("Surface\nwindow", bins["base_mean"], GREY), ("Scrambled", xperm, GREY), ("Scrambled\nwithin part\nof speech", bins["permpos_mean"], GREY),
        ("Frame\nclasses", bins["fc_mean"], ORANGE)]
print("frames bars:", [(a, v) for a, v, _ in arms])
print("frames bins:", bins)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.25, 1]})
xs = range(len(arms))
a1.bar(xs, [v for _, v, _ in arms], color=[c for _, _, c in arms], width=.62)
for x, (_, v, _) in zip(xs, arms):
    a1.text(x, v + .006, "%.3f" % v, ha="center", va="bottom", fontsize=12)
a1.set_xticks(list(xs))
a1.set_xticklabels([a for a, _, _ in arms], fontsize=11)
a1.set_ylim(.65, .83)
a1.set_ylabel("semantically consistent share")
a1.set_title("(a) grammar 1, 1,000 sentences, 6 seeds", fontsize=12, loc="left")
for arm, lab, c, mk in (("fc", "Frame classes", ORANGE, "s"), ("permpos", "Scrambled within part of speech", DARK, "o"), ("base", "Surface window", GREY, "o")):
    a2.plot([1, 2, 3], bins[arm], marker=mk, color=c, lw=2, ms=7, label=lab)
a2.set_xticks([1, 2, 3])
a2.set_xticklabels(["1", "2", "3+"])
a2.set_xlabel("word edits to nearest training sentence")
a2.set_ylim(.5, .9)
a2.set_title("(b) by novelty (post hoc)", fontsize=12, loc="left")
a2.legend(frameon=False, fontsize=10, loc="lower left")
fig.tight_layout()
fig.savefig(OUT + "/frames_sem.png", dpi=200)

# ---- grammar 2 second turn: new-structure syntactically consistent per seed vs syntactic share
pts = []
for f, tag, lab in (("r27", "contentk8o0", "fine"), ("r27", "contentk32o0", "middle"), ("r27", "contentk128o0", "coarse"),
                    ("r28", "contentBLgo0", "basic level"), ("r29", "contentBLRo0", "basic level + roles"), ("r27", "contentk128o1", "coarse + oracle filter")):
    s = open("%s/%s/summary.txt" % (R, f), encoding="utf-8").read()
    m = re.search(r"^%s\s+seeds 3 \| ns syn-consistent \[[^\]]*\] mean ([.\d]+).*?syn share ([.\d]+)" % re.escape(tag), s, re.M)
    pts.append((lab, float(m.group(1)), float(m.group(2))))
print("g2 points:", pts)
fig, ax = plt.subplots(figsize=(7.5, 3.8))
for lab, x, y in pts:
    orc = "oracle" in lab
    ax.scatter([x], [y], s=70, color=GREY if orc else ORANGE, marker="D" if orc else "s", zorder=3)
    ax.annotate(lab, (x, y), textcoords="offset points", xytext=(8, 4 if lab != "basic level" else -14), fontsize=11)
ax.set_xscale("symlog", linthresh=1)
ax.set_xlim(-0.2, 400)
ax.set_xticks([0, 1, 10, 100])
ax.set_xticklabels(["0", "1", "10", "100"])
ax.set_ylim(.38, .8)
ax.set_xlabel("new-structure, syntactically consistent sentences per seed")
ax.set_ylabel("syntactically consistent share")
fig.tight_layout()
fig.savefig(OUT + "/g2_turn.png", dpi=200)
print("wrote", OUT + "/frames_sem.png", OUT + "/g2_turn.png")

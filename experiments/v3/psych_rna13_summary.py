"""Summary of the RNA13 simulation: docs/RNA13_PROTOCOL.md criteria. Usage: psych_rna13_summary.py [DIR]  -> DIR/summary.txt"""
import glob
import json
import math
import os
import sys
from scipy import stats

D = sys.argv[1] if len(sys.argv) > 1 else os.path.join("experiments", "v3", "results", "psych_rna13")
HUMAN = {1: (3.78, 3.69, 2.58), 2: (3.54, 3.47, 2.74), 3: (3.79, 3.48, 2.85), 4: (4.01, 3.458, 2.014)}   # familiar, novel, ungram
HUMAN_SE1 = (.11, .10, .10)
KINDS = ("familiar", "novel", "ungram")


def mean(x):
    return sum(x) / len(x)


def se(x):
    return stats.sem(x) if len(x) > 1 else float("nan")


def load(exp, arm):
    return [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(D, f"e{exp}_{arm}_p*.json")))]


def scale(v):
    lo, hi = min(v), max(v)
    return [1 + 4 * (x - lo) / (hi - lo) if hi > lo else 3.0 for x in v]


def cells(P, score):
    """per participant: dict kind -> mean scaled rating; also raw items scaled"""
    out, items = [], []
    for p in P:
        sc = scale(p["scores"][score])
        items.append(sc)
        out.append({k: mean([s for s, t in zip(sc, p["types"]) if t == k]) for k in KINDS})
    return out, items


def paired_greater(a, b):
    d = [x - y for x, y in zip(a, b)]
    if len(d) < 2:
        return mean(d), float("nan"), float("nan")
    if all(v == d[0] for v in d):        # zero variance (deterministic score): p = 0 if the difference is positive, else 1
        return mean(d), float("inf") if d[0] > 0 else float("-inf"), (0.0 if d[0] > 0 else 1.0)
    t, p2 = stats.ttest_1samp(d, 0.0)
    return mean(d), t, (p2 / 2 if t > 0 else 1 - p2 / 2)


def welch_greater(a, b):
    t, p2 = stats.ttest_ind(a, b, equal_var=False)
    return t, (p2 / 2 if t > 0 else 1 - p2 / 2)


def analyse(exp, arm, score):
    P = load(exp, arm)
    if not P:
        return None
    c, items = cells(P, score)
    f, n, u = ([x[k] for x in c] for k in KINDS)
    r = {"N": len(P), "f": f, "n": n, "u": u, "gap": [a - b for a, b in zip(f, n)]}
    r["mean"] = [mean(f), mean(n), mean(u)]
    r["se"] = [se(f), se(n), se(u)]
    r["R"] = (mean(f) - mean(n)) / (mean(f) - mean(u)) if mean(f) != mean(u) else float("nan")
    r["fn"] = paired_greater(f, n)
    r["nf"] = paired_greater(n, f)
    r["nu"] = paired_greater(n, u)
    r["fu"] = paired_greater(f, u)
    # Spearman over 27 item means vs human type mean
    im = [mean([it[j] for it in items]) for j in range(27)]
    hm = [HUMAN[exp][KINDS.index(t)] for t in P[0]["types"]]
    r["rho"] = stats.spearmanr(im, hm)[0]
    return r


def fmt(r, exp):
    h = HUMAN[exp]
    s = (f"    model scaled mean +- SE: familiar {r['mean'][0]:.2f}+-{r['se'][0]:.2f}  novel {r['mean'][1]:.2f}+-{r['se'][1]:.2f}  "
         f"ungram {r['mean'][2]:.2f}+-{r['se'][2]:.2f}   (N={r['N']})\n"
         f"    human 1-5 rating:       familiar {h[0]:.2f}  novel {h[1]:.2f}  ungram {h[2]:.2f}   (human gap fam-nov {h[0]-h[1]:.2f}, nov-ung {h[1]-h[2]:.2f}, "
         f"R {(h[0]-h[1])/(h[0]-h[2]):.2f})\n"
         f"    model gap fam-nov {r['mean'][0]-r['mean'][1]:.2f}, nov-ung {r['mean'][1]-r['mean'][2]:.2f}, R {r['R']:.2f}; "
         f"paired one-sided p: fam>nov {r['fn'][2]:.3g}, nov>fam {r['nf'][2]:.3g}, nov>ung {r['nu'][2]:.3g}, fam>ung {r['fu'][2]:.3g}; "
         f"Spearman(27 item means, human type mean) {r['rho']:.2f}")
    return s


out = ["RNA13 (Reeder, Newport & Aslin 2013) Exps 1-4, TRELLIS simulation. Criteria: docs/RNA13_PROTOCOL.md section 5. Primary score logZ/token, min-max scaled to 1-5 per participant.",
       "Human means from docs/PSYCH2_CANDIDATES.md section 1 (Exp 1 SEs: familiar .11, novel .10, ungram .10; other SEs not in the doc).", ""]
A = {}
for score in ("logZ", "span_w", "regen", "tp"):
    prim = score == "logZ"
    for arm in (("full", "conceptsoff") if score != "tp" else ("full",)):
        label = "word-bigram TP baseline" if score == "tp" else arm
        out.append(f"=== score {score} ({'PRIMARY' if prim else 'secondary/baseline'}), arm {label} ===")
        for e in (1, 2, 3, 4):
            r = analyse(e, arm, score)
            if r is None:
                out.append(f"  Exp {e}: no results")
                continue
            A[(score, arm, e)] = r
            out.append(f"  Exp {e}:")
            out.append(fmt(r, e))
        out.append("")


def verdicts(score, arm, tag):
    g = lambda e: A.get((score, arm, e))
    L = []
    for e in (1, 2):
        r = g(e)
        if not r:
            continue
        a = r["nu"][0] >= 0.5 and r["nu"][2] < .05
        b = r["fu"][0] >= 0.5 and r["fu"][2] < .05
        c = abs(r["R"]) < 0.25
        L.append(f"  [{tag}] E{e} {'PASS' if a and b and c else 'FAIL'}: (a) nov>ung {r['nu'][0]:.2f} p={r['nu'][2]:.3g} {'ok' if a else 'no'}; "
                 f"(b) fam>ung {r['fu'][0]:.2f} p={r['fu'][2]:.3g} {'ok' if b else 'no'}; (c) |R|={abs(r['R']):.2f}<.25 {'ok' if c else 'no'}")
    r2, r3, r4 = g(2), g(3), g(4)
    if r3 and r2:
        a = r3["fn"][2] < .05
        b = r3["nu"][2] < .05
        t, p = welch_greater(r3["gap"], r2["gap"])
        L.append(f"  [{tag}] E3 {'PASS' if a and b and p < .05 else 'FAIL'}: fam>nov p={r3['fn'][2]:.3g} {'ok' if a else 'no'}; nov>ung p={r3['nu'][2]:.3g} {'ok' if b else 'no'}; "
                 f"gap E3 {mean(r3['gap']):.2f} > E2 {mean(r2['gap']):.2f} Welch p={p:.3g} {'ok' if p < .05 else 'no'}")
    if r4 and r3:
        a = r4["fn"][2] < .05
        b = r4["nu"][2] < .05
        t, p = welch_greater(r4["gap"], r3["gap"])
        L.append(f"  [{tag}] E4 {'PASS' if a and b and p < .05 else 'FAIL'}: fam>nov p={r4['fn'][2]:.3g} {'ok' if a else 'no'}; nov>ung p={r4['nu'][2]:.3g} {'ok' if b else 'no'}; "
                 f"gap E4 {mean(r4['gap']):.2f} > E3 {mean(r3['gap']):.2f} Welch p={p:.3g} {'ok' if p < .05 else 'no'}")
    return L


out.append("##### PRE-REGISTERED CRITERIA (primary score logZ) #####")
out += verdicts("logZ", "full", "full")
out.append("")
out.append("Removal control M1/M2: gap(conceptsoff) > gap(full), Welch one-sided p<.05")
for e, m in ((1, "M1"), (2, "M2")):
    f, c = A.get(("logZ", "full", e)), A.get(("logZ", "conceptsoff", e))
    if f and c:
        t, p = welch_greater(c["gap"], f["gap"])
        out.append(f"  {m} Exp {e} {'PASS' if p < .05 else 'FAIL'}: gap conceptsoff {mean(c['gap']):.2f} vs full {mean(f['gap']):.2f}, p={p:.3g}")
out.append("")
out.append("Descriptive: same criteria applied to the removal arm and to the chunk-free baseline (if it passes, the criterion is not evidence for concepts/chunks)")
out += verdicts("logZ", "conceptsoff", "conceptsoff")
out += verdicts("tp", "full", "word-bigram TP")
out.append("")
out.append("NOTE (post hoc, descriptive): with concepts off the primary logZ score is the same constant for every string (all 27 items equal, scaled 3.00), so the primary score cannot discriminate in that arm; M1 and M2 are therefore not informative under the registered score (M2's nominal PASS comes from full's own slightly negative gap, not from a conceptsoff gap). The secondary span_w rows above are the only conceptsoff readout. The word-bigram TP score is deterministic given the stream (zero variance across participants in a language), so its p-values are 0 or 1 by convention.")
out.append("Exp 5 not run (design details not in docs/PSYCH2_CANDIDATES.md; see RNA13_PROTOCOL.md section 1).")
txt = "\n".join(out) + "\n"
open(os.path.join(D, "summary.txt"), "w", encoding="utf-8").write(txt)
print(txt)

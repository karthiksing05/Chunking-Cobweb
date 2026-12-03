"""Summary of the TN07 simulation: docs/TN07_PROTOCOL.md criteria. Usage: psych_tn07_summary.py [DIR]  -> DIR/summary.txt"""
import glob
import json
import os
import random
import sys
from scipy import stats

D = sys.argv[1] if len(sys.argv) > 1 else os.path.join("experiments", "v3", "results", "psych_tn07")
MIN = 0.04
PAIRS = [("opt", "optc"), ("rep", "repc"), ("mov", "movc"), ("cls", "clsc"), ("comb", "combc"), ("c5", "c5c")]
NAMES = {"opt": "Exp1 optional", "rep": "Exp2 repeated", "mov": "Exp2 moved", "cls": "Exp2 class size", "comb": "Exp3 all-combined",
         "c5": "Exp4 all-combined 5%"}
# human percent correct read from Figures 1-8 (+-1.5 points), (experimental, control) per (test, day)
HUMAN = {
    "opt": {("sent", 1): (68.5, 61.5), ("sent", 5): (86.5, 78.5), ("phrase", 1): (72.5, 61), ("phrase", 5): (89, 78.5)},
    "rep": {("sent", 1): (64, 64.5), ("sent", 5): (76.5, 74.5), ("phrase", 1): (73.5, 57.5), ("phrase", 5): (87.5, 62)},
    "mov": {("sent", 1): (64, 55.5), ("sent", 5): (77.5, 69), ("phrase", 1): (71.5, 60.5), ("phrase", 5): (87.5, 66)},
    "cls": {("sent", 1): (70.5, 60), ("sent", 5): (82.5, 76), ("phrase", 1): (67.5, 68), ("phrase", 5): (69, 72)},
    "comb": {("sent", 1): (66, 63), ("sent", 5): (81, 81), ("phrase", 1): (86, 55), ("phrase", 5): (91, 65.5)},
    "c5": {("sent", 1): (58.5, 58), ("sent", 5): (77, 66.5), ("phrase", 1): (78.5, 52), ("phrase", 5): (89.5, 53)},
}
SCORE_IDX = {"logZ": (0, 1), "span_w": (2, 3)}
rng = random.Random(7)


def mean(x):
    return sum(x) / len(x)


def sem(x):
    return stats.sem(x) if len(x) > 1 else float("nan")


def var0(x):
    return len(x) < 2 or max(x) == min(x)


def load(cond, arm):
    return [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(D, f"{cond}_{arm}_p*.json")))]


def acc_of(pairs):
    return sum(1.0 if a > b else 0.5 if a == b else 0.0 for a, b in pairs) / len(pairs)


def accs(cond, arm, score, test, day):
    """per-participant accuracy list. score in logZ, span_w, tp, tpc."""
    P = load(cond, arm if score in ("logZ", "span_w") else "full")
    if not P:
        return []
    out = []
    for p in P:
        if score in SCORE_IDX:
            i, j = SCORE_IDX[score]
            v = p["days"][str(day)][test]
            out.append(acc_of([(r[i], r[j]) for r in v]))
        else:
            out.append(acc_of([tuple(r) for r in p[score][test]]))
    return out


def welch_greater(a, b):
    if var0(a) and var0(b):
        d = mean(a) - mean(b)
        return d, (0.0 if d > 0 else 1.0)
    t, p2 = stats.ttest_ind(a, b, equal_var=False)
    return mean(a) - mean(b), (p2 / 2 if t > 0 else 1 - p2 / 2)


def paired_greater(a, b):
    d = [x - y for x, y in zip(a, b)]
    if var0(d):
        return mean(d), (0.0 if d[0] > 0 else 1.0)
    t, p2 = stats.ttest_1samp(d, 0.0)
    return mean(d), (p2 / 2 if t > 0 else 1 - p2 / 2)


def above_chance(a):
    if var0(a):
        return mean(a), (0.0 if mean(a) > 0.5 else 1.0)
    t, p2 = stats.ttest_1samp(a, 0.5)
    return mean(a), (p2 / 2 if t > 0 else 1 - p2 / 2)


def dd_boot(a1, b1, a2, b2, B=10000):
    """one-sided bootstrap p that (mean a1 - mean b1) <= (mean a2 - mean b2)."""
    obs = (mean(a1) - mean(b1)) - (mean(a2) - mean(b2))
    if all(var0(x) for x in (a1, b1, a2, b2)):
        return obs, (0.0 if obs > 0 else 1.0)
    c = 0
    for _ in range(B):
        r = lambda x: mean([rng.choice(x) for _ in x])
        if (r(a1) - r(b1)) - (r(a2) - r(b2)) <= 0:
            c += 1
    return obs, c / B


def eff(cond, ctrl, arm, score, test, day):
    a, b = accs(cond, arm, score, test, day), accs(ctrl, arm, score, test, day)
    if not a or not b:
        return None
    d, p = welch_greater(a, b)
    return {"d": d, "p": p, "present": d >= MIN and p < .05, "a": a, "b": b}


def verdicts(arm, score, tag):
    E = lambda c, k, test, day: eff(c, k, arm, score, test, day)
    L, R = [], {}

    def add(name, ok, txt):
        if ok is None:
            L.append(f"  [{tag}] {name} n/a (missing data)")
            return
        R[name] = ok
        L.append(f"  [{tag}] {name} {'PASS' if ok else 'FAIL'}: {txt}")

    f = lambda e: f"{e['d'] * 100:+.1f} pts p={e['p']:.3g}"
    e = {(c, t, d): E(c, k, t, d) for c, k in PAIRS for t in ("sent", "phrase") for d in (1, 5)}
    g = lambda c, t, d: e[(c, t, d)]
    if g("opt", "phrase", 1) and g("opt", "phrase", 5):
        add("E1-P", g("opt", "phrase", 1)["present"] and g("opt", "phrase", 5)["present"], f"Day1 {f(g('opt', 'phrase', 1))}; Day5 {f(g('opt', 'phrase', 5))}")
    if g("opt", "sent", 5):
        add("E1-S", g("opt", "sent", 5)["present"], f"Day5 {f(g('opt', 'sent', 5))} (Day1 {f(g('opt', 'sent', 1))}, not scored)")
        d, p = paired_greater(accs("opt", arm, score, "phrase", 5), accs("opt", arm, score, "phrase", 1))
        add("E1-D", p < .05, f"opt Phrase Day5-Day1 {d * 100:+.1f} pts paired p={p:.3g}")
    for c, n in (("rep", "E2-P-rep"), ("mov", "E2-P-mov")):
        if g(c, "phrase", 1):
            add(n, g(c, "phrase", 1)["present"] and g(c, "phrase", 5)["present"], f"Day1 {f(g(c, 'phrase', 1))}; Day5 {f(g(c, 'phrase', 5))}")
    if g("cls", "phrase", 1) and g("rep", "phrase", 5) and g("mov", "phrase", 5):
        ref = (g("rep", "phrase", 5)["d"] + g("mov", "phrase", 5)["d"]) / 2
        s5 = g("cls", "phrase", 5)["d"]
        ok = (not g("cls", "phrase", 1)["present"]) and (not g("cls", "phrase", 5)["present"]) and s5 < 0.5 * ref
        add("E2-P-size", ok, f"Day1 {f(g('cls', 'phrase', 1))}; Day5 {f(g('cls', 'phrase', 5))} vs half of mean(rep, mov) Day5 {0.5 * ref * 100:.1f} pts")
        pooled = [accs(c, arm, score, "sent", 5) for c in ("rep", "mov", "cls", "repc", "movc", "clsc")]
        d, p = welch_greater(pooled[0] + pooled[1] + pooled[2], pooled[3] + pooled[4] + pooled[5])
        add("E2-S", d > 0 and p < .05, f"pooled Day5 Sentence exp-ctrl {d * 100:+.1f} pts p={p:.3g}")
        okd = True
        txt = []
        for c in ("cls", "clsc"):
            d, p = paired_greater(accs(c, arm, score, "phrase", 5), accs(c, arm, score, "phrase", 1))
            okd = okd and p >= .05
            txt.append(f"{c} {d * 100:+.1f} pts p={p:.3g}")
        add("E2-D", okd, "Phrase Day5-Day1: " + "; ".join(txt))
    if g("comb", "phrase", 1):
        add("E3-P", g("comb", "phrase", 1)["present"] and g("comb", "phrase", 5)["present"], f"Day1 {f(g('comb', 'phrase', 1))}; Day5 {f(g('comb', 'phrase', 5))}")
        add("E3-S", (not g("comb", "sent", 1)["present"]) and (not g("comb", "sent", 5)["present"]), f"Day1 {f(g('comb', 'sent', 1))}; Day5 {f(g('comb', 'sent', 5))}")
        if g("opt", "phrase", 1):
            d, p = dd_boot(g("comb", "phrase", 1)["a"], g("comb", "phrase", 1)["b"], g("opt", "phrase", 1)["a"], g("opt", "phrase", 1)["b"])
            add("E3-X", p < .05, f"Day1 Phrase effect Exp3 - Exp1 = {d * 100:+.1f} pts bootstrap p={p:.3g}")
    if g("c5", "phrase", 1):
        add("E4-P", g("c5", "phrase", 1)["present"] and g("c5", "phrase", 5)["present"], f"Day1 {f(g('c5', 'phrase', 1))}; Day5 {f(g('c5', 'phrase', 5))}")
        add("E4-S", (not g("c5", "sent", 1)["present"]) and g("c5", "sent", 5)["present"], f"Day1 {f(g('c5', 'sent', 1))}; Day5 {f(g('c5', 'sent', 5))}")
        ok, txt = True, []
        for d_ in (1, 5):
            m, p = above_chance(g("c5", "phrase", d_)["b"])
            ok = ok and p >= .05
            txt.append(f"Day{d_} ctrl {m * 100:.1f}% p={p:.3g}")
        add("E4-C", ok, "; ".join(txt))
        if g("comb", "sent", 5):
            d, p = dd_boot(g("c5", "sent", 5)["a"], g("c5", "sent", 5)["b"], g("comb", "sent", 5)["a"], g("comb", "sent", 5)["b"])
            add("E4-X", p < .05, f"Day5 Sentence effect Exp4 - Exp3 = {d * 100:+.1f} pts bootstrap p={p:.3g}")
    return L, R


out = ["TN07: Thompson & Newport (2007) Exps 1-4, TRELLIS simulation. Criteria: docs/TN07_PROTOCOL.md section 5 (amendment on M1 noted there).",
       "Primary score logZ/token of the test string, forced choice, accuracy per participant; effects = experimental minus control accuracy; 'present' = one-sided Welch p<.05 and >= 4 points.",
       "Human percent correct is READ FROM FIGURES 1-8 (+-1.5 points, bars; verified values: Exp3 Day5 sentence 81%); only significance tests are verified text.", ""]
for score, arm, lab in (("logZ", "full", "PRIMARY: logZ, full model"), ("logZ", "conceptsoff", "logZ, concepts off (constant logZ: ties)"),
                        ("span_w", "full", "secondary: span_w, full model"), ("span_w", "conceptsoff", "secondary: span_w, concepts off"),
                        ("tp", "full", "baseline: word-bigram TP"), ("tpc", "full", "baseline: oracle class-level TP")):
    out.append(f"=== {lab}: model % correct mean +- SE (N) vs human (read from figure) ===")
    out.append(f"{'condition':22s} {'test':6s} {'day':3s} {'model exp':>16s} {'model ctrl':>16s} {'diff':>7s} | {'human exp':>9s} {'human ctrl':>10s} {'diff':>6s}")
    for c, k in PAIRS:
        for test in ("sent", "phrase"):
            for day in (1, 5):
                a, b = accs(c, arm, score, test, day), accs(k, arm, score, test, day)
                if not a or not b:
                    out.append(f"{NAMES[c]:22s} {test:6s} {day:<3d} missing")
                    continue
                h = HUMAN[c][(test, day)]
                out.append(f"{NAMES[c]:22s} {test:6s} {day:<3d} {mean(a) * 100:6.1f}+-{sem(a) * 100:4.1f} ({len(a):2d}) {mean(b) * 100:6.1f}+-{sem(b) * 100:4.1f} ({len(b):2d}) "
                           f"{(mean(a) - mean(b)) * 100:+7.1f} | {h[0]:9.1f} {h[1]:10.1f} {h[0] - h[1]:+6.1f}")
    out.append("")

out.append("##### PRE-REGISTERED CRITERIA (primary score logZ, full model) #####")
Lf, Rf = verdicts("full", "logZ", "full")
out += Lf
out.append(f"  SUMMARY full model: {sum(Rf.values())} of {len(Rf)} criteria PASS; FAIL: {[k for k, v in Rf.items() if not v]}")
out.append("")
out.append("##### M1: concepts needed for the class-level signature (class size Phrase effect, Day 5) #####")
for score in ("span_w", "logZ"):
    f_, c_ = eff("cls", "clsc", "full", score, "phrase", 5), eff("cls", "clsc", "conceptsoff", score, "phrase", 5)
    if f_ and c_:
        d, p = dd_boot(c_["a"], c_["b"], f_["a"], f_["b"])
        ok = c_["present"] and p < .05
        out.append(f"  M1 [{score}{' (registered amendment)' if score == 'span_w' else ' (fails by construction: constant logZ)'}] {'PASS' if ok else 'FAIL'}: "
                   f"conceptsoff effect {c_['d'] * 100:+.1f} pts (p={c_['p']:.3g}, present={c_['present']}); full {f_['d'] * 100:+.1f} pts; "
                   f"difference of effects {d * 100:+.1f} pts bootstrap p={p:.3g}")
out.append("")
out.append("##### M2 (descriptive): the same criteria for the removal arm and the baselines; a PASS by a baseline is not evidence for concepts or chunks #####")
for score, arm, tag in (("logZ", "conceptsoff", "conceptsoff logZ"), ("span_w", "full", "full span_w"), ("span_w", "conceptsoff", "conceptsoff span_w"),
                        ("tp", "full", "word-bigram TP"), ("tpc", "full", "oracle class TP")):
    L, R = verdicts(arm, score, tag)
    out += L
    out.append(f"  SUMMARY {tag}: {sum(R.values())} of {len(R)} PASS; FAIL: {[k for k, v in R.items() if not v]}")
out.append("")
out.append("NOTES: (1) concepts off returns a constant logZ for every string (documented in the psych_rna13 summary), so its logZ rows are all ties (50%); span_w is its only readout. "
           "(2) Baseline TPs are deterministic given the sentences (zero variance): p = 0 or 1 by convention. "
           "(3) The model has no binary-grouping bias, so control accuracies are not comparable to the human controls; effects are. "
           "(4) Deviations: see docs/TN07_PROTOCOL.md section 6. Exp 5 does not exist.")
txt = "\n".join(out) + "\n"
open(os.path.join(D, "summary.txt"), "w", encoding="utf-8").write(txt)
print(txt)

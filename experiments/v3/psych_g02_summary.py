"""Summary of the G02 simulation: docs/G02_PROTOCOL.md sections 4-6. Usage: psych_g02_summary.py [DIR] -> DIR/summary.txt, summary.json
Criteria use span_w (primary); logZ verdicts, baselines B1 (word-bigram TP) and B2 (exemplar count) use the same criteria and mappings.
Implementation details (not in the protocol): scores are rounded to 12 decimals before the median split so float noise cannot break ties;
zero-variance groups: a t statistic is undefined, so p = 0 if the effect is in the tested direction, else 1 (p = 1 for an exactly null effect)."""
import glob
import json
import math
import os
import sys
from scipy import stats

D_ = sys.argv[1] if len(sys.argv) > 1 else os.path.join("experiments", "v3", "results", "psych_g02")
H1 = {2: (88, 68, 20, 11), 6: (87, 54, 33, 12), 12: (77, 47, 30, 14), 24: (100, 20, 80, 11)}       # trained, untrained, diff, SEM
H1_PERF = {2: 2, 6: 2, 12: 3, 24: 8}
H2 = {3: (6.74, 6.79, -0.04, 0.57), 12: (7.46, 7.12, 0.35, 0.83), 24: (5.23, 7.30, -2.07, 0.40)}
H3 = {2: (81, 78, 3, 8), 6: (80, 69, 11, 5), 12: (80, 44, 36, 14), 24: (100, 20, 80, 11)}
SCORES = ("span_w", "logZ", "b1", "b2")
ARMS = ("full", "conceptsoff")
ALPHA = .05


def mean(x):
    return sum(x) / len(x)


def sem(x):
    return stats.sem(x) if len(x) > 1 else float("nan")


def load(exp, arm):
    return [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(D_, f"e{exp}_{arm}_p*.json")))]


def endorse_D(p, score):
    """returns (D, %endorsed trained, %endorsed untrained)"""
    s = [round(v, 12) for v in p["scores"][score]]
    sv = sorted(s)
    n = len(sv)
    med = sv[n // 2] if n % 2 else (sv[n // 2 - 1] + sv[n // 2]) / 2
    e = [1.0 if v > med else 0.5 if v == med else 0.0 for v in s]
    t = [x for x, ty in zip(e, p["types"]) if ty == "trained"]
    u = [x for x, ty in zip(e, p["types"]) if ty == "untrained"]
    return 100 * (mean(t) - mean(u)), 100 * mean(t), 100 * mean(u)


def infant_diff(p, score):
    s = p["scores"][score]
    t = [x for x, ty in zip(s, p["types"]) if ty == "trained"]
    u = [x for x, ty in zip(s, p["types"]) if ty == "untrained"]
    return mean(t) - mean(u)


def _const(x):
    return len(x) < 2 or all(v == x[0] for v in x)


def welch(a, b, alt):
    """alt: 'greater' (a > b), 'two-sided'"""
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    if _const(a) and _const(b):
        d = a[0] - b[0]
        return 1.0 if d == 0 else (0.0 if (alt == "two-sided" or d > 0) else 1.0)
    return float(stats.ttest_ind(a, b, equal_var=False, alternative=alt).pvalue)


def one_sample(x, alt):
    if _const(x):
        if x[0] == 0:
            return 1.0
        return 0.0 if (alt == "two-sided" or x[0] > 0) else 1.0
    return float(stats.ttest_1samp(x, 0.0, alternative=alt).pvalue)


def by_size(P, f):
    out = {}
    for p in P:
        out.setdefault(p["set_size"], []).append(f(p))
    return out


def crit_adult(P1, P3, score):
    """Exp 1 + follow-up endorsement analysis for one score; returns dict of per-size D lists and criterion results"""
    d1 = by_size(P1, lambda p: endorse_D(p, score))
    d3 = by_size(P3, lambda p: endorse_D(p, score))
    D1 = {k: [x[0] for x in v] for k, v in d1.items()}
    D3 = {k: [x[0] for x in v] for k, v in d3.items()}
    r = {"d1": d1, "d3": d3, "D1": D1, "D3": D3}
    if all(k in D1 for k in (2, 12, 24)):
        p1a = welch(D1[24], D1[12], "greater")
        p1b = one_sample(D1[24], "greater")
        r["G1"] = (mean(D1[24]) > mean(D1[12]) and p1a < ALPHA and p1b < ALPHA, f"mean D24 {mean(D1[24]):.1f} vs D12 {mean(D1[12]):.1f}, Welch one-sided p {p1a:.3g}; D24>0 one-sample p {p1b:.3g}")
        p2 = welch(D1[2], D1[24], "greater")
        r["G2"] = (mean(D1[24]) >= mean(D1[2]) and p2 >= ALPHA, f"mean D24 {mean(D1[24]):.1f} vs D2 {mean(D1[2]):.1f}, one-sided Welch D2>D24 p {p2:.3g}")
    if 24 in D1 and 12 in D3:
        p4 = welch(D1[24], D3[12], "greater")
        r["G4"] = (mean(D1[24]) > mean(D3[12]) and p4 < ALPHA, f"mean D24 (Exp 1) {mean(D1[24]):.1f} vs D12 (follow-up) {mean(D3[12]):.1f}, Welch one-sided p {p4:.3g}")
    return r


def crit_infant(P2, score):
    dd = by_size(P2, lambda p: infant_diff(p, score))
    r = {"diff": dd}
    if all(k in dd for k in (3, 12, 24)):
        p24, p3, p12 = (one_sample(dd[k], "two-sided") for k in (24, 3, 12))
        ab = {k: [abs(x) for x in dd[k]] for k in dd}
        pw = welch(ab[24], ab[12], "two-sided")
        ok = p24 < ALPHA and p3 >= ALPHA and p12 >= ALPHA and abs(mean(dd[24])) > abs(mean(dd[12])) and pw < ALPHA
        r["G3"] = (ok, f"p(24) {p24:.3g} (need <.05), p(3) {p3:.3g}, p(12) {p12:.3g} (need >=.05); |mean diff| 24 {abs(mean(dd[24])):.4g} vs 12 {abs(mean(dd[12])):.4g}, Welch two-sided on |diff| p {pw:.3g}")
    return r


def vd(x):
    return "PASS" if x else "FAIL"


out = ["G02 (Gomez 2002) TRELLIS simulation. Criteria: docs/G02_PROTOCOL.md sections 4-6 (frozen before code). Primary score span_w; logZ/token secondary.",
       "Exp 1: 48 adults (6 per language x set size 2/6/12/24, 432 strings each). Exp 2: 48 infants (8 per language x set size 3/12/24, 48 strings). Follow-up: 36 adults (6 per language x set size 2/6/12, 6 iterations per string; N assumed).",
       "Pipeline check: a 2-participant smoke test (Exp 1, full, p0-p1) was run only to check the pipeline; its output was deleted and nothing was chosen from it.",
       "Human numbers are group means from the paper; the comparison is directional (protocol sec 7.7), not on absolute scale.",
       "Implementation details: scores rounded to 12 decimals before the median split; zero-variance groups: p = 0 if effect in tested direction, 1 if null.",
       ""]
J = {}
R = {}      # (arm, score) -> dict(adult=..., infant=...)
N_ = {}
for arm in ARMS:
    P1, P2, P3 = load(1, arm), load(2, arm), load(3, arm)
    N_[arm] = (len(P1), len(P2), len(P3))
    for sc in SCORES:
        R[(arm, sc)] = {"adult": crit_adult(P1, P3, sc) if P1 else {"D1": {}, "D3": {}, "d1": {}, "d3": {}},
                        "infant": crit_infant(P2, sc) if P2 else {"diff": {}}}
out.append("N loaded per arm (Exp1, Exp2, follow-up): " + ", ".join(f"{a} {N_[a]}" for a in ARMS) + " (expected 48, 48, 36)")
out.append("")


def table_adult(arm, sc, which):
    r = R[(arm, sc)]["adult"]
    d = r["d1" if which == 1 else "d3"]
    H = H1 if which == 1 else H3
    lines = []
    for k in sorted(d):
        v = d[k]
        D = [x[0] for x in v]
        perf = sum(1 for x in D if x >= 100 - 1e-9)
        h = H[k]
        lines.append(f"    set {k:>2}: model trained {mean([x[1] for x in v]):5.1f}% untrained {mean([x[2] for x in v]):5.1f}% D {mean(D):6.1f} (SEM {sem(D):.1f}), perfect {perf}/{len(D)}"
                     f"   | human trained {h[0]}% untrained {h[1]}% D {h[2]}" + (f" (SEM {h[3]})" if which == 1 else f" (SEM {h[3]})") + (f", perfect {H1_PERF[k]}/12" if which == 1 else ""))
    ks = [k for k in sorted(d) for _ in d[k]]
    Ds = [x[0] for k in sorted(d) for x in d[k]]
    if len(set(Ds)) > 1:
        rho = stats.spearmanr(ks, Ds)[0]
        lines.append(f"    Spearman rho(D, set size) = {rho:.3f}")
    else:
        lines.append("    Spearman rho(D, set size) undefined (D constant)")
    return lines


def table_infant(arm, sc):
    dd = R[(arm, sc)]["infant"]["diff"]
    lines = []
    for k in sorted(dd):
        v = dd[k]
        h = H2[k]
        lines.append(f"    set {k:>2}: model diff (trained-untrained) {mean(v):+.4f} (SEM {sem(v):.4f}), trained>untrained in {sum(1 for x in v if x > 0)}/{len(v)}, "
                     f"one-sample two-sided p {one_sample(v, 'two-sided'):.3g}   | human listening trained {h[0]} untrained {h[1]} diff {h[2]:+.2f} (SEM {h[3]}) s")
    return lines


for arm in ARMS:
    for sc in SCORES:
        tag = {"span_w": "span_w (PRIMARY)", "logZ": "logZ/token (secondary)", "b1": "B1 word-bigram TP baseline", "b2": "B2 exemplar-count baseline"}[sc]
        out.append(f"##### arm {arm}, score {tag} #####")
        out.append("  Exp 1 adults:")
        out += table_adult(arm, sc, 1)
        out.append("  Exp 2 infants:")
        out += table_infant(arm, sc)
        out.append("  Follow-up adults (equal exposure per string):")
        out += table_adult(arm, sc, 3)
        out.append("")

out.append("##### PRE-REGISTERED CRITERIA #####")
V = {}
for arm in ARMS:
    for sc in SCORES:
        a, i = R[(arm, sc)]["adult"], R[(arm, sc)]["infant"]
        for g in ("G1", "G2", "G3", "G4"):
            src = i if g == "G3" else a
            V[(arm, sc, g)] = src.get(g)
for g, desc in (("G1", "Exp 1 abrupt rise 12 -> 24"), ("G2", "Exp 1 no small-set advantage (D24 >= D2)"), ("G3", "Exp 2 discrimination only at 24"), ("G4", "follow-up: D24 (Exp 1) > D12 (follow-up)")):
    out.append(f"  {g} ({desc}):")
    for arm in ARMS:
        for sc in SCORES:
            v = V[(arm, sc, g)]
            if v is None:
                out.append(f"    {arm:<11} {sc:<7}: no results")
            else:
                out.append(f"    {arm:<11} {sc:<7}: {vd(v[0])}  {v[1]}")
out.append("")
out.append("C1 (concepts needed; span_w) and baseline flags")
for g in ("G1", "G2", "G3", "G4"):
    f, c = V[("full", "span_w", g)], V[("conceptsoff", "span_w", g)]
    if f is None or c is None:
        out.append(f"  {g}: incomplete")
        continue
    cls = "concepts needed" if f[0] and not c[0] else "chunks suffice" if f[0] and c[0] else "neither"
    flags = [n for n, s in (("B1", "b1"), ("B2", "b2")) if V[("full", s, g)] and V[("full", s, g)][0]]
    out.append(f"  {g}: full {vd(f[0])}, conceptsoff {vd(c[0])} -> {cls}" + (f"; baseline flag: also passed by {', '.join(flags)} (not evidence for chunks/concepts beyond that baseline)" if flags else "; no baseline passes"))
out.append("  (logZ, for reference: " + "; ".join(f"{g} full {vd(V[('full', 'logZ', g)][0]) if V[('full', 'logZ', g)] else 'n/a'} / conceptsoff {vd(V[('conceptsoff', 'logZ', g)][0]) if V[('conceptsoff', 'logZ', g)] else 'n/a'}" for g in ("G1", "G2", "G3", "G4")) + ")")
out.append("")
out.append("Verdicts are mechanical per protocol sec 6; any reading beyond them is post hoc.")
txt = "\n".join(out) + "\n"
open(os.path.join(D_, "summary.txt"), "w", encoding="utf-8").write(txt)
js = {"N": N_, "verdicts": {f"{a}/{s}/{g}": (None if v is None else {"pass": bool(v[0]), "detail": v[1]}) for (a, s, g), v in V.items()},
      "D": {f"{a}/{s}": {"exp1": {k: v for k, v in R[(a, s)]["adult"]["D1"].items()}, "followup": {k: v for k, v in R[(a, s)]["adult"]["D3"].items()},
                         "exp2_diff": R[(a, s)]["infant"]["diff"]} for a in ARMS for s in SCORES}}
json.dump(js, open(os.path.join(D_, "summary.json"), "w", encoding="utf-8"))
print(txt)

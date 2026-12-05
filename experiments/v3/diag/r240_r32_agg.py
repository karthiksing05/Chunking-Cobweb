"""R32 aggregator (registration: r240_concept_chunks.md "R32 registration").  usage (compute node): r240_r32_agg.py dev | confirm <cell>
dev: dev seeds 13/17/19, 8 cells; E1 (g2 intrinsic consistency, k=8/32), E2 (g2 generation), E3 (g1 parse recall/F1 + g1 generation sem share), E4 (G02 Exp 1),
     E5 (report only); criteria P1, G1, G2, S1 exactly as registered (cell X vs CU-N0, 3-seed means; P1 also > 0 on every seed) -> r32/summary_dev.txt / .json
confirm: seeds 641/643/647/653/659/661, the selected <cell> and CU-N0, E1/E2/E3; P1 as a paired t(5) 95% CI excluding 0 at both k + guards -> summary_confirm.txt
Reused: r240_r22_agg_b.cell_stats / train_of (E2/E3 generation scoring, as r240_r22b_agg.py), psych_g02_summary's endorse_D / welch / one_sample (copied: that file is a script),
r235_consist_table's F1 (E5 C3)."""
import glob
import itertools
import json
import math
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MODE = sys.argv[1]
_argv = sys.argv
sys.argv = ["x", "dev"]
import r240_r22_agg_b as A  # noqa: E402
sys.argv = _argv
import r240_r32_arms as ARMS  # noqa: E402

R = "experiments/v3/results/story_gen/r240/r32"
DEV, TEST = (13, 17, 19), (641, 643, 647, 653, 659, 661)
REF = "CU-N0"


def mean(x):
    return sum(x) / len(x)


def tci(d):
    m = mean(d)
    if len(d) < 2:
        return m, float("nan")
    return m, stats.t.ppf(0.975, len(d) - 1) * stats.sem(d)


def gen_stats(gr, cell, s):
    d = "%s/gen/%s_%s_s%d_n1000" % (R, gr, cell, s)
    p = "%s/story_s%d_n1000_arm0.jsonl" % (d, s)
    if not os.path.exists(d + "/.done") or not os.path.exists(p):
        return None
    tr, T, _, _, _ = A.train_of(gr, s, 1000)
    u = {}
    for x in list(open(p, encoding="utf-8"))[1:]:
        g = json.loads(x).get("gen")
        if g and 3 <= len(g.split()) <= A.HI[gr] and tuple(g.split()) not in T:
            u[g] = tuple(A.GM[gr].judge(g.split()))
    return A.cell_stats(gr, s, 1000, u)


def jl(p):
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def load(cells, seeds):
    D = {}
    for c in cells:
        for s in seeds:
            e1 = jl("%s/e1_%s_s%d.json" % (R, c, s))
            pa = jl("%s/parse_%s_s%d.json" % (R, c, s))
            g2, g1 = gen_stats("g2", c, s), gen_stats("g1", c, s)
            D[(c, s)] = {"e1": e1, "parse": pa, "g2": g2, "g1": g1}
    return D


def vals(D, c, seeds, f):
    out = []
    for s in seeds:
        try:
            v = f(D[(c, s)])
        except (TypeError, KeyError):
            v = None
        out.append(v)
    return out


F = {"e1_8": lambda d: d["e1"]["E1"]["8"]["syn_share"], "e1_32": lambda d: d["e1"]["E1"]["32"]["syn_share"],
     "e1_8ns": lambda d: d["e1"]["E1"]["8"]["syn_new_structure_count"], "e1_32ns": lambda d: d["e1"]["E1"]["32"]["syn_new_structure_count"],
     "e2_syn": lambda d: d["g2"]["syn_share"], "e2_new": lambda d: d["g2"]["distinct_new"],
     "e3_rec": lambda d: d["parse"]["recall"], "e3_f1": lambda d: d["parse"]["micro_F1"],
     "e3_sem": lambda d: d["g1"]["sem_share"], "e3_gsyn": lambda d: d["g1"]["syn_share"], "e3_gnew": lambda d: d["g1"]["distinct_new"],
     "e5_C1": lambda d: d["e1"]["E5"]["C1"], "e5_C2": lambda d: d["e1"]["E5"]["C2"], "e5_C23": lambda d: d["e1"]["E5"]["C2_3"],
     "e5_rec": lambda d: d["e1"]["E5"]["recall"], "e5_F1": lambda d: d["e1"]["E5"]["F1"]}


def ok(v):
    return all(x is not None for x in v)


def m_(v):
    return mean(v) if ok(v) else None


def fm(x, w=3):
    return "n/a" if x is None else ("%.*f" % (w, x))


def fl(v, w=3):
    return " ".join("n/a" if x is None else "%.*f" % (w, x) for x in v)


# ---------------------------------------------------------------- psych (copied from psych_g02_summary.py: endorse_D, welch, one_sample)
def endorse_D(p, score):
    s = [round(v, 12) for v in p["scores"][score]]
    sv = sorted(s)
    n = len(sv)
    med = sv[n // 2] if n % 2 else (sv[n // 2 - 1] + sv[n // 2]) / 2
    e = [1.0 if v > med else 0.5 if v == med else 0.0 for v in s]
    t = [x for x, ty in zip(e, p["types"]) if ty == "trained"]
    u = [x for x, ty in zip(e, p["types"]) if ty == "untrained"]
    return 100 * (mean(t) - mean(u)), 100 * mean(t), 100 * mean(u)


def _const(x):
    return len(x) < 2 or all(v == x[0] for v in x)


def welch_g(a, b):
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    if _const(a) and _const(b):
        return 0.0 if a[0] > b[0] else 1.0
    return float(stats.ttest_ind(a, b, equal_var=False, alternative="greater").pvalue)


def one_g(x):
    if _const(x):
        return 0.0 if x[0] > 0 else 1.0
    return float(stats.ttest_1samp(x, 0.0, alternative="greater").pvalue)


def psych(cell):
    P = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob("%s/psych/%s/e1_full_p*.json" % (R, cell)))]
    r = {"n": len(P)}
    for sc in ("span_w", "logZ"):
        by = {}
        for p in P:
            by.setdefault(p["set_size"], []).append(endorse_D(p, sc))
        r[sc] = {k: {"D": mean([x[0] for x in v]), "trained": mean([x[1] for x in v]), "untrained": mean([x[2] for x in v]), "n": len(v)} for k, v in sorted(by.items())}
        if sc == "logZ" and 24 in by:
            # S1: logZ D at set size 24 > 0: one-sided Welch of per-participant trained % vs untrained % (primary reading); one-sample t on D reported too
            r["S1_p_welch"] = welch_g([x[1] for x in by[24]], [x[2] for x in by[24]])
            r["S1_p_onesample"] = one_g([x[0] for x in by[24]])
            r["S1"] = r["S1_p_welch"] < .05 and mean([x[0] for x in by[24]]) > 0
    return r


# ---------------------------------------------------------------- main
def dev():
    cells = ARMS.CELLS
    D = load(cells, DEV)
    L = ["R32 DEV summary (seeds %s; n=1000; reference %s).  Criteria exactly as registered (r240_concept_chunks.md, R32 registration)." % (list(DEV), REF), ""]
    res = {"cells": {}}
    L.append("E1 = g2 intrinsic consistency: syntactically consistent share of 2,000 substitution draws (per seed values 13 17 19); ns = syn-consistent new-structure count")
    L.append("%-8s %-9s %-24s %-9s %-24s %s" % ("cell", "E1 k=8", "per seed", "E1 k=32", "per seed", "ns(k8/k32) mean"))
    for c in cells:
        v8, v32 = (vals(D, c, DEV, F[k]) for k in ("e1_8", "e1_32"))
        n8, n32 = (vals(D, c, DEV, F[k]) for k in ("e1_8ns", "e1_32ns"))
        L.append("%-8s %-9s %-24s %-9s %-24s %s/%s" % (c, fm(m_(v8)), fl(v8), fm(m_(v32)), fl(v32), fm(m_(n8), 1), fm(m_(n32), 1)))
    L += ["", "E2 = g2 generation (1,600 attempts): syn share of distinct new, distinct new count.  E3 = g1: parse recall / micro-F1 (500 held-out), generation sem share among syn-consistent new, syn share, distinct new."]
    L.append("%-8s %-8s %-9s | %-7s %-7s | %-8s %-8s %-8s" % ("cell", "E2 syn", "E2 new", "E3 rec", "E3 F1", "E3 sem", "g1 syn", "g1 new"))
    for c in cells:
        L.append("%-8s %-8s %-9s | %-7s %-7s | %-8s %-8s %-8s" % (c, fm(m_(vals(D, c, DEV, F["e2_syn"]))), fm(m_(vals(D, c, DEV, F["e2_new"])), 1), fm(m_(vals(D, c, DEV, F["e3_rec"]))),
                                                                  fm(m_(vals(D, c, DEV, F["e3_f1"]))), fm(m_(vals(D, c, DEV, F["e3_sem"]))), fm(m_(vals(D, c, DEV, F["e3_gsyn"]))),
                                                                  fm(m_(vals(D, c, DEV, F["e3_gnew"])), 1)))
    # E4
    PS = {c: psych(c) for c in cells}
    L += ["", "E4 = G02 Exp 1 (48 simulated adults per cell): D by set size (median-split endorsement, trained% - untrained%); S1 = logZ D(24) > 0, one-sided Welch trained vs untrained"]
    for sc in ("span_w", "logZ"):
        L.append("  %s D: %-8s %s" % (sc, "cell", "set 2 / 6 / 12 / 24   (participants)"))
        for c in cells:
            r = PS[c]
            L.append("      %-8s %s   (%d)" % (c, " / ".join(("%6.1f" % r[sc][k]["D"]) if k in r[sc] else "   n/a" for k in (2, 6, 12, 24)), r["n"]))
    L.append("  S1 (logZ D24 > 0; Welch p; one-sample p on D):")
    for c in cells:
        r = PS[c]
        L.append("      %-8s %s  p_welch %s  p_onesample %s" % (c, ("PASS" if r.get("S1") else "FAIL") if "S1" in r else "n/a", fm(r.get("S1_p_welch"), 4), fm(r.get("S1_p_onesample"), 4)))
    # E5
    L += ["", "E5 (report only; g2, n=1000, set A 500 held-out): C1 pattern consistency, C2 span consistency, C2(>=3), gold recall, F1; C3 = mean bracket F1 between the cell's trees on shared set B across the dev-seed pairs"]
    import r235_consist_table as T5
    for c in cells:
        B = [D[(c, s)]["e1"]["E5"]["B_trees"] if D[(c, s)]["e1"] else None for s in DEV]
        pr = [T5.f1(T5.fs(B[i]), T5.fs(B[j])) for i, j in itertools.combinations(range(len(DEV)), 2) if B[i] and B[j]]
        L.append("  %-8s C1 %s C2 %s C2(>=3) %s recall %s F1 %s C3 %s" % (c, fm(m_(vals(D, c, DEV, F["e5_C1"]))), fm(m_(vals(D, c, DEV, F["e5_C2"]))), fm(m_(vals(D, c, DEV, F["e5_C23"]))),
                                                                        fm(m_(vals(D, c, DEV, F["e5_rec"]))), fm(m_(vals(D, c, DEV, F["e5_F1"]))), fm(mean(pr) if pr else None)))
    # criteria
    L += ["", "CRITERIA vs %s (3-seed means)" % REF]
    ref = {k: vals(D, REF, DEV, F[k]) for k in F}
    passed = []
    for c in cells:
        if c == REF:
            continue
        x = {k: vals(D, c, DEV, F[k]) for k in F}
        if not (ok(ref["e1_8"]) and ok(x["e1_8"]) and ok(x["e1_32"]) and ok(ref["e1_32"])):
            L.append("  %-8s P1 n/a (E1 missing)" % c)
            continue
        d8 = [a - b for a, b in zip(x["e1_8"], ref["e1_8"])]
        d32 = [a - b for a, b in zip(x["e1_32"], ref["e1_32"])]
        P1 = mean(d8) >= .03 and mean(d32) >= .03 and all(v > 0 for v in d8) and all(v > 0 for v in d32)
        g1 = g2 = None
        if ok(x["e2_syn"]) and ok(ref["e2_syn"]):
            g1 = mean(x["e2_syn"]) >= mean(ref["e2_syn"]) - .03 and mean(x["e2_new"]) >= 0.8 * mean(ref["e2_new"])
        if ok(x["e3_rec"]) and ok(ref["e3_rec"]) and ok(x["e3_sem"]) and ok(ref["e3_sem"]):
            g2 = mean(x["e3_rec"]) >= mean(ref["e3_rec"]) - .03 and mean(x["e3_sem"]) >= mean(ref["e3_sem"]) - .03
        gain = (mean(d8) + mean(d32)) / 2
        allp = bool(P1 and g1 and g2)
        if allp:
            passed.append((gain, c))
        L.append("  %-8s E1 gain k8 %+.3f (per seed %s) k32 %+.3f (per seed %s) -> P1 %s | G1 %s (syn %+.3f, new x%.2f) | G2 %s (recall %+.3f, sem %+.3f) | S1 %s%s" % (
            c, mean(d8), " ".join("%+.3f" % v for v in d8), mean(d32), " ".join("%+.3f" % v for v in d32), "PASS" if P1 else "FAIL",
            {True: "PASS", False: "FAIL", None: "n/a"}[g1], mean(x["e2_syn"]) - mean(ref["e2_syn"]) if g1 is not None else float("nan"),
            mean(x["e2_new"]) / mean(ref["e2_new"]) if g1 is not None else float("nan"), {True: "PASS", False: "FAIL", None: "n/a"}[g2],
            mean(x["e3_rec"]) - mean(ref["e3_rec"]) if g2 is not None else float("nan"), mean(x["e3_sem"]) - mean(ref["e3_sem"]) if g2 is not None else float("nan"),
            ("PASS" if PS[c].get("S1") else "FAIL") if "S1" in PS[c] else "n/a", "  <- passes P1 + both guards" if allp else ""))
        res["cells"][c] = {"P1": bool(P1), "G1": g1, "G2": g2, "gain": gain}
    sel = max(passed)[1] if passed else None
    L += ["", "SELECTION: " + (("%s (largest mean E1 gain %+.3f among %d cell(s) passing P1 + G1 + G2)" % (sel, max(passed)[0], len(passed))) if sel else "no dev cell passes P1 and both guards -> stop after dev")]
    res["selected"] = sel
    open("%s/summary_dev.txt" % R, "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(res, open("%s/summary_dev.json" % R, "w", encoding="utf-8"))
    print("\n".join(L))


def confirm(cell):
    D = load([cell, REF], TEST)
    L = ["R32 CONFIRMATION (seeds %s; cell %s vs %s).  P1 = paired t(5) 95%% CI of the E1 syn-share difference excludes 0 (positive) at both k; guards on the 6-seed means." % (list(TEST), cell, REF), ""]
    ref = {k: vals(D, REF, TEST, F[k]) for k in F}
    x = {k: vals(D, cell, TEST, F[k]) for k in F}
    for lab, k in (("E1 k=8 syn share", "e1_8"), ("E1 k=32 syn share", "e1_32"), ("E2 g2 syn share", "e2_syn"), ("E2 g2 distinct new", "e2_new"), ("E3 g1 parse recall", "e3_rec"),
                   ("E3 g1 parse F1", "e3_f1"), ("E3 g1 sem share", "e3_sem")):
        L.append("%-20s %s: %s | %s: %s | ref per seed %s | cell per seed %s" % (lab, cell, fm(m_(x[k])), REF, fm(m_(ref[k])), fl(ref[k]), fl(x[k])))
    L.append("")
    ci = {}
    for k in ("e1_8", "e1_32"):
        if ok(x[k]) and ok(ref[k]):
            d = [a - b for a, b in zip(x[k], ref[k])]
            m, h = tci(d)
            ci[k] = (m, h, m - h > 0)
            L.append("P1 %s: diff %+.4f +-%.4f, CI [%+.4f, %+.4f], t=%.2f per seed %s -> %s" % (k, m, h, m - h, m + h, m / (h / stats.t.ppf(.975, len(d) - 1)) if h else float("nan"),
                                                                                        " ".join("%+.3f" % v for v in d), "CI excludes 0" if m - h > 0 else "CI includes 0"))
    p1 = len(ci) == 2 and all(v[2] for v in ci.values())
    g1 = g2 = None
    if ok(x["e2_syn"]) and ok(ref["e2_syn"]):
        g1 = mean(x["e2_syn"]) >= mean(ref["e2_syn"]) - .03 and mean(x["e2_new"]) >= 0.8 * mean(ref["e2_new"])
    if ok(x["e3_rec"]) and ok(ref["e3_rec"]) and ok(x["e3_sem"]) and ok(ref["e3_sem"]):
        g2 = mean(x["e3_rec"]) >= mean(ref["e3_rec"]) - .03 and mean(x["e3_sem"]) >= mean(ref["e3_sem"]) - .03
    L.append("P1 %s | G1 %s | G2 %s" % ("PASS" if p1 else "FAIL", g1, g2))
    L.append("CONFIRMED (\"SNML makes TRELLIS better\")" if (p1 and g1 and g2) else "NOT CONFIRMED")
    open("%s/summary_confirm.txt" % R, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    dev() if MODE == "dev" else confirm(sys.argv[2])

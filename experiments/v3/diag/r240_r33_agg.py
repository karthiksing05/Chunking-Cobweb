"""R33 aggregator (registration: r240_concept_chunks.md "R33 REGISTRATION").  usage (compute node): r240_r33_agg.py
Reuses r240_r32_agg (gen_stats, endorse_D, welch_g, one_g, psych) with its root pointed at r33.  Criteria exactly as registered."""
import glob, json, os, sys
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_a = sys.argv
sys.argv = ["x", "none"]
import r240_r32_agg as G  # noqa: E402
sys.argv = _a
R = "experiments/v3/results/story_gen/r240/r33"
G.R = R
SEEDS = (641, 643, 647, 653, 659, 661)
CELLS = ["CU-N0", "CUx-N0", "SN-N0", "SNp-N0"]
SN = ["SN-N0", "SNp-N0"]
T95 = stats.t.ppf(.975, 5)
mean = lambda x: sum(x) / len(x)


def ci(d, tq):
    m = mean(d)
    h = tq * stats.sem(d)
    return m, m - h, m + h


G1 = {(c, s): G.gen_stats("g1", c, s) for c in CELLS for s in SEEDS}
G2 = {(c, s): G.gen_stats("g2", c, s) for c in CELLS for s in SEEDS}
miss = [k for k, v in list(G1.items()) + list(G2.items()) if v is None]
L = ["R33 summary (held-out seeds %s; n=1000; g1 / g2 generation, 1,600 attempts).  Criteria exactly as registered (r240_concept_chunks.md, R33 REGISTRATION)." % list(SEEDS), ""]
if miss:
    L.append("MISSING generation cells: %s" % miss)
res = {"H1": {}, "H2": {}}
g = lambda D, c, k: [D[(c, s)][k] for s in SEEDS]
L.append("g1 per seed (seeds %s)" % " ".join(map(str, SEEDS)))
for k, lab in (("sem_share", "sem share"), ("syn_share", "syn share"), ("distinct_new", "distinct new"), ("sem", "n both syn+sem consistent"), ("syn_sem", "n syn-consistent (syn+sem)")):
    for c in CELLS:
        v = g(G1, c, k)
        L.append("  g1 %-26s %-7s mean %s | %s" % (lab, c, ("%.4f" % mean(v)) if k.endswith("share") else ("%.1f" % mean(v)), " ".join(("%.4f" % x) if k.endswith("share") else ("%d" % x) for x in v)))
L.append("")
L.append("H1: g1 sem share among distinct new syn-consistent sentences; paired gains, central 97.5%% t(5) CIs (Bonferroni over 2 SNML cells; t quantile %.3f)" % stats.t.ppf(1 - .025 / 2, 5))
TQ_H1 = stats.t.ppf(1 - .025 / 2, 5)
for X in SN:
    r = {}
    for ref in ("CU-N0", "CUx-N0"):
        d = [a - b for a, b in zip(g(G1, X, "sem_share"), g(G1, ref, "sem_share"))]
        m, lo, hi = ci(d, TQ_H1)
        r[ref] = {"gain": m, "lo": lo, "hi": hi, "per_seed": d, "pass": lo > 0}
        L.append("  %-7s vs %-7s gain %+.4f CI97.5 [%+.4f, %+.4f] per seed %s -> %s" % (X, ref, m, lo, hi, " ".join("%+.3f" % v for v in d), "excludes 0 above" if lo > 0 else "does not exclude 0"))
    h1 = all(v["pass"] for v in r.values())
    cost = {}
    for k, lab in (("syn_share", "g1 syn share"), ("distinct_new", "distinct new"), ("sem", "n both syn+sem consistent"), ("syn_sem", "n syn-consistent")):
        d = [a - b for a, b in zip(g(G1, X, k), g(G1, "CU-N0", k))]
        m, lo, hi = ci(d, T95)
        cost[k] = {"diff": m, "lo": lo, "hi": hi, "per_seed": d}
        L.append("    cost vs CU-N0 %-26s diff %+.4f 95%% CI [%+.4f, %+.4f]" % (lab, m, lo, hi))
    synfall = -cost["syn_share"]["diff"] > .03
    newratio = mean(g(G1, X, "distinct_new")) / mean(g(G1, "CU-N0", "distinct_new"))
    trade = synfall or newratio < 0.8
    word = ("FAIL" if not h1 else ("PASS as TRADE-OFF (higher semantic consistency at lower syntactic share / novelty)" if trade else "PASS"))
    L.append("    mean syn-share change vs CU-N0 %+.4f (fall > .03: %s); distinct new ratio %.3f (< 0.8: %s) -> H1 %s" % (cost["syn_share"]["diff"], synfall, newratio, newratio < .8, word))
    res["H1"][X] = {"vs": r, "cost": cost, "pass": h1, "trade_off": trade, "new_ratio": newratio, "verdict": word}
L += ["", "g2 generation (report only): syn share / sem share among syn-consistent / distinct new, per seed"]
for c in CELLS:
    s1, s2, s3 = g(G2, c, "syn_share"), g(G2, c, "sem_share"), g(G2, c, "distinct_new")
    L.append("  %-7s g2 syn %.4f (%s) | g2 sem share %.4f (%s) | distinct new %.1f" % (c, mean(s1), " ".join("%.3f" % x for x in s1), mean(s2), " ".join("%.3f" % x for x in s2), mean(s3)))
res["g2"] = {c: {"syn": g(G2, c, "syn_share"), "sem": g(G2, c, "sem_share"), "new": g(G2, c, "distinct_new")} for c in CELLS}
# ---- H2
PS = {c: G.psych(c) for c in CELLS}
L += ["", "H2: G02 Exp 1 arm full, participants 48-95 (per cell n shown); D = trained% - untrained% (median-split endorsement) by set size"]
for sc in ("logZ", "span_w"):
    L.append("  %s D: cell  set 2 / 6 / 12 / 24   (n)" % sc)
    for c in CELLS:
        r = PS[c]
        L.append("      %-7s %s   (%d)" % (c, " / ".join(("%6.1f" % r[sc][k]["D"]) if k in r[sc] else "   n/a" for k in (2, 6, 12, 24)), r["n"]))
L.append("  H2: logZ D(24) > 0, one-sided Welch trained vs untrained per-participant endorsement, p < .025 required for SNML cells")
for c in CELLS:
    r = PS[c]
    p = r.get("S1_p_welch")
    st = ("PASS" if (p is not None and p < .025 and r["logZ"][24]["D"] > 0) else "FAIL") if c in SN else ("p<.025" if p is not None and p < .025 else "p>=.025")
    L.append("      %-7s logZ D24 %.1f  p_welch %.4g  -> %s%s" % (c, r["logZ"][24]["D"], p, st, "" if c in SN else "  (reported only)"))
    res["H2"][c] = {"logZ_D": {str(k): v["D"] for k, v in r["logZ"].items()}, "span_w_D": {str(k): v["D"] for k, v in r["span_w"].items()}, "p_welch_24": p, "verdict": st, "n": r["n"]}
L.append("  S2 (report only): D(24) - D(2) > 0, one-sided Welch on per-participant D")
for sc in ("logZ", "span_w"):
    for c in CELLS:
        P = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob("%s/psych/%s/e1_full_p*.json" % (R, c)))]
        by = {}
        for p in P:
            by.setdefault(p["set_size"], []).append(G.endorse_D(p, sc)[0])
        a, b = by.get(24, []), by.get(2, [])
        if len(a) > 1 and len(b) > 1:
            pv = float(stats.ttest_ind(a, b, equal_var=False, alternative="greater").pvalue) if (np.std(a) + np.std(b)) > 0 else (0.0 if mean(a) > mean(b) else 1.0)
            L.append("      %-6s %-7s D24-D2 = %+.1f  p_welch %.4g" % (sc, c, mean(a) - mean(b), pv))
            res["H2"][c]["S2_" + sc] = {"diff": mean(a) - mean(b), "p": pv}
# ---- mechanism
L += ["", "Mechanism (report only): stored 3-word chunks; distinct part-names (context-tree path of the first-/last-position word) per participant, mean over participants"]
for c in CELLS:
    f = "%s/mech/%s.json" % (R, c)
    if not os.path.exists(f):
        L.append("  %-7s n/a (no mech file)" % c)
        continue
    rows = json.load(open(f, encoding="utf-8"))["rows"]
    for k in (2, 24):
        rr = [x for x in rows if x["set_size"] == k]
        if rr:
            L.append("  %-7s set %-2d (n=%d) 3-word records %.1f | first-pos names %.1f (per word %s) | last-pos names %.1f (per word %s) | depth-1 first %.1f last %.1f" % (
                c, k, len(rr), mean([x["n3_records"] for x in rr]), mean([x["first_names_total"] for x in rr]), "/".join("%.1f" % mean([sum(x["first_names_per_word"].values()) / max(1, len(x["first_names_per_word"])) for x in rr]) for _ in [0]),
                mean([x["last_names_total"] for x in rr]), "/".join("%.1f" % mean([sum(x["last_names_per_word"].values()) / max(1, len(x["last_names_per_word"])) for x in rr]) for _ in [0]),
                mean([x["first_names_total_d1"] for x in rr]), mean([x["last_names_total_d1"] for x in rr])))
open("%s/summary.txt" % R, "w", encoding="utf-8").write("\n".join(L) + "\n")
json.dump(res, open("%s/summary.json" % R, "w", encoding="utf-8"), default=float)
print("\n".join(L))

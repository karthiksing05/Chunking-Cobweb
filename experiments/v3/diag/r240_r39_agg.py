"""R39 aggregator (registration: r240_concept_chunks.md "R39 REGISTRATION"). Run on a compute node (scipy).
-> results/story_gen/r240/r39/summary.txt / summary.json
Exp 1 references (not rerun): CU-N0 (R35; naming from R34 decomp participants), CUpath-N0 / CUleaf-N0 / SNF-N0 (R38).
Operationalisations (stated, not registered text): see the header lines written into summary.txt."""
import glob, json, os
from collections import defaultdict
import numpy as np
from scipy import stats

BASE = "experiments/v3/results/story_gen/r240"
R39, R38, R35, R34 = BASE + "/r39", BASE + "/r38", BASE + "/r35", BASE + "/r34/psych"
NEW = ["CUg-N0", "CUga-N0", "CUpa-N0", "CUla-N0", "SNa-N0"]
REFS = {"CU-N0": R35, "CUpath-N0": R38, "CUleaf-N0": R38, "SNF-N0": R38}
READ = {"CUg-N0": ["A1", "Am1"], "CUga-N0": ["Am1"], "CUpa-N0": ["Am1"], "CUla-N0": ["Am1"], "SNa-N0": ["Am1"]}
for r in REFS:
    READ[r] = ["A1", "Am1"]
SIZES = {1: (2, 6, 12, 24), 2: (3, 12, 24), 3: (2, 6, 12)}
EXPN = {1: "Exp 1 (adults, X* items primary; trained-X reported)", 2: "Exp 2 (infant design, protocol participants 0-47, held-out)", 3: "Exp 3 (follow-up, protocol participants 0-35, held-out)"}
# fixed naming ids: first 4 participants (2 per language) of each set size
NAMEIDS = {1: {2: (48, 49, 56, 57), 6: (50, 51, 58, 59), 12: (52, 53, 60, 61), 24: (54, 55, 62, 63)},
           2: {3: (0, 1, 6, 7), 12: (2, 3, 8, 9), 24: (4, 5, 10, 11)},
           3: {2: (0, 1, 6, 7), 6: (2, 3, 8, 9), 12: (4, 5, 10, 11)}}
FLOOR, ALPHA = 0.02, 0.025
mean = lambda x: sum(x) / len(x)


def const(x):
    return len(x) < 2 or all(v == x[0] for v in x)


def one_p(x):
    if len(x) < 2:
        return float("nan"), float("nan")
    if const(x):
        return float("nan"), (0.0 if x[0] > 0 else 1.0)
    t = stats.ttest_1samp(x, 0.0, alternative="greater")
    return float(t.statistic), float(t.pvalue)


def welch_g(a, b):
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    if const(a) and const(b):
        return 0.0 if a[0] > b[0] else 1.0
    return float(stats.ttest_ind(a, b, equal_var=False, alternative="greater").pvalue)


def sep_auc(z):
    t = [v for ty, v in zip(z["types"], z["logZ"]) if ty == "trained"]
    u = [v for ty, v in zip(z["types"], z["logZ"]) if ty == "untrained"]
    return mean(t) - mean(u), mean([1.0 if a > b else 0.5 if a == b else 0.0 for a in t for b in u])


def endorse_D(z):
    s = [round(v, 12) for v in z["logZ"]]
    sv = sorted(s)
    n = len(sv)
    med = sv[n // 2] if n % 2 else (sv[n // 2 - 1] + sv[n // 2]) / 2
    e = [1.0 if v > med else 0.5 if v == med else 0.0 for v in s]
    t = [x for x, ty in zip(e, z["types"]) if ty == "trained"]
    u = [x for x, ty in zip(e, z["types"]) if ty == "untrained"]
    return 100 * (mean(t) - mean(u))


def load():
    P = {}
    for e in (1, 2, 3):
        for a in NEW:
            P[(e, a)] = {}
            for f in sorted(glob.glob("%s/psych/%d/%s/p*.json" % (R39, e, a))):
                d = json.load(open(f, encoding="utf-8"))
                P[(e, a)][d["participant"]] = d
    for a, root in REFS.items():
        P[(1, a)] = {}
        for f in sorted(glob.glob("%s/psych/%s/p*.json" % (root, a))):
            d = json.load(open(f, encoding="utf-8"))
            P[(1, a)][d["participant"]] = d
    return P


L = ["R39 summary. Criteria as registered (results/story_gen/r240_concept_chunks.md, R39 REGISTRATION). Report-only; no recipe claim.",
     "separation = within-participant mean logZ(trained-type items) - mean logZ(untrained-type items). AUC = within-participant P(trained > untrained), ties .5.",
     "SEPARATES = mean separation >= .02 nats AND one-sample t one-sided (sep > 0) p < .025 (registered floor + test). D = per-participant median-split endorsement D (trained% - untrained%), one-sample t one-sided.",
     "adjacent = Welch one-sided (larger set > next-smaller set) on per-participant separation; 'rise' flagged when p < .025.",
     "Operationalisations chosen by the runner (not in the registration text): reading (i)/(ii)/(iii) use X* items for Exp 1 (R34 primary), trained-X for Exps 2/3 (no X* there);",
     "  (ii) 'keeps separation' = Exp 1 set-24 X* SEPARATES at the arm's own (learning) alpha read-out; (iii) graded = [Exp 1: set24 > set12 adjacent rise AND set24 > set2 (Welch p<.025)] AND [Exp 2: set24 > set3; Exp 3: set12 > set2 (Welch p<.025)];",
     "  else 'flat' if the largest-set separation in Exp 1 fails the floor+p, else 'step'. Partner-keyed naming ids = first 4 participants per set size (2 per language): see NAMING header.", ""]
P = load()
RES = {}
CELLS = list(REFS) + NEW


def stat_table(e, arm, ro, nm):
    S, A, D = defaultdict(list), defaultdict(list), defaultdict(list)
    for d in P[(e, arm)].values():
        if ro not in d["readouts"] or nm not in d["readouts"][ro]:
            continue
        z = d["readouts"][ro][nm]
        s, a = sep_auc(z)
        S[d["set_size"]].append(s)
        A[d["set_size"]].append(a)
        D[d["set_size"]].append(endorse_D(z))
    out = {}
    for k in SIZES[e]:
        if not S[k]:
            continue
        t, p = one_p(S[k])
        tD, pD = one_p(D[k])
        out[k] = {"n": len(S[k]), "sep": mean(S[k]), "auc": mean(A[k]), "t": t, "p": p, "sepflag": bool(mean(S[k]) >= FLOOR and p < ALPHA),
                  "D": mean(D[k]), "tD": tD, "pD": pD, "sepvals": S[k]}
    ks = sorted(out)
    adj = {}
    for lo, hi in zip(ks, ks[1:]):
        adj["%dv%d" % (hi, lo)] = welch_g(out[hi]["sepvals"], out[lo]["sepvals"])
    if len(ks) > 1:
        adj["%dv%d(ends)" % (ks[-1], ks[0])] = welch_g(out[ks[-1]]["sepvals"], out[ks[0]]["sepvals"])
    return out, adj


def fp(p):
    return "nan" if p != p else "%.3g" % p


for e in (1, 2, 3):
    for nm in (("Xstar", "trainedX") if e == 1 else ("trainedX",)):
        L += ["", "=" * 8 + " %s, %s items: by set size (mean over participants; n; sep, AUC, one-sample t,p, SEPARATES?, D, D t-test p)" % (EXPN[e], nm)]
        for arm in CELLS:
            if (e, arm) not in P or not P[(e, arm)]:
                continue
            for ro in READ[arm]:
                tab, adj = stat_table(e, arm, ro, nm)
                RES.setdefault(str(e), {}).setdefault(nm, {})["%s/%s" % (arm, ro)] = {"sets": {k: {a: b for a, b in v.items() if a != "sepvals"} for k, v in tab.items()}, "adj": adj}
                row = " | ".join("k%-2d n%-2d sep %+.4f AUC %.3f t %.1f p %s %s D %+.1f pD %s" % (
                    k, v["n"], v["sep"], v["auc"], v["t"] if v["t"] == v["t"] else float("nan"), fp(v["p"]), "SEP" if v["sepflag"] else "---", v["D"], fp(v["pD"])) for k, v in tab.items())
                L.append("  %-9s %-4s %s" % (arm, ro, row))
                L.append("      adjacent (Welch p, larger>smaller): " + "  ".join("%s %s%s" % (a, fp(p), "*" if p == p and p < ALPHA else "") for a, p in adj.items()))

# ---- readings
def get(e, arm, ro, nm, k):
    tab, adj = stat_table(e, arm, ro, nm)
    return tab.get(k), adj


L += ["", "=" * 8 + " REGISTERED READINGS (applied verbatim with the operationalisations above)"]
R = {}
for ro in ("Am1", "A1"):
    v, _ = get(1, "CUg-N0", ro, "Xstar", 24)
    R["i_" + ro] = v["sepflag"] if v else None
    if v:
        L.append("(i) CUg Exp 1 set 24 X* %s: sep %+.4f, t(%d) %.2f, p %s -> %s" % (ro, v["sep"], v["n"] - 1, v["t"], fp(v["p"]), "SEPARATES" if v["sepflag"] else "does not separate"))
if R.get("i_Am1") is None:
    L.append("(i) CUg: no data")
elif R["i_Am1"] and R["i_A1"]:
    L.append("  READING (i): CUg separates under Am1 AND A1 -> the CU null is the band grid; grid alone suffices.")
elif R["i_Am1"]:
    L.append("  READING (i): CUg separates under Am1 only -> the CU null is the band grid (with light smoothing); grid alone does not suffice at A1.")
else:
    L.append("  READING (i): CUg does not separate under Am1 (nor, if reported, A1 as above) -> the CU null is NOT attributed to the band grid.")
ii = {}
for a in ("CUga-N0", "CUpa-N0", "CUla-N0"):
    v, _ = get(1, a, READ[a][0], "Xstar", 24)
    ii[a] = bool(v and v["sepflag"])
    if v:
        L.append("(ii) %s Exp 1 set 24 X* %s: sep %+.4f, t(%d) %.2f, p %s -> %s" % (a, READ[a][0], v["sep"], v["n"] - 1, v["t"], fp(v["p"]), "keeps separation" if ii[a] else "loses separation"))
L.append("  READING (ii): " + "; ".join("%s %s" % (a, "keeps" if ii.get(a) else "loses") for a in ("CUga-N0", "CUpa-N0", "CUla-N0")) + " -> the fix %s a coherent alpha (per arm as listed)." % ("survives" if all(ii.values()) else "does not (fully) survive"))
L.append("  (extra, SNa) Exp 1 set 24 X* Am1: " + (lambda v: "sep %+.4f p %s %s" % (v["sep"], fp(v["p"]), "SEPARATES" if v["sepflag"] else "no") if v else "n/a")(get(1, "SNa-N0", "Am1", "Xstar", 24)[0]))
iii = {}
for a in NEW:
    ro = READ[a][-1] if a != "CUg-N0" else "Am1"
    ros = READ[a] if a == "CUg-N0" else [ro]
    for ro in ros:
        t1, adj1 = get(1, a, ro, "Xstar", 24)
        if not t1:
            continue
        c1 = adj1.get("24v12", float("nan")) < ALPHA
        c1e = adj1.get("24v2(ends)", float("nan")) < ALPHA
        t2, adj2 = get(2, a, ro, "trainedX", 24)
        t3, adj3 = get(3, a, ro, "trainedX", 12)
        c2 = adj2.get("24v3(ends)", float("nan")) < ALPHA
        c3 = adj3.get("12v2(ends)", float("nan")) < ALPHA
        graded = bool(c1 and c1e and c2 and c3)
        lab = "graded" if graded else ("flat" if not t1["sepflag"] else "step")
        iii[a + "/" + ro] = lab
        L.append("(iii) %s %s: Exp1 24v12 p %s %s, 24v2 p %s %s | Exp2 24v3 p %s %s | Exp3 12v2 p %s %s -> %s" % (
            a, ro, fp(adj1.get("24v12")), "Y" if c1 else "n", fp(adj1.get("24v2(ends)")), "Y" if c1e else "n", fp(adj2.get("24v3(ends)")), "Y" if c2 else "n", fp(adj3.get("12v2(ends)")), "Y" if c3 else "n", lab.upper()))
for r in ("CUpath-N0", "CUleaf-N0", "SNF-N0", "CU-N0"):
    t1, adj1 = get(1, r, "Am1", "Xstar", 24)
    if t1:
        L.append("(iii ref, Exp 1 only) %s Am1: 24v12 p %s, 24v6 p %s, 6v2 p %s" % (r, fp(adj1.get("24v12")), fp(adj1.get("12v6")), fp(adj1.get("6v2"))))
iv = {}
for a in NEW:
    for ro in READ[a]:
        for e, k in ((2, 24), (3, 12)):
            v, _ = get(e, a, ro, "trainedX", k)
            if v:
                iv["%s/%s/exp%d" % (a, ro, e)] = bool(v["sepflag"])
                L.append("(iv) %s %s Exp %d set %d trained-X: sep %+.4f, t(%d) %.2f, p %s -> %s" % (a, ro, e, k, v["sep"], v["n"] - 1, v["t"], fp(v["p"]), "> 0 (floor+p)" if v["sepflag"] else "not > 0 (floor+p)"))
RES["readings"] = {"i": R, "ii": ii, "iii": iii, "iv": iv}

# ---- naming
def facets(arm, d, nm, ids_ok=True):
    """list of (item, type, ab, bc)"""
    if arm == "CU-N0":
        i = d["participant"]
        r34 = json.load(open("%s/%s/p%d.json" % (R34, arm, i), encoding="utf-8"))
        if "decomp" not in r34[nm]:
            return None
        return [(it, ty, dc["nodes"]["0,1,2"], dc["nodes"]["1,2,3"]) for it, ty, dc in zip(r34[nm]["items"], r34[nm]["types"], r34[nm]["decomp"])]
    n = d["naming"][nm]
    return [(it, ty, nd["ab"], nd["bc"]) for it, ty, nd in zip(n["items"], n["types"], n["nodes"])]


L += ["", "=" * 8 + " NAMING (partner-keyed statistic; R34/R38 definition): a-word name = L facet of node [a X] (0,1,2); d-word name = R facet of node [X d] (1,2,3).",
      "  4 fixed participants per set size (first 2 per language): Exp 1 ids " + str(NAMEIDS[1]) + "; Exp 2 " + str(NAMEIDS[2]) + "; Exp 3 " + str(NAMEIDS[3]),
      "  per-a = mean over a-words of distinct a-position names across the participant's items; per-d likewise for d-words. In a partner-keyed (frame-aware) scheme per-a ~ number of d-partners seen with that a at that set size (2 in Exps 2/3 trained items pooled over languages... see items).",
      "  tot = distinct names pooled over all a (d) words; sh = names shared by every a (d) word. X* cols (Exp 1): distinct names of the X part across the 3 trained-language frames ([aX].R, [Xd].L): 1 = frame-invariant, 3 = frame-specific."]
RES["naming"] = {}
for e in (1, 2, 3):
    for arm in CELLS:
        if not P.get((e, arm)):
            continue
        for k in SIZES[e]:
            for nm in (("trainedX", "Xstar") if e == 1 else ("trainedX",)):
                rows = defaultdict(list)
                for i in NAMEIDS[e][k]:
                    d = P[(e, arm)].get(i)
                    if d is None or d["set_size"] != k:
                        continue
                    fc = facets(arm, d, nm)
                    if fc is None:
                        continue
                    na, nd = defaultdict(set), defaultdict(set)
                    xr, xl = defaultdict(set), defaultdict(set)
                    miss = 0
                    for it, ty, ab, bc in fc:
                        if ab is None or bc is None:
                            miss += 1
                            continue
                        a, x, dd = it.split()
                        na[a].add(ab["L"]); nd[dd].add(bc["R"])
                        if nm == "Xstar" and ty == "trained":
                            xr[x].add(ab["R"]); xl[x].add(bc["L"])
                    if not na or not nd:
                        continue
                    rows["per_a"].append(mean([len(v) for v in na.values()])); rows["per_d"].append(mean([len(v) for v in nd.values()]))
                    rows["tot_a"].append(len(set().union(*na.values()))); rows["tot_d"].append(len(set().union(*nd.values())))
                    rows["sh_a"].append(len(set.intersection(*na.values()))); rows["sh_d"].append(len(set.intersection(*nd.values())))
                    rows["miss"].append(miss)
                    if nm == "Xstar" and xr:
                        rows["xr"].append(mean([len(v) for v in xr.values()])); rows["xl"].append(mean([len(v) for v in xl.values()]))
                if rows["per_a"]:
                    m = {a: mean(b) for a, b in rows.items()}
                    RES["naming"].setdefault("exp%d" % e, {}).setdefault(arm, {})["k%d/%s" % (k, nm)] = dict(m, n=len(rows["per_a"]))
                    L.append("    exp%d %-9s set %-2d %-8s (n=%d) per-a %.1f, per-d %.1f | tot a %.1f d %.1f | sh a %.1f d %.1f%s%s" % (
                        e, arm, k, nm, len(rows["per_a"]), m["per_a"], m["per_d"], m["tot_a"], m["tot_d"], m["sh_a"], m["sh_d"],
                        (" | X*: [aX].R %.2f [Xd].L %.2f" % (m["xr"], m["xl"])) if nm == "Xstar" and "xr" in m else "",
                        (" | missing nodes/part %.1f" % m["miss"]) if m["miss"] else ""))

# ---- completeness / repeat check
L += ["", "=" * 8 + " COMPLETENESS and default read-out repeat check (max |diff|)"]
for e in (1, 2, 3):
    for arm in NEW:
        ds = P[(e, arm)]
        L.append("  exp%d %-9s n=%d (expected %d) repeat max %.3g" % (e, arm, len(ds), {1: 48, 2: 48, 3: 36}[e], max([d["identity_repeat_maxdiff"] for d in ds.values()] or [float("nan")])))
json.dump(RES, open(R39 + "/summary.json", "w", encoding="utf-8"), indent=1, default=str)
open(R39 + "/summary.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))

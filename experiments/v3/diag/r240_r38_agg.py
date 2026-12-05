"""R38 aggregator (registration: r240_concept_chunks.md "R38 REGISTRATION"). Run on a compute node.
-> results/story_gen/r240/r38/summary.txt / summary.json
References CU-N0 and SN-N0: R35 outputs (A1, Am1) and R34 outputs (naming; participants 48,49,56,57 / 54,55,62,63 only, the R34 decomp set)."""
import glob, json, math, os
from collections import defaultdict
import numpy as np
from scipy import stats

R38 = "experiments/v3/results/story_gen/r240/r38"
R35 = "experiments/v3/results/story_gen/r240/r35"
R34 = "experiments/v3/results/story_gen/r240/r34/psych"
REFS = ["CU-N0", "SN-N0"]
NEW = ["CUpath-N0", "CUleaf-N0", "SNF-N0"]
CELLS = REFS + NEW
READ = {c: ["A1", "Am1"] for c in CELLS}
SIZES = (2, 6, 12, 24)
mean = lambda x: sum(x) / len(x)
L = ["R38 summary. Criteria exactly as registered (results/story_gen/r240_concept_chunks.md, R38 REGISTRATION).",
     "separation = within-participant mean logZ(trained-type items) - mean logZ(untrained-type items); AUC = within-participant P(trained > untrained), ties .5.",
     "growth = set-24 minus set-2 mean separation, one-sided Welch p (alternative: set24 > set2). 'sep24' = one-sample t(11) one-sided (sep > 0) at set 24, p < .025 = separates.",
     "References CU-N0 / SN-N0 read from R35 outputs (not rerun).", ""]
res = {}
P = {}
for c in CELLS:
    P[c] = {}
    root = R35 if c in REFS else R38
    for f in sorted(glob.glob("%s/psych/%s/p*.json" % (root, c))):
        d = json.load(open(f, encoding="utf-8"))
        P[c][d["participant"]] = d
    rep = [d["identity_repeat_maxdiff"] for d in P[c].values()]
    L.append("psych %-9s n participants %d (expected 48); default read-out (A1) repeat max |diff| %.3g" % (c, len(P[c]), max(rep) if rep else float("nan")))
    res.setdefault("identity", {})[c] = {"n": len(P[c]), "repeat": max(rep) if rep else None}


def sep_auc(d, ro, name):
    z = d["readouts"][ro][name]
    t = [v for ty, v in zip(z["types"], z["logZ"]) if ty == "trained"]
    u = [v for ty, v in zip(z["types"], z["logZ"]) if ty == "untrained"]
    auc = mean([1.0 if a > b else 0.5 if a == b else 0.0 for a in t for b in u])
    return mean(t) - mean(u), auc


def welch_g(a, b):
    if len(a) > 1 and len(b) > 1 and (np.std(a) + np.std(b)) > 0:
        return float(stats.ttest_ind(a, b, equal_var=False, alternative="greater").pvalue)
    return float("nan")


GROW = {}
T24 = {}
for name, lab in (("Xstar", "X* items (PRIMARY: novel mosk tarlen dovit brenel)"), ("trainedX", "trained-X items (report)")):
    L += ["", "=" * 8 + " " + lab + ": separation and AUC by set size (mean over participants; n shown)"]
    L.append("  learner/read-out    " + " | ".join("set %-2d sep    AUC   (n)" % k for k in SIZES) + " | growth set24-set2, one-sided Welch p | grows")
    res.setdefault(name, {})
    for c in CELLS:
        for ro in READ[c]:
            S = defaultdict(list)
            A = defaultdict(list)
            for d in P[c].values():
                s, a = sep_auc(d, ro, name)
                S[d["set_size"]].append(s)
                A[d["set_size"]].append(a)
            cells = ["%+.4f  %.3f (%d)" % (mean(S[k]), mean(A[k]), len(S[k])) if S[k] else "n/a" for k in SIZES]
            g = (mean(S[24]) - mean(S[2]), welch_g(S[24], S[2])) if S[24] and S[2] else (float("nan"), float("nan"))
            grows = bool(g[0] > 0 and g[1] < .025)
            if len(S[24]) > 1:
                tt = stats.ttest_1samp(S[24], 0.0, alternative="greater")
                T24[(name, c, ro)] = (float(tt.statistic), float(tt.pvalue), len(S[24]))
            else:
                T24[(name, c, ro)] = (float("nan"), float("nan"), len(S[24]))
            GROW[(name, c, ro)] = grows
            L.append("  %-7s %-5s       " % (c, ro) + " | ".join(cells) + " | %+.4f  p=%.4g | %s | set24 t(%d)=%.2f p=%.4g" % (g[0], g[1], "YES" if grows else "no", T24[(name, c, ro)][2] - 1, T24[(name, c, ro)][0], T24[(name, c, ro)][1]))
            res[name]["%s/%s" % (c, ro)] = {"sep": {k: mean(S[k]) for k in SIZES if S[k]}, "auc": {k: mean(A[k]) for k in SIZES if A[k]},
                                            "growth": g[0], "p": g[1], "grows": grows, "t24": T24[(name, c, ro)]}


L += ["", "=" * 8 + " REGISTERED READING (on X* items, Am1, set 24, one-sided p < .025)"]
sep = {c: (T24[("Xstar", c, "Am1")][1] < .025 and T24[("Xstar", c, "Am1")][0] > 0) for c in NEW}
for c in NEW:
    L.append("  %-9s Am1 X* set-24 separation t=%.2f p=%.4g -> %s" % (c, T24[("Xstar", c, "Am1")][0], T24[("Xstar", c, "Am1")][1], "SEPARATES" if sep[c] else "does not separate"))
if sep["CUpath-N0"] or sep["CUleaf-N0"]:
    v = "the CU null is attributed to the band-naming rule (a representation fix exists on CU trees)"
elif sep["SNF-N0"]:
    v = "neither CU naming variant separates, SNF does: attributed to the SNML objective independent of insert_only"
else:
    v = "none separates: insert_only (or its interaction) remains"
L.append("  REGISTERED READING (verbatim rule applied): " + v + ". Report-only otherwise; no learner change follows without user OK.")
res["decision"] = {"sep": sep, "reading": v}

# naming readout
def nodes_of(c, d, nm):
    """list of (item, type, ab{L,R}, bc{L,R}) for set nm"""
    if c in REFS:
        return [(it, ty, dc["nodes"]["0,1,2"], dc["nodes"]["1,2,3"]) for it, ty, dc in zip(d[nm]["items"], d[nm]["types"], d[nm]["decomp"])]
    n = d["naming"][nm]
    return [(it, ty, nd["ab"], nd["bc"]) for it, ty, nd in zip(n["items"], n["types"], n["nodes"])]


L += ["", "=" * 8 + " NAMING read-out (R34 definition): a-word name = L facet of node [a X] (0,1,2); d-word name = R facet of node [X d] (1,2,3); a name = sorted set of band/path ids in the facet.",
      "  Distinct names per word pooled over the participant's 24 items (12 trained-type + 12 untrained-type); mean over the 4 R34 decomp participants per set size",
      "  (ids 48,49,56,57 at set 2; 54,55,62,63 at set 24). References CU-N0 / SN-N0 from R34 outputs (not recomputed); new arms computed here from the same parse-time facets (all 48 participants recorded; the 4 per size shown for comparability, all-participant rows after).",
      "  X* frame columns (X* items, trained-language frames): distinct names of the X part ([a X] R facet) per X* word across its 3 (a,d) frames (1 = same name in every frame; 3 = frame-specific); same for the [X d] L facet."]
DEC = {2: (48, 49, 56, 57), 24: (54, 55, 62, 63)}
res["naming"] = {}
for c in CELLS:
    for k in (2, 24):
        for lab, ids in (("R34-4", DEC[k]), ("all", None)):
            if c in REFS and ids is None:
                continue
            for nm in ("trainedX", "Xstar"):
                rows = defaultdict(list)
                pids = [i for i in (ids or sorted(P[c])) if i in P[c] and P[c][i]["set_size"] == k]
                for i in pids:
                    d = P[c][i]
                    if c in REFS:
                        r34 = json.load(open("%s/%s/p%d.json" % (R34, c, i), encoding="utf-8"))
                        if "decomp" not in r34["trainedX"]:
                            continue
                        d = r34
                    na, nd = defaultdict(set), defaultdict(set)
                    for it, ty, ab, bc in nodes_of(c, d, nm):
                        a, x, dd = it.split()
                        na[a].add(ab["L"]); nd[dd].add(bc["R"])
                    rows["per_a"].append(mean([len(v) for v in na.values()])); rows["per_d"].append(mean([len(v) for v in nd.values()]))
                    rows["tot_a"].append(len(set().union(*na.values()))); rows["tot_d"].append(len(set().union(*nd.values())))
                    rows["sh_a"].append(len(set.intersection(*na.values()))); rows["sh_d"].append(len(set.intersection(*nd.values())))
                    if nm == "Xstar":
                        xr, xl = defaultdict(set), defaultdict(set)
                        for it, ty, ab, bc in nodes_of(c, d, nm):
                            if ty == "trained":
                                xr[it.split()[1]].add(ab["R"]); xl[it.split()[1]].add(bc["L"])
                        rows["xr"].append(mean([len(v) for v in xr.values()])); rows["xl"].append(mean([len(v) for v in xl.values()]))
                if rows["per_a"]:
                    m = {a: mean(b) for a, b in rows.items()}
                    res["naming"].setdefault(c, {}).setdefault(str(k), {})["%s/%s" % (lab, nm)] = dict(m, n=len(rows["per_a"]))
                    L.append("    %-9s set %-2d %-5s %-8s (n=%d) distinct/a-word %.1f, /d-word %.1f | over all a-words %.1f, d-words %.1f | shared by all 3 a %.1f, all 3 d %.1f%s" % (
                        c, k, lab, nm, len(rows["per_a"]), m["per_a"], m["per_d"], m["tot_a"], m["tot_d"], m["sh_a"], m["sh_d"],
                        (" | X* names per X* word across frames: [aX].R %.2f, [Xd].L %.2f" % (m["xr"], m["xl"])) if nm == "Xstar" else ""))
json.dump(res, open(R38 + "/summary.json", "w", encoding="utf-8"), indent=1, default=str)
open(R38 + "/summary.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))

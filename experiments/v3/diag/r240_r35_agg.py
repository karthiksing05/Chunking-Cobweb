"""R35 aggregator (registration: r240_concept_chunks.md "R35 REGISTRATION"). Run on a compute node.
-> results/story_gen/r240/r35/summary.txt / summary.json"""
import glob, json, math, os
from collections import defaultdict
import numpy as np
from scipy import stats

R35 = "experiments/v3/results/story_gen/r240/r35"
CELLS = ["CU-N0", "SN-N0", "SNp-N0"]
READ = {"CU-N0": ["A1", "Am1", "A001"], "SN-N0": ["A1", "Am1", "A001", "S"], "SNp-N0": ["S", "A1", "Am1", "A001"]}
SIZES = (2, 6, 12, 24)
mean = lambda x: sum(x) / len(x)
L = ["R35 summary. Criteria exactly as registered (results/story_gen/r240_concept_chunks.md, R35 REGISTRATION).",
     "separation = within-participant mean logZ(trained-type items) - mean logZ(untrained-type items); AUC = within-participant P(trained > untrained), ties .5.",
     "growth = set-24 minus set-2 mean separation, one-sided Welch p (alternative: set24 > set2). 'grows' := growth > 0 and p < .025 (registered threshold).", ""]
res = {}
P = {}
for c in CELLS:
    P[c] = {}
    for f in sorted(glob.glob("%s/psych/%s/p*.json" % (R35, c))):
        d = json.load(open(f, encoding="utf-8"))
        P[c][d["participant"]] = d
    ids = [d["identity_vs_r34_maxdiff"] for d in P[c].values()]
    rep = [d["identity_repeat_maxdiff"] for d in P[c].values()]
    L.append("psych %-7s n participants %d (expected 48); identity vs R34 max |diff| %.3g; default read-out repeat max |diff| %.3g"
             % (c, len(P[c]), max(ids) if ids else float("nan"), max(rep) if rep else float("nan")))
    res.setdefault("identity", {})[c] = {"n": len(P[c]), "vs_r34": max(ids) if ids else None, "repeat": max(rep) if rep else None}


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
            GROW[(name, c, ro)] = grows
            L.append("  %-7s %-5s       " % (c, ro) + " | ".join(cells) + " | %+.4f  p=%.4g | %s" % (g[0], g[1], "YES" if grows else "no"))
            res[name]["%s/%s" % (c, ro)] = {"sep": {k: mean(S[k]) for k in SIZES if S[k]}, "auc": {k: mean(A[k]) for k in SIZES if A[k]},
                                            "growth": g[0], "p": g[1], "grows": grows}

L += ["", "=" * 8 + " REGISTERED DECISION (on X* items): the claim 'the SNML read-out is what produces set-size growth' SURVIVES iff S grows and neither Am1 nor A001 grows;",
      "  if Am1 or A001 grows it FALLS ('growth arises from lighter smoothing, not SNML-specific'). Reported for SN trees and SNp trees. CU report-only."]
res["decision"] = {}
for c in ("SN-N0", "SNp-N0"):
    g = {ro: GROW.get(("Xstar", c, ro)) for ro in ("S", "A1", "Am1", "A001")}
    if g["S"] and not g["Am1"] and not g["A001"]:
        v = "SURVIVES"
    elif g["Am1"] or g["A001"]:
        v = "FALLS"
    else:
        v = "NEITHER (S does not grow and neither Am1 nor A001 grows: registered rule gives no verdict)"
    res["decision"][c] = {"grows": g, "verdict": v}
    L.append("  %-7s grows: S=%s A1=%s Am1=%s A001=%s -> %s" % (c, g["S"], g["A1"], g["Am1"], g["A001"], v))
L.append("  CU-N0 (report only): grows: " + " ".join("%s=%s" % (ro, GROW.get(("Xstar", "CU-N0", ro))) for ro in READ["CU-N0"]))
json.dump(res, open(R35 + "/summary.json", "w", encoding="utf-8"), indent=1, default=str)
open(R35 + "/summary.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))

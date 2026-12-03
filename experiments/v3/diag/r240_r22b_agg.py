"""R22b aggregator (registry "R22b registration").  usage (compute node): r240_r22b_agg.py
C4b: sem share FC - X-permPOS at g1 n=1000, paired t(5) 95% CI over test seeds 641/643/647/653/659/661 (criterion); g2 and
X-permPOS - BASE, FC - X-perm (R22 dumps) report-only.  Writes r240/r22b_summary.txt / .json."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_argv = sys.argv
sys.argv = ["x", "test"]
import r240_r22_agg_b as A  # noqa: E402
sys.argv = _argv
from scipy import stats as st  # noqa: E402

SEEDS = A.TEST
OUT = A.OUT
BD = OUT + "/r22b"


def load(gr, s, arm):
    """arm base|fc|permpos from r22b; perm from r22 (test)."""
    if arm == "perm":
        u = A.load_arm(gr, s, 1000, "perm")
    else:
        d = "%s/%s_s%d_n1000" % (BD, gr, s)
        p = "%s/%s/story_s%d_n1000_arm0.jsonl" % (d, arm, s)
        if not os.path.exists(p) or not os.path.exists("%s/%s/.done" % (d, arm)):
            return None
        tr, T, _, _, _ = A.train_of(gr, s, 1000)
        u = {}
        for x in list(open(p, encoding="utf-8"))[1:]:
            g = json.loads(x).get("gen")
            if g and 3 <= len(g.split()) <= A.HI[gr] and tuple(g.split()) not in T:
                u[g] = tuple(A.GM[gr].judge(g.split()))
    return None if u is None else A.cell_stats(gr, s, 1000, u)


def ci(d):
    m, h = A.tci(d)
    t = m / (h / st.t.ppf(0.975, len(d) - 1)) if h else float("nan")
    return m, h, t


names = {"base": "BASE", "fc": "FC", "permpos": "X-permPOS", "perm": "X-perm"}
C = {(gr, s, a): load(gr, s, a) for gr in A.GRS for s in SEEDS for a in names}
L = ["R22b (seeds %s, n=1000, FC m=1 r=8); sem share = sem/(syn+sem); paired t(5) 95%% CI" % list(SEEDS), ""]
res = {"cells": {}, "contrasts": {}}
for gr in A.GRS:
    for a in names:
        x = [C[(gr, s, a)] for s in SEEDS]
        if any(v is None for v in x):
            L.append("%s %-9s not available" % (gr, names[a]))
            continue
        L.append("%s %-9s distinct new %s  syn share %s  sem share %s  per-seed sem share %s" % (
            gr, names[a], A.f3(A.tci([v["distinct_new"] for v in x]), 0), A.f3(A.tci([v["syn_share"] for v in x])), A.f3(A.tci([v["sem_share"] for v in x])),
            " ".join("%.3f" % v["sem_share"] for v in x)))
        res["cells"]["%s_%s" % (gr, a)] = [v["sem_share"] for v in x]
L.append("")
for lab, gr, a, b in (("C4b (CRITERION)", "g1", "fc", "permpos"), ("report-only", "g2", "fc", "permpos"), ("report-only", "g1", "permpos", "base"),
                      ("report-only", "g2", "permpos", "base"), ("report-only", "g1", "fc", "perm"), ("report-only", "g2", "fc", "perm"),
                      ("report-only", "g1", "permpos", "perm"), ("report-only", "g2", "permpos", "perm")):
    if any(C[(gr, s, x)] is None for s in SEEDS for x in (a, b)):
        L.append("%s %s n=1000: %s - %s not available" % (lab, gr, names[a], names[b]))
        continue
    d = [C[(gr, s, a)]["sem_share"] - C[(gr, s, b)]["sem_share"] for s in SEEDS]
    m, h, t = ci(d)
    v = "PASS" if m - h > 0 else "FAIL"
    L.append("%s %s n=1000: sem share %s - %s = %+.4f +-%.4f (t=%.2f; CI [%+.4f, %+.4f]) per seed %s%s" % (
        lab, gr, names[a], names[b], m, h, t, m - h, m + h, " ".join("%+.3f" % x for x in d), (" -> " + v) if lab.startswith("C4b") else ""))
    res["contrasts"]["%s_%s_minus_%s" % (gr, a, b)] = {"mean": m, "half": h, "t": t, "per_seed": d, "ci_excludes_0_positive": m - h > 0}
idn = {}
for gr in A.GRS:
    for s in SEEDS:
        p = "%s/%s_s%d_n1000/identity.txt" % (BD, gr, s)
        idn["%s_s%d" % (gr, s)] = open(p).read().split("\n") if os.path.exists(p) else None
L += ["", "Identity of BASE/FC dumps vs r22/test:"] + ["  %s: %s" % (k, "missing" if v is None else "; ".join(x for x in v if x)) for k, v in idn.items()]
res["identity"] = idn
res["C4b_pass"] = res["contrasts"].get("g1_fc_minus_permpos", {}).get("ci_excludes_0_positive")
txt = "\n".join(L)
open(OUT + "/r22b_summary.txt", "w", encoding="utf-8").write(txt + "\n")
json.dump(res, open(OUT + "/r22b_summary.json", "w"), indent=1, default=lambda o: bool(o) if str(type(o)).find("bool") >= 0 else float(o))
print(txt)

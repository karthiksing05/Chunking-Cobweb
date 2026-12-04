"""POST HOC (user question 2026-12-03: "Is semantic consistency correlated with less novel sentences?"). Not a registered test.
Data: R22b dumps (arms BASE / FC / X-permPOS, test seeds 641..661, n=1000, g1 and g2); unit = distinct new generated sentence that is
syntactically consistent (label syn or sem), same filter as r240_r22b_agg.load.  Novelty = word edit distance to the nearest training
sentence (1, 2, >=3; r240_novelty6, exact up to 3) and, on g2, new structure (TAG pattern absent from training).
Outputs: sem share = sem / (syn + sem) per novelty bin, pooled and length-stratified (Mantel-Haenszel-style weighted difference within
(arm, seed, length) strata); per-seed paired differences with t(5) 95% CI; arm-level Spearman across (arm, seed) cells.
-> experiments/v3/results/story_gen/r240/semnov.txt / .json"""
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_argv = sys.argv
sys.argv = ["x", "test"]
import r240_r22_agg_b as A  # noqa: E402
sys.argv = _argv
import r240_novelty6 as NV  # noqa: E402
from scipy import stats as st  # noqa: E402

BD = A.OUT + "/r22b"
ARMS = ("base", "fc", "permpos")
SEEDS = A.TEST
L, res = ["POST HOC: semantic share vs novelty (R22b dumps, test seeds %s, n=1000); unit = distinct new syntactically consistent sentence"
          % list(SEEDS), ""], {}


def rows(gr, s, arm):
    p = "%s/%s_s%d_n1000/%s/story_s%d_n1000_arm0.jsonl" % (BD, gr, s, arm, s)
    tr, T, trs, _, _ = A.train_of(gr, s, 1000)
    idx = rows.idx.setdefault((gr, s), NV.build_index(T))
    u = {}
    for x in list(open(p, encoding="utf-8"))[1:]:
        g = json.loads(x).get("gen")
        if g and 3 <= len(g.split()) <= A.HI[gr] and tuple(g.split()) not in T:
            u[g] = A.GM[gr].judge(g.split())[0]
    out = []
    for g, lab in u.items():
        if lab == "non":
            continue
        t = tuple(g.split())
        out.append({"sem": lab == "sem", "d": NV.nearest(t, idx), "len": len(t), "ns": A.struct(gr, t) not in trs})
    return out


rows.idx = {}


def tci(v):
    m, h = A.tci(v)
    return "%+.3f +-%.3f" % (m, h)


for gr in A.GRS:
    data = {(a, s): rows(gr, s, a) for a in ARMS for s in SEEDS}
    res[gr] = {}
    L.append("== %s ==" % gr)
    # pooled sem share by distance bin, per arm
    for a in ARMS:
        b = defaultdict(lambda: [0, 0])
        for s in SEEDS:
            for r in data[(a, s)]:
                b[r["d"]][0] += r["sem"]
                b[r["d"]][1] += 1
        L.append("%-8s sem share by edit distance: %s" % (a, "  ".join("d=%s%s %.3f (n=%d)" % (d, "+" if d == 3 else "", b[d][0] / b[d][1], b[d][1])
                                                                       for d in sorted(b) if b[d][1])))
    # length-stratified difference: sem share(d>=2) - sem share(d=1), weighted within (arm, seed, length) strata; per seed
    for nm, f in (("d>=2 vs d=1", lambda r: r["d"] >= 2), ("d>=3 vs d<=2", lambda r: r["d"] >= 3)) + \
            ((("new structure vs known", lambda r: r["ns"]),) if gr == "g2" else ()):
        per_seed_raw, per_seed_strat = [], []
        for s in SEEDS:
            num = den = 0.0
            hi = [0, 0]
            lo = [0, 0]
            for a in ARMS:
                st_ = defaultdict(lambda: [[0, 0], [0, 0]])
                for r in data[(a, s)]:
                    c = st_[r["len"]][1 if f(r) else 0]
                    c[0] += r["sem"]
                    c[1] += 1
                    (hi if f(r) else lo)[0] += r["sem"]
                    (hi if f(r) else lo)[1] += 1
                for (s0, n0), (s1, n1) in st_.values():
                    if n0 and n1:
                        w = n0 * n1 / (n0 + n1)
                        num += w * (s1 / n1 - s0 / n0)
                        den += w
            per_seed_raw.append(hi[0] / max(hi[1], 1) - lo[0] / max(lo[1], 1))
            per_seed_strat.append(num / den if den else float("nan"))
        L.append("%-24s sem share (more novel - less novel): raw %s | length-stratified %s  (per seed strat: %s)"
                 % (nm, tci(per_seed_raw), tci(per_seed_strat), " ".join("%+.3f" % v for v in per_seed_strat)))
        res[gr][nm] = {"raw": per_seed_raw, "strat": per_seed_strat}
    # arm-level: across (arm, seed) cells, sem share vs share of sentences at d>=2
    cells = [(sum(r["sem"] for r in v) / len(v), sum(r["d"] >= 2 for r in v) / len(v), a) for (a, s), v in data.items() if v]
    rho, p = st.spearmanr([c[0] for c in cells], [c[1] for c in cells])
    L.append("cell level (%d arm x seed cells): Spearman(sem share, share at d>=2) = %+.2f (p=%.3f)" % (len(cells), rho, p))
    for a in ARMS:
        cs = [c for c in cells if c[2] == a]
        L.append("   %-8s mean sem share %.3f, mean share d>=2 %.3f" % (a, sum(c[0] for c in cs) / len(cs), sum(c[1] for c in cs) / len(cs)))
    res[gr]["cells"] = cells
    L.append("")
open(A.OUT + "/semnov.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
json.dump(res, open(A.OUT + "/semnov.json", "w", encoding="utf-8"), default=str)
print("\n".join(L))

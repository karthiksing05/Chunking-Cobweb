"""r240 R2c aggregator: r240_cgen3_agg.py  -> r2c_summary.txt, r2c_test.json (S1-S5, paired 95% t, t(5)=2.571)."""
import json
import math
import statistics
import sys
from collections import Counter

sys.path.insert(0, "src")
sys.path.insert(0, "experiments/v3/diag")
import r233_analyse as A  # noqa: E402
G = A.G
OUT = "experiments/v3/results/story_gen/r240"
TEST, SIZES = (89, 97, 101, 103, 107, 109), (125, 1000)
T = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}


def mci(xs):
    xs = [x for x in xs if x is not None]
    if len(xs) < 2:
        return (xs[0] if xs else float("nan")), float("nan")
    return sum(xs) / len(xs), T[len(xs) - 1] * statistics.stdev(xs) / math.sqrt(len(xs))


def fmt(xs, d=3):
    m, h = mci(xs)
    return "%.*f +-%.*f" % (d, m, d, h)


def stats_from(sl, hp):
    c = [lb for _, lb in sl]
    syn = c.count("syn") + c.count("sem")
    nch = sum(1 for s, lb in sl if lb == "sem" and (A.heads(s.split()) or set()) - hp)
    return {"distinct_new": len(c), "syn_consistent": syn, "sem": c.count("sem"), "NCh": nch,
            "syn_share": syn / len(c) if c else None, "sem_share": c.count("sem") / syn if syn else None}


def main():
    S, AB, ND, GR, R = {}, {}, {}, {}, {}
    for n in SIZES:
        for s in TEST:
            r = json.load(open("%s/r2c_test_s%d_n%d.json" % (OUT, s, n)))
            R[(s, n)] = r
            tr = [list(x) for x, _ in G.load_corpus(s, n)["train"][:n]]
            seen = {tuple(x) for x in tr}
            hp = set().union(*(A.heads(x) or set() for x in tr))
            for c, v in r["conds"].items():
                S.setdefault((c, n), {})[s] = stats_from(v["sentences"], hp)
                st = r["stats"][c]
                AB.setdefault((c, n), {})[s] = (st.get("failed_attempts", 0) / 1600, st["tries_used"] / 1600)
                ND.setdefault((c, n), Counter()).update(v["non_detail"])
                GR.setdefault((c, n), []).append(r["grammar"][c])
            u, lines = {}, list(open("%s/wg/mb0_s%d_n%d/story_s%d_n%d_arm0.jsonl" % (OUT, s, n, s, n), encoding="utf-8"))[1:]
            for x in lines:
                g = json.loads(x).get("gen")
                if g and 3 <= len(g.split()) <= 8 and tuple(g.split()) not in seen:
                    u[g] = G.judge(g.split())
            S.setdefault(("wordgen", n), {})[s] = stats_from([(g, v[0]) for g, v in u.items()], hp)
            AB.setdefault(("wordgen", n), {})[s] = (1 - len(lines) / 1600, None)
            ND.setdefault(("wordgen", n), Counter()).update(v[1] for v in u.values() if v[0] == "non")
    names = [("best", "R2c best names, committed"), ("leaf", "leaf naming (committed)"), ("allcand", "all candidates (posterior), best names"), ("wordgen", "word generator (frames off)")]

    def col(c, n, k):
        return [S[(c, n)][s][k] for s in TEST]

    def diff(a, b):
        return [x - y for x, y in zip(a, b)]
    L = ["R2c test, fresh seeds %s; mean +-95%% t (t(5)=2.571); per 1,600 attempts, DISTINCT new sentences" % (TEST,),
         "| n | condition | distinct new | syn+sem | sem | NCh | syn share | sem share | abandon rate (no output) | mean tries/attempt |", "|---|---|---|---|---|---|---|---|---|---|"]
    for n in SIZES:
        for c, lab in names:
            L.append("| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (n, lab, fmt(col(c, n, "distinct_new"), 0), fmt(col(c, n, "syn_consistent"), 0), fmt(col(c, n, "sem"), 0),
                     fmt(col(c, n, "NCh"), 1), fmt(col(c, n, "syn_share")), fmt(col(c, n, "sem_share")), fmt([AB[(c, n)][s][0] for s in TEST]),
                     fmt([AB[(c, n)][s][1] for s in TEST], 1) if AB[(c, n)][TEST[0]][1] is not None else "n/a (dump holds successes)"))
    L.append("")
    P = {}

    def ok(nm, cond, det):
        P[nm] = bool(cond)
        L.append("%s %s: %s" % (nm, "PASS" if cond else "FAIL", det))
    a1, a2 = col("best", 1000, "syn_share"), col("best", 125, "syn_share")
    ok("S1", mci(a1)[0] >= .90 and mci(a2)[0] >= .85, "syn share n=1000 %s (>= .90), n=125 %s (>= .85)" % (fmt(a1), fmt(a2)))
    det, q = [], True
    for n in SIZES:
        d = diff(col("best", n, "sem_share"), col("wordgen", n, "sem_share"))
        det.append("n=%d %s minus word gen %s = %s" % (n, fmt(col("best", n, "sem_share")), fmt(col("wordgen", n, "sem_share")), fmt(d)))
        q &= mci(d)[0] >= -.03
    ok("S2", q, "; ".join(det) + " (need mean diff >= -.03)")
    det, q = [], True
    for n in SIZES:
        m, w = mci(col("best", n, "syn_consistent"))[0], mci(col("wordgen", n, "syn_consistent"))[0]
        det.append("n=%d best %s vs 0.8 x word gen %.1f (word gen %s) ratio %.2f" % (n, fmt(col("best", n, "syn_consistent"), 1), .8 * w, fmt(col("wordgen", n, "syn_consistent"), 1), m / w))
        q &= m >= .8 * w
    ok("S3", q, "; ".join(det))
    win, det = False, []
    for n in SIZES:
        for k, other in (("sem_share", "NCh"), ("NCh", "sem_share")):
            d = diff(col("best", n, k), col("wordgen", n, k))
            do = diff(col("best", n, other), col("wordgen", n, other))
            m, h = mci(d)
            mo, ho = mci(do)
            det.append("n=%d %s diff %s (other %s diff %s)" % (n, k, fmt(d), other, fmt(do)))
            if m - h > 0 and not (mo + ho < 0):
                win = True
    ok("S4", win, "; ".join(det))
    d = diff(col("best", 1000, "syn_consistent"), col("leaf", 1000, "syn_consistent"))
    ok("S5", mci(d)[0] - mci(d)[1] > 0, "n=1000 syn+sem best minus leaf naming %s (best %s, leaf %s)" % (fmt(d, 1), fmt(col("best", 1000, "syn_consistent"), 1), fmt(col("leaf", 1000, "syn_consistent"), 1)))
    L.append("ALL PASS: %s" % all(P.values()))
    L.append("")
    L.append("'non' detail (judge second element), distinct new, summed over the 6 seeds, n=1000:")
    for c, lab in names:
        L.append("  %-42s %s" % (lab, json.dumps(dict(ND[(c, 1000)].most_common()))))
    L.append("")
    L.append("Generality of the names (mean over seeds): distinct words per slot class (unweighted | token-weighted); distinct yields per chunk concept; rules per chunk concept; #chunk concepts K; #slot classes")
    for n in SIZES:
        for c in ("best", "leaf", "allcand"):
            g = GR[(c, n)]
            m = lambda k: sum(x[k] for x in g) / len(g)
            L.append("  n=%d %-8s words/slot %.1f | %.1f ; yields/chunk %.1f ; rules/chunk %.1f ; K %.0f ; slot classes %.0f" % (
                n, c, m("distinct_words_per_slot_class"), m("distinct_words_per_slot_class_tokenweighted"), m("distinct_yields_per_chunk_concept"), m("rules_per_chunk_concept"), m("K"), m("slot_classes")))
    L.append("")
    r = R[(89, 1000)]
    L.append("Samples n=1000 seed 89 (15 random distinct new per condition):")
    for c, lab in names[:3]:
        L.append("  [%s]" % lab)
        L += ["    %-4s %s" % (lb, s) for s, lb in r["conds"][c]["samples"]]
    wl = [json.loads(x).get("gen") for x in list(open("%s/wg/mb0_s89_n1000/story_s89_n1000_arm0.jsonl" % OUT, encoding="utf-8"))[1:]]
    import random
    sd = random.Random("wg89")
    wl = sorted({g for g in wl if g and 3 <= len(g.split()) <= 8})
    L.append("  [word generator]")
    L += ["    %-4s %s" % (G.judge(g.split())[0], g) for g in sd.sample(wl, min(15, len(wl)))]
    L.append("Derivations (best names, seed 89 n=1000; K<id> chunk concept, C<id>:word slot concept and chosen word):")
    for s, dv in r["conds"]["best"]["derivations"]:
        L.append("  %s  <=  %s" % (s, dv))
    txt = "\n".join(L) + "\n"
    open(OUT + "/r2c_summary.txt", "w").write(txt)
    json.dump({"P": P}, open(OUT + "/r2c_test.json", "w"))
    print(txt)


main()

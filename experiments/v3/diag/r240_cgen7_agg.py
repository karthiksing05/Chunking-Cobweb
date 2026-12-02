"""r240 R4 aggregator.  usage: r240_cgen7_agg.py dev | test <k>  -> r4_dev.txt | r4_summary.txt + r4_test.json (W1-W6, paired 95% t, t(5)=2.571)"""
import json
import math
import random
import statistics
import sys
from collections import Counter

sys.path.insert(0, "src")
sys.path.insert(0, "experiments/v3/diag")
import r230_grammar as G1  # noqa: E402
import r234_grammar2 as G2  # noqa: E402
import r240_novelty6 as NV  # noqa: E402
OUT = "experiments/v3/results/story_gen/r240"
WG = OUT + "/wg7"
T = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}
MODE = sys.argv[1]
DEV, TEST, SIZES, GRS = (13, 17, 19), (223, 227, 229, 233, 239, 241), (125, 1000), ("g1", "g2")
GM = {"g1": G1, "g2": G2}


def mci(xs):
    xs = [x for x in xs if x is not None]
    if len(xs) < 2:
        return (xs[0] if xs else float("nan")), float("nan")
    return sum(xs) / len(xs), T[len(xs) - 1] * statistics.stdev(xs) / math.sqrt(len(xs))


def fmt(xs, d=3):
    m, h = mci(xs)
    return "%.*f +-%.*f" % (d, m, d, h)


def struct(t):
    return tuple(G2.TAG[w] for w in t)


def prep(gr, s, n):
    if gr == "g2":
        tr = [list(x) for x, _ in G2.load_corpus_full(s, n)["train"][:n]]
        return {"seen": {tuple(x) for x in tr}, "struct": {struct(x) for x in tr}}
    tr = [list(x) for x, _ in G1.load_corpus(s, n)["train"][:n]]
    seen = {tuple(x) for x in tr}
    return {"seen": seen, "idx": NV.build_index(seen)}


def novel(gr, P, t):
    """True if the sentence counts toward the strong measure: g2 new POS structure, g1 edit distance >= 2."""
    if gr == "g2":
        return struct(t) not in P["struct"]
    return NV.nearest(t, P["idx"]) >= 2


def stats_from(gr, sl, P):
    c = [lb for _, lb in sl]
    N, syn = len(c), c.count("syn") + c.count("sem")
    ns = sum(1 for s, lb in sl if lb == "sem" and novel(gr, P, s.split()))
    return {"distinct_new": N, "syn_consistent": syn, "sem": c.count("sem"), "strong": ns,
            "syn_share": syn / N if N else None, "sem_share": c.count("sem") / syn if syn else None,
            "len": sum(len(s.split()) for s, _ in sl) / N if N else None}


def wg_load(gr, s, n, seen):
    u, lines = {}, list(open("%s/%s_s%d_n%d/story_s%d_n%d_arm0.jsonl" % (WG, gr, s, n, s, n), encoding="utf-8"))[1:]
    hi = 14 if gr == "g2" else 8
    for x in lines:
        g = json.loads(x).get("gen")
        if g and 3 <= len(g.split()) <= hi and tuple(g.split()) not in seen:
            u[g] = GM[gr].judge(g.split())
    return u, len(lines)


if MODE == "dev":
    KS = (2, 4, 8, 16)
    agg, L = {}, ["R4 dev grid (seeds 13/17/19, mean over seeds, per 1,600): distinct new | syn+sem | syn share | sem share | strong (sem new structure g2 / d>=2 g1) | ratio syn+sem / word generator"]
    for gr in GRS:
        for n in SIZES:
            for s in DEV:
                P = prep(gr, s, n)
                r = json.load(open("%s/r4_dev_%s_s%d_n%d.json" % (OUT, gr, s, n)))
                for k in KS:
                    agg.setdefault((gr, n, k), []).append(stats_from(gr, r["conds"]["full:%d" % k]["sentences"], P))
                u, _ = wg_load(gr, s, n, P["seen"])
                agg.setdefault((gr, n, "wg"), []).append(stats_from(gr, [(g, v[0]) for g, v in u.items()], P))
    m = lambda lst, key: sum(x[key] for x in lst) / len(lst)
    for gr in GRS:
        for n in SIZES:
            w = agg[(gr, n, "wg")]
            L.append("%s n=%d word generator: %.0f | %.1f | %.3f | %.3f | %.1f" % (gr, n, m(w, "distinct_new"), m(w, "syn_consistent"), m(w, "syn_consistent") / m(w, "distinct_new"), m(w, "sem") / m(w, "syn_consistent"), m(w, "strong")))
    score, ok = {}, {}
    for k in KS:
        row, ratios, good = "k=%d" % k, [], True
        for gr in GRS:
            for n in SIZES:
                a, w = agg[(gr, n, k)], agg[(gr, n, "wg")]
                sh, wsh = m(a, "syn_consistent") / max(m(a, "distinct_new"), 1e-9), m(w, "syn_consistent") / m(w, "distinct_new")
                ratios.append(m(a, "syn_consistent") / m(w, "syn_consistent"))
                good &= sh >= wsh - .03
                row += " | %s n=%d: %.0f | %.1f | %.3f | %.3f | %.1f | %.3f" % (gr, n, m(a, "distinct_new"), m(a, "syn_consistent"), sh, m(a, "sem") / max(m(a, "syn_consistent"), 1e-9), m(a, "strong"), ratios[-1])
        score[k], ok[k] = sum(ratios) / len(ratios), good
        L.append(row + " | mean ratio %.3f | syn share >= wg - .03 in every cell: %s" % (score[k], good))
    cand = [k for k in KS if ok[k]] or list(KS)
    best = max(cand, key=lambda k: score[k])
    L.append("CHOSEN k = %d%s" % (best, "" if any(ok.values()) else " (no k met the syn-share rule; max mean ratio over all k)"))
    txt = "\n".join(L) + "\n"
    open(OUT + "/r4_dev.txt", "w").write(txt)
    print(txt)
    sys.exit()

K = int(sys.argv[2])
CK = "full:%d" % K
names = [(CK, "R4 full (k=%d)" % K), ("stored:%d" % K, "stored-sentence frame (k=%d)" % K), ("leaf", "leaf names"), ("wordgen", "word generator")]
S, ND, ST, R, SM = {}, {}, {}, {}, {}
for gr in GRS:
    for n in SIZES:
        for s in TEST:
            P = prep(gr, s, n)
            r = json.load(open("%s/r4_test_%s_s%d_n%d.json" % (OUT, gr, s, n)))
            R[(gr, s, n)] = r
            for c, v in r["conds"].items():
                S.setdefault((gr, c, n), {})[s] = stats_from(gr, v["sentences"], P)
                ND.setdefault((gr, c, n), Counter()).update(v["non_detail"])
                ST.setdefault((gr, c, n), {})[s] = r["stats"][c]
            u, nl = wg_load(gr, s, n, P["seen"])
            S.setdefault((gr, "wordgen", n), {})[s] = stats_from(gr, [(g, v[0]) for g, v in u.items()], P)
            ST.setdefault((gr, "wordgen", n), {})[s] = {"failed_attempts": 1600 - nl}
            ND.setdefault((gr, "wordgen", n), Counter()).update(str(v[1]) for v in u.values() if v[0] == "non")
            if gr == "g2" and s == 223 and n == 1000:
                SM["wg"], SM["P"] = u, P
col = lambda gr, c, n, k: [S[(gr, c, n)][s][k] for s in TEST]
diff = lambda a, b: [x - y for x, y in zip(a, b)]
L = ["R4 test, fresh seeds %s; k = %d (chosen on dev); mean +-95%% t (t(5)=2.571); per 1,600 attempts, DISTINCT new sentences; strong = sem with new POS structure (g2) / edit distance >= 2 (g1)" % (TEST, K)]
for gr in GRS:
    L += ["", "grammar %s" % gr[1], "| n | condition | distinct new | syn+sem | sem | syn share | sem share | strong | mean length | no-output rate | mean tries/attempt |", "|" + "---|" * 11]
    for n in SIZES:
        for c, lab in names:
            wgc = c == "wordgen"
            L.append("| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                n, lab, fmt(col(gr, c, n, "distinct_new"), 0), fmt(col(gr, c, n, "syn_consistent"), 0), fmt(col(gr, c, n, "sem"), 0), fmt(col(gr, c, n, "syn_share")), fmt(col(gr, c, n, "sem_share")),
                fmt(col(gr, c, n, "strong"), 1), fmt(col(gr, c, n, "len"), 2), fmt([ST[(gr, c, n)][s].get("failed_attempts", 0) / 1600 for s in TEST]),
                "n/a" if wgc else fmt([ST[(gr, c, n)][s]["tries_used"] / 1600 for s in TEST], 1)))
L.append("")
P_ = {}


def ok(nm, cond, det):
    P_[nm] = bool(cond)
    L.append("%s %s: %s" % (nm, "PASS" if cond else "FAIL", det))


lo = lambda d: mci(d)[0] - mci(d)[1] > 0
q, det = True, []
for gr, n, th in (("g1", 1000, .90), ("g1", 125, .85)):
    x = col(gr, CK, n, "syn_share")
    q &= mci(x)[0] >= th
    det.append("%s n=%d %s (>= %.2f)" % (gr, n, fmt(x), th))
for n in SIZES:
    x, w = col("g2", CK, n, "syn_share"), col("g2", "wordgen", n, "syn_share")
    q &= mci(x)[0] >= mci(w)[0] - .03
    det.append("g2 n=%d %s vs word gen %s - .03" % (n, fmt(x), fmt(w)))
ok("W1", q, "; ".join(det))
q, det = True, []
for gr in GRS:
    for n in SIZES:
        d = diff(col(gr, CK, n, "sem_share"), col(gr, "wordgen", n, "sem_share"))
        q &= mci(d)[0] >= -.03
        det.append("%s n=%d diff %s" % (gr, n, fmt(d)))
ok("W2", q, "; ".join(det) + " (need mean diff >= -.03)")
q, det = True, []
for gr in GRS:
    for n in SIZES:
        m_, w_ = mci(col(gr, CK, n, "syn_consistent"))[0], mci(col(gr, "wordgen", n, "syn_consistent"))[0]
        q &= m_ >= .8 * w_
        det.append("%s n=%d %s vs word gen %s ratio %.2f" % (gr, n, fmt(col(gr, CK, n, "syn_consistent"), 1), fmt(col(gr, "wordgen", n, "syn_consistent"), 1), m_ / w_))
ok("W3", q, "; ".join(det))
X = col("g2", CK, 1000, "strong")
d = diff(X, col("g2", "wordgen", 1000, "strong"))
a, b = mci(col("g1", CK, 1000, "strong"))[0], mci(col("g1", "wordgen", 1000, "strong"))[0]
ok("W4", lo(d) and a >= .9 * b, "g2 n=1000 new-structure sem: R4 %s minus word gen %s = %s; g1 n=1000 d>=2 sem: R4 %.1f vs .9 x word gen %.1f (word gen %.1f)" % (fmt(X, 1), fmt(col("g2", "wordgen", 1000, "strong"), 1), fmt(d, 1), a, .9 * b, b))
for nm, oc, lab in (("W5", names[1][0], "stored-sentence frame"), ("W6", "leaf", "leaf names")):
    d = diff(X, col("g2", oc, 1000, "strong"))
    ok(nm, lo(d), "g2 n=1000 new-structure sem: R4 %s minus %s %s = %s" % (fmt(X, 1), lab, fmt(col("g2", oc, 1000, "strong"), 1), fmt(d, 1)))
L.append("ALL PASS: %s" % all(P_.values()))
L.append("")
L.append("'non' detail, distinct new summed over 6 seeds, g2 n=1000:")
for c, lab in names:
    L.append("  %-30s %s" % (lab, json.dumps(dict(ND[("g2", c, 1000)].most_common()))))
L.append("")
r, P = R[("g2", 223, 1000)], SM["P"]
L.append("Samples g2 n=1000 seed 223 (15 random distinct new per condition; label, NEW = structure absent from training):")
for c, lab in names[:3]:
    L.append("  [%s]" % lab)
    L += ["    %-4s %s  %s" % (lb, "NEW" if struct(s.split()) not in P["struct"] else "old", s) for s, lb in r["conds"][c]["samples"]]
wl = sorted(SM["wg"])
L.append("  [word generator]")
L += ["    %-4s %s  %s" % (SM["wg"][g][0], "NEW" if struct(g.split()) not in P["struct"] else "old", g) for g in random.Random("wg223").sample(wl, min(15, len(wl)))]
L.append("")
L.append("Derivations (g2 seed 223 n=1000; K<id>[<y>y] chunk concept with <y> distinct word yields, C<id>[<w>w]:word slot concept with <w> distinct words):")
for c, lab in names[:2]:
    L.append("  [%s]" % lab)
    for s, dv in r["conds"][c]["derivations"]:
        L.append("    %s  <=  %s" % (s, dv))
txt = "\n".join(L) + "\n"
open(OUT + "/r4_summary.txt", "w").write(txt)
json.dump({"P": P_, "k": K}, open(OUT + "/r4_test.json", "w"))
print(txt)

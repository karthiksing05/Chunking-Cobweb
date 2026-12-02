"""r240 R3 aggregator.  usage: r240_cgen6_agg.py dev | test <b>   -> r3_dev.txt | r3_summary.txt + r3_test.json (V1-V6, paired 95% t, t(5)=2.571)"""
import json
import math
import random
import statistics
import sys
from collections import Counter

sys.path.insert(0, "src")
sys.path.insert(0, "experiments/v3/diag")
import r233_analyse as A  # noqa: E402
import r240_novelty6 as NV  # noqa: E402
G = A.G
OUT = "experiments/v3/results/story_gen/r240"
WG = OUT + "/wg6"
T = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}
MODE = sys.argv[1]
DEV, TEST, SIZES = (13, 17, 19), (181, 191, 193, 197, 199, 211), (125, 1000)


def mci(xs):
    xs = [x for x in xs if x is not None]
    if len(xs) < 2:
        return (xs[0] if xs else float("nan")), float("nan")
    return sum(xs) / len(xs), T[len(xs) - 1] * statistics.stdev(xs) / math.sqrt(len(xs))


def fmt(xs, d=3):
    m, h = mci(xs)
    return "%.*f +-%.*f" % (d, m, d, h)


def wg_load(s, n, seen):
    u, lines = {}, list(open("%s/mb0_s%d_n%d/story_s%d_n%d_arm0.jsonl" % (WG, s, n, s, n), encoding="utf-8"))[1:]
    for x in lines:
        g = json.loads(x).get("gen")
        if g and 3 <= len(g.split()) <= 8 and tuple(g.split()) not in seen:
            u[g] = G.judge(g.split())
    return u, len(lines)


def stats_from(sl, hp, idx):
    """sl = [(sentence string, label)]"""
    D = [NV.nearest(s.split(), idx) for s, _ in sl]
    c = [lb for _, lb in sl]
    syn = c.count("syn") + c.count("sem")
    N = len(c)
    return {"distinct_new": N, "syn_consistent": syn, "sem": c.count("sem"),
            "NCh": sum(1 for s, lb in sl if lb == "sem" and (A.heads(s.split()) or set()) - hp),
            "syn_share": syn / N if N else None, "sem_share": c.count("sem") / syn if syn else None,
            "d1": D.count(1) / N if N else None, "d2": D.count(2) / N if N else None, "d3": D.count(3) / N if N else None,
            "sem_d2plus": sum(1 for (s, lb), d in zip(sl, D) if lb == "sem" and d >= 2), "dist": D}


def prep(s, n):
    tr = [list(x) for x, _ in G.load_corpus(s, n)["train"][:n]]
    seen = {tuple(x) for x in tr}
    return seen, set().union(*(A.heads(x) or set() for x in tr)), NV.build_index(seen)


if MODE == "dev":
    BANDS = (4, 6, 8, 10)
    agg, L = {}, ["R3 dev grid (seeds 13/17/19; per 1,600 attempts; mean over seeds): distinct new | syn+sem | syn share | sem share | NCh | sem at edit distance >= 2 | ratio syn+sem / word generator"]
    for n in SIZES:
        for s in DEV:
            seen, hp, idx = prep(s, n)
            r = json.load(open("%s/r3_dev_s%d_n%d.json" % (OUT, s, n)))
            for b in BANDS:
                agg.setdefault((b, n), []).append(stats_from(r["conds"]["full:%d" % b]["sentences"], hp, idx))
            u, _ = wg_load(s, n, seen)
            agg.setdefault(("wg", n), []).append(stats_from([(g, v[0]) for g, v in u.items()], hp, idx))
    m = lambda lst, k: sum(x[k] for x in lst) / len(lst)
    for n in SIZES:
        w = agg[("wg", n)]
        L.append("n=%d word generator: %.0f | %.1f | %.3f | %.3f | %.1f | %.1f" % (n, m(w, "distinct_new"), m(w, "syn_consistent"), m(w, "syn_consistent") / m(w, "distinct_new"), m(w, "sem") / m(w, "syn_consistent"), m(w, "NCh"), m(w, "sem_d2plus")))
    score, ok = {}, {}
    for b in BANDS:
        row, ratios, shares = "b=%d" % b, [], []
        for n in SIZES:
            a, w = agg[(b, n)], agg[("wg", n)]
            sh = m(a, "syn_consistent") / max(m(a, "distinct_new"), 1e-9)
            ratios.append(m(a, "syn_consistent") / m(w, "syn_consistent"))
            shares.append(sh)
            row += " | n=%d: %.0f | %.1f | %.3f | %.3f | %.1f | %.1f | %.3f" % (n, m(a, "distinct_new"), m(a, "syn_consistent"), sh, m(a, "sem") / max(m(a, "syn_consistent"), 1e-9), m(a, "NCh"), m(a, "sem_d2plus"), ratios[-1])
        score[b], ok[b] = min(ratios), all(x >= .90 for x in shares)
        L.append(row + " | min ratio %.3f | syn share >= .90 at both sizes: %s" % (score[b], ok[b]))
    cand = [b for b in BANDS if ok[b]] or list(BANDS)
    best = max(cand, key=lambda b: score[b])
    L.append("CHOSEN b = %d%s" % (best, "" if any(ok.values()) else " (no band met the .90 syn share rule; max min-ratio over all bands)"))
    txt = "\n".join(L) + "\n"
    open(OUT + "/r3_dev.txt", "w").write(txt)
    print(txt)
    sys.exit()

B = int(sys.argv[2])
CK = "full:%d" % B
names = [(CK, "R3 full (band %d)" % B), ("stored:%d" % B, "stored-sentence frame (band %d)" % B), ("leaf", "leaf names (b = inf)"), ("wordgen", "word generator (frames off)")]
S, ND, ST, R, SM = {}, {}, {}, {}, {}
for n in SIZES:
    for s in TEST:
        seen, hp, idx = prep(s, n)
        r = json.load(open("%s/r3_test_s%d_n%d.json" % (OUT, s, n)))
        R[(s, n)] = r
        for c, v in r["conds"].items():
            S.setdefault((c, n), {})[s] = stats_from(v["sentences"], hp, idx)
            ND.setdefault((c, n), Counter()).update(v["non_detail"])
            ST.setdefault((c, n), {})[s] = r["stats"][c]
        u, nl = wg_load(s, n, seen)
        S.setdefault(("wordgen", n), {})[s] = stats_from([(g, v[0]) for g, v in u.items()], hp, idx)
        ST.setdefault(("wordgen", n), {})[s] = {"failed_attempts": 1600 - nl, "wg": True}
        ND.setdefault(("wordgen", n), Counter()).update(v[1] for v in u.values() if v[0] == "non")
        if s == 181 and n == 1000:
            SM["wg"] = u
col = lambda c, n, k: [S[(c, n)][s][k] for s in TEST]
diff = lambda a, b: [x - y for x, y in zip(a, b)]
rate = lambda c, n, f: [f(ST[(c, n)][s]) for s in TEST]
L = ["R3 test, fresh seeds %s; band b = %d (chosen on dev); mean +-95%% t (t(5)=2.571); per 1,600 attempts, DISTINCT new sentences" % (TEST, B),
     "| n | condition | distinct new | syn+sem | sem | syn share | sem share | NCh | edit dist 1 | 2 | 3+ | sem at dist >= 2 | no-output rate | mean tries/attempt | slot-accept rate |", "|" + "---|" * 15]
for n in SIZES:
    for c, lab in names:
        wgc = c == "wordgen"
        L.append("| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            n, lab, fmt(col(c, n, "distinct_new"), 0), fmt(col(c, n, "syn_consistent"), 0), fmt(col(c, n, "sem"), 0), fmt(col(c, n, "syn_share")), fmt(col(c, n, "sem_share")),
            fmt(col(c, n, "NCh"), 1), fmt(col(c, n, "d1")), fmt(col(c, n, "d2")), fmt(col(c, n, "d3")), fmt(col(c, n, "sem_d2plus"), 1),
            fmt(rate(c, n, lambda st: st.get("failed_attempts", 0) / 1600)), "n/a" if wgc else fmt(rate(c, n, lambda st: st["tries_used"] / 1600), 1),
            "n/a" if wgc else fmt(rate(c, n, lambda st: st["slot_acc"] / max(st["slot_try"], 1)))))
L.append("")
P = {}


def ok(nm, cond, det):
    P[nm] = bool(cond)
    L.append("%s %s: %s" % (nm, "PASS" if cond else "FAIL", det))


lo = lambda d: mci(d)[0] - mci(d)[1] > 0
a1, a2 = col(CK, 1000, "syn_share"), col(CK, 125, "syn_share")
ok("V1", mci(a1)[0] >= .90 and mci(a2)[0] >= .85, "syn share n=1000 %s (>= .90), n=125 %s (>= .85)" % (fmt(a1), fmt(a2)))
det, q = [], True
for n in SIZES:
    d = diff(col(CK, n, "sem_share"), col("wordgen", n, "sem_share"))
    det.append("n=%d %s minus word gen %s = %s" % (n, fmt(col(CK, n, "sem_share")), fmt(col("wordgen", n, "sem_share")), fmt(d)))
    q &= mci(d)[0] >= -.03
ok("V2", q, "; ".join(det) + " (need mean diff >= -.03)")
det, q = [], True
for n in SIZES:
    m, w = mci(col(CK, n, "syn_consistent"))[0], mci(col("wordgen", n, "syn_consistent"))[0]
    det.append("n=%d R3 %s vs 0.8 x word gen %.1f (word gen %s) ratio %.2f" % (n, fmt(col(CK, n, "syn_consistent"), 1), .8 * w, fmt(col("wordgen", n, "syn_consistent"), 1), m / w))
    q &= m >= .8 * w
ok("V3", q, "; ".join(det))
V4 = col(CK, 1000, "sem_d2plus")
for nm, oc, lab in (("V4", "wordgen", "word generator"), ("V5", names[1][0], "stored-sentence frame"), ("V6", "leaf", "leaf names")):
    d = diff(V4, col(oc, 1000, "sem_d2plus"))
    ok(nm, lo(d), "n=1000 sem at edit distance >= 2: R3 %s minus %s %s = %s" % (fmt(V4, 1), lab, fmt(col(oc, 1000, "sem_d2plus"), 1), fmt(d, 1)))
L.append("ALL PASS: %s" % all(P.values()))
L.append("")
L.append("'non' detail (judge second element), distinct new, summed over the 6 seeds, n=1000:")
for c, lab in names:
    L.append("  %-36s %s" % (lab, json.dumps(dict(ND[(c, 1000)].most_common()))))
L.append("")
r = R[(181, 1000)]
seen, hp, idx = prep(181, 1000)
L.append("Samples n=1000 seed 181 (15 random distinct new per condition; label, edit distance to nearest training sentence):")
for c, lab in names[:3]:
    L.append("  [%s]" % lab)
    L += ["    %-4s d=%d  %s" % (lb, NV.nearest(s.split(), idx), s) for s, lb in r["conds"][c]["samples"]]
wl = sorted(SM["wg"])
sd = random.Random("wg181")
L.append("  [word generator]")
L += ["    %-4s d=%d  %s" % (SM["wg"][g][0], NV.nearest(g.split(), idx), g) for g in sd.sample(wl, min(15, len(wl)))]
L.append("")
L.append("Derivations (seed 181 n=1000; K<id>[<y>y] chunk concept with <y> distinct yields among its committed members; C<id>[<w>w]:word slot concept with <w> distinct words):")
for c, lab in names[:2]:
    L.append("  [%s]" % lab)
    for s, dv in r["conds"][c]["derivations"]:
        L.append("    %s  <=  %s" % (s, dv))
L.append("")
L.append("Grammar sizes (mean over seeds): " + "; ".join("n=%d %s: %s" % (n, c, {k: round(mci([R[(s, n)]["grammar"][c][k] for s in TEST])[0], 2) for k in ("K", "slot_classes", "distinct_words_per_slot_class", "distinct_yields_per_chunk_concept", "rules_per_chunk_concept")}) for n in SIZES for c in (CK, "leaf")))
txt = "\n".join(L) + "\n"
open(OUT + "/r3_summary.txt", "w").write(txt)
json.dump({"P": P, "band": B}, open(OUT + "/r3_test.json", "w"))
print(txt)

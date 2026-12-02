"""r240 R5 aggregator.  usage: r240_cgen8_agg.py dev | test <kc> <k>  -> r5_dev.txt | r5_summary.txt + r5_test.json (W1-W6, paired 95% t, t(5)=2.571)"""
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
WG = OUT + "/wg7" if sys.argv[1] == "dev" else OUT + "/wg8"
T = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}
MODE = sys.argv[1]
DEV, TEST, SIZES, GRS = (13, 17, 19), (251, 257, 263, 269, 271, 277), (125, 1000), ("g1", "g2")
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


CELLS = [(kc, k) for kc in (2, 8, 32) for k in (2, 8)]
if MODE == "dev":
    agg, L = {}, ["R5 dev grid (seeds 13/17/19, mean over seeds, per 1,600): distinct new | syn+sem | syn share | sem share | strong (sem new structure g2 / d>=2 g1)"]
    for gr in GRS:
        for n in SIZES:
            for s in DEV:
                P = prep(gr, s, n)
                r = json.load(open("%s/r5_dev_%s_s%d_n%d.json" % (OUT, gr, s, n)))
                for kc, k in CELLS:
                    agg.setdefault((gr, n, (kc, k)), []).append(stats_from(gr, r["conds"]["full:%d:%d" % (kc, k)]["sentences"], P))
                u, _ = wg_load(gr, s, n, P["seen"])
                agg.setdefault((gr, n, "wg"), []).append(stats_from(gr, [(g, v[0]) for g, v in u.items()], P))
    m = lambda lst, key: sum(x[key] for x in lst) / len(lst)
    for gr in GRS:
        for n in SIZES:
            w = agg[(gr, n, "wg")]
            L.append("%s n=%d word generator: %.0f | %.1f | %.3f | %.3f | %.1f" % (gr, n, m(w, "distinct_new"), m(w, "syn_consistent"), m(w, "syn_consistent") / m(w, "distinct_new"), m(w, "sem") / m(w, "syn_consistent"), m(w, "strong")))
    ok, tgt, tot = {}, {}, {}
    for c in CELLS:
        row, good, t = "kc=%d k=%d" % c, True, 0.0
        for gr in GRS:
            for n in SIZES:
                a, w = agg[(gr, n, c)], agg[(gr, n, "wg")]
                sh, wsh = m(a, "syn_consistent") / max(m(a, "distinct_new"), 1e-9), m(w, "syn_consistent") / m(w, "distinct_new")
                good &= sh >= wsh - .03
                t += m(a, "syn_consistent")
                row += " | %s n=%d: %.0f | %.1f | %.3f | %.3f | %.1f" % (gr, n, m(a, "distinct_new"), m(a, "syn_consistent"), sh, m(a, "sem") / max(m(a, "syn_consistent"), 1e-9), m(a, "strong"))
        ok[c], tgt[c], tot[c] = good, m(agg[("g2", 1000, c)], "strong"), t
        L.append(row + " | syn share >= wg - .03 in every cell: %s" % good)
    cand = [c for c in CELLS if ok[c]] or list(CELLS)
    best = max(cand, key=lambda c: (round(tgt[c], 9), tot[c]))
    L.append("CHOSEN kc=%d k=%d%s" % (best + ("" if any(ok.values()) else " (no cell met the syn-share rule; max over all cells)",)))
    txt = "\n".join(L) + "\n"
    open(OUT + "/r5_dev.txt", "w").write(txt)
    print(txt)
    sys.exit()

KC, K = int(sys.argv[2]), int(sys.argv[3])
CK = "full:%d:%d" % (KC, K)
names = [(CK, "R5 full (kc=%d, k=%d)" % (KC, K)), ("R4", "R4 full (k=2)"), ("stored:%d:%d" % (KC, K), "stored-sentence frame (context-named)"), ("leaf", "leaf names"), ("wordgen", "word generator")]
S, ND, ST, R, SM, FC = {}, {}, {}, {}, {}, {}
XS = {}    # new-structure counts by label
for gr in GRS:
    for n in SIZES:
        for s in TEST:
            P = prep(gr, s, n)
            r = json.load(open("%s/r5_test_%s_s%d_n%d.json" % (OUT, gr, s, n)))
            r4 = json.load(open("%s/r4_test5_%s_s%d_n%d.json" % (OUT, gr, s, n)))
            R[(gr, s, n)] = r
            items = [(c, v) for c, v in r["conds"].items()] + [("R4", r4["conds"]["full:2"])]
            for c, v in items:
                S.setdefault((gr, c, n), {})[s] = stats_from(gr, v["sentences"], P)
                ND.setdefault((gr, c, n), Counter()).update(v["non_detail"])
                st = r["stats"][c] if c in r["stats"] else r4["stats"]["full:2"]
                ST.setdefault((gr, c, n), {})[s] = st
                if gr == "g2":
                    d = XS.setdefault((c, n), {})
                    sl = v["sentences"]
                    new = [lb for t, lb in sl if struct(t.split()) not in P["struct"]]
                    d[s] = {"newstruct_synsem": sum(1 for x in new if x != "non"), "newstruct_non": new.count("non"), "newstruct_sem": new.count("sem")}
            for c in r["frame_counts"]:
                FC.setdefault((gr, c, n), {})[s] = r["frame_counts"][c]
            u, nl = wg_load(gr, s, n, P["seen"])
            S.setdefault((gr, "wordgen", n), {})[s] = stats_from(gr, [(g, v[0]) for g, v in u.items()], P)
            ST.setdefault((gr, "wordgen", n), {})[s] = {"failed_attempts": 1600 - nl}
            ND.setdefault((gr, "wordgen", n), Counter()).update(str(v[1]) for v in u.values() if v[0] == "non")
            if gr == "g2":
                new = [v[0] for g, v in u.items() if struct(g.split()) not in P["struct"]]
                XS.setdefault(("wordgen", n), {})[s] = {"newstruct_synsem": sum(1 for x in new if x != "non"), "newstruct_non": new.count("non"), "newstruct_sem": new.count("sem")}
            if gr == "g2" and s == TEST[0] and n == 1000:
                SM["wg"], SM["P"] = u, P
col = lambda gr, c, n, k: [S[(gr, c, n)][s][k] for s in TEST]
diff = lambda a, b: [x - y for x, y in zip(a, b)]
L = ["R5 test, fresh seeds %s; kc=%d k=%d (chosen on dev); mean +-95%% t (t(5)=2.571); per 1,600 attempts, DISTINCT new sentences; strong = sem with new POS structure (g2) / edit distance >= 2 (g1)" % (TEST, KC, K)]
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
ok("W4", lo(d) and a >= .9 * b, "g2 n=1000 new-structure sem: R5 %s minus word gen %s = %s; g1 n=1000 d>=2 sem: R5 %.1f vs .9 x word gen %.1f (word gen %.1f)" % (fmt(X, 1), fmt(col("g2", "wordgen", 1000, "strong"), 1), fmt(d, 1), a, .9 * b, b))
for nm, oc, lab in (("W5", names[2][0], "stored-sentence frame"), ("W6", "leaf", "leaf names")):
    d = diff(X, col("g2", oc, 1000, "strong"))
    ok(nm, lo(d), "g2 n=1000 new-structure sem: R5 %s minus %s %s = %s" % (fmt(X, 1), lab, fmt(col("g2", oc, 1000, "strong"), 1), fmt(d, 1)))
# W7
fr_ed, fr_new, per = [], [], []
for s in TEST:
    r, P = R[("g2", s, 1000)], prep("g2", s, 1000)
    idx = NV.build_index(P["seen"])
    sl = [t for t, lb in r["conds"][CK]["sentences"] if lb == "sem" and struct(t.split()) not in P["struct"]]
    if not sl:
        fr_ed.append(None); fr_new.append(None); per.append((s, 0, None, None)); continue
    e2 = sum(1 for t in sl if NV.nearest(t.split(), idx) >= 2) / len(sl)
    lg = r["sent_log"][CK]
    ch = sum(1 for t in sl if any(sh is not None and not sn for sh, sn in lg[t]["chunk"])) / len(sl)
    fr_ed.append(e2); fr_new.append(ch); per.append((s, len(sl), e2, ch))
q = mci(fr_ed)[0] >= .5 and mci(fr_new)[0] >= .8
ok("W7", q, "g2 n=1000 R5 sem new-structure sentences: edit distance >= 2 share %s (need >= .50); derivation with a chunk of a never-seen shape in its part %s (need >= .80); per seed (seed, count, ed2 share, unseen-shape-chunk share) %s" % (fmt(fr_ed), fmt(fr_new), per))
L.append("ALL PASS: %s" % all(P_.values()))
L.append("")
L.append("New-structure counts on g2 (mean +-95%% t over seeds): syn+sem with a new structure | non with a new structure | sem with a new structure")
for n in SIZES:
    for c, lab in names:
        d = XS[(c, n)]
        L.append("  n=%d %-40s %s | %s | %s" % (n, lab, fmt([d[s]["newstruct_synsem"] for s in TEST], 1), fmt([d[s]["newstruct_non"] for s in TEST], 1), fmt([d[s]["newstruct_sem"] for s in TEST], 1)))
L.append("")
L.append("Context-part expansions (over all frames drawn, summed over seeds): share that pick a chunk")
for gr in GRS:
    for n in SIZES:
        for c, lab in names[:1] + names[3:4]:
            w_ = sum(FC[(gr, c, n)][s].get("word_exp", 0) for s in TEST); c_ = sum(FC[(gr, c, n)][s].get("chunk_exp", 0) for s in TEST)
            L.append("  %s n=%d %-30s word %d chunk %d chunk share %.3f" % (gr, n, lab, w_, c_, c_ / max(w_ + c_, 1)))
L.append("Same, over the distinct generated sentences of R5 full:")
for gr in GRS:
    for n in SIZES:
        w_ = c_ = 0
        for s in TEST:
            for v in R[(gr, s, n)]["sent_log"][CK].values():
                w_ += v["n_word"]; c_ += v["n_chunk"]
        L.append("  %s n=%d word %d chunk %d chunk share %.3f" % (gr, n, w_, c_, c_ / max(w_ + c_, 1)))
L.append("")
L.append("'non' detail, distinct new summed over 6 seeds, g2 n=1000:")
for c, lab in names:
    L.append("  %-40s %s" % (lab, json.dumps(dict(ND[("g2", c, 1000)].most_common()))))
L.append("")
r, P = R[("g2", TEST[0], 1000)], SM["P"]
L.append("Samples g2 n=1000 seed %d (15 random distinct new per condition; label, NEW = structure absent from training):" % TEST[0])
for c, lab in names[:1] + names[2:4]:
    L.append("  [%s]" % lab)
    L += ["    %-4s %s  %s" % (lb, "NEW" if struct(s.split()) not in P["struct"] else "old", s) for s, lb in r["conds"][c]["samples"]]
L.append("  [R5 full: 15 random distinct sem sentences with a NEW structure]")
nl = sorted(t for t, lb in r["conds"][CK]["sentences"] if lb == "sem" and struct(t.split()) not in P["struct"])
for t in random.Random("new5").sample(nl, min(15, len(nl))):
    L.append("    sem  NEW  %s   chunk expansions (shape, seen-as-filler): %s" % (t, r["sent_log"][CK][t]["chunk"]))
wl = sorted(SM["wg"])
L.append("  [word generator]")
L += ["    %-4s %s  %s" % (SM["wg"][g][0], "NEW" if struct(g.split()) not in P["struct"] else "old", g) for g in random.Random("wg251").sample(wl, min(15, len(wl)))]
L.append("")
L.append("Derivations (g2 seed %d n=1000; K<id>[<y>y] chunk concept with <y> distinct word yields, C<id>[<w>w]:word slot of context concept <id> with <w> fillers, C<id>{...} context part expanded to a chunk):" % TEST[0])
for c, lab in names[:1] + names[2:3]:
    L.append("  [%s: 5 random derivations of the sample]" % lab)
    for s, dv in r["conds"][c]["derivations"]:
        L.append("    %s  <=  %s" % (s, dv))
txt = "\n".join(L) + "\n"
open(OUT + "/r5_summary.txt", "w").write(txt)
json.dump({"P": P_, "kc": KC, "k": K, "w7_per_seed": per}, open(OUT + "/r5_test.json", "w"))
print(txt)

"""r240 R6 aggregator.  usage: r240_cgen9_agg.py dev | test <kK>  -> r6_dev.txt | r6_summary.txt + r6_test.json (W1-W7, paired 95% t, t(5)=2.571).
R6 arms from r6_test_*.json (cgen9), R5 full (2,2) / stored / leaf from r5_test_*.json (cgen8), R4 full k=2 from r4_test6_*.json (cgen7), word generator from wg9/."""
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
WG = OUT + "/wg7" if sys.argv[1] == "dev" else OUT + "/wg9"
T = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}
MODE = sys.argv[1]
DEV, TEST, SIZES, GRS = (13, 17, 19), (281, 283, 293, 307, 311, 313), (125, 1000), ("g1", "g2")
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


CELLS = [8, 32, 128, 512]
if MODE == "dev":
    agg, L = {}, ["R6 dev grid (seeds 13/17/19, mean over seeds, kc=2 k=2, per 1,600): distinct new | syn+sem | syn share | sem share | strong (sem new structure g2 / d>=2 g1)"]
    for gr in GRS:
        for n in SIZES:
            for s in DEV:
                P = prep(gr, s, n)
                r = json.load(open("%s/r6_dev_%s_s%d_n%d.json" % (OUT, gr, s, n)))
                for kK in CELLS:
                    agg.setdefault((gr, n, kK), []).append(stats_from(gr, r["conds"]["full:2:2:%d" % kK]["sentences"], P))
                u, _ = wg_load(gr, s, n, P["seen"])
                agg.setdefault((gr, n, "wg"), []).append(stats_from(gr, [(g, v[0]) for g, v in u.items()], P))
    m = lambda lst, key: sum(x[key] for x in lst) / len(lst)
    for gr in GRS:
        for n in SIZES:
            w = agg[(gr, n, "wg")]
            L.append("%s n=%d word generator: %.0f | %.1f | %.3f | %.3f | %.1f" % (gr, n, m(w, "distinct_new"), m(w, "syn_consistent"), m(w, "syn_consistent") / m(w, "distinct_new"), m(w, "sem") / m(w, "syn_consistent"), m(w, "strong")))
    ok, tgt, tot, marg = {}, {}, {}, {}
    for c in CELLS:
        row, good, t, mg = "kK=%d" % c, True, 0.0, 9.0
        for gr in GRS:
            for n in SIZES:
                a, w = agg[(gr, n, c)], agg[(gr, n, "wg")]
                sh, wsh = m(a, "syn_consistent") / max(m(a, "distinct_new"), 1e-9), m(w, "syn_consistent") / m(w, "distinct_new")
                good &= sh >= wsh - .03
                mg = min(mg, sh - (wsh - .03))
                t += m(a, "syn_consistent")
                row += " | %s n=%d: %.0f | %.1f | %.3f | %.3f | %.1f" % (gr, n, m(a, "distinct_new"), m(a, "syn_consistent"), sh, m(a, "sem") / max(m(a, "syn_consistent"), 1e-9), m(a, "strong"))
        ok[c], tgt[c], tot[c], marg[c] = good, m(agg[("g2", 1000, c)], "strong"), t, mg
        L.append(row + " | min syn-share margin vs wg - .03: %.3f | rule met: %s" % (mg, good))
    if any(ok.values()):
        best = max([c for c in CELLS if ok[c]], key=lambda c: (round(tgt[c], 9), tot[c]))
        L.append("CHOSEN kK=%d" % best)
    else:
        best = max(CELLS, key=lambda c: marg[c])
        L.append("CHOSEN kK=%d (no value met the syn-share rule; largest minimum margin)" % best)
    txt = "\n".join(L) + "\n"
    open(OUT + "/r6_dev.txt", "w").write(txt)
    print(txt)
    sys.exit()

KK = int(sys.argv[2])
CK = "full:2:2:%d" % KK
R5K = "full:2:2"
names = [("R6", "R6 full (kK=%d)" % KK), ("R5", "R5 full (kc=2, k=2)"), ("R4", "R4 full (k=2)"), ("stored", "stored-sentence frame (context-named)"), ("leaf", "leaf names"), ("wordgen", "word generator")]
S, ND, ST, R, R5R, SM, FC = {}, {}, {}, {}, {}, {}, {}
XS = {}    # new-structure counts by label
NSD = {}   # judge detail of 'non' new-structure outputs, g2
for gr in GRS:
    for n in SIZES:
        for s in TEST:
            P = prep(gr, s, n)
            r = json.load(open("%s/r6_test_%s_s%d_n%d.json" % (OUT, gr, s, n)))
            r5 = json.load(open("%s/r5_test_%s_s%d_n%d.json" % (OUT, gr, s, n)))
            r4 = json.load(open("%s/r4_test6_%s_s%d_n%d.json" % (OUT, gr, s, n)))
            R[(gr, s, n)], R5R[(gr, s, n)] = r, r5
            items = [("R6", r["conds"][CK], r["stats"][CK]), ("R5", r5["conds"][R5K], r5["stats"][R5K]), ("R4", r4["conds"]["full:2"], r4["stats"]["full:2"]),
                     ("stored", r5["conds"]["stored:2:2"], r5["stats"]["stored:2:2"]), ("leaf", r5["conds"]["leaf"], r5["stats"]["leaf"])]
            for c, v, st in items:
                S.setdefault((gr, c, n), {})[s] = stats_from(gr, v["sentences"], P)
                ND.setdefault((gr, c, n), Counter()).update(v["non_detail"])
                ST.setdefault((gr, c, n), {})[s] = st
                if gr == "g2":
                    d = XS.setdefault((c, n), {})
                    sl = v["sentences"]
                    new = [lb for t, lb in sl if struct(t.split()) not in P["struct"]]
                    d[s] = {"newstruct_synsem": sum(1 for x in new if x != "non"), "newstruct_non": new.count("non"), "newstruct_sem": new.count("sem")}
                    if c in ("R6", "R5"):
                        NSD.setdefault((c, n), Counter()).update(str(G2.judge(t.split())[1]) for t, lb in sl if lb == "non" and struct(t.split()) not in P["struct"])
            FC.setdefault((gr, "R6", n), {})[s] = r["frame_counts"][CK]
            FC.setdefault((gr, "R5", n), {})[s] = r5["frame_counts"][R5K]
            FC.setdefault((gr, "leaf", n), {})[s] = r5["frame_counts"]["leaf"]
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
L = ["R6 test, fresh seeds %s; kc=2 k=2 kK=%d (kK chosen on dev); mean +-95%% t (t(5)=2.571); per 1,600 attempts, DISTINCT new sentences; strong = sem with new POS structure (g2) / edit distance >= 2 (g1)" % (TEST, KK)]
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
    x = col(gr, "R6", n, "syn_share")
    q &= mci(x)[0] >= th
    det.append("%s n=%d %s (>= %.2f)" % (gr, n, fmt(x), th))
for n in SIZES:
    x, w = col("g2", "R6", n, "syn_share"), col("g2", "wordgen", n, "syn_share")
    q &= mci(x)[0] >= mci(w)[0] - .03
    det.append("g2 n=%d %s vs word gen %s - .03" % (n, fmt(x), fmt(w)))
ok("W1", q, "; ".join(det))
q, det = True, []
for gr in GRS:
    for n in SIZES:
        d = diff(col(gr, "R6", n, "sem_share"), col(gr, "wordgen", n, "sem_share"))
        q &= mci(d)[0] >= -.03
        det.append("%s n=%d diff %s" % (gr, n, fmt(d)))
ok("W2", q, "; ".join(det) + " (need mean diff >= -.03)")
q, det = True, []
for gr in GRS:
    for n in SIZES:
        m_, w_ = mci(col(gr, "R6", n, "syn_consistent"))[0], mci(col(gr, "wordgen", n, "syn_consistent"))[0]
        q &= m_ >= .8 * w_
        det.append("%s n=%d %s vs word gen %s ratio %.2f" % (gr, n, fmt(col(gr, "R6", n, "syn_consistent"), 1), fmt(col(gr, "wordgen", n, "syn_consistent"), 1), m_ / w_))
ok("W3", q, "; ".join(det))
X = col("g2", "R6", 1000, "strong")
d = diff(X, col("g2", "wordgen", 1000, "strong"))
a, b = mci(col("g1", "R6", 1000, "strong"))[0], mci(col("g1", "wordgen", 1000, "strong"))[0]
ok("W4", lo(d) and a >= .9 * b, "g2 n=1000 new-structure sem: R6 %s minus word gen %s = %s; g1 n=1000 d>=2 sem: R6 %.1f vs .9 x word gen %.1f (word gen %.1f)" % (fmt(X, 1), fmt(col("g2", "wordgen", 1000, "strong"), 1), fmt(d, 1), a, .9 * b, b))
for nm, oc, lab in (("W5", "stored", "stored-sentence frame"), ("W6", "leaf", "leaf names")):
    d = diff(X, col("g2", oc, 1000, "strong"))
    ok(nm, lo(d), "g2 n=1000 new-structure sem: R6 %s minus %s %s = %s" % (fmt(X, 1), lab, fmt(col("g2", oc, 1000, "strong"), 1), fmt(d, 1)))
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
ok("W7", q, "g2 n=1000 R6 sem new-structure sentences: edit distance >= 2 share %s (need >= .50); derivation with a chunk of a never-seen shape in its part %s (need >= .80); per seed (seed, count, ed2 share, unseen-shape-chunk share) %s; seeds with zero such sentences are excluded from the mean" % (fmt(fr_ed), fmt(fr_new), per))
L.append("ALL PASS: %s" % all(P_.values()))
L.append("")
L.append("New-structure counts on g2 (mean +-95%% t over seeds): syn+sem with a new structure | non with a new structure | sem with a new structure")
for n in SIZES:
    for c, lab in names:
        d = XS[(c, n)]
        L.append("  n=%d %-40s %s | %s | %s" % (n, lab, fmt([d[s]["newstruct_synsem"] for s in TEST], 1), fmt([d[s]["newstruct_non"] for s in TEST], 1), fmt([d[s]["newstruct_sem"] for s in TEST], 1)))
L.append("")
L.append("Per-seed g2 new-structure (syn+sem / non / sem), R6 | R5 | word generator:")
for n in SIZES:
    for s in TEST:
        L.append("  n=%d seed %d  R6 %s | R5 %s | wg %s" % (n, s, *[" / ".join(str(XS[(c, n)][s][k]) for k in ("newstruct_synsem", "newstruct_non", "newstruct_sem")) for c in ("R6", "R5", "wordgen")]))
L.append("")
L.append("Judge detail of 'non' outputs with a NEW structure, g2, summed over 6 seeds:")
for n in SIZES:
    for c in ("R6", "R5"):
        L.append("  n=%d %s %s" % (n, c, json.dumps(dict(NSD[(c, n)].most_common()))))
L.append("")
L.append("Expansions of word-shaped parts that pick a chunk (frame counts over all frames drawn, summed over seeds); R6 P parts always expand to a chunk and are counted inside chunk_exp")
for gr in GRS:
    for n in SIZES:
        for c, lab in (("R6", "R6 full"), ("R5", "R5 full"), ("leaf", "leaf names")):
            w_ = sum(FC[(gr, c, n)][s].get("word_exp", 0) for s in TEST); c_ = sum(FC[(gr, c, n)][s].get("chunk_exp", 0) for s in TEST)
            L.append("  %s n=%d %-12s word %d chunk %d chunk share %.3f" % (gr, n, lab, w_, c_, c_ / max(w_ + c_, 1)))
L.append("Same, over the distinct generated sentences:")
for gr in GRS:
    for n in SIZES:
        for c, lab, RR, key in (("R6", "R6 full", R, CK), ("R5", "R5 full", R5R, R5K)):
            w_ = c_ = 0
            for s in TEST:
                for v in RR[(gr, s, n)]["sent_log"][key].values():
                    w_ += v["n_word"]; c_ += v["n_chunk"]
            L.append("  %s n=%d %-8s word %d chunk %d chunk share %.3f" % (gr, n, lab, w_, c_, c_ / max(w_ + c_, 1)))
L.append("")
L.append("Grammar stats (mean over seeds) R6 full: " + json.dumps({gr + "_n%d" % n: {k: round(sum(R[(gr, s, n)]["grammar_stats"][CK].get(k) or 0 for s in TEST) / len(TEST), 2) for k in ("P_classes", "chunk_classes", "avg_distinct_yields_per_P", "avg_distinct_shapes_per_P")} for gr in GRS for n in SIZES}))
L.append("")
L.append("'non' detail, distinct new summed over 6 seeds, g2 n=1000:")
for c, lab in names:
    L.append("  %-40s %s" % (lab, json.dumps(dict(ND[("g2", c, 1000)].most_common()))))
L.append("")
r, P = R[("g2", TEST[0], 1000)], SM["P"]
L.append("Samples g2 n=1000 seed %d (15 random distinct new per condition; label, NEW = structure absent from training):" % TEST[0])
for c, lab, RR in (("R6", names[0][1], r), ("R5", names[1][1], R5R[("g2", TEST[0], 1000)])):
    L.append("  [%s]" % lab)
    cc = RR["conds"][CK if c == "R6" else R5K]
    L += ["    %-4s %s  %s" % (lb, "NEW" if struct(s.split()) not in P["struct"] else "old", s) for s, lb in cc["samples"]]
wl = sorted(SM["wg"])
L.append("  [word generator]")
L += ["    %-4s %s  %s" % (SM["wg"][g][0], "NEW" if struct(g.split()) not in P["struct"] else "old", g) for g in random.Random("wg281").sample(wl, min(15, len(wl)))]
L.append("")
pool = []   # all R6 sem new-structure sentences, g2 n=1000, all seeds
for s in TEST:
    rs = R[("g2", s, 1000)]
    pt = prep("g2", s, 1000)
    for t, lb in rs["conds"][CK]["sentences"]:
        if lb == "sem" and struct(t.split()) not in pt["struct"]:
            pool.append((s, t))
L.append("R6 sem sentences with a NEW structure, g2 n=1000, pooled over seeds: %d (%s)" % (len(pool), {s: sum(1 for x, _ in pool if x == s) for s in TEST}))
dmap = {}
for s in TEST:
    for t, dv in R[("g2", s, 1000)]["conds"][CK].get("new_struct_samples", []):
        dmap[(s, t)] = dv
sel = random.Random("new6").sample(sorted(pool), min(15, len(pool)))
L.append("15 random of them (seed, sentence, sent_log chunk expansions [tag shape of the chunk, seen as that part's filler under that rule in training]; n_word, n_chunk):")
for s, t in sel:
    lg = R[("g2", s, 1000)]["sent_log"][CK][t]
    L.append("    s%d sem NEW  %s   %s  nw=%d nc=%d" % (s, t, lg["chunk"], lg["n_word"], lg["n_chunk"]))
L.append("Derivations (K<id>[<y>y] chunk concept with <y> distinct word yields; C<id>[<w>w]:word slot; P<C>.<Kc>{...} composite part named (context, coarse content) expanded to a chunk) of up to 5 of them (those saved in new_struct_samples):")
for (s, t), dv in list(dmap.items())[:5]:
    L.append("    s%d %s  <=  %s" % (s, t, dv))
txt = "\n".join(L) + "\n"
open(OUT + "/r6_summary.txt", "w").write(txt)
json.dump({"P": P_, "kK": KK, "w7_per_seed": per}, open(OUT + "/r6_test.json", "w"))
print(txt)

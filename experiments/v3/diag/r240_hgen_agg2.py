"""AMENDED r240 R20 aggregator (amended count = g2 n=1000 new-structure syntactically consistent, judge syn or sem; sem-based reported as secondary). Copy of r240_hgen_agg.py with: dev target ns_synsem -> r20_dev2.*; H1/H4/H5/H7 on the amended count; H3 report-only; output r20_summary2.txt / r20_test2.json.
 r240 R20 aggregator (registration: r240_concept_chunks.md "USER DIRECTION + R20 registration" + "R20 implementation readings").
usage: r240_hgen_agg.py dev                                   -> r240/r20/r20_dev2.txt + r20_dev2.json (grid and the registered choice)
       r240_hgen_agg.py test <B:lc content> <B:lc context> <chosen naming content|context>
                                                              -> r240/r20_summary2.txt + r240/r20/r20_test2.json (H1-H7, paired 95% t, t(5)=2.571)"""
import glob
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
RD = OUT + "/r20"
MODE = sys.argv[1]
WG = OUT + "/wg7" if MODE == "dev" else OUT + "/wg20"
T = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}
DEV, TEST, SIZES, GRS = (13, 17, 19), (433, 439, 443, 449, 457, 461), (125, 1000), ("g1", "g2")
GM = {"g1": G1, "g2": G2}
SETTINGS = [(4, 0), (4, 1), (16, 0), (16, 1)]
NAMINGS = ("content", "context")


def mci(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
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
        seen = {tuple(x) for x in tr}
        return {"seen": seen, "struct": {struct(x) for x in tr}, "idx": NV.build_index(seen)}
    tr = [list(x) for x, _ in G1.load_corpus(s, n)["train"][:n]]
    seen = {tuple(x) for x in tr}
    return {"seen": seen, "idx": NV.build_index(seen)}


def novel(gr, P, t):
    if gr == "g2":
        return struct(t) not in P["struct"]
    return NV.nearest(t, P["idx"]) >= 2


def stats_from(gr, sl, P):
    c = [lb for _, lb in sl]
    N, syn = len(c), c.count("syn") + c.count("sem")
    ns = sum(1 for s, lb in sl if lb == "sem" and novel(gr, P, s.split()))
    d = {"distinct_new": N, "syn_consistent": syn, "sem": c.count("sem"), "strong": ns,
         "syn_share": syn / N if N else None, "sem_share": c.count("sem") / syn if syn else None,
         "len": sum(len(s.split()) for s, _ in sl) / N if N else None}
    if gr == "g2":
        new = [lb for s, lb in sl if struct(s.split()) not in P["struct"]]
        d.update({"ns_synsem": sum(1 for x in new if x != "non"), "ns_non": new.count("non"), "ns_sem": new.count("sem")})
    return d


def wg_load(gr, s, n, seen):
    u, lines = {}, list(open("%s/%s_s%d_n%d/story_s%d_n%d_arm0.jsonl" % (WG, gr, s, n, s, n), encoding="utf-8"))[1:]
    hi = 14 if gr == "g2" else 8
    for x in lines:
        g = json.loads(x).get("gen")
        if g and 3 <= len(g.split()) <= hi and tuple(g.split()) not in seen:
            u[g] = GM[gr].judge(g.split())
    return u, len(lines)


def load_cell(tag, gr, s, n):
    r = {"conds": {}, "stats": {}, "sent_log": {}, "h6": {}}
    fs = sorted(glob.glob("%s/r20_%s_%s_s%d_n%d.json" % (RD, tag, gr, s, n)) + glob.glob("%s/r20_%s_%s_s%d_n%d_*.json" % (RD, tag, gr, s, n)))
    if not fs:
        raise FileNotFoundError("%s %s s%d n%d" % (tag, gr, s, n))
    for f in fs:
        x = json.load(open(f))
        for k in r:
            r[k].update(x.get(k, {}))
    return r


m_ = lambda lst, key: sum(x[key] for x in lst) / len(lst)

if MODE == "dev":
    agg = {}
    for gr in GRS:
        for n in SIZES:
            for s in DEV:
                P = prep(gr, s, n)
                r = load_cell("dev", gr, s, n)
                for nm in NAMINGS:
                    for B, lc in SETTINGS:
                        cd = "h:%s:%d:%d" % (nm, B, lc)
                        agg.setdefault((gr, n, nm, (B, lc)), []).append(stats_from(gr, r["conds"][cd]["sentences"], P))
                u, _ = wg_load(gr, s, n, P["seen"])
                agg.setdefault((gr, n, "wg", None), []).append(stats_from(gr, [(g, v[0]) for g, v in u.items()], P))
    L = ["R20 dev grid (seeds 13/17/19, mean over seeds, per 1,600 attempts): distinct new | syn+sem | syn share | sem share | strong (sem with a new POS structure g2 / edit distance >= 2 g1)"]
    for gr in GRS:
        for n in SIZES:
            w = agg[(gr, n, "wg", None)]
            L.append("%s n=%d word generator: %.0f | %.1f | %.3f | %.3f | %.1f" % (gr, n, m_(w, "distinct_new"), m_(w, "syn_consistent"), m_(w, "syn_consistent") / m_(w, "distinct_new"), m_(w, "sem") / m_(w, "syn_consistent"), m_(w, "strong")))
    out, choice = {}, {}
    for nm in NAMINGS:
        ok, tgt, tot, marg = {}, {}, {}, {}
        for c in SETTINGS:
            row, good, t, mg = "%s B=%d lc=%d" % ((nm,) + c), True, 0.0, 1e9
            for gr in GRS:
                for n in SIZES:
                    a, w = agg[(gr, n, nm, c)], agg[(gr, n, "wg", None)]
                    sh, wsh = m_(a, "syn_consistent") / max(m_(a, "distinct_new"), 1e-9), m_(w, "syn_consistent") / m_(w, "distinct_new")
                    good &= sh >= wsh - .03
                    mg = min(mg, sh - (wsh - .03))
                    t += m_(a, "syn_consistent")
                    row += " | %s n=%d: %.0f | %.1f | %.3f | %.3f | %.1f" % (gr, n, m_(a, "distinct_new"), m_(a, "syn_consistent"), sh, m_(a, "sem") / max(m_(a, "syn_consistent"), 1e-9), m_(a, "strong"))
            ok[c], tgt[c], tot[c], marg[c] = good, m_(agg[("g2", 1000, nm, c)], "ns_synsem"), t, mg
            L.append(row + " | g2 n=1000 new-structure syn+sem / non / sem: %.1f / %.1f / %.1f | syn-share rule: %s (min margin %+.3f)" % (
                m_(agg[("g2", 1000, nm, c)], "ns_synsem"), m_(agg[("g2", 1000, nm, c)], "ns_non"), m_(agg[("g2", 1000, nm, c)], "ns_sem"), good, mg))
            out["%s:%d:%d" % ((nm,) + c)] = {"ok": good, "target": tgt[c], "synsem_total": t, "min_margin": mg}
        cand = [c for c in SETTINGS if ok[c]]
        if cand:
            best = max(cand, key=lambda c: (round(tgt[c], 9), tot[c]))
            how = "rule met"
        else:
            best = max(SETTINGS, key=lambda c: marg[c])
            how = "NO setting met the syn-share rule; fallback = largest minimum margin"
        choice[nm] = {"B": best[0], "lc": best[1], "target": tgt[best], "synsem_total": tot[best], "qualified": bool(cand), "how": how}
        L.append("CHOSEN for %s: B=%d lc=%d (%s; g2 n=1000 new-structure syn+sem %.2f)" % (nm, best[0], best[1], how, tgt[best]))
    q = [nm for nm in NAMINGS if choice[nm]["qualified"]] or list(NAMINGS)
    arm = max(q, key=lambda nm: (round(choice[nm]["target"], 9), choice[nm]["synsem_total"]))
    L.append("CHOSEN R20 arm: %s (B=%d lc=%d)" % (arm, choice[arm]["B"], choice[arm]["lc"]))
    txt = "\n".join(L) + "\n"
    open(RD + "/r20_dev2.txt", "w").write(txt)
    json.dump({"cells": out, "choice": choice, "arm": arm}, open(RD + "/r20_dev2.json", "w"), indent=1)
    print(txt)
    sys.exit()

SC, SX, ARM = sys.argv[2], sys.argv[3], sys.argv[4]
CC, CX = "h:content:%s" % SC, "h:context:%s" % SX
CH = CC if ARM == "content" else CX
LEAF = "h:contentleaf:%s" % SC if ARM == "content" else "h:contextleaf:%s" % SX
FRAME = "R4" if ARM == "content" else "R5"
names = [(CC, "R20-content (R4 names k=2, B:lc %s)" % SC), (CX, "R20-context (R5 names 2,2, B:lc %s)" % SX),
         ("h:contentleaf:%s" % SC, "R20 leaf names, content tables"), ("h:contextleaf:%s" % SX, "R20 leaf names, context tables"),
         ("R4", "R4 frame generator (k=2)"), ("R5", "R5 frame generator (2,2)"), ("wordgen", "word generator")]
S, ND, R, PP, WGU = {}, {}, {}, {}, {}
for gr in GRS:
    for n in SIZES:
        for s in TEST:
            P = PP[(gr, s, n)] = prep(gr, s, n)
            r = R[(gr, s, n)] = load_cell("test", gr, s, n)
            for c, _ in names[:-1]:
                v = r["conds"][c]
                S.setdefault((gr, c, n), {})[s] = stats_from(gr, v["sentences"], P)
                ND.setdefault((gr, c, n), Counter()).update(v["non_detail"])
            u, nl = wg_load(gr, s, n, P["seen"])
            WGU[(gr, s, n)] = u
            S.setdefault((gr, "wordgen", n), {})[s] = stats_from(gr, [(g, v[0]) for g, v in u.items()], P)
            ND.setdefault((gr, "wordgen", n), Counter()).update(str(v[1]) for v in u.values() if v[0] == "non")
col = lambda gr, c, n, k: [S[(gr, c, n)][s][k] for s in TEST]
diff = lambda a, b: [x - y for x, y in zip(a, b)]
lo = lambda d: mci(d)[0] - mci(d)[1] > 0
L = ["R20 test, fresh seeds %s; content setting B:lc %s, context setting B:lc %s (dev choices); chosen arm %s; mean +-95%% t (t(5)=2.571); per 1,600 attempts, DISTINCT new sentences;"
     " strong = sem with a new POS structure (g2) / word edit distance >= 2 (g1)" % (TEST, SC, SX, ARM)]
for gr in GRS:
    L += ["", "grammar %s" % gr[1], "| n | condition | distinct new | syn+sem | sem | syn share | sem share | strong | mean length |", "|" + "---|" * 9]
    for n in SIZES:
        for c, lab in names:
            L.append("| %d | %s | %s | %s | %s | %s | %s | %s | %s |" % (n, lab, fmt(col(gr, c, n, "distinct_new"), 0), fmt(col(gr, c, n, "syn_consistent"), 0), fmt(col(gr, c, n, "sem"), 0),
                                                              fmt(col(gr, c, n, "syn_share")), fmt(col(gr, c, n, "sem_share")), fmt(col(gr, c, n, "strong"), 1), fmt(col(gr, c, n, "len"), 2)))
L.append("")
PS = {}


def ok(nm, cond, det):
    PS[nm] = bool(cond)
    L.append("%s %s: %s" % (nm, "PASS" if cond else "FAIL", det))


X = col("g2", CH, 1000, "ns_synsem")
for nm, oc, lab in (("H1", "wordgen", "word generator"), ("H4", LEAF, "leaf-named R20"), ("H5", FRAME, "frame generator %s" % FRAME)):
    d = diff(X, col("g2", oc, 1000, "ns_synsem"))
    ok(nm, lo(d), "g2 n=1000 new-structure syn+sem (amended): R20-%s %s minus %s %s = %s (need CI excl. 0, above)" % (ARM, fmt(X, 1), lab, fmt(col("g2", oc, 1000, "ns_synsem"), 1), fmt(d, 1)))
for nm, key in (("H2", "syn_share"), ("H3r", "sem_share")):
    q, det = True, []
    for gr in GRS:
        for n in SIZES:
            d = diff(col(gr, CH, n, key), col(gr, "wordgen", n, key))
            q &= mci(d)[0] >= -.03
            det.append("%s n=%d %s vs wg %s, diff %s" % (gr, n, fmt(col(gr, CH, n, key)), fmt(col(gr, "wordgen", n, key)), fmt(d)))
    ok(nm, q, "; ".join(det) + " (need mean diff >= -.03 in every cell)" + (" [H3 is REPORT-ONLY under the amendment]" if nm == "H3r" else ""))
q, det, h6tab = True, [], {}
for n in SIZES:
    g_, t_, np_, nn_, gn_ = [], [], [], [], []
    for s in TEST:
        h = R[("g2", s, n)]["h6"].get(CH)
        g_.append(h["gen_agree_both"] if h else None)
        t_.append(h["train_agree_both"] if h else None)
        np_.append(h["patterns_both"] if h else 0)
        nn_.append(h["patterns_new"] if h else 0)
        gn_.append(h["gen_agree_new"] if h else None)
    d = [a - b if a is not None and b is not None else None for a, b in zip(g_, t_)]
    h6tab[n] = {"gen": g_, "train": t_, "diff": d, "patterns": np_, "new_patterns": nn_, "gen_new": gn_}
    q &= mci(d)[0] >= 0
    det.append("g2 n=%d same-pattern identical-bracketing rate, generated %s vs training %s, diff %s over %s patterns/seed; new-structure patterns (no training reference): %s over %s patterns/seed"
               % (n, fmt(g_), fmt(t_), fmt(d), fmt(np_, 1), fmt(gn_), fmt(nn_, 1)))
ok("H6", q, "; ".join(det) + " (need mean diff >= 0 at both sizes)")
fr, per = [], []
for s in TEST:
    P = PP[("g2", s, 1000)]
    sl = [t for t, lb in R[("g2", s, 1000)]["conds"][CH]["sentences"] if lb != "non" and struct(t.split()) not in P["struct"]]
    if not sl:
        fr.append(None)
        per.append((s, 0, None))
        continue
    e2 = sum(1 for t in sl if NV.nearest(t.split(), P["idx"]) >= 2) / len(sl)
    fr.append(e2)
    per.append((s, len(sl), round(e2, 3)))
ok("H7", mci(fr)[0] >= .5, "g2 n=1000 R20-%s new-structure syn+sem sentences at word edit distance >= 2: %s (need >= .50); per seed (seed, count, share) %s" % (ARM, fmt(fr), per))
L.append("ALL PASS (H3 report-only, before the Opus review): %s" % all(v for k, v in PS.items() if k != "H3r"))
L.append("")
L.append("New-structure counts on g2 (mean +-95% t over seeds): syn+sem | non | sem")
for n in SIZES:
    for c, lab in names:
        L.append("  n=%d %-48s %s | %s | %s" % (n, lab, fmt(col("g2", c, n, "ns_synsem"), 1), fmt(col("g2", c, n, "ns_non"), 1), fmt(col("g2", c, n, "ns_sem"), 1)))
L.append("")
L.append("R20 expansions over the distinct generated sentences (summed over seeds): context parts -> word | -> chunk (chunk share) | rule expansions | mean re-draws per sentence | share with >= 1 re-draw")
for gr in GRS:
    for n in SIZES:
        for c, lab in names[:4]:
            w_ = ch_ = ru_ = rd_ = nb = ns = 0
            for s in TEST:
                for v in R[(gr, s, n)]["sent_log"].get(c, {}).values():
                    w_ += v["n_word"]; ch_ += v["n_chunk"]; ru_ += v["n_rule"]; rd_ += v["redraws"]; nb += v["redraws"] > 0; ns += 1
            L.append("  %s n=%d %-48s %d | %d (%.3f) | %d | %.2f | %.3f" % (gr, n, lab, w_, ch_, ch_ / max(w_ + ch_, 1), ru_, rd_ / max(ns, 1), nb / max(ns, 1)))
L.append("")
L.append("Try statistics, g2 n=1000 (summed over seeds): " + "; ".join("%s %s" % (lab, json.dumps({k: sum(R[("g2", s, 1000)]["stats"][c].get(k, 0) for s in TEST) for k in ("tries", "ok_try", "dead_end", "redraws", "fill_reject", "fail_budget", "fail_exhausted", "short", "failed_attempts")}))
                                                                for c, lab in names[:4]))
L.append("")
L.append("'non' detail, distinct new summed over 6 seeds, g2 n=1000:")
for c, lab in names:
    L.append("  %-48s %s" % (lab, json.dumps(dict(ND[("g2", c, 1000)].most_common()))))
L.append("")
pool = []
for s in TEST:
    P = PP[("g2", s, 1000)]
    lg = R[("g2", s, 1000)]["sent_log"][CH]
    for t, lb in R[("g2", s, 1000)]["conds"][CH]["sentences"]:
        if lb != "non" and struct(t.split()) not in P["struct"]:
            pool.append((s, t, NV.nearest(t.split(), P["idx"]), lg[t]))
rr = random.Random("r20-samples")
smp = rr.sample(pool, min(15, len(pool)))
L.append("15 random new-structure syn+sem sentences of R20-%s (g2 n=1000, pooled over seeds; %d in the pool): seed | edit distance to nearest training (3 = >=3) | sentence | POS" % (ARM, len(pool)))
for s, t, ed, _ in smp:
    L.append("  %d | %d | %s | %s" % (s, ed, t, " ".join(struct(t.split()))))
L.append("5 derivations of new-structure syn+sem sentences (K<id>[<y>y] content concept with y distinct yields; C<id>[<w>w]:word = slot of context concept with w fillers; C<id>{..} = context part expanded to a chunk; redraws = backtracking re-draws in that try):")
for s, t, ed, lg in smp[:5]:
    L.append("  %s  <=  %s   (words %d, chunk expansions %d, rules %d, redraws %d)" % (t, lg["der"], lg["n_word"], lg["n_chunk"], lg["n_rule"], lg["redraws"]))
L.append("")
s0 = TEST[0]
L.append("Samples g2 n=1000 seed %d (15 random distinct new per condition; label, NEW = structure absent from training):" % s0)
for c, lab in names[:2] + names[4:6]:
    L.append("  [%s]" % lab)
    L += ["    %-4s %s  %s" % (lb, "NEW" if struct(x.split()) not in PP[("g2", s0, 1000)]["struct"] else "old", x) for x, lb in R[("g2", s0, 1000)]["conds"][c]["samples"]]
wu = WGU[("g2", s0, 1000)]
L.append("  [word generator]")
L += ["    %-4s %s  %s" % (wu[g][0], "NEW" if struct(g.split()) not in PP[("g2", s0, 1000)]["struct"] else "old", g) for g in random.Random("wg-r20").sample(sorted(wu), min(15, len(wu)))]
L.append("")
L.append("H6 examples (g2 n=1000 seed %d, R20-%s): pattern | generated bracketings | training bracketings" % (s0, ARM))
h = R[("g2", s0, 1000)]["h6"].get(CH, {"rows": []})
for row in [x for x in h["rows"] if x["train_agree"] is not None][:4] + [x for x in h["rows"] if x["new"]][:3]:
    L.append("  %s (new=%s, gen n=%d agree %.2f, train n=%d agree %s): %s || %s" % (row["pattern"], row["new"], row["n_gen"], row["gen_agree"], row["n_train"],
                                                                              "%.2f" % row["train_agree"] if row["train_agree"] is not None else "-", " ; ".join(row["gen_examples"][:2]), " ; ".join(row.get("train_examples", []))))
txt = "\n".join(L) + "\n"
open(OUT + "/r20_summary2.txt", "w").write(txt)
json.dump({"P": PS, "settings": {"content": SC, "context": SX}, "arm": ARM, "h6": h6tab, "h7_per_seed": per,
           "per_seed": {"%s|%s|%d" % (gr, c, n): S[(gr, c, n)] for gr in GRS for c, _ in names for n in SIZES}}, open(RD + "/r20_test2.json", "w"), indent=1)
print(txt)

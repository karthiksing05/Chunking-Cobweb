"""R22 aggregator (registry: r240_concept_chunks.md "R22 registration").  usage (compute node): r240_r22_agg.py dev | test <m>
dev : dev seeds 13/17/19, arms BASE, FC m=1/2/3, 5-gram; applies the registered dev rule -> r22/r22_dev.txt / .json
test: seeds 641/643/647/653/659/661, arms BASE FC X-perm X-id X-cat R20-FC 5-gram; C1, C1s, C2, C3, C4 (paired t(5) 95% CI) and C5 -> r240/r22_summary.txt / .json
Unit = distinct new sentences of 1,600 attempts (not training sentences, 3 <= length <= cap), judged by the grammar's judge().  syn share = (syn+sem)/distinct new;
sem share = sem/(syn+sem)."""
import glob
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict

import scipy.stats as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r230_grammar as G1  # noqa: E402
import r234_grammar2 as G2  # noqa: E402
import r240_r21d1 as D1  # noqa: E402

MODE = sys.argv[1]
OUT = "experiments/v3/results/story_gen/r240"
R22 = OUT + "/r22"
DEV, TEST = (13, 17, 19), (641, 643, 647, 653, 659, 661)
SEEDS = DEV if MODE == "dev" else TEST
GRS, NS = ("g1", "g2"), (125, 1000)
GM, HI = {"g1": G1, "g2": G2}, {"g1": 8, "g2": 14}
TAGS = {"g1": G1.TAG, "g2": G2.TAG}
PH = MODE
INF = float("inf")


def struct(gr, t):
    return tuple(TAGS[gr].get(w, "?") for w in t)


_corp = {}


def train_of(gr, s, n):
    if (gr, s, n) not in _corp:
        tr = [list(x) for x, _ in (G2.load_corpus_full(s, n) if gr == "g2" else G1.load_corpus(s, n))["train"][:n]]
        T = {tuple(x) for x in tr}
        del1, mask = set(), set()
        for t in T:
            for i in range(len(t)):
                del1.add(t[:i] + t[i + 1:])
                mask.add(t[:i] + ("*",) + t[i + 1:])
        _corp[(gr, s, n)] = (tr, T, {struct(gr, t) for t in T}, del1, mask)
    return _corp[(gr, s, n)]


def near1(t, T, del1, mask):
    if t in del1:
        return True
    for i in range(len(t)):
        if t[:i] + t[i + 1:] in T or t[:i] + ("*",) + t[i + 1:] in mask:
            return True
    return False


def cdir(gr, s, n):
    return "%s/%s/%s_s%d_n%d" % (R22, PH, gr, s, n)


def load_arm(gr, s, n, arm, tau=None):
    """{sentence: (label, detail)} of the arm's distinct new sentences."""
    tr, T, _, _, _ = train_of(gr, s, n)
    J, hi = GM[gr].judge, HI[gr]
    u = {}
    if arm == "ngram":
        p = cdir(gr, s, n) + "/ngram.json"
        if not os.path.exists(p):
            return None
        for sent, lb, det in json.load(open(p, encoding="utf-8"))["taus"][str(tau)]["sentences"]:
            u[sent] = (lb, det)
        return u
    if arm == "hgen":
        fs = glob.glob("%s/hgen/r22hg_%s_%s_s%d_n%d.json" % (R22, PH, gr, s, n))
        if not fs:
            return None
        d = json.load(open(fs[0], encoding="utf-8"))["conds"]["h:content:16:0"]["sentences"]
        for sent, _ in d:
            u[sent] = tuple(J(sent.split()))
        return u
    p = "%s/%s/story_s%d_n%d_arm0.jsonl" % (cdir(gr, s, n), arm, s, n)
    if not os.path.exists(p) or not os.path.exists(cdir(gr, s, n) + "/%s/.done" % arm):
        return None
    for x in list(open(p, encoding="utf-8"))[1:]:
        g = json.loads(x).get("gen")
        if g and 3 <= len(g.split()) <= hi and tuple(g.split()) not in T:
            u[g] = tuple(J(g.split()))
    return u


def cell_stats(gr, s, n, u):
    tr, T, trs, del1, mask = train_of(gr, s, n)
    N = len(u)
    lab = Counter(v[0] for v in u.values())
    synsem = lab["syn"] + lab["sem"]
    bs = defaultdict(lambda: [0, 0])                 # structure -> [syn+sem, sem]
    sem_s = [x for x, v in u.items() if v[0] == "sem"]
    ed2 = sum(1 for x in sem_s if not near1(tuple(x.split()), T, del1, mask))
    ns_sem = ns_ss = 0
    reasons = Counter()
    for x, (l, d) in u.items():
        if l == "non":
            continue
        k = struct(gr, x.split())
        bs[k][0] += 1
        bs[k][1] += l == "sem"
        if k not in trs:
            ns_ss += 1
            ns_sem += l == "sem"
        if l == "syn":
            for r in set(str(d).split("+")):
                reasons[r] += 1
    return {"distinct_new": N, "syn_sem": synsem, "sem": lab["sem"], "syn": lab["syn"], "non": lab["non"],
            "syn_share": synsem / N if N else None, "sem_share": lab["sem"] / synsem if synsem else None,
            "sem_per_new": lab["sem"] / N if N else None,
            "sem_ed2_share": ed2 / len(sem_s) if sem_s else None, "sem_ed2": ed2,
            "newstruct_sem": ns_sem, "newstruct_synsem": ns_ss,
            "len": sum(len(x.split()) for x in u) / N if N else None,
            "struct": {" ".join(k): v for k, v in bs.items()}, "reasons": dict(reasons)}


def std_sem(a, b):
    """structure-standardised sem share of a and b, BASE (b) weights, structures with >= 1 syn+sem in both."""
    com = [k for k in b["struct"] if k in a["struct"] and a["struct"][k][0] > 0 and b["struct"][k][0] > 0]
    tot = sum(b["struct"][k][0] for k in com)
    if not tot:
        return None, None
    fa = sum(b["struct"][k][0] / tot * a["struct"][k][1] / a["struct"][k][0] for k in com)
    fb = sum(b["struct"][k][0] / tot * b["struct"][k][1] / b["struct"][k][0] for k in com)
    return fa, fb


def mean(x):
    x = [v for v in x if v is not None]
    return sum(x) / len(x) if x else None


def tci(x):
    """mean and 95% t half-width (df = len-1)."""
    x = [v for v in x if v is not None]
    n = len(x)
    if n < 2:
        return (x[0] if x else None), None
    m = sum(x) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in x) / (n - 1))
    return m, st.t.ppf(0.975, n - 1) * sd / math.sqrt(n)


def f3(t, d=3):
    if t[0] is None:
        return "n/a"
    return "%.*f" % (d, t[0]) + (" +-%.*f" % (d, t[1]) if t[1] is not None else "")


def load_all(arms, tau=None):
    C = {}
    for gr in GRS:
        for n in NS:
            for s in SEEDS:
                for a in arms:
                    u = load_arm(gr, s, n, "ngram" if a.startswith("ngram") else a, tau.get(gr) if (tau and a.startswith("ngram")) else (float(a.split(":")[1]) if ":" in a else None))
                    if u is not None:
                        C[(gr, n, s, a)] = cell_stats(gr, s, n, u)
                        C[(gr, n, s, a)]["_u"] = u
    return C


def stats_json(gr, s, n, arm):
    p = "%s/%s/r22_stats.json" % (cdir(gr, s, n), arm)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


# ------------------------------------------------------------------------------------------------------------------ dev
def dev():
    ms = (1, 2, 3)
    arms = ["base"] + ["fc_m%d" % m for m in ms] + ["ngram:0.5", "ngram:0.7", "ngram:1.0"]
    C = load_all(arms)
    L = ["R22 dev (seeds 13/17/19; mean over seeds; per 1,600 attempts)", ""]
    gain, guards, margin = {}, {}, {}
    for gr in GRS:
        for n in NS:
            b = [C[(gr, n, s, "base")] for s in DEV]
            L.append("%s n=%d  BASE: distinct new %.0f  syn share %.3f  sem share %.3f  ed2 share %.3f  new-struct sem %.1f" % (
                gr, n, mean([x["distinct_new"] for x in b]), mean([x["syn_share"] for x in b]), mean([x["sem_share"] for x in b]),
                mean([x["sem_ed2_share"] for x in b]), mean([x["newstruct_sem"] for x in b])))
            for m in ms:
                a = [C[(gr, n, s, "fc_m%d" % m)] for s in DEV]
                g = mean([x["sem_share"] for x in a]) - mean([x["sem_share"] for x in b])
                c2 = mean([x["syn_share"] for x in a]) - mean([x["syn_share"] for x in b]) + .03
                c3a = mean([x["distinct_new"] for x in a]) / mean([x["distinct_new"] for x in b]) - 0.8
                c3b = (mean([x["sem_ed2_share"] for x in a]) - (mean([x["sem_ed2_share"] for x in b]) - .05)) if n == 1000 else None
                gain[(m, gr, n)] = g
                margin[(m, gr, n)] = [c2, c3a] + ([c3b] if c3b is not None else [])
                st_ = [stats_json(gr, s, n, "fc_m%d" % m) for s in DEV]
                L.append("   FC m=%d: distinct new %.0f  syn share %.3f  sem share %.3f  gain %+.3f | C2 margin %+.3f  C3 ratio margin %+.3f  C3 ed2 margin %s | typed types %.1f classes %.1f coverage %.3f stale share %.3f rekeyed %.0f" % (
                    m, mean([x["distinct_new"] for x in a]), mean([x["syn_share"] for x in a]), mean([x["sem_share"] for x in a]), g, c2, c3a,
                    "n/a" if c3b is None else "%+.3f" % c3b, mean([x["typed_types"] for x in st_]), mean([x["classes"] for x in st_]),
                    mean([x["coverage_tokens"] for x in st_]), mean([x["stale_share"] for x in st_]), mean([x["rekeyed"] for x in st_])))
                a_ = [C[(gr, n, s, "fc_m%d" % m)]["sem_share"] - C[(gr, n, s, "base")]["sem_share"] for s in DEV]
                L.append("      per-seed sem-share gains: " + " ".join("%+.3f" % v for v in a_))
            for tau in ("0.5", "0.7", "1.0"):
                a = [C[(gr, n, s, "ngram:" + tau)] for s in DEV]
                L.append("   5-gram tau=%s: distinct new %.0f  syn share %.3f  sem share %.3f" % (tau, mean([x["distinct_new"] for x in a]), mean([x["syn_share"] for x in a]), mean([x["sem_share"] for x in a])))
        L.append("")
    # D1 partition equality at the learner level
    L.append("Learner partition vs r240_r21d1.word_classes (raw frame):")
    for gr in GRS:
        for n in NS:
            for s in DEV:
                train, _, _ = D1.load(gr, s, n)
                for m in ms:
                    sj = stats_json(gr, s, n, "fc_m%d" % m)
                    if m > 2 or sj is None:
                        continue
                    ref = D1.word_classes(train, m, D1.raw_frame)
                    canon = lambda c: sorted(sorted(w for w in c if c[w] == r) for r in set(c.values()))
                    L.append("   %s s%d n%d m%d: equal=%s" % (gr, s, n, m, canon(ref) == canon(sj["partition"])))
    L.append("")
    # rule
    ok = {}
    for m in ms:
        ok[m] = all(v >= 0 for k, ms_ in margin.items() if k[0] == m for v in ms_)
    L.append("Guards (C2 and C3 in all four dev cells; margins >= 0): " + ", ".join("m=%d %s (min margin %+.3f)" % (m, "OK" if ok[m] else "FAIL", min(v for k, ms_ in margin.items() if k[0] == m for v in ms_)) for m in ms))
    mg = {m: mean([gain[(m, "g1", 1000)], gain[(m, "g2", 1000)]]) for m in ms}
    L.append("Mean of (g1 n=1000, g2 n=1000) sem-share gains: " + ", ".join("m=%d %+.4f (g1 %+.3f, g2 %+.3f)" % (m, mg[m], gain[(m, "g1", 1000)], gain[(m, "g2", 1000)]) for m in ms))
    stop = not any(gain[(m, "g1", 1000)] > 0 and gain[(m, "g2", 1000)] > 0 for m in ms)
    if stop:
        choice, how = None, "STOP: no setting has a positive mean gain at both g1 and g2 n=1000"
    else:
        q = [m for m in ms if ok[m]]
        if q:
            best = max(mg[m] for m in q)
            choice = min(m for m in q if mg[m] >= best - .005)
            how = "among guard-passing %s the largest gain %.4f; ties within .005 go to the smaller m" % (q, best)
        else:
            mm = {m: min(v for k, ms_ in margin.items() if k[0] == m for v in ms_) for m in ms}
            choice = max(ms, key=lambda m: mm[m])
            how = "no setting meets the guards: largest minimum guard margin %s" % {m: round(v, 4) for m, v in mm.items()}
    L.append("CHOICE: %s  (%s)" % (choice, how))
    # tau
    tgt = mean([C[(("g2"), 1000, s, "base")]["syn_share"] for s in DEV])
    tdiff = {t: abs(mean([C[("g2", 1000, s, "ngram:" + t)]["syn_share"] for s in DEV]) - tgt) for t in ("0.5", "0.7", "1.0")}
    tau = min(tdiff, key=tdiff.get)
    L.append("5-gram tau matched to BASE g2 n=1000 syn share %.3f: |diff| %s -> tau=%s" % (tgt, {t: round(v, 3) for t, v in tdiff.items()}, tau))
    txt = "\n".join(L)
    open(R22 + "/r22_dev.txt", "w", encoding="utf-8").write(txt + "\n")
    json.dump({"gain": {"%d_%s_%d" % k: v for k, v in gain.items()}, "margin": {"%d_%s_%d" % k: v for k, v in margin.items()}, "choice": choice, "stop": stop, "tau": tau, "how": how},
              open(R22 + "/r22_dev.json", "w"), indent=1)
    print(txt)


# ------------------------------------------------------------------------------------------------------------------ test
def test():
    m = int(sys.argv[2])
    tau = json.load(open(R22 + "/r22_dev.json"))["tau"]
    arms = ["base", "fc", "perm", "id", "cat", "hgen", "ngram:" + tau]
    NG = "ngram:" + tau
    C = load_all(arms)
    have = lambda gr, n, a: all((gr, n, s, a) in C for s in SEEDS)
    L = ["R22 test: seeds %s, FC m=%d, r=8; 5-gram tau=%s.  Mean +-95%% t(5) over 6 seeds; per 1,600 attempts, DISTINCT new sentences; syn share = (syn+sem)/distinct new; sem share = sem/(syn+sem);" % (list(SEEDS), m, tau),
         "strong = sem with a new POS structure (g2) / word edit distance >= 2 from training (g1); new-str sem = sem sentences with a new POS structure", ""]
    names = {"base": "BASE", "fc": "FC", "perm": "X-perm", "id": "X-id", "cat": "X-cat", "hgen": "R20-FC", NG: "5-gram (tau %s)" % tau}
    res = {"m": m, "tau": tau, "cells": {}}
    for gr in GRS:
        L.append("grammar %s" % gr[1])
        L.append("| n | arm | distinct new | syn+sem | sem | syn share | sem share | strong | sem ed>=2 share | mean length |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for n in NS:
            for a in arms:
                if not have(gr, n, a):
                    L.append("| %d | %s | not available |" % (n, names[a]))
                    continue
                x = [C[(gr, n, s, a)] for s in SEEDS]
                strong = [(y["newstruct_sem"] if gr == "g2" else y["sem_ed2"]) for y in x]
                L.append("| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                    n, names[a], f3(tci([y["distinct_new"] for y in x]), 0), f3(tci([y["syn_sem"] for y in x]), 0), f3(tci([y["sem"] for y in x]), 0),
                    f3(tci([y["syn_share"] for y in x])), f3(tci([y["sem_share"] for y in x])), f3(tci(strong), 1),
                    f3(tci([y["sem_ed2_share"] for y in x])), f3(tci([y["len"] for y in x]), 2)))
                res["cells"]["%s_n%d_%s" % (gr, n, a)] = {k: [y[k] for y in x] for k in ("distinct_new", "syn_sem", "sem", "syn_share", "sem_share", "sem_ed2_share", "newstruct_sem", "len")}
        L.append("")
    pd = lambda gr, n, a, b, key: [C[(gr, n, s, a)][key] - C[(gr, n, s, b)][key] for s in SEEDS]
    crit, rows = {}, []
    # C1
    for gr in ("g2", "g1"):
        d = pd(gr, 1000, "fc", "base", "sem_share")
        mn, h = tci(d)
        crit["C1_%s" % gr] = {"mean": mn, "half": h, "per_seed": d, "pass": mn - h > 0}
        rows.append("C1 %s n=1000: sem share FC - BASE = %+.4f +-%.4f (BASE %.3f) -> %s" % (gr, mn, h, mean([C[(gr, 1000, s, "base")]["sem_share"] for s in SEEDS]), "PASS" if mn - h > 0 else "FAIL"))
    ok1 = all(crit["C1_%s" % g]["pass"] for g in ("g1", "g2"))
    # C1s
    for gr in ("g2", "g1"):
        d = []
        for s in SEEDS:
            fa, fb = std_sem(C[(gr, 1000, s, "fc")], C[(gr, 1000, s, "base")])
            d.append(None if fa is None else fa - fb)
        mn, h = tci(d)
        crit["C1s_%s" % gr] = {"mean": mn, "half": h, "per_seed": d, "pass": mn is not None and mn > 0}
        rows.append("C1s %s n=1000: structure-standardised sem share FC - BASE = %+.4f +-%s (per seed %s) -> %s" % (gr, mn, "n/a" if h is None else "%.4f" % h, " ".join("%+.3f" % v for v in d), "PASS" if mn > 0 else "FAIL"))
    ok1s = all(crit["C1s_%s" % g]["pass"] for g in ("g1", "g2"))
    # C2
    ok2 = True
    for gr in GRS:
        for n in NS:
            d = pd(gr, n, "fc", "base", "syn_share")
            mn, h = tci(d)
            p = mn >= -.03
            ok2 &= p
            crit["C2_%s_n%d" % (gr, n)] = {"mean": mn, "half": h, "pass": p}
            rows.append("C2 %s n=%d: syn share FC - BASE = %+.4f +-%.4f (need mean >= -0.03) -> %s" % (gr, n, mn, h, "PASS" if p else "FAIL"))
    # C3
    ok3 = True
    for gr in GRS:
        for n in NS:
            fa = mean([C[(gr, n, s, "fc")]["distinct_new"] for s in SEEDS])
            ba = mean([C[(gr, n, s, "base")]["distinct_new"] for s in SEEDS])
            pr = min(C[(gr, n, s, "fc")]["distinct_new"] / C[(gr, n, s, "base")]["distinct_new"] for s in SEEDS)
            p = fa >= .8 * ba
            ok3 &= p
            crit["C3a_%s_n%d" % (gr, n)] = {"fc": fa, "base": ba, "ratio": fa / ba, "min_seed_ratio": pr, "pass": p}
            rows.append("C3 %s n=%d: distinct new FC %.0f vs BASE %.0f (ratio %.3f, lowest seed ratio %.3f; need >= 0.8) -> %s" % (gr, n, fa, ba, fa / ba, pr, "PASS" if p else "FAIL"))
        d = pd(gr, 1000, "fc", "base", "sem_ed2_share")
        fa, ba = mean([C[(gr, 1000, s, "fc")]["sem_ed2_share"] for s in SEEDS]), mean([C[(gr, 1000, s, "base")]["sem_ed2_share"] for s in SEEDS])
        p = fa >= ba - .05
        ok3 &= p
        crit["C3b_%s" % gr] = {"fc": fa, "base": ba, "pass": p}
        rows.append("C3 %s n=1000: share of sem sentences at word edit distance >= 2: FC %.3f vs BASE %.3f (need FC >= BASE - 0.05) -> %s" % (gr, fa, ba, "PASS" if p else "FAIL"))
    # C4
    for gr in ("g2", "g1"):
        d = pd(gr, 1000, "fc", "perm", "sem_share")
        mn, h = tci(d)
        crit["C4_%s" % gr] = {"mean": mn, "half": h, "per_seed": d, "pass": mn - h > 0}
        rows.append("C4 %s n=1000: sem share FC - X-perm = %+.4f +-%.4f -> %s" % (gr, mn, h, "PASS" if mn - h > 0 else "FAIL"))
    ok4 = all(crit["C4_%s" % g]["pass"] for g in ("g1", "g2"))
    L += ["CRITERIA"] + rows
    allp = ok1 and ok1s and ok2 and ok3 and ok4
    L.append("C1 %s | C1s %s | C2 %s | C3 %s | C4 %s  ->  ALL PASS (before the Opus review): %s" % tuple(["PASS" if x else "FAIL" for x in (ok1, ok1s, ok2, ok3, ok4)] + [allp]))
    res["criteria"] = crit
    res["pass"] = {"C1": ok1, "C1s": ok1s, "C2": ok2, "C3": ok3, "C4": ok4, "all": allp}
    # C5
    L += ["", "C5 (report only)", "- n=125 cells: sem share FC - BASE / FC - X-perm (mean +-95% t)"]
    for gr in GRS:
        d1, d2 = pd(gr, 125, "fc", "base", "sem_share"), pd(gr, 125, "fc", "perm", "sem_share")
        L.append("    %s n=125: FC-BASE %s ; FC-X-perm %s" % (gr, f3(tci(d1), 4), f3(tci(d2), 4)))
    L.append("- g2 new-structure sem count (mean per seed, n=1000 / n=125): " + "; ".join(
        "%s %s / %s" % (names[a], f3(tci([C[("g2", 1000, s, a)]["newstruct_sem"] for s in SEEDS]), 1), f3(tci([C[("g2", 125, s, a)]["newstruct_sem"] for s in SEEDS]), 1)) for a in arms if have("g2", 1000, a) and have("g2", 125, a)))
    L.append("- sem / distinct new (mean) per arm:")
    for gr in GRS:
        for n in NS:
            L.append("    %s n=%d: " % (gr, n) + "; ".join("%s %.3f" % (names[a], mean([C[(gr, n, s, a)]["sem_per_new"] for s in SEEDS])) for a in arms if have(gr, n, a)))
    L.append("- judge violation-reason histogram: sentences labelled syn (syntactically consistent, not semantically) carrying each reason, per distinct new sentence (mean over seeds); sem-share-relevant reasons only")
    rs = ["subject", "object", "rc-subject", "rc-object", "with", "at", "adjective"]
    for gr in GRS:
        for n in NS:
            L.append("    %s n=%d (reason: BASE / FC / X-perm)" % (gr, n))
            for r in rs:
                L.append("        %-11s %s" % (r, " / ".join("%.4f" % mean([C[(gr, n, s, a)]["reasons"].get(r, 0) / C[(gr, n, s, a)]["distinct_new"] for s in SEEDS]) for a in ("base", "fc", "perm"))))
    res["reasons"] = {"%s_n%d_%s" % (gr, n, a): {r: mean([C[(gr, n, s, a)]["reasons"].get(r, 0) / C[(gr, n, s, a)]["distinct_new"] for s in SEEDS]) for r in rs} for gr in GRS for n in NS for a in ("base", "fc", "perm")}
    # categories + mechanism + stale + index
    L.append("- category recovery of the final classes (V-measure vs semtype / vs syncat; over all types with singletons as own clusters | over typed types only), coverage = typed token share; stale share; frame-index bytes; re-keyed records")
    res["classes"], res["mech"] = {}, {}
    for gr in GRS:
        for n in NS:
            for a in ("fc", "perm"):
                x = [stats_json(gr, s, n, a) for s in SEEDS]
                def g(k, kk=None):  # orchestrator copy: skip seeds whose value is None (e.g. no classes formed)
                    v = [(y[k][kk] if kk else y[k]) for y in x if y is not None and y.get(k) is not None]
                    return mean(v) if v else float("nan")
                row = {"vm_sem_all": g("vm_sem_all", "v"), "vm_syn_all": g("vm_syn_all", "v"), "vm_sem_typed": g("vm_sem_typed", "v"), "vm_syn_typed": g("vm_syn_typed", "v"),
                       "hom_sem_typed": g("vm_sem_typed", "homogeneity"), "comp_sem_typed": g("vm_sem_typed", "completeness"),
                       "coverage": g("coverage_tokens"), "typed_types": g("typed_types"), "classes": g("classes"), "largest": g("largest_class"),
                       "stale_share": g("stale_share"), "index_bytes": g("index_bytes"), "rekeyed": g("rekeyed"), "stale_marked": g("stale_marked")}
                res["classes"]["%s_n%d_%s" % (gr, n, a)] = row
                L.append("    %s n=%d %-7s V(sem) all %.3f typed %.3f (hom %.3f, comp %.3f) | V(syn) all %.3f typed %.3f | coverage %.3f typed types %.1f classes %.1f largest %.1f | stale share %.4f rekeyed %.0f of %.0f marked | index %.0f bytes" % (
                    gr, n, names[a], row["vm_sem_all"], row["vm_sem_typed"], row["hom_sem_typed"], row["comp_sem_typed"], row["vm_syn_all"], row["vm_syn_typed"], row["coverage"],
                    row["typed_types"], row["classes"], row["largest"], row["stale_share"], row["rekeyed"], row["stale_marked"], row["index_bytes"]))
    L.append("- mechanism: same-semtype filler share at the occurrence leaf's parent / grandparent (content-word records; gold only scores)")
    for gr in GRS:
        for n in NS:
            row = {}
            for a in ("base", "fc", "perm", "id"):
                x = [stats_json(gr, s, n, a) for s in SEEDS]
                row[a] = (mean([y["mech_parent"] for y in x]), mean([y["mech_grandparent"] for y in x]))
            res["mech"]["%s_n%d" % (gr, n)] = row
            dp = tci([stats_json(gr, s, n, "fc")["mech_parent"] - stats_json(gr, s, n, "base")["mech_parent"] for s in SEEDS])
            dg = tci([stats_json(gr, s, n, "fc")["mech_grandparent"] - stats_json(gr, s, n, "base")["mech_grandparent"] for s in SEEDS])
            L.append("    %s n=%d: " % (gr, n) + "; ".join("%s %.3f / %.3f" % (names[a], row[a][0], row[a][1]) for a in row) + "  | FC-BASE parent %s grandparent %s" % (f3(dp, 4), f3(dg, 4)))
    # spot check
    L += ["", "- 10 random FC and 10 random BASE distinct new sentences (g2 n=1000, pooled over seeds, rng 22), judge label"]
    rng = random.Random(22)
    res["spot"] = {}
    for a in ("fc", "base"):
        pool = [(s, x, v[0]) for s in SEEDS for x, v in sorted(C[("g2", 1000, s, a)]["_u"].items())]
        pick = rng.sample(pool, 10)
        res["spot"][a] = pick
        L.append("  [%s] pool %d" % (names[a], len(pool)))
        for s, x, l in pick:
            L.append("      s%d %-4s %s" % (s, l, x))
    txt = "\n".join(L)
    open(OUT + "/r22_summary.txt", "w", encoding="utf-8").write(txt + "\n")
    json.dump(res, open(OUT + "/r22_summary.json", "w"), indent=1, default=str)
    print(txt)


if __name__ == "__main__":
    dev() if MODE == "dev" else test()

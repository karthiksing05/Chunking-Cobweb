"""R21 D1 (registry: r240_concept_chunks.md "R21 D1 registration"): corpus-only whole-sentence-frame substitution diagnostic.  No learner.
usage: r240_r21d1.py cell <g1|g2> <seed>   -> results/story_gen/r240/r21/d1_<gr>_s<seed>.json   (runs n = 125 and 1000)
       r240_r21d1.py agg                   -> results/story_gen/r240/r21/d1.txt
Gold TAG / gold spans are used ONLY to score (R-a, purity, AUC, TAG composition); the frame graph sees raw tokens only."""
import json, os, sys
from collections import Counter, defaultdict
sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r230_grammar as G1  # noqa: E402
import r234_grammar2 as G2  # noqa: E402
from r240_rep8 import is_verb, mv_index  # noqa: E402  (R-a's own definitions)

OUT = "experiments/v3/results/story_gen/r240/r21"
MS, NS, DEV = (1, 2), (125, 1000), (13, 17, 19)


def load(gr, seed, n):
    if gr == "g2":
        train = [list(s) for s, _ in G2.load_corpus(seed, n)["train"]][:n]
        return train, G2.gold, G2.TAG
    import r233_goldparse as GP
    train = [list(s) for s, _ in G1.load_corpus(seed, n)["train"]][:n]
    return train, GP.gold, G1.TAG


class UF:
    def __init__(s): s.p = {}
    def f(s, x):
        s.p.setdefault(x, x)
        while s.p[x] != x:
            s.p[x] = s.p[s.p[x]]
            x = s.p[x]
        return x
    def u(s, a, b): s.p[s.f(a)] = s.f(b)


def word_classes(train, m, frame_fn):
    fr = defaultdict(set)
    for s in train:
        for i in range(len(s)):
            fr[frame_fn(s, i, i + 1)].add(s[i])
    pc = Counter()
    for ws in fr.values():
        ws = sorted(ws)
        for a in range(len(ws)):
            for b in range(a + 1, len(ws)):
                pc[(ws[a], ws[b])] += 1
    uf = UF()
    for s in train:
        for w in s: uf.f(w)
    for (a, b), c in pc.items():
        if c >= m: uf.u(a, b)
    cls = {w: uf.f(w) for w in uf.p}
    return cls


def raw_frame(s, i, j): return (tuple(s[:i]), tuple(s[j:]))


def win_frame(s, i, j):
    t = ["<s>"] + s + ["</s>"]
    return (tuple(t[max(0, i + 1 - 5):i + 1]), tuple(t[j + 1:j + 6]))


def word_stats(train, cls, TAG):
    members = defaultdict(set)
    for w, c in cls.items(): members[c].add(w)
    tok = Counter(w for s in train for w in s)
    role = defaultdict(Counter)
    for s in train:
        m = mv_index(s)
        for i, w in enumerate(s):
            role[cls[w]]["MV" if i == m else ("verb" if is_verb(w) else "non")] += 1
    mvc = [c for c, r in role.items() if r["MV"]]
    tot = sum(sum(role[c].values()) for c in mvc)
    non = sum(role[c]["non"] for c in mvc)
    mvset = set(mvc)
    wt = sum(v for w, v in tok.items() if w in ("with", "that"))
    wt_in = sum(v for w, v in tok.items() if w in ("with", "that") and cls[w] in mvset)
    linked = sum(v for w, v in tok.items() if len(members[cls[w]]) > 1)
    return {"Ra": non / max(tot, 1), "with_that_in_MV": wt_in / max(wt, 1), "coverage": linked / max(sum(tok.values()), 1),
            "classes": len(members), "linked_classes": sum(1 for v in members.values() if len(v) > 1),
            "largest": max(len(v) for v in members.values())}


def category(s, i, j, gset, TAG):
    if (i, j) in gset:
        return {"DT": "NP", "JJ": "NP", "IN": "PP", "VB": "VP", "WDT": "RC"}.get(TAG[s[i]], "C:" + TAG[s[i]])
    return "X:" + " ".join(TAG[w] for w in s[i:j])


def span_stage(train, cls, m, gold, TAG):
    frames = defaultdict(dict)       # class-level frame -> {filler tuple: category}
    for s in train:
        n = len(s); gs = gold(s)
        cs = [cls[w] for w in s]
        for i in range(n):
            for j in range(i + 1, n + 1):
                if j - i >= n: continue
                k = (tuple(cs[:i]), tuple(cs[j:]))
                f = tuple(s[i:j])
                if f not in frames[k]:
                    frames[k][f] = category(s, i, j, gs, TAG) if j - i > 1 else "W"
    pc = Counter()
    if m > 1:
        for d in frames.values():
            fs = sorted(d)
            for a in range(len(fs)):
                for b in range(a + 1, len(fs)):
                    pc[(fs[a], fs[b])] += 1

    def has_sub(k, f):
        for g in frames[k]:
            if g != f and (m == 1 or pc[(min(f, g), max(f, g))] >= m): return True
        return False
    # multiword link purity
    tot = same = 0
    for d in frames.values():
        mw = sorted(f for f in d if len(f) > 1)
        if m == 1:
            cc = Counter(d[f] for f in mw)
            k = len(mw); tot += k * (k - 1) // 2; same += sum(v * (v - 1) // 2 for v in cc.values())
        else:
            for a in range(len(mw)):
                for b in range(a + 1, len(mw)):
                    if pc[(mw[a], mw[b])] >= m:
                        tot += 1; same += d[mw[a]] == d[mw[b]]
    # AUC: gold constituents vs non-gold prefixes (0, j), 2 <= j < n  (no learner: every non-gold prefix is the "committed prefix" proxy)
    pos = [0, 0]; neg = [0, 0]
    for s in train:
        n = len(s); gs = gold(s); cs = [cls[w] for w in s]
        for (i, j) in gs:
            k = (tuple(cs[:i]), tuple(cs[j:])); pos[0] += 1; pos[1] += has_sub(k, tuple(s[i:j]))
        for j in range(2, n):
            if (0, j) in gs: continue
            k = ((), tuple(cs[j:])); neg[0] += 1; neg[1] += has_sub(k, tuple(s[:j]))
    p1 = pos[1] / max(pos[0], 1); q1 = neg[1] / max(neg[0], 1)
    auc = p1 * (1 - q1) + .5 * (p1 * q1 + (1 - p1) * (1 - q1))
    return {"purity": same / max(tot, 1), "pur_pairs": tot, "auc": auc, "gold_has_sub": p1, "prefix_has_sub": q1,
            "n_gold": pos[0], "n_prefix": neg[0], "max_frame_fillers": max(len(d) for d in frames.values())}


def examples(train, cls, TAG, k=10):
    members = defaultdict(set)
    for w, c in cls.items(): members[c].add(w)
    cnt = Counter(w for s in train for w in s)
    out = []
    for c, ws in sorted(members.items(), key=lambda kv: -len(kv[1]))[:k]:
        comp = Counter()
        for w in ws: comp[TAG[w]] += cnt[w]
        out.append({"size": len(ws), "tags_by_token_mass": dict(comp.most_common()), "sample": sorted(ws, key=lambda w: -cnt[w])[:8]})
    return out


def cell(gr, seed):
    res = {"grammar": gr, "seed": seed, "cells": {}}
    for n in NS:
        train, gold, TAG = load(gr, seed, n)
        for m in MS:
            cls = word_classes(train, m, raw_frame)
            r = word_stats(train, cls, TAG)
            r.update(span_stage(train, cls, m, gold, TAG))
            w5 = word_stats(train, word_classes(train, m, win_frame), TAG)
            r["w5"] = w5
            if n == 1000: r["examples"] = examples(train, cls, TAG)
            res["cells"]["n%d_m%d" % (n, m)] = r
            print(gr, seed, n, m, json.dumps({k: v for k, v in r.items() if k != "examples"}), flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open("%s/d1_%s_s%d.json" % (OUT, gr, seed), "w"), indent=1)


def agg():
    R = {(gr, s): json.load(open("%s/d1_%s_s%d.json" % (OUT, gr, s))) for gr in ("g2", "g1") for s in DEV}
    mean = lambda xs: sum(xs) / len(xs)
    L = ["R21 D1 (dev seeds 13/17/19; mean over seeds; gates judged per seed at n=1000)",
         "| grammar | n | m | R-a | with/that in MV class | word coverage | multiword purity | AUC | gold has sub | prefix has sub | w5 R-a | w5 coverage | w5 with/that |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    gate = {}
    for gr in ("g2", "g1"):
        for n in NS:
            for m in MS:
                c = [R[(gr, s)]["cells"]["n%d_m%d" % (n, m)] for s in DEV]
                f = lambda k: mean([x[k] for x in c])
                L.append("| %s | %d | %d | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f |" % (
                    gr, n, m, f("Ra"), f("with_that_in_MV"), f("coverage"), f("purity"), f("auc"), f("gold_has_sub"), f("prefix_has_sub"),
                    mean([x["w5"]["Ra"] for x in c]), mean([x["w5"]["coverage"] for x in c]), mean([x["w5"]["with_that_in_MV"] for x in c])))
                if n == 1000:
                    ok = {"R-a<=.31": all(x["Ra"] <= .31 for x in c), "coverage>=.90": all(x["coverage"] >= .90 for x in c),
                          "purity>=.90": all(x["purity"] >= .90 for x in c), "AUC>=.60": all(x["auc"] >= .60 for x in c)}
                    gate[(gr, m)] = ok
    L += ["", "Gates (n=1000, all three seeds):"]
    for (gr, m), ok in gate.items():
        L.append("  %s m=%d: %s -> %s" % (gr, m, " | ".join("%s %s" % (k, "PASS" if v else "FAIL") for k, v in ok.items()), "ALL PASS" if all(ok.values()) else "FAIL"))
    L += ["", "Per-seed n=1000 (R-a / coverage / purity / AUC):"]
    for gr in ("g2", "g1"):
        for m in MS:
            for s in DEV:
                x = R[(gr, s)]["cells"]["n1000_m%d" % m]
                L.append("  %s m=%d s%d: %.3f / %.3f / %.3f / %.3f (largest word class %d, max frame fillers %d)" % (gr, m, s, x["Ra"], x["coverage"], x["purity"], x["auc"], x["largest"], x["max_frame_fillers"]))
    for gr in ("g2", "g1"):
        for m in MS:
            L += ["", "Top 10 word substitution classes, %s seed 13 n=1000 m=%d (largest first; TAG = token mass):" % (gr, m)]
            for e in R[(gr, 13)]["cells"]["n1000_m%d" % m]["examples"]:
                L.append("  size %d  %s  e.g. %s" % (e["size"], e["tags_by_token_mass"], " ".join(e["sample"])))
    open(OUT + "/d1.txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    cell(sys.argv[2], int(sys.argv[3])) if sys.argv[1] == "cell" else agg()

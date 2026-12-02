"""Round 240 R12 step 1 (r240_concept_chunks.md "R11a spot-check + USER DIRECTION + R12 registration"): role description from the
LEARNER'S OWN committed analysis (cfg_w5, unchanged, one pass of L.learn as r240_rep8 base), kept out of the parser's tree.
Each committed word record is described by A3 (r240_rep9c: surface window l2,l1,r1,r2 + outer windows (2 tokens each side) of the 3 smallest
units of the committed analysis strictly containing it, attributes a{k}_l2.. , no siblings) and scored exactly as rep9c (occurrence-level CU tree =
headline; scipy type clustering = secondary).  Committed analysis of a sentence = spans of its committed composites + whole sentence.
usage: r240_rep12.py cell <g1|g2> <seed> <n>   (learner analyses)  -> results/story_gen/r240/rep12/cell_*.json
       r240_rep12.py gold <g1|g2> <seed> <n>   (gold analyses, A3, rep9c reproduction through this code path) -> gold_*.json
       r240_rep12.py agg"""
import json
import os
import statistics
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r240_rep9c as C9  # noqa: E402
import r240_rep8 as R8  # noqa: E402
from r240_rep8 import KCS, DEV, GRS, NS, is_verb, mv_index, path_of  # noqa: E402

OUT = "experiments/v3/results/story_gen/r240/rep12"


def brack(toks, spans):
    n = len(toks)
    S = sorted(set(spans) | {(0, n)}, key=lambda s: (s[0], -s[1]))
    def rec(a, b):
        out, i = [], a
        ch = [s for s in S if a <= s[0] and s[1] <= b and s != (a, b)]
        mx = [s for s in ch if not any(t != s and t[0] <= s[0] and s[1] <= t[1] for t in ch)]
        for s in sorted(mx):
            while i < s[0]:
                out.append(toks[i]); i += 1
            out.append("[" + rec(*s) + "]"); i = s[1]
        while i < b:
            out.append(toks[i]); i += 1
        return " ".join(out)
    return "[" + rec(0, n) + "]"


def containing(spans, n, i):
    S = set(spans) | {(0, n)}
    u, res = (i, i + 1), []
    for _ in range(3):
        c = [v for v in S if v[0] <= u[0] and u[1] <= v[1] and v != u]
        if not c:
            break
        u = min(c, key=lambda v: v[1] - v[0]); res.append(u)
    return res


def sanity(train, spansets, tag):
    shown = 0
    for s, sp in zip(train, spansets):
        if "with" not in s:
            continue
        print("SANITY[%s] %s" % (tag, " ".join(s)))
        print("  committed tree:", brack(s, sp))
        for lab, i in (("with", s.index("with")), ("main verb %s" % s[mv_index(s)], mv_index(s))):
            for k, u in enumerate(containing(sp, len(s), i), 1):
                n = len(s)
                w = lambda p: s[p] if 0 <= p < n else ("<s>" if p < 0 else "</s>")
                print("  %s unit%d span %s '%s' outer window: %s %s [..] %s %s" % (lab, k, u, " ".join(s[u[0]:u[1]]), w(u[0] - 2), w(u[0] - 1), w(u[1]), w(u[1] + 1)))
        shown += 1
        if shown == 3:
            break
    sys.stdout.flush()


def score_cell(train, spansets, positions, gr, seed, n, TAG, extra):
    import numpy as np
    from scipy.cluster.hierarchy import linkage, fcluster
    from trellis2.cu_cobweb import CUCobwebTree
    occ, X = [], []
    for s, sp, pos in zip(train, spansets, positions):
        m = mv_index(s)
        fs = C9.features(s, sp, 3, 2, sib=False)
        for i in pos:
            occ.append((s[i], "MV" if i == m else ("verb" if is_verb(s[i]) else "non")))
            X.append(fs[i])
    cnt = Counter(t for t, _ in occ)
    types = sorted(cnt)
    attrs = sorted({a for x in X for a in x})
    res = dict(extra, grammar=gr, seed=seed, n=n, tokens=len(occ), types=len(types), attrs=len(attrs), type={}, occ={})
    f = defaultdict(Counter)
    for (t, _), x in zip(occ, X):
        for a, val in x.items():
            f[t][a + "=" + val] += 1
    keys = sorted({k for t in types for k in f[t]})
    ix = {k: i for i, k in enumerate(keys)}
    M = np.zeros((len(types), len(keys)))
    for a, t in enumerate(types):
        for k, c in f[t].items():
            M[a, ix[k]] = c / cnt[t]
    Z = linkage(M, "average", metric="cosine")
    for k in KCS:
        lab = dict(zip(types, fcluster(Z, max(2, len(types) // k), "maxclust")))
        res["type"][str(k)] = C9.score(occ, [lab[t] for t, _ in occ], TAG)
    T = CUCobwebTree(tuple(attrs), seed=seed)
    T.partial = False
    T.sample_restructure = True
    leaves = [T.ifit(x, 1.0) for x in X]
    cw = defaultdict(set)
    paths = [path_of(l) for l in leaves]
    for (t, _), p in zip(occ, paths):
        for nd in p:
            cw[nd.id].add(t)
    for k in KCS:
        cls = [next((nd for nd in p if len(cw[nd.id]) >= k), p[-1]).id for p in paths]
        res["occ"][str(k)] = C9.score(occ, cls, TAG)
    return res


def cell(mode, gr, seed, n):
    train, gold, TAG = C9.load(gr, seed, n)
    t0 = time.time()
    if mode == "gold":
        spansets = [gold(s) for s in train]
        positions = [range(len(s)) for s in train]
        extra = {"mode": "gold"}
    else:
        import json as J
        from trellis2.trellis3_r233 import Trellis3R233
        import r240_cgen3 as R3
        FILL = R3.FILL
        L = Trellis3R233(seed=seed, parse_min_bits=0, **J.load(open(R8.CFG)))
        EXP = []
        for s in train:
            a0 = len(L.records)
            L.learn(s, follows=False)
            EXP.append((a0, len(L.records)))
        spansets, positions, comm, nonw = [], [], [], 0
        for s, (a0, a1) in zip(train, EXP):
            cs, pos = [], []
            for e in L.records[a0:a1]:
                kind = R8.committed(e, FILL)
                if kind is None or e.leaf is None:
                    continue
                if kind == "w":
                    pos.append(e.span[0])
                elif e.token is None:
                    cs.append(e)
            spansets.append({e.span for e in cs}); comm.append(cs); positions.append(sorted(pos))
        ntok = sum(len(s) for s in train)
        extra = {"mode": "learner", "learn_s": round(time.time() - t0), "word_records": sum(len(p) for p in positions), "train_tokens": ntok,
                 "Rc": R8.tree_metrics(train, spansets, gold)}
        extra["Rc"]["not_full_tree"] = sum(1 for s, cs in zip(train, comm) if len(cs) != len(s) - 1)
        print(json.dumps(extra), flush=True)
    if gr == "g2" and seed == 13 and n == 125:
        sanity(train, spansets, mode)
    res = score_cell(train, spansets, positions, gr, seed, n, TAG, extra)
    res["secs"] = round(time.time() - t0)
    print(gr, seed, n, mode, "occ", {k: round(res["occ"][k]["confound"], 3) for k in res["occ"]},
          "type", {k: round(res["type"][k]["confound"], 3) for k in res["type"]}, flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open("%s/%s_%s_s%d_n%d.json" % (OUT, "cell" if mode == "cell" else "gold", gr, seed, n), "w"), indent=1)


def agg():
    def ld(p):
        return json.load(open(p)) if os.path.exists(p) else None
    R = {(gr, n, s): ld("%s/cell_%s_s%d_n%d.json" % (OUT, gr, s, n)) for gr in GRS for n in NS for s in DEV}
    B = {(gr, n, s): ld("experiments/v3/results/story_gen/r240/rep8/base_%s_s%d_n%d.json" % (gr, s, n)) for gr in GRS for n in NS for s in DEV}
    A3 = {(gr, n, s): ld("experiments/v3/results/story_gen/r240/rep9c/cell_%s_s%d_n%d.json" % (gr, s, n)) for gr in GRS for n in NS for s in DEV}
    mean = lambda xs: statistics.mean(xs) if xs else float("nan")
    L = ["R12 step 1 (dev seeds 13/17/19; mean over seeds). role description of committed word records from the cfg_w5 learner's committed analyses (A3).",
         "missing: %d" % sum(1 for v in R.values() if v is None), "",
         "| cell | clustering | R-a k2 | R-a k8 | R-a k32 | R-b k2 | R-b k8 | R-b k32 | base R-a k8 | base R-b k8 | R9 A3 (gold) R-a k8 | R9 A3 R-b k8 | with in MV k8 | recall | top split | base recall | base top |",
         "|" + "---|" * 17]
    out = {}
    for gr in GRS:
        for n in NS:
            xs = [R[(gr, n, s)] for s in DEV if R[(gr, n, s)]]
            if not xs:
                continue
            bs = [B[(gr, n, s)] for s in DEV if B[(gr, n, s)]]
            a3 = [A3[(gr, n, s)]["v"]["A3"] for s in DEV if A3[(gr, n, s)]]
            for cl in ("occ", "type"):
                row = {"Ra%d" % k: mean([x[cl][str(k)]["confound"] for x in xs]) for k in KCS}
                row.update({"Rb%d" % k: mean([x[cl][str(k)]["purity"] for x in xs]) for k in KCS})
                row["with8"] = mean([x[cl]["8"]["with_in_MV"] for x in xs])
                row["recall"] = mean([x["Rc"]["gold_recall"] for x in xs]); row["top"] = mean([x["Rc"]["top_split"] for x in xs])
                row["base_Ra8"] = mean([b["Ra"]["8"]["confound"] for b in bs]); row["base_Rb8"] = mean([b["Rb"]["8"]["purity"] for b in bs])
                row["base_recall"] = mean([b["Rc"]["gold_recall"] for b in bs]); row["base_top"] = mean([b["Rc"]["top_split"] for b in bs])
                row["A3_Ra8"] = mean([a[cl]["8"]["confound"] for a in a3]); row["A3_Rb8"] = mean([a[cl]["8"]["purity"] for a in a3])
                out["%s|%s|%d" % (cl, gr, n)] = row
                L.append("| %s n=%d | %s | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f |" % (
                    gr, n, cl, row["Ra2"], row["Ra8"], row["Ra32"], row["Rb2"], row["Rb8"], row["Rb32"], row["base_Ra8"], row["base_Rb8"],
                    row["A3_Ra8"], row["A3_Rb8"], row["with8"], row["recall"], row["top"], row["base_recall"], row["base_top"]))
    for cl in ("occ", "type"):
        v = [out.get("%s|g2|%d" % (cl, n), {}).get("Ra8") for n in NS]
        v = [x for x in v if x is not None]
        L.append("")
        L.append("g2 mean R-a k8 (%s) over n=125/1000 = %.3f (gate <= .329: %s)" % (cl, mean(v), "PASS" if mean(v) <= .329 else "FAIL"))
    L += ["", "Per-seed learner Rc vs base Rc (gold_recall / top_split):"]
    for k, x in R.items():
        if x and B[k]:
            L.append("  %s n=%d s=%d: %.4f / %.4f vs %.4f / %.4f%s" % (k[0], k[1], k[2], x["Rc"]["gold_recall"], x["Rc"]["top_split"],
                     B[k]["Rc"]["gold_recall"], B[k]["Rc"]["top_split"],
                     "" if abs(x["Rc"]["gold_recall"] - B[k]["Rc"]["gold_recall"]) < 1e-9 else "  DIFF"))
    L += ["", "word records vs training tokens (learner mode): " + str({"%s n=%d s=%d" % k: (x["word_records"], x["train_tokens"]) for k, x in R.items() if x and x["word_records"] != x["train_tokens"]}) + " (empty = all tokens have a committed word record)"]
    for cl in ("occ", "type"):
        L += ["", "Residual non-verbs in main-verb classes (%s), g2 n=1000, k_c=8, summed over seeds (kinds | top words):" % cl]
        kinds, tw = Counter(), Counter()
        for s in DEV:
            x = R[("g2", 1000, s)]
            if x:
                kinds.update(x[cl]["8"]["kinds"]); tw.update(x[cl]["8"]["nonverb_words"])
        L.append("  %s | %s" % (dict(kinds.most_common(8)), dict(tw.most_common(12))))
    json.dump(out, open(OUT + "/rep12.json", "w"), indent=1)
    open(OUT + "/rep12.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1] == "agg":
        agg()
    else:
        cell(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))

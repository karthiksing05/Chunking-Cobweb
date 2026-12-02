"""Round 240 R8b pre-test (registration: r240_concept_chunks.md "R8 step A spot-check + R8b registration"): context classes from TYPE-level
window aggregates sorted into the learner's own context-tree class (CUCobwebTree, cfg_w5 "tree": "cu", attrs l_w..l1, r1..r_w, markers <s> / </s>).
usage: r240_rep8b.py cell <g1|g2> <seed> <n>   -> results/story_gen/r240/rep8b/cell_<gr>_s<seed>_n<n>.json  (all w in 1, 2, 5)
       r240_rep8b.py sanity <g1|g2> <seed> <n> -> prints 3 type descriptions + leaf paths (w = 5)
       r240_rep8b.py agg                       -> results/story_gen/r240/rep8b/rep8b.txt + .json
Type description: for every word type, the counts of what stood at each window slot over ALL its occurrences in the training sentences
(l_k = token k to the left, r_k = k to the right, <s> / </s> beyond the sentence), normalised per slot to a bag {token: share} (the
learner's bag-valued attribute form).  Update rule: sentences are processed in order; after each sentence every type occurring in it
has its totals updated, its OLD instance is removed from the tree (unfit at its leaf) and its updated normalised vector is re-inserted
(ifit, weight 1.0); types therefore enter in first-occurrence order.  Tree: CUCobwebTree(attrs, seed=seed) with sample_restructure on and
partial off, exactly the settings of the learner's ctx under cfg_w5 (exact_alone "content" = ctx off).
Scoring (identical to r240_rep8.py): the occurrence set is the set of COMMITTED WORD RECORDS of the cfg_w5 learner (Trellis3R233(seed,
parse_min_bits=0, **cfg_w5), one pass learn(follows=False)), main verb = last verb (mv_index), non-verb share, mass-weighted majority
TAG; only the class of an occurrence changes: the class of its TYPE = first node on the type's leaf->root path whose number of distinct
word TYPES below it is >= k_c (k_c = 2, 8, 32; root if none).  An 'all tokens' weighting (every token of every training sentence) is
recorded too."""
import json
import os
import statistics
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r230_grammar as G1  # noqa: E402
import r234_grammar2 as G2  # noqa: E402
from r240_rep8 import CFG, KCS, DEV, GRS, NS, is_verb, mv_index, path_of, committed  # noqa: E402

OUT = "experiments/v3/results/story_gen/r240/rep8b"
WS = (1, 2, 5)
BOS, EOS = "<s>", "</s>"


def attrs_of(w):
    return tuple("l%d" % k for k in range(w, 0, -1)) + tuple("r%d" % k for k in range(1, w + 1))


def load(gr, seed, n):
    if gr == "g2":
        return [s for s, _ in G2.load_corpus_full(seed, n)["train"]][:n], G2.TAG
    return [s for s, _ in G1.load_corpus(seed, n)["train"]][:n], G1.TAG


def type_tree(train, w, seed):
    """Sort word types (aggregate window vectors) into a CUCobwebTree; returns (tree, leaf per type, final vector per type)."""
    from trellis2.cu_cobweb import CUCobwebTree
    A = attrs_of(w)
    T = CUCobwebTree(A, seed=seed)
    T.partial = False
    T.sample_restructure = True
    cnt = defaultdict(lambda: {a: Counter() for a in A})
    leaf, vec = {}, {}
    for toks in train:
        n = len(toks)
        for i, t in enumerate(toks):
            for k in range(1, w + 1):
                cnt[t]["l%d" % k][toks[i - k] if i - k >= 0 else BOS] += 1
                cnt[t]["r%d" % k][toks[i + k] if i + k < n else EOS] += 1
        for t in dict.fromkeys(toks):
            x = {a: {v: c / sum(b.values()) for v, c in b.items()} for a, b in cnt[t].items()}
            if t in leaf:
                T.unfit(leaf[t], vec[t], 1.0)
            vec[t] = x
            leaf[t] = T.ifit(x, 1.0)
    return T, leaf, vec


def classes(T, leaf, k):
    """type -> class node id: first node on the leaf->root path with >= k distinct types below."""
    cw = defaultdict(set)
    paths = {t: path_of(l) for t, l in leaf.items()}
    for t, p in paths.items():
        for nd in p:
            cw[nd.id].add(t)
    return {t: next((nd for nd in p if len(cw[nd.id]) >= k), p[-1]).id for t, p in paths.items()}


def score(occ, cls, TAG):
    """occ = [(token, role)], role MV / verb / non.  Returns R-a, R-b dict for one k_c (r240_rep8.cell definitions)."""
    role, tags = defaultdict(Counter), defaultdict(Counter)
    for tok, r in occ:
        c = cls[tok]
        role[c][r if r != "non" else "non:" + tok] += 1
        tags[c][TAG[tok]] += 1
    mvc = [c for c in role.values() if c["MV"]]
    tot = sum(sum(c.values()) for c in mvc)
    nonw = Counter()
    for c in mvc:
        for kk, v in c.items():
            if kk.startswith("non:"):
                nonw[kk[4:]] += v
    kinds = Counter()
    for wd, v in nonw.items():
        kinds[wd if wd in ("with", "that", "at") else TAG[wd]] += v
    non = sum(nonw.values())
    mass = sum(sum(c.values()) for c in tags.values())
    return {"confound": non / max(tot, 1), "classes": len(role), "classes_holding_MV": len(mvc), "words_in_them": tot, "non_verbs": non,
            "kinds": dict(kinds.most_common()), "nonverb_words": dict(nonw.most_common()),
            "purity": sum(max(c.values()) for c in tags.values()) / max(mass, 1)}


def cell(gr, seed, n):
    from trellis2.trellis3_r233 import Trellis3R233
    import r240_cgen3 as R3
    FILL = R3.FILL
    cfg = json.load(open(CFG))
    train, TAG = load(gr, seed, n)
    t0 = time.time()
    L = Trellis3R233(seed=seed, parse_min_bits=0, **cfg)
    occ = []
    for toks in train:
        a0 = len(L.records)
        L.learn(toks, follows=False)
        m = mv_index(toks)
        for e in L.records[a0:]:
            if committed(e, FILL) == "w" and e.leaf is not None:
                i = e.span[0]
                occ.append((e.token, "MV" if i == m else ("verb" if is_verb(e.token) else "non")))
    allocc = []
    for toks in train:
        m = mv_index(toks)
        allocc += [(t, "MV" if i == m else ("verb" if is_verb(t) else "non")) for i, t in enumerate(toks)]
    res = {"grammar": gr, "seed": seed, "n": n, "learner_s": round(time.time() - t0), "word_records": len(occ), "all_tokens": len(allocc), "w": {}}
    for w in WS:
        t1 = time.time()
        T, leaf, vec = type_tree(train, w, seed)
        r = {"types": len(leaf), "nodes": len(list(T.nodes())), "leaf_has_children": sum(1 for l in leaf.values() if l.children),
             "tree_s": round(time.time() - t1), "committed": {}, "all": {}}
        for k in KCS:
            cls = classes(T, leaf, k)
            r["committed"][str(k)] = score(occ, cls, TAG)
            r["all"][str(k)] = score(allocc, cls, TAG)
        res["w"][str(w)] = r
        print(gr, seed, n, "w", w, {k: round(r["committed"][k]["confound"], 3) for k in r["committed"]}, flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open("%s/cell_%s_s%d_n%d.json" % (OUT, gr, seed, n), "w"))


def sanity(gr, seed, n):
    train, TAG = load(gr, seed, n)
    w = 5
    T, leaf, vec = type_tree(train, w, seed)
    cw = defaultdict(set)
    for t, l in leaf.items():
        for nd in path_of(l):
            cw[nd.id].add(t)
    print("types", len(leaf), "nodes", len(list(T.nodes())), "root count", T.root.count)
    pick = ["with"] + [t for t in ("eats", "sees", "chases", "likes") if t in leaf][:1] + ["the"]
    if len(pick) < 3:
        pick.append(next(t for t in leaf if is_verb(t)))
    for t in pick:
        print("\n== type '%s' (TAG %s, %d occurrences)" % (t, TAG[t], sum(1 for s in train for x in s if x == t)))
        for a in attrs_of(w):
            print("  %-3s %s" % (a, {v: round(p, 2) for v, p in sorted(vec[t][a].items(), key=lambda kv: -kv[1])[:4]}))
        for nd in path_of(leaf[t])[::-1]:
            ts = cw[nd.id]
            ex = sorted(ts) if len(ts) <= 10 else sorted(ts)[:8] + ["..."]
            print("  node %-6s types %-3d tags %s %s" % (nd.id, len(ts), dict(Counter(TAG[x] for x in ts).most_common(4)), ex if len(ts) <= 12 else ""))


def agg():
    R = {}
    miss = []
    for gr in GRS:
        for n in NS:
            for s in DEV:
                p = "%s/cell_%s_s%d_n%d.json" % (OUT, gr, s, n)
                if os.path.exists(p):
                    R[(gr, n, s)] = json.load(open(p))
                else:
                    miss.append(p)
    mean = lambda xs: statistics.mean(xs) if xs else float("nan")
    L = ["R8b (dev seeds 13/17/19, mean over seeds; weighting = committed word records as R8 step A). missing cells: %d" % len(miss), "",
         "| w | cell | R-a k2 | R-a k8 | R-a k32 | R-b k2 | R-b k8 | R-b k32 | classes k2 | classes k8 | classes k32 |", "|" + "---|" * 11]
    S = {}
    for w in WS:
        for gr in GRS:
            for n in NS:
                xs = [R[(gr, n, s)]["w"][str(w)]["committed"] for s in DEV if (gr, n, s) in R]
                c = {"Ra%d" % k: mean([x[str(k)]["confound"] for x in xs]) for k in KCS}
                c.update({"Rb%d" % k: mean([x[str(k)]["purity"] for x in xs]) for k in KCS})
                c.update({"cl%d" % k: mean([x[str(k)]["classes"] for x in xs]) for k in KCS})
                S[(w, gr, n)] = c
                L.append("| %d | %s n=%d | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.0f | %.0f | %.0f |" % (
                    w, gr, n, c["Ra2"], c["Ra8"], c["Ra32"], c["Rb2"], c["Rb8"], c["Rb32"], c["cl2"], c["cl8"], c["cl32"]))
    base = 0.659
    L += ["", "g2 mean R-a k_c=8 over n=125/1000 (baseline cfg_w5 .659, gate <= .329):"]
    g2 = {w: mean([S[(w, "g2", n)]["Ra8"] for n in NS]) for w in WS}
    for w in WS:
        L.append("  w=%d  %.3f" % (w, g2[w]))
    ch = min(WS, key=lambda w: g2[w])
    L.append("chosen w=%d: R-a k8 %.3f -> gate %s" % (ch, g2[ch], "PASS" if g2[ch] <= 0.329 else "FAIL"))
    L += ["", "All-tokens weighting (secondary), g2 mean R-a k8: " + ", ".join(
        "w=%d %.3f" % (w, mean([R[k]["w"][str(w)]["all"]["8"]["confound"] for k in R if k[0] == "g2"])) for w in WS)]
    L += ["", "Residual non-verbs in main-verb classes (g2 n=1000, summed over dev seeds), kinds | top words, per w and k_c:"]
    for w in WS:
        for k in KCS:
            kinds, tw, tot, non = Counter(), Counter(), 0, 0
            for s in DEV:
                if ("g2", 1000, s) in R:
                    x = R[("g2", 1000, s)]["w"][str(w)]["committed"][str(k)]
                    kinds.update(x["kinds"]); tw.update(x["nonverb_words"]); tot += x["words_in_them"]; non += x["non_verbs"]
            L.append("  w=%d k_c=%-2d non-verbs %d of %d | %s | %s" % (w, k, non, tot, dict(kinds.most_common(8)), dict(tw.most_common(12))))
    L += ["", "For chosen w=%d: word types sharing a k_c=8 class with main verbs (g2 n=1000, token counts summed over dev seeds):" % ch]
    tw = Counter()
    for s in DEV:
        if ("g2", 1000, s) in R:
            tw.update(R[("g2", 1000, s)]["w"][str(ch)]["committed"]["8"]["nonverb_words"])
    L.append("  non-verb types: " + str(dict(tw.most_common(40))))
    os.makedirs(OUT, exist_ok=True)
    json.dump({"summary": {"%d|%s|%d" % k: v for k, v in S.items()}, "g2_Ra8": g2, "chosen": ch, "missing": miss}, open(OUT + "/rep8b.json", "w"), indent=1)
    open(OUT + "/rep8b.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1] == "cell":
        cell(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif sys.argv[1] == "sanity":
        sanity(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else:
        agg()

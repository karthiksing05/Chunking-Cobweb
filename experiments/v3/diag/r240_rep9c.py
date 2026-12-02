"""Round 240 R9 CEILING pre-test (oracle, diagnostic only; r240_concept_chunks.md "R9 ceiling").
Does describing each word occurrence by the ROLE of the unit it forms in the GOLD analysis (outer surface windows of its parent
constituent and further ancestors, plus the edge tokens of its sibling units at each level) separate "with"/"at"/"that" from main
verbs, and does agreement (singular vs plural verb forms) emerge?
usage: r240_rep9c.py cell <g1|g2> <seed> <n>   -> results/story_gen/r240/rep9c/cell_<gr>_s<seed>_n<n>.json
       r240_rep9c.py agg                       -> results/story_gen/r240/rep9c/rep9c.txt + .json
Gold analysis: the gold multi-word spans (g1 r233_goldparse.gold, g2 r234_grammar2.gold) plus the whole sentence; a unit's parent =
the smallest span strictly containing it; the parent's children = its maximal proper sub-spans and the words they leave uncovered.
Variants (attributes; every value a token, <s>/</s> beyond the sentence, '#' above the root, '-' no sibling):
  S2   surface window l2,l1,r1,r2 of the word (baseline)
  S5   surface window l5..r5 (the learner's cfg_w5 window)
  R1   S2 + level 1: parent's outer window (a1_l2,a1_l1,a1_r1,a1_r2) + the word's adjacent sibling units' edge tokens
       (s1_lf, s1_ll, s1_rf, s1_rl: first / last token of the left / right sibling inside the parent)
  R3   S2 + levels 1..3 (ancestor k's outer window; ancestor k-1's adjacent siblings inside ancestor k, by their edge tokens)
  R2   S2 + levels 1..2
  A3   S2 + ancestors' outer windows at levels 1..3, no sibling facets
  P3   levels 1..3 only (no surface window of the word)
Clustering (both reported):
  type: per word type, the attribute=value counts summed over its occurrences, normalised per attribute (as r240_rep8c);
        scipy average-linkage cosine, cut into max(2, #types // k_c) clusters, k_c = 2, 8, 32;
  occ : every occurrence (training sentences in order) inserted into the learner's context-tree class (CUCobwebTree, sample_restructure
        on, partial off); class at k_c = first node on its leaf->root path with >= k_c distinct word types below (R5 count name).
Metrics over ALL training tokens (gold TAG / LEX only to score): R-a = non-verb share of token mass in classes holding a main-verb
occurrence (main verb = last verb, r240_rep8.mv_index); R-b = mass-weighted majority-TAG purity; agreement = over verb tokens in classes
holding verbs, mass-weighted majority-number (sg / pl) share (Agr); and verb-number mixing = share of verb mass in classes holding both
numbers (Mix)."""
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
from r240_rep8 import KCS, DEV, GRS, NS, is_verb, mv_index, path_of  # noqa: E402

OUT = "experiments/v3/results/story_gen/r240/rep9c"
VARS = ("S2", "S5", "R1", "R2", "R3", "A3", "P3")
BOS, EOS = "<s>", "</s>"


def load(gr, seed, n):
    if gr == "g2":
        return [list(s) for s, _ in G2.load_corpus_full(seed, n)["train"]][:n], G2.gold, G2.TAG
    import r233_goldparse as GP
    return [list(s) for s, _ in G1.load_corpus(seed, n)["train"]][:n], GP.gold, G1.TAG


def tok(s, p):
    return s[p] if 0 <= p < len(s) else (BOS if p < 0 else EOS)


def features(s, spans, levels, surface, sib=True):
    """One dict per word occurrence."""
    n = len(s)
    S = set(spans) | {(0, n)}

    def parent(u):
        c = [v for v in S if v[0] <= u[0] and u[1] <= v[1] and v != u]
        return min(c, key=lambda v: v[1] - v[0]) if c else None

    def children(P):
        sub = [v for v in S if P[0] <= v[0] and v[1] <= P[1] and v != P]
        mx = [v for v in sub if not any(w != v and w[0] <= v[0] and v[1] <= w[1] for w in sub)]
        cov = set(i for a, b in mx for i in range(a, b))
        return sorted(mx + [(i, i + 1) for i in range(P[0], P[1]) if i not in cov])

    out = []
    for i in range(n):
        x = {}
        for k in range(1, surface + 1):
            x["l%d" % k], x["r%d" % k] = tok(s, i - k), tok(s, i + k)
        u = (i, i + 1)
        for lv in range(1, levels + 1):
            P = parent(u) if u is not None else None
            if P is None:
                for a in ("l2", "l1", "r1", "r2"):
                    x["a%d_%s" % (lv, a)] = "#"
                if sib:
                    for a in ("lf", "ll", "rf", "rl"):
                        x["s%d_%s" % (lv, a)] = "#"
                u = None
                continue
            x["a%d_l2" % lv], x["a%d_l1" % lv] = tok(s, P[0] - 2), tok(s, P[0] - 1)
            x["a%d_r1" % lv], x["a%d_r2" % lv] = tok(s, P[1]), tok(s, P[1] + 1)
            if sib:
                ch = children(P)
                j = ch.index(u)
                L = ch[j - 1] if j > 0 else None
                R = ch[j + 1] if j + 1 < len(ch) else None
                x["s%d_lf" % lv], x["s%d_ll" % lv] = (s[L[0]], s[L[1] - 1]) if L else ("-", "-")
                x["s%d_rf" % lv], x["s%d_rl" % lv] = (s[R[0]], s[R[1] - 1]) if R else ("-", "-")
            u = P
        out.append(x)
    return out


def variant(v):
    return {"S2": (0, 2), "S5": (0, 5), "R1": (1, 2), "R2": (2, 2), "R3": (3, 2), "A3": (3, 2), "P3": (3, 0)}[v]


def score(occ, cls, TAG):
    """occ = [(token, role)] aligned with cls (class per occurrence)."""
    role, tags, num = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    for (t, r), c in zip(occ, cls):
        role[c][r if r != "non" else "non:" + t] += 1
        tags[c][TAG[t]] += 1
        if is_verb(t):
            num[c][G1.LEX[t][2]] += 1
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
    mass = sum(sum(c.values()) for c in tags.values())
    vm = sum(sum(c.values()) for c in num.values())
    allw = Counter(t for t, _ in occ)
    return {"confound": sum(nonw.values()) / max(tot, 1), "classes": len(role), "classes_holding_MV": len(mvc),
            "purity": sum(max(c.values()) for c in tags.values()) / max(mass, 1),
            "agr": sum(max(c.values()) for c in num.values()) / max(vm, 1),
            "mix": sum(sum(c.values()) for c in num.values() if len(c) > 1) / max(vm, 1),
            "kinds": dict(kinds.most_common()), "nonverb_words": dict(nonw.most_common(20)),
            "with_in_MV": nonw.get("with", 0) / max(allw.get("with", 0), 1), "at_in_MV": nonw.get("at", 0) / max(allw.get("at", 0), 1),
            "that_in_MV": nonw.get("that", 0) / max(allw.get("that", 0), 1)}


def cell(gr, seed, n):
    import numpy as np
    from scipy.cluster.hierarchy import linkage, fcluster
    from trellis2.cu_cobweb import CUCobwebTree
    train, gold, TAG = load(gr, seed, n)
    occ = []
    for s in train:
        m = mv_index(s)
        occ += [(t, "MV" if i == m else ("verb" if is_verb(t) else "non")) for i, t in enumerate(s)]
    cnt = Counter(t for t, _ in occ)
    types = sorted(cnt)
    res = {"grammar": gr, "seed": seed, "n": n, "tokens": len(occ), "types": len(types), "v": {}}
    for v in VARS:
        t0 = time.time()
        lv, sw = variant(v)
        X = []
        for s in train:
            X += features(s, gold(s), lv, sw, sib=(v != "A3"))
        attrs = sorted({a for x in X for a in x})
        r = {"attrs": len(attrs), "type": {}, "occ": {}}
        # type-level scipy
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
            r["type"][str(k)] = score(occ, [lab[t] for t, _ in occ], TAG)
        # occurrence-level CU tree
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
            r["occ"][str(k)] = score(occ, cls, TAG)
        r["secs"] = round(time.time() - t0)
        res["v"][v] = r
        print(gr, seed, n, v, "type", {k: round(r["type"][k]["confound"], 3) for k in r["type"]},
              "occ", {k: round(r["occ"][k]["confound"], 3) for k in r["occ"]}, r["secs"], "s", flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open("%s/cell_%s_s%d_n%d.json" % (OUT, gr, seed, n), "w"))


def agg():
    R, missing = {}, 0
    for gr in GRS:
        for n in NS:
            for s in DEV:
                p = "%s/cell_%s_s%d_n%d.json" % (OUT, gr, s, n)
                if os.path.exists(p):
                    R[(gr, n, s)] = json.load(open(p))
                else:
                    missing += 1
    L = ["R9 ceiling (oracle; dev seeds 13/17/19, mean over seeds; all training tokens). missing cells: %d" % missing, "",
         "| variant | clustering | cell | R-a k2 | R-a k8 | R-a k32 | R-b k2 | R-b k8 | R-b k32 | Agr k8 | Mix k8 | with in MV k8 | at | that | classes k8 |",
         "|" + "---|" * 15]
    out = {}
    for v in VARS:
        for cl in ("type", "occ"):
            for gr in GRS:
                for n in NS:
                    xs = [R[(gr, n, s)]["v"][v][cl] for s in DEV if (gr, n, s) in R]
                    if not xs:
                        continue

                    def m(k, f):
                        return statistics.mean(x[str(k)][f] for x in xs)
                    row = {"Ra%d" % k: m(k, "confound") for k in KCS}
                    row.update({"Rb%d" % k: m(k, "purity") for k in KCS})
                    row.update({f: m(8, f) for f in ("agr", "mix", "with_in_MV", "at_in_MV", "that_in_MV", "classes")})
                    out["%s|%s|%s|%d" % (v, cl, gr, n)] = row
                    L.append("| %s | %s | %s n=%d | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.0f |" % (
                        v, cl, gr, n, row["Ra2"], row["Ra8"], row["Ra32"], row["Rb2"], row["Rb8"], row["Rb32"], row["agr"], row["mix"],
                        row["with_in_MV"], row["at_in_MV"], row["that_in_MV"], row["classes"]))
    L += ["", "g2 mean R-a k_c=8 over n=125/1000 (gate reference: <= .329):"]
    for v in VARS:
        for cl in ("type", "occ"):
            xs = [out.get("%s|%s|g2|%d" % (v, cl, n), {}).get("Ra8") for n in NS]
            xs = [x for x in xs if x is not None]
            if xs:
                L.append("  %s %-4s %.3f" % (v, cl, statistics.mean(xs)))
    L += ["", "Residual non-verbs in main-verb classes, g2 n=1000, k_c=8, summed over dev seeds:"]
    for v in VARS:
        for cl in ("type", "occ"):
            c = Counter()
            for s in DEV:
                if ("g2", 1000, s) in R:
                    c.update(R[("g2", 1000, s)]["v"][v][cl]["8"]["kinds"])
            L.append("  %s %-4s %s" % (v, cl, dict(c.most_common(8))))
    json.dump(out, open(OUT + "/rep9c.json", "w"), indent=1)
    open(OUT + "/rep9c.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1] == "cell":
        cell(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else:
        agg()

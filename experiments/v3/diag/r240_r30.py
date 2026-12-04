"""R30 (registration: results/story_gen/r240_concept_chunks.md, "USER exchange + R30 registration (2026-12-04 ...)"): same-level unit context,
scored by intrinsic consistency.  READ-ONLY diagnostic; the learner is unchanged, nothing here enters learning or generation.
usage: r240_r30.py <own|gold> <seed> [n=1000] [draws=2000] [outdir=experiments/v3/results/story_gen/r240/r30]
 -> <outdir>/r30_<mem>_s<seed>.json
Arms: W (raw words l1..l5, r1..r5), N (same-level neighbour units R1,R2,L1,L2 named by the learner's part names truncated to the
bands <= 4 bits, i.e. the first three ids of the bands naming), N_full (all bands).  Concept of a unit type at breadth k in {8, 32}:
first node on its leaf->root path in the arm's type-level CUCobwebTree holding >= k distinct unit types.  Score: substitution draws
shared by all arms, judged by the exact gold judge (G2.judge)."""
import json
import math
import os
import random
import statistics
import sys
import time
from collections import defaultdict

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r234_grammar2 as G2  # noqa: E402
from trellis2.cu_cobweb import CUCobwebTree  # noqa: E402
from trellis2.trellis3 import BOS, EOS  # noqa: E402
from trellis2.trellis3_r233 import Trellis3R233  # noqa: E402

CFG = "experiments/v3/results/story_gen/r214p01/cfg_w5.json"
KS = (8, 32)
ARMS = ("W", "W_c", "W_f", "N", "N_full")
WATTR = ["l%d" % m for m in range(1, 6)] + ["r%d" % m for m in range(1, 6)]
NATTR = ["L1", "L2", "R1", "R2"]
TRUNC = 3                                   # first three ids of the bands naming == bands 1, 2, 4 (band_bits = 1, 2, 4, 6, 8, 12)


def main():
    mem, seed = sys.argv[1], int(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    ndraw = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
    out = sys.argv[5] if len(sys.argv) > 5 else "experiments/v3/results/story_gen/r240/r30"
    assert mem == "own"          # R30 ADDENDUM: the GOLD memory arm is dropped (unsupervised)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    cfg = json.load(open(CFG))
    train = [s for s, _ in G2.load_corpus_full(seed, n)["train"]][:n]
    trainset = {tuple(s) for s in train}
    kw = dict(force="gold", force_gold=G2.gold) if mem == "gold" else {}
    L = Trellis3R233(seed=seed, parse_min_bits=0, **cfg, **kw)
    for s in train:
        L.learn(s, follows=False)
    snap = (len(L.records), L.ctx.root.count, L.cnt.root.count)
    print("trained", mem, seed, snap, "%ds" % (time.time() - t0), flush=True)
    assert L.force == ("gold" if mem == "gold" else None)

    def parse_q(toks):
        L._quiet = True
        try:
            return L.parse(list(toks))
        finally:
            L._quiet = False

    def name_of(part):
        L._quiet = True
        try:
            nm = L._ctx_name(part, True)
        finally:
            L._quiet = False
        assert isinstance(nm, list), type(nm)
        return list(nm)

    # ---- units: every node (words and chunks) of each training sentence's analysis (the whole sentence included)
    units, wnames = [], []
    for s in train:
        r0 = parse_q(s)
        keys = list(r0["chosen"])
        wnames.append([name_of(e) for e in r0["words"]])          # the learner's part name of each word in its sentence (W_c / W_f)
        sp = {(i, j) for i, k, j in keys} | {(q, q + 1) for q in range(len(s))}
        units.append(sorted(sp))
    assert snap == (len(L.records), L.ctx.root.count, L.cnt.root.count)
    print("units", sum(map(len, units)), "%ds" % (time.time() - t0), flush=True)

    # ---- the analysis of a remainder alone: two top units (first, second), each as the full list of band ids
    def top_split_gold(m, spans):
        gold = set(spans)
        inner = [x for x in gold if x != (0, m)]
        top = sorted(x for x in inner if not any(t != x and t[0] <= x[0] and x[1] <= t[1] for t in inner))
        units_, p = [], 0
        for a, b in top:
            units_.extend((q, q + 1) for q in range(p, a))
            units_.append((a, b))
            p = b
        units_.extend((q, q + 1) for q in range(p, m))
        return units_[0][1]

    pcache = {}
    NP = {"parses": 0, "hits": 0}

    def rem_names(rem, gsp):
        """rem: remainder tokens (>= 1); gsp: gold spans restricted to the remainder (gold memory) or None.  -> (first unit ids, second unit ids)"""
        key = (tuple(rem), gsp)
        if key in pcache:
            NP["hits"] += 1
            return pcache[key]
        NP["parses"] += 1
        r = parse_q(rem)
        if len(rem) == 1:
            res = (name_of(r["words"][0]), None)
        else:
            m = len(rem)
            if gsp is None:
                top = [c for c in r["chosen"] if (c[0], c[2]) == (0, m)]
                assert len(top) == 1
                key3 = top[0]
            else:
                key3 = (0, top_split_gold(m, gsp), m)
            e = r["comps"][key3]
            res = (name_of(e.left), name_of(e.right))
        pcache[key] = res
        return res

    def side_names(rem, gsp, side):
        """-> (adjacent unit ids, next unit ids) for the left (side 'L') or right ('R') remainder; empty / one-word padded with BOS / EOS"""
        pad = [BOS] if side == "L" else [EOS]
        if not rem:
            return pad, pad
        a, b = rem_names(rem, gsp)
        if b is None:
            return a, pad
        return (b, a) if side == "L" else (a, b)

    # ---- occurrence descriptions
    t1 = time.time()
    occ = []                                     # (sentence idx, i, j, unit type)
    bagW, bagN, bagF, bagWc, bagWf = (defaultdict(lambda: defaultdict(lambda: defaultdict(float))) for _ in range(5))
    order = []
    for si, s in enumerate(train):
        t = [BOS] * 5 + list(s) + [EOS] * 5
        gold_sp = None
        tn = [[BOS]] * 5 + wnames[si] + [[EOS]] * 5
        for (i, j) in units[si]:
            w = " ".join(s[i:j])
            occ.append((si, i, j, w))
            if w not in bagW:
                order.append(w)
            for m in range(1, 6):
                bagW[w]["l%d" % m][t[5 + i - m]] += 1.0
                bagW[w]["r%d" % m][t[5 + j + m - 1]] += 1.0
                for a, q in (("l%d" % m, 5 + i - m), ("r%d" % m, 5 + j + m - 1)):
                    for bg, ids in ((bagWc, tn[q][:TRUNC]), (bagWf, tn[q])):
                        for v in ids:
                            bg[w][a][v] += 1.0 / len(ids)
            lg = rg = None
            L1, L2 = side_names(list(s[:i]), lg, "L")
            R1, R2 = side_names(list(s[j:]), rg, "R")
            for a, ids in (("L1", L1), ("L2", L2), ("R1", R1), ("R2", R2)):
                for v in ids[:TRUNC]:
                    bagN[w][a][v] += 1.0 / len(ids[:TRUNC])
                for v in ids:
                    bagF[w][a][v] += 1.0 / len(ids)
        if si % 100 == 0:
            print("occ sentence", si, "parses", NP["parses"], "hits", NP["hits"], "%ds" % (time.time() - t0), flush=True)
    assert snap == (len(L.records), L.ctx.root.count, L.cnt.root.count)
    print("remainder parses", NP, "%ds" % (time.time() - t1), flush=True)

    # ---- taxonomies over unit types (as r233_chunkctx.build)
    def build(bags, attrs):
        tree = CUCobwebTree(list(attrs), seed=seed)
        tree.exact_alone = True
        leaf = {}
        for w in order:
            x = {a: {k: v / sum(bags[w][a].values()) for k, v in bags[w][a].items()} for a in attrs}
            leaf[w] = tree.ifit(x)
        members = defaultdict(set)
        paths = {}
        for w in order:
            p = tree.ancestors(leaf[w])            # leaf first, root last
            assert p[-1].id == tree.root.id
            paths[w] = p
            for nd in p:
                members[nd.id].add(w)
        return tree, paths, members

    arms = {}
    for name, bags, attrs in (("W", bagW, WATTR), ("W_c", bagWc, WATTR), ("W_f", bagWf, WATTR), ("N", bagN, NATTR), ("N_full", bagF, NATTR)):
        arms[name] = build(bags, attrs)
        print("built", name, len(order), "types; tree nodes", len(arms[name][2]), "%ds" % (time.time() - t0), flush=True)

    def concept(name, w, k):
        tree, paths, members = arms[name]
        for nd in paths[w]:
            if len(members[nd.id]) >= k:
                return nd.id
        return tree.root.id

    # ---- draws (shared by all arms): (sentence, unit occurrence) from a seed-fixed RNG; substitute u from an RNG seeded by (seed, draw)
    by_sent = defaultdict(list)
    for o in occ:
        by_sent[o[0]].append(o)
    rng = random.Random("r30-draw-%d" % seed)
    draws = []
    for d in range(ndraw):
        si = rng.randrange(len(train))
        u = rng.random()
        o = by_sent[si][int(u * len(by_sent[si]))]
        draws.append((d, o, random.Random("r30-sub-%d-%d" % (seed, d)).random()))
    pats = {tuple(G2.TAG[w] for w in s) for s in train}
    jcache = {}

    def judge(toks):
        k = tuple(toks)
        if k not in jcache:
            jcache[k] = G2.judge(list(toks))[0]
        return jcache[k]

    res = {"mem": mem, "seed": seed, "n": n, "draws": ndraw, "units": len(occ), "unit_types": len(order), "train_patterns": len(pats),
           "remainder_parses": dict(NP), "arms": {}}
    for name in ARMS:
        _, _, members = arms[name]
        res["arms"][name] = {}
        for k in KS:
            cons = {w: concept(name, w, k) for w in order}
            sizes = defaultdict(int)
            for w in order:
                sizes[cons[w]] = len(members[cons[w]])
            sz = sorted(sizes.values())
            tw = sorted(len(members[cons[w]]) for w in order)
            recs, ex = [], []
            cnt = {"syn": 0, "new": 0, "newstruct": 0, "syn_newstruct": 0, "syn_new": 0, "none": 0}
            for d, (si, i, j, w), u in draws:
                cand = sorted(x for x in members[cons[w]] if x != w)
                s = train[si]
                if not cand:
                    cnt["none"] += 1
                    recs.append([d, si, i, j, w, None, "none"])
                    continue
                sub = cand[int(u * len(cand))]
                toks = list(s[:i]) + sub.split() + list(s[j:])
                lab = judge(toks)
                synok = lab in ("syn", "sem")
                new = tuple(toks) not in trainset
                ns = tuple(G2.TAG[x] for x in toks) not in pats
                cnt["syn"] += synok
                cnt["new"] += new
                cnt["newstruct"] += ns
                cnt["syn_new"] += synok and new
                cnt["syn_newstruct"] += synok and ns
                recs.append([d, si, i, j, w, sub, lab, int(new), int(ns)])
                if len(ex) < 12 and synok and ns:
                    ex.append({"sentence": " ".join(s), "unit": w, "substitute": sub, "result": " ".join(toks), "label": lab})
            res["arms"][name][str(k)] = {
                "syn_share": cnt["syn"] / ndraw, "new_share": cnt["new"] / ndraw, "syn_new_share": cnt["syn_new"] / ndraw,
                "new_structure_count": cnt["newstruct"], "syn_new_structure_count": cnt["syn_newstruct"], "no_candidate": cnt["none"],
                "concepts": len(sizes), "concept_size_min": sz[0], "concept_size_median": statistics.median(sz), "concept_size_max": sz[-1],
                "concept_size_mean_type_weighted": sum(tw) / len(tw), "tree_nodes": len(members), "draw_records": recs, "examples": ex}
            print(name, k, {a: b for a, b in res["arms"][name][str(k)].items() if a not in ("draw_records", "examples")}, flush=True)
    res["draw_record_fields"] = ["draw", "sentence idx", "unit i", "unit j", "unit type", "substitute", "label", "new", "new structure"]
    assert snap == (len(L.records), L.ctx.root.count, L.cnt.root.count)
    res["memory_unchanged"] = True
    res["memory"] = {"records": snap[0], "ctx_root_count": snap[1], "cnt_root_count": snap[2]}
    res["seconds"] = round(time.time() - t0)
    with open("%s/r30_%s_s%d.json" % (out, mem, seed), "w", encoding="utf-8") as f:
        json.dump(res, f)
    print("done", "%ds" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()

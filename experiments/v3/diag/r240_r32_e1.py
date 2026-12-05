"""R32 E1 (PRIMARY, intrinsic consistency on g2) + E5 (parse consistency on g2, report only).  Registration: r240_concept_chunks.md "R32 registration".
usage: r240_r32_e1.py <cell> <seed> [n=1000] [draws=2000] [outdir=experiments/v3/results/story_gen/r240/r32]  -> <outdir>/e1_<cell>_s<seed>.json
Learner: Trellis3R233(parse_min_bits=0, **cfg_w5, **cell options) learning each training sentence once (follows=False, as r240_r30.py).
Units: the stored committed units of the learner's own MBR analyses of its training sentences (records of each sentence's range that
r240_cgen3.committed accepts and that have a leaf in L.ctx); learning is off after training (nothing below learns or parses).
A unit's concept at breadth k = first node on ITS OWN context-tree leaf->root path (L.ctx.ancestors(e.leaf)) holding >= k distinct unit types,
where a node's types = the token strings of all committed unit records whose leaves lie under it; none -> the root.
Draws (r240_r30.py's scheme, made cell-independent): per draw d a sentence index si ~ Random("r32-draw-<seed>") and a uniform u, then
unit = units[si][floor(u * n_units_in_si)] (units of a sentence in record order, so the unit differs by cell while (si, u) are shared by all
cells), and a substitution uniform v from Random("r32-sub-<seed>-<d>"); substitute = sorted(other types of the concept)[floor(v * n)].
Score = exact judge (G2.judge) syn or sem; also new-structure counts.  E5 = r235's measures on the learner's parses (learning off via _quiet)
of set A (500 held_unseen) and set B (shared 500, r235_consist.shared_test): C1, C2, C2(>=3), recall, F1 (r235_consist_table), trees of B saved."""
import json
import os
import random
import statistics
import sys
import time
from collections import defaultdict

os.environ["R233_GRAMMAR"] = "g2"
sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r234_grammar2 as G2  # noqa: E402
import r240_cgen3 as R3  # noqa: E402
import r240_r32_arms as ARMS  # noqa: E402
from trellis2.trellis3_r233 import Trellis3R233  # noqa: E402

CFG = "experiments/v3/results/story_gen/r214p01/cfg_w5.json"
KS = (8, 32)


def main():
    cell, seed = sys.argv[1], int(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    ndraw = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
    out = sys.argv[5] if len(sys.argv) > 5 else "experiments/v3/results/story_gen/r240/r32"
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    cfg = json.load(open(CFG))
    C = G2.load_corpus_full(seed, 4000)
    train = [s for s, _ in C["train"]][:n]
    trainset = {tuple(s) for s in train}
    L = ARMS.make_cls(cell, Trellis3R233, {"parse_min_bits": 0})(seed=seed, **cfg)
    EXP = []
    for s in train:
        a0 = len(L.records)
        L.learn(s, follows=False)
        EXP.append((list(s), a0, len(L.records)))
    snap = (len(L.records), L.ctx.root.count, L.cnt.root.count)
    print("trained", cell, seed, snap, "ctx nodes", len(list(L.ctx.nodes())), "cnt nodes", len(list(L.cnt.nodes())), "%ds" % (time.time() - t0), flush=True)

    # ---- units
    units = []                       # per sentence: list of (i, j, type, leaf)
    members = defaultdict(set)       # ctx node id -> unit types under it
    nunits = 0
    for toks, a0, a1 in EXP:
        us = []
        for e in L.records[a0:a1]:
            if R3.committed(e) is None or e.leaf is None:
                continue
            ty = " ".join(toks[e.span[0]:e.span[1]])
            us.append((e.span[0], e.span[1], ty, e.leaf))
            for nd in L.ctx.ancestors(e.leaf):
                members[nd.id].add(ty)
        units.append(us)
        nunits += len(us)
    print("units", nunits, "types", len(members[L.ctx.root.id]), "sentences without units", sum(1 for u in units if not u), flush=True)
    root = L.ctx.root.id
    cc = {}

    def concept(leaf, k):
        key = (leaf.id, k)
        if key not in cc:
            p = L.ctx.ancestors(leaf)
            assert p[-1].id == root
            cc[key] = next((nd.id for nd in p if len(members[nd.id]) >= k), root)
        return cc[key]

    rng = random.Random("r32-draw-%d" % seed)
    draws = []
    for d in range(ndraw):
        si = rng.randrange(len(train))
        u = rng.random()
        draws.append((d, si, u, random.Random("r32-sub-%d-%d" % (seed, d)).random()))
    pats = {tuple(G2.TAG[w] for w in s) for s in train}
    jcache = {}

    def judge(toks):
        k = tuple(toks)
        if k not in jcache:
            jcache[k] = G2.judge(list(toks))[0]
        return jcache[k]

    res = {"cell": cell, "seed": seed, "n": n, "draws": ndraw, "units": nunits, "unit_types": len(members[root]), "train_patterns": len(pats),
           "options": ARMS.opts(cell), "memory": {"records": snap[0], "ctx_root_count": snap[1], "cnt_root_count": snap[2]}, "E1": {}}
    sorted_members = {}
    for k in KS:
        cnt = defaultdict(int)
        ex, sizes = [], defaultdict(int)
        for d, si, u, v in draws:
            us = units[si]
            if not us:
                cnt["nounit"] += 1
                continue
            i, j, ty, leaf = us[int(u * len(us))]
            cid = concept(leaf, k)
            sizes[cid] = len(members[cid])
            if cid not in sorted_members:
                sorted_members[cid] = sorted(members[cid])
            cand = [x for x in sorted_members[cid] if x != ty]
            if not cand:
                cnt["none"] += 1
                continue
            sub = cand[int(v * len(cand))]
            s = train[si]
            toks = list(s[:i]) + sub.split() + list(s[j:])
            synok = judge(toks) in ("syn", "sem")
            ns = tuple(G2.TAG[x] for x in toks) not in pats
            cnt["syn"] += synok
            cnt["new"] += tuple(toks) not in trainset
            cnt["newstruct"] += ns
            cnt["syn_newstruct"] += synok and ns
            if len(ex) < 12 and synok and ns:
                ex.append({"sentence": " ".join(s), "unit": ty, "substitute": sub, "result": " ".join(toks)})
        sz = sorted(sizes.values()) or [0]
        res["E1"][str(k)] = {"syn_share": cnt["syn"] / ndraw, "new_structure_count": cnt["newstruct"], "syn_new_structure_count": cnt["syn_newstruct"],
                             "no_candidate": cnt["none"], "no_unit": cnt["nounit"], "concepts_drawn": len(sizes), "concept_size_median": statistics.median(sz),
                             "concept_size_max": sz[-1], "examples": ex}
        print("E1 k=%d" % k, {a: b for a, b in res["E1"][str(k)].items() if a != "examples"}, "%ds" % (time.time() - t0), flush=True)

    # ---- E5 (report only): parse consistency, learning off
    _argv = sys.argv
    sys.argv = ["x", "g2"]
    import r235_consist as C5  # noqa: E402
    import r235_consist_table as T5  # noqa: E402
    sys.argv = _argv
    GP = C5.GP
    Cfull = G2.load_corpus(seed, 4000)
    A = GP.held_unseen(Cfull, 4000)
    B = C5.shared_test()

    def pr(S):
        L._quiet = True
        try:
            return [GP.tree_spans(L.parse(list(s))["chosen"], len(s)) for s in S]
        finally:
            L._quiet = False

    TA, TB = pr(A), pr(B)
    assert snap == (len(L.records), L.ctx.root.count, L.cnt.root.count)
    fsA = T5.fs([sorted([i, j] for i, j in t) for t in TA])
    rec, f1 = T5.gold_scores(A, [sorted(GP.gold(s)) for s in A], fsA)
    tags = [[G2.TAG[w] for w in s] for s in A]
    res["E5"] = {"C1": T5.c1(A, tags, fsA), "C2": T5.c2(A, fsA), "C2_3": T5.c2(A, fsA, 3), "recall": rec, "F1": f1,
                 "B_trees": [sorted([i, j] for i, j in t) for t in TB]}
    print("E5", {a: b for a, b in res["E5"].items() if a != "B_trees"}, flush=True)
    res["memory_unchanged"] = True
    res["seconds"] = round(time.time() - t0)
    with open("%s/e1_%s_s%d.json" % (out, cell, seed), "w", encoding="utf-8") as fh:
        json.dump(res, fh)
    print("done", "%ds" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()

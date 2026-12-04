"""R31 (registration: results/story_gen/r240_concept_chunks.md, "USER exchange + R31 registration (2026-12-04 ...)"): offline comparison of concept-NAME
values in the window slots.  READ-ONLY diagnostic; the learner is unchanged.  Reuses R30 (r240_r30.py) memory, units and draws exactly.
usage: r240_r31.py own <seed> [n=1000] [draws=2000] [outdir=experiments/v3/results/story_gen/r240/r31]
 -> <outdir>/r31_own_s<seed>.json
Arms (window slots l1..l5, r1..r5): W raw tokens; W_f occurrence band names (all bands); W_ip occurrence names, naming "ipath" on the same sort path;
W_ty type names (band-name bags pooled over all occurrences of the word type in training); W_tf two attributes per slot (lN_tok, lN_name).
Concept at breadth k in KS: first node on the unit type's leaf->root path with >= k distinct unit types."""
import json
import os
import random
import re
import statistics
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r234_grammar2 as G2  # noqa: E402
from trellis2.cu_cobweb import CUCobwebTree  # noqa: E402
from trellis2.trellis3 import BOS, EOS  # noqa: E402
from trellis2.trellis3_r233 import Trellis3R233  # noqa: E402

CFG = "experiments/v3/results/story_gen/r214p01/cfg_w5.json"
KS = (2, 4, 8, 16, 32, 64, 128)
ARMS = ("W", "W_f", "W_ip", "W_ty", "W_tf")
WATTR = ["l%d" % m for m in range(1, 6)] + ["r%d" % m for m in range(1, 6)]
TFATTR = [a + s for a in WATTR for s in ("_tok", "_name")]
R30DIR = "experiments/v3/results/story_gen/r240/r30"


def main():
    mem, seed = sys.argv[1], int(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    ndraw = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
    out = sys.argv[5] if len(sys.argv) > 5 else "experiments/v3/results/story_gen/r240/r31"
    assert mem == "own"
    full = (n == 1000 and ndraw == 2000)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    cfg = json.load(open(CFG))
    train = [s for s, _ in G2.load_corpus_full(seed, n)["train"]][:n]
    trainset = {tuple(s) for s in train}
    L = Trellis3R233(seed=seed, parse_min_bits=0, **cfg)
    for s in train:
        L.learn(s, follows=False)
    snap = (len(L.records), L.ctx.root.count, L.cnt.root.count)
    print("trained", mem, seed, snap, "%ds" % (time.time() - t0), flush=True)
    assert L.force is None
    if full:
        line = [l for l in open("logs/r30_own_s%d.log" % seed) if l.startswith("trained own")][0]
        m = re.match(r"trained own (\d+) \(([\d.]+), ([\d.e+-]+), ([\d.e+-]+)\)", line)
        assert int(m.group(1)) == seed
        assert (snap[0], snap[1], snap[2]) == (int(m.group(2)), float(m.group(3)), float(m.group(4))), (snap, line)
        print("ASSERT memory == R30 log: OK", flush=True)

    def parse_q(toks):
        L._quiet = True
        try:
            return L.parse(list(toks))
        finally:
            L._quiet = False

    def name_and_ip(e):
        """W_f name (as R30) and the ipath name on the path the W_f name comes from."""
        L._quiet = True
        try:
            nm = L._ctx_name(e, True)
            assert isinstance(nm, list)
            if e.leaf is not None:
                path = L.ctx.ancestors(e.leaf)[::-1]
            else:
                path = e.memo["ctxp"] if "ctxp" in e.memo else L.ctx.categorize(e.ctx)
            assert L._path_ids(path) == nm              # same path as the W_f name
            ip = L._path_ids(path, "ipath")
        finally:
            L._quiet = False
        return list(nm), list(ip)

    units, wnames, wips = [], [], []
    for s in train:
        r0 = parse_q(s)
        keys = list(r0["chosen"])
        pr = [name_and_ip(e) for e in r0["words"]]
        assert len(pr) == len(s)
        wnames.append([p[0] for p in pr])
        wips.append([p[1] for p in pr])
        sp = {(i, j) for i, k, j in keys} | {(q, q + 1) for q in range(len(s))}
        units.append(sorted(sp))
    assert snap == (len(L.records), L.ctx.root.count, L.cnt.root.count)
    print("units", sum(map(len, units)), "%ds" % (time.time() - t0), flush=True)

    # ---- type names: pool each word type's occurrence band-name bags (each occurrence normalised), then normalise
    pool = defaultdict(lambda: defaultdict(float))
    names_by_type = defaultdict(list)
    for si, s in enumerate(train):
        for q, w in enumerate(s):
            nm = wnames[si][q]
            names_by_type[w].append(tuple(nm))
            for v in nm:
                pool[w][v] += 1.0 / len(nm)
    tyname = {w: {v: x / sum(b.values()) for v, x in b.items()} for w, b in pool.items()}
    # diagnostic
    tot = sum(len(v) for v in names_by_type.values())
    dist = {w: len(set(v)) for w, v in names_by_type.items()}
    modal = {w: Counter(v).most_common(1)[0][1] for w, v in names_by_type.items()}
    diag = {"word_types": len(names_by_type), "occurrences": tot,
            "mean_distinct_names_freq_weighted": sum(dist[w] * len(names_by_type[w]) for w in dist) / tot,
            "mean_distinct_names_per_type": sum(dist.values()) / len(dist),
            "modal_name_share_of_occurrences": sum(modal.values()) / tot}
    print("diag", diag, flush=True)

    # ---- window bags per unit type
    occ = []
    order = []
    bags = {a: defaultdict(lambda: defaultdict(lambda: defaultdict(float))) for a in ARMS}
    for si, s in enumerate(train):
        t = [BOS] * 5 + list(s) + [EOS] * 5
        tf = [[BOS]] * 5 + wnames[si] + [[EOS]] * 5
        tip = [[BOS]] * 5 + wips[si] + [[EOS]] * 5
        tty = [{BOS: 1.0}] * 5 + [tyname[w] for w in s] + [{EOS: 1.0}] * 5
        for (i, j) in units[si]:
            w = " ".join(s[i:j])
            occ.append((si, i, j, w))
            if w not in bags["W"]:
                order.append(w)
            for m in range(1, 6):
                for a, q in (("l%d" % m, 5 + i - m), ("r%d" % m, 5 + j + m - 1)):
                    bags["W"][w][a][t[q]] += 1.0
                    bags["W_tf"][w][a + "_tok"][t[q]] += 1.0
                    for arm, ids in (("W_f", tf[q]), ("W_ip", tip[q])):
                        for v in ids:
                            bags[arm][w][a][v] += 1.0 / len(ids)
                    for v in tf[q]:
                        bags["W_tf"][w][a + "_name"][v] += 1.0 / len(tf[q])
                    for v, x in tty[q].items():
                        bags["W_ty"][w][a][v] += x
    assert snap == (len(L.records), L.ctx.root.count, L.cnt.root.count)
    print("bags built %ds" % (time.time() - t0), flush=True)

    def build(bg, attrs):
        tree = CUCobwebTree(list(attrs), seed=seed)
        tree.exact_alone = True
        leaf = {}
        for w in order:
            x = {a: {k: v / sum(bg[w][a].values()) for k, v in bg[w][a].items()} for a in attrs}
            leaf[w] = tree.ifit(x)
        members = defaultdict(set)
        paths = {}
        for w in order:
            p = tree.ancestors(leaf[w])
            assert p[-1].id == tree.root.id
            paths[w] = p
            for nd in p:
                members[nd.id].add(w)
        return tree, paths, members

    arms = {}
    for name in ARMS:
        arms[name] = build(bags[name], TFATTR if name == "W_tf" else WATTR)
        print("built", name, len(order), "types; tree nodes", len(arms[name][2]), "%ds" % (time.time() - t0), flush=True)

    def concept(name, w, k):
        tree, paths, members = arms[name]
        for nd in paths[w]:
            if len(members[nd.id]) >= k:
                return nd.id
        return tree.root.id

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
    if full:
        r30 = json.load(open("%s/r30_own_s%d.json" % (R30DIR, seed)))
        ref = [(r[1], r[2], r[3]) for r in r30["arms"]["W"]["8"]["draw_records"]]
        mine = [(o[0], o[1], o[2]) for _, o, _ in draws]
        assert ref == mine, "draw list differs from R30"
        print("ASSERT draws == R30 draw_records: OK", flush=True)
    pats = {tuple(G2.TAG[w] for w in s) for s in train}
    jcache = {}

    def judge(toks):
        k = tuple(toks)
        if k not in jcache:
            jcache[k] = G2.judge(list(toks))[0]
        return jcache[k]

    res = {"mem": mem, "seed": seed, "n": n, "draws": ndraw, "units": len(occ), "unit_types": len(order), "type_name_diagnostic": diag, "arms": {}}
    for name in ARMS:
        _, _, members = arms[name]
        res["arms"][name] = {}
        for k in KS:
            cons = {w: concept(name, w, k) for w in order}
            sizes = {}
            for w in order:
                sizes[cons[w]] = len(members[cons[w]])
            sz = sorted(sizes.values())
            tw = [len(members[cons[w]]) for w in order]
            cnt = {"syn": 0, "new": 0, "newstruct": 0, "syn_newstruct": 0, "none": 0}
            for d, (si, i, j, w), u in draws:
                cand = sorted(x for x in members[cons[w]] if x != w)
                if not cand:
                    cnt["none"] += 1
                    continue
                s = train[si]
                sub = cand[int(u * len(cand))]
                toks = list(s[:i]) + sub.split() + list(s[j:])
                lab = judge(toks)
                cnt["syn"] += lab in ("syn", "sem")
                cnt["new"] += tuple(toks) not in trainset
                ns = tuple(G2.TAG[x] for x in toks) not in pats
                cnt["newstruct"] += ns
                cnt["syn_newstruct"] += (lab in ("syn", "sem")) and ns
            res["arms"][name][str(k)] = {
                "syn_share": cnt["syn"] / ndraw, "new_share": cnt["new"] / ndraw, "new_structure_count": cnt["newstruct"],
                "syn_new_structure_count": cnt["syn_newstruct"], "no_candidate": cnt["none"], "concepts": len(sizes),
                "concept_size_median": statistics.median(sz), "concept_size_max": sz[-1],
                "concept_size_mean_type_weighted": sum(tw) / len(tw)}
            print(name, k, res["arms"][name][str(k)], flush=True)
    assert snap == (len(L.records), L.ctx.root.count, L.cnt.root.count)
    res["memory_unchanged"] = True
    res["memory"] = {"records": snap[0], "ctx_root_count": snap[1], "cnt_root_count": snap[2]}
    res["asserts_full_run"] = full
    res["seconds"] = round(time.time() - t0)
    with open("%s/r31_%s_s%d.json" % (out, mem, seed), "w", encoding="utf-8") as f:
        json.dump(res, f)
    print("done", "%ds" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()

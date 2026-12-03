"""R23 D3 (registry r240_concept_chunks.md "R23 D3 registration"): corpus-only graded frame clustering of word TYPES with Cobweb.
No learner, no generation.  The clustering function sees raw tokens only; gold labels are used ONLY in r240_r23d2.score()/comp().
usage: python r240_r23d3.py run IDX   (IDX 0..35, writes r23/d3_parts/IDX.json)   |   python r240_r23d3.py agg   -> r23/d3.txt, d3.json"""
import json, os, sys, time, inspect, statistics
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))
import r240_r23d2 as D2  # noqa: E402  (score, comp, load, DEFS: unchanged)
from trellis2.incremental_cobweb import IncrementalCobwebTree  # noqa: E402

OUT = D2.OUT
PARTS = os.path.join(OUT, "d3_parts")
SETTINGS = {"S1": ("raw", "basic"), "S2": ("class", "basic"), "S3": ("class", "deep")}
GRS, DEV, NS = ("g1", "g2"), (13, 17, 19), (125, 1000)
CELLS = [(gr, sd, n, st) for st in SETTINGS for gr in GRS for sd in DEV for n in NS]  # 36
ATTRS = ("L1", "L2", "L3", "R1", "R2", "R3")
K, R = 3, 8


def readout(tree, leaf, cut):
    """Class node of the leaf's path (root excluded) or None (unclassed)."""
    path = []
    n = leaf
    while n is not None and n.parent is not None:
        path.append(n); n = n.parent
    if not path: return None
    path.reverse()                                  # shallow -> deep, root excluded
    root = tree.root
    if cut == "basic":
        e0, tot = tree.ec(root), root.count
        best, bv = None, None
        for nd in path:
            v = nd.count / tot * (tree.ec(nd) - e0)
            if bv is None or v > bv + 1e-12: best, bv = nd, v   # ties -> shallower
    else:
        best = None
        for nd in path:
            if nd.count >= 2 - 1e-9: best = nd                 # deepest with >= 2 types
        if best is None: return None
    return best if best.count >= 2 - 1e-9 else None


def cluster(train, level, cut, seed, check=None):
    """Online one-pass Cobweb clustering of word types.  Input: token lists only."""
    tree = IncrementalCobwebTree(ATTRS, seed=seed)
    tree.exact_alone = True; tree.partial = False
    mem = defaultdict(lambda: [Counter() for _ in ATTRS])
    leaf, desc, last = {}, {}, {}
    stats = {"ifit": 0}

    def reader():
        cache = {}
        def c(u):
            if u in cache: return cache[u]
            v = u
            if u in leaf:
                nd = readout(tree, leaf[u], cut)
                if nd is not None: v = nd.id
            cache[u] = v
            return v
        return c

    def describe(w, c):
        d = {}
        for a, cn in zip(ATTRS, mem[w]):
            tot = sum(cn.values()); bag = {}
            for u, k in cn.items():
                key = c(u) if level == "class" else u
                bag[key] = bag.get(key, 0.0) + k / tot
            d[a] = bag
        return d

    def refit(w, new):
        if w in leaf: tree.unfit(leaf[w], desc[w], 1.0)
        leaf[w] = tree.ifit(new, 1.0); desc[w] = new; stats["ifit"] += 1

    tick = 0
    for si, s in enumerate(train):
        c = reader() if level == "class" else None            # 1. frozen for this sentence
        L = len(s)
        for i, w in enumerate(s):                              # 2. raw memory
            for k in range(1, K + 1):
                mem[w][k - 1][s[i - k] if i - k >= 0 else "<s>"] += 1
                mem[w][K + k - 1][s[i + k] if i + k < L else "</s>"] += 1
        types = list(dict.fromkeys(s))
        for w in types:                                        # 3. re-describe the sentence's types
            tick += 1; refit(w, describe(w, c)); last[w] = tick
        if level == "class" or True:                           # 4. at most R other types, least recently described first
            c2 = reader() if level == "class" else None
            ts = set(types)
            cand = sorted((w for w in leaf if w not in ts), key=lambda w: last[w])[:R]
            for w in cand:
                tick += 1; last[w] = tick
                new = describe(w, c2)
                if new != desc[w]: refit(w, new)
        if check and (si + 1) % 100 == 0: tree.check_invariants()
    c = reader()                                               # final partition read once
    cls = {w: c(w) for w in leaf}
    return cls, tree, leaf, stats


def depth(tree):
    best, st = 0, [(tree.root, 0)]
    while st:
        n, d = st.pop(); best = max(best, d); st.extend((ch, d + 1) for ch in n.children)
    return best


def run_cell(i):
    gr, sd, n, st = CELLS[i]
    level, cut = SETTINGS[st]
    tr = D2.load(gr, sd, n)
    t0 = time.time()
    cls, tree, leaf, stats = cluster(tr, level, cut, sd, check=(gr == "g2" and sd == 13 and n == 1000 and st == "S2"))
    wall = time.time() - t0
    # test (c): each type exactly once in the tree
    assert sum(l.count for l in tree.leaves()) == len(leaf) == len({w for s in tr for w in s}), "type count mismatch"
    tree.check_invariants()
    r = D2.score(cls)
    mem = defaultdict(list)
    for w, cc in cls.items(): mem[cc].append(w)
    sizes = [len(v) for v in mem.values() if len(v) >= 2]
    r.update({"mean_typed_class": (sum(sizes) / len(sizes)) if sizes else 0.0, "median_typed_class": statistics.median(sizes) if sizes else 0.0,
              "depth": depth(tree), "ifit": stats["ifit"], "wall": wall})
    if gr == "g2" and n == 1000 and sd == 13: r["top10"] = D2.comp(cls, tr)
    os.makedirs(PARTS, exist_ok=True)
    json.dump({"cell": [gr, sd, n, st], "r": r}, open(os.path.join(PARTS, "%d.json" % i), "w", encoding="utf-8"))
    print(CELLS[i], {k: v for k, v in r.items() if k != "top10"}, flush=True)


def audit():
    src = inspect.getsource(cluster) + inspect.getsource(readout)
    bad = [t for t in ("TAG", "LEX", "semtype", "syncat", "G1", "G2", "gold", "judge", "grammar") if t in src]
    assert not bad, "clustering function mentions " + str(bad)


def agg():
    audit()
    R = {}
    for i in range(len(CELLS)):
        d = json.load(open(os.path.join(PARTS, "%d.json" % i), encoding="utf-8")); R[tuple(d["cell"])] = d["r"]
    mean = lambda gr, n, st, k: sum(R[(gr, sd, n, st)][k] for sd in DEV) / 3
    D = json.load(open(os.path.join(OUT, "d2.json"), encoding="utf-8"))
    dm = lambda gr, n, lv, m, k: sum(D["|".join(map(str, (gr, n, lv, m, sd)))][k] for sd in DEV) / 3
    K1 = ["verb_typed", "noun_typed", "noun_pur", "verb_pur", "syncat_pur", "pos_pur", "largest", "n_classes"]
    K2 = ["mean_typed_class", "median_typed_class", "depth", "ifit", "wall"]
    head = D2.DEFS.split("\n")[0]
    L = ["R23 D3 (registry r240_concept_chunks.md 'R23 D3 registration'); scores via r240_r23d2.score() unchanged; definitions as at the top of d2.txt.",
         "Settings: S1 raw values + basic cut; S2 class-level values + basic cut; S3 class-level values + deep cut. k=3, r=8, Cobweb = IncrementalCobwebTree (Fisher CU, merge/split on, exact_alone=True, partial=False, seed = data seed).",
         "Basic cut = node on path (root excluded) maximising P(C)*[EC(C)-EC(root)], ties shallower; deep cut = deepest node with >= 2 types; a 1-type node = unclassed.",
         "Rows D2-* are copied from d2.json (hard union-find, mean of the same dev seeds), not re-run.", "",
         "TABLE (mean over dev seeds 13/17/19)",
         "| grammar | n | variant | m | verb typed | noun typed | noun semtype purity | verb selection purity | syncat purity | POS purity | largest class | classes (>=2) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for gr in GRS:
        for n in NS:
            for lv in ("raw", "class"):
                for m in (1, 2):
                    L.append("| %s | %d | D2-%s | %d | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.1f | %.1f |" % ((gr, n, lv, m) + tuple(dm(gr, n, lv, m, k) for k in K1)))
            for st in SETTINGS:
                L.append("| %s | %d | %s | - | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.1f | %.1f |" % ((gr, n, st) + tuple(mean(gr, n, st, k) for k in K1)))
    L += ["", "Report-only (mean over dev seeds): mean/median types per typed class, tree depth, ifit calls, wall seconds",
          "| grammar | n | setting | mean typed class | median typed class | depth | ifit | wall s |", "|---|---|---|---|---|---|---|---|"]
    for gr in GRS:
        for n in NS:
            for st in SETTINGS:
                L.append("| %s | %d | %s | %.2f | %.1f | %.1f | %.0f | %.0f |" % ((gr, n, st) + tuple(mean(gr, n, st, k) for k in K2)))
    gates = {}
    for st in SETTINGS:
        g = lambda k: mean("g2", 1000, st, k)
        gates[st] = {"verb typed >= .50": g("verb_typed") >= .50, "verb selection purity >= .70": g("verb_pur") >= .70,
                     "noun semtype purity >= .70": g("noun_pur") >= .70, "syncat purity >= .95": g("syncat_pur") >= .95}
    best = max(SETTINGS, key=lambda st: (sum(gates[st].values()), -list(SETTINGS).index(st)))
    gref = dm("g1", 1000, "raw", 1, "noun_pur"); thr = gref - .05
    guard = {st: mean("g1", 1000, st, "noun_pur") for st in SETTINGS}
    gates[best]["g1 noun purity >= %.3f" % thr] = guard[best] >= thr
    L += ["", "GATES at g2 n=1000 (mean of 3 dev seeds), per setting:"]
    for st in SETTINGS:
        L.append("  %s: %s" % (st, " | ".join("%s: %s" % (k, "PASS" if v else "FAIL") for k, v in gates[st].items())))
    L.append("Best setting = %s (most g2 gates passed, ties -> earlier of S1,S2,S3)." % best)
    L.append("g1 n=1000 guard: noun purity S1 %.3f, S2 %.3f, S3 %.3f; threshold = R22 raw m=1 %.3f - .05 = %.3f; best %s -> %s" % (
        guard["S1"], guard["S2"], guard["S3"], gref, thr, best, "PASS" if gates[best]["g1 noun purity >= %.3f" % thr] else "FAIL"))
    ok = all(gates[best].values())
    L.append("VERDICT: %s (setting %s). %s" % ("ALL GATES PASS" if ok else "FAIL", best,
             "Register the R23 learner test before building it." if ok else "Stop this line; no learner is built."))
    L += ["", "10 largest classes, g2 n=1000 seed 13, setting %s (size; POS = word types; semtype = noun type / verb subj>obj kind):" % best]
    for e in R[("g2", 13, 1000, best)]["top10"]:
        L.append("  size %d POS %s semtype %s e.g. %s" % (e["size"], e["pos"], e["semtype"], " ".join(e["sample"])))
    open(OUT + "/d3.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump({"|".join(map(str, k)): v for k, v in R.items()}, open(OUT + "/d3.json", "w", encoding="utf-8"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1] == "run": run_cell(int(sys.argv[2]))
    else: agg()

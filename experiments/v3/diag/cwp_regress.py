"""Regression check for the compiled Cobweb (cobweb_cu_trellis) behind TRELLIS: trains the r240_rep9 base cell exactly
(Trellis3R233 seed 13, cfg_w5, grammar 2 n=300, learn(s, follows=False)) and prints record count, root counts, a sha256 over both
trees (sorted node id, count, sorted av items) and logZ of 20 held-out sentences parsed with learning frozen.
usage (from Chunking-Cobweb): TRELLIS_CWP_BUILD=<build dir> python experiments/v3/diag/cwp_regress.py"""
import hashlib
import json
import os
import sys

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r234_grammar2 as G2  # noqa: E402
from trellis2.trellis3_r233 import Trellis3R233  # noqa: E402
import trellis2.cu_cobweb as CU  # noqa: E402


def tree_hash(t):
    h = hashlib.sha256()
    rows = []
    for n in t.nodes():
        av = n.av
        items = sorted((repr(a), sorted((repr(v), repr(c)) for v, c in dict(av[a]).items())) for a in av.keys())
        rows.append((n.id, repr(n.count), items))
    for r in sorted(rows, key=lambda r: r[0]):
        h.update(repr(r).encode())
    return h.hexdigest(), len(rows)


if __name__ == "__main__":
    seed, n = 13, 300
    cfg = json.load(open("experiments/v3/results/story_gen/r214p01/cfg_w5.json"))
    C = G2.load_corpus_full(seed, n)
    train = [s for s, _ in C["train"][:n]]
    held = [list(s) for s in C["held"][:20]]
    L = Trellis3R233(seed=seed, parse_min_bits=0, **cfg)
    for s in train:
        L.learn(s, follows=False)
    print("build", os.path.dirname(CU._cu.__file__))
    print("records", len(L.records))
    print("ctx.root.count", repr(L.ctx.root.count))
    print("cnt.root.count", repr(L.cnt.root.count))
    for name, t in (("ctx", L.ctx), ("cnt", L.cnt)):
        d, k = tree_hash(t)
        print(name, "nodes", k, "sha256", d)
    zs = []
    L._quiet = True
    try:
        for s in held:
            zs.append(L.parse(s)["logZ"])
    finally:
        L._quiet = False
    print("logZ_sum", repr(sum(zs)))
    print("logZ_each", " ".join(repr(z) for z in zs))

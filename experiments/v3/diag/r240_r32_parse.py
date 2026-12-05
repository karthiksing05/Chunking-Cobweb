"""R32 E3 (parse part): g1 parse recall / F1 on the 500 held-out sentences (r233_goldparse's held_unseen, gold, tree_spans, score), n=1000.
usage: r240_r32_parse.py <cell> <seed> [n=1000] [outdir]  -> <outdir>/parse_<cell>_s<seed>.json
Same learner as r240_r32_e1.py (Trellis3R233, parse_min_bits=0, cfg_w5 + cell options); trained as r233_goldparse does (L.learn(s), default follows);
parsed with learning off (_quiet).  Gold appears only in the scorer."""
import json
import os
import sys
import time

os.environ.pop("R233_GRAMMAR", None)
sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r233_goldparse as GP  # noqa: E402
import r240_r32_arms as ARMS  # noqa: E402
from trellis2.trellis3_r233 import Trellis3R233  # noqa: E402


def main():
    cell, seed = sys.argv[1], int(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    out = sys.argv[4] if len(sys.argv) > 4 else "experiments/v3/results/story_gen/r240/r32"
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    cfg = json.load(open("experiments/v3/results/story_gen/r214p01/cfg_w5.json"))
    C = GP.G.load_corpus(seed, 4000)
    stream = [s for s, _ in C["train"]][:n]
    held = GP.held_unseen(C, 4000)
    L = ARMS.make_cls(cell, Trellis3R233, {"parse_min_bits": 0})(seed=seed, **cfg)
    for s in stream:
        L.learn(s)
    snap = (len(L.records), L.ctx.root.count, L.cnt.root.count)
    print("trained", cell, seed, snap, "%ds" % (time.time() - t0), flush=True)
    L._quiet = True
    trees = [GP.tree_spans(L.parse(list(s))["chosen"], len(s)) for s in held]
    L._quiet = False
    assert snap == (len(L.records), L.ctx.root.count, L.cnt.root.count)
    sc = GP.score(trees, [GP.gold(s) for s in held])
    res = {"cell": cell, "seed": seed, "n": n, "held": len(held), "options": ARMS.opts(cell), **sc, "seconds": round(time.time() - t0)}
    print(json.dumps(res), flush=True)
    with open("%s/parse_%s_s%d.json" % (out, cell, seed), "w", encoding="utf-8") as fh:
        json.dump(res, fh)


if __name__ == "__main__":
    main()

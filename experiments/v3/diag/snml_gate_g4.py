"""G4 of docs/SNML_PORT.md: the 300-sentence g2 learner of cwp_regress.py with tree_objective="snml" (both trees) parses 20
held-out sentences; no NaN/inf; node counts and depths. Variants: (insert_only, prob).
usage: TRELLIS_CWP_BUILD=<build-trellis-snml> python experiments/v3/diag/snml_gate_g4.py [out.json]"""
import json
import math
import os
import sys
import time

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r234_grammar2 as G2  # noqa: E402
from trellis2.trellis3_r233 import Trellis3R233  # noqa: E402
import trellis2.cu_cobweb as CU  # noqa: E402


def depth(t):
    best, stack = 0, [(t.root, 0)]
    while stack:
        n, d = stack.pop()
        best = max(best, d)
        for c in n.children:
            stack.append((c, d + 1))
    return best


def run(seed, n, cfg, insert_only, prob):
    C = G2.load_corpus_full(seed, n)
    train = [s for s, _ in C["train"][:n]]
    held = [list(s) for s in C["held"][:20]]
    L = Trellis3R233(seed=seed, parse_min_bits=0, **cfg, tree_objective="snml", tree_insert_only=insert_only, prob=prob)
    t0 = time.time()
    for s in train:
        L.learn(s, follows=False)
    t_learn = time.time() - t0
    out = dict(insert_only=insert_only, prob=prob, objective=(L.ctx.objective, L.cnt.objective), records=len(L.records), learn_s=round(t_learn, 1))
    for name, t in (("ctx", L.ctx), ("cnt", L.cnt)):
        t.check_invariants()
        nodes = list(t.nodes())
        out[name] = dict(nodes=len(nodes), leaves=len(t.leaves()), depth=depth(t), root_count=t.root.count)
    zs = []
    L._quiet = True
    try:
        for s in held:
            zs.append(L.parse(s)["logZ"])
    finally:
        L._quiet = False
    out["logZ"] = zs
    out["finite"] = all(math.isfinite(z) for z in zs)
    out["logZ_sum"] = sum(zs)
    out["pass"] = out["finite"] and all(math.isfinite(out[k]["root_count"]) for k in ("ctx", "cnt"))
    return out


if __name__ == "__main__":
    seed, n = 13, 300
    cfg = json.load(open("experiments/v3/results/story_gen/r214p01/cfg_w5.json"))
    cfg["exact_alone"] = False   # cfg_w5 sets exact_alone="content", a CU rule that raises under SNML (docs/SNML_PORT.md)
    res = dict(build=os.path.dirname(CU._cu.__file__), runs=[])
    for insert_only, prob in ((False, "alpha"), (True, "alpha"), (False, "snml"), (True, "snml")):
        r = run(seed, n, cfg, insert_only, prob)
        res["runs"].append(r)
        print({k: v for k, v in r.items() if k != "logZ"}, flush=True)
    res["pass"] = all(r["pass"] for r in res["runs"])
    if len(sys.argv) > 1:
        open(sys.argv[1], "w", encoding="utf-8").write(json.dumps(res, indent=1))

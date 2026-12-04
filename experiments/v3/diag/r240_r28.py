"""R28 (registry "R28 registration"): R20 unchanged; every concept name read at the Corter & Gluck basic level of its leaf->root path,
argmax_n P(n) * (EC(n) - EC(root)), EC = the tree's own expected correct guesses.  Read-out only; gold not used by the method.
usage: r240_r28.py <content|context> <oracle 0|1> <memory gold|learner> <grammar g1|g2> <seed>
  -> results/story_gen/r240/r28/r20_<tag>_<grammar>_s<seed>_n1000.json (+ _levels.json)"""
import atexit
import json
import os
import random
import sys
from collections import Counter

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r234_grammar2 as G2  # noqa: E402
import r240_hgen as H  # noqa: E402
from r240_cgen7 import path_of  # noqa: E402
from trellis2.trellis3_r233 import Trellis3R233  # noqa: E402

naming, oracle, memory, gr, seed = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
H.OUT = "experiments/v3/results/story_gen/r240/r28"
os.makedirs(H.OUT, exist_ok=True)
if memory == "gold":
    H.Trellis3R233 = lambda **kw: Trellis3R233(force="gold", force_gold=G2.gold, **kw)
else:
    assert memory == "learner"
LV = Counter()        # level report: per tree, names at leaf / root / inner and summed distinct fillers under the named node


def basic_level(gram, leaf, sets):
    key = ("BL", leaf.id, id(sets))
    r = gram.memo.get(key)
    if r is not None:
        return r
    p = path_of(leaf)
    root = p[-1]
    L = gram._r28_L
    tree = L.ctx if sets is gram.cw else L.cnt
    assert root.id == tree.root.id, "leaf path does not end at the expected tree's root"
    ecr = tree.ec(root)
    best, r = None, None
    cr = root.count
    for n in reversed(p):                       # root first, so ties keep the more general node
        if n.count <= 0:
            continue
        s = n.count / cr * (tree.ec(n) - ecr)
        if best is None or s > best:
            best, r = s, n
    gram.memo[key] = r
    t = "ctx" if tree is L.ctx else "cnt"
    LV[t + ":names"] += 1
    LV[t + ":" + ("leaf" if r.id == p[0].id else "root" if r.id == root.id else "inner")] += 1
    LV[t + ":fillers"] += len(sets.get(r.id, ()))
    LV[t + ":depth_from_leaf"] += [n.id for n in p].index(r.id)
    return r


_G7, _G8 = H.R7.Gram7, H.R8.Gram8


class Gram7B(_G7):
    def __init__(self, L, EXP, k):
        self._r28_L = L
        super().__init__(L, EXP, k)

    def _count_name(self, leaf, sets):
        return basic_level(self, leaf, sets)


class Gram8B(_G8):
    def __init__(self, L, EXP, kc, k, g2):
        self._r28_L = L
        super().__init__(L, EXP, kc, k, g2)

    def _count_name(self, leaf, sets, k):
        return basic_level(self, leaf, sets)


if naming == "content":
    H.R7.Gram7 = Gram7B
    cond = "h:content:16:0"
else:
    H.R8.Gram8 = Gram8B
    cond = "h:context:4:0"
ST = Counter()
if oracle:
    assert gr == "g2"
    T = G2.TAG
    rng = random.Random(240001)
    FULL, PRE = set(), set()
    for _ in range(200000):
        t = tuple(T[w] for w in G2.sample_sentence(rng)[0])
        FULL.add(t)
        for i in range(1, len(t) + 1):
            PRE.add(t[:i])

    class HGenO(H.HGen):
        def fill_dict(self, C, out, end):
            ws, Z = super().fill_dict(C, out, end)
            if not ws:
                return ws, Z
            p = tuple(T.get(w, "?") for w in out)
            S = FULL if end else PRE
            ws2 = {w: x for w, x in ws.items() if p + (T.get(w, "?"),) in S}
            ST["fill_calls"] += 1
            ST["fill_changed"] += len(ws2) != len(ws)
            ST["fill_emptied"] += not ws2
            return ws2, sum(ws2.values())

    H.HGen = HGenO
tag = "%sBL%so%d" % (naming, memory[0], oracle)
atexit.register(lambda: json.dump({"levels": dict(LV), "oracle": dict(ST)},
                                  open("%s/r20_%s_%s_s%s_n1000_levels.json" % (H.OUT, tag, gr, seed), "w")))
sys.argv = [sys.argv[0], tag, gr, seed, "1000", cond]
H.main()

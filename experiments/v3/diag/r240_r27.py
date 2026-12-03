"""R27 (registry "R27 registration"): R20 unchanged on gold-unit memory, slot names read at COARSER levels of the existing trees
(count-naming threshold k / k_c), optional R25c grammar-prefix word oracle.  Diagnostic only.
usage: r240_r27.py <content|context> <k> <oracle 0|1> <seed> -> results/story_gen/r240/r27/r20_<tag>_g2_s<seed>_n1000.json"""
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
from trellis2.trellis3_r233 import Trellis3R233  # noqa: E402

naming, K, oracle, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
H.OUT = "experiments/v3/results/story_gen/r240/r27"
os.makedirs(H.OUT, exist_ok=True)
H.Trellis3R233 = lambda **kw: Trellis3R233(force="gold", force_gold=G2.gold, **kw)
_G7, _G8 = H.R7.Gram7, H.R8.Gram8
if naming == "content":
    H.R7.Gram7 = lambda L, EXP, k: _G7(L, EXP, K)
    cond = "h:content:16:0"
else:
    H.R8.Gram8 = lambda L, EXP, kc, k, g2: _G8(L, EXP, K, k, g2)
    cond = "h:context:4:0"
ST = Counter({"k": K})
if oracle:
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
tag = "%sk%do%d" % (naming, K, oracle)
atexit.register(lambda: json.dump(dict(ST), open("%s/r20_%s_g2_s%s_n1000_oracle.json" % (H.OUT, tag, seed), "w")))
sys.argv = [sys.argv[0], tag, "g2", seed, "1000", cond]
H.main()

"""R25c (registry "R25c registration"): R20 with a grammar-PREFIX word oracle (diagnostic only, never a method).
usage: r240_r25c.py <arm gold|cur> <oracle 0|1> <seed>  -> results/story_gen/r240/r25c/r20_<arm>o<oracle>_g2_s<seed>_n1000.json (+ _oracle.json)
A word w may fill the next position only if TAG(frozen words + w) is a prefix of some g2 structure (a complete structure if the slot ends the
sentence), structures = TAG patterns of 200,000 sample_sentence draws (rng 240001, as grammar recovery stage 1). Agreement / semantics not enforced.
r240_hgen.py unchanged (HGen.fill_dict subclassed).  Empty fills take R20's existing dead-end path."""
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

arm, oracle, seed = sys.argv[1], int(sys.argv[2]), sys.argv[3]
H.OUT = "experiments/v3/results/story_gen/r240/r25c"
os.makedirs(H.OUT, exist_ok=True)
if arm == "gold":
    H.Trellis3R233 = lambda **kw: Trellis3R233(force="gold", force_gold=G2.gold, **kw)
T = G2.TAG
rng = random.Random(240001)
FULL, PRE = set(), set()
for _ in range(200000):
    t = tuple(T[w] for w in G2.sample_sentence(rng)[0])
    FULL.add(t)
    for i in range(1, len(t) + 1):
        PRE.add(t[:i])
ST = Counter({"structures": len(FULL), "prefixes": len(PRE)})


class HGenO(H.HGen):
    def fill_dict(self, C, out, end):
        ws, Z = super().fill_dict(C, out, end)
        if not ws:
            return ws, Z
        p = tuple(T.get(w, "?") for w in out)
        S = FULL if end else PRE
        ws2 = {w: x for w, x in ws.items() if p + (T.get(w, "?"),) in S}
        ST["fill_calls"] += 1
        if len(ws2) != len(ws):
            ST["fill_changed"] += 1
        if not ws2:
            ST["fill_emptied"] += 1
        return ws2, sum(ws2.values())


if oracle:
    H.HGen = HGenO
atexit.register(lambda: json.dump(dict(ST), open("%s/r20_%so%d_g2_s%s_n1000_oracle.json" % (H.OUT, arm, oracle, seed), "w")))
sys.argv = [sys.argv[0], "%so%d" % (arm, oracle), "g2", seed, "1000", "h:content:16:0,h:context:4:0"]
H.main()

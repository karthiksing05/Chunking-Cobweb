"""R25b (registry "R25b registration"): R20 with a POS-pure word-slot ORACLE (diagnostic only, never a method).
usage: r240_r25b.py <arm gold|cur> <oracle 0|1> <seed>  -> results/story_gen/r240/r25b/r20_<arm>o<oracle>_g2_s<seed>_n1000.json (+ _oracle.json counters)
r240_hgen.py is unchanged: HGen is subclassed so fill_dict (the word-slot fill) drops candidate words whose gold TAG differs from the
majority gold TAG (token counts of the training words filed under the slot concept; ties: any tied TAG).  Concepts with no training words: unrestricted
(counted).  gold = Trellis3R233(force="gold", force_gold=G2.gold) memory (as Stage 0); cur = the current learner (as R20 dev).
Conditions h:content:16:0, h:context:4:0.  oracle 0 = no filter (reproduction check)."""
import atexit
import json
import os
import sys
from collections import Counter

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r234_grammar2 as G2  # noqa: E402
import r240_hgen as H  # noqa: E402
from trellis2.trellis3_r233 import Trellis3R233  # noqa: E402

arm, oracle, seed = sys.argv[1], int(sys.argv[2]), sys.argv[3]
H.OUT = "experiments/v3/results/story_gen/r240/r25b"
if arm == "gold":
    H.Trellis3R233 = lambda **kw: Trellis3R233(force="gold", force_gold=G2.gold, **kw)
ST = Counter()


class HGenO(H.HGen):
    def _allowed(self, C):
        c = self._ac.get(C) if hasattr(self, "_ac") else None
        if not hasattr(self, "_ac"):
            self._ac = {}
        if C in self._ac:
            return self._ac[C]
        wc = self.g.words.get(C) or {}
        t = Counter()
        for w, n in wc.items():
            t[G2.TAG.get(w)] += n
        if not t:
            a = None
            ST["concept_no_words"] += 1
        else:
            m = max(t.values())
            a = {k for k, v in t.items() if v == m}
            ST["concepts_restricted"] += 1
            if len(a) > 1:
                ST["concepts_tied"] += 1
        self._ac[C] = a
        return a

    def fill_dict(self, C, out, end):
        ws, Z = super().fill_dict(C, out, end)
        if not oracle or not ws:
            return ws, Z
        a = self._allowed(C)
        if a is None:
            ST["fill_unrestricted"] += 1
            return ws, Z
        ws2 = {w: x for w, x in ws.items() if G2.TAG.get(w) in a}
        ST["fill_calls"] += 1
        if len(ws2) != len(ws):
            ST["fill_changed"] += 1
        return ws2, sum(ws2.values())


if oracle:
    H.HGen = HGenO
atexit.register(lambda: json.dump(dict(ST), open("%s/r20_%so%d_g2_s%s_n1000_oracle.json" % (H.OUT, arm, oracle, seed), "w")))
sys.argv = [sys.argv[0], "%so%d" % (arm, oracle), "g2", seed, "1000", "h:content:16:0,h:context:4:0"]
H.main()

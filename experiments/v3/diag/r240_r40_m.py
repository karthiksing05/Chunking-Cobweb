"""R40 M (report only): cnt share of the parser score on g2 committed trees, s13 n=1000, as R13b (r240_r13b.diag: r240_r13diag.run with
decompose = Trellis3._gain on cnt and ctx).  usage: r240_r40_m.py <cell> [seed=13] [n=1000] -> results/story_gen/r240/r40/m/diag_<cell>_g2_s<seed>_n<n>.{json,txt}
Learner = the R40 cell (cfg_w5, posterior storage, as the arms are evaluated)."""
import json
import os
import sys

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r240_r40_arms as A40  # noqa: E402
import r240_r32_arms as ARMS  # noqa: E402
import r240_r13diag as D  # noqa: E402
from r240_rep8 import CFG  # noqa: E402
from trellis2.trellis3_r233 import Trellis3R233  # noqa: E402

A40.install()
cell = sys.argv[1]
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 13
n = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
D.OUT = "experiments/v3/results/story_gen/r240/r40/m"
D.decompose = lambda L, tree, x: (L._gain(tree, x), 0.0, {})
D.make = lambda mode, g, s, nn, golds: ARMS.make_cls(cell, Trellis3R233, {"parse_min_bits": 0})(seed=s, **json.load(open(CFG)))
D.run(cell, "g2", seed, n)

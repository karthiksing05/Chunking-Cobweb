"""Round 240 R11b pre-test (registration: r240_concept_chunks.md "R11b (bootstrap: confidence-weighted roles)" + "R11b implementation"):
representation metrics of Trellis3R240C (src/trellis2/trellis3_r240c.py), no generators.
usage: r240_rep11b.py cell <set> <g1|g2> <seed> <n>  -> results/story_gen/r240/rep11b/<set>_<gr>_s<seed>_n<n>.json
       r240_rep11b.py agg                           -> results/story_gen/r240/rep11b/rep9.txt + rep9.json (r240_rep9.agg's file names)
Exactly r240_rep9.py's cell / agg with the learner class Trellis3R240 replaced by Trellis3R240C (the module attribute r240_rep9.cell
imports at call time); base = r240_rep8 base cells (cfg_w5)."""
import os
import sys

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trellis2.trellis3_r240 as M  # noqa: E402
from trellis2.trellis3_r240c import Trellis3R240C  # noqa: E402
import r240_rep9 as R9  # noqa: E402

M.Trellis3R240 = Trellis3R240C
R9.OUT = "experiments/v3/results/story_gen/r240/rep11b"
R9.DIAG = {}
R9.SETS = {"I": {"role_rounds": 0}, "J": {"role_rounds": 1}}   # registered: storage only (as R9 D) / one re-parse round (as R10 F)

if __name__ == "__main__":
    if sys.argv[1] == "cell":
        R9.cell(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    else:
        R9.agg()

"""Round 240 R10 pre-tests (registration: r240_concept_chunks.md "R10 registration"): representation metrics of the R10 learner
(src/trellis2/trellis3_r240b.py, Trellis3R240B: role = ancestors' outer windows), no generators.
usage: r240_rep10.py cell <set> <g1|g2> <seed> <n>   -> results/story_gen/r240/rep10/<set>_<gr>_s<seed>_n<n>.json
       r240_rep10.py agg                            -> results/story_gen/r240/rep10/rep10.txt + .json
Exactly r240_rep9.py's cell / agg (same metrics, same learner construction, same cfg_w5 baseline = r240_rep8 base cells) with the learner
class Trellis3R240 replaced by Trellis3R240B (the module attribute r240_rep9.cell imports at call time) and the settings below.
Stage 1 (gold-forced; DIAG so not in selection): S1 = role_rounds 0, force gold (the committed analysis is gold; roles from it).
Stage 2 (learner's own analyses): SETS, stated in the md before any Stage 2 run."""
import os
import sys

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trellis2.trellis3_r240 as M  # noqa: E402
from trellis2.trellis3_r240b import Trellis3R240B  # noqa: E402
import r240_rep9 as R9  # noqa: E402

M.Trellis3R240 = Trellis3R240B
R9.OUT = "experiments/v3/results/story_gen/r240/rep10"
R9.DIAG = {"S1": {"role_rounds": 0, "force": "gold"}}
R9.SETS = {   # Stage 2 dev settings (registered in the md before running)
    "E": {"role_rounds": 0},
    "F": {"role_rounds": 1},
    "H": {"role_rounds": 2},
}

if __name__ == "__main__":
    if sys.argv[1] == "cell":
        R9.cell(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    else:
        R9.agg()          # writes rep10/rep9.txt + rep9.json (r240_rep9.agg's file names)

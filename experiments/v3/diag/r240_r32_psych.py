"""R32 E4: psych_g02.py Exp 1 (48 simulated adults), arm "full", with the R32 cell's options injected into Trellis3Seg(**CFG, ...) by a wrapper subclass
(psych_g02.Trellis3Seg is replaced by it; psych_g02.py / psych_segment.py are not modified).  CFG keeps exact_alone "content", window 7 (the cell's options
override exact_alone for CUx / SN / SNp and add the type-name keys for NT).
usage: r240_r32_psych.py <cell> [outroot=experiments/v3/results/story_gen/r240/r32/psych] [i0 i1]  -> <outroot>/<cell>/e1_full_p<i>.json"""
import os
import sys

sys.path.insert(0, "src")
sys.path.insert(0, os.path.join("experiments", "v3"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import psych_g02 as P  # noqa: E402
import r240_r32_arms as ARMS  # noqa: E402

cell = sys.argv[1]
root = sys.argv[2] if len(sys.argv) > 2 else "experiments/v3/results/story_gen/r240/r32/psych"
i0, i1 = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, P.NPART[1])
P.design_checks()
P.Trellis3Seg = ARMS.make_cls(cell, P.Trellis3Seg)
out = os.path.join(root, cell)
for i in range(i0, i1):
    if os.path.exists(os.path.join(out, "e1_full_p%d.json" % i)):
        continue
    P.run_one(1, "full", i, out)

"""R24 Stage 0 (registry "R24 registration"): R20 on a GOLD-unit memory (diagnostic ceiling only; gold builds the memory, as M3 / R11a / R17).
usage: r240_r24s0.py <seed>   -> results/story_gen/r240/r24/stage0/r20_s0_g2_s<seed>_n1000.json
r240_hgen.main unchanged; only the learner factory (Trellis3R233(force="gold", force_gold=r234_grammar2.gold), the rest as hgen: cfg_w5, parse_min_bits 0)
and the output directory are swapped.  Conditions: h:content:16:0 and h:context:4:0 (R20's registered dev choices)."""
import os
import sys

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r234_grammar2 as G2  # noqa: E402
import r240_hgen as H  # noqa: E402
from trellis2.trellis3_r233 import Trellis3R233  # noqa: E402

H.OUT = "experiments/v3/results/story_gen/r240/r24/stage0"
H.Trellis3R233 = lambda **kw: Trellis3R233(force="gold", force_gold=G2.gold, **kw)
sys.argv = [sys.argv[0], "s0", "g2", sys.argv[1], "1000", "h:content:16:0,h:context:4:0"]
H.main()

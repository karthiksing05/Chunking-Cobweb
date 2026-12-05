"""R39 arms (registration: results/story_gen/r240_concept_chunks.md, "R39 REGISTRATION"). Extends r240_r32_arms.TREE at import (r32 file not edited).
  CUg   CU + band_bits=(1..12)                       read-outs A1, Am1 (test-time swap)
  CUga  CUg with alpha=-1 in learning and test       read-out Am1 (= learning alpha)
  CUpa  CU + naming="path", alpha=-1
  CUla  CU + naming="leaf", alpha=-1
  SNa   SN options (tree_objective snml, insert_only True, exact_alone False, prob alpha), alpha=-1
Cell names are '<arm>-N0' so r240_r32_arms.opts/check/make_cls work unchanged."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r240_r32_arms as ARMS  # noqa: E402

BB = tuple(range(1, 13))
ARMS.TREE["CUg"] = {"band_bits": BB}
ARMS.TREE["CUga"] = {"band_bits": BB, "alpha": -1.0}
ARMS.TREE["CUpa"] = {"naming": "path", "alpha": -1.0}
ARMS.TREE["CUla"] = {"naming": "leaf", "alpha": -1.0}
ARMS.TREE["SNa"] = {**ARMS.TREE["SN"], "alpha": -1.0}
CELLS = ["CUg-N0", "CUga-N0", "CUpa-N0", "CUla-N0", "SNa-N0"]
EXPECT = {  # naming, band_bits, alpha
    "CUg-N0": ("bands", BB, 1.0), "CUga-N0": ("bands", BB, -1.0), "CUpa-N0": ("path", (1, 2, 4, 6, 8, 12), -1.0),
    "CUla-N0": ("leaf", (1, 2, 4, 6, 8, 12), -1.0), "SNa-N0": ("bands", (1, 2, 4, 6, 8, 12), -1.0)}
LEARN_ALPHA = {c: EXPECT[c][2] for c in CELLS}
READ = {"CUg-N0": ["A1", "Am1"], "CUga-N0": ["Am1"], "CUpa-N0": ["Am1"], "CUla-N0": ["Am1"], "SNa-N0": ["Am1"]}
DEFAULT = {c: ("A1" if LEARN_ALPHA[c] == 1.0 else "Am1") for c in CELLS}


def make_cls(cell, base):
    Arm = ARMS.make_cls(cell, base)

    class Arm39(Arm):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            nm, bb, al = EXPECT[cell]
            assert self.naming == nm and self.cc_naming == nm, (cell, self.naming, self.cc_naming)
            assert tuple(self.band_bits) == tuple(bb) and self.alpha == al, (cell, self.band_bits, self.alpha)
            print("R39 cell", cell, "naming", self.naming, "cc_naming", self.cc_naming, "band_bits", self.band_bits, "alpha", self.alpha,
                  "prob", self.prob, "tree_objective", self.tree_objective, "exact_alone cnt/ctx", self.cnt.exact_alone, self.ctx.exact_alone,
                  "insert_only", self.tree_insert_only, flush=True)
    Arm39.__name__ = Arm.__name__
    return Arm39

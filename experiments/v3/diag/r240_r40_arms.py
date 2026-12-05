"""R40 arms (registration: results/story_gen/r240_concept_chunks.md, "R40 REGISTRATION").  New file; r32/r37/r39 files are not edited.
Cells (names '<arm>-N0' so r240_r32_arms.opts/check work unchanged):
  CU   = {} (reference, alpha 1.0)      CUa = {"alpha": -1.0} (as r240_r37_run.py OPTS["CUa"])
  CUga / CUpa / CUla = r240_r39_arms.ARMS.TREE entries (alpha -1.0), imported verbatim.
install() replaces r240_r32_arms.make_cls by a version that also asserts naming / band_bits / alpha (injection check, printed in every log);
the R32 harness scripts (e1, parse, gen) are then run unchanged through r240_r40_run.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r240_r32_arms as ARMS  # noqa: E402
import r240_r39_arms as A39  # noqa: E402

ARMS.TREE["CUa"] = {"alpha": -1.0}
CELLS = ["CU-N0", "CUa-N0", "CUga-N0", "CUpa-N0", "CUla-N0"]
ARMS_NEW = CELLS[1:]
DEFBB = (1, 2, 4, 6, 8, 12)
EXPECT = {"CU-N0": ("bands", DEFBB, 1.0), "CUa-N0": ("bands", DEFBB, -1.0),
          **{c: A39.EXPECT[c] for c in ("CUga-N0", "CUpa-N0", "CUla-N0")}}
_orig = ARMS.make_cls


def make_cls(cell, base, defaults=None):
    Arm = _orig(cell, base, defaults)

    class Arm40(Arm):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            nm, bb, al = EXPECT[cell]
            assert self.naming == nm and self.cc_naming == nm, (cell, self.naming, self.cc_naming)
            assert tuple(self.band_bits) == tuple(bb) and self.alpha == al, (cell, self.band_bits, self.alpha)
            print("R40 cell", cell, "naming", self.naming, "cc_naming", self.cc_naming, "band_bits", self.band_bits, "alpha", self.alpha,
                  "prob", self.prob, "tree_objective", self.tree_objective, "exact_alone cnt/ctx", self.cnt.exact_alone, self.ctx.exact_alone, flush=True)
    Arm40.__name__ = Arm.__name__
    return Arm40


def install():
    ARMS.make_cls = make_cls

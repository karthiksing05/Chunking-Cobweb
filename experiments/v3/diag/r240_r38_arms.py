"""R38 arms (registration: results/story_gen/r240_concept_chunks.md, "R38 REGISTRATION"). Extends r240_r32_arms.TREE at import (r32 file not edited).
  CUpath  CU (nothing overridden) + naming="path"   (every inner path node; cc_naming follows naming in the constructor)
  CUleaf  CU + naming="leaf"                         (the depth concepts nearest the leaf)
  SNF     SN-N0 options (tree_objective snml, exact_alone False, prob alpha) with tree_insert_only=False
Cell names are '<tree>-N0' so r240_r32_arms.opts/check/make_cls work unchanged."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r240_r32_arms as ARMS  # noqa: E402

ARMS.TREE["CUpath"] = {"naming": "path"}
ARMS.TREE["CUleaf"] = {"naming": "leaf"}
ARMS.TREE["SNF"] = {**ARMS.TREE["SN"], "tree_insert_only": False}
CELLS = ["CUpath-N0", "CUleaf-N0", "SNF-N0"]
EXPECT_NAMING = {"CUpath-N0": "path", "CUleaf-N0": "leaf", "SNF-N0": "bands"}


def make_cls(cell, base):
    Arm = ARMS.make_cls(cell, base)

    class Arm38(Arm):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            assert self.naming == EXPECT_NAMING[cell] and self.cc_naming == EXPECT_NAMING[cell], (cell, self.naming, self.cc_naming)
            if cell == "SNF-N0":
                assert self.tree_insert_only is False
            print("R38 cell", cell, "naming", self.naming, "cc_naming", self.cc_naming, "tree_objective", self.tree_objective,
                  "insert_only", self.tree_insert_only, "prob", self.prob, "alpha", self.alpha, "psych CFG naming key was",
                  repr(__import__("psych_segment").CFG.get("naming")), "(overridden by wrapper)", flush=True)
    Arm38.__name__ = Arm.__name__
    return Arm38

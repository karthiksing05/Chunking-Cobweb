"""R34 arms (registration: results/story_gen/r240_concept_chunks.md, "R34 REGISTRATION").  Adds three cells to r240_r32_arms.TREE at import
(r240_r32_arms.py is not edited; the dict is extended in the imported module so r240_r32_arms.opts / make_cls / check see them):
  SNpF  SNp with tree_insert_only=False (learning and test prob snml)
  SNt   SN learner (learning prob alpha) scored with prob="snml" at test only
  SNpA  SNp learner (learning prob snml) scored with prob="alpha" at test only
TESTPROB[cell] = test-time prob switch (None = none).  Switch = set L.prob and L._log_prob (the only place prob is read is
Trellis3._log_prob, instance attribute assigned in __init__; per-parse caches _wc/_rel/_nb are reset at each parse; e.memo holds sorting paths
and the 'regen'/'deriv' entries (unused by the default factor); the compiled trees do not read prob), so the switch is complete.
Note: span_w (S) is the stored posterior weight from learning, so for SNt/SNpA span_w reflects the LEARNING prob."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r240_r32_arms as ARMS  # noqa: E402

ARMS.TREE["SNpF"] = {**ARMS.TREE["SNp"], "tree_insert_only": False}
ARMS.TREE["SNt"] = dict(ARMS.TREE["SN"])
ARMS.TREE["SNpA"] = dict(ARMS.TREE["SNp"])
TESTPROB = {"SNt-N0": "snml", "SNpA-N0": "alpha"}
NEW = ["SNpF-N0", "SNt-N0", "SNpA-N0"]
CELLS = ["CU-N0", "SN-N0", "SNp-N0"] + NEW


def switch_prob(L, cell):
    tp = TESTPROB.get(cell)
    if tp is None:
        return None
    from trellis2.trellis3 import log_prob
    assert L.prob != tp
    L.prob = tp
    L._log_prob = L._log_prob_snml if tp == "snml" else log_prob
    return tp

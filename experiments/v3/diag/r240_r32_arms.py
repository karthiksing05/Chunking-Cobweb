"""R32 arms (registration: results/story_gen/r240_concept_chunks.md, "USER exchange + R32 registration (2026-12-04 ...)").
Eight cells = tree arm {CU, CUx, SN, SNp} x naming {N0, NT}.  Every option set below is written BEFORE any R32 run and is not changed after.

Tree arms (both hierarchies; cfg_w5 / the psych CFG is the base, these keys override it):
  CU   today's recipe, nothing overridden (objective cu, exact_alone as configured: "content", prob alpha)
  CUx  exact_alone=False (control: SNML cannot use exact_alone)
  SN   tree_objective="snml", tree_insert_only=True (the lab's default), exact_alone=False, prob="alpha"
  SNp  SN with prob="snml"
Naming factor:
  N0   today's per-occurrence band names (nothing added)
  NT   per-type names: the `type_names` option and the settings it was last used with before the 2026-11-06 simplified recipe.
       Source: logs/v3_r103_submit.sh, base string B (round 103, arm "wc": B + X0 = word_cc false, exact_alone "content"; the round-103 arm
       "wc-tn" is the SAME string with only type_names turned off, so the type-name settings are exactly these keys):
         "type_names":"sample","type_key":"concept","name_level":"parent","type_k":32,"name_mix_k":4
       (round 214 phase 0/1 used type_names="sample" with the class defaults type_k 8 / type_top 40 and no type_key / name_level / name_mix_k;
       round 103 is the last full-recipe use before the 2026-11-06 change, and is the one taken.  r214p01/cfg_tn.json = window 7 + type_names
       "sample" only; not used.)
       NOT included: "word_content":"track" (a content-tree facet of words, not a naming option; absent from today's recipe cfg_w5 and from
       the psych CFG, and registered "everything else = today's recipe").
"""
TREE = {
    "CU": {},
    "CUx": {"exact_alone": False},
    "SN": {"tree_objective": "snml", "tree_insert_only": True, "exact_alone": False, "prob": "alpha"},
    "SNp": {"tree_objective": "snml", "tree_insert_only": True, "exact_alone": False, "prob": "snml"},
}
NAMING = {
    "N0": {},
    "NT": {"type_names": "sample", "type_key": "concept", "name_level": "parent", "type_k": 32, "name_mix_k": 4},
}
CELLS = [t + "-" + n for t in TREE for n in NAMING]        # CU-N0 is the reference cell


def opts(cell):
    t, n = cell.split("-")
    return {**TREE[t], **NAMING[n]}


def check(L, cell):
    """Assert the learner carries the cell's options (injection check; printed into every log)."""
    o = opts(cell)
    for k in ("tree_objective", "tree_insert_only", "prob", "type_names", "type_key", "type_k", "name_level", "name_mix_k"):
        if k in o:
            assert getattr(L, k) == o[k], (cell, k, getattr(L, k), o[k])
    ea = o.get("exact_alone", "content")
    assert (bool(L.cnt.exact_alone), bool(L.ctx.exact_alone)) == (ea == "content", False), (cell, ea)
    print("R32 cell", cell, "options", o, "objective", L.tree_objective, "exact_alone cnt/ctx", L.cnt.exact_alone, L.ctx.exact_alone, flush=True)


def make_cls(cell, base, defaults=None):
    """Wrapper subclass of `base`: the cell's options override the constructor kwargs (cfg), `defaults` fill in what cfg lacks."""
    class Arm(base):
        def __init__(self, *a, **k):
            super().__init__(*a, **{**(defaults or {}), **k, **opts(cell)})
            check(self, cell)
    Arm.__name__ = "R32_" + cell.replace("-", "_")
    return Arm

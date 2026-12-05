"""R37 driver (registration: results/story_gen/r240_concept_chunks.md "R37 REGISTRATION" + "R37 AMENDMENTS" A1-A7).
usage: r240_r37_run.py <config> <study> <spec...>
  configs: CU CUa SNa SNp CUxa      studies/specs:  gg99 <exp> | s01 <group> <arm> | rna13b <exp> | g02 <exp> | tn07 <cond> <start> <end>
Before ANY runner is imported (A3): psych_segment.CFG is updated in place with the config's options and psych_segment.Trellis3Seg is replaced
by a wrapper subclass whose options override the constructor kwargs; the wrapper asserts and prints the options.
Outputs -> results/story_gen/r240/r37/<config>/<study>/ ; existing participant files are skipped (requeue-safe)."""
import os
import sys

sys.path.insert(0, "src")
sys.path.insert(0, os.path.join("experiments", "v3"))
import psych_segment as PS  # noqa: E402

OPTS = {
    "CU": {},
    "CUa": {"alpha": -1},
    "SNa": {"tree_objective": "snml", "tree_insert_only": True, "exact_alone": False, "prob": "alpha", "alpha": -1},
    "SNp": {"tree_objective": "snml", "tree_insert_only": True, "exact_alone": False, "prob": "snml"},
    "CUxa": {"exact_alone": False, "alpha": -1},
}
EXPECT = {  # tree_objective, insert_only, prob, alpha, cnt.exact_alone, ctx.exact_alone
    "CU": ("cu", False, "alpha", 1.0, True, False),
    "CUa": ("cu", False, "alpha", -1, True, False),
    "SNa": ("snml", True, "alpha", -1, False, False),
    "SNp": ("snml", True, "snml", 1.0, False, False),
    "CUxa": ("cu", False, "alpha", -1, False, False),
}
cfgname, study, spec = sys.argv[1], sys.argv[2], sys.argv[3:]
assert cfgname in OPTS and os.environ.get("TRELLIS_CWP_BUILD", "").endswith("build-trellis-snml")
_Base = PS.Trellis3Seg
PS.CFG.update(OPTS[cfgname])


class R37Seg(_Base):
    def __init__(self, *a, **k):
        super().__init__(*a, **{**k, **OPTS[cfgname]})
        got = (self.tree_objective, self.tree_insert_only, self.prob, self.alpha, bool(self.cnt.exact_alone), bool(self.ctx.exact_alone))
        assert got == EXPECT[cfgname], (cfgname, got, EXPECT[cfgname])
        if not getattr(R37Seg, "_printed", False):
            R37Seg._printed = True
            print("R37 config", cfgname, "options", OPTS[cfgname], "tree_objective/insert_only/prob/alpha/cnt.exact_alone/ctx.exact_alone", got, flush=True)


PS.Trellis3Seg = R37Seg
assert PS.CFG.get("window") == 7
OUT = os.path.join("experiments", "v3", "results", "story_gen", "r240", "r37", cfgname, study)
os.makedirs(OUT, exist_ok=True)


def todo(fn):
    if os.path.exists(os.path.join(OUT, fn)):
        print("skip", fn, flush=True)
        return False
    return True


if study == "gg99":
    import psych_gg99 as P
    exp = int(spec[0])
    P.design_checks()
    for i in range(P.N_HUMAN):
        if todo(f"e{exp}_full_p{i}.json"):
            P.run_one(exp, "full", i, OUT)
elif study == "s01":
    import psych_s01 as P
    group, arm = spec[0], spec[1]
    P.design_checks()
    for i in range(P.N_HUMAN[(group, arm)]):
        if todo(f"{group}_{arm}_p{i}.json"):
            P.run_one(group, arm, i, OUT)
elif study == "rna13b":
    import psych_rna13b as P
    exp = int(spec[0])
    P.design_checks()
    for i in range(P.N_HUMAN[exp]):
        if todo(f"e{exp}_full_p{i}.json"):
            P.run_one(exp, "full", i, OUT)
elif study == "g02":
    import psych_g02 as P
    exp = int(spec[0])
    P.design_checks()
    for i in range(P.NPART[exp]):
        if todo(f"e{exp}_full_p{i}.json"):
            P.run_one(exp, "full", i, OUT)
elif study == "tn07":
    import psych_tn07 as P
    cond, s, e = spec[0], int(spec[1]), int(spec[2])
    assert e <= P.COND[cond][2]
    for i in range(s, e):
        if todo(f"{cond}_full_p{i}.json"):
            P.run_one(cond, "full", i, OUT)
else:
    raise SystemExit("unknown study")

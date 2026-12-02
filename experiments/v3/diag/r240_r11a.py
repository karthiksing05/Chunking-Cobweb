"""Round 240 R11a (registration: r240_concept_chunks.md "R11a"): ORACLE pipeline ceiling. The UNCHANGED generators (r240_cgen7 = R4,
r240_cgen8 = R5, r240_story_len = word generator) with the learner they construct (Trellis3R233, cfg_w5) replaced by a learner trained on
GOLD-FORCED analyses (r240_rep10 Stage 1 = S1: role_rounds 0, force "gold", force_gold = the grammar's gold-span function):
  arm S1 : Trellis3R240B (roles = ancestors' outer windows, read from the committed = gold analysis), cfg_w5 + parse_min_bits 0
  arm G0 : Trellis3R233 (cfg_w5, no roles) forced to the same gold trees
usage: r240_r11a.py <S1|G0> <r4|r5|wg> <g1|g2> <seed> <n>   -> results/story_gen/r240/r11a/{r4,r5}_r11a<arm>_<gr>_s<seed>_n<n>.json | wg/<arm>/<gr>_s<seed>_n<n>/
       r240_r11a.py verify <S1|G0> <g1|g2> <seed>            -> prints learner class and committed tree vs gold for a few sentences
Swap mechanism: the generators call `Trellis3R233(seed=seed, parse_min_bits=0, **cfg)` through a module global (cgen7 / cgen8), replaced here by
a factory; the word generator reads `from trellis2.trellis3_r233 import Trellis3R233` inside r240_story_len.py's R233_KW block, so the driver
replaces that module attribute (before runpy-ing r240_story_len.py unedited); _R233 there subclasses the replacement."""
import json
import os
import runpy
import sys

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trellis2.trellis3_r233 as M233  # noqa: E402
from trellis2.trellis3_r233 import Trellis3R233 as ORIG  # noqa: E402
from trellis2.trellis3_r240b import Trellis3R240B  # noqa: E402

OUT = "experiments/v3/results/story_gen/r240/r11a"


def gold_of(gr):
    if gr == "g2":
        import r234_grammar2 as G2
        return G2.gold
    import r233_goldparse as GP
    return GP.gold


def make_cls(arm, gr):
    base = Trellis3R240B if arm == "S1" else ORIG
    gold = gold_of(gr)

    class Forced(base):
        def __init__(self, *a, **k):
            k.setdefault("force", "gold")
            k.setdefault("force_gold", gold)
            if arm == "S1":
                k.setdefault("role_rounds", 0)
            super().__init__(*a, **k)
    Forced.__name__ = "Forced_" + base.__name__
    return Forced


def verify(arm, gr, seed):
    import r240_cgen3 as R3
    import r240_rep8 as R8
    cfg = json.load(open(R8.CFG))
    if gr == "g2":
        import r234_grammar2 as G
        train = [s for s, _ in G.load_corpus_full(seed, 125)["train"]][:125]
    else:
        import r230_grammar as G
        train = [s for s, _ in G.load_corpus(seed, 125)["train"]][:125]
    gold = gold_of(gr)
    L = make_cls(arm, gr)(seed=seed, parse_min_bits=0, **cfg)
    print("learner class:", type(L).__mro__[:3], "force:", L.force, "role_rounds:", getattr(L, "role_rounds", None), flush=True)
    ok = 0
    for i, s in enumerate(train[:30]):
        a0 = len(L.records)
        L.learn(s, follows=False)
        comm = {tuple(e.span) for e in L.records[a0:len(L.records)] if R3.committed(e) is not None and e.token is None and e.leaf is not None}
        forced = {tuple(x) for x in L.r233_forced_last} if L.r233_forced_last else None
        g = {tuple(x) for x in gold(list(s))}
        sub = g <= comm
        ok += sub
        if i < 3:
            print(" ".join(s), "\n  gold spans:", sorted(g), "\n  committed composites:", sorted(comm), "\n  gold subset of committed:", sub, flush=True)
    print("sentences with every gold span committed: %d / 30" % ok)


def main():
    arm, gen, gr, seed, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
    cls = make_cls(arm, gr)
    tag = "r11a" + arm
    if gen in ("r4", "r5"):
        import importlib
        mod = importlib.import_module("r240_cgen7" if gen == "r4" else "r240_cgen8")   # import only the one generator (cgen8 patches shared R2b.frame on import)
        os.makedirs(OUT, exist_ok=True)
        conds = "full:2" if gen == "r4" else "full:2:2,stored:2:2,leaf"
        mod.Trellis3R233 = lambda *a, **k: cls(*a, **k)
        mod.OUT = OUT
        mod.R2.OUT = OUT
        sys.argv = [mod.__file__, tag, gr, str(seed), n, conds]
        mod.main()
    else:
        D = "%s/wg/%s/%s_s%d_n%s" % (OUT, arm, gr, seed, n)
        os.makedirs(D, exist_ok=True)
        A = '{"causal": 1, "units": "words", "new": true, "temp": 1.0, "edge": "exact", "wreach": 5, "wemit": "leaf", "pair": "gate"}'
        open(D + "/arms.json", "w").write("[%s]\n" % A)
        for v in ("STORY_DIAG STORY_PAIRS STORY_LICENCE FILL_GAMMA FILL_BACKOFF STORY_BOUND STORY_BASE STORY_R204_REPLAY R214_LEVELS "
                  "R214_WORDMAP R214_WORDTREE R233_FORCE").split():
            os.environ.pop(v, None)
        os.environ["R233_KW"] = '{"parse_min_bits": 0}'
        os.environ["STORY_DUMP"] = D
        if gr == "g2":
            os.environ["R233_GRAMMAR"], os.environ["R240_MAXLEN"] = "g2", "14"
        else:
            os.environ["R240_MAXLEN"] = "8"
        M233.Trellis3R233 = cls          # r240_story_len's _R233 subclasses this
        cfg = open("experiments/v3/results/story_gen/r214p01/cfg_w5.json").read().strip()
        sys.argv = ["experiments/v3/diag/r240_story_len.py", cfg, str(seed), n, "story", "[%s]" % A, "story"]
        runpy.run_path("experiments/v3/diag/r240_story_len.py", run_name="__main__")


if __name__ == "__main__":
    if sys.argv[1] == "verify":
        verify(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    else:
        main()

"""Round 240 R13 pre-test (registration: r240_concept_chunks.md "R13 registration"): parse health of the R13 learner
(src/trellis2/trellis3_r240d.py, Trellis3R240D: a concept's prediction backs off to its parent's), no generators.
usage: r240_r13.py cell <set> <g1|g2> <seed> <n>   -> results/story_gen/r240/r13/<set>_<gr>_s<seed>_n<n>.json
       r240_r13.py agg                            -> results/story_gen/r240/r13/r13_pretest.txt + .json
Exactly r240_rep9.py's cell (same metrics: committed-tree gold recall / precision / top split, R-a / R-b at k_c = 2/8/32 over committed
word records of the base context tree, prefix share; learner Trellis3R240D(seed, parse_min_bits=0, **cfg_w5, **SETS[set]); one pass
learn(follows=False)) with the learner class swapped (the module attribute r240_rep9.cell imports at call time).
Base = r240_rep8 base cells (Trellis3R233, cfg_w5, same code path).  Gold trees score only."""
import json
import os
import statistics
import sys

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trellis2.trellis3_r240 as M  # noqa: E402
from trellis2.trellis3_r240d import Trellis3R240D  # noqa: E402
import r240_rep9 as R9  # noqa: E402
from r240_rep8 import CFG, DEV, GRS, NS  # noqa: E402

OUT = "experiments/v3/results/story_gen/r240/r13"
BASE = "experiments/v3/results/story_gen/r240/rep8"
SETS = {   # registered in the md before any run
    "A": {"backoff_beta": 1.0, "backoff_on": "all"},
    "B": {"backoff_beta": 4.0, "backoff_on": "all"},
    "C": {"backoff_beta": 1.0, "backoff_on": "concepts"},
}
M.Trellis3R240 = Trellis3R240D
R9.OUT = OUT
R9.SETS = SETS
R9.DIAG = {}


def make_learner(mode, seed):
    """For r240_r13diag.py: the R13 learner of setting <mode>."""
    return Trellis3R240D(seed=seed, parse_min_bits=0, **json.load(open(CFG)), **SETS[mode])


def agg():
    R, missing = {}, []
    for st in ["base"] + list(SETS):
        for gr in GRS:
            for n in NS:
                for s in DEV:
                    p = ("%s/base_%s_s%d_n%d.json" % (BASE, gr, s, n)) if st == "base" else ("%s/%s_%s_s%d_n%d.json" % (OUT, st, gr, s, n))
                    if os.path.exists(p):
                        R[(st, gr, n, s)] = json.load(open(p))
                    elif st != "base":
                        missing.append(p)
    L = ["R13 pre-test (dev seeds 13/17/19). base = cfg_w5 (r240_rep8 base cells). missing cells: %d" % len(missing), "",
         "| set | cell | recall (13/17/19) | mean recall | precision | top split | prefix share | R-a k8 | R-b k8 |", "|" + "---|" * 9]
    S = {}
    for st in ["base"] + list(SETS):
        for gr in GRS:
            for n in NS:
                xs = {s: R[(st, gr, n, s)] for s in DEV if (st, gr, n, s) in R}
                if not xs:
                    continue
                m = lambda f: statistics.mean(f(x) for x in xs.values())
                c = {"recall": {s: x["Rc"]["gold_recall"] for s, x in xs.items()}, "mrecall": m(lambda x: x["Rc"]["gold_recall"]),
                     "precision": m(lambda x: x["Rc"]["precision"]), "top": m(lambda x: x["Rc"]["top_split"]),
                     "prefix": m(lambda x: x["Rc"].get("prefix_share", float("nan"))), "Ra8": m(lambda x: x["Ra"]["8"]["confound"]),
                     "Rb8": m(lambda x: x["Rb"]["8"]["purity"])}
                S[(st, gr, n)] = c
                L.append("| %s | %s n=%d | %s | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f |" % (
                    st, gr, n, " / ".join("%.3f" % c["recall"][s] for s in DEV if s in c["recall"]), c["mrecall"], c["precision"], c["top"],
                    c["prefix"], c["Ra8"], c["Rb8"]))
    L += ["", "Health: g1 gold recall drop vs base <= .03 in every cell (each dev seed, n = 125 and 1000).",
          "Selection among healthy settings: highest g2 mean recall (n = 125 and 1000); success = g2 mean recall AND top split both above base."]
    ok = {}
    for st in SETS:
        if not all((st, gr, n) in S for gr in GRS for n in NS):
            L.append("  %s incomplete" % st)
            continue
        drops = [S[("base", "g1", n)]["recall"][s] - S[(st, "g1", n)]["recall"][s] for n in NS for s in DEV]
        healthy = max(drops) <= 0.03
        g2r = statistics.mean(S[(st, "g2", n)]["mrecall"] for n in NS)
        g2t = statistics.mean(S[(st, "g2", n)]["top"] for n in NS)
        ok[st] = (healthy, g2r, g2t)
        L.append("  %s max g1 recall drop %.3f (%s) | g2 mean recall %.3f top split %.3f" % (st, max(drops), "healthy" if healthy else "NOT healthy", g2r, g2t))
    br = statistics.mean(S[("base", "g2", n)]["mrecall"] for n in NS)
    bt = statistics.mean(S[("base", "g2", n)]["top"] for n in NS)
    el = [st for st in ok if ok[st][0]]
    ch = max(el, key=lambda st: ok[st][1]) if el else None
    if ch:
        L.append("chosen: %s (g2 mean recall %.3f vs base %.3f; top split %.3f vs base %.3f) -> %s" % (
            ch, ok[ch][1], br, ok[ch][2], bt, "SUCCESS" if ok[ch][1] > br and ok[ch][2] > bt else "FAIL"))
    else:
        L.append("no healthy setting -> FAIL (base g2 mean recall %.3f, top split %.3f)" % (br, bt))
    os.makedirs(OUT, exist_ok=True)
    json.dump({"summary": {"|".join(map(str, k)): v for k, v in S.items()}, "chosen": ch, "missing": missing},
              open(OUT + "/r13_pretest.json", "w"), indent=1)
    open(OUT + "/r13_pretest.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1] == "cell":
        R9.cell(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    else:
        agg()

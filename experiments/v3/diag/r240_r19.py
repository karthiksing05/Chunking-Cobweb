"""Round 240 R19 (registration: r240_concept_chunks.md "R18 spot-check + R19 registration", "R19 implementation + third setting"):
R18 setting B (Trellis3R240G beta 8, split-uniform) + bounded per-experience revision of stored unit mass (Trellis3R240H).
usage: r240_r19.py cell <K|W> <R2|R8|RR8|smoke> <g1|g2> <seed> <n> -> results/story_gen/r240/r19/<stream>_<set>_<gr>_s<seed>_n<n>.json
       r240_r19.py agg <K|W>                                    -> r19/r19_<stream>.txt + .json
Reuses r240_r18.py: its cell (with the learner class swapped through a module attribute) and its aggregator (OUT / SETS pointed at r19),
plus R19 extras (R18 B reference row, cost per experience, per-seed spread)."""
import json
import os
import statistics
import sys

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r240_r18 as R18  # noqa: E402
from r240_rep8 import DEV, GRS, NS  # noqa: E402

OUT = "experiments/v3/results/story_gen/r240/r19"
B = dict(r18_beta=8.0, r18_prior="split")
SETTINGS = {"R2": dict(B, r19_r=2, r19_select="uniform"), "R8": dict(B, r19_r=8, r19_select="uniform"),
            "RR8": dict(B, r19_r=8, r19_select="oldest"), "smoke": dict(B, r19_r=2, r19_select="uniform")}
SETS = ("R2", "R8", "RR8")


def _patch():
    import trellis2.trellis3_r240g as G
    from trellis2.trellis3_r240h import Trellis3R240H
    G.Trellis3R240G = Trellis3R240H        # R18.cell imports the class from this module at call time
    R18.OUT = OUT
    R18.SETTINGS = SETTINGS
    R18.SETS = SETS
    return Trellis3R240H


def cell(stream, st, gr, seed, n):
    H = _patch()
    stats = {}
    orig_learn = H.learn

    def learn(self, *a, **k):              # keep a handle on the learner to read its revision stats
        stats["L"] = self
        return orig_learn(self, *a, **k)
    H.learn = learn
    R18.cell(stream, st, gr, seed, n)
    L = stats["L"]
    p = "%s/%s_%s_%s_s%d_n%d.json" % (OUT, stream, st, gr, seed, n)
    res = json.load(open(p))
    res["r19"] = dict(L.r19_stats, experiences=L.stats["experiences"], stored_experiences=len(L._r19_exps))
    json.dump(res, open(p, "w"), indent=1)
    print(json.dumps(res["r19"]), flush=True)


def agg(stream):
    _patch()
    R18.agg(stream)
    txt, js = "%s/r18_%s.txt" % (OUT, stream), "%s/r18_%s.json" % (OUT, stream)
    L = [open(txt, encoding="utf-8").read().replace("R18 K-stream pre-test", "R19 K-stream pre-test").replace("R18 word-stream pre-test", "R19 word-stream pre-test")
         .replace("A-C = R18 term share", "R2/R8/RR8 = R18-factor term share")]
    os.remove(txt)
    os.replace(js, "%s/r19_%s.json" % (OUT, stream))
    mean = lambda v: statistics.mean(v) if v else float("nan")
    L += ["### R18 B reference (same factor, no revision; held-out, seed mean; recall per seed)"]
    for gr in GRS:
        for n in NS:
            xs = {s: "experiments/v3/results/story_gen/r240/r18/%s_B_%s_s%d_n%d.json" % (stream, gr, s, n) for s in DEV}
            xs = {s: json.load(open(p)) for s, p in xs.items() if os.path.exists(p)}
            if xs:
                rc = [xs[s]["held"]["all"]["gold_recall"] for s in DEV if s in xs]
                L.append("  R18-B %s n=%d recall %s mean %.3f top split %.3f" % (gr, n, " / ".join("%.3f" % v for v in rc), mean(rc),
                                                                              mean([x["held"]["all"]["top_split"] for x in xs.values()])))
    L += ["", "### cost per experience and per-seed spread (held-out g2/g1 recall max - min over seeds)"]
    sets = [s for s in SETS if any(os.path.exists("%s/%s_%s_%s_s%d_n%d.json" % (OUT, stream, s, g, d, n)) for g in GRS for d in DEV for n in NS)]
    for st in sets:
        for gr in GRS:
            for n in NS:
                xs = [json.load(open(p)) for p in ("%s/%s_%s_%s_s%d_n%d.json" % (OUT, stream, st, gr, s, n) for s in DEV) if os.path.exists(p)]
                if not xs:
                    continue
                rc = [x["held"]["all"]["gold_recall"] for x in xs]
                L.append("  %s %s n=%d: learn s/experience %.3f (of which revision %.3f); re-parses/experience %.2f; records rewritten/experience %.1f; "
                         "|unit change| (both trees)/experience %.2f; recall spread %.3f (%s)" % (
                             st, gr, n, mean([x["learn_s"] / x["n"] for x in xs]), mean([x["r19"]["revise_s"] / x["n"] for x in xs]),
                             mean([x["r19"]["revisions"] / x["n"] for x in xs]), mean([x["r19"]["records_rewritten"] / x["n"] for x in xs]),
                             mean([x["r19"]["abs_unit_change"] / x["n"] for x in xs]), max(rc) - min(rc), " / ".join("%.3f" % v for v in rc)))
    for gr in GRS:
        for n in NS:
            p = ["%s_%s_s%d_n%d.json" % ("K" if stream == "K" else "W", "B", s, n) for s in DEV]
            xs = [json.load(open("experiments/v3/results/story_gen/r240/r18/%s_B_%s_s%d_n%d.json" % (stream, gr, s, n))) for s in DEV
                  if os.path.exists("experiments/v3/results/story_gen/r240/r18/%s_B_%s_s%d_n%d.json" % (stream, gr, s, n))]
            if xs:
                L.append("  R18-B %s n=%d: learn s/experience %.3f" % (gr, n, mean([x["learn_s"] / x["n"] for x in xs])))
    out = "\n".join(L) + "\n"
    open("%s/r19_%s.txt" % (OUT, stream), "w", encoding="utf-8").write(out)
    print(out)


if __name__ == "__main__":
    if sys.argv[1] == "cell":
        cell(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6]))
    else:
        agg(sys.argv[2])

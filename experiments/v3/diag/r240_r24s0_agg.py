"""R24 Stage 0 aggregator -> results/story_gen/r240/r24/stage0.txt + stage0.json.  Count = R20's amended H1 count (r240_hgen_agg2.stats_from ns_synsem):
distinct new generated sentences (not in training) with a POS structure absent from the 1,000 training sentences and judge label syn or sem (not "non").
Reference = the same count on the current learner's dev dumps (r20_dev_g2_s*_n1000_<naming>.json), settings content B=16 lc=0, context B=4 lc=0.
Rule (registered): if the better naming's ceiling (seed mean) < that naming's reference + 3.0, units are not R20's bottleneck and Stage G is not run."""
import glob
import json
import os
import sys

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r234_grammar2 as G2  # noqa: E402

R = "experiments/v3/results/story_gen/r240"
DEV = (13, 17, 19)
CD = {"content": "h:content:16:0", "context": "h:context:4:0"}


def struct(t):
    return tuple(G2.TAG[w] for w in t)


def count(path, cd, seed):
    d = json.load(open(path))
    tr = {struct(x) for x, _ in G2.load_corpus_full(seed, 1000)["train"][:1000]}
    sl = d["conds"][cd]["sentences"]
    new = [lb for s, lb in sl if struct(s.split()) not in tr]
    return {"distinct_new": len(sl), "syn_consistent": sum(1 for _, lb in sl if lb != "non"), "ns_synsem": sum(1 for x in new if x != "non"),
            "ns_sem": new.count("sem"), "ns_non": new.count("non")}


out, L = {"ceiling": {}, "reference": {}}, ["R24 Stage 0: R20 on a gold-unit memory (Trellis3R233 force=gold), g2 n=1000, dev seeds 13/17/19; count = new-structure syntactically consistent (syn or sem) distinct sentences"]
for nm, cd in CD.items():
    out["ceiling"][nm] = {s: count("%s/r24/stage0/r20_s0_g2_s%d_n1000.json" % (R, s), cd, s) for s in DEV}
    out["reference"][nm] = {s: count("%s/r20/r20_dev_g2_s%d_n1000_%s.json" % (R, s, nm), cd, s) for s in DEV}
mean = lambda d, k: sum(v[k] for v in d.values()) / len(d)
res = {}
for nm in CD:
    c, r = mean(out["ceiling"][nm], "ns_synsem"), mean(out["reference"][nm], "ns_synsem")
    res[nm] = (c, r)
    L.append("%-8s ceiling (gold memory): per seed %s | mean %.2f   reference (current learner): per seed %s | mean %.2f   (distinct new %.0f / %.0f; syn-consistent %.1f / %.1f; new-structure non %.1f / %.1f)" % (
        nm, [out["ceiling"][nm][s]["ns_synsem"] for s in DEV], c, [out["reference"][nm][s]["ns_synsem"] for s in DEV], r,
        mean(out["ceiling"][nm], "distinct_new"), mean(out["reference"][nm], "distinct_new"), mean(out["ceiling"][nm], "syn_consistent"),
        mean(out["reference"][nm], "syn_consistent"), mean(out["ceiling"][nm], "ns_non"), mean(out["reference"][nm], "ns_non")))
best = max(CD, key=lambda nm: res[nm][0])
c, r = res[best]
stop = c < r + 3.0
L.append("better naming: %s; ceiling %.2f vs reference %.2f + 3.0 = %.2f -> %s" % (best, c, r, r + 3.0,
         "BELOW: units are not R20's bottleneck; Stage G is NOT run even if D passes" if stop else "AT/ABOVE: Stage 0 does not stop Stage G"))
out["better"], out["rule_stop"] = best, stop
json.dump(out, open(R + "/r24/stage0.json", "w"), indent=1)
open(R + "/r24/stage0.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))

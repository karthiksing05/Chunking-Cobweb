"""R25b aggregator -> results/story_gen/r240/r25b/summary.txt/.json.  Count = amended H1 count (as r240_r24s0_agg.count).
Rule (registered): gold+POS-pure count >= 3.0 + 0.33 on the better naming -> fixing word concepts is worth a learner line; else R20's generation procedure blocks.
Same comparison for cur+POS-pure vs R20 dev (content 1.0 / context 0.0)."""
import json
import os
import sys
from collections import Counter

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r234_grammar2 as G2  # noqa: E402

R = "experiments/v3/results/story_gen/r240"
DEV = (13, 17, 19)
CD = {"content": "h:content:16:0", "context": "h:context:4:0"}
struct = lambda t: tuple(G2.TAG[w] for w in t)


def stats(c0, seed):
    tr = {struct(x) for x, _ in G2.load_corpus_full(seed, 1000)["train"][:1000]}
    sl = c0["sentences"]
    new = [lb for s, lb in sl if struct(s.split()) not in tr]
    return {"ns_synsem": sum(1 for x in new if x != "non"), "syn_share": c0["syn_share"], "distinct_new": c0["distinct_new"],
            "syn_consistent": c0["syn_consistent"], "non_detail": c0["non_detail"], "sentences": sorted(s for s, _ in sl), "labels": dict(sl)}


out, L = {}, ["R25b: R20 + POS-pure word-slot oracle, g2 n=1000, dev seeds 13/17/19. count = amended H1 (new-structure syn-consistent distinct sentences)"]
for arm in ("gold", "cur"):
    out[arm] = {}
    for nm, cd in CD.items():
        out[arm][nm] = {s: stats(json.load(open("%s/r25b/r20_%so1_g2_s%d_n1000.json" % (R, arm, s)))["conds"][cd], s) for s in DEV}
        v = out[arm][nm]
        cnt = [v[s]["ns_synsem"] for s in DEV]
        nd = Counter()
        for s in DEV:
            nd.update(v[s]["non_detail"])
        L.append("%-4s+oracle %-8s count per seed %s mean %.2f | syn share %s mean %.3f | distinct new %s | judge-detail (summed) %s" % (
            arm, nm, cnt, sum(cnt) / 3, [round(v[s]["syn_share"], 3) for s in DEV], sum(v[s]["syn_share"] for s in DEV) / 3,
            [v[s]["distinct_new"] for s in DEV], dict(nd.most_common())))
        L.append("    oracle stats per seed: " + " | ".join(open("%s/r25b/r20_%so1_g2_s%d_n1000_oracle.json" % (R, arm, s)).read() for s in DEV))
# reproduction (oracle off, gold, seed 13, vs Stage 0)
rp = "%s/r25b/r20_goldo0_g2_s13_n1000.json" % R
rep = {}
if os.path.exists(rp):
    a, b = json.load(open(rp)), json.load(open(R + "/r24/stage0/r20_s0_g2_s13_n1000.json"))
    for nm, cd in CD.items():
        x, y = a["conds"][cd], b["conds"][cd]
        rep[nm] = {"same_sentences_labels": dict(x["sentences"]) == dict(y["sentences"]),
                   "counts": {k: [x[k], y[k]] for k in ("written", "distinct_new", "syn", "sem", "non", "syn_consistent")}, "same_non_detail": x["non_detail"] == y["non_detail"],
                   "same_ders": x.get("derivations") == y.get("derivations")}
    L.append("REPRODUCTION (gold, oracle off, seed 13 vs Stage 0 dump): " + json.dumps(rep))
ref = {"content": 1.0, "context": 0.0}
mean = lambda arm, nm: sum(out[arm][nm][s]["ns_synsem"] for s in DEV) / 3
bg = max(CD, key=lambda n: mean("gold", n))
bc = max(CD, key=lambda n: mean("cur", n))
thr = 3.0 + 0.33
L.append("gold+oracle better naming %s: %.2f vs bar 3.0 + 0.33 = %.2f -> %s" % (bg, mean("gold", bg), thr,
         "AT/ABOVE: fixing word concepts (with units) is worth a learner line" if mean("gold", bg) >= thr else "BELOW: R20's generation procedure itself is the blocker"))
L.append("cur+oracle better naming %s: %.2f vs R20 dev %.1f + 3.0 = %.2f -> %s" % (bc, mean("cur", bc), ref[bc], ref[bc] + 3.0,
         "AT/ABOVE" if mean("cur", bc) >= ref[bc] + 3.0 else "BELOW"))
for arm in out:
    for nm in out[arm]:
        for s in out[arm][nm]:
            out[arm][nm][s].pop("sentences"); out[arm][nm][s].pop("labels")
out["reproduction"] = rep
json.dump(out, open(R + "/r25b/summary.json", "w"), indent=1)
open(R + "/r25b/summary.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))

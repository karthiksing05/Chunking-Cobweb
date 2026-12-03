"""R25c aggregator -> results/story_gen/r240/r25c/summary.txt/.json.  Count = amended H1 (new-structure syntactically consistent distinct sentences).
Rule (registered): gold+prefix-oracle count >= 3.33 on the better naming -> word choice is the blocker; else R20's rules never propose new structures.
Also: new-structure sentences regardless of judge (does R20 propose a new TAG pattern at all?)."""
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
REF = {"gold": {"content": 0.0, "context": 0.33}, "cur": {"content": 1.0, "context": 0.0}}   # Stage 0 / R20 dev means
out, L = {}, ["R25c: R20 + grammar-prefix word oracle, g2 n=1000, dev seeds 13/17/19"]
for arm in ("gold", "cur"):
    out[arm] = {}
    for nm, cd in CD.items():
        rows = []
        for s in DEV:
            tr = {struct(x) for x, _ in G2.load_corpus_full(s, 1000)["train"][:1000]}
            c0 = json.load(open("%s/r25c/r20_%so1_g2_s%d_n1000.json" % (R, arm, s)))["conds"][cd]
            new = [(x, lb) for x, lb in c0["sentences"] if struct(x.split()) not in tr]
            pats = {struct(x.split()) for x, lb in new}
            rows.append({"seed": s, "ns_synsem": sum(1 for _, lb in new if lb != "non"), "ns_all": len(new), "ns_patterns": len(pats),
                         "written": c0["written"], "distinct_new": c0["distinct_new"], "syn_share": c0["syn_share"],
                         "non_detail": c0["non_detail"], "examples": [x for x, lb in new if lb != "non"][:6]})
        out[arm][nm] = rows
        m = sum(r["ns_synsem"] for r in rows) / 3
        L.append("%-4s %-7s ns syn-consistent %s mean %.2f | ns all %s | ns patterns %s | written %s | distinct new %s | syn share %s"
                 % (arm, nm, [r["ns_synsem"] for r in rows], m, [r["ns_all"] for r in rows], [r["ns_patterns"] for r in rows],
                    [r["written"] for r in rows], [r["distinct_new"] for r in rows], [round(r["syn_share"], 3) for r in rows]))
        L.append("     non detail summed %s" % dict(sum((Counter(r["non_detail"]) for r in rows), Counter())))
        L.append("     examples %s" % [e for r in rows for e in r["examples"]][:8])
    for s in DEV:
        L.append("     oracle stats %s s%d: %s" % (arm, s, open("%s/r25c/r20_%so1_g2_s%d_n1000_oracle.json" % (R, arm, s)).read()))
for arm in ("gold", "cur"):
    best = max(CD, key=lambda nm: sum(r["ns_synsem"] for r in out[arm][nm]))
    m = sum(r["ns_synsem"] for r in out[arm][best]) / 3
    bar = REF[arm][best] + 3.0
    L.append("RULE %s: better naming %s %.2f vs bar %.2f -> %s" % (arm, best, m, bar, "AT/ABOVE: word choice is the blocker" if m >= bar else
             "BELOW: R20's rules never propose new structures (rule level / generation procedure)"))
json.dump(out, open(R + "/r25c/summary.json", "w"), indent=1)
open(R + "/r25c/summary.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))

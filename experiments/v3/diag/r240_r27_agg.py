"""R27 aggregator -> results/story_gen/r240/r27/summary.txt/.json (registry "R27 registration" reading rule)."""
import json
import os
import sys
from collections import Counter

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r234_grammar2 as G2  # noqa: E402

R = "experiments/v3/results/story_gen/r240/r27"
DEV = (13, 17, 19)
LEVELS = [("content", k, "h:content:16:0") for k in (8, 32, 128, 512)] + [("context", k, "h:context:4:0") for k in (8, 32, 128)]
struct = lambda t: tuple(G2.TAG[w] for w in t)
TR = {s: {struct(x) for x, _ in G2.load_corpus_full(s, 1000)["train"][:1000]} for s in DEV}
out, L = {}, ["R27: R20 on gold-unit memory, slot names at coarser levels; g2 n=1000, dev seeds 13/17/19",
              "refs at k=2 (R24 Stage 0, oracle off): content 0.00, context 0.33 new-structure syn-consistent per seed", ""]
for nm, k, cd in LEVELS:
    for o in (0, 1):
        tag = "%sk%do%d" % (nm, k, o)
        rows = []
        for s in DEV:
            p = "%s/r20_%s_g2_s%d_n1000.json" % (R, tag, s)
            if not os.path.exists(p):
                rows.append(None)
                continue
            c0 = json.load(open(p))["conds"][cd]
            new = [(x, lb) for x, lb in c0["sentences"] if struct(x.split()) not in TR[s]]
            rows.append({"ns_ok": sum(1 for _, lb in new if lb != "non"), "ns_all": len(new), "ns_pat": len({struct(x.split()) for x, _ in new}),
                         "syn_share": c0["syn_share"], "distinct_new": c0["distinct_new"], "non_detail": c0["non_detail"],
                         "ex": [x for x, lb in new if lb != "non"][:4]})
        out[tag] = rows
        ok = [r for r in rows if r]
        if not ok:
            L.append("%-14s MISSING" % tag)
            continue
        m = lambda q: sum(r[q] for r in ok) / len(ok)
        L.append("%-14s seeds %d | ns syn-consistent %s mean %.2f | ns any %s | new patterns %s mean %.1f | syn share %.3f | distinct new %.0f"
                 % (tag, len(ok), [r["ns_ok"] for r in ok], m("ns_ok"), [r["ns_all"] for r in ok], [r["ns_pat"] for r in ok], m("ns_pat"), m("syn_share"), m("distinct_new")))
        L.append("               non detail %s | examples %s" % (dict(sum((Counter(r["non_detail"]) for r in ok), Counter()).most_common(4)), [e for r in ok for e in r["ex"]][:3]))
full = lambda tag: out.get(tag) and all(out[tag])
A = [(t, sum(r["ns_ok"] for r in out[t]) / 3, sum(r["syn_share"] for r in out[t]) / 3) for t in out if t.endswith("o0") and full(t)]
B = [(t, sum(r["ns_pat"] for r in out[t]) / 3) for t in out if t.endswith("o1") and full(t)]
rep = [t for t, c, ss in A if c >= 3.33 and ss >= .71]
L += ["", "RULE: levels with oracle off reaching >= 3.33 and syn share >= .71: %s" % (rep or "none"),
      "      oracle-on levels with >= 10 new TAG patterns per seed: %s" % ([t for t, p in B if p >= 10] or "none"),
      "      -> %s" % ("REPRESENTATION DEFINES SLOTS (given phrase units): g2 is a units problem" if rep else
                      ("trees do NOT organise phrases by role at any level: g2 syntax -> NeurIPS design" if not [t for t, p in B if p >= 10] else
                       "MIXED: some level proposes new structures with perfect words but not with the learner's word slots")),
      "      complete: %d of %d level x oracle cells" % (sum(1 for t in out if full(t)), len(out))]
json.dump(out, open(R + "/summary.json", "w"), indent=1)
open(R + "/summary.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))

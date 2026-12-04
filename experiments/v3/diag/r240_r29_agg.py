"""R29 aggregator -> results/story_gen/r240/r29/summary.txt/.json (registry "R29 registration"; gate = R28 Gate A on basic-level arms)."""
import json
import os
import sys
from collections import Counter

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r234_grammar2 as G2  # noqa: E402

R = "experiments/v3/results/story_gen/r240/r29"
DEV = (13, 17, 19)
ARMS = [("content", "h:content:16:0"), ("context", "h:context:4:0")]
struct = lambda t: tuple(G2.TAG[w] for w in t)
TR = {s: {struct(x) for x, _ in G2.load_corpus_full(s, 1000)["train"][:1000]} for s in DEV}
out, L = {}, ["R29: R20 on R10 role memory (Trellis3R240B gold-forced), basic-level naming (BL) and k=2 reference; g2 n=1000, dev seeds 13/17/19",
              "refs, gold-unit memory without roles (oracle off): R28 BL content 50.3 @ .429, context 31.0 @ .475; R27 content k8 0.33 @ .735", ""]
for nm, cd in ARMS:
    for lvl, o in (("BL", 0), ("BL", 1), ("2", 0)):
        tag = "%s%sRo%d" % (nm, lvl, o)
        rows = []
        for s in DEV:
            p = "%s/r20_%s_g2_s%d_n1000.json" % (R, tag, s)
            if not os.path.exists(p):
                rows.append(None)
                continue
            c0 = json.load(open(p))["conds"][cd]
            lv = json.load(open("%s/r20_%s_g2_s%d_n1000_levels.json" % (R, tag, s)))["levels"]
            new = [(x, lb) for x, lb in c0["sentences"] if struct(x.split()) not in TR[s]]
            rows.append({"ns_ok": sum(1 for _, lb in new if lb != "non"), "ns_all": len(new), "ns_pat": len({struct(x.split()) for x, _ in new}),
                         "syn_share": c0["syn_share"], "distinct_new": c0["distinct_new"], "non_detail": c0["non_detail"], "levels": lv,
                         "ex": [x for x, lb in new if lb != "non"][:4]})
        out[tag] = rows
        ok = [r for r in rows if r]
        if not ok:
            L.append("%-14s MISSING" % tag)
            continue
        m = lambda q: sum(r[q] for r in ok) / len(ok)
        L.append("%-14s seeds %d | ns syn-consistent %s mean %.2f | ns any %s | new patterns %s mean %.1f | syn share %.3f | distinct new %.0f"
                 % (tag, len(ok), [r["ns_ok"] for r in ok], m("ns_ok"), [r["ns_all"] for r in ok], [r["ns_pat"] for r in ok], m("ns_pat"), m("syn_share"), m("distinct_new")))
        lv = sum((Counter(r["levels"]) for r in ok), Counter())
        for t in ("ctx", "cnt"):
            n = lv.get(t + ":names", 0)
            if n:
                L.append("               %s names %d: leaf %.2f inner %.2f root %.2f | mean distinct fillers %.1f | mean depth above leaf %.2f"
                         % (t, n, lv.get(t + ":leaf", 0) / n, lv.get(t + ":inner", 0) / n, lv.get(t + ":root", 0) / n,
                            lv.get(t + ":fillers", 0) / n, lv.get(t + ":depth_from_leaf", 0) / n))
        if lv.get("ctx:pur_n"):
            L.append("               word-slot name TAG purity (type level, distinct committed words): %.3f" % (lv["ctx:pur_num"] / lv["ctx:pur_n"]))
        L.append("               non detail %s | examples %s" % (dict(sum((Counter(r["non_detail"]) for r in ok), Counter()).most_common(4)), [e for r in ok for e in r["ex"]][:3]))
full = lambda tag: out.get(tag) and all(out[tag])
A = [(t, sum(r["ns_ok"] for r in out[t]) / 3, sum(r["syn_share"] for r in out[t]) / 3) for t in out if "BLRo0" in t and full(t)]
ps = [(t, c) for t, c, ss in A if c >= 3.33 and ss >= .71]
L += ["", "GATE (R28 Gate A, basic-level arms): oracle-off arms with >= 3.33 new-structure syn-consistent/seed and syn share >= .71: %s" % (ps or "none"),
      "      -> %s" % (("PASS: representation route open (remaining problem = analysis loop; Step 2 is the user's call); best %s" % max(ps, key=lambda x: x[1])[0]) if ps else "FAIL: representation route closed for R20; g2 syntax -> NeurIPS design"),
      "      complete: %d of %d arm x oracle cells" % (sum(1 for t in out if full(t)), len(out))]
json.dump(out, open(R + "/summary.json", "w"), indent=1)
open(R + "/summary.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))

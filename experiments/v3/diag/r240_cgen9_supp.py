"""r240 R6 supplement appended to r6_summary.txt: shapes per (C,Kc) by kK on dev, R6 new-structure sem at n=125, new-structure non samples at n=1000."""
import json
import random
import sys
sys.path.insert(0, "src"); sys.path.insert(0, "experiments/v3/diag")
import r234_grammar2 as G2
OUT = "experiments/v3/results/story_gen/r240"
TEST = (281, 283, 293, 307, 311, 313)
CK = "full:2:2:8"
st = lambda t: tuple(G2.TAG[w] for w in t)
L = ["", "SUPPLEMENT (r240_cgen9_supp.py)", "Dev (seeds 13/17/19) mean per (C,Kc) part class, by kK: avg distinct tag shapes (g2) | avg distinct yields | number of P classes"]
for gr in ("g1", "g2"):
    for n in (125, 1000):
        for kK in (8, 32, 128, 512):
            R = [json.load(open("%s/r6_dev_%s_s%d_n%d.json" % (OUT, gr, s, n)))["grammar_stats"]["full:2:2:%d" % kK] for s in (13, 17, 19)]
            f = lambda k: sum((r.get(k) or 0) for r in R) / 3
            L.append("  %s n=%d kK=%d: shapes %.3f | yields %.3f | P classes %.1f | chunk classes (C) %.1f" % (gr, n, kK, f("avg_distinct_shapes_per_P"), f("avg_distinct_yields_per_P"), f("P_classes"), f("chunk_classes")))
L.append("")
L.append("R6 sem sentences with a NEW structure, g2 n=125 (all seeds), with sent_log (chunk expansions: [tag shape, seen as that part's filler under that rule]) and derivation when saved:")
for s in TEST:
    r = json.load(open("%s/r6_test_g2_s%d_n125.json" % (OUT, s)))
    tr = {st(x) for x, _ in G2.load_corpus_full(s, 125)["train"][:125]}
    ders = dict(r["conds"][CK].get("new_struct_samples", []))
    for t, lb in r["conds"][CK]["sentences"]:
        if lb == "sem" and st(t.split()) not in tr:
            lg = r["sent_log"][CK][t]
            L.append("  s%d  %s | shape %s | chunks %s | nw=%d nc=%d" % (s, t, " ".join(st(t.split())), lg["chunk"], lg["n_word"], lg["n_chunk"]))
            L.append("      derivation: %s" % ders.get(t))
L.append("")
L.append("15 random R6 'non' sentences with a NEW structure, g2 n=1000 seed 281 (judge detail, tag shape, sent_log chunk expansions):")
r = json.load(open("%s/r6_test_g2_s281_n1000.json" % OUT))
tr = {st(x) for x, _ in G2.load_corpus_full(281, 1000)["train"][:1000]}
nn = sorted(t for t, lb in r["conds"][CK]["sentences"] if lb == "non" and st(t.split()) not in tr)
for t in random.Random("nn6").sample(nn, 15):
    lg = r["sent_log"][CK][t]
    L.append("  %s | %s | shape %s | chunks %s" % (t, G2.judge(t.split())[1], " ".join(st(t.split())), lg["chunk"]))
txt = "\n".join(L) + "\n"
open(OUT + "/r6_summary.txt", "a").write(txt)
print(txt)

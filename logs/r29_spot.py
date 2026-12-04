import json, sys
sys.path.insert(0, "src"); sys.path.insert(0, "experiments/v3/diag")
import r234_grammar2 as G2
R = "experiments/v3/results/story_gen/r240/r29"
st = lambda t: tuple(G2.TAG[w] for w in t)
print("g2 vocab", len(G2.TAG))
for s in (13, 17):
    trs = [tuple(x) for x, _ in G2.load_corpus_full(s, 1000)["train"][:1000]]
    TR = {st(x) for x in trs}; trs = set(trs)
    for tag, cd in (("contentBLRo0", "h:content:16:0"), ("contextBLRo0", "h:context:4:0"), ("content2Ro0", "h:content:16:0")):
        c = json.load(open("%s/r20_%s_g2_s%d_n1000.json" % (R, tag, s)))["conds"][cd]
        xs = [x for x, _ in c["sentences"]]
        rj = [G2.judge(x.split())[0] for x in xs]
        ok = [x for x, j in zip(xs, rj) if j != "non" and st(x.split()) not in TR]
        print(s, tag, "n", len(xs), "distinct", len(set(xs)), "in-train", sum(tuple(x.split()) in trs for x in xs),
              "label agree", sum(a == b for (_, a), b in zip(c["sentences"], rj)), "ns_ok recount", len(ok),
              "syn share recount %.3f" % (sum(j != "non" for j in rj) / len(rj)), "reported %.3f" % c["syn_share"])

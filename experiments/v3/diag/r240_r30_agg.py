"""R30 aggregate (registration + ADDENDUM in results/story_gen/r240_concept_chunks.md), OWN memory only.
Criteria (A vs B): P1: mean over the 3 dev seeds of syn share(A)-syn share(B) >= +.05 and > 0 on every seed;
P2: syn consistent new-structure count(A) >= 0.8 x count(B) (sum over seeds and every seed).  Primary: N vs W.  S1: W_c vs W.  S2: N vs W_c.
W_f, N_full report only.  An arm-pair PASSES iff P1 and P2 hold at both k in {8, 32}.  Decision: OWN (primary) PASS -> propose a registered learner
change; FAIL -> stop and report.   usage: r240_r30_agg.py -> results/story_gen/r240/r30/summary.txt"""
import json

D = "experiments/v3/results/story_gen/r240/r30"
SEEDS = (13, 17, 19)
ARMS = ("W", "W_c", "W_f", "N", "N_full")


def main():
    R = {s: json.load(open("%s/r30_own_s%d.json" % (D, s))) for s in SEEDS}
    o = ["== OWN memory, seeds %s ==" % (SEEDS,)]
    for k in (8, 32):
        ks = str(k)
        o.append("k=%d" % k)
        for s in SEEDS:
            A = R[s]["arms"]
            o.append("  seed %d  [arm: syn share | new share | new-struct | syn new-struct | concepts]" % s)
            for a in ARMS:
                x = A[a][ks]
                o.append("     %-6s %.3f | %.3f | %d | %d | %d" % (a, x["syn_share"], x["new_share"], x["new_structure_count"], x["syn_new_structure_count"], x["concepts"]))
    o.append("")
    res = {}
    for name, (a, b) in (("P (N vs W)", ("N", "W")), ("S1 (W_c vs W)", ("W_c", "W")), ("S2 (N vs W_c)", ("N", "W_c")),
                         ("report: W_f vs W", ("W_f", "W")), ("report: N_full vs W", ("N_full", "W")), ("report: N_full vs N", ("N_full", "N"))):
        ok = True
        o.append("%s" % name)
        for k in (8, 32):
            ks = str(k)
            d = [R[s]["arms"][a][ks]["syn_share"] - R[s]["arms"][b][ks]["syn_share"] for s in SEEDS]
            ca = [R[s]["arms"][a][ks]["syn_new_structure_count"] for s in SEEDS]
            cb = [R[s]["arms"][b][ks]["syn_new_structure_count"] for s in SEEDS]
            p1 = sum(d) / 3 >= 0.05 and all(x > 0 for x in d)
            p2 = sum(ca) >= 0.8 * sum(cb) and all(x >= 0.8 * y for x, y in zip(ca, cb))
            ok = ok and p1 and p2
            o.append("  k=%d: per-seed syn-share diff %s, mean %+.4f -> P1 %s; syn new-struct %s vs %s (0.8x sum %.1f) -> P2 %s" % (
                k, " ".join("%+.3f" % x for x in d), sum(d) / 3, "PASS" if p1 else "FAIL", ca, cb, 0.8 * sum(cb), "PASS" if p2 else "FAIL"))
        res[name] = ok
        o.append("  => %s" % ("PASS" if ok else "FAIL"))
    o.append("")
    o.append("DECISION: OWN primary (N vs W) %s -> %s" % ("PASS" if res["P (N vs W)"] else "FAIL",
             "propose (not run) a registered learner change" if res["P (N vs W)"] else "stop and report"))
    o.append("S1 %s, S2 %s" % ("PASS" if res["S1 (W_c vs W)"] else "FAIL", "PASS" if res["S2 (N vs W_c)"] else "FAIL"))
    open(D + "/summary.txt", "w", encoding="utf-8").write("\n".join(o) + "\n")
    print("\n".join(o))


if __name__ == "__main__":
    main()

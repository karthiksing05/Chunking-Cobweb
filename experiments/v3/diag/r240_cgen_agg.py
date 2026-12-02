"""r240 R2 aggregator. usage: r240_cgen_agg.py dev | test <b>
dev: grid over bands, picks b (max mean distinct new syntactically consistent over the six dev runs), writes r2_dev.json + r2_dev.txt.
test: P1-P5 with paired 95% t intervals (t(5)=2.571) over seeds 37,41,43,47,53,59; word generator (r237 val arm2) distinct counts recomputed
from its dumps; writes r2_test.json + r2_summary.txt."""
import json
import math
import os
import statistics
import sys

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r230_grammar as G  # noqa: E402

OUT = "experiments/v3/results/story_gen/r240"
DEV, TEST, SIZES = (13, 17, 19), (37, 41, 43, 47, 53, 59), (125, 1000)
T = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}


def ld(tag, s, n):
    return json.load(open("%s/r2_%s_s%d_n%d.json" % (OUT, tag, s, n)))


def mci(xs):
    xs = [x for x in xs if x is not None]
    if len(xs) < 2:
        return (xs[0] if xs else float("nan")), float("nan")
    m = sum(xs) / len(xs)
    h = T[len(xs) - 1] * statistics.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else float("nan")
    return m, h


def fmt(xs, d=3):
    m, h = mci(xs)
    return "%.*f +-%.*f" % (d, m, d, h)


def dev():
    bands = sorted(float(k[9:]) for k in ld("dev", 13, 125)["conds"] if k.startswith("concept_b"))
    lines, mean = ["dev grid (seeds 13/17/19), per-1600 distinct new; mean over the 3 seeds; per band: distinct new | syn+sem | syn share | sem share"], {}
    for b in bands:
        row, vals = "b=%g" % b, []
        for n in SIZES:
            rs = [ld("dev", s, n)["conds"]["concept_b%g" % b] for s in DEV]
            vals += [r["syn_consistent"] for r in rs]
            sh = [r["syn_share"] for r in rs if r["syn_share"] is not None]
            sm = [r["sem_share"] for r in rs if r["sem_share"] is not None]
            row += " | n=%d: %.0f | %.1f | %.3f | %.3f" % (n, sum(r["distinct_new"] for r in rs) / 3, sum(r["syn_consistent"] for r in rs) / 3,
                                                          sum(sh) / max(len(sh), 1), sum(sm) / max(len(sm), 1))
        mean[b] = sum(vals) / len(vals)
        lines.append(row + " | mean syn-consistent over 6 runs %.1f" % mean[b])
    best = max(mean, key=mean.get)
    for k in ("leaf", "root", "flat", "tree"):
        lines.append("control %s: " % k + " | ".join("n=%d syn-consistent %.1f distinct new %.0f" % (
            n, sum(ld("dev", s, n)["conds"][k]["syn_consistent"] for s in DEV) / 3, sum(ld("dev", s, n)["conds"][k]["distinct_new"] for s in DEV) / 3) for n in SIZES))
    lines.append("CHOSEN b = %g" % best)
    open(OUT + "/r2_dev.txt", "w").write("\n".join(lines) + "\n")
    json.dump({"means": {str(k): v for k, v in mean.items()}, "best": best}, open(OUT + "/r2_dev.json", "w"))
    print("\n".join(lines))


def word_gen(seed, n):
    """distinct new counts of the r237 val word generator (arm2) on fresh seeds, from its dumps (training sentences = load_corpus)."""
    seen = {tuple(s) for s, _ in G.load_corpus(seed, n)["train"][:n]}
    d = "experiments/v3/results/story_gen/r237/val/mb0_s%d_n%d/story_s%d_n%d_arm2.jsonl" % (seed, n, seed, n)
    u = {}
    for x in list(open(d, encoding="utf-8"))[1:]:
        g = json.loads(x).get("gen")
        if g and LO_HI(g.split()) and tuple(g.split()) not in seen:
            u[tuple(g.split())] = G.judge(g.split())[0]
    c = {k: sum(1 for v in u.values() if v == k) for k in ("non", "syn", "sem")}
    return {"distinct_new": len(u), "syn_consistent": c["syn"] + c["sem"], "sem": c["sem"],
            "syn_share": (c["syn"] + c["sem"]) / len(u), "sem_share": c["sem"] / max(c["syn"] + c["sem"], 1)}


def LO_HI(w):
    return 3 <= len(w) <= 8


def test(b):
    cn = "concept_b%g" % float(b)
    R = {n: {s: ld("test", s, n)["conds"] for s in TEST} for n in SIZES}
    W = {n: {s: word_gen(s, n) for s in TEST} for n in SIZES}
    out, L = {}, []

    def col(n, c, key):
        return [R[n][s][c][key] for s in TEST]

    def diff(a, b_):
        return [x - y for x, y in zip(a, b_)]

    L.append("R2 test, fresh seeds %s; concept grammar b = %s; mean +-95%% t half-width (t(5)=2.571); per 1,600 attempts, DISTINCT new sentences" % (TEST, b))
    L.append("| n | condition | written | distinct new | syn+sem | sem | syn share | sem share (of syn+sem) |")
    L.append("|---|---|---|---|---|---|---|---|")
    for n in SIZES:
        for c, lab in ((cn, "concept b=%s" % b), ("leaf", "leaf"), ("root", "root"), ("flat", "flat"), ("tree", "tree gen")):
            L.append("| %d | %s | %s | %s | %s | %s | %s | %s |" % (n, lab, fmt(col(n, c, "written"), 0), fmt(col(n, c, "distinct_new"), 0), fmt(col(n, c, "syn_consistent"), 0),
                                                                    fmt(col(n, c, "sem"), 0), fmt(col(n, c, "syn_share")), fmt(col(n, c, "sem_share"))))
        w = W[n]
        L.append("| %d | word gen (r237 val arm2, recomputed distinct) | - | %s | %s | %s | %s | %s |" % (n, fmt([w[s]["distinct_new"] for s in TEST], 0), fmt([w[s]["syn_consistent"] for s in TEST], 0),
                 fmt([w[s]["sem"] for s in TEST], 0), fmt([w[s]["syn_share"] for s in TEST]), fmt([w[s]["sem_share"] for s in TEST])))
    P = {}

    def ok(name, cond, detail):
        P[name] = bool(cond)
        L.append("%s %s: %s" % (name, "PASS" if cond else "FAIL", detail))

    L.append("")
    s1000, s125 = col(1000, cn, "syn_share"), col(125, cn, "syn_share")
    d125 = diff(s125, col(125, "tree", "syn_share"))
    ok("P1", mci(s1000)[0] >= 0.90 and mci(d125)[0] >= 0,
       "syn share n=1000 %s (need mean >= .90); n=125 concept minus tree %s (need mean >= 0); n=125 concept %s, tree %s" % (
           fmt(s1000), fmt(d125), fmt(s125), fmt(col(125, "tree", "syn_share"))))
    det = []
    p2 = True
    for n in SIZES:
        d = diff(col(n, cn, "syn_consistent"), [2 * x for x in col(n, "tree", "syn_consistent")])
        m, h = mci(d)
        det.append("n=%d concept minus 2x tree %s (concept %s, tree %s)" % (n, fmt(d, 1), fmt(col(n, cn, "syn_consistent"), 1), fmt(col(n, "tree", "syn_consistent"), 1)))
        p2 &= m - h > 0
    ok("P2", p2, "; ".join(det) + " (need lower bound > 0)")
    det = []
    d = diff(col(1000, cn, "syn_share"), col(1000, "flat", "syn_share"))
    m, h = mci(d)
    d1 = diff(col(125, cn, "syn_share"), col(125, "flat", "syn_share"))
    ok("P3", m >= 0.10 and m - h > 0, "n=1000 concept minus flat syn share %s (need >= .10 with CI > 0); n=125 (reported) %s" % (fmt(d), fmt(d1)))
    det, p4a = [], True
    for n in SIZES:
        a, l = sum(col(n, cn, "distinct_new")) / 6, sum(col(n, "leaf", "distinct_new")) / 6
        la, ll = sum(col(n, cn, "syn_consistent")) / 6, sum(col(n, "leaf", "syn_consistent")) / 6
        dl = diff(col(n, "leaf", "distinct_new"), col(n, cn, "distinct_new"))
        det.append("n=%d leaf distinct new %.1f vs concept %.1f (%.0f%% change; paired diff %s); syn-consistent leaf %.1f vs %.1f" % (n, l, a, 100 * (l / a - 1), fmt(dl, 1), ll, la))
        p4a &= l <= 0.5 * a
    p4b = all(mci(col(n, "root", "syn_share"))[0] < 0.5 for n in SIZES)
    det.append("root syn share " + "; ".join("n=%d %s" % (n, fmt(col(n, "root", "syn_share"))) for n in SIZES))
    ok("P4", p4a and p4b, " | ".join(det) + " (leaf cut >= 50%% of distinct new at both sizes: %s; root share < .5 at both: %s)" % (p4a, p4b))
    det, p5 = [], True
    for n in SIZES:
        d = diff(col(n, cn, "sem_share"), [W[n][s]["sem_share"] for s in TEST])
        det.append("n=%d concept sem share %s minus word gen %s = %s" % (n, fmt(col(n, cn, "sem_share")), fmt([W[n][s]["sem_share"] for s in TEST]), fmt(d)))
        p5 &= mci(d)[0] >= -0.05
    ok("P5", p5, "; ".join(det) + " (need mean diff >= -.05 at both sizes)")
    L.append("ALL PASS: %s" % all(P.values()))
    L.append("")
    for n in SIZES:
        L.append("Sample sentences n=%d seed 37 (15 random distinct new per condition, judge label):" % n)
        for c in (cn, "leaf", "root", "flat", "tree"):
            L.append("  [%s]" % c)
            for s, lb in R[n][37][c]["samples"]:
                L.append("    %-4s %s" % (lb, s))
        if n == 1000:
            L.append("Sample derivations (concept grammar, seed 37 n=1000; K<id> = content concept, C<id> = context concept; C<id>:word, C<id>[chunk]):")
            for s, dv in R[n][37][cn]["derivations"]:
                L.append("  %s  <=  %s" % (s, dv))
    L.append("")
    L.append("Grammar sizes (seed 37): " + json.dumps({str(n): ld("test", 37, n)["grammar"] for n in SIZES}))
    txt = "\n".join(L) + "\n"
    open(OUT + "/r2_summary.txt", "w").write(txt)
    json.dump({"P": P, "b": b}, open(OUT + "/r2_test.json", "w"))
    print(txt)


if __name__ == "__main__":
    dev() if sys.argv[1] == "dev" else test(sys.argv[2])

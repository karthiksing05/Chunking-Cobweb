"""r240 R2b aggregator. usage: r240_cgen2_agg.py dev | test <b>
dev -> r2b_dev.txt/json; test -> r2b_summary.txt/r2b_test.json (Q1-Q6, paired 95% t, t(5) = 2.571)."""
import json
import math
import os
import statistics
import sys

sys.path.insert(0, "src")
sys.path.insert(0, "experiments/v3/diag")
import r233_analyse as A  # noqa: E402
G = A.G
OUT = "experiments/v3/results/story_gen/r240"
DEV, TEST, SIZES = (13, 17, 19), (61, 67, 71, 73, 79, 83), (125, 1000)
T = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}


def ld(tag, s, n):
    return json.load(open("%s/r2b_%s_s%d_n%d.json" % (OUT, tag, s, n)))


def mci(xs):
    xs = [x for x in xs if x is not None]
    if len(xs) < 2:
        return (xs[0] if xs else float("nan")), float("nan")
    return sum(xs) / len(xs), T[len(xs) - 1] * statistics.stdev(xs) / math.sqrt(len(xs))


def fmt(xs, d=3):
    m, h = mci(xs)
    return "%.*f +-%.*f" % (d, m, d, h)


def dev():
    bands = sorted(float(k[8:]) for k in ld("dev", 13, 125)["conds"] if k.startswith("filled_b"))
    L = ["R2b dev grid (seeds 13/17/19, per 1,600): distinct new | syn+sem | syn share | sem share | Z-abandon rate (z_abandon / tries)"]
    mean = {}
    for b in bands:
        row, vals = "b=%g" % b, []
        for n in SIZES:
            rs = [ld("dev", s, n) for s in DEV]
            cs = [r["conds"]["filled_b%g" % b] for r in rs]
            vals += [c["syn_consistent"] for c in cs]
            za = [r["stats"]["filled_b%g" % b].get("z_abandon", 0) / r["stats"]["filled_b%g" % b]["tries"] for r in rs]
            row += " | n=%d: %.0f | %.1f | %.3f | %.3f | %.3f" % (n, sum(c["distinct_new"] for c in cs) / 3, sum(c["syn_consistent"] for c in cs) / 3,
                                                               sum(c["syn_share"] or 0 for c in cs) / 3, sum(c["sem_share"] or 0 for c in cs) / 3, sum(za) / 3)
        mean[b] = sum(vals) / len(vals)
        L.append(row + " | mean syn+sem %.1f" % mean[b])
    for k in ("filled_leaf", "frameoff"):
        L.append("control %s: " % k + " | ".join("n=%d distinct new %.0f syn+sem %.1f syn share %.3f" % (
            n, sum(ld("dev", s, n)["conds"][k]["distinct_new"] for s in DEV) / 3, sum(ld("dev", s, n)["conds"][k]["syn_consistent"] for s in DEV) / 3,
            sum(ld("dev", s, n)["conds"][k]["syn_share"] for s in DEV) / 3) for n in SIZES))
    best = max(mean, key=mean.get)
    L.append("CHOSEN b = %g" % best)
    open(OUT + "/r2b_dev.txt", "w").write("\n".join(L) + "\n")
    json.dump({"means": {str(k): v for k, v in mean.items()}, "best": best}, open(OUT + "/r2b_dev.json", "w"))
    print("\n".join(L))


def seen_hp(seed, n):
    tr = [list(s) for s, _ in G.load_corpus(seed, n)["train"][:n]]
    return {tuple(s) for s in tr}, set().union(*(A.heads(s) or set() for s in tr))


def stats_from(sent_labels, hp):
    """sent_labels: [(sentence str, label)] distinct new."""
    nch = sum(1 for s, lb in sent_labels if lb == "sem" and (A.heads(s.split()) or set()) - hp)
    c = [lb for _, lb in sent_labels]
    syn = c.count("syn") + c.count("sem")
    return {"distinct_new": len(c), "syn_consistent": syn, "sem": c.count("sem"), "NCh": nch,
            "syn_share": syn / len(c) if c else None, "sem_share": c.count("sem") / syn if syn else None}


def test(b):
    cn, nb = "filled_b%g" % float(b), "r2_b%g" % float(b)
    S = {}      # (cond, n) -> {seed: stats}
    ab = {}
    for n in SIZES:
        for s in TEST:
            r = ld("test", s, n)
            seen, hp = seen_hp(s, n)
            for c, v in r["conds"].items():
                S.setdefault((c, n), {})[s] = stats_from(v["sentences"], hp)
                st = r["stats"].get(c)
                ab.setdefault((c, n), {})[s] = (1 - v["written"] / v["attempts"], (st or {}).get("z_abandon", 0) / (st["tries"] if st else 1))
            u = {}
            d = "%s/wg/mb0_s%d_n%d/story_s%d_n%d_arm0.jsonl" % (OUT, s, n, s, n)
            lines = list(open(d, encoding="utf-8"))
            for x in lines[1:]:
                g = json.loads(x).get("gen")
                if g and 3 <= len(g.split()) <= 8 and tuple(g.split()) not in seen:
                    u[g] = G.judge(g.split())[0]
            S.setdefault(("wordgen", n), {})[s] = stats_from(list(u.items()), hp)
            ab.setdefault(("wordgen", n), {})[s] = (1 - len(lines[1:]) / 1600, 0.0)
    names = [(cn, "R2b concept b=%s" % b), ("filled_leaf", "R2b leaf frames"), ("frameoff", "frame-off (context read alone)"),
             (nb, "R2 concept grammar b=%s (rerun)" % b), ("wordgen", "word generator (r237 arm2, new seeds)")]
    names = [x for x in names if (x[0], 125) in S]

    def col(c, n, k):
        return [S[(c, n)][s][k] for s in TEST]

    def diff(a, b_):
        return [x - y for x, y in zip(a, b_)]
    L = ["R2b test, fresh seeds %s; b = %s; mean +-95%% t (t(5)=2.571); per 1,600 attempts, DISTINCT new sentences" % (TEST, b),
         "| n | condition | distinct new | syn+sem | sem | NCh | syn share | sem share | no-output rate | Z-abandon rate |", "|---|---|---|---|---|---|---|---|---|---|"]
    for n in SIZES:
        for c, lab in names:
            L.append("| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (n, lab, fmt(col(c, n, "distinct_new"), 0), fmt(col(c, n, "syn_consistent"), 0), fmt(col(c, n, "sem"), 0),
                     fmt(col(c, n, "NCh"), 1), fmt(col(c, n, "syn_share")), fmt(col(c, n, "sem_share")), fmt([ab[(c, n)][s][0] for s in TEST]), fmt([ab[(c, n)][s][1] for s in TEST])))
    L.append("")
    P = {}

    def ok(nm, cond, det):
        P[nm] = bool(cond)
        L.append("%s %s: %s" % (nm, "PASS" if cond else "FAIL", det))
    a1, a2 = col(cn, 1000, "syn_share"), col(cn, 125, "syn_share")
    ok("Q1", mci(a1)[0] >= .90 and mci(a2)[0] >= .85, "syn share n=1000 %s (>= .90), n=125 %s (>= .85)" % (fmt(a1), fmt(a2)))
    det, q = [], True
    for n in SIZES:
        d = diff(col(cn, n, "sem_share"), col("wordgen", n, "sem_share"))
        det.append("n=%d %s minus word gen %s = %s" % (n, fmt(col(cn, n, "sem_share")), fmt(col("wordgen", n, "sem_share")), fmt(d)))
        q &= mci(d)[0] >= -.03
    ok("Q2", q, "; ".join(det) + " (need mean diff >= -.03)")
    det, q = [], True
    for n in SIZES:
        m = mci(col(cn, n, "syn_consistent"))[0]
        w = mci(col("wordgen", n, "syn_consistent"))[0]
        det.append("n=%d concept %s vs 0.8 x word gen %.1f (word gen %s) ratio %.2f" % (n, fmt(col(cn, n, "syn_consistent"), 1), .8 * w, fmt(col("wordgen", n, "syn_consistent"), 1), m / w))
        q &= m >= .8 * w
    ok("Q3", q, "; ".join(det))
    d = diff(col(cn, 1000, "NCh"), col("wordgen", 1000, "NCh"))
    m, h = mci(d)
    ok("Q4", m - h > 0, "n=1000 NCh concept %s, word gen %s, diff %s; n=125 (reported) concept %s, word gen %s" % (
        fmt(col(cn, 1000, "NCh"), 1), fmt(col("wordgen", 1000, "NCh"), 1), fmt(d, 1), fmt(col(cn, 125, "NCh"), 1), fmt(col("wordgen", 125, "NCh"), 1)))
    d1, d2 = diff(col(cn, 1000, "syn_share"), col("frameoff", 1000, "syn_share")), diff(col(cn, 1000, "NCh"), col("frameoff", 1000, "NCh"))
    ok("Q5", (mci(d1)[0] - mci(d1)[1] > 0) or (mci(d2)[0] - mci(d2)[1] > 0), "n=1000 concept minus frame-off: syn share %s, NCh %s" % (fmt(d1), fmt(d2, 1)))
    d = diff(col(cn, 1000, "syn_consistent"), col("filled_leaf", 1000, "syn_consistent"))
    ok("Q6", mci(d)[0] - mci(d)[1] > 0, "n=1000 syn+sem band b minus leaf frames %s (band %s, leaf %s)" % (fmt(d, 1), fmt(col(cn, 1000, "syn_consistent"), 1), fmt(col("filled_leaf", 1000, "syn_consistent"), 1)))
    L.append("ALL PASS: %s" % all(P.values()))
    L.append("")
    r = ld("test", 61, 1000)
    L.append("Samples n=1000 seed 61 (15 random distinct new per condition):")
    for c, lab in names:
        if c in r["conds"]:
            L.append("  [%s]" % lab)
            L += ["    %-4s %s" % (lb, s) for s, lb in r["conds"][c]["samples"]]
    L.append("Derivations (R2b concept, seed 61 n=1000; K = content concept, C<id>:word = slot concept and chosen word):")
    for s, dv in r["conds"][cn]["derivations"]:
        L.append("  %s  <=  %s" % (s, dv))
    L.append("Frame stats seed 61 n=1000: " + json.dumps(r["stats"]))
    txt = "\n".join(L) + "\n"
    open(OUT + "/r2b_summary.txt", "w").write(txt)
    json.dump({"P": P, "b": b}, open(OUT + "/r2b_test.json", "w"))
    print(txt)


if __name__ == "__main__":
    dev() if sys.argv[1] == "dev" else test(sys.argv[2])

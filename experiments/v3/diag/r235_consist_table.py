"""Round 235 tabulator: parse-consistency metrics from experiments/v3/results/story_gen/r235/trees_*.json.
usage: r235_consist_table.py [g1|g2 ...]   (default both)
Metrics (six-seed means; +- = paired 95% t half-width, t(5)=2.571, vs TRELLIS full, per-seed differences):
 C1 pattern consistency (set A): sentences grouped by identical POS-tag sequence; for each group with >=2 sentences, share whose tree equals
    the group's modal tree; sentence-weighted over groups.
 C2 span consistency (set A): for each word string (len>=2, shorter than its sentence) that the parser brackets at least once in the set, the
    share of its contiguous occurrences (in sentences where it is not the whole sentence) that are bracketed; mean over occurrences.
    C2(>=3) restricts to strings with >=3 occurrences.
 C3 cross-seed agreement (set B, shared across seeds): mean unlabeled bracket F1 between the trees of each of the 15 seed pairs on the same
    sentences (pooled micro F1 over sentences, spans 2<=len<n); mean and range over pairs; +- from per-pair differences (15 pairs, t(14)=2.145).
 C4 stability (set A): bracket F1 between the same learner's trees at n=1000 and n=4000 (pooled micro).
 recall / F1: gold bracket recall (mean per sentence) and pooled micro F1 against gold (set A).
NOTE: rb is deterministic, so C1 = C3 = C4 = 1 trivially; C2 is where it is penalised (it brackets only suffixes)."""
import itertools
import json
import math
import os
import sys
from collections import Counter, defaultdict

D = "experiments/v3/results/story_gen/r235"
SEEDS = [13, 17, 19, 23, 29, 31]
PARSERS = ["full", "nochunk", "ccm20", "exactchunk", "exactpmi", "rb"]
T5, T14 = 2.571, 2.145


def fs(ts):
    return [frozenset((a, b) for a, b in t) for t in ts]


def f1(T1, T2):
    tp = sum(len(a & b) for a, b in zip(T1, T2))
    n1, n2 = sum(map(len, T1)), sum(map(len, T2))
    if n1 + n2 == 0:
        return 1.0
    return 2 * tp / (n1 + n2)


def c1(sents, tags, trees):
    g = defaultdict(list)
    for t, tr in zip(tags, trees):
        g[tuple(t)].append(tr)
    num = den = 0
    for v in g.values():
        if len(v) >= 2:
            num += Counter(v).most_common(1)[0][1]
            den += len(v)
    return num / den


def c2(sents, trees, minocc=2):
    occ = defaultdict(lambda: [0, 0])
    for s, t in zip(sents, trees):
        n = len(s)
        for i in range(n):
            for j in range(i + 2, n + 1):
                if j - i == n:
                    continue
                o = occ[tuple(s[i:j])]
                o[0] += 1
                o[1] += (i, j) in t
    num = den = 0
    for y, (c, b) in occ.items():
        if b >= 1 and c >= minocc:
            num += b
            den += c
    return num / den if den else float("nan")


def gold_scores(sents, gold, trees):
    gold = fs(gold)
    rec = [len(t & g) / len(g) for t, g in zip(trees, gold) if g]
    return sum(rec) / len(rec), f1(trees, gold)


def load(gr, p, sd):
    f = f"{D}/trees_{gr}_{p}_s{sd}.json"
    return json.load(open(f)) if os.path.exists(f) else None


def seed_metrics(gr, p, n):
    R = {sd: load(gr, p, sd) for sd in SEEDS}
    out = {}
    for sd, r in R.items():
        if r is None or str(n) not in r["trees"]:
            continue
        TA = fs(r["trees"][str(n)]["A"])
        rec, f = gold_scores(r["A_sents"], r["A_gold"], TA)
        m = {"C1": c1(r["A_sents"], r["A_tags"], TA), "C2": c2(r["A_sents"], TA), "C2_3": c2(r["A_sents"], TA, 3), "rec": rec, "F1": f}
        if str(1000) in r["trees"] and str(4000) in r["trees"]:
            m["C4"] = f1(fs(r["trees"]["1000"]["A"]), fs(r["trees"]["4000"]["A"]))
        out[sd] = m
    pairs = {}
    for a, b in itertools.combinations(SEEDS, 2):
        if R[a] and R[b] and str(n) in R[a]["trees"] and str(n) in R[b]["trees"]:
            pairs[(a, b)] = f1(fs(R[a]["trees"][str(n)]["B"]), fs(R[b]["trees"][str(n)]["B"]))
    return out, pairs


def mean(v):
    return sum(v) / len(v)


def ci(d, t):
    if len(d) < 2:
        return float("nan")
    m = mean(d)
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1))
    return t * sd / math.sqrt(len(d))


def cell(vals, ref, t):
    if not vals:
        return "   n/a      "
    s = f"{mean(vals.values()):.3f}"
    if ref is not None and vals is not ref:
        ks = [k for k in vals if k in ref]
        d = [vals[k] - ref[k] for k in ks]
        s += f"({mean(d):+.3f}±{ci(d, t):.3f})" if len(d) > 1 else ""
    return s


def main():
    grs = [a for a in sys.argv[1:]] or ["g1", "g2"]
    print("rb is deterministic: C1 = C3 = C4 = 1 trivially; C2 is where it is penalised. Cells: mean (diff vs TRELLIS full ± paired 95% half-width).")
    for gr in grs:
        for n in (1000, 4000):
            print(f"\n== grammar {gr}  n={n} ==")
            print(f"{'parser':11s} {'#seeds':>6s} {'C1 pattern':>22s} {'C2 span':>22s} {'C2 (>=3)':>22s} {'C3 xseed (range)':>34s} {'C4 stab':>22s} {'gold rec':>18s} {'gold F1':>18s}")
            ref_m, ref_p = seed_metrics(gr, "full", n)
            for p in PARSERS:
                m, pr = seed_metrics(gr, p, n)
                if not m:
                    continue
                col = lambda k: {sd: x[k] for sd, x in m.items() if k in x}
                rc = lambda k: {sd: x[k] for sd, x in ref_m.items() if k in x}
                c3 = cell(pr, ref_p, T14)
                rng = f" [{min(pr.values()):.2f},{max(pr.values()):.2f}]" if pr else ""
                print(f"{p:11s} {len(m):6d} {cell(col('C1'), rc('C1'), T5):>22s} {cell(col('C2'), rc('C2'), T5):>22s} {cell(col('C2_3'), rc('C2_3'), T5):>22s} {c3 + rng:>34s} "
                      f"{cell(col('C4'), rc('C4'), T5):>22s} {cell(col('rec'), rc('rec'), T5):>18s} {cell(col('F1'), rc('F1'), T5):>18s}")


if __name__ == "__main__":
    main()

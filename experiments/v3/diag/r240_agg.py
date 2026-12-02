"""Round 240 R1: tables from r240/s<seed>_n<n>.json (written by r240_d1.py). usage: r240_agg.py  -> r240/summary.txt"""
import itertools
import json
import os
import statistics

OUT = "experiments/v3/results/story_gen/r240"
SEEDS, NS = (13, 17, 19), (1000, 4000)
lines = []
P = lambda *a: lines.append(" ".join(str(x) for x in a))
R = {(s, n): json.load(open(f"{OUT}/s{s}_n{n}.json")) for s in SEEDS for n in NS if os.path.exists(f"{OUT}/s{s}_n{n}.json")}
f = lambda x: "%.3f" % x
for n in NS:
    P("=" * 30, "n =", n)
    for s in SEEDS:
        r = R.get((s, n))
        if not r:
            continue
        P(f"seed {s}: records {r['records']}, composites stored {r['stats']['composites stored']}, composite weight {r['composite_weight']:.0f}, "
          f"gold-constituent weight share {f(r['gold_constituent_weight_share'])}, content nodes {r['nodes']}, parse F1 {r['parse_check']['mine']['micro_F1']} "
          f"(r233 goldparse {None if not r['parse_check'].get('r233 goldparse full (nested stream) at this n') else r['parse_check']['r233 goldparse full (nested stream) at this n']['micro_F1']})")
    for wmin in ("1.0", "5.0", "20.0"):
        P("\n-- D1, concepts with composite weight >=", wmin)
        P("seed | concepts | pure | pure share | null(shuffled labels) pure share | weight share with any pure ancestor | null")
        for s in SEEDS:
            r = R.get((s, n))
            if r:
                d = r["D1"][wmin]
                P(s, "|", d["concepts"], "|", d["pure"], "|", f(d["pure_share"]), "|", f(d["null_pure_share"]), "|", f(d["any_pure_ancestor_weight_share"]), "|", f(d["null_any_pure_ancestor_weight_share"]))
        P("by depth (concepts/pure) summed over seeds, and cumulative weight share by depth of the deepest pure ancestor (mean over seeds):")
        depths = sorted({int(k) for s in SEEDS if (s, n) in R for k in R[(s, n)]["D1"][wmin]["by_depth"]})
        for dep in depths:
            c = p = 0
            cum = []
            for s in SEEDS:
                if (s, n) in R:
                    b = R[(s, n)]["D1"][wmin]["by_depth"].get(str(dep), [0, 0, 0, 0])
                    c += b[0]
                    p += b[1]
                    cd = R[(s, n)]["D1"][wmin]["cum_by_depth_deepest"]
                    kk = [int(k) for k in cd]
                    cum.append(cd[str(min(dep, max(kk)))] if kk else 0)
            P(f"  depth {dep:2d}: concepts {c:5d} pure {p:5d} ({f(p / max(c, 1))})  cum weight share (deepest pure anc. at depth<=d) {f(statistics.mean(cum))}")
        P("by information band (concepts/pure/null-pure, summed over seeds):")
        for band in ("0-1", "1-2", "2-4", "4-6", "6-8", "8+"):
            t = [0, 0, 0]
            for s in SEEDS:
                if (s, n) in R:
                    b = R[(s, n)]["D1"][wmin]["by_band"].get(band)
                    if b:
                        t = [x + y for x, y in zip(t, b)]
            P(f"  {band:>4} bits: concepts {t[0]:5d} pure {t[1]:5d} ({f(t[1] / max(t[0], 1))}) null-pure {t[2]}")
    P("\n-- D2 (pure concepts with weight >=5; distinct yields of records showing the majority pattern)")
    for s in SEEDS:
        r = R.get((s, n))
        if r:
            d = r["D2"]
            P(f"seed {s}: pure {d['pure_w5']}, maximal pure {d['maximal_pure']} cover {f(d['maximal_pure_weight_over_total'])} of composite weight, yields median {d['yields_median']}, "
              f"{d['yields_quantiles']}, share with >=3 yields {f(d['share_pure_with_ge3_yields'])}")
    P("\n-- D3 recognition (300 held-out sentences never in the 4,000-sentence stream; parsed gold constituents)")
    for wmin in ("w1", "w5", "w20"):
        P(f"pure concepts with weight >= {wmin[1:]}:  label: n, share with an ancestor whose majority pattern = gold pattern [and majority own label = gold label] | decoy (shuffled gold patterns) | any pure ancestor")
        for lab in ("NP", "VP", "PP", "S", "ALL"):
            t = [0, 0, 0, 0]
            dt = [0, 0, 0, 0]
            for s in SEEDS:
                if (s, n) in R:
                    b = R[(s, n)]["D3"][wmin]["recog"].get(lab)
                    d = R[(s, n)]["D3"][wmin]["decoy_recog"].get(lab)
                    if b:
                        t = [x + y for x, y in zip(t, b)]
                        dt = [x + y for x, y in zip(dt, d)]
            if t[0]:
                P(f"  {lab:>3}: n {t[0]:5d}  pattern {f(t[1] / t[0])}  pattern+own {f(t[2] / t[0])}  decoy {f(dt[1] / dt[0])}  any-pure {f(t[3] / t[0])}")
    P("exact yield of held-out gold constituents stored as a composite in training (per seed):")
    for s in SEEDS:
        if (s, n) in R:
            P("  seed", s, {k: round(v, 3) for k, v in R[(s, n)]["D3"]["exact_yield_stored_share"].items()}, R[(s, n)]["D3"]["gold_constituents_in_held"])
    P("\n-- D4 stability: majority patterns of pure (w>=5) concepts with weight >= threshold of composite weight")
    for thr in ("0.01", "0.001"):
        sets = {s: set(R[(s, n)]["D4"][thr]) for s in SEEDS if (s, n) in R}
        for s, v in sets.items():
            P(f"  thr {thr} seed {s}: {len(v)} patterns: {sorted(v)}")
        js = [len(sets[a] & sets[b]) / max(len(sets[a] | sets[b]), 1) for a, b in itertools.combinations(sorted(sets), 2)]
        P(f"  thr {thr} Jaccard over seed pairs {[f(j) for j in js]} mean {f(statistics.mean(js)) if js else None}")
    P("\n-- top 15 maximal pure concepts by weight (per seed)")
    for s in SEEDS:
        r = R.get((s, n))
        if not r:
            continue
        P(f"seed {s}")
        for t in r["D2"]["top"]:
            P(f"  id {t['id']:>6} depth {t['depth']:2d} bits {t['bits']:5.2f} pattern {t['pattern']:>6} weight {t['weight']:7.1f} ({f(t['weight_share'])}) purity {f(t['purity'])} "
              f"own-gold {f(t['own_gold_share'])} yields {t['distinct_yields']:5d}  e.g. {' | '.join(t['examples'])}")
open(f"{OUT}/summary.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))

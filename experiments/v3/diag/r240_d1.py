"""Round 240 R1 (diagnostic only, no new mechanism): do content concepts already act as concept-chunks?
usage: r240_d1.py <seed> <n>      (repo root, compute node, env trellis)
Builds the learner exactly as r233/dialgen/r236 do (r230_story.py with R233_KW={"parse_min_bits": 0}, cfg_w5.json: posterior storage, chunks on:
Trellis3R233(seed, parse_min_bits=0, **cfg), one pass of L.learn(s, follows=False) over load_corpus(seed, n)'s training sentences).
Gold (r230_grammar / r233_goldparse.gold) is used only to label what the learner stored, never by the learner.
Writes experiments/v3/results/story_gen/r240/s<seed>_n<n>.json and .txt (D1 purity, D2 abstraction, D3 recognition, D4 inputs)."""
import json
import math
import os
import random
import statistics
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r230_grammar as G  # noqa: E402
import r233_goldparse as GP  # noqa: E402
from trellis2.trellis3_r233 import Trellis3R233  # noqa: E402

OUT = "experiments/v3/results/story_gen/r240"
PURE = 0.9
WMINS = (1.0, 5.0, 20.0)       # a concept counts only if its composite weight is >= this (singletons are trivially pure)
BANDS = [(0, 1), (1, 2), (2, 4), (4, 6), (6, 8), (8, 1e9)]


def gold_labels(s):
    """span -> gold constituent label (S, NP, VP, PP) for the controlled grammar's sentence s (flat NPs: det [adj] noun)."""
    n = len(s)
    L = G.LEX
    subj_end = 1 + (L[s[1]][0] == "adj") + 1
    out = {(0, n): "S", (0, subj_end): "NP"}
    v = subj_end
    if v + 1 < n:
        out[(v, n)] = "VP"
        k = v + 1
        if s[k] in G.PREPS:
            out[(k, n)] = "PP"
            k += 1
        out[(k, n)] = "NP"
    if (0, subj_end) == (0, n):                      # cannot happen (a verb follows), kept for safety
        out[(0, n)] = "S"
    return out


def span_label(s, gl, i, j):
    if (i, j) in gl:
        return gl[(i, j)]
    if j - i == 1:
        return G.TAG[s[i]]
    return "X"


def main():
    seed, n = int(sys.argv[1]), int(sys.argv[2])
    os.makedirs(OUT, exist_ok=True)
    cfg = json.load(open("experiments/v3/results/story_gen/r214p01/cfg_w5.json"))
    C = G.load_corpus(seed, n)
    train = [s for s, _ in C["train"]][:n]
    assert len(train) == n
    t0 = time.time()
    L = Trellis3R233(seed=seed, parse_min_bits=0, **cfg)
    EXP = []
    for s in train:
        a0 = len(L.records)
        L.learn(s, follows=False)
        EXP.append((list(s), a0, len(L.records)))
    learn_s = round(time.time() - t0)
    stats = {k: v for k, v in L.stats.items()}
    print(json.dumps({"seed": seed, "n": n, "learn s": learn_s, "records": len(L.records), "stats": stats}), flush=True)

    # ---------------------------------------------------------------- composite records with gold patterns
    recs = []        # (cleaf id, weight, pattern, own label, yield tuple)
    stored_yields = set()
    for sid, (toks, a0, a1) in enumerate(EXP):
        gl = gold_labels(toks)
        for e in L.records[a0:a1]:
            if e.token is not None or e.cleaf is None:
                continue
            i, j = e.span
            yl = tuple(toks[i:j])
            stored_yields.add(yl)
            pat = (span_label(toks, gl, *e.left.span), span_label(toks, gl, *e.right.span))
            own = gl.get((i, j), "X")
            recs.append((e.cleaf.id, e.weight, pat, own, yl))
    tw = sum(r[1] for r in recs)
    gold_w = sum(r[1] for r in recs if r[3] != "X")
    print(json.dumps({"composites": len(recs), "weight": round(tw, 1), "gold-constituent weight share": round(gold_w / tw, 4)}), flush=True)

    # ---------------------------------------------------------------- the content tree
    T = L.cnt.tree
    rid = L.cnt.root.id
    root_count = T.count_of(rid)
    depth, children, parent = {rid: 0}, {}, {rid: -1}
    stack = [rid]
    while stack:
        a = stack.pop()
        ch = list(T.children_of(a))
        children[a] = ch
        for b in ch:
            depth[b] = depth[a] + 1
            parent[b] = a
            stack.append(b)
    info = {a: (-math.log2(T.count_of(a) / root_count) if T.count_of(a) > 0 else 99.0) for a in depth}

    def build(patterns):
        pc, wt, own_c, ylds = defaultdict(Counter), defaultdict(float), defaultdict(Counter), defaultdict(set)
        chain = {}
        for (cid, w, _, own, yl), pat in zip(recs, patterns):
            a = cid
            while a != -1:
                pc[a][pat] += w
                wt[a] += w
                own_c[a][own] += w
                ylds[a].add(yl)
                a = parent.get(a, -1)
        return pc, wt, own_c, ylds

    pats = [r[2] for r in recs]
    pc, wt, own_c, ylds = build(pats)
    rng = random.Random(seed)
    shuf = pats[:]
    rng.shuffle(shuf)
    pc0, wt0, _, _ = build(shuf)

    def pure_set(pc_, wt_, wmin):
        out = {}
        for a, c in pc_.items():
            if wt_[a] >= wmin:
                p, w = c.most_common(1)[0]
                if w / wt_[a] >= PURE:
                    out[a] = p
        return out

    res = {"seed": seed, "n": n, "learn_s": learn_s, "records": len(L.records), "stats": stats, "composites": len(recs),
           "composite_weight": tw, "gold_constituent_weight_share": gold_w / tw, "nodes": len(depth), "root_count": root_count,
           "pattern_weight_share": {"%s+%s" % p: w / tw for p, w in Counter({p: sum(r[1] for r in recs if r[2] == p) for p in set(pats)}).most_common(12)}}

    # ---------------------------------------------------------------- D1
    D1 = {}
    for wmin in WMINS:
        P = pure_set(pc, wt, wmin)
        P0 = pure_set(pc0, wt0, wmin)
        cand = [a for a in wt if wt[a] >= wmin]
        row = {"concepts": len(cand), "pure": len(P), "pure_share": len(P) / max(len(cand), 1),
               "null_pure": len(P0), "null_pure_share": len(P0) / max(len(cand), 1)}
        # weight share by deepest / shallowest pure ancestor depth (cumulative), and any pure ancestor
        deepest, shallow = Counter(), Counter()
        any_w = any0_w = 0.0
        for (cid, w, _, _, _) in recs:
            a, ds, sh, got0 = cid, None, None, False
            while a != -1:
                if a in P:
                    ds = depth[a] if ds is None else ds
                    sh = depth[a]
                if a in P0:
                    got0 = True
                a = parent.get(a, -1)
            if ds is not None:
                deepest[ds] += w
                shallow[sh] += w
                any_w += w
            if got0:
                any0_w += w
        row["any_pure_ancestor_weight_share"] = any_w / tw
        row["null_any_pure_ancestor_weight_share"] = any0_w / tw
        mx = max(list(deepest) + [0])
        row["cum_by_depth_deepest"] = {d: sum(v for k, v in deepest.items() if k <= d) / tw for d in range(0, mx + 1)}
        row["cum_by_depth_shallowest"] = {d: sum(v for k, v in shallow.items() if k <= d) / tw for d in range(0, mx + 1)}
        bd = defaultdict(lambda: [0, 0, 0, 0])      # depth -> [concepts, pure, null pure]
        for a in cand:
            b = bd[min(depth[a], 14)]
            b[0] += 1
            b[1] += a in P
            b[2] += a in P0
        row["by_depth"] = {d: v for d, v in sorted(bd.items())}
        bb = defaultdict(lambda: [0, 0, 0])
        for a in cand:
            for lo, hi in BANDS:
                if lo <= info[a] < hi:
                    x = bb["%g-%g" % (lo, hi) if hi < 1e8 else "%g+" % lo]
                    x[0] += 1
                    x[1] += a in P
                    x[2] += a in P0
        row["by_band"] = dict(bb)
        D1[wmin] = row
    res["D1"] = D1

    # ---------------------------------------------------------------- D2 (concepts with weight >= 5)
    P5 = pure_set(pc, wt, 5.0)
    ylds = defaultdict(set)         # from here: distinct yields of the records that show the concept's MAJORITY pattern only
    for (cid, w, _, _, yl), pat in zip(recs, pats):
        for a in _anc(cid, parent):
            if P5.get(a) == pat:
                ylds[a].add(yl)
    ny = sorted(len(ylds[a]) for a in P5)
    q = lambda f: ny[min(int(f * len(ny)), len(ny) - 1)] if ny else None
    maxi = [a for a in P5 if parent[a] == -1 or P5.get(parent[a]) != P5[a]]
    maxi_w = sum(wt[a] for a in maxi)
    res["D2"] = {"pure_w5": len(P5), "yields_median": statistics.median(ny) if ny else None,
                 "yields_quantiles": {"p10": q(.1), "p25": q(.25), "p50": q(.5), "p75": q(.75), "p90": q(.9), "max": ny[-1] if ny else None},
                 "share_pure_with_ge3_yields": sum(1 for v in ny if v >= 3) / max(len(ny), 1),
                 "maximal_pure": len(maxi), "maximal_pure_weight_over_total": maxi_w / tw}
    top = sorted(maxi, key=lambda a: -wt[a])[:15]
    exs = {}
    for a in top:
        yl = sorted(ylds[a], key=lambda y: random.Random(str((seed, y))).random())[:5]
        exs[a] = [" ".join(y) for y in yl]
    res["D2"]["top"] = [{"id": a, "depth": depth[a], "bits": round(info[a], 2), "pattern": "%s+%s" % P5[a], "weight": round(wt[a], 1),
                         "weight_share": wt[a] / tw, "own_gold_share": sum(v for k, v in own_c[a].items() if k != "X") / wt[a],
                         "purity": pc[a][P5[a]] / wt[a], "distinct_yields": len(ylds[a]), "examples": exs[a]} for a in top]

    # ---------------------------------------------------------------- D3
    held = GP.held_unseen(C, 4000, 500)
    golds = [GP.gold(s) for s in held]
    parses = [L.parse(s) for s in held]
    trees = [GP.tree_spans(r["chosen"], len(s)) for r, s in zip(parses, held)]
    sc = GP.score(trees, golds)
    ref = None
    try:
        ref = json.load(open(f"experiments/v3/results/story_gen/r233/unseen/goldparse_s{seed}_full.json"))["trellis"].get(str(n))
    except Exception:
        pass
    res["parse_check"] = {"mine": sc, "r233 goldparse full (nested stream) at this n": ref}
    print(json.dumps(res["parse_check"]), flush=True)
    NHELD = 300
    cov_all = Counter()
    cov_stored = Counter()
    rows = []     # (label, gold pattern, got_pat, got_pat_own, got_any)
    for s, r in list(zip(held, parses))[:NHELD]:
        gl = gold_labels(s)
        for (i, j), lab in gl.items():
            cov_all[lab] += 1
            cov_stored[lab] += tuple(s[i:j]) in stored_yields
        for key in r["chosen"]:
            i, k, j = key
            lab = gl.get((i, j))
            if lab is None:
                continue
            gpat = (span_label(s, gl, i, k), span_label(s, gl, k, j))
            path = L.cnt.categorize(L._cq(r["comps"][key]))
            ids = [x.id for x in path]
            rows.append((lab, gpat, ids))
    def recog(P, rows_):
        out = defaultdict(lambda: [0, 0, 0, 0])      # label -> [n, pattern match, pattern+own match, any pure ancestor]
        for lab, gpat, ids in rows_:
            for tag in (lab, "ALL"):
                o = out[tag]
                o[0] += 1
                o[1] += any(P.get(a) == gpat for a in ids)
                o[2] += any(P.get(a) == gpat and own_c[a].most_common(1)[0][0] == lab for a in ids)
                o[3] += any(a in P for a in ids)
        return dict(out)
    gp = [r_[1] for r_ in rows]
    rng.shuffle(gp)
    decoy = [(r_[0], g, r_[2]) for r_, g in zip(rows, gp)]
    res["D3"] = {"held_sentences": NHELD, "parsed_gold_composites": len(rows)}
    for wmin in WMINS:
        P = pure_set(pc, wt, wmin)
        res["D3"]["w%g" % wmin] = {"recog": recog(P, rows), "decoy_recog": recog(P, decoy)}
    res["D3"]["gold_constituents_in_held"] = dict(cov_all)
    res["D3"]["exact_yield_stored_share"] = {k: cov_stored[k] / cov_all[k] for k in cov_all}
    res["D3"]["exact_yield_stored_share"]["ALL"] = sum(cov_stored.values()) / sum(cov_all.values())

    # ---------------------------------------------------------------- D4 inputs
    res["D4"] = {}
    for thr in (0.01, 0.001):
        res["D4"]["%g" % thr] = sorted({"%s+%s" % P5_ for a, P5_ in P5.items() if wt[a] >= thr * tw})
    json.dump(res, open(f"{OUT}/s{seed}_n{n}.json", "w", encoding="utf-8"), indent=1, default=str)
    print("done", flush=True)


def _anc(cid, parent):
    a = cid
    while a != -1:
        yield a
        a = parent.get(a, -1)


if __name__ == "__main__":
    main()

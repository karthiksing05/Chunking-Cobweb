"""Round 240 R24 Stage D (registry "R24 registration"; design results/story_gen/r240/R24_UNITS_PROPOSAL.md sec 3): corpus gate, no generation.
usage: r240_r24d.py cell <J|B|N> <g1|g2> <seed> <n>  -> results/story_gen/r240/r24/D/<arm>_<gr>_s<seed>_n<n>.json
Learner: Trellis3R240S(seed, parse_min_bits=0, **cfg_w5, junctions = "on" (J) | None (B) | "scrambled" (N)), one pass of L.learn(s, follows=False) over
the grammar's first n training sentences (as r240_rep8.cell).  Scored parses = the ONLINE committed analyses of all training sentences (the records
that got FILL ("c", rid) at learn time = the composites of `chosen`), against gold spans (r234_grammar2.gold / r233_goldparse.gold).  Gold only scores.
Gold types: r240_r20_constituents.ctype (copied: that file runs its analysis at import); with-PP = PP whose first word is "with"; subject / object
position = with-PP ends at or before the end of the subject (largest gold span (0, b), b < n).
Report-only: attachment, span precision / recall / top split / prefix share, quiet final-memory re-parse of 300 training and 300 held-out sentences,
junction share of the deepest concept (count >= 3) where the gold with-PP / RC / predicate windows sort (J and N arms, g2, 300 training sentences)."""
import json
import os
import sys
import time
from collections import Counter

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r230_grammar as G1  # noqa: E402
import r234_grammar2 as G2  # noqa: E402
import r240_rep8 as R8  # noqa: E402
from trellis2.trellis3 import FILL, BLANK  # noqa: E402
from trellis2.trellis3_r240s import Trellis3R240S  # noqa: E402

OUT = "experiments/v3/results/story_gen/r240/r24/D"
CFG = "experiments/v3/results/story_gen/r214p01/cfg_w5.json"
ARMS = {"J": "on", "B": None, "N": "scrambled"}
TAG = G2.TAG
PREP = {"with", "at"}


def ctype(t, a, b):          # r240_r20_constituents.ctype, verbatim
    w0 = t[a]
    tg = TAG.get(w0, "?")
    if w0 in PREP or tg == "IN":
        return "PP"
    if w0 == "that":
        return "RC"
    if tg == "VB":
        return "VP"
    if tg in ("DT",):
        seg = t[a:b]
        if "that" in seg:
            return "NP+RC"
        if "with" in seg:
            return "NP+with"
        return "NP"
    return "other(%s)" % tg


def classes(t, a, b, subj_end):
    """the report classes of a gold span (a, b): list of keys."""
    ty = ctype(t, a, b)
    out = [ty]
    if ty == "PP" and t[a] == "with":
        out += ["withPP", "withPP_subj" if b <= subj_end else "withPP_obj"]
    if ty == "NP+with":
        out.append("NPwith_subj" if b <= subj_end else "NPwith_obj")
    return out


def nominal_start(t, a):
    """index of the determiner of the NP that ends just before a (modifier start)."""
    i = a - 1
    while i > 0 and TAG.get(t[i], "?") != "DT":
        i -= 1
    return i


def type_scores(sents, spansets, gold):
    """over sentences: per class (gold count, realised count); attachment of realised with-PP / RC."""
    cnt = {}
    att = {"withPP": [0, 0], "RC": [0, 0]}
    for t, sp in zip(sents, spansets):
        n = len(t)
        gs = {s for s in gold(t) if s != (0, n) and s[1] - s[0] >= 2}
        subj_end = max([b for a, b in gs if a == 0 and b < n] or [0])
        sp2 = {s for s in sp if s != (0, n)}
        for (a, b) in gs:
            for c in classes(t, a, b, subj_end):
                x = cnt.setdefault(c, [0, 0])
                x[0] += 1
                x[1] += (a, b) in sp2
            c0 = classes(t, a, b, subj_end)
            key = "withPP" if "withPP" in c0 else ("RC" if c0[0] == "RC" else None)
            if key and (a, b) in sp:
                i = nominal_start(t, a)
                par = [s for s in sp if s[0] <= a and b <= s[1] and s != (a, b)]
                par = min(par, key=lambda s: s[1] - s[0]) if par else None
                att[key][0] += 1
                att[key][1] += par in ((i, b), (i + 1, b))
    return {"cnt": cnt, "attach": att}


def junction_share(L, sents):
    """report-only mechanism read-out: share of junction records in the deepest concept (count >= 3) a gold span's window sorts to."""
    jm = Counter()
    for e in L.junctions:
        nd = e.leaf
        while nd is not None:
            jm[id(nd)] += 1
            nd = nd.parent
    res = {"withPP": [0.0, 0], "RC": [0.0, 0], "VPmain": [0.0, 0], "NPwith": [0.0, 0]}
    L._quiet = True
    for t in sents:
        n = len(t)
        gs = {s for s in G2.gold(t) if s != (0, n) and s[1] - s[0] >= 2}
        subj_end = max([b for a, b in gs if a == 0 and b < n] or [0])
        todo = []
        for (a, b) in gs:
            c = classes(t, a, b, subj_end)
            if "withPP" in c:
                todo.append(("withPP", a, b))
            elif c[0] == "RC":
                todo.append(("RC", a, b))
            elif c[0] == "NP+with":
                todo.append(("NPwith", a, b))
        if subj_end and subj_end < n:
            todo.append(("VPmain", subj_end, n))
        for key, a, b in todo:
            x = L._full({**L._surface(t, a, b), "cc": BLANK, "pv": BLANK}, L.ctx_attrs)
            path = L.ctx.categorize(x)
            deep = [nd for nd in path if nd.count >= 3]
            if not deep:
                continue
            nd = deep[-1]
            res[key][0] += jm[id(nd)] / nd.count
            res[key][1] += 1
    L._quiet = False
    return {k: {"mean_share": v[0] / v[1] if v[1] else None, "n": v[1]} for k, v in res.items()}


def cell(arm, gr, seed, n):
    cfg = json.load(open(CFG))
    if gr == "g2":
        C = G2.load_corpus_full(seed, n)
        train = [s for s, _ in C["train"]][:n]
        gold = G2.gold
        held = [list(s) for s in C["held"]]
    else:
        import r233_goldparse as GP
        C = G1.load_corpus(seed, n)
        train = [s for s, _ in C["train"]][:n]
        gold = GP.gold
        held = [list(s) for s in C["held"]] if "held" in C else []
    t0 = time.time()
    L = Trellis3R240S(seed=seed, parse_min_bits=0, junctions=ARMS[arm], **cfg)
    EXP = []
    for s in train:
        a0 = len(L.records)
        L.learn(s, follows=False)
        EXP.append((list(s), a0, len(L.records)))
    res = {"arm": arm, "grammar": gr, "seed": seed, "n": n, "learn_s": round(time.time() - t0), "records": len(L.records),
           "junction_records": len(L.junctions)}
    print(json.dumps(res), flush=True)
    comm = []
    for toks, a0, a1 in EXP:
        cs = set()
        for e in L.records[a0:a1]:
            if e.leaf is not None and R8.committed(e, FILL) == "c" and e.token is None:
                cs.add(e.span)
        comm.append(cs)
    sents = [x[0] for x in EXP]
    res["Rc"] = R8.tree_metrics(sents, comm, gold)
    res["Rc"]["not_full_tree"] = sum(1 for toks, cs in zip(sents, comm) if len(cs) != len(toks) - 1)
    tot = sum(len([s for s in cs if s != (0, len(t)) ]) for t, cs in zip(sents, comm))
    res["prefix_share"] = sum(len([s for s in cs if s != (0, len(t)) and s[0] == 0]) for t, cs in zip(sents, comm)) / max(tot, 1)
    if gr == "g2":
        res["online"] = type_scores(sents, comm, gold)
    # report only: quiet re-parse of the final memory
    L._quiet = True
    def reparse(ss):
        out = []
        for t in ss:
            r = L.parse(list(t))
            out.append({(i, j) for i, k, j in r["chosen"]})
        return out
    tr300, he300 = sents[:300], held[:300]
    res["reparse_train"] = {"Rc": R8.tree_metrics(tr300, reparse(tr300), gold)}
    if he300:
        sp = reparse(he300)
        res["reparse_held"] = {"Rc": R8.tree_metrics(he300, sp, gold)}
        if gr == "g2":
            res["reparse_held"]["types"] = type_scores(he300, sp, gold)
    if gr == "g2":
        res["reparse_train"]["types"] = type_scores(tr300, reparse(tr300), gold)
    L._quiet = False
    if gr == "g2" and arm != "B":
        res["junction_share"] = junction_share(L, tr300)
    res["total_s"] = round(time.time() - t0)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open("%s/%s_%s_s%d_n%d.json" % (OUT, arm, gr, seed, n), "w"), indent=1, default=lambda o: sorted(o) if isinstance(o, set) else str(o))
    print("wrote", arm, gr, seed, n, flush=True)


if __name__ == "__main__":
    assert sys.argv[1] == "cell"
    cell(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))

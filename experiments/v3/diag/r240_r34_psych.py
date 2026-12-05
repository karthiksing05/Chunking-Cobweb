"""R34 G02 Exp 1 scorer: per participant one learner (R32 wrapper with the cell's options, trained exactly as psych_g02.run_one) scores
BOTH item sets, R33's trained-X items (psych_g02.test_strings) then (a)'s novel-middle X* items; at test the parser is instrumented
(subclass; trellis3.py untouched) to record per composite the content-tree gain, context-tree gain, remainder and the L/R facets (the part names used).
For the (b) participants the full decomposition is saved.
usage: r240_r34_psych.py <cell> <outroot> i1 i2 ...   -> <outroot>/<cell>/p<i>.json"""
import json, math, os, random, sys, time
from collections import Counter, defaultdict
sys.path.insert(0, "src")
sys.path.insert(0, os.path.join("experiments", "v3"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import psych_g02 as P  # noqa: E402
import r240_r32_arms as ARMS  # noqa: E402
import r240_r34_arms as A34  # noqa: E402

LN2 = math.log(2)
XSTAR = ["mosk", "tarlen", "dovit", "brenel"]
DECOMP = {48, 49, 56, 57, 54, 55, 62, 63}


def facet_key(v):
    if isinstance(v, dict):
        return "|".join(sorted(v))
    return str(v)


def make_instr(Arm):
    class Instr(Arm):
        _rec = None

        def _factor(self, e):
            g = super()._factor(e)
            if self._rec is not None and e.token is None:
                gc = self._gain(self.cnt, e.cnt)
                gx = self._gain(self.ctx, e.ctx)
                self._rec[(e.span[0], e.split, e.span[1])] = {
                    "gc": gc, "gx": gx, "other": g - gc - gx, "g": g,
                    "L": facet_key(e.cnt.get("L")) if e.cnt else None, "R": facet_key(e.cnt.get("R")) if e.cnt else None}
            return g
    Instr.__name__ = Arm.__name__
    return Instr


def lse(v):
    m = max(v)
    return m + math.log(sum(math.exp(x - m) for x in v))


def score_items(L, items, decomp):
    lz, sp, dec = [], [], []
    for t in items:
        n = len(t)
        spans = [tuple(t[a:b]) for a in range(n) for b in range(a + 2, n + 1)]
        sp.append(sum(L.S(x) for x in spans) / len(spans))
        L._quiet = True
        L._rec = {}
        try:
            r = L.parse(list(t))
        finally:
            L._quiet = False
            rec, L._rec = L._rec, None
        lz.append(r["logZ"] / n)
        if decomp:
            f = {k: v["g"] * LN2 / L.tau for k, v in rec.items()}
            b1 = f[(0, 1, 2)] + f[(0, 2, 3)]       # [[a X] d]
            b2 = f[(1, 2, 3)] + f[(0, 1, 3)]       # [a [X d]]
            z = lse([b1, b2])
            dec.append({"logZ_recomp": z, "logZ_parser": r["logZ"], "abs_err": abs(z - r["logZ"]),
                        "post_B1": math.exp(b1 - z), "post_B2": math.exp(b2 - z),
                        "post_parser_B1": r["post"][(0, 2, 3)], "post_parser_B2": r["post"][(0, 1, 3)],
                        "B1_bits": (rec[(0, 1, 2)]["g"] + rec[(0, 2, 3)]["g"]), "B2_bits": (rec[(1, 2, 3)]["g"] + rec[(0, 1, 3)]["g"]),
                        "nodes": {"%d,%d,%d" % k: v for k, v in rec.items()}})
    return lz, sp, dec


def main():
    cell, root = sys.argv[1], sys.argv[2]
    idx = [int(x) for x in sys.argv[3:]]
    P.design_checks()
    Cls = make_instr(ARMS.make_cls(cell, P.Trellis3Seg))
    out = os.path.join(root, cell)
    os.makedirs(out, exist_ok=True)
    for i in idx:
        fn = os.path.join(out, "p%d.json" % i)
        if os.path.exists(fn):
            continue
        t0 = time.time()
        k, lang = P.cell(1, i)
        rng = random.Random(f"g02-1-{i}")
        stream = [list(s) for s in P.strings(1, lang, k) for _ in range(P.iterations(1, k))]
        rng.shuffle(stream)
        tr, un = P.test_strings(1, lang)
        assert all(tuple(s) in {tuple(x) for x in stream} for s in tr) and not any(tuple(s) in {tuple(x) for x in stream} for s in un)
        L = Cls(seed=P.BASE[1] + i, **P.CFG)
        for s in stream:
            L.learn_buf(list(s))
        learn_prob = L.prob
        tp = A34.switch_prob(L, cell)
        # records' L/R facets of stored 3-word chunks (read after learning, before any test parse)
        recs = []
        for r in L.records:
            if r.span[1] - r.span[0] == 3 and r.token is None and r.cnt:
                recs.append({"split": r.split - r.span[0], "L": facet_key(r.cnt.get("L")), "R": facet_key(r.cnt.get("R")),
                             "toks": list(L._ident(r)), "used": r.used})
        itemsA = [("trained", list(t)) for t in tr] + [("untrained", list(t)) for t in un]
        trs = [(a, x, d) for x in XSTAR for a, d in P.deps(1, lang)]
        uns = [(a, x, d) for x in XSTAR for a, d in P.deps(1, 3 - lang)]
        itemsB = [("trained", list(t)) for t in trs] + [("untrained", list(t)) for t in uns]
        res = {"participant": i, "set_size": k, "lang": lang, "cell": cell, "learn_prob": learn_prob,
               "test_prob": L.prob, "switched": tp, "n_records": len(L.records)}
        dec = i in DECOMP
        for name, items in (("trainedX", itemsA), ("Xstar", itemsB)):
            lz, sp, dc = score_items(L, [t for _, t in items], dec)
            res[name] = {"types": [ty for ty, _ in items], "items": [" ".join(t) for _, t in items], "logZ": lz, "span_w": sp}
            if dec:
                res[name]["decomp"] = dc
        if dec:
            res["records3"] = recs
            res["tau"] = L.tau
        res["time_s"] = time.time() - t0
        json.dump(res, open(fn, "w", encoding="utf-8"))
        print(json.dumps({"cell": cell, "p": i, "k": k, "lang": lang, "time_s": round(res["time_s"], 1),
                          "sepX": round(sum(v for ty, v in zip(res["trainedX"]["types"], res["trainedX"]["logZ"]) if ty == "trained") / 6
                                        - sum(v for ty, v in zip(res["trainedX"]["types"], res["trainedX"]["logZ"]) if ty == "untrained") / 6, 5)}), flush=True)


main()

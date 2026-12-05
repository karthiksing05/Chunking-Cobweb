"""R38 (adapted from r240_r35_psych.py; R34 items; read-outs A1 and Am1; plus a parse-time naming pass: L/R facets of the nodes [a X] (0,1,2) and [X d] (1,2,3) per item, all participants, default read-out, trees asserted untouched).
Original R35 doc: G02 Exp 1: per participant ONE retrain per learner (CU-N0, SN-N0, SNp-N0 as R34), then score trained-X and X* items (as R34) under every
applicable test-time read-out: A1 (alpha=1), Am1 (alpha=-1), A001 (alpha=0.01), S (prob=snml; SN trees and SNp trees only).
Read-out swap = set L.alpha, L.prob, L._log_prob (alpha reaches the parser only through self._log_prob(node,x,root,self.alpha) in _gain/_code/_contrast
and the 1318-1349 readouts; other self.alpha uses are in generation/gap-fill code not called by parse). Trees untouched: asserted via
record count + node counts of both trees before/after. Identity: the learner's default read-out reproduces R34 logZ exactly (checked vs the R34 json);
default read-out is scored first AND last (cache-contamination check).
usage: r240_r35_psych.py <cell> <outroot> i1 i2 ... -> <outroot>/<cell>/p<i>.json"""
import json, math, os, random, sys, time
sys.path.insert(0, "src")
sys.path.insert(0, os.path.join("experiments", "v3"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import psych_g02 as P  # noqa: E402
import r240_r32_arms as ARMS  # noqa: E402
import r240_r38_arms as A38  # noqa: E402

XSTAR = ["mosk", "tarlen", "dovit", "brenel"]
R34 = "experiments/v3/results/story_gen/r240/r34/psych"
DEFAULT = {c: "A1" for c in A38.CELLS}
READ = {c: ["A1", "Am1"] for c in A38.CELLS}


def n_nodes(tree):
    st, n = [tree.root], 0
    while st:
        x = st.pop()
        n += 1
        st.extend(x.children)
    return n


def sig(L):
    return {"records": len(L.records), "ctx_nodes": n_nodes(L.ctx), "cnt_nodes": n_nodes(L.cnt),
            "ctx_count": L.ctx.root.count, "cnt_count": L.cnt.root.count}


def set_readout(L, ro):
    from trellis2.trellis3 import log_prob
    if ro == "S":
        L.prob, L._log_prob = "snml", L._log_prob_snml
    else:
        L.prob, L._log_prob = "alpha", log_prob
        L.alpha = {"A1": 1.0, "Am1": -1.0, "A001": 0.01}[ro]


def score(L, items):
    lz = []
    for t in items:
        L._quiet = True
        try:
            r = L.parse(list(t))
        finally:
            L._quiet = False
        lz.append(r["logZ"] / len(t))
    return lz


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
                self._rec[(e.span[0], e.split, e.span[1])] = {
                    "L": facet_key(e.cnt.get("L")) if e.cnt else None, "R": facet_key(e.cnt.get("R")) if e.cnt else None}
            return g
    Instr.__name__ = Arm.__name__
    return Instr


def names(L, items):
    out = []
    for t in items:
        L._quiet = True
        L._rec = {}
        try:
            L.parse(list(t))
        finally:
            L._quiet = False
            rec, L._rec = L._rec, None
        out.append({"ab": rec[(0, 1, 2)], "bc": rec[(1, 2, 3)]})
    return out


def main():
    cell, root = sys.argv[1], sys.argv[2]
    idx = [int(x) for x in sys.argv[3:]]
    P.design_checks()
    Cls = make_instr(A38.make_cls(cell, P.Trellis3Seg))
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
        L = Cls(seed=P.BASE[1] + i, **P.CFG)
        for s in stream:
            L.learn_buf(list(s))
        assert L.prob == ("snml" if DEFAULT[cell] == "S" else "alpha") and L.alpha == 1.0
        sig0 = sig(L)
        trs = [(a, x, d) for x in XSTAR for a, d in P.deps(1, lang)]
        uns = [(a, x, d) for x in XSTAR for a, d in P.deps(1, 3 - lang)]
        sets = {"trainedX": [("trained", list(t)) for t in tr] + [("untrained", list(t)) for t in un],
                "Xstar": [("trained", list(t)) for t in trs] + [("untrained", list(t)) for t in uns]}
        res = {"participant": i, "set_size": k, "lang": lang, "cell": cell, "learn_prob": L.prob, "n_records": len(L.records), "sig": sig0, "readouts": {}}
        order = READ[cell] + [DEFAULT[cell] + "_again"]
        for ro in order:
            set_readout(L, ro.replace("_again", ""))
            r = {}
            for name, items in sets.items():
                r[name] = {"types": [ty for ty, _ in items], "items": [" ".join(t) for _, t in items], "logZ": score(L, [t for _, t in items])}
            res["readouts"][ro] = r
            assert sig(L) == sig0, (ro, sig(L), sig0)   # trees untouched, learning off
        set_readout(L, DEFAULT[cell])
        res["naming"] = {name: {"items": [" ".join(t) for _, t in items], "types": [ty for ty, _ in items], "nodes": names(L, [t for _, t in items])}
                         for name, items in sets.items()}
        assert sig(L) == sig0
        d = DEFAULT[cell]
        diff = float("nan")   # no R34 identity for new arms; repeat check only
        again = max(abs(a - b) for name in ("trainedX", "Xstar") for a, b in zip(res["readouts"][d][name]["logZ"], res["readouts"][d + "_again"][name]["logZ"]))
        res["identity_vs_r34_maxdiff"], res["identity_repeat_maxdiff"] = diff, again
        res["time_s"] = time.time() - t0
        json.dump(res, open(fn, "w", encoding="utf-8"))
        print(json.dumps({"cell": cell, "p": i, "k": k, "id_r34": diff, "id_rep": again, "t": round(res["time_s"], 1)}), flush=True)


main()

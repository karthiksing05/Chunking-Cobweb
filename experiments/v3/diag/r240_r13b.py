"""Round 240 R13b pre-test (registration: r240_concept_chunks.md "R13 spot-check + R13b registration"): what memory stores as a unit.
usage: r240_r13b.py cell <P|Q|R> <g1|g2> <seed> <n>  -> results/story_gen/r240/r13b/<set>_<gr>_s<seed>_n<n>.json
       r240_r13b.py diag <P|Q|R> <g1|g2> <seed> <n>  -> r13b/diag_<set>_...{json,txt}, diagb_...{V.json,brackets.txt}  (cnt share of the parser score, V sizes, bracketings)
       r240_r13b.py agg                              -> r13b/r13b.txt + .json
Settings (all on cfg_w5 with store "best": only the chosen MBR analysis is stored, weight 1; no generators):
  P  Trellis3R233, store best.
  Q  Trellis3R240D (R13 setting C: back-off beta=1 on concept-valued facets only), store best.
  R  Trellis3R233, store best, alpha=-1 (Laplace pseudo-count |alpha| spread over each attribute's values; reaches the parser's
     scoring: Trellis3._gain -> log_prob(node, x, root, self.alpha), so the factor uses (n+1/size)/(count+1) for BOTH trees).
Metrics = r240_r13.py's cell (r240_rep9.cell). Base = r240_rep8 base cells (store posterior). Gold scores only."""
import json
import os
import statistics
import sys

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trellis2.trellis3_r240 as M  # noqa: E402
from trellis2.trellis3_r233 import Trellis3R233  # noqa: E402
from trellis2.trellis3_r240d import Trellis3R240D  # noqa: E402
import r240_rep9 as R9  # noqa: E402
from r240_rep8 import CFG, DEV, GRS, NS  # noqa: E402

OUT = "experiments/v3/results/story_gen/r240/r13b"
BASE = "experiments/v3/results/story_gen/r240/rep8"
SETS = {"P": {"cls": "R233"}, "Q": {"cls": "R240D", "backoff_beta": 1.0, "backoff_on": "concepts"}, "R": {"cls": "R233", "alpha": -1.0}}


def make_learner(st, seed):
    kw = dict(SETS[st])
    c = kw.pop("cls")
    cfg = dict(json.load(open(CFG)), store="best")
    return (Trellis3R240D if c == "R240D" else Trellis3R233)(seed=seed, parse_min_bits=0, **cfg, **kw)


def cell(st, gr, seed, n):
    kw = dict(SETS[st])
    c = kw.pop("cls")
    os.makedirs(OUT, exist_ok=True)
    cfgp = OUT + "/cfg_w5_best.json"
    json.dump(dict(json.load(open(CFG)), store="best"), open(cfgp, "w"))
    R9.CFG, R9.OUT, R9.SETS, R9.DIAG = cfgp, OUT, {st: kw}, {st: kw}   # DIAG fallback: P has empty kw
    M.Trellis3R240 = Trellis3R240D if c == "R240D" else Trellis3R233
    R9.cell(st, gr, seed, n)


def brackets(toks, keys):
    ch = {(i, j): k for i, k, j in keys}

    def b(i, j):
        if j - i == 1:
            return toks[i]
        k = ch.get((i, j))
        if k is None:
            return "(" + " ".join(toks[i:j]) + ")"
        return "[" + b(i, k) + " " + b(k, j) + "]"
    return b(0, len(toks))


def diag(st, gr, seed, n):
    import r240_r13diag as D
    os.makedirs(OUT, exist_ok=True)
    D.OUT = OUT
    D.decompose = lambda L, tree, x: (L._gain(tree, x), 0.0, {})   # valid for every learner: the factor is _gain(cnt) + _gain(ctx)
    holder, cap = {}, {}

    def mk(mode, g, s, nn, golds):
        holder["L"] = make_learner(mode, s)
        return holder["L"]
    D.make = mk
    orig = D.share_prefix

    def sp(rows, t):
        cap.setdefault("rows", rows)
        return orig(rows, t)
    D.share_prefix = sp
    D.run(st, gr, seed, n)
    L = holder["L"]
    V = {"cnt": {a: len(L.cnt.root.av.get(a, {})) for a in L.cnt_attrs},
         "ctx": {a: len(L.ctx.root.av.get(a, {})) for a in L.ctx_attrs},
         "mass": {"cnt_root": L.cnt.root.count, "ctx_root": L.ctx.root.count}, "records": len(L.records)}
    base = "%s/diagb_%s_%s_s%d_n%d" % (OUT, st, gr, seed, n)
    json.dump(V, open(base + ".V.json", "w"), indent=1)
    rows, out, seen = cap.get("rows", []), [], {}
    for r in rows:
        if seen.get(r["cons"], 0) < 2:
            seen[r["cons"]] = seen.get(r["cons"], 0) + 1
            out.append("%s | %s" % (r["cons"], brackets(r["toks"], r["comm"]["keys"])))
    open(base + ".brackets.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")


def agg():
    R, missing = {}, []
    for st in ["base"] + list(SETS):
        for gr in GRS:
            for n in NS:
                for s in DEV:
                    p = ("%s/base_%s_s%d_n%d.json" % (BASE, gr, s, n)) if st == "base" else ("%s/%s_%s_s%d_n%d.json" % (OUT, st, gr, s, n))
                    if os.path.exists(p):
                        R[(st, gr, n, s)] = json.load(open(p))
                    elif st != "base":
                        missing.append(p)
    L = ["R13b pre-test (dev seeds 13/17/19). base = cfg_w5 store posterior (r240_rep8 base cells). missing cells: %d" % len(missing), "",
         "| set | cell | recall (13/17/19) | mean recall | precision | top split | prefix share | R-a k8 | R-b k8 |", "|" + "---|" * 9]
    S = {}
    for st in ["base"] + list(SETS):
        for gr in GRS:
            for n in NS:
                xs = {s: R[(st, gr, n, s)] for s in DEV if (st, gr, n, s) in R}
                if not xs:
                    continue
                m = lambda f: statistics.mean(f(x) for x in xs.values())
                c = {"recall": {s: x["Rc"]["gold_recall"] for s, x in xs.items()}, "mrecall": m(lambda x: x["Rc"]["gold_recall"]),
                     "precision": m(lambda x: x["Rc"]["precision"]), "top": m(lambda x: x["Rc"]["top_split"]),
                     "prefix": m(lambda x: x["Rc"].get("prefix_share", float("nan"))), "Ra8": m(lambda x: x["Ra"]["8"]["confound"]),
                     "Rb8": m(lambda x: x["Rb"]["8"]["purity"])}
                S[(st, gr, n)] = c
                L.append("| %s | %s n=%d | %s | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f |" % (
                    st, gr, n, " / ".join("%.3f" % c["recall"][s] for s in DEV if s in c["recall"]), c["mrecall"], c["precision"], c["top"],
                    c["prefix"], c["Ra8"], c["Rb8"]))
    L += ["", "Health: g1 recall drop vs base <= .03 in every cell. Gate: some setting healthy AND g2 mean recall AND top split above base in BOTH n cells."]
    ok = {}
    for st in SETS:
        if not all((st, gr, n) in S for gr in GRS for n in NS):
            L.append("  %s incomplete" % st)
            continue
        drops = [S[("base", "g1", n)]["recall"][s] - S[(st, "g1", n)]["recall"][s] for n in NS for s in DEV]
        healthy = max(drops) <= 0.03
        better = all(S[(st, "g2", n)]["mrecall"] > S[("base", "g2", n)]["mrecall"] and S[(st, "g2", n)]["top"] > S[("base", "g2", n)]["top"] for n in NS)
        ok[st] = healthy and better
        L.append("  %s max g1 recall drop %.3f (%s); g2 recall/top vs base n125 %.3f/%.3f vs %.3f/%.3f, n1000 %.3f/%.3f vs %.3f/%.3f -> %s" % (
            st, max(drops), "healthy" if healthy else "NOT healthy", S[(st, "g2", 125)]["mrecall"], S[(st, "g2", 125)]["top"],
            S[("base", "g2", 125)]["mrecall"], S[("base", "g2", 125)]["top"], S[(st, "g2", 1000)]["mrecall"], S[(st, "g2", 1000)]["top"],
            S[("base", "g2", 1000)]["mrecall"], S[("base", "g2", 1000)]["top"], "PASS" if ok[st] else "fail"))
    L.append("GATE: %s" % ("PASS (%s)" % ",".join(st for st in ok if ok[st]) if any(ok.values()) else "FAIL"))
    json.dump({"summary": {"|".join(map(str, k)): v for k, v in S.items()}, "pass": ok, "missing": missing}, open(OUT + "/r13b.json", "w"), indent=1)
    open(OUT + "/r13b.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "cell":
        cell(a[2], a[3], int(a[4]), int(a[5]))
    elif a[1] == "diag":
        diag(a[2], a[3], int(a[4]), int(a[5]))
    else:
        agg()

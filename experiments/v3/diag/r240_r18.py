"""Round 240 R18 (registration: r240_concept_chunks.md "R18 registration"): unit / non-unit contrast as the parse factor
(Trellis3R240G), pre-tested first on the K tag stream (r240_r17 tmap "K"; gold tags only build this diagnostic stream), then on words.
usage: r240_r18.py cell <K|W> <A|B|C|smoke> <g1|g2> <seed> <n> -> results/story_gen/r240/r18/<stream>_<set>_<gr>_s<seed>_n<n>.json
       r240_r18.py agg <K|W>                                -> r18/r18_<stream>.txt + .json
Settings: A beta 1, split-uniform prior; B beta 8, split-uniform; C beta 1, uniform-over-trees prior.  cfg_w5 (store forced "ccm").
Bases: K -> r240/r17/K_* (cfg_w5 base learner on K); W -> r240/r16/base_* (cfg_w5 base learner on words).
Metrics as r240_r17 (held-out 300 / training 300 re-parse under the final memory, quiet; committed online); cnt share = sum |content
term| / sum (|content| + |context|) over committed composites of the re-parse (R18 factor terms)."""
import json
import os
import statistics
import sys
import time
from collections import Counter

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r230_grammar as G1  # noqa: E402
import r234_grammar2 as G2  # noqa: E402
from r240_rep8 import CFG, DEV, GRS, NS, tree_metrics  # noqa: E402
from r240_r14 import brackets, construction  # noqa: E402
from r240_r16 import pfx  # noqa: E402
from r240_r17 import tmap  # noqa: E402

OUT = "experiments/v3/results/story_gen/r240/r18"
BASES = {"K": ("experiments/v3/results/story_gen/r240/r17", "K"), "W": ("experiments/v3/results/story_gen/r240/r16", "base")}
SETTINGS = {"A": dict(r18_beta=1.0, r18_prior="split"), "B": dict(r18_beta=8.0, r18_prior="split"),
            "C": dict(r18_beta=1.0, r18_prior="uniform"), "smoke": dict(r18_beta=1.0, r18_prior="split")}
SETS = ("A", "B", "C")


def cell(stream, st, gr, seed, n):
    from trellis2.trellis3_r240g import Trellis3R240G
    if gr == "g2":
        C = G2.load_corpus_full(seed, n)
        train = [list(s) for s, _ in C["train"]][:n]
        gold, TAG = G2.gold, G2.TAG
    else:
        import r233_goldparse as GP
        C = G1.load_corpus(seed, n)
        train = [list(s) for s, _ in C["train"]][:n]
        gold, TAG = GP.gold, G1.TAG
    seen_tr = {tuple(t) for t in train}
    held = [list(t) for t in C["held"] if tuple(t) not in seen_tr and len(t) >= 3][:300]
    trev = [t for t in train[:300] if len(t) >= 3]
    M = (lambda t: [tmap("K", w, TAG) for w in t]) if stream == "K" else (lambda t: list(t))
    cfg = json.load(open(CFG))
    L = Trellis3R240G(seed=seed, parse_min_bits=0, **cfg, **SETTINGS[st])
    assert L.store == "ccm"
    online, cur = {}, {}
    orig = L.parse

    def parse(tokens, *a, **k):
        r = orig(tokens, *a, **k)
        if L._r233_learning:
            cur["c"] = {(i, j) for i, k_, j in r["chosen"]} | {(0, len(tokens))}
        return r
    L.parse = parse
    t0 = time.time()
    for i in range(len(train)):
        cur.clear()
        L.learn(M(train[i]), follows=False)
        online[i] = cur.get("c", {(0, len(train[i]))})
    L.parse = orig
    um = lambda t: sum(t.root.pav.get("const", {}).values())
    res = {"stream": stream, "set": st, "settings": SETTINGS[st], "grammar": gr, "seed": seed, "n": n, "learn_s": round(time.time() - t0),
           "records": len(L.records), "held_n": len(held), "train_eval_n": len(trev),
           "unit_mass": {"cnt": [um(L.cnt), L.cnt.root.count], "ctx": [um(L.ctx), L.ctx.root.count]},
           "expected_cnt_units": sum(max(len(t) - 1, 0) for t in train)}
    ii = sorted(online)
    res["online"] = tree_metrics([train[i] for i in ii], [online[i] for i in ii], gold)
    res["online"]["prefix_share"] = pfx([train[i] for i in ii], [online[i] for i in ii])
    print(json.dumps(res), flush=True)
    L._quiet = True
    for name, evals in (("held", held), ("train", trev)):
        trees, ex, seen = [], [], Counter()
        tc = tx = tp = 0.0
        for toks in evals:
            r = L.parse(M(toks))
            trees.append({(i, j) for i, k, j in r["chosen"]} | {(0, len(toks))})
            for key in r["chosen"]:
                c, x, p = L.r18_terms(r["comps"][key])
                tc, tx, tp = tc + abs(c), tx + abs(x), tp + p
            c = construction(toks)
            if seen[c] < 2:
                seen[c] += 1
                ex.append("%s | %s" % (c, brackets(toks, r["chosen"])))
        d = {"all": tree_metrics(evals, trees, gold), "prefix_share": pfx(evals, trees), "cnt_share": tc / max(tc + tx, 1e-9),
             "abs_cnt_bits": tc, "abs_ctx_bits": tx, "prior_bits": tp}
        for c in ("rc", "with", "at", "plain"):
            q = [i for i, s in enumerate(evals) if construction(s) == c]
            if q:
                d[c] = tree_metrics([evals[i] for i in q], [trees[i] for i in q], gold)
        d["brackets"] = ex
        res[name] = d
    L._quiet = False
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open("%s/%s_%s_%s_s%d_n%d.json" % (OUT, stream, st, gr, seed, n), "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("held", "train", "online")}), flush=True)


def agg(stream):
    bdir, bset = BASES[stream]
    R, missing = {}, []
    sets = SETS if stream == "K" else tuple(s for s in SETS if os.path.exists("%s/W_%s_g2_s13_n125.json" % (OUT, s)) or
                                             os.path.exists("%s/W_%s_g1_s13_n125.json" % (OUT, s)))
    for st in ("base",) + sets:
        for gr in GRS:
            for n in NS:
                for s in DEV:
                    p = ("%s/%s_%s_s%d_n%d.json" % (bdir, bset, gr, s, n)) if st == "base" else ("%s/%s_%s_%s_s%d_n%d.json" % (OUT, stream, st, gr, s, n))
                    if os.path.exists(p):
                        R[(st, gr, n, s)] = json.load(open(p))
                    else:
                        missing.append(p)
    mean = lambda v: statistics.mean(v) if v else float("nan")

    def get(x, which, m):
        d = x[which]
        return {"recall": d["all"]["gold_recall"], "precision": d["all"]["precision"], "top": d["all"]["top_split"],
                "prefix": d["prefix_share"], "cnt": d["cnt_share"]}[m]
    S = {}
    bname = "base-on-K (R17 K)" if stream == "K" else "word base (R16 base)"
    L = ["R18 %s pre-test (dev seeds 13/17/19, mean over seeds; base = %s; cnt share: base = R16/R17 gain share, A-C = R18 term share). missing cells: %d"
         % ("K-stream" if stream == "K" else "word-stream", bname, len(missing)), ""]
    for which, title in (("held", "held-out re-parse (300 held-out sentences, final memory)"), ("train", "training re-parse (first 300 training sentences, final memory)"),
                         ("online", "committed online (last learn of each training sentence)")):
        L += ["### " + title, "", "| set | cell | recall (13/17/19) | mean recall | precision | top split | prefix share | cnt share |", "|" + "---|" * 8]
        for st in ("base",) + sets:
            for gr in GRS:
                for n in NS:
                    xs = {s: R[(st, gr, n, s)] for s in DEV if (st, gr, n, s) in R}
                    if not xs:
                        continue
                    if which == "online":
                        g = lambda x, m: {"recall": x["online"]["gold_recall"], "precision": x["online"]["precision"], "top": x["online"]["top_split"],
                                          "prefix": x["online"].get("prefix_share", float("nan")), "cnt": float("nan")}[m]
                    else:
                        g = lambda x, m, w=which: get(x, w, m)
                    c = {m: mean([g(x, m) for x in xs.values()]) for m in ("recall", "precision", "top", "prefix", "cnt")}
                    c["recs"] = {s: g(x, "recall") for s, x in xs.items()}
                    S[(which, st, gr, n)] = c
                    L.append("| %s | %s n=%d | %s | %.3f | %.3f | %.3f | %.3f | %.3f |" % (
                        st, gr, n, " / ".join("%.3f" % c["recs"][s] for s in DEV if s in c["recs"]), c["recall"], c["precision"], c["top"], c["prefix"], c["cnt"]))
        L.append("")
    L += ["### records, learn seconds, unit mass (content tree unit mass / expected n-1 per sentence; mean over seeds)"]
    for st in sets:
        for gr in GRS:
            for n in NS:
                xs = [R[(st, gr, n, s)] for s in DEV if (st, gr, n, s) in R]
                if xs:
                    L.append("  %s %s n=%d records %.0f learn_s %.0f cnt unit mass %.1f / expected %.1f; cnt root count %.1f" % (
                        st, gr, n, mean([x["records"] for x in xs]), mean([x["learn_s"] for x in xs]), mean([x["unit_mass"]["cnt"][0] for x in xs]),
                        mean([x["expected_cnt_units"] for x in xs]), mean([x["unit_mass"]["cnt"][1] for x in xs])))
    if stream == "K":
        L += ["", "### GATE K: held-out g2 recall AND top split >= base-on-K + .10 in BOTH n cells; g1 held-out recall >= base-on-K - .03 in both n cells"]
        thr_r, thr_t, thr_g1 = 0.10, 0.10, -0.03
    else:
        L += ["", "### GATE W: held-out g2 recall AND top split above word base in BOTH n cells; g1 held-out recall >= base - .03 in both n cells"]
        thr_r, thr_t, thr_g1 = 1e-12, 1e-12, -0.03
    ok = {}
    for st in sets:
        try:
            d = [(S[("held", st, "g2", n)]["recall"] - S[("held", "base", "g2", n)]["recall"], S[("held", st, "g2", n)]["top"] - S[("held", "base", "g2", n)]["top"]) for n in NS]
            g1 = [S[("held", st, "g1", n)]["recall"] - S[("held", "base", "g1", n)]["recall"] for n in NS]
        except KeyError:
            L.append("  %s incomplete" % st)
            continue
        ok[st] = all(r >= thr_r and t >= thr_t for r, t in d) and all(x >= thr_g1 for x in g1)
        L.append("  %s: g2 delta recall / top split n125 %+.3f / %+.3f; n1000 %+.3f / %+.3f; g1 delta recall n125 %+.3f n1000 %+.3f -> %s" % (
            st, d[0][0], d[0][1], d[1][0], d[1][1], g1[0], g1[1], "PASS" if ok[st] else "fail"))
    L.append("GATE %s: %s" % (stream, "PASS (%s)" % ",".join(s for s in ok if ok[s]) if any(ok.values()) else "FAIL"))
    L += ["", "### g2 held-out re-parse by construction (recall; seed mean)"]
    for n in NS:
        for st in ("base",) + sets:
            xs = [R[(st, "g2", n, s)] for s in DEV if (st, "g2", n, s) in R]
            if xs:
                L.append("  n=%-4d %-4s " % (n, st) + " ".join("%s %.3f" % (c, mean([x["held"][c]["gold_recall"] for x in xs if c in x["held"]])) for c in ("rc", "with", "at", "plain")))
    L += ["", "### g2 s13 n=1000 held-out bracketings (final-memory re-parse; words shown; same sentences across arms; [a b] = composite, (..) = unbracketed run)"]
    for st in ("base",) + sets:
        x = R.get((st, "g2", 1000, 13))
        if x:
            L.append("%s:" % st)
            L += ["  " + b for b in x["held"]["brackets"]]
    L += ["", "### g2 s13 n=125 held-out bracketings"]
    for st in ("base",) + sets:
        x = R.get((st, "g2", 125, 13))
        if x:
            L.append("%s:" % st)
            L += ["  " + b for b in x["held"]["brackets"]]
    os.makedirs(OUT, exist_ok=True)
    json.dump({"missing": missing, "gate": ok, "summary": {"|".join(map(str, k)): v for k, v in S.items()}}, open("%s/r18_%s.json" % (OUT, stream), "w"), indent=1)
    open("%s/r18_%s.txt" % (OUT, stream), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1] == "cell":
        cell(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6]))
    else:
        agg(sys.argv[2])

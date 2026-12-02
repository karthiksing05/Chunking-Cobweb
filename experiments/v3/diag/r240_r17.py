"""Round 240 R17 (registration: r240_concept_chunks.md "R17 registration"): DIAGNOSTIC CEILING, gold used only to probe.  Learner Trellis3R233 + cfg_w5
UNCHANGED (as r240_r16 base); every training / held-out sentence is mapped token-by-token to gold tags BEFORE learning and parsing.  Gold spans are
positional, so scoring reuses r240_r16/r240_rep8 code on the ORIGINAL word sentences (gold(s) is keyed by words).
usage: r240_r17.py cell <base|K|K2> <g1|g2> <seed> <n>  -> results/story_gen/r240/r17/<set>_<gr>_s<seed>_n<n>.json
       r240_r17.py agg                                  -> r17/r17_result.txt + .json  (base arm = R16 base files; the 'base' cell here is only the identity sanity)
Mapping (markers = function words with / at / that (g2), to / in (g1), kept as themselves; TAG alone would merge with/at/to/in into IN):
  K : content words and determiners -> G.TAG (NN, VB, JJ, DT).
  K2: nouns -> NN (singular) / NNS (plural, LEX number 'pl', the -s forms); verbs -> VBZ (singular -s form, LEX number 'sg') / VBP (plural = base form);
      adjectives -> JJ; determiners kept as the words a / some / the (they carry number: a=sg, some=pl, the=either); markers kept.
  Number comes from G.LEX[w] = (cat, base, num) of r230_grammar (shared by r234_grammar2)."""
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

OUT = "experiments/v3/results/story_gen/r240/r17"
R16 = "experiments/v3/results/story_gen/r240/r16"
SETS = ("K", "K2")
MARK = {"with", "at", "that", "to", "in"}


def tmap(st, w, TAG):
    if st == "base" or w in MARK:
        return w
    if st == "K":
        return TAG[w]
    e = G1.LEX[w]
    if e[0] == "n":
        return "NNS" if e[2] == "pl" else "NN"
    if e[0] == "v":
        return "VBP" if e[2] == "pl" else "VBZ"
    if e[0] == "det":
        return w
    return TAG[w]


def cell(st, gr, seed, n):
    from trellis2.trellis3_r233 import Trellis3R233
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
    M = lambda t: [tmap(st, w, TAG) for w in t]
    L = Trellis3R233(seed=seed, parse_min_bits=0, **json.load(open(CFG)))
    online = {}
    cur = {}
    orig = L.parse

    def parse(tokens, *a, **k):
        r = orig(tokens, *a, **k)
        if L._r233_learning:
            cur["c"] = {(i, j) for i, k_, j in r["chosen"]} | {(0, len(tokens))}
        return r
    L.parse = parse
    order = list(range(len(train)))
    t0 = time.time()
    for i in order:
        a0 = len(L.records)
        cur.clear()
        L.learn(M(train[i]), follows=False)
        online[i] = cur.get("c", {(0, len(train[i]))})
    L.parse = orig
    res = {"set": st, "example": [(" ".join(t), " ".join(M(t))) for t in held[:3]], "grammar": gr, "seed": seed, "n": n, "learn_s": round(time.time() - t0), "records": len(L.records),
           "learn_calls": len(order), "held_n": len(held), "train_eval_n": len(trev)}
    ii = sorted(online)
    res["online"] = tree_metrics([train[i] for i in ii], [online[i] for i in ii], gold)
    res["online"]["prefix_share"] = pfx([train[i] for i in ii], [online[i] for i in ii])
    print(json.dumps(res), flush=True)
    # final-memory quiet re-parses
    L._quiet = True
    for name, evals in (("held", held), ("train", trev)):
        trees, cnts, ctxs, ex, seen = [], 0.0, 0.0, [], Counter()
        for toks in evals:
            r = L.parse(M(toks))
            trees.append({(i, j) for i, k, j in r["chosen"]} | {(0, len(toks))})
            for key in r["chosen"]:
                e = r["comps"][key]
                cnts += L._gain(L.cnt, e.cnt)
                ctxs += L._gain(L.ctx, e.ctx)
            c = construction(toks)
            if seen[c] < 2:
                seen[c] += 1
                ex.append("%s | %s" % (c, brackets(toks, r["chosen"])))
        d = {"all": tree_metrics(evals, trees, gold), "prefix_share": pfx(evals, trees), "cnt_share": cnts / max(cnts + ctxs, 1e-9),
             "cnt_bits": cnts, "ctx_bits": ctxs}
        for c in ("rc", "with", "at", "plain"):
            q = [i for i, s in enumerate(evals) if construction(s) == c]
            if q:
                d[c] = tree_metrics([evals[i] for i in q], [trees[i] for i in q], gold)
        d["brackets"] = ex
        res[name] = d
    L._quiet = False
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open("%s/%s_%s_s%d_n%d.json" % (OUT, st, gr, seed, n), "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("held", "train", "online")}), flush=True)




def agg():
    R, missing = {}, []
    for st in ("base",) + SETS:
        for gr in GRS:
            for n in NS:
                for s in DEV:
                    p = "%s/%s_%s_s%d_n%d.json" % (R16 if st == "base" else OUT, st, gr, s, n)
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
    L = ["R17 result (dev seeds 13/17/19, mean over seeds; base = R16 base files). missing cells: %d" % len(missing), ""]
    for which, title in (("held", "held-out re-parse (300 held-out sentences, final memory)"), ("train", "training re-parse (first 300 training sentences, final memory)")):
        L += ["### " + title, "", "| set | cell | recall (13/17/19) | mean recall | precision | top split | prefix share | cnt share |", "|" + "---|" * 8]
        for st in ("base",) + SETS:
            for gr in GRS:
                for n in NS:
                    xs = {s: R[(st, gr, n, s)] for s in DEV if (st, gr, n, s) in R}
                    if not xs:
                        continue
                    c = {m: mean([get(x, which, m) for x in xs.values()]) for m in ("recall", "precision", "top", "prefix", "cnt")}
                    c["recs"] = {s: get(x, which, "recall") for s, x in xs.items()}
                    S[(which, st, gr, n)] = c
                    L.append("| %s | %s n=%d | %s | %.3f | %.3f | %.3f | %.3f | %.3f |" % (
                        st, gr, n, " / ".join("%.3f" % c["recs"][s] for s in DEV if s in c["recs"]), c["recall"], c["precision"], c["top"], c["prefix"], c["cnt"]))
        L.append("")
    L += ["### identity sanity (R17 base cell = identity map, g2 s13 n=1000, vs R16 base)"]
    p = OUT + "/base_g2_s13_n1000.json"
    if os.path.exists(p) and ("base", "g2", 1000, 13) in R:
        a, b = json.load(open(p)), R[("base", "g2", 1000, 13)]
        L.append("R17 base held %s | R16 base held %s | records %s vs %s" % (json.dumps(a["held"]["all"]), json.dumps(b["held"]["all"]), a["records"], b["records"]))
        L.append("IDENTICAL: %s" % (a["held"]["all"] == b["held"]["all"] and a["records"] == b["records"]))
    else:
        L.append("not run")
    L += ["", "### registered reading: K (or K2) raises held-out g2 recall AND top split above base by >= .10 in BOTH n cells (seed mean)"]
    ok = {}
    for st in SETS:
        try:
            d = [(S[("held", st, "g2", n)]["recall"] - S[("held", "base", "g2", n)]["recall"], S[("held", st, "g2", n)]["top"] - S[("held", "base", "g2", n)]["top"]) for n in NS]
        except KeyError:
            L.append("  %s incomplete" % st)
            continue
        ok[st] = all(r >= 0.10 and t >= 0.10 for r, t in d)
        L.append("  %s: delta recall / top split n125 %+.3f / %+.3f; n1000 %+.3f / %+.3f -> %s" % (st, d[0][0], d[0][1], d[1][0], d[1][1], "PASS" if ok[st] else "fail"))
    L.append("READING: %s" % ("circle breaks from the kinds side (%s) -> next = unsupervised kind induction feeding the parser" % ",".join(s for s in ok if ok[s])
                             if any(ok.values()) else "NOT met -> parse objective at fault regardless of kinds -> next targets the objective"))
    for gr in ("g2", "g1"):
        L += ["", "### %s held-out re-parse by construction (recall; seed mean)" % gr] if gr == "g2" else []
        if gr == "g2":
            for n in NS:
                for st in ("base",) + SETS:
                    xs = [R[(st, "g2", n, s)] for s in DEV if (st, "g2", n, s) in R]
                    if xs:
                        L.append("  n=%-4d %-4s " % (n, st) + " ".join("%s %.3f" % (c, mean([x["held"][c]["gold_recall"] for x in xs if c in x["held"]])) for c in ("rc", "with", "at", "plain")))
    L += ["", "### three mapped sentences (g2 s13 n=1000 held-out: word | K | K2)"]
    exs = {st: R[(st, "g2", 1000, 13)].get("example", []) for st in SETS if (st, "g2", 1000, 13) in R}
    if len(exs) == 2:
        for (w, k), (_, k2) in zip(exs["K"], exs["K2"]):
            L += ["  " + w, "  K : " + k, "  K2: " + k2]
    L += ["", "### g2 s13 n=1000 held-out bracketings (final-memory re-parse; words shown; same sentences across arms; [a b] = composite, (..) = unbracketed run)"]
    for st in ("base",) + SETS:
        x = R.get((st, "g2", 1000, 13))
        if x:
            L.append("%s:" % st)
            L += ["  " + b for b in x["held"]["brackets"]]
    json.dump({"missing": missing, "reading": ok, "summary": {"|".join(map(str, k)): v for k, v in S.items()}}, open(OUT + "/r17_result.json", "w"), indent=1)
    open(OUT + "/r17_result.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1] == "cell":
        cell(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    else:
        agg()

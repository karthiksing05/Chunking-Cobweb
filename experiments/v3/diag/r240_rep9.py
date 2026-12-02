"""Round 240 R9 pre-test (registration: r240_concept_chunks.md "R9 registration"): representation metrics of the R9 learner
(src/trellis2/trellis3_r240.py, Trellis3R240 = Trellis3R233 + role facet + alternation), no generators.
usage: r240_rep9.py cell <set> <g1|g2> <seed> <n>   -> results/story_gen/r240/rep9/<set>_<gr>_s<seed>_n<n>.json
       r240_rep9.py agg                            -> results/story_gen/r240/rep9/rep9.txt + .json
Metrics and learner construction exactly as r240_rep8.py (R-a, R-b at k_c = 2/8/32 over committed word records with R5 count names;
committed-tree gold recall / precision / top split), learner Trellis3R240(seed, parse_min_bits=0, **cfg_w5, **SETS[set]), one pass of
learn(follows=False).  Added (report only): Agr / Mix (verb-number agreement within classes, as r240_rep9c), share of "with" / "at" /
"that" records in main-verb classes, share of committed composites starting at word 0 (prefix chains), learner stats.
The cfg_w5 baseline is r240_rep8's "base" cells (same code path, Trellis3R233)."""
import json
import os
import statistics
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r230_grammar as G1  # noqa: E402
import r234_grammar2 as G2  # noqa: E402
from r240_rep8 import CFG, KCS, DEV, GRS, NS, is_verb, mv_index, path_of, committed, tree_metrics  # noqa: E402

OUT = "experiments/v3/results/story_gen/r240/rep9"
BASE = "experiments/v3/results/story_gen/r240/rep8"
SETS = {   # dev grid, stated in the registration before any run
    "A": {"role_rounds": 1, "role_refresh": True, "role_sib": False},
    "B": {"role_rounds": 2, "role_refresh": True, "role_sib": False},
    "C": {"role_rounds": 1, "role_refresh": True, "role_sib": True},
    "D": {"role_rounds": 0, "role_refresh": True, "role_sib": False},
}

# post-gate diagnostics (not candidates; not in selection): learning on FORCED GOLD trees (Trellis3R233 force="gold"), R9 roles
# from the gold analysis (Gr: role_rounds=0, role_refresh) vs the cfg_w5 learner forced to the same trees (G0, no role facet).
DIAG = {"Gr": {"role_rounds": 0, "role_refresh": True, "role_sib": False, "force": "gold"}, "G0": {"force": "gold", "_base": True}}


def cell(st, gr, seed, n):
    from trellis2.trellis3_r240 import Trellis3R240
    import r240_cgen3 as R3
    FILL = R3.FILL
    cfg = json.load(open(CFG))
    if gr == "g2":
        train = [s for s, _ in G2.load_corpus_full(seed, n)["train"]][:n]
        gold, TAG = G2.gold, G2.TAG
    else:
        import r233_goldparse as GP
        train = [s for s, _ in G1.load_corpus(seed, n)["train"]][:n]
        gold, TAG = GP.gold, G1.TAG
    t0 = time.time()
    kw = dict(SETS.get(st) or DIAG[st])
    if kw.get("force"):
        kw["force_gold"] = gold
    if kw.pop("_base", False):
        from trellis2.trellis3_r233 import Trellis3R233
        L = Trellis3R233(seed=seed, parse_min_bits=0, **cfg, **kw)
    else:
        L = Trellis3R240(seed=seed, parse_min_bits=0, **cfg, **kw)
    EXP = []
    for s in train:
        a0 = len(L.records)
        L.learn(s, follows=False)
        EXP.append((list(s), a0, len(L.records)))
    res = {"set": st, "settings": {k: v for k, v in (SETS.get(st) or DIAG[st]).items()}, "grammar": gr, "seed": seed, "n": n, "learn_s": round(time.time() - t0),
           "records": len(L.records), "stats": {k: v for k, v in dict(L.stats).items() if isinstance(v, (int, float))}}
    print(json.dumps(res), flush=True)
    cw = defaultdict(set)
    words, comm = [], []
    for toks, a0, a1 in EXP:
        m = mv_index(toks)
        cs = []
        for e in L.records[a0:a1]:
            kind = committed(e, FILL)
            if kind is None or e.leaf is None:
                continue
            if kind == "w":
                for nd in path_of(e.leaf):
                    cw[nd.id].add(e.token)
                i = e.span[0]
                words.append((e, "MV" if i == m else ("verb" if is_verb(e.token) else "non")))
            elif e.token is None:
                y = tuple(toks[e.span[0]:e.span[1]])
                for nd in path_of(e.leaf):
                    cw[nd.id].add(y)
                cs.append(e)
        comm.append(cs)
    res["word_records"] = len(words)
    memo = {}

    def cname(e, k):
        key = (e.leaf.id, k)
        r = memo.get(key)
        if r is None:
            p = path_of(e.leaf)
            r = next((nd for nd in p if len(cw.get(nd.id, ())) >= k), p[-1]).id
            memo[key] = r
        return r
    allw = Counter(e.token for e, _ in words)
    res["Ra"], res["Rb"], res["Agr"] = {}, {}, {}
    for k in KCS:
        role, tags, num = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
        for e, r in words:
            c = cname(e, k)
            role[c][r if r != "non" else "non:" + e.token] += 1
            tags[c][TAG[e.token]] += 1
            if is_verb(e.token):
                num[c][G1.LEX[e.token][2]] += 1
        mvc = [c for c in role.values() if c["MV"]]
        tot = sum(sum(c.values()) for c in mvc)
        nonw = Counter()
        for c in mvc:
            for kk, v in c.items():
                if kk.startswith("non:"):
                    nonw[kk[4:]] += v
        kinds = Counter()
        for w, v in nonw.items():
            kinds[w if w in ("with", "that", "at") else TAG[w]] += v
        non = sum(nonw.values())
        res["Ra"][str(k)] = {"confound": non / max(tot, 1), "classes": len(role), "classes_holding_MV": len(mvc), "words_in_them": tot,
                             "non_verbs": non, "kinds": dict(kinds.most_common()), "top_words": dict(nonw.most_common(15)),
                             "with_in_MV": nonw.get("with", 0) / max(allw.get("with", 0), 1),
                             "at_in_MV": nonw.get("at", 0) / max(allw.get("at", 0), 1),
                             "that_in_MV": nonw.get("that", 0) / max(allw.get("that", 0), 1)}
        mass = sum(sum(c.values()) for c in tags.values())
        res["Rb"][str(k)] = {"purity": sum(max(c.values()) for c in tags.values()) / max(mass, 1), "classes": len(tags)}
        vm = sum(sum(c.values()) for c in num.values())
        res["Agr"][str(k)] = {"agr": sum(max(c.values()) for c in num.values()) / max(vm, 1),
                              "mix": sum(sum(c.values()) for c in num.values() if len(c) > 1) / max(vm, 1)}
    res["Rc"] = tree_metrics(train, [{e.span for e in cs} for cs in comm], gold)
    res["Rc"]["not_full_tree"] = sum(1 for toks, cs in zip(train, comm) if len(cs) != len(toks) - 1)
    res["Rc"]["prefix_share"] = sum(1 for toks, cs in zip(train, comm) for e in cs if e.span[0] == 0 and e.span[1] < len(toks)) / \
        max(sum(1 for toks, cs in zip(train, comm) for e in cs if e.span[1] - e.span[0] < len(toks)), 1)
    print(json.dumps({k: res[k] for k in ("Ra", "Rb", "Agr", "Rc")}), flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open("%s/%s_%s_s%d_n%d.json" % (OUT, st, gr, seed, n), "w"), indent=1)


def agg():
    def mean(xs):
        xs = [x for x in xs if x is not None]
        return statistics.mean(xs) if xs else float("nan")
    R, missing = {}, []
    for st in ["base"] + list(SETS) + list(DIAG):
        for gr in GRS:
            for n in NS:
                for s in DEV:
                    p = ("%s/base_%s_s%d_n%d.json" % (BASE, gr, s, n)) if st == "base" else ("%s/%s_%s_s%d_n%d.json" % (OUT, st, gr, s, n))
                    if os.path.exists(p):
                        R[(st, gr, n, s)] = json.load(open(p))
                    elif st in SETS:
                        missing.append(p)
    L = ["R9 pre-test (dev seeds 13/17/19, mean over seeds). base = cfg_w5 (r240_rep8 base cells). missing cells: %d" % len(missing), "",
         "| set | cell | seeds | R-a k2 | R-a k8 | R-a k32 | R-b k2 | R-b k8 | R-b k32 | recall | precision | top split | with in MV k8 | Agr k2 | learn s |",
         "|" + "---|" * 15]
    summ = {}
    for st in ["base"] + list(SETS) + list(DIAG):
        for gr in GRS:
            for n in NS:
                xs = [R[(st, gr, n, s)] for s in DEV if (st, gr, n, s) in R]
                if not xs:
                    continue
                c = {"seeds": len(xs)}
                for k in KCS:
                    c["Ra%d" % k] = mean([x["Ra"][str(k)]["confound"] for x in xs])
                    c["Rb%d" % k] = mean([x["Rb"][str(k)]["purity"] for x in xs])
                for m in ("gold_recall", "precision", "top_split"):
                    c[m] = mean([x["Rc"][m] for x in xs])
                c["prefix"] = mean([x["Rc"].get("prefix_share") for x in xs])
                c["with8"] = mean([x["Ra"]["8"].get("with_in_MV") for x in xs])
                c["agr2"] = mean([x.get("Agr", {}).get("2", {}).get("agr") for x in xs])
                c["learn_s"] = mean([x.get("learn_s") for x in xs])
                summ[(st, gr, n)] = c
                L.append("| %s | %s n=%d | %d | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.0f |" % (
                    st, gr, n, c["seeds"], c["Ra2"], c["Ra8"], c["Ra32"], c["Rb2"], c["Rb8"], c["Rb32"], c["gold_recall"], c["precision"],
                    c["top_split"], c["with8"], c["agr2"], c["learn_s"]))
    L += ["", "Selection: lowest g2 mean R-a k_c=8 (n=125/1000) among settings whose g1 gold recall falls by <= .03 vs base in both n cells.",
          "Gate: chosen g2 mean R-a k_c=8 <= .329."]
    ok = {}
    for st in SETS:
        if not all((st, gr, n) in summ for gr in GRS for n in NS):
            L.append("  %s incomplete" % st)
            continue
        drops = [summ[("base", "g1", n)]["gold_recall"] - summ[(st, "g1", n)]["gold_recall"] for n in NS]
        ra = mean([summ[(st, "g2", n)]["Ra8"] for n in NS])
        ok[st] = (all(d <= 0.03 for d in drops), ra)
        L.append("  %s g1 recall drop %s | g2 mean R-a k8 %.3f | %s" % (st, " / ".join("%.3f" % d for d in drops), ra,
                                                                     "eligible" if ok[st][0] else "NOT eligible"))
    el = [st for st in ok if ok[st][0]]
    ch = min(el, key=lambda st: ok[st][1]) if el else None
    if ch:
        L.append("chosen: %s (g2 mean R-a k8 %.3f; base %.3f) -> gate %s" % (ch, ok[ch][1], mean([summ[("base", "g2", n)]["Ra8"] for n in NS]),
                                                                       "PASS" if ok[ch][1] <= 0.329 else "FAIL"))
    else:
        L.append("no eligible setting -> gate FAIL")
    L += ["", "Residual non-verbs in main-verb classes, g2 n=1000, k_c=8, summed over dev seeds:"]
    for st in ["base"] + list(SETS):
        kinds = Counter()
        for s in DEV:
            x = R.get((st, "g2", 1000, s))
            if x:
                kinds.update(x["Ra"]["8"]["kinds"])
        L.append("  %-4s %s" % (st, dict(kinds.most_common(8))))
    L += ["", "Prefix share (committed composites below the sentence that start at word 0), mean:"]
    for st in ["base"] + list(SETS):
        L.append("  %-4s %s" % (st, " | ".join("%s n=%d %.3f" % (gr, n, summ[(st, gr, n)]["prefix"]) for gr in GRS for n in NS
                                             if (st, gr, n) in summ and summ[(st, gr, n)]["prefix"] == summ[(st, gr, n)]["prefix"])))
    os.makedirs(OUT, exist_ok=True)
    json.dump({"summary": {"|".join(map(str, k)): v for k, v in summ.items()}, "chosen": ch, "missing": missing},
              open(OUT + "/rep9.json", "w"), indent=1)
    open(OUT + "/rep9.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1] == "cell":
        cell(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    else:
        agg()

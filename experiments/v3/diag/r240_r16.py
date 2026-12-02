"""Round 240 R16 (registration: r240_concept_chunks.md "R15 spot-check + USER DECISION + R16 registration"): curriculum ORDER of the same
training sentences; learner Trellis3R233 + cfg_w5 UNCHANGED (as r240_rep8.py base).  Gold trees score only.
usage: r240_r16.py cell <base|L1|L2|L3> <g1|g2> <seed> <n>  -> results/story_gen/r240/r16/<set>_<gr>_s<seed>_n<n>.json
       r240_r16.py agg                                       -> r16/r16_result.txt + .json
Settings (order of learn() calls; length = raw token count):
  base original order | L1 all sorted by length ascending (stable) | L2 pass 1 over length<=5 (original order), pass 2 over all (original order)
  | L3 L1 then one more pass over all in original order.
Evaluation (fair across orders), under the FINAL memory, quiet re-parse (nothing stored): (i) the first 300 training sentences (original order,
length>=3), (ii) 300 held-out sentences = first 300 of corpus['held'] not in the training stream (length>=3), seed-specific, same for every setting.
Metrics: gold recall / precision / top split / prefix share; committed online (parse during learning; the LAST time each distinct training
sentence was learned, so L2/L3 report their final pass); cnt share of the parser score (r240_r13diag: factor = _gain(cnt)+_gain(ctx); share =
sum over committed composites of cnt gain / (cnt+ctx gain), re-parse of the held-out set); R-a / R-b at k_c = 2/8/32 (r240_rep8 definitions, over all
committed word records of every learn call).  identity: base online + rep8 Rc."""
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
from r240_rep8 import CFG, DEV, GRS, NS, KCS, tree_metrics, committed, path_of, is_verb, mv_index  # noqa: E402
from r240_r14 import brackets, construction  # noqa: E402

OUT = "experiments/v3/results/story_gen/r240/r16"
BASE = "experiments/v3/results/story_gen/r240/rep8"
SETS = ("base", "L1", "L2", "L3")


def order_of(st, train):
    idx = list(range(len(train)))
    by_len = sorted(idx, key=lambda i: (len(train[i]), i))
    if st == "base":
        return idx
    if st == "L1":
        return by_len
    if st == "L2":
        return [i for i in idx if len(train[i]) <= 5] + idx
    if st == "L3":
        return by_len + idx
    raise ValueError(st)


def pfx(sents, sps):
    a = b = 0
    for toks, s in zip(sents, sps):
        for (i, j) in s:
            if (i, j) != (0, len(toks)):
                b += 1
                a += i == 0
    return a / max(b, 1)


def cell(st, gr, seed, n):
    from trellis2.trellis3_r233 import Trellis3R233
    import r240_cgen3 as R3
    FILL = R3.FILL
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
    order = order_of(st, train)
    t0 = time.time()
    EXP = []
    for i in order:
        a0 = len(L.records)
        cur.clear()
        L.learn(train[i], follows=False)
        online[i] = cur.get("c", {(0, len(train[i]))})
        EXP.append((train[i], a0, len(L.records)))
    L.parse = orig
    res = {"set": st, "grammar": gr, "seed": seed, "n": n, "learn_s": round(time.time() - t0), "records": len(L.records),
           "learn_calls": len(order), "held_n": len(held), "train_eval_n": len(trev)}
    ii = sorted(online)
    res["online"] = tree_metrics([train[i] for i in ii], [online[i] for i in ii], gold)
    res["online"]["prefix_share"] = pfx([train[i] for i in ii], [online[i] for i in ii])
    print(json.dumps(res), flush=True)
    # R-a / R-b over committed word records of all learn calls (r240_rep8.cell)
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
                words.append((e, "MV" if e.span[0] == m else ("verb" if is_verb(e.token) else "non")))
            elif e.token is None:
                y = tuple(toks[e.span[0]:e.span[1]])
                for nd in path_of(e.leaf):
                    cw[nd.id].add(y)
                cs.append(e)
        comm.append(cs)
    memo = {}

    def cname(e, k):
        key = (e.leaf.id, k)
        r = memo.get(key)
        if r is None:
            p = path_of(e.leaf)
            r = next((nd for nd in p if len(cw.get(nd.id, ())) >= k), p[-1]).id
            memo[key] = r
        return r
    res["Ra"], res["Rb"] = {}, {}
    for k in KCS:
        role, tags = defaultdict(Counter), defaultdict(Counter)
        for e, r in words:
            c = cname(e, k)
            role[c][r if r != "non" else "non:" + e.token] += 1
            tags[c][TAG[e.token]] += 1
        mvc = [c for c in role.values() if c["MV"]]
        tot = sum(sum(c.values()) for c in mvc)
        non = sum(v for c in mvc for kk, v in c.items() if kk.startswith("non:"))
        res["Ra"][str(k)] = {"confound": non / max(tot, 1), "classes": len(role), "classes_holding_MV": len(mvc)}
        mass = sum(sum(c.values()) for c in tags.values())
        res["Rb"][str(k)] = {"purity": sum(max(c.values()) for c in tags.values()) / max(mass, 1)}
    # identity helper: records-based committed metrics of the last-learned order (rep8 style) -- only meaningful for base
    if st == "base":
        res["Rc_rep8style"] = tree_metrics(train, [{e.span for e in cs} for cs in comm], gold)
        bp = "%s/base_%s_s%d_n%d.json" % (BASE, gr, seed, n)
        if os.path.exists(bp):
            b = json.load(open(bp))
            res["rep8_base_Rc"], res["rep8_base_records"] = b["Rc"], b.get("records")
    # final-memory quiet re-parses
    L._quiet = True
    for name, evals in (("held", held), ("train", trev)):
        trees, cnts, ctxs, ex, seen = [], 0.0, 0.0, [], Counter()
        for toks in evals:
            r = L.parse(toks)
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
    for st in SETS:
        for gr in GRS:
            for n in NS:
                for s in DEV:
                    p = "%s/%s_%s_s%d_n%d.json" % (OUT, st, gr, s, n)
                    if os.path.exists(p):
                        R[(st, gr, n, s)] = json.load(open(p))
                    else:
                        missing.append(p)
    mean = lambda v: statistics.mean(v) if v else float("nan")
    S = {}

    def get(x, which, m):
        if which == "online":
            return x["online"][{"recall": "gold_recall", "precision": "precision", "top": "top_split", "prefix": "prefix_share"}[m]]
        d = x[which]
        return {"recall": d["all"]["gold_recall"], "precision": d["all"]["precision"], "top": d["all"]["top_split"],
                "prefix": d["prefix_share"], "cnt": d["cnt_share"]}[m]
    L = ["R16 result (dev seeds 13/17/19, mean over seeds; base = original order through the same driver). missing cells: %d" % len(missing), ""]
    for which, title in (("held", "held-out re-parse (300 held-out sentences, final memory)"), ("train", "training re-parse (first 300 training sentences, final memory)"),
                         ("online", "committed online (last learn of each training sentence)")):
        L += ["### " + title, "", "| set | cell | recall (13/17/19) | mean recall | precision | top split | prefix share |" + (" cnt share |" if which != "online" else ""),
              "|" + "---|" * (8 if which != "online" else 7)]
        for st in SETS:
            for gr in GRS:
                for n in NS:
                    xs = {s: R[(st, gr, n, s)] for s in DEV if (st, gr, n, s) in R}
                    if not xs:
                        continue
                    c = {m: mean([get(x, which, m) for x in xs.values()]) for m in ("recall", "precision", "top", "prefix")}
                    if which != "online":
                        c["cnt"] = mean([get(x, which, "cnt") for x in xs.values()])
                    c["recs"] = {s: get(x, which, "recall") for s, x in xs.items()}
                    S[(which, st, gr, n)] = c
                    L.append("| %s | %s n=%d | %s | %.3f | %.3f | %.3f | %.3f |%s" % (
                        st, gr, n, " / ".join("%.3f" % c["recs"][s] for s in DEV if s in c["recs"]), c["recall"], c["precision"], c["top"], c["prefix"],
                        (" %.3f |" % c["cnt"]) if which != "online" else ""))
        L.append("")
    L += ["### R-a (confound, non-verb share in main-verb classes) / R-b (purity), mean over seeds, with records and learn calls", "",
          "| set | cell | R-a k2 | R-a k8 | R-a k32 | R-b k8 | records | learn calls |", "|" + "---|" * 8]
    RA = {}
    for st in SETS:
        for gr in GRS:
            for n in NS:
                xs = [R[(st, gr, n, s)] for s in DEV if (st, gr, n, s) in R]
                if xs:
                    RA[(st, gr, n)] = mean([x["Ra"]["8"]["confound"] for x in xs])
                    L.append("| %s | %s n=%d | %.3f | %.3f | %.3f | %.3f | %.0f | %.0f |" % (
                        st, gr, n, mean([x["Ra"]["2"]["confound"] for x in xs]), RA[(st, gr, n)], mean([x["Ra"]["32"]["confound"] for x in xs]),
                        mean([x["Rb"]["8"]["purity"] for x in xs]), mean([x["records"] for x in xs]), mean([x["learn_calls"] for x in xs])))
    L += ["", "### identity check (base, g2 s13 n=1000; registered: rep8 recall .5117, top split .396)"]
    x = R.get(("base", "g2", 1000, 13))
    if x:
        L.append("driver online %s | driver records-style Rc %s | rep8 base Rc %s | records %s vs rep8 %s" % (
            json.dumps(x["online"]), json.dumps(x.get("Rc_rep8style")), json.dumps(x.get("rep8_base_Rc")), x["records"], x.get("rep8_base_records")))
    L += ["", "### gate: some setting, on the HELD-OUT re-parse, raises g2 recall AND top split above base in both n cells (seed mean) and keeps g1 recall within .03 of base in every cell"]
    ok = {}
    for st in SETS[1:]:
        try:
            better = all(S[("held", st, "g2", n)]["recall"] > S[("held", "base", "g2", n)]["recall"] and S[("held", st, "g2", n)]["top"] > S[("held", "base", "g2", n)]["top"] for n in NS)
            drops = [S[("held", "base", "g1", n)]["recall"] - S[("held", st, "g1", n)]["recall"] for n in NS]
            healthy = max(drops) <= 0.03
        except KeyError:
            L.append("  %s incomplete" % st)
            continue
        ok[st] = better and healthy
        L.append("  %s: g2 recall/top n125 %.3f/%.3f vs %.3f/%.3f; n1000 %.3f/%.3f vs %.3f/%.3f; g1 recall drop n125 %.3f n1000 %.3f -> %s" % (
            st, S[("held", st, "g2", 125)]["recall"], S[("held", st, "g2", 125)]["top"], S[("held", "base", "g2", 125)]["recall"], S[("held", "base", "g2", 125)]["top"],
            S[("held", st, "g2", 1000)]["recall"], S[("held", st, "g2", 1000)]["top"], S[("held", "base", "g2", 1000)]["recall"], S[("held", "base", "g2", 1000)]["top"],
            drops[0], drops[1], "PASS" if ok[st] else "fail"))
    L.append("GATE: %s" % ("PASS (%s)" % ",".join(s for s in ok if ok[s]) if any(ok.values()) else "FAIL"))
    L += ["", "### g2 held-out re-parse by construction (recall; seed mean), n=1000"]
    for st in SETS:
        xs = [R[(st, "g2", 1000, s)] for s in DEV if (st, "g2", 1000, s) in R]
        if xs:
            L.append("  %-4s " % st + " ".join("%s %.3f" % (c, mean([x["held"][c]["gold_recall"] for x in xs if c in x["held"]])) for c in ("rc", "with", "at", "plain")))
    L += ["", "### g2 s13 n=1000 held-out bracketings (final-memory re-parse; same sentences across settings; [a b] = composite, (..) = unbracketed run)"]
    for st in SETS:
        x = R.get((st, "g2", 1000, 13))
        if x:
            L.append("%s:" % st)
            L += ["  " + b for b in x["held"]["brackets"]]
    json.dump({"missing": missing, "gate": ok, "summary": {"|".join(map(str, k)): v for k, v in S.items()}}, open(OUT + "/r16_result.json", "w"), indent=1)
    open(OUT + "/r16_result.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1] == "cell":
        cell(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    else:
        agg()

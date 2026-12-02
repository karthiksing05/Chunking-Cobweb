"""Round 240 R8 step A (registration: r240_concept_chunks.md "R8 registration"): does an EXISTING learner option that puts type-level
information into a word's own description remove the verb / "with" / "that" / "at" confound of the context classes?
usage: r240_rep8.py cell <cand> <g1|g2> <seed> <n>      -> results/story_gen/r240/rep8/<cand>_<gr>_s<seed>_n<n>.json
       r240_rep8.py agg                                 -> results/story_gen/r240/rep8/rep8_stepA.txt + .json
Learner built exactly as r240_diag7.py / r240_cgen8.py: Trellis3R233(seed, parse_min_bits=0, **cfg_w5 | candidate), one pass of
L.learn(s, follows=False) over the grammar's first n training sentences.  Gold TAG / gold trees score only.
 R-a confound   : context classes = R5 count names (r240_cgen8.Gram8.cname: first node on a committed word's context leaf->root path whose
                  filler set -- distinct committed words + word yields of committed composites under it -- holds >= k_c), k_c = 2, 8, 32;
                  over classes holding a main-verb occurrence (main verb = last verb of the sentence, r240_diag7.mv_index), share of the
                  committed word records that are not verbs (r240_diag7 B "main-verb word slots"; relative-clause verbs count as verbs).
 R-b purity     : over ALL committed word records, classes as above: mass-weighted majority gold-TAG share.
 R-c health     : committed-tree gold recall / precision / top split = subject | predicate (r240_diag7.tree_metrics, "all"; g1 gold =
                  r233_goldparse.gold, g2 gold = r234_grammar2.gold); g1 word-generator syn share from the rep8 word-generator dumps
                  (logs/r240_rep8_job.sh wg: r240_story_len.py exactly as logs/r240_wg7_job.sh with cfg_w5 | candidate)."""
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

OUT = "experiments/v3/results/story_gen/r240/rep8"
CFG = "experiments/v3/results/story_gen/r214p01/cfg_w5.json"
KCS = (2, 8, 32)
DEV, GRS, NS = (13, 17, 19), ("g2", "g1"), (125, 1000)
# candidates: cfg_w5 | overrides.  word_cc "cat" / "name" read the per-type reservoirs (_res_bag), which only type_names="sample" fills
# (_add_type is called only with type_names or neighbour_types, and fills reservoirs only when type_names == "sample"); without it
# their cc facet is blank, i.e. identical to the baseline, so they run with type_names="sample".
CANDS = {
    "base": {},
    "wcc": {"word_cc": True},
    "wcat": {"word_cc": "cat", "type_names": "sample"},
    "wname": {"word_cc": "name", "type_names": "sample"},
    "tns": {"type_names": "sample"},
    "wcont": {"word_content": "cc"},          # extra: a word's own cc = what its type builds (content concepts of composites it is a part of)
    "wcontt": {"word_content": "cc+token"},   # extra: half its token, half what its type builds
}


def is_verb(w):
    return w in G1.LEX and G1.LEX[w][0] == "v"


def mv_index(toks):
    vs = [i for i, w in enumerate(toks) if is_verb(w)]
    return vs[-1] if vs else None


def path_of(leaf):
    out, n = [], leaf
    while n is not None:
        out.append(n)
        n = n.parent
    return out


def committed(e, FILL):
    for tree, attr, value, w in e.pas:
        if attr == FILL and value[0] in ("w", "c") and (value[0] == "w" or value[1] == e.rid):
            return value[0]
    return None


def gold_parts(toks):
    n, m = len(toks), mv_index(toks)
    return {"subj": (0, m), "pred": (m, n)}


def tree_metrics(sents, spansets, gold):
    """r240_diag7.tree_metrics, class "all" (subject / predicate recall, top split, gold recall, precision)."""
    c = Counter()
    for toks, sp in zip(sents, spansets):
        n = len(toks)
        g = gold_parts(toks)
        gs = gold(toks)
        top = [s for s in sp if s != (0, n)]
        kids = [b for a, b in sp if a == 0 and b < n]
        k = max(kids) if kids else 1
        c["sents"] += 1
        c["subj"] += (g["subj"] in sp) or (g["subj"][1] - g["subj"][0] < 2)
        c["pred"] += (g["pred"] in sp) or (g["pred"][1] - g["pred"][0] < 2)
        c["top"] += (k == g["subj"][1])
        c["gold_n"] += len(gs)
        c["gold_hit"] += len(gs & set(top))
        c["pred_n"] += len([s for s in top if s[1] - s[0] >= 2])
    s = max(c["sents"], 1)
    return {"subj": c["subj"] / s, "pred": c["pred"] / s, "top_split": c["top"] / s,
            "gold_recall": c["gold_hit"] / max(c["gold_n"], 1), "precision": c["gold_hit"] / max(c["pred_n"], 1)}


def cell(cand, gr, seed, n):
    from trellis2.trellis3_r233 import Trellis3R233
    import r240_cgen3 as R3
    FILL = R3.FILL
    cfg = dict(json.load(open(CFG)), **CANDS[cand])
    if gr == "g2":
        train = [s for s, _ in G2.load_corpus_full(seed, n)["train"]][:n]
        gold, TAG = G2.gold, G2.TAG
    else:
        import r233_goldparse as GP
        train = [s for s, _ in G1.load_corpus(seed, n)["train"]][:n]
        gold, TAG = GP.gold, G1.TAG
    t0 = time.time()
    L = Trellis3R233(seed=seed, parse_min_bits=0, **cfg)
    EXP = []
    for s in train:
        a0 = len(L.records)
        L.learn(s, follows=False)
        EXP.append((list(s), a0, len(L.records)))
    res = {"cand": cand, "cfg": cfg, "grammar": gr, "seed": seed, "n": n, "learn_s": round(time.time() - t0), "records": len(L.records)}
    print(json.dumps(res), flush=True)
    # filler sets of context nodes (Gram8.cw) and committed word records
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
    res["ctx_leaves_of_words"] = len({e.leaf.id for e, _ in words})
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
        role = defaultdict(Counter)       # class -> MV / verb / non-verb token counts
        tags = defaultdict(Counter)
        for e, r in words:
            c = cname(e, k)
            role[c][r if r != "non" else "non:" + e.token] += 1
            tags[c][TAG[e.token]] += 1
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
                             "non_verbs": non, "kinds": dict(kinds.most_common()), "top_words": dict(nonw.most_common(15))}
        mass = sum(sum(c.values()) for c in tags.values())
        res["Rb"][str(k)] = {"purity": sum(max(c.values()) for c in tags.values()) / max(mass, 1), "classes": len(tags)}
    res["Rc"] = tree_metrics(train, [{e.span for e in cs} for cs in comm], gold)
    res["Rc"]["not_full_tree"] = sum(1 for toks, cs in zip(train, comm) if len(cs) != len(toks) - 1)
    print(json.dumps({k: res[k] for k in ("Ra", "Rb", "Rc")}), flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open("%s/%s_%s_s%d_n%d.json" % (OUT, cand, gr, seed, n), "w"), indent=1)


def wg_syn(cand, gr, s, n):
    """word-generator syn share (r240_cgen7_agg.wg_load / stats_from definitions)."""
    p = "%s/wg_%s/%s_s%d_n%d/story_s%d_n%d_arm0.jsonl" % (OUT, cand, gr, s, n, s, n)
    if not os.path.exists(p):
        return None
    tr = [list(x) for x, _ in (G1.load_corpus(s, n) if gr == "g1" else G2.load_corpus_full(s, n))["train"][:n]]
    seen = {tuple(x) for x in tr}
    J = G1.judge if gr == "g1" else G2.judge
    hi = 8 if gr == "g1" else 14
    u = {}
    for x in list(open(p, encoding="utf-8"))[1:]:
        g = json.loads(x).get("gen")
        if g and 3 <= len(g.split()) <= hi and tuple(g.split()) not in seen:
            u[g] = J(g.split())
    if not u:
        return 0.0
    c = Counter(v[0] for v in u.values())
    return (c["syn"] + c["sem"]) / len(u)


def agg():
    def mean(xs):
        xs = [x for x in xs if x is not None]
        return statistics.mean(xs) if xs else float("nan")
    R, missing = {}, []
    for cd in CANDS:
        for gr in GRS:
            for n in NS:
                for s in DEV:
                    p = "%s/%s_%s_s%d_n%d.json" % (OUT, cd, gr, s, n)
                    if os.path.exists(p):
                        R[(cd, gr, n, s)] = json.load(open(p))
                    else:
                        missing.append(p)
    W = {(cd, n, s): wg_syn(cd, "g1", s, n) for cd in CANDS for n in NS for s in DEV}
    L = ["R8 step A (dev seeds 13/17/19; mean over seeds). R-a confound = non-verb share of word mass in context classes holding main verbs; "
         "R-b = mass-weighted majority-TAG purity of word context classes; R-c = committed-tree gold recall / precision / top split "
         "(subject | predicate) and g1 word-generator syn share.", "missing cells: %d" % len(missing)]
    out = {"cells": {"|".join(map(str, k)): {kk: v[kk] for kk in ("Ra", "Rb", "Rc", "learn_s", "records")} for k, v in R.items()},
           "wg_g1_syn": {"|".join(map(str, k)): v for k, v in W.items()}, "missing": missing}
    summ = {}
    for cd in CANDS:
        row = {}
        for gr in GRS:
            for n in NS:
                xs = [R.get((cd, gr, n, s)) for s in DEV]
                xs = [x for x in xs if x]
                c = {}
                for k in KCS:
                    c["Ra%d" % k] = mean([x["Ra"][str(k)]["confound"] for x in xs])
                    c["Rb%d" % k] = mean([x["Rb"][str(k)]["purity"] for x in xs])
                for m in ("gold_recall", "precision", "top_split"):
                    c[m] = mean([x["Rc"][m] for x in xs])
                if gr == "g1":
                    c["wg_syn"] = mean([W[(cd, n, s)] for s in DEV])
                c["seeds"] = len(xs)
                row[(gr, n)] = c
        summ[cd] = row
    hdr = "| cand | cell | seeds | R-a k2 | R-a k8 | R-a k32 | R-b k2 | R-b k8 | R-b k32 | recall | precision | top split | g1 wg syn |"
    L += ["", hdr, "|" + "---|" * 13]
    for cd in CANDS:
        for gr in GRS:
            for n in NS:
                c = summ[cd][(gr, n)]
                L.append("| %s | %s n=%d | %d | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %s |" % (
                    cd, gr, n, c["seeds"], c["Ra2"], c["Ra8"], c["Ra32"], c["Rb2"], c["Rb8"], c["Rb32"], c["gold_recall"],
                    c["precision"], c["top_split"], "%.3f" % c["wg_syn"] if "wg_syn" in c else "-"))
    # selection: R-c must not fall by more than .03 vs baseline in any (grammar, n) cell mean; lowest mean g2 R-a (k_c = 8)
    base = summ["base"]
    L += ["", "R-c check (fall vs baseline > .03 in any cell mean fails) and g2 mean R-a k_c=8:"]
    ok = {}
    for cd in CANDS:
        fails = []
        for (gr, n), c in summ[cd].items():
            for m in ("gold_recall", "precision", "top_split") + (("wg_syn",) if gr == "g1" else ()):
                if not (c[m] >= base[(gr, n)][m] - 0.03):
                    fails.append("%s %s n=%d %.3f vs %.3f" % (m, gr, n, c[m], base[(gr, n)][m]))
        ra = mean([summ[cd][("g2", n)]["Ra8"] for n in NS])
        ok[cd] = (not fails, ra)
        L.append("  %-7s R-c %s | g2 mean R-a k8 %.3f%s" % (cd, "PASS" if not fails else "FAIL", ra, "" if not fails else " | " + "; ".join(fails)))
    passing = [cd for cd in CANDS if ok[cd][0]]
    ch = min(passing, key=lambda cd: ok[cd][1]) if passing else None
    braw = ok["base"][1]
    if ch:
        L.append("chosen: %s (g2 mean R-a k8 %.3f; baseline %.3f; gate R-a <= %.3f: %s)" % (ch, ok[ch][1], braw, braw / 2,
                                                                                        "PASS" if ok[ch][1] <= braw / 2 else "FAIL"))
    # residual confounded words (g2 n=1000, k_c=8, summed over seeds) per candidate
    L += ["", "Residual non-verbs in main-verb classes, g2 n=1000, k_c=8, summed over dev seeds (kinds | top words):"]
    for cd in CANDS:
        kinds, tw = Counter(), Counter()
        for s in DEV:
            x = R.get((cd, "g2", 1000, s))
            if x:
                kinds.update(x["Ra"]["8"]["kinds"])
                tw.update(x["Ra"]["8"]["top_words"])
        L.append("  %-7s %s | %s" % (cd, dict(kinds.most_common(8)), dict(tw.most_common(10))))
    out["summary"] = {cd: {"%s|%d" % k: v for k, v in r.items()} for cd, r in summ.items()}
    out["chosen"] = ch
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(OUT + "/rep8_stepA.json", "w"), indent=1)
    open(OUT + "/rep8_stepA.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1] == "cell":
        cell(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    else:
        agg()

"""Round 240 R15 (registration: r240_concept_chunks.md "R15 registration"): the sentence-level Harris test.
usage: r240_r15.py pre  <g1|g2> <seed> <n>          offline pre-check -> results/story_gen/r240/r15/pre_<gr>_s<seed>_n<n>.{json,txt}
       r240_r15.py preagg                           -> r15/r15_offline.txt + .json (registered offline pass rule)
       r240_r15.py cell <A|B|C> <g1|g2> <seed> <n>  dev pre-test cell (r240_rep9.cell with Trellis3R240F) -> r15/<set>_<gr>_s<seed>_n<n>.json
       r240_r15.py agg [sets]                       -> r15/r15_pretest.txt + .json (registered health + gate)
Learner: src/trellis2/trellis3_r240f.py (Trellis3R240F). Base = r240_rep8 base cells. Gold trees score only; no generators."""
import json
import os
import statistics
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trellis2.trellis3_r240f import Trellis3R240F  # noqa: E402
from r240_rep8 import CFG, DEV, GRS, NS, tree_metrics  # noqa: E402
from r240_r14 import auc, brackets, construction, _G  # noqa: E402

OUT = "experiments/v3/results/story_gen/r240/r15"
BASE = "experiments/v3/results/story_gen/r240/rep8"
SETS = {   # registered in the md before any run
    "A": {"r15_fill": "all", "r15_agg": "max"},
    "B": {"r15_fill": "all", "r15_agg": "mean"},
    "C": {"r15_fill": "words", "r15_agg": "max"},
}
KEY = {"A": "max", "B": "mean", "C": "words_max"}
FUNC = ("that", "with", "at")


def pattern(toks, i, j, TAG):
    p = " ".join(w if w in FUNC else TAG.get(w, w) for w in toks[i:j])
    return ("<s> " if i == 0 else "") + p + (" </s>" if j == len(toks) else "")


def pre(gr, seed, n, held=False):
    """held=True (report only, not a registered check): re-parse 300 held-out sentences not in the training stream (no self-inclusion)."""
    import r240_r13diag as D
    import r230_grammar as G1
    import r234_grammar2 as G2
    TAG = G2.TAG if gr == "g2" else G1.TAG
    train, golds = D.data(gr, seed, n)
    L = Trellis3R240F(seed=seed, parse_min_bits=0, r15_mode="off", **json.load(open(CFG)))
    t0 = time.time()
    comm = []
    orig = L.parse

    def parse(tokens, *a, **k):
        r = orig(tokens, *a, **k)
        if L._r233_learning:
            comm.append({(i, j) for i, k_, j in r["chosen"]} | {(0, len(tokens))})
        return r
    L.parse = parse
    for s in train:
        L.learn(s, follows=False)
    learn_s = time.time() - t0
    L.parse = orig
    res = {"grammar": gr, "seed": seed, "n": n, "learn_s": round(learn_s), "records": len(L.records),
           "identity": {"committed_metrics_online": tree_metrics(train, comm, golds)}}
    bp = "%s/base_%s_s%d_n%d.json" % (BASE, gr, seed, n)
    if os.path.exists(bp):
        b = json.load(open(bp))
        res["identity"]["rep8_base_Rc"], res["identity"]["rep8_base_records"] = b["Rc"], b.get("records")
    L._quiet = True
    t1 = time.time()
    sents, trees = [], {t: [] for t in ["base"] + list(SETS)}
    rows, examples, seen = [], [], Counter()
    pat = defaultdict(lambda: {"n": 0, "base": 0, **{st: 0 for st in SETS}, **{"sum_" + st: 0.0 for st in SETS}})
    tested = Counter()
    if held:
        if gr == "g2":
            pool = G2.load_corpus_full(seed, n)["held"]
        else:
            pool = G1.load_corpus(seed, n)["held"]
        seen_tr = {tuple(t) for t in train}
        evals = [list(t) for t in pool if tuple(t) not in seen_tr and len(t) >= 3][:300]
    else:
        evals = [list(t) for t in train[:300]]
    for toks in evals:
        m = len(toks)
        if m < 3:
            continue
        r = L.parse(toks)
        comps, post = r["comps"], r["post"]
        gold = set(golds(toks))
        sents.append(toks)
        bsp = {(i, j) for i, k, j in r["chosen"]} | {(0, m)}
        trees["base"].append(bsp)
        sp = defaultdict(float)
        for (i, k, j), p in post.items():
            sp[(i, j)] += p
        need = {s for s, p in sp.items() if s != (0, m) and (p >= L.r15_floor or s in gold or (s in bsp and s[0] == 0))}
        T = {s: L.r15_terms(toks, *s) for s in need}
        for s in need:
            tested["spans"] += 1
            tested["testable"] += T[s]["testable"]
        chk = {}
        for st in SETS:
            c2 = {}
            for key, e in comps.items():
                s = (key[0], key[2])
                t = T[s][KEY[st]] if (s in T and sp[s] >= L.r15_floor) else 0.0
                c2[key] = _G(e.gain + t)
            post2, _ = L._inside_outside(m, c2)
            _, ch = L._mbr(m, post2)
            chk[st] = ch
            trees[st].append({(i, j) for i, k, j in ch} | {(0, m)})
        cons = construction(toks)
        for s, t in T.items():
            kind = "gold" if s in gold else ("cprefix" if s in bsp and s[0] == 0 else ("cother" if s in bsp else None))
            if kind:
                rows.append({"kind": kind, "cons": cons, "pat": pattern(toks, *s, TAG), "t": {st: t[KEY[st]] for st in SETS}})
            if s not in gold:
                q = pat[pattern(toks, *s, TAG)]
                q["n"] += 1
                q["base"] += s in bsp
                for st in SETS:
                    q[st] += s in trees[st][-1]
                    q["sum_" + st] += t[KEY[st]]
        if seen[cons] < 2:
            seen[cons] += 1
            ex = {"toks": " ".join(toks), "cons": cons, "base": brackets(toks, r["chosen"]), "spans": []}
            for st in SETS:
                ex[st] = brackets(toks, chk[st])
            for s in sorted(T, key=lambda s: (s[1] - s[0], s)):
                if s in gold or s in bsp:
                    t = T[s]
                    ex["spans"].append("%s[%s]%s A %.2f B %.2f C %.2f post %.2f fillers %s" % (
                        "G" if s in gold else " ", " ".join(toks[s[0]:s[1]]), "c" if s in bsp else " ", t["max"], t["mean"], t["words_max"],
                        sp[s], t["fillers"]))
            examples.append(ex)
    L._quiet = False

    def pfx(sps):
        a = b = 0
        for toks, s in zip(sents, sps):
            for (i, j) in s:
                if (i, j) != (0, len(toks)):
                    b += 1
                    a += i == 0
        return a / max(b, 1)
    res["reparse_s"] = round(time.time() - t1)
    res["tested"] = dict(tested)
    res["reparse"] = {}
    for t, sps in trees.items():
        d = {"all": tree_metrics(sents, sps, golds), "prefix_share": pfx(sps)}
        for c in ("rc", "with", "at", "plain"):
            ii = [q for q, s in enumerate(sents) if construction(s) == c]
            if ii:
                d[c] = tree_metrics([sents[q] for q in ii], [sps[q] for q in ii], golds)
        res["reparse"][t] = d
    res["spans"] = {}
    for st in SETS:
        g = [x["t"][st] for x in rows if x["kind"] == "gold"]
        cp = [x["t"][st] for x in rows if x["kind"] == "cprefix"]
        co = [x["t"][st] for x in rows if x["kind"] == "cother"]
        mean = lambda v: statistics.mean(v) if v else float("nan")
        res["spans"][st] = {"n": [len(g), len(cp), len(co)], "mean_gold": mean(g), "mean_cprefix": mean(cp), "mean_cother": mean(co),
                            "auc_gold_vs_cprefix": auc(g, cp), "auc_gold_vs_cother": auc(g, co), "auc_gold_vs_cnongold": auc(g, cp + co)}
    wp = [k for k in pat if k.startswith("with DT") and k.endswith("VB")]
    res["with_DT_NN_VB"] = {k: {"n": pat[k]["n"], **{st: pat[k]["sum_" + st] / max(pat[k]["n"], 1) for st in SETS}} for k in wp}
    res["patterns"] = {k: v for k, v in sorted(pat.items(), key=lambda kv: -max(kv[1][st] for st in SETS))[:30]}
    res["examples"] = examples
    os.makedirs(OUT, exist_ok=True)
    base = "%s/pre%s_%s_s%d_n%d" % (OUT, "held" if held else "", gr, seed, n)
    json.dump(res, open(base + ".json", "w"), indent=1)
    Lx = ["# R15 offline pre-check %s s%d n%d (learn %ds, re-parse %ds, records %d; spans scored %d, testable %d)" % (
        gr, seed, n, learn_s, res["reparse_s"], len(L.records), tested["spans"], tested["testable"]),
        "identity: online committed %s | rep8 base Rc %s records %s" % (json.dumps(res["identity"]["committed_metrics_online"]),
                                                                       json.dumps(res["identity"].get("rep8_base_Rc")), res["identity"].get("rep8_base_records")),
        "re-parse (final memory, %d sentences): recall / precision / top split / prefix share ; rc / with / at / plain recall" % len(sents)]
    for t, d in res["reparse"].items():
        Lx.append("  %-4s %.3f / %.3f / %.3f / %.3f ; %s" % (t, d["all"]["gold_recall"], d["all"]["precision"], d["all"]["top_split"], d["prefix_share"],
                                                         " / ".join("%.3f" % d[c]["gold_recall"] if c in d else "-" for c in ("rc", "with", "at", "plain"))))
    Lx.append("spans: mean term gold / committed prefix / committed other ; AUC gold>cprefix, gold>cother, gold>cnongold ; n")
    for st, o in res["spans"].items():
        Lx.append("  %s %.2f / %.2f / %.2f ; %.3f %.3f %.3f ; %s" % (st, o["mean_gold"], o["mean_cprefix"], o["mean_cother"], o["auc_gold_vs_cprefix"],
                                                                 o["auc_gold_vs_cother"], o["auc_gold_vs_cnongold"], o["n"]))
    Lx.append("user's example class [with DT (JJ) NN VB]: mean term per setting: %s" % json.dumps(
        {k: {kk: round(vv, 2) for kk, vv in v.items()} for k, v in res["with_DT_NN_VB"].items()}))
    Lx.append("non-gold patterns (chart spans scored | committed by base / A / B / C | mean term A / B / C):")
    for k, v in res["patterns"].items():
        Lx.append("  %-36s %5d | %4d %4d %4d %4d | %6.2f %6.2f %6.2f" % (k, v["n"], v["base"], v["A"], v["B"], v["C"],
                                                                        v["sum_A"] / v["n"], v["sum_B"] / v["n"], v["sum_C"] / v["n"]))
    Lx.append("examples (G gold, c committed by base re-parse; fillers = (filler, mass, delta) of setting A/B):")
    for ex in examples:
        Lx.append("%s | %s" % (ex["cons"], ex["toks"]))
        Lx += ["   %-4s %s" % (t, ex[t]) for t in ["base"] + list(SETS)]
        Lx += ["    " + s for s in ex["spans"]]
    open(base + ".txt", "w", encoding="utf-8").write("\n".join(Lx) + "\n")
    print("\n".join(Lx[:40]), flush=True)


def preagg():
    R = {}
    for gr, s in (("g2", 13), ("g2", 17), ("g1", 13), ("g1", 17)):
        p = "%s/pre_%s_s%d_n1000.json" % (OUT, gr, s)
        if os.path.exists(p):
            R[(gr, s)] = json.load(open(p))
    L = ["R15 offline pre-check (term-off learner's final memory, first 300 sentences re-parsed). cells present: %s" % sorted(R), ""]
    ok = {}
    for st in SETS:
        why, good = [], True
        for s in (13, 17):
            x = R.get(("g2", s))
            if x is None:
                good = False
                why.append("g2 s%d missing" % s)
                continue
            a = x["spans"][st]["auc_gold_vs_cprefix"]
            rb, rs = x["reparse"]["base"]["all"], x["reparse"][st]["all"]
            c1, c2 = a >= 0.60, rs["gold_recall"] > rb["gold_recall"] and rs["top_split"] > rb["top_split"]
            good &= c1 and c2
            why.append("g2 s%d AUC %.3f%s recall %.3f vs %.3f top %.3f vs %.3f%s" % (s, a, "" if c1 else " (<.60)", rs["gold_recall"], rb["gold_recall"],
                                                                                 rs["top_split"], rb["top_split"], "" if c2 else " (not both up)"))
        for s in (13, 17):
            x = R.get(("g1", s))
            if x is None:
                good = False
                why.append("g1 s%d missing" % s)
                continue
            d = x["reparse"]["base"]["all"]["gold_recall"] - x["reparse"][st]["all"]["gold_recall"]
            good &= d <= 0.03
            why.append("g1 s%d recall drop %.3f%s" % (s, d, "" if d <= 0.03 else " (> .03)"))
        ok[st] = good
        L.append("%s: %s -> %s" % (st, "; ".join(why), "PASS" if good else "fail"))
    L.append("OFFLINE: %s" % (("PASS: " + ",".join(s for s in ok if ok[s])) if any(ok.values()) else "FAIL (no setting passes; R15 stops)"))
    json.dump({"pass": ok}, open(OUT + "/r15_offline.json", "w"), indent=1)
    open(OUT + "/r15_offline.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def cell(st, gr, seed, n):
    import trellis2.trellis3_r240 as M
    import r240_rep9 as R9
    holder = {}

    class Cap(Trellis3R240F):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            holder["L"] = self
    M.Trellis3R240 = Cap
    R9.OUT, R9.SETS, R9.DIAG = OUT, {st: SETS[st]}, {}
    R9.cell(st, gr, seed, n)
    p = "%s/%s_%s_s%d_n%d.json" % (OUT, st, gr, seed, n)
    res = json.load(open(p))
    S = holder["L"].stats
    tot = abs(S["r15 cnt bits"]) + abs(S["r15 ctx bits"]) + S["r15 term abs"]
    res["r15"] = {k[4:].replace(" ", "_"): S[k] for k in S if k.startswith("r15 ")}
    res["r15"].update({"cnt_share": abs(S["r15 cnt bits"]) / max(tot, 1e-9), "term_share": S["r15 term abs"] / max(tot, 1e-9),
                       "term_per_comp": S["r15 term bits"] / max(S["r15 committed comps"], 1)})
    out, seen = [], Counter()
    for toks, keys in holder["L"].r15_trees:
        c = construction(toks)
        if seen[c] < 3:
            seen[c] += 1
            out.append("%s | %s" % (c, brackets(toks, keys)))
    res["r15"]["brackets"] = out
    json.dump(res, open(p, "w"), indent=1)
    print(json.dumps(res["r15"], indent=1), flush=True)


def agg(sets=None):
    sets = sets or list(SETS)
    R, missing = {}, []
    for st in ["base"] + sets:
        for gr in GRS:
            for n in NS:
                for s in DEV:
                    p = ("%s/base_%s_s%d_n%d.json" % (BASE, gr, s, n)) if st == "base" else ("%s/%s_%s_s%d_n%d.json" % (OUT, st, gr, s, n))
                    if os.path.exists(p):
                        R[(st, gr, n, s)] = json.load(open(p))
                    elif st != "base":
                        missing.append(p)
    L = ["R15 pre-test (dev seeds 13/17/19). base = cfg_w5 (r240_rep8 base cells). missing cells: %d" % len(missing), "",
         "| set | cell | recall (13/17/19) | mean recall | precision | top split | prefix share | R-a k8 | cnt share | term share | term/comp |",
         "|" + "---|" * 11]
    S = {}
    for st in ["base"] + sets:
        for gr in GRS:
            for n in NS:
                xs = {s: R[(st, gr, n, s)] for s in DEV if (st, gr, n, s) in R}
                if not xs:
                    continue
                m = lambda f: statistics.mean(f(x) for x in xs.values())
                c = {"recall": {s: x["Rc"]["gold_recall"] for s, x in xs.items()}, "mrecall": m(lambda x: x["Rc"]["gold_recall"]),
                     "precision": m(lambda x: x["Rc"]["precision"]), "top": m(lambda x: x["Rc"]["top_split"]),
                     "prefix": m(lambda x: x["Rc"].get("prefix_share", float("nan"))), "Ra8": m(lambda x: x["Ra"]["8"]["confound"])}
                if st != "base":
                    for k in ("cnt_share", "term_share", "term_per_comp"):
                        c[k] = m(lambda x: x["r15"][k])
                S[(st, gr, n)] = c
                L.append("| %s | %s n=%d | %s | %.3f | %.3f | %.3f | %.3f | %.3f | %s | %s | %s |" % (
                    st, gr, n, " / ".join("%.3f" % c["recall"][s] for s in DEV if s in c["recall"]), c["mrecall"], c["precision"], c["top"],
                    c["prefix"], c["Ra8"], *("%.3f" % c[k] if k in c else "-" for k in ("cnt_share", "term_share", "term_per_comp"))))
    L += ["", "Health: g1 recall drop vs base <= .03 in every cell. Gate: some setting healthy AND g2 mean recall AND top split above base in BOTH n cells."]
    ok = {}
    for st in sets:
        if not all((st, gr, n) in S for gr in GRS for n in NS):
            L.append("  %s incomplete" % st)
            continue
        drops = [S[("base", "g1", n)]["recall"][s] - S[(st, "g1", n)]["recall"][s] for n in NS for s in DEV if s in S[(st, "g1", n)]["recall"]]
        healthy = max(drops) <= 0.03 and len(drops) == len(NS) * len(DEV)
        better = all(S[(st, "g2", n)]["mrecall"] > S[("base", "g2", n)]["mrecall"] and S[(st, "g2", n)]["top"] > S[("base", "g2", n)]["top"] for n in NS)
        ok[st] = healthy and better
        L.append("  %s max g1 recall drop %.3f (%s); g2 recall/top n125 %.3f/%.3f vs %.3f/%.3f, n1000 %.3f/%.3f vs %.3f/%.3f -> %s" % (
            st, max(drops), "healthy" if healthy else "NOT healthy", S[(st, "g2", 125)]["mrecall"], S[(st, "g2", 125)]["top"],
            S[("base", "g2", 125)]["mrecall"], S[("base", "g2", 125)]["top"], S[(st, "g2", 1000)]["mrecall"], S[(st, "g2", 1000)]["top"],
            S[("base", "g2", 1000)]["mrecall"], S[("base", "g2", 1000)]["top"], "PASS" if ok[st] else "fail"))
    L.append("GATE: %s" % ("PASS (%s)" % ",".join(st for st in ok if ok[st]) if any(ok.values()) else "FAIL"))
    for st in sets:
        x = R.get((st, "g2", 1000, 13))
        if x and "r15" in x:
            L.append("bracketings %s g2 s13 n=1000 (committed online, stream order):" % st)
            L += ["  " + b for b in x["r15"]["brackets"]]
    json.dump({"summary": {"|".join(map(str, k)): v for k, v in S.items()}, "pass": ok, "missing": missing}, open(OUT + "/r15_pretest.json", "w"), indent=1)
    open(OUT + "/r15_pretest.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "pre":
        pre(a[2], int(a[3]), int(a[4]))
    elif a[1] == "preheld":
        pre(a[2], int(a[3]), int(a[4]), held=True)
    elif a[1] == "preagg":
        preagg()
    elif a[1] == "cell":
        cell(a[2], a[3], int(a[4]), int(a[5]))
    else:
        agg(a[2].split(",") if len(a) > 2 else None)

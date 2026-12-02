"""Round 240 R14 (registration: r240_concept_chunks.md "R14 registration"): substitution evidence from the context tree.
usage: r240_r14.py pre  <g1|g2> <seed> <n>          offline pre-check -> results/story_gen/r240/r14/pre_<gr>_s<seed>_n<n>.{json,txt}
       r240_r14.py preagg                           -> r14/r14_offline.txt + .json (registered offline pass rule)
       r240_r14.py cell <A|B|C> <g1|g2> <seed> <n>  dev pre-test cell (r240_rep9.cell with Trellis3R240E) -> r14/<set>_<gr>_s<seed>_n<n>.json
       r240_r14.py agg [sets]                       -> r14/r14_pretest.txt + .json (registered health + gate)
Learner: src/trellis2/trellis3_r240e.py (Trellis3R240E). Base = r240_rep8 base cells. Gold trees score only; no generators."""
import json
import math
import os
import statistics
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trellis2.trellis3_r240e import Trellis3R240E, sub_on_path  # noqa: E402
from r240_rep8 import CFG, DEV, GRS, NS, tree_metrics  # noqa: E402

OUT = "experiments/v3/results/story_gen/r240/r14"
BASE = "experiments/v3/results/story_gen/r240/rep8"
SETS = {   # registered in the md before any run
    "A": {"sub_fill": "shorter", "sub_clamp": True},
    "B": {"sub_fill": "shorter", "sub_clamp": False},
    "C": {"sub_fill": "words", "sub_clamp": False},
}


def construction(toks):
    t = set(toks)
    return "rc" if "that" in t else "with" if "with" in t else "at" if "at" in t else "plain"


def auc(pos, neg):
    """P(pos > neg) + .5 P(tie), by ranks."""
    if not pos or not neg:
        return float("nan")
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    ranks, i = {}, 0
    rsum = 0.0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        r = (i + j + 1) / 2.0
        rsum += r * sum(1 for x in allv[i:j] if x[1] == 1)
        i = j
    n1, n0 = len(pos), len(neg)
    return (rsum - n1 * (n1 + 1) / 2.0) / (n1 * n0)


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


class _G:
    __slots__ = ("gain",)

    def __init__(self, g):
        self.gain = g


def pre(gr, seed, n):
    import r240_r13diag as D
    train, golds = D.data(gr, seed, n)
    cfg = json.load(open(CFG))
    L = Trellis3R240E(seed=seed, parse_min_bits=0, sub_mode="off", **cfg)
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
    res = {"grammar": gr, "seed": seed, "n": n, "learn_s": round(learn_s), "records": len(L.records)}
    res["identity"] = {"committed_metrics_online": tree_metrics(train, comm, golds)}
    bp = "%s/base_%s_s%d_n%d.json" % (BASE, gr, seed, n)
    if os.path.exists(bp):
        b = json.load(open(bp))
        res["identity"]["rep8_base_Rc"] = b["Rc"]
        res["identity"]["rep8_base_records"] = b.get("records")
    # final memory, quiet re-parse of the first 300 sentences (>= 3 words)
    L.parse = orig
    L._quiet = True
    sents, trees = [], {"base": []}
    for st in SETS:
        trees[st] = []
    spanrows = []
    examples = []
    seen = Counter()
    for idx in range(min(300, len(train))):
        toks = list(train[idx])
        m = len(toks)
        if m < 3:
            continue
        r = L.parse(toks)
        comps = r["comps"]
        gold = set(golds(toks))
        sents.append(toks)
        base_sp = {(i, j) for i, k, j in r["chosen"]} | {(0, m)}
        trees["base"].append(base_sp)
        # the term per span (frame path once per span)
        bys = {}
        for key, e in comps.items():
            sp = (key[0], key[2])
            if sp in bys or sp == (0, m):
                continue
            path = L._frame_path(e)
            w = sp[1] - sp[0]
            bys[sp] = {st: sub_on_path(path, L._mass(kw["sub_fill"], w), L.sub_b, kw["sub_clamp"]) for st, kw in SETS.items()}
        for st in SETS:
            c2 = {key: _G(e.gain + (bys[(key[0], key[2])][st] if (key[0], key[2]) != (0, m) else 0.0)) for key, e in comps.items()}
            post, _ = L._inside_outside(m, c2)
            _, ch = L._mbr(m, post)
            trees[st].append({(i, j) for i, k, j in ch} | {(0, m)})
        cons = construction(toks)
        for sp, v in bys.items():
            kind = "gold" if sp in gold else ("cprefix" if sp in base_sp and sp[0] == 0 else ("cother" if sp in base_sp else None))
            if kind is None:
                continue
            gk = None
            if kind == "gold":
                gk = toks[sp[0]] if toks[sp[0]] in ("that", "with", "at", "to", "in") else ("np" if toks[sp[0]] in ("the", "a", "some") else "vp")
            spanrows.append({"kind": kind, "cons": cons, "w": sp[1] - sp[0], "first": gk, "sub": v})
        if seen[cons] < 2:
            seen[cons] += 1
            ex = {"toks": " ".join(toks), "cons": cons, "base": brackets(toks, r["chosen"]),
                  "gold": sorted(gold), "spans": []}
            for sp in sorted(bys, key=lambda s: (s[1] - s[0], s)):
                if sp in gold or sp in base_sp:
                    ex["spans"].append("%s[%s]%s A %.2f B %.2f C %.2f" % ("G" if sp in gold else " ", " ".join(toks[sp[0]:sp[1]]),
                                                                       "c" if sp in base_sp else " ", bys[sp]["A"], bys[sp]["B"], bys[sp]["C"]))
            examples.append(ex)
    L._quiet = False

    def pfx(spsets):
        a = b = 0
        for toks, sp in zip(sents, spsets):
            for (i, j) in sp:
                if (i, j) == (0, len(toks)):
                    continue
                b += 1
                a += i == 0
        return a / max(b, 1)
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
        g = [x["sub"][st] for x in spanrows if x["kind"] == "gold"]
        cp = [x["sub"][st] for x in spanrows if x["kind"] == "cprefix"]
        co = [x["sub"][st] for x in spanrows if x["kind"] == "cother"]
        o = {"n_gold": len(g), "n_cprefix": len(cp), "n_cother": len(co),
             "mean_gold": statistics.mean(g) if g else None, "mean_cprefix": statistics.mean(cp) if cp else None,
             "mean_cother": statistics.mean(co) if co else None,
             "auc_gold_vs_cprefix": auc(g, cp), "auc_gold_vs_cother": auc(g, co), "auc_gold_vs_cnongold": auc(g, cp + co)}
        byf = defaultdict(list)
        for x in spanrows:
            if x["kind"] == "gold":
                byf[x["first"]].append(x["sub"][st])
        o["gold_by_first"] = {k: (len(v), statistics.mean(v)) for k, v in byf.items()}
        res["spans"][st] = o
    res["examples"] = examples
    os.makedirs(OUT, exist_ok=True)
    base = "%s/pre_%s_s%d_n%d" % (OUT, gr, seed, n)
    json.dump(res, open(base + ".json", "w"), indent=1)
    lines = ["# R14 offline pre-check %s s%d n%d (learn %ds, records %d)" % (gr, seed, n, learn_s, len(L.records)),
             "identity: online committed %s | rep8 base Rc %s records %s" % (
                 json.dumps(res["identity"]["committed_metrics_online"]), json.dumps(res["identity"].get("rep8_base_Rc")),
                 res["identity"].get("rep8_base_records"))]
    lines.append("re-parse (final memory, %d sentences): setting: recall / precision / top split / prefix share ; rc / with / at / plain recall" % len(sents))
    for t, d in res["reparse"].items():
        lines.append("  %-4s %.3f / %.3f / %.3f / %.3f ; %s" % (t, d["all"]["gold_recall"], d["all"]["precision"], d["all"]["top_split"], d["prefix_share"],
                                                            " / ".join("%.3f" % d[c]["gold_recall"] if c in d else "-" for c in ("rc", "with", "at", "plain"))))
    lines.append("spans: setting: mean sub gold / committed prefix / committed other ; AUC gold>cprefix, gold>cother, gold>cnongold ; gold by first word (n, mean)")
    for st, o in res["spans"].items():
        lines.append("  %s %.3f / %.3f / %.3f ; %.3f %.3f %.3f ; %s" % (st, o["mean_gold"] or 0, o["mean_cprefix"] or 0, o["mean_cother"] or 0,
                                                                     o["auc_gold_vs_cprefix"], o["auc_gold_vs_cother"], o["auc_gold_vs_cnongold"],
                                                                     json.dumps({k: [v[0], round(v[1], 2)] for k, v in o["gold_by_first"].items()})))
    lines.append("examples (G = gold span, c = committed by the base re-parse):")
    for ex in examples:
        lines.append("%s | %s | base %s" % (ex["cons"], ex["toks"], ex["base"]))
        lines += ["    " + s for s in ex["spans"]]
    open(base + ".txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def preagg():
    cells = {("g2", 13): None, ("g2", 17): None, ("g1", 13): None, ("g1", 17): None}
    R = {}
    for gr, s in cells:
        p = "%s/pre_%s_s%d_n1000.json" % (OUT, gr, s)
        if os.path.exists(p):
            R[(gr, s)] = json.load(open(p))
    L = ["R14 offline pre-check (final memory of the term-off learner, first 300 sentences re-parsed). cells present: %s" % sorted(R), ""]
    ok = {}
    for st in SETS:
        why = []
        good = True
        for s in (13, 17):
            x = R.get(("g2", s))
            if x is None:
                good = False
                why.append("g2 s%d missing" % s)
                continue
            a = x["spans"][st]["auc_gold_vs_cprefix"]
            rb, rs = x["reparse"]["base"]["all"], x["reparse"][st]["all"]
            c1 = a >= 0.60
            c2 = rs["gold_recall"] > rb["gold_recall"] and rs["top_split"] > rb["top_split"]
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
    L.append("OFFLINE: %s" % (("PASS: " + ",".join(s for s in ok if ok[s])) if any(ok.values()) else "FAIL (no setting passes; R14 stops)"))
    json.dump({"pass": ok}, open(OUT + "/r14_offline.json", "w"), indent=1)
    open(OUT + "/r14_offline.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def cell(st, gr, seed, n):
    import trellis2.trellis3_r240 as M
    import r240_rep9 as R9
    holder = {}

    class Cap(Trellis3R240E):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            holder["L"] = self
    M.Trellis3R240 = Cap
    R9.OUT, R9.SETS, R9.DIAG = OUT, {st: SETS[st]}, {}
    R9.cell(st, gr, seed, n)
    p = "%s/%s_%s_s%d_n%d.json" % (OUT, st, gr, seed, n)
    res = json.load(open(p))
    Lr = holder["L"]
    S = Lr.stats
    tot = abs(S["r14 cnt bits"]) + abs(S["r14 ctx bits"]) + S["r14 sub abs"]
    nn = max(S["r14 committed comps"], 1)
    res["r14"] = {"cnt_bits": S["r14 cnt bits"], "ctx_bits": S["r14 ctx bits"], "sub_bits": S["r14 sub bits"], "sub_abs": S["r14 sub abs"],
                  "committed_comps": S["r14 committed comps"], "cnt_share": abs(S["r14 cnt bits"]) / max(tot, 1e-9),
                  "sub_share": S["r14 sub abs"] / max(tot, 1e-9), "sub_per_comp": S["r14 sub bits"] / nn}
    out, seen = [], Counter()
    for toks, keys in Lr.r14_trees:
        c = construction(toks)
        if seen[c] < 3:
            seen[c] += 1
            out.append("%s | %s" % (c, brackets(toks, keys)))
    res["r14"]["brackets"] = out
    json.dump(res, open(p, "w"), indent=1)
    print(json.dumps(res["r14"], indent=1), flush=True)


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
    L = ["R14 pre-test (dev seeds 13/17/19). base = cfg_w5 (r240_rep8 base cells). missing cells: %d" % len(missing), "",
         "| set | cell | recall (13/17/19) | mean recall | precision | top split | prefix share | R-a k8 | R-b k8 | cnt share | sub share | sub/comp |",
         "|" + "---|" * 12]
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
                     "prefix": m(lambda x: x["Rc"].get("prefix_share", float("nan"))), "Ra8": m(lambda x: x["Ra"]["8"]["confound"]),
                     "Rb8": m(lambda x: x["Rb"]["8"]["purity"])}
                if st != "base":
                    c["cnt_share"] = m(lambda x: x["r14"]["cnt_share"])
                    c["sub_share"] = m(lambda x: x["r14"]["sub_share"])
                    c["sub_per_comp"] = m(lambda x: x["r14"]["sub_per_comp"])
                S[(st, gr, n)] = c
                L.append("| %s | %s n=%d | %s | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %s | %s | %s |" % (
                    st, gr, n, " / ".join("%.3f" % c["recall"][s] for s in DEV if s in c["recall"]), c["mrecall"], c["precision"], c["top"],
                    c["prefix"], c["Ra8"], c["Rb8"], "%.3f" % c["cnt_share"] if "cnt_share" in c else "-",
                    "%.3f" % c["sub_share"] if "sub_share" in c else "-", "%.2f" % c["sub_per_comp"] if "sub_per_comp" in c else "-"))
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
        L.append("  %s max g1 recall drop %.3f (%s); g2 recall/top vs base n125 %.3f/%.3f vs %.3f/%.3f, n1000 %.3f/%.3f vs %.3f/%.3f -> %s" % (
            st, max(drops), "healthy" if healthy else "NOT healthy", S[(st, "g2", 125)]["mrecall"], S[(st, "g2", 125)]["top"],
            S[("base", "g2", 125)]["mrecall"], S[("base", "g2", 125)]["top"], S[(st, "g2", 1000)]["mrecall"], S[(st, "g2", 1000)]["top"],
            S[("base", "g2", 1000)]["mrecall"], S[("base", "g2", 1000)]["top"], "PASS" if ok[st] else "fail"))
    L.append("GATE: %s" % ("PASS (%s)" % ",".join(st for st in ok if ok[st]) if any(ok.values()) else "FAIL"))
    for st in sets:
        x = R.get((st, "g2", 1000, 13))
        if x and "r14" in x:
            L.append("bracketings %s g2 s13 n=1000 (committed online, stream order):" % st)
            L += ["  " + b for b in x["r14"]["brackets"]]
    json.dump({"summary": {"|".join(map(str, k)): v for k, v in S.items()}, "pass": ok, "missing": missing}, open(OUT + "/r14_pretest.json", "w"), indent=1)
    open(OUT + "/r14_pretest.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def prediag(gr, seed, n, st="A"):
    """Report only (after the offline FAIL): what the setting's re-parse commits under the term-off learner's final memory --
    bracketings, and the non-gold spans with the largest term, grouped by their tag pattern."""
    import r240_r13diag as D
    import r234_grammar2 as G2
    import r230_grammar as G1
    TAG = G2.TAG if gr == "g2" else G1.TAG
    train, golds = D.data(gr, seed, n)
    L = Trellis3R240E(seed=seed, parse_min_bits=0, sub_mode="off", **json.load(open(CFG)))
    for s in train:
        L.learn(s, follows=False)
    L._quiet = True
    kw = SETS[st]
    pat = defaultdict(lambda: [0, 0.0, 0, 0])      # tag pattern -> [n spans in chart, sum sub, n chosen by setting re-parse, n chosen by base]
    lines, seen = [], Counter()
    for idx in range(min(300, len(train))):
        toks = list(train[idx])
        m = len(toks)
        if m < 3:
            continue
        r = L.parse(toks)
        comps = r["comps"]
        gold = set(golds(toks))
        bys = {}
        for key, e in comps.items():
            sp = (key[0], key[2])
            if sp in bys or sp == (0, m):
                continue
            bys[sp] = L.sub_of(e, kw["sub_fill"], kw["sub_clamp"])
        c2 = {key: _G(e.gain + (bys[(key[0], key[2])] if (key[0], key[2]) != (0, m) else 0.0)) for key, e in comps.items()}
        post, _ = L._inside_outside(m, c2)
        _, ch = L._mbr(m, post)
        chs = {(i, j) for i, k, j in ch}
        bs = {(i, j) for i, k, j in r["chosen"]}
        for sp, v in bys.items():
            if sp in gold:
                continue
            p = " ".join(TAG.get(w, w) if w not in ("that", "with", "at") else w for w in toks[sp[0]:sp[1]])
            if sp[0] == 0:
                p = "<s> " + p
            if sp[1] == m:
                p = p + " </s>"
            q = pat[p]
            q[0] += 1
            q[1] += v
            q[2] += sp in chs
            q[3] += sp in bs
        c = construction(toks)
        if seen[c] < 3:
            seen[c] += 1
            lines.append("%s | base %s" % (c, brackets(toks, r["chosen"])))
            lines.append("%s | %s  %s" % (" " * len(c), st, brackets(toks, ch)))
    L._quiet = False
    top = sorted(pat.items(), key=lambda kv: -kv[1][2])[:25]
    lines.append("non-gold span patterns most often committed by the %s re-parse: pattern | chart spans | mean sub | committed by %s | by base" % (st, st))
    lines += ["  %-40s %5d %7.2f %5d %5d" % (k, v[0], v[1] / max(v[0], 1), v[2], v[3]) for k, v in top]
    top2 = sorted(((k, v) for k, v in pat.items() if v[0] >= 20), key=lambda kv: -kv[1][1] / kv[1][0])[:15]
    lines.append("non-gold span patterns with the largest mean sub (>= 20 chart spans):")
    lines += ["  %-40s %5d %7.2f %5d %5d" % (k, v[0], v[1] / max(v[0], 1), v[2], v[3]) for k, v in top2]
    os.makedirs(OUT, exist_ok=True)
    open("%s/prediag_%s_%s_s%d_n%d.txt" % (OUT, st, gr, seed, n), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "pre":
        pre(a[2], int(a[3]), int(a[4]))
    elif a[1] == "preagg":
        preagg()
    elif a[1] == "prediag":
        prediag(a[2], int(a[3]), int(a[4]), a[5] if len(a) > 5 else "A")
    elif a[1] == "cell":
        cell(a[2], a[3], int(a[4]), int(a[5]))
    else:
        agg(a[2].split(",") if len(a) > 2 else None)

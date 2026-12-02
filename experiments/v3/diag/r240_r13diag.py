"""Round 240 R13 parser diagnosis (Opus, 2026-12-02): why does the cfg_w5 learner prefer left-growing prefixes over phrases on
grammar 2?  Diagnostic only; gold trees are used ONLY to score.  No learner file is edited.
usage: r240_r13diag.py run <mode> <g1|g2> <seed> <n>      -> results/story_gen/r240/r13/diag_<mode>_<gr>_s<seed>_n<n>.json (+ .txt)
  mode: base    learner Trellis3R233(seed, parse_min_bits=0, **cfg_w5), one pass learn(follows=False) over the first n sentences
        rev     same, the training stream in reverse order
        shuf    same, the stream shuffled (random.Random(77 + seed))
        goldmem learner trained on forced gold trees (force="gold", oracle memory), then every sentence re-parsed (no storing)
        edge1   base with edge_once=True (existing Trellis3 flag: the sentence boundary counts once in the window)
        <any LEARNER mode of r240_r13.py>  (the R13 learner settings, same diagnostics)
At each experience, at parse time (memory = before storing it; all diagnostic sorts are quiet, so learning is unchanged):
  S(T) = sum over T's composites of the chart factor (gain, bits) for T = committed (MBR) tree, Viterbi tree, gold-best tree (the
  highest-scoring binary tree containing every gold span: constrained CKY on the same chart); log2 P(T) = S(T)/tau - log2 Z.
  Each composite's factor = content gain + context gain; each gain decomposed at its arg-max concept into the share term
  log2 share(C) and per-attribute log2 P(v|C)/P(v|root), grouped: content L, R, LC, RC; context window slots holding a boundary
  marker (<s>/</s>) vs a word, left vs right, cc, pv.  Composites classed: lefte (starts at 0), righte (ends at n), inner, root.
After learning: every training sentence (first 300) re-parsed under the FINAL memory (quiet), same quantities."""
import json
import math
import os
import random
import statistics
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r230_grammar as G1  # noqa: E402
import r234_grammar2 as G2  # noqa: E402
from r240_rep8 import CFG, tree_metrics  # noqa: E402
from trellis2.trellis3 import BOS, EOS, LN2, log_prob  # noqa: E402

OUT = "experiments/v3/results/story_gen/r240/r13"
SHOW = 12          # example sentences printed per grammar


def data(gr, seed, n):
    if gr == "g2":
        train = [list(s) for s, _ in G2.load_corpus_full(seed, n)["train"]][:n]
        return train, G2.gold
    import r233_goldparse as GP
    train = [list(s) for s, _ in G1.load_corpus(seed, n)["train"]][:n]
    return train, GP.gold


def construction(toks):
    t = set(toks)
    if "that" in t:
        return "rc"
    if "with" in t:
        return "with"
    if "at" in t:
        return "at"
    return "plain"


def decompose(L, tree, x):
    """(gain, share term, {attr: log2 ratio}) at the arg-max concept of Trellis3._gain; (0, 0, {}) when clamped at the root."""
    root = tree.root
    if root.count <= 0:
        return 0.0, 0.0, {}
    base = {a: log_prob(root, {a: v}, root, L.alpha) for a, v in x.items()}
    best, arg = 0.0, None
    for node in tree.categorize(x)[1:]:
        if node.count <= 0:
            continue
        g = (math.log(node.count / root.count) + log_prob(node, x, root, L.alpha) - sum(base.values())) / LN2
        if g > best:
            best, arg = g, node
    if arg is None:
        return 0.0, 0.0, {}
    per = {a: (log_prob(arg, {a: v}, root, L.alpha) - base[a]) / LN2 for a, v in x.items()}
    return best, math.log(arg.count / root.count) / LN2, per


def groups(e, n, which, per):
    """Group a gain's per-attribute terms."""
    out = Counter()
    for a, v in per.items():
        if which == "cnt":
            out["cnt_" + a] += v
        elif a[0] in "lr" and a[1:].isdigit():
            val = e.ctx.get(a)
            out["ctx_%s_%s" % (a[0], "mark" if val in (BOS, EOS) else "word")] += v
        else:
            out["ctx_" + a] += v
    return out


def cls(key, n):
    i, k, j = key
    if (i, j) == (0, n):
        return "root"
    if i == 0:
        return "lefte"
    if j == n:
        return "righte"
    return "inner"


def gold_best(n, comps, gold):
    """Highest-scoring binary tree whose every span is non-crossing with the gold spans (= contains them all)."""
    def ok(i, j):
        return all(not (a < i < b < j or i < a < j < b) for a, b in gold)
    best = {(i, i + 1): (0.0, None) for i in range(n)}
    for length in range(2, n + 1):
        for i in range(0, n - length + 1):
            j = i + length
            if not ok(i, j):
                continue
            cands = [(best[(i, k)][0] + best[(k, j)][0] + comps[(i, k, j)].gain, k) for k in range(i + 1, j)
                     if (i, k) in best and (k, j) in best]
            if cands:
                best[(i, j)] = max(cands)
    keys = []

    def walk(i, j):
        if j - i < 2:
            return
        k = best[(i, j)][1]
        keys.append((i, k, j))
        walk(i, k)
        walk(k, j)
    walk(0, n)
    return keys


def viterbi(L, n):
    keys = []

    def walk(i, j):
        if j - i < 2:
            return
        e = L._best[(i, j)][1]
        keys.append((i, e.split, j))
        walk(i, e.split)
        walk(e.split, j)
    walk(0, n)
    return keys


class Probe:
    """Wraps a learner's parse: computes the diagnostics on the chart it built, quietly."""

    def __init__(self, L, golds):
        self.L, self.golds, self.on = L, golds, True
        self.rows = []
        orig = L.parse

        def parse(tokens, *a, **k):
            r = orig(tokens, *a, **k)
            if self.on and len(tokens) >= 3:
                self.rows.append(self.measure(list(tokens), r))
            return r
        L.parse = parse

    def measure(self, toks, r):
        L, n = self.L, len(toks)
        comps, post, logZ = r["comps"], r["post"], r["logZ"]
        gold = self.golds(toks)
        keep = L._quiet
        L._quiet = True
        try:
            trees = {"comm": list(r["chosen"]), "vit": viterbi(L, n), "gold": gold_best(n, comps, gold)}
            row = {"toks": toks, "cons": construction(toks), "logZ2": logZ / LN2}
            span_post = defaultdict(float)
            for (i, k, j), p in post.items():
                span_post[(i, j)] += p
            row["gold_span_post"] = statistics.mean([span_post[s] for s in gold]) if gold else None
            for name, keys in trees.items():
                S = sum(comps[k].gain for k in keys)
                d = {"S": S, "log2P": S / L.tau - logZ / LN2, "keys": keys}
                agg = defaultdict(Counter)
                pcs = []
                for key in keys:
                    e = comps[key]
                    c = cls(key, n)
                    gc, sc, pc = decompose(L, L.cnt, e.cnt)
                    gx, sx, px = decompose(L, L.ctx, e.ctx)
                    # the factor used is _gain(cnt) + _gain(ctx); with these settings it equals gc + gx
                    for g in (c, "all"):
                        agg[g]["n"] += 1
                        agg[g]["factor"] += e.gain
                        agg[g]["cnt"] += gc
                        agg[g]["ctx"] += gx
                        agg[g]["cnt_share"] += sc
                        agg[g]["ctx_share"] += sx
                        agg[g].update(groups(e, n, "cnt", pc))
                        agg[g].update(groups(e, n, "ctx", px))
                    gx_ = groups(e, n, "ctx", px)
                    pcs.append("(%d,%d)[%s] %.1f=%.1f+%.1f (%.1f %.1f %.1f %.1f %.1f)" % (key[0], key[2], " ".join(toks[key[0]:key[2]]), e.gain, gc, gx,
                               gx_["ctx_l_mark"], gx_["ctx_l_word"], gx_["ctx_r_mark"], gx_["ctx_r_word"], gx_["ctx_cc"]))
                d["pc"] = pcs
                d["agg"] = {g: dict(v) for g, v in agg.items()}
                row[name] = d
        finally:
            L._quiet = keep
        return row


def make(mode, gr, seed, n, golds):
    cfg = json.load(open(CFG))
    if mode in ("base", "rev", "shuf"):
        from trellis2.trellis3_r233 import Trellis3R233
        return Trellis3R233(seed=seed, parse_min_bits=0, **cfg)
    if mode == "goldmem":
        from trellis2.trellis3_r233 import Trellis3R233
        return Trellis3R233(seed=seed, parse_min_bits=0, force="gold", force_gold=golds, **cfg)
    if mode == "edge1":
        from trellis2.trellis3_r233 import Trellis3R233
        return Trellis3R233(seed=seed, parse_min_bits=0, edge_once=True, **cfg)
    import r240_r13 as R13
    return R13.make_learner(mode, seed)


def summarise(rows, tag):
    out = {}
    if not rows:
        return out
    by = defaultdict(list)
    for r in rows:
        by[r["cons"]].append(r)
        by["all"].append(r)
    for c, rs in by.items():
        o = {"sents": len(rs)}
        o["gap_vit_minus_gold_bits"] = statistics.mean(r["vit"]["S"] - r["gold"]["S"] for r in rs)
        o["gap_comm_minus_gold_bits"] = statistics.mean(r["comm"]["S"] - r["gold"]["S"] for r in rs)
        o["gold_ge_comm_share"] = sum(r["gold"]["S"] >= r["comm"]["S"] - 1e-9 for r in rs) / len(rs)
        o["log2P_gold"] = statistics.mean(r["gold"]["log2P"] for r in rs)
        o["log2P_comm"] = statistics.mean(r["comm"]["log2P"] for r in rs)
        o["log2P_vit"] = statistics.mean(r["vit"]["log2P"] for r in rs)
        o["gold_span_post"] = statistics.mean(r["gold_span_post"] for r in rs if r["gold_span_post"] is not None)
        o["comm_is_vit"] = sum(sorted(r["comm"]["keys"]) == sorted(r["vit"]["keys"]) for r in rs) / len(rs)
        # mean per-sentence sums by composite class and term, committed vs gold
        for t in ("comm", "gold", "vit"):
            acc = defaultdict(float)
            for r in rs:
                for g, v in r[t]["agg"].items():
                    for kk, x in v.items():
                        acc[g + ":" + kk] += x / len(rs)
            o[t] = dict(acc)
        out[c] = o
    return out


def fmt(summ, title):
    lines = ["## " + title]
    for c in ("all", "rc", "with", "at", "plain"):
        if c not in summ:
            continue
        o = summ[c]
        lines.append("%s (%d sents): S(vit)-S(gold) %.1f bits, S(comm)-S(gold) %.1f, gold>=comm %.2f, comm==vit %.2f, log2P gold %.1f / comm %.1f / vit %.1f, "
                     "mean gold-span posterior %.3f" % (c, o["sents"], o["gap_vit_minus_gold_bits"], o["gap_comm_minus_gold_bits"], o["gold_ge_comm_share"],
                                                       o["comm_is_vit"], o["log2P_gold"], o["log2P_comm"], o["log2P_vit"], o["gold_span_post"]))
        terms = ["n", "factor", "cnt", "ctx", "cnt_share", "cnt_L", "cnt_R", "cnt_LC", "cnt_RC", "ctx_share", "ctx_l_mark", "ctx_l_word",
                 "ctx_r_mark", "ctx_r_word", "ctx_cc", "ctx_pv"]
        lines.append("  %-7s %-5s " % ("class", "tree") + " ".join("%10s" % t for t in terms))
        for g in ("all", "lefte", "righte", "inner", "root"):
            for t in ("comm", "gold"):
                v = o[t]
                lines.append("  %-7s %-5s " % (g, t) + " ".join("%10.2f" % v.get(g + ":" + x, 0.0) for x in terms))
    return lines


def run(mode, gr, seed, n):
    train, golds = data(gr, seed, n)
    L = make(mode, gr, seed, n, golds)
    order = list(range(len(train)))
    if mode == "rev":
        order = order[::-1]
    elif mode == "shuf":
        random.Random(77 + seed).shuffle(order)
    P = Probe(L, golds)
    t0 = time.time()
    if mode == "goldmem":
        P.on = False
    comm = {}
    for idx in order:
        s = train[idx]
        a0 = len(P.rows)
        L.learn(s, follows=False)
        if P.on and len(P.rows) > a0:
            P.rows[-1]["idx"] = idx
            comm[idx] = P.rows[-1]["comm"]["keys"]
    learn_s = time.time() - t0
    online = list(P.rows)
    # final memory: re-parse (quiet; parse stores nothing)
    P.rows, P.on = [], True
    L.force = None
    L._quiet = True
    final = []
    for idx in range(min(300, len(train))):
        s = train[idx]
        if len(s) < 3:
            continue
        L.parse(s)
        P.rows[-1]["idx"] = idx
        final.append(P.rows[-1])
    L._quiet = False
    res = {"mode": mode, "grammar": gr, "seed": seed, "n": n, "learn_s": round(learn_s)}
    # tree metrics of committed (online) trees, in stream order of the corpus; and of final re-parses
    if online:
        sp = {r["idx"]: {(i, j) for i, k, j in r["comm"]["keys"]} | {(0, len(r["toks"]))} for r in online}
        idxs = sorted(sp)
        res["committed_metrics"] = tree_metrics([train[i] for i in idxs], [sp[i] for i in idxs], golds)
        res["committed_prefix_share"] = share_prefix(online, "comm")
        res["gold_prefix_share"] = share_prefix(online, "gold")
        res["online"] = summarise(online, "online")
    spf = {r["idx"]: {(i, j) for i, k, j in r["comm"]["keys"]} | {(0, len(r["toks"]))} for r in final}
    idxs = sorted(spf)
    res["final_metrics"] = tree_metrics([train[i] for i in idxs], [spf[i] for i in idxs], golds)
    res["final_prefix_share"] = share_prefix(final, "comm")
    res["final"] = summarise(final, "final")
    # examples: under final memory, first sentences of each construction
    ex, seen = [], Counter()
    for r in final:
        if seen[r["cons"]] >= SHOW // 4:
            continue
        seen[r["cons"]] += 1
        ex.append({"toks": r["toks"], "cons": r["cons"], "comm": per_comp(L, r, "comm"), "gold": per_comp(L, r, "gold"),
                   "S_comm": r["comm"]["S"], "S_gold": r["gold"]["S"], "S_vit": r["vit"]["S"]})
    res["examples"] = ex
    os.makedirs(OUT, exist_ok=True)
    base = "%s/diag_%s_%s_s%d_n%d" % (OUT, mode, gr, seed, n)
    json.dump(res, open(base + ".json", "w"), indent=1)
    lines = ["# r13 diag %s %s s%d n%d (learn %ds)" % (mode, gr, seed, n, learn_s)]
    for k in ("committed_metrics", "committed_prefix_share", "gold_prefix_share", "final_metrics", "final_prefix_share"):
        if k in res:
            lines.append("%s: %s" % (k, json.dumps(res[k])))
    if "online" in res:
        lines += fmt(res["online"], "online (memory before storing each sentence)")
    lines += fmt(res["final"], "final memory, first 300 sentences re-parsed")
    lines.append("## examples (final memory): per composite span [words] factor = cnt + ctx (ctx: l_mark l_word r_mark r_word cc)")
    for x in ex:
        lines.append("%s | %s | S comm %.1f gold %.1f vit %.1f" % (x["cons"], " ".join(x["toks"]), x["S_comm"], x["S_gold"], x["S_vit"]))
        for t in ("comm", "gold"):
            lines.append("  " + t + ": " + "; ".join(x[t]))
    open(base + ".txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[:60]), flush=True)


def share_prefix(rows, t):
    a = b = 0
    for r in rows:
        n = len(r["toks"])
        for i, k, j in r[t]["keys"]:
            if (i, j) == (0, n):
                continue
            b += 1
            a += i == 0
    return a / max(b, 1)


def per_comp(L, r, t):
    return r[t]["pc"]


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))

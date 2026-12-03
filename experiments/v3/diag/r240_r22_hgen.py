"""R22 report arm R20-FC: copy of r240_hgen.py (R20 hierarchical generator, content B=16 lc=0) on the FC learner (Trellis3R240i word_cc=frame, m = env R22_M).
Output results/story_gen/r240/r22/hgen/r22hg_<tag>_<gr>_s<seed>_n<n>.json.  Original docstring follows.
Round 240 R20: hierarchical generation, words frozen left to right (registration: r240_concept_chunks.md "USER DIRECTION + R20
registration"; exact rules: "R20 implementation readings").
usage: r240_hgen.py <tag smoke|dev|test> <g1|g2> <seed> <n> <conds comma list> [<file part>]
conds: h:<naming>:<B>:<lc>  R20 leftmost-first lazy expansion; naming content (R4 count names, k=2) | context (R5 names, kc=2, k=2)
                            | contentleaf (R4 tables, own leaves) | contextleaf (R5 tables, own leaves); B = backtracking budget
                            (re-draws per try); lc = 1 left-corner weight on, 0 off
       R4                   R4 frame generator (r240_cgen7.Gram7 k=2 + r240_cgen6.Gated6, RNG stream "full:2" as r240_cgen7.py)
       R5                   R5 frame generator (r240_cgen8.Gram8 2,2 + r240_cgen8.Gated8, RNG stream "full:2:2" as r240_cgen8.py)
The learner (Trellis3R233, cfg_w5, parse_min_bits 0) is learned once; every arm reads the same memory.  On g2 the R20 arms' distinct
new sentences are re-parsed quietly by the learner (H6).  Writes results/story_gen/r240/r20/r20_<tag>_<gr>_s<seed>_n<n>[_<part>].json"""
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r230_grammar as G1  # noqa: E402
import r234_grammar2 as G2  # noqa: E402
import r240_cgen as R2  # noqa: E402
import r240_cgen2 as R2b  # noqa: E402
import r240_cgen3 as R3  # noqa: E402
import r240_cgen6 as R6  # noqa: E402
import r240_cgen7 as R7  # noqa: E402
import r240_cgen8 as R8  # noqa: E402   (sets R2b.frame = frame8: same RNG use as frame(), plus logging)
from trellis2.trellis3_r240i import Trellis3R240i  # noqa: E402

OUT = R2.OUT + "/r22/hgen"
INF = float("inf")
ROOT = ("ROOT", 0)
LO = 3


def struct(t):
    try:
        return tuple(G2.TAG[w] for w in t)
    except KeyError:
        return None


def minlen(part):
    """fewest words a pending part can yield: a chunk (K) or the root >= 2 (a rule has two parts), a context part (C) >= 1."""
    return 1 if part[0] == "C" else 2


class HGen(R3.Gated):
    """Leftmost-first lazy expansion.  The derivation is a stack of pending parts (leftmost on top).  The top part is expanded:
    ROOT -> a content concept K by committed root counts; K -> one of its rules (pl, pr) by committed counts; C (context / slot
    concept) -> its word slot or a chunk K that stood under it, by committed counts (R2b.frame's word-vs-chunk rule).  With lc on,
    every option's count is multiplied by its left-corner fit to the frozen left context (see fit()).  A word slot is filled by
    the R4/R5 product-of-experts fill (slot concept x reader on the frozen left context x pair gate; end read iff the stack is
    empty after it), accepted w.p. min(1, Z) and frozen.  Dead end = a choice with no feasible option left, or a rejected fill:
    the most recent choice since the last frozen word is re-drawn among its untried options (budget B re-draws per try); no
    choice left / budget spent -> the try fails.  The sentence ends when the stack empties."""

    def __init__(self, gram, rd, L, B, lc, maxd, hi):
        super().__init__(gram, rd, L)
        self.B, self.lc, self.maxd, self.hi = B, lc, maxd, hi
        self.vocab = sorted(self.root)
        self.wix = {w: i for i, w in enumerate(self.vocab)}
        self.pr = np.array([self.root[w] / self.rtot for w in self.vocab])
        self.mcache = {}
        self.logs, self.ders = {}, {}
        self._lc_build()

    # ---- left corners: LC(part) = distribution of the first word the grammar's tables give the part (least fixed point)
    def _lc_build(self):
        g = self.g
        parts = set(g.words) | set(g.chunks)
        for K, rl in g.rules.items():
            parts.add(K)
            for a, b in rl:
                parts.add(a)
                parts.add(b)
        for ch in g.chunks.values():
            parts.update(ch)
        parts = sorted(parts)
        pix = {p: i for i, p in enumerate(parts)}
        P, V = len(parts), len(self.vocab)
        Bm = np.zeros((P, V))
        rows, cols, vals = [], [], []
        for p in parts:
            if p[0] == "K":
                rl = g.rules.get(p)
                if rl:
                    tot = sum(rl.values())
                    for (a, b), c in rl.items():
                        rows.append(pix[p]); cols.append(pix[a]); vals.append(c / tot)
            else:
                w, ch = g.words.get(p) or {}, g.chunks.get(p) or {}
                T = sum(w.values()) + sum(ch.values())
                if T <= 0:
                    continue
                for word, c in w.items():
                    Bm[pix[p], self.wix[word]] += c / T
                for K, c in ch.items():
                    rows.append(pix[p]); cols.append(pix[K]); vals.append(c / T)
        A = sp.csr_matrix((vals, (rows, cols)), shape=(P, P))
        X = Bm.copy()
        it = 0
        for it in range(500):
            Xn = Bm + A @ X
            d = float(np.abs(Xn - X).max()) if P else 0.0
            X = Xn
            if d < 1e-10:
                break
        self.pix, self.LC = pix, X
        self.lc_info = {"parts": P, "vocab": V, "iters": it + 1, "mean_mass": float(X.sum(1).mean()) if P else 0.0}

    def mvec(self, out, end):
        key = (tuple(out[-5:]), len(out) < 5, end)
        v = self.mcache.get(key)
        if v is None:
            M = self.rd.read(out, end)
            l1 = out[-1] if out else R2b.BOS
            v = np.zeros(len(self.vocab))
            for w, m in M.items():
                i = self.wix.get(w)
                if i is not None and self.ok(l1, w):
                    v[i] = m / self.pr[i]
            self.mcache[key] = v
        return v

    def fit(self, part, out):
        """left-corner fit of a chunk / rule option: sum_w LC(part)(w) * M(w | frozen left context) / P_root(w) * gate(l1, w)
        (the fill's Z with the part's left-corner distribution in place of the slot concept's words)."""
        i = self.pix.get(part)
        if i is None:
            return 0.0
        return float(self.LC[i] @ self.mvec(out, False))

    def fill_dict(self, C, out, end):
        """R4/R5 fill (r240_cgen6.Gated6.try1): weights over the slot concept's words, and Z."""
        wc = self.g.words.get(C)
        if not wc:
            return {}, 0.0
        M = self.rd.read(out, end)
        l1 = out[-1] if out else R2b.BOS
        ws = {w: (wc[w] / self.tot[C]) * m / (self.root[w] / self.rtot) for w, m in M.items() if w in wc and self.ok(l1, w)}
        return ws, sum(ws.values())

    def expandable(self, part):
        if part[0] == "K":
            return bool(self.g.rules.get(part))
        return bool(self.g.words.get(part)) or bool(self.g.chunks.get(part))

    def options(self, stack, out):
        part, d = stack[0]
        rest = stack[1:]
        pend = sum(minlen(p) for p, _ in rest)
        nl = len(out)
        opts = []
        if part == ROOT or part[0] == "C":
            if part[0] == "C":
                wc = self.g.words.get(part)
                tw = sum(wc.values()) if wc else 0.0
                if tw > 0:
                    ws, Z = self.fill_dict(part, out, not rest)
                    feas = nl + 1 + pend <= self.hi
                    opts.append((("w", ws, Z), (tw * (Z if self.lc else 1.0)) if feas else 0.0))
                ch = self.g.chunks.get(part) or {}
            else:
                ch = self.g.roots
            for K, c in ch.items():
                feas = nl + 2 + pend <= self.hi and d + 1 <= self.maxd and self.expandable(K)
                opts.append((("k", K), (c * (self.fit(K, out) if self.lc else 1.0)) if feas else 0.0))
        else:
            for (pl, pr), c in (self.g.rules.get(part) or {}).items():
                feas = (nl + minlen(pl) + minlen(pr) + pend <= self.hi and d + 1 <= self.maxd
                        and self.expandable(pl) and self.expandable(pr))
                opts.append((("r", (pl, pr)), (c * (self.fit(pl, out) if self.lc else 1.0)) if feas else 0.0))
        return opts

    def try1(self, rng):
        st = self.stat
        st["tries"] += 1
        out, dec = [], []
        cps = []
        used, dead = 0, 0

        def new_cp(stack):
            return {"stack": stack, "dec": len(dec), "opts": self.options(stack, out), "ex": set()}

        def untried(cp):
            return any(i not in cp["ex"] and w > 0 for i, (_, w) in enumerate(cp["opts"]))

        def advance(cp):
            """draw an untried option of cp and apply it: new stack, or None (dead end)."""
            av = [(i, w) for i, (_, w) in enumerate(cp["opts"]) if i not in cp["ex"] and w > 0]
            if not av:
                return None
            t = rng.random() * sum(w for _, w in av)
            for i, w in av:
                t -= w
                if t <= 0:
                    break
            cp["ex"].add(i)
            o = cp["opts"][i][0]
            del dec[cp["dec"]:]
            part, d = cp["stack"][0]
            rest = cp["stack"][1:]
            if o[0] == "k":
                dec.append(("R" if part == ROOT else "Cc", part, o[1]))
                return ((o[1], d + 1),) + rest
            if o[0] == "r":
                pl, pr = o[1]
                dec.append(("K", part, (pl, pr)))
                return ((pl, d + 1), (pr, d + 1)) + rest
            ws, Z = o[1], o[2]
            st["slot_try"] += 1
            if Z <= 0 or rng.random() >= min(1.0, Z):
                st["fill_reject"] += 1
                return None
            st["slot_acc"] += 1
            t = rng.random() * Z
            for w, x in ws.items():
                t -= x
                if t <= 0:
                    break
            out.append(w)
            dec.append(("Cw", part, w))
            cps.clear()                                     # the word is frozen: no choice before it is ever revisited
            return rest

        cps.append(new_cp(((ROOT, 0),)))
        while True:
            ns = advance(cps[-1])
            if ns is None:
                dead += 1
                st["dead_end"] += 1
                while cps and not untried(cps[-1]):
                    cps.pop()
                if not cps:
                    st["fail_exhausted"] += 1
                    return None
                if used >= self.B:
                    st["fail_budget"] += 1
                    return None
                used += 1
                st["redraws"] += 1
                continue
            if not ns:
                break
            cps.append(new_cp(ns))
        if len(out) < LO:
            st["short"] += 1
            return None
        der = self.build(dec)
        t = tuple(out)
        if t not in self.logs:
            k = Counter(x[0] for x in dec)
            self.ders[t] = der
            self.logs[t] = {"der": self.show(der), "n_word": k["Cw"], "n_chunk": k["Cc"], "n_rule": k["K"], "redraws": used, "dead_ends": dead}
        st["ok_try"] += 1
        st["ok_redraws"] += used
        return out, der

    @staticmethod
    def build(dec):
        def b(i):
            kind, part, x = dec[i]
            if kind == "R":
                return b(i + 1)
            if kind == "K":
                left, j = b(i + 1)
                right, j = b(j)
                return ("K", part, [left, right]), j
            if kind == "Cw":
                return ("W", part, x), i + 1
            sub, j = b(i + 1)
            return ("CC", part, sub), j
        return b(0)[0]

    def show(self, d):
        g = self.g
        kind, part, x = d
        if kind == "K":
            return "K%d[%dy](%s)" % (part[1], len(g.ky.get(part[1], ())), " ".join(self.show(y) for y in x))
        if kind == "W":
            return "%s%d[%dw]:%s" % (part[0], part[1], len(g.cw.get(part[1], ())), x)
        return "%s%d{%s}" % (part[0], part[1], self.show(x))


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


def pair_agree(bs):
    m = len(bs)
    if m < 2:
        return None
    same = sum(1 for i in range(m) for j in range(i + 1, m) if bs[i] == bs[j])
    return same / (m * (m - 1) / 2)


def h6(L, train, sents_by_cond, seed, n, cap=20):
    """quiet re-parse; per POS pattern (>= 2 distinct generated sentences): pairwise share of identical bracketings among up to `cap`
    generated sentences, and among up to `cap` distinct training sentences of the same pattern (same sample for every arm)."""
    L.edge_exact = False
    L._quiet = True
    pc = {}

    def br(t):
        if t not in pc:
            r = L.parse(list(t))
            pc[t] = (frozenset((i, j) for i, k, j in r["chosen"]), [list(x) for x in r["chosen"]])
        return pc[t]
    trp = defaultdict(list)
    for t in sorted({tuple(s) for s in train}):
        trp[struct(t)].append(t)
    out = {}
    t0 = time.time()
    for c, sl in sents_by_cond.items():
        byp = defaultdict(list)
        for s in sl:
            t = tuple(s.split())
            byp[struct(t)].append(t)
        rng = random.Random("h6-%d-%d-%s" % (seed, n, c))
        rows = []
        for p in sorted(byp, key=lambda x: " ".join(x)):
            g = sorted(byp[p])
            if len(g) < 2:
                continue
            g = rng.sample(g, min(cap, len(g)))
            gb = [br(t) for t in g]
            row = {"pattern": " ".join(p), "new": p not in trp, "n_gen": len(byp[p]), "gen_agree": pair_agree([x[0] for x in gb]),
                   "n_train": len(trp.get(p, ())), "train_agree": None,
                   "gen_examples": [brackets(list(t), x[1]) for t, x in list(zip(g, gb))[:3]]}
            tr = trp.get(p, [])
            if len(tr) >= 2:
                ts = random.Random("h6tr-%d-%d-%s" % (seed, n, " ".join(p))).sample(tr, min(cap, len(tr)))
                tb = [br(t) for t in ts]
                row["train_agree"] = pair_agree([x[0] for x in tb])
                row["train_examples"] = [brackets(list(t), x[1]) for t, x in list(zip(ts, tb))[:2]]
            rows.append(row)
        both = [r for r in rows if r["train_agree"] is not None]
        newp = [r for r in rows if r["new"]]
        out[c] = {"rows": rows, "patterns_both": len(both),
                  "gen_agree_both": float(np.mean([r["gen_agree"] for r in both])) if both else None,
                  "train_agree_both": float(np.mean([r["train_agree"] for r in both])) if both else None,
                  "patterns_new": len(newp), "gen_agree_new": float(np.mean([r["gen_agree"] for r in newp])) if newp else None}
    L._quiet = False
    L.edge_exact = True
    return out, {"parses": len(pc), "secs": round(time.time() - t0)}


def main():
    tag, gr, seed, n, conds = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5].split(",")
    part = sys.argv[6] if len(sys.argv) > 6 and sys.argv[6] else None
    os.makedirs(OUT, exist_ok=True)
    cfg = json.load(open("experiments/v3/results/story_gen/r214p01/cfg_w5.json"))
    if gr == "g2":
        train = [s for s, _ in G2.load_corpus_full(seed, n)["train"]][:n]
        judge, hi, maxd = G2.judge, 14, 20
    else:
        train = [s for s, _ in G1.load_corpus(seed, n)["train"]][:n]
        judge, hi, maxd = G1.judge, 8, R2.MAXD
    R6.LO, R6.HI, R2.MAXD = 3, hi, maxd
    seen = {tuple(s) for s in train}
    t0 = time.time()
    cfg = {k_: v_ for k_, v_ in cfg.items() if k_ != "word_cc"}
    L = Trellis3R240i(seed=seed, parse_min_bits=0, word_cc="frame", frame_m=float(os.environ.get("R22_M", "1")), **cfg)    # R22: FC learner
    EXP = []
    for s in train:
        a0 = len(L.records)
        L.learn(s, follows=False)
        EXP.append((list(s), a0, len(L.records)))
    print(json.dumps({"seed": seed, "n": n, "grammar": gr, "learn s": round(time.time() - t0), "records": len(L.records)}), flush=True)
    L.edge_exact = True
    rd = R2b.Reader(L)
    res = {"seed": seed, "n": n, "grammar": gr, "tag": tag, "conds": {}, "stats": {}, "grammar_stats": {}, "sent_log": {}, "lc_info": {}}
    trs = {struct(x) for x in train} if gr == "g2" else set()
    h6_in = {}
    for cd in conds:
        t1 = time.time()
        if cd == "R4":
            gram = R7.Gram7(L, EXP, 2)
            gram.fc = Counter()
            g = R6.Gated6(gram, rd, L, "full")
            R2b.show = R7.make_show(gram)
            c0 = R7.run("full:2", lambda r, s_, g=g: g.gen(r, s_), seen, seed, n, judge)
            ders = {}
        elif cd == "R5":
            gram = R8.Gram8(L, EXP, 2, 2, gr == "g2")
            g = R8.Gated8(gram, rd, L, "full")
            R2b.show = R8.make_show(gram)
            c0 = R7.run("full:2:2", lambda r, s_, g=g: g.gen(r, s_), seen, seed, n, judge)
            ders = g.ders
        else:
            _, naming, B, lc = cd.split(":")
            if naming == "content":
                gram = R7.Gram7(L, EXP, 2)
            elif naming == "contentleaf":
                gram = R7.Gram7(L, EXP, INF)
            elif naming == "context":
                gram = R8.Gram8(L, EXP, 2, 2, gr == "g2")
            elif naming == "contextleaf":
                gram = R8.Gram8(L, EXP, INF, INF, gr == "g2")
            else:
                raise ValueError(naming)
            g = HGen(gram, rd, L, int(B), int(lc), maxd, hi)
            R2b.show = g.show
            res["lc_info"][cd] = g.lc_info
            c0 = R7.run(cd, lambda r, s_, g=g: g.gen(r, s_), seen, seed, n, judge)
            ders = g.ders
            keep = {s for s, _ in c0["sentences"]}
            res["sent_log"][cd] = {" ".join(t): v for t, v in g.logs.items() if " ".join(t) in keep}
            if gr == "g2" and naming in ("content", "context"):
                h6_in[cd] = [s for s, _ in c0["sentences"]]
        res["conds"][cd] = c0
        if gr == "g2":
            newsem = sorted(t for t, lb in c0["sentences"] if lb == "sem" and struct(t.split()) not in trs)
            rr = random.Random("newder-%d-%d-%s" % (seed, n, cd))
            c0["new_struct_sem"] = len(newsem)
            c0["new_struct_samples"] = [[t, R2b.show(ders[tuple(t.split())]) if tuple(t.split()) in ders else None] for t in rr.sample(newsem, min(15, len(newsem)))]
        res["grammar_stats"][cd] = dict(gram.stats(), sentence_records=len(gram.sents))
        res["stats"][cd] = dict(g.stat)
        res["stats"][cd]["secs"] = round(time.time() - t1)
        print(json.dumps({"cond": cd, **{x: c0[x] for x in ("written", "distinct_new", "syn", "sem", "non")}, "new_struct_sem": c0.get("new_struct_sem"),
                          "stat": res["stats"][cd], "lc": res["lc_info"].get(cd)}), flush=True)
    if h6_in:
        res["h6"], res["h6_info"] = h6(L, train, h6_in, seed, n)
        print(json.dumps({"h6": {c: {k: v for k, v in d.items() if k != "rows"} for c, d in res["h6"].items()}, "info": res["h6_info"]}), flush=True)
    fn = "%s/r22hg_%s_%s_s%d_n%d%s.json" % (OUT, tag, gr, seed, n, "_" + part if part else "")
    json.dump(res, open(fn, "w"), indent=1)
    print("wrote", fn, flush=True)


if __name__ == "__main__":
    main()

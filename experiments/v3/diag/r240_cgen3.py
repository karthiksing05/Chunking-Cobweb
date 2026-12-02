"""Round 240 R2c: committed chunks, best-level concept names, product-of-experts fill + Z rule + pair gate, same 50-try loop
(registration: r240_concept_chunks.md "R2c registration").  usage: r240_cgen3.py <tag> <seed> <n>
Conditions: best (committed rules, best names), leaf (committed rules, every name = own leaf), allcand (R2b posterior-weighted rule set, best names).
Writes results/story_gen/r240/r2c_<tag>_s<seed>_n<n>.json"""
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r230_grammar as G  # noqa: E402
import r240_cgen as R2  # noqa: E402
import r240_cgen2 as R2b  # noqa: E402
from trellis2.trellis3 import FILL, LN2, log_prob  # noqa: E402
from trellis2.trellis3_r233 import Trellis3R233  # noqa: E402

OUT, ATT, LO, HI, TRIES = R2.OUT, R2.ATT, R2.LO, R2.HI, 50


def committed(e):
    """'w' / 'c' if the element holds a FILL statistic of the learner's committed analysis, else None."""
    for tree, attr, value, w in e.pas:
        if attr == FILL and value[0] in ("w", "c") and (value[0] == "w" or value[1] == e.rid):
            return value[0]
    return None


class Gram3:
    """Same interface as R2.Grammar (rules, roots, words, chunks) built with best / leaf names from committed or all records."""
    def __init__(self, L, EXP, naming, commit):
        self.L, self.naming, self.commit = L, naming, commit
        self.memo = {}
        self.croot, self.xroot = L.cnt.root, L.ctx.root
        rules, roots, words, chunks = defaultdict(Counter), Counter(), defaultdict(Counter), defaultdict(Counter)
        self.yields = defaultdict(set)
        skipped = 0
        for toks, a0, a1 in EXP:
            for e in L.records[a0:a1]:
                if commit:
                    kind, w = committed(e), 1.0
                    if kind is None:
                        continue
                else:
                    w = e.weight
                    kind = "w" if e.token is not None else "c"
                    if w <= 0:
                        continue
                if e.token is not None:
                    if e.leaf is not None:
                        words[self.cname(e)][e.token] += w
                    continue
                if e.cleaf is None or e.leaf is None:
                    continue
                K = self.kname(e)
                pl, pr = self.part(e.left), self.part(e.right)
                if pl is None or pr is None:
                    skipped += 1
                    continue
                rules[K][(pl, pr)] += w
                self.yields[K].add(tuple(toks[e.span[0]:e.span[1]]))
                if e.span == (0, len(toks)):
                    roots[K] += w
                chunks[self.cname(e)][K] += w
        self.rules, self.roots, self.words, self.chunks, self.skipped = rules, roots, words, chunks, skipped

    def _best(self, node, x, root):
        rc = max(root.count, 1e-9)
        best, bn = -1e18, node
        n = node
        while n is not None:
            s = math.log2(max(n.count, 1e-9) / rc) + log_prob(n, x, root, self.L.alpha) / LN2
            if s > best:
                best, bn = s, n
            n = n.parent
        return bn

    def cname(self, e):
        key = ("C", id(e))
        if key not in self.memo:
            leaf = e.leaf
            node = leaf if self.naming == "leaf" or not e.ctx else self._best(leaf, e.ctx, self.xroot)
            self.memo[key] = ("C", node.id)
        return self.memo[key]

    def kname(self, e):
        key = ("K", id(e))
        if key not in self.memo:
            leaf = e.cleaf
            node = leaf if self.naming == "leaf" or not e.cnt else self._best(leaf, e.cnt, self.croot)
            self.memo[key] = ("K", node.id)
        return self.memo[key]

    def part(self, p):
        if p.token is None and p.cleaf is not None and p.cnt is not None or (p.token is None and p.cleaf is not None):
            return self.kname(p)
        return self.cname(p) if p.leaf is not None else None

    def stats(self):
        wc = self.words
        tw = sum(sum(v.values()) for v in wc.values())
        return {"K": len(self.rules), "rules": sum(len(v) for v in self.rules.values()), "roots": len(self.roots),
                "slot_classes": len(wc), "chunk_classes": len(self.chunks), "skipped": self.skipped,
                "distinct_words_per_slot_class": sum(len(v) for v in wc.values()) / max(len(wc), 1),
                "distinct_words_per_slot_class_tokenweighted": sum(len(v) * sum(v.values()) for v in wc.values()) / max(tw, 1e-9),
                "distinct_yields_per_chunk_concept": sum(len(v) for v in self.yields.values()) / max(len(self.yields), 1),
                "rules_per_chunk_concept": sum(len(v) for v in self.rules.values()) / max(len(self.rules), 1)}


class Gated(R2b.Filled):
    def __init__(self, gram, rd, L):
        super().__init__(gram, rd)
        w, ix, M = L.type_licence(near=None)
        st = set(getattr(L, "_pair_counts", {}))
        vals = sorted(float(M[ix[a], ix[b]]) for a, b in st if a in ix and b in ix)
        self.med = vals[min(len(vals) - 1, int(len(vals) * 0.5))] if vals else 0.0
        self.st, self.ix, self.M = st, ix, M

    def ok(self, l1, w):
        if l1 == R2b.BOS or (l1, w) in self.st:
            return True
        return l1 in self.ix and w in self.ix and float(self.M[self.ix[l1], self.ix[w]]) >= self.med > 0

    def try1(self, rng):
        self.stat["tries"] += 1
        f = R2b.frame(self.g, rng)
        if f is None:
            self.stat["frame_fail"] += 1
            return None
        slots, der = f
        if not (LO <= len(slots) <= HI):
            self.stat["length"] += 1
            return None
        out = []
        for i, cell in enumerate(slots):
            c = cell[0]
            wc = self.g.words.get(c)
            if not wc:
                self.stat["no_words"] += 1
                return None
            M = self.rd.read(out, i == len(slots) - 1)
            l1 = out[-1] if out else R2b.BOS
            ws = {w: (wc[w] / self.tot[c]) * m / (self.root[w] / self.rtot) for w, m in M.items() if w in wc and self.ok(l1, w)}
            Z = sum(ws.values())
            if Z <= 1:
                self.stat["z_abandon"] += 1
                return None
            t = rng.random() * Z
            for w, x in ws.items():
                t -= x
                if t <= 0:
                    break
            out.append(w)
            cell[1] = w
        return out, der

    def gen(self, rng, seen):
        for k in range(TRIES):
            r = self.try1(rng)
            if r is not None and tuple(r[0]) not in seen:
                self.stat["ok"] += 1
                self.stat["tries_used"] += k + 1
                return r
        self.stat["failed_attempts"] += 1
        self.stat["tries_used"] += TRIES
        return None


def run(name, gen, seen, seed, n):
    rng = random.Random(f"{seed}-{n}-{name}")
    uniq, written = {}, 0
    for _ in range(ATT):
        r = gen(rng, seen)
        if r is None:
            continue
        written += 1
        t = tuple(r[0])
        if t not in uniq:
            uniq[t] = r[1]
    lab = {t: G.judge(list(t)) for t in uniq}
    c = Counter(v[0] for v in lab.values())
    res = {"attempts": ATT, "written": written, "distinct_new": len(uniq), "non": c["non"], "syn": c["syn"], "sem": c["sem"],
           "syn_consistent": c["syn"] + c["sem"],
           "syn_share": (c["syn"] + c["sem"]) / len(uniq) if uniq else None,
           "sem_share": c["sem"] / (c["syn"] + c["sem"]) if c["syn"] + c["sem"] else None,
           "non_detail": dict(Counter(v[1] for v in lab.values() if v[0] == "non")),
           "sentences": [[" ".join(t), lab[t][0]] for t in sorted(uniq)]}
    srng = random.Random(f"samples-{seed}-{n}-{name}")
    keys = sorted(uniq)
    res["samples"] = [[" ".join(t), lab[t][0]] for t in srng.sample(keys, min(15, len(keys)))]
    res["derivations"] = [[" ".join(t), R2b.show(uniq[t])] for t in srng.sample(keys, min(5, len(keys))) if uniq[t] is not None]
    return res


def main():
    tag, seed, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    os.makedirs(OUT, exist_ok=True)
    cfg = json.load(open("experiments/v3/results/story_gen/r214p01/cfg_w5.json"))
    train = [s for s, _ in G.load_corpus(seed, n)["train"]][:n]
    seen = {tuple(s) for s in train}
    t0 = time.time()
    L = Trellis3R233(seed=seed, parse_min_bits=0, **cfg)
    EXP = []
    for s in train:
        a0 = len(L.records)
        L.learn(s, follows=False)
        EXP.append((list(s), a0, len(L.records)))
    nc = sum(1 for r in L.records if r.token is None and committed(r))
    print(json.dumps({"seed": seed, "n": n, "learn s": round(time.time() - t0), "records": len(L.records), "committed composites": nc}), flush=True)
    L.edge_exact = True
    rd = R2b.Reader(L)
    res = {"seed": seed, "n": n, "conds": {}, "stats": {}, "grammar": {}}
    for name, naming, commit in (("best", "best", True), ("leaf", "leaf", True), ("allcand", "best", False)):
        gram = Gram3(L, EXP, naming, commit)
        g = Gated(gram, rd, L)
        t1 = time.time()
        res["conds"][name] = run(name, lambda r, s_, g=g: g.gen(r, s_), seen, seed, n)
        res["grammar"][name] = gram.stats()
        res["stats"][name] = dict(g.stat)
        res["stats"][name]["secs"] = round(time.time() - t1)
        c = res["conds"][name]
        print(json.dumps({"cond": name, **{k: c[k] for k in ("written", "distinct_new", "syn", "sem", "non")}, "stat": res["stats"][name], "grammar": res["grammar"][name]}), flush=True)
    json.dump(res, open("%s/r2c_%s_s%d_n%d.json" % (OUT, tag, seed, n), "w"), indent=1)


if __name__ == "__main__":
    main()

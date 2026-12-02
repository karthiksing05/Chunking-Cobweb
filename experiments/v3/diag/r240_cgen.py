"""Round 240 R2: generation by expanding chunks made of concepts (registration: results/story_gen/r240_concept_chunks.md, "R2 registration").
usage: r240_cgen.py <tag dev|test> <seed> <n> <bands comma list>      (repo root, compute node, env trellis)
Learner as r240_d1.py. Concept grammar read from the trained learner, no gold; judge = r230_grammar.judge.
Conditions: concept_b<b> for each band, leaf (b=inf), root (b=0), flat (class-bigram chain), tree (L.generate_tree).
Writes experiments/v3/results/story_gen/r240/r2_<tag>_s<seed>_n<n>.json"""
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
from trellis2.trellis3_r233 import Trellis3R233  # noqa: E402

OUT = "experiments/v3/results/story_gen/r240"
ATT, MAXD, LO, HI = 1600, 12, 3, 8
INF = float("inf")


class Grammar:
    def __init__(self, L, EXP, b):
        self.b, self.L = b, L
        self.croot, self.xroot = max(L.cnt.root.count, 1e-9), max(L.ctx.root.count, 1e-9)
        self.memo = {}
        rules = defaultdict(Counter)       # K -> Counter{(partL, partR): w}
        roots = Counter()                  # K -> weight of whole-sentence composites
        words = defaultdict(Counter)       # class id -> Counter{token: w}
        chunks = defaultdict(Counter)      # class id -> Counter{K: w}
        skipped = 0
        for toks, a0, a1 in EXP:
            for e in L.records[a0:a1]:
                if e.weight <= 0:
                    continue
                if e.token is not None:
                    if e.leaf is not None:
                        words[self.cname(e.leaf)][e.token] += e.weight
                    continue
                if e.cleaf is None:
                    continue
                K = self.kname(e.cleaf)
                pl, pr = self.part(e.left), self.part(e.right)
                if pl is None or pr is None:
                    skipped += 1
                    continue
                rules[K][(pl, pr)] += e.weight
                if e.span == (0, len(toks)):
                    roots[K] += e.weight
                if e.leaf is not None:
                    chunks[self.cname(e.leaf)][K] += e.weight
        self.rules, self.roots, self.words, self.chunks, self.skipped = rules, roots, words, chunks, skipped

    def _name(self, tag, leaf, root_count):
        key = (tag, leaf.id)
        r = self.memo.get(key)
        if r is None:
            path = []
            n = leaf
            while n is not None:
                path.append(n)
                n = n.parent
            path.reverse()                                   # root -> leaf
            r = leaf.id
            for n in path:
                if -math.log2(max(n.count, 1e-9) / root_count) >= self.b:
                    r = n.id
                    break
            self.memo[key] = r
        return r

    def kname(self, leaf):
        return ("K", self._name("K", leaf, self.croot))

    def cname(self, leaf):
        return ("C", self._name("C", leaf, self.xroot))

    def part(self, p):
        if p.token is not None:
            return self.cname(p.leaf) if p.leaf is not None else None
        if p.cleaf is not None:
            return self.kname(p.cleaf)
        return self.cname(p.leaf) if p.leaf is not None else None

    def stats(self):
        return {"K": len(self.rules), "rules": sum(len(v) for v in self.rules.values()), "roots": len(self.roots),
                "classes_with_words": len(self.words), "classes_with_chunks": len(self.chunks), "skipped": self.skipped}


def draw(rng, ctr):
    tot = sum(ctr.values())
    t = rng.random() * tot
    for k, w in ctr.items():
        t -= w
        if t <= 0:
            return k
    return k


def generate(gram, rng):
    """-> (words, derivation) or None."""
    out = []

    def expand(part, d):
        if d > MAXD or len(out) > 30:
            raise LookupError
        tag = part[0]
        if tag == "K":
            rl = gram.rules.get(part)
            if not rl:
                raise LookupError
            l, r = draw(rng, rl)
            return (part, [expand(l, d + 1), expand(r, d + 1)])
        w, c = gram.words.get(part), gram.chunks.get(part)
        tw = sum(w.values()) if w else 0.0
        tc = sum(c.values()) if c else 0.0
        if tw + tc <= 0:
            raise LookupError
        if rng.random() * (tw + tc) < tw:
            t = draw(rng, w)
            out.append(t)
            return (part, t)
        return (part, expand(draw(rng, c), d + 1))

    if not gram.roots:
        return None
    try:
        der = expand(draw(rng, gram.roots), 0)
    except (LookupError, RecursionError):
        return None
    return out, der


class Flat:
    def __init__(self, gram, EXP):
        self.words, self.next = gram.words, defaultdict(Counter)
        for toks, a0, a1 in EXP:
            cls = {}
            for e in gram.L.records[a0:a1]:
                if e.token is not None and e.leaf is not None and e.span[0] not in cls:
                    cls[e.span[0]] = gram.cname(e.leaf)
            if len(cls) != len(toks):
                continue
            seq = ["^"] + [cls[i] for i in range(len(toks))] + ["$"]
            for a, c in zip(seq, seq[1:]):
                self.next[a][c] += 1

    def gen(self, rng):
        out, cur = [], "^"
        while len(out) <= 30:
            nx = self.next.get(cur)
            if not nx:
                return None
            cur = draw(rng, nx)
            if cur == "$":
                return out, None
            out.append(draw(rng, self.words[cur]))
        return None


def run_cond(name, genf, seen, seed, n):
    rng = random.Random(f"{seed}-{n}-{name}")
    written = new = 0
    uniq = {}
    for _ in range(ATT):
        r = genf(rng)
        if r is None:
            continue
        words, der = r
        if not (LO <= len(words) <= HI):
            continue
        written += 1
        t = tuple(words)
        if t in seen:
            continue
        new += 1
        if t not in uniq:
            uniq[t] = der
    lab = {t: G.judge(list(t))[0] for t in uniq}
    c = Counter(lab.values())
    res = {"attempts": ATT, "written": written, "new_with_repeats": new, "distinct_new": len(uniq),
           "non": c["non"], "syn": c["syn"], "sem": c["sem"],
           "syn_consistent": c["syn"] + c["sem"],
           "syn_share": (c["syn"] + c["sem"]) / len(uniq) if uniq else None,
           "sem_share": c["sem"] / (c["syn"] + c["sem"]) if c["syn"] + c["sem"] else None}
    res["sentences"] = [[" ".join(t), lab[t]] for t in sorted(uniq)]
    srng = random.Random(f"samples-{seed}-{n}-{name}")
    keys = sorted(uniq)
    pick = srng.sample(keys, min(15, len(keys)))
    res["samples"] = [[" ".join(t), lab[t]] for t in pick]
    res["derivations"] = [[" ".join(t), show(uniq[t])] for t in srng.sample(keys, min(5, len(keys))) if uniq[t] is not None]
    return res


def show(d):
    part, sub = d
    nm = "%s%d" % (part[0], part[1])
    if isinstance(sub, str):
        return "%s:%s" % (nm, sub)
    if isinstance(sub, list):
        return "%s(%s)" % (nm, " ".join(show(x) for x in sub))
    return "%s[%s]" % (nm, show(sub))


def main():
    tag, seed, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    bands = [float(x) for x in sys.argv[4].split(",") if x]
    os.makedirs(OUT, exist_ok=True)
    cfg = json.load(open("experiments/v3/results/story_gen/r214p01/cfg_w5.json"))
    C = G.load_corpus(seed, n)
    train = [s for s, _ in C["train"]][:n]
    assert len(train) == n
    seen = {tuple(s) for s in train}
    t0 = time.time()
    L = Trellis3R233(seed=seed, parse_min_bits=0, **cfg)
    EXP = []
    for s in train:
        a0 = len(L.records)
        L.learn(s, follows=False)
        EXP.append((list(s), a0, len(L.records)))
    print(json.dumps({"seed": seed, "n": n, "learn s": round(time.time() - t0), "records": len(L.records)}), flush=True)
    res = {"seed": seed, "n": n, "tag": tag, "conds": {}, "grammar": {}}
    conds = [("concept_b%g" % b, b) for b in bands] + [("leaf", INF), ("root", 0.0)]
    flat = None
    for name, b in conds:
        gram = Grammar(L, EXP, b)
        res["grammar"][name] = gram.stats()
        res["conds"][name] = run_cond(name, lambda r, g=gram: generate(g, r), seen, seed, n)
        if name == "leaf":
            pass
        r = res["conds"][name]
        print(json.dumps({"cond": name, **{k: r[k] for k in ("written", "distinct_new", "syn", "sem", "non")}, "grammar": res["grammar"][name]}), flush=True)
    gram = Grammar(L, EXP, bands[0] if bands else 5.0)
    res["conds"]["flat"] = run_cond("flat", Flat(gram, EXP).gen, seen, seed, n)
    ix = L.concept_index()

    def tree_gen(rng):
        o = L.generate_tree(rng, index=ix, fill_name=False, choose="leaf")
        return (list(o), None) if o else None
    res["conds"]["tree"] = run_cond("tree", tree_gen, seen, seed, n)
    for k in ("flat", "tree"):
        r = res["conds"][k]
        print(json.dumps({"cond": k, **{x: r[x] for x in ("written", "distinct_new", "syn", "sem", "non")}}), flush=True)
    json.dump(res, open("%s/r2_%s_s%d_n%d.json" % (OUT, tag, seed, n), "w"), indent=1)


if __name__ == "__main__":
    main()

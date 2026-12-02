"""Round 240 R4: count-named concept chunks, grammar 1 and grammar 2 (registration: r240_concept_chunks.md "R4 registration").
usage: r240_cgen7.py <tag dev|test|smoke> <g1|g2> <seed> <n> <conds comma list>   conds: full:<k> | stored:<k> | leaf   (k = distinct committed fillers)
Name of an element = the first node (leaf included) on its leaf->root path whose committed subtree holds >= k distinct fillers (context tree:
distinct committed words; content tree: distinct word yields of committed composites); none -> the root.  leaf = own leaf.
Everything else is R3 (r240_cgen6.py): committed composites, product-of-experts fill + pair gate, slot accepted w.p. min(1, Z), 50 tries, 1,600 attempts."""
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r230_grammar as G1  # noqa: E402
import r234_grammar2 as G2  # noqa: E402
import r240_cgen as R2  # noqa: E402
import r240_cgen2 as R2b  # noqa: E402
import r240_cgen3 as R3  # noqa: E402
import r240_cgen6 as R6  # noqa: E402
from trellis2.trellis3_r233 import Trellis3R233  # noqa: E402

OUT = R2.OUT
INF = float("inf")


def path_of(leaf):
    out, n = [], leaf
    while n is not None:
        out.append(n)
        n = n.parent
    return out


class Gram7(R6.Gram6):
    def __init__(self, L, EXP, k):
        self.k = k
        self.cw = defaultdict(set)         # context node id -> distinct committed words under it
        self.ky = defaultdict(set)         # content node id -> distinct word yields of committed composites under it
        for toks, a0, a1 in EXP:
            for e in L.records[a0:a1]:
                kind = R3.committed(e)
                if kind is None or e.leaf is None:
                    continue
                if kind == "w":
                    for nd in path_of(e.leaf):
                        self.cw[nd.id].add(e.token)
                elif e.token is None and e.cleaf is not None:
                    y = tuple(toks[e.span[0]:e.span[1]])
                    for nd in path_of(e.cleaf):
                        self.ky[nd.id].add(y)
        R6.Gram6.__init__(self, L, EXP, 0)

    def _count_name(self, leaf, sets):
        key = ("N", leaf.id, id(sets))
        r = self.memo.get(key)
        if r is None:
            r = leaf if self.k == INF else None
            if r is None:
                p = path_of(leaf)
                r = next((n for n in p if len(sets.get(n.id, ())) >= self.k), p[-1])
            self.memo[key] = r
        return r

    def cname(self, e):
        return ("C", self._count_name(e.leaf, self.cw).id)

    def kname(self, e):
        return ("K", self._count_name(e.cleaf, self.ky).id)


def make_show(gram):
    def nm(part):
        return "%s%d" % (part[0], part[1])

    def show(d):
        if isinstance(d, list):
            return "%s[%dw]:%s" % (nm(d[0]), len(gram.cw.get(d[0][1], ())), d[1])
        part, sub = d
        if part[0] == "K":
            return "%s[%dy](%s)" % (nm(part), len(gram.ky.get(part[1], ())), " ".join(show(x) for x in sub))
        return "%s{%s}" % (nm(part), show(sub))
    return show


def structure(toks):
    try:
        return tuple(G2.TAG[w] for w in toks)
    except KeyError:
        return None


def run(name, gen, seen, seed, n, judge, ATT=R2.ATT):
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
    lab = {t: judge(list(t)) for t in uniq}
    c = Counter(v[0] for v in lab.values())
    res = {"attempts": ATT, "written": written, "distinct_new": len(uniq), "non": c["non"], "syn": c["syn"], "sem": c["sem"],
           "syn_consistent": c["syn"] + c["sem"],
           "syn_share": (c["syn"] + c["sem"]) / len(uniq) if uniq else None,
           "sem_share": c["sem"] / (c["syn"] + c["sem"]) if c["syn"] + c["sem"] else None,
           "non_detail": dict(Counter(str(v[1]) for v in lab.values() if v[0] == "non")),
           "sentences": [[" ".join(t), lab[t][0]] for t in sorted(uniq)]}
    srng = random.Random(f"samples-{seed}-{n}-{name}")
    keys = sorted(uniq)
    res["samples"] = [[" ".join(t), lab[t][0]] for t in srng.sample(keys, min(15, len(keys)))]
    res["derivations"] = [[" ".join(t), R2b.show(uniq[t])] for t in srng.sample(keys, min(5, len(keys))) if uniq[t] is not None]
    return res


def main():
    tag, gr, seed, n, conds = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5].split(",")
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
    L = Trellis3R233(seed=seed, parse_min_bits=0, **cfg)
    EXP = []
    for s in train:
        a0 = len(L.records)
        L.learn(s, follows=False)
        EXP.append((list(s), a0, len(L.records)))
    print(json.dumps({"seed": seed, "n": n, "grammar": gr, "learn s": round(time.time() - t0), "records": len(L.records)}), flush=True)
    L.edge_exact = True
    rd = R2b.Reader(L)
    res = {"seed": seed, "n": n, "grammar": gr, "conds": {}, "stats": {}, "grammar_stats": {}}
    for cd in conds:
        kind, _, ks = cd.partition(":")
        k = INF if kind == "leaf" else float(ks)
        gram = Gram7(L, EXP, k)
        g = R6.Gated6(gram, rd, L, "stored" if kind == "stored" else "full")
        R2b.show = make_show(gram)
        t1 = time.time()
        res["conds"][cd] = run(cd, lambda r, s_, g=g: g.gen(r, s_), seen, seed, n, judge)
        res["grammar_stats"][cd] = dict(gram.stats(), sentence_records=len(gram.sents))
        res["stats"][cd] = dict(g.stat)
        res["stats"][cd]["secs"] = round(time.time() - t1)
        c = res["conds"][cd]
        print(json.dumps({"cond": cd, **{x: c[x] for x in ("written", "distinct_new", "syn", "sem", "non")}, "stat": res["stats"][cd], "grammar": res["grammar_stats"][cd]}), flush=True)
    json.dump(res, open("%s/r4_%s_%s_s%d_n%d.json" % (OUT, tag, gr, seed, n), "w"), indent=1)


if __name__ == "__main__":
    main()

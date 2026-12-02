"""Round 240 R5: chunks are sequences of CONTEXT concepts (registration: r240_concept_chunks.md "R5 registration").
usage: r240_cgen8.py <tag dev|test|smoke> <g1|g2> <seed> <n> <conds comma list>
conds: full:<kc>:<k> | stored:<kc>:<k> | leaf     (kc = distinct committed fillers for context names, k = for content names)
Rules are owned by content concepts K (count name, k).  EVERY part of a rule (word or composite) is named by its CONTEXT concept C (count name, kc).
Fillers of a context node = distinct committed words AND distinct word yields of committed composites standing under it.
gram.chunks[C][K] = committed counts of content concepts K that stood under context concept C; frame expansion of a C part picks a word slot or a chunk by those counts.
Everything else is R4 (r240_cgen7.py / r240_cgen6.py): PoE fill + pair gate, soft Z, 50 tries, 1,600 attempts, lengths, depth limit."""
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
import r240_cgen7 as R7  # noqa: E402
from trellis2.trellis3_r233 import Trellis3R233  # noqa: E402

OUT = R2.OUT
INF = float("inf")
path_of = R7.path_of
USE_TAG = [False]


def shape_of(words):
    try:
        return tuple(G2.TAG[w] for w in words)
    except KeyError:
        return None


class Gram8(R6.Gram6):
    def __init__(self, L, EXP, kc, k, g2):
        self.kc, self.k, self.g2 = kc, k, g2
        self.cw = defaultdict(set)         # context node id -> committed words + word yields of committed composites under it
        self.ky = defaultdict(set)         # content node id -> distinct word yields of committed composites under it
        for toks, a0, a1 in EXP:
            for e in L.records[a0:a1]:
                kind = R3.committed(e)
                if kind is None or e.leaf is None:
                    continue
                if kind == "w":
                    for nd in path_of(e.leaf):
                        self.cw[nd.id].add(e.token)
                elif e.token is None:
                    y = tuple(toks[e.span[0]:e.span[1]])
                    for nd in path_of(e.leaf):
                        self.cw[nd.id].add(y)
                    if e.cleaf is not None:
                        for nd in path_of(e.cleaf):
                            self.ky[nd.id].add(y)
        R6.Gram6.__init__(self, L, EXP, 0)
        # tag shapes ever seen as the filler of a part under a parent rule (for W7)
        self.seen_shape = defaultdict(set)
        self.fc = Counter()
        self.last_exps = []
        if g2:
            for toks, a0, a1 in EXP:
                for e in L.records[a0:a1]:
                    if R3.committed(e) is None or e.token is not None or e.cleaf is None or e.leaf is None:
                        continue
                    pl, pr = self.part(e.left), self.part(e.right)
                    if pl is None or pr is None:
                        continue
                    K = self.kname(e)
                    for side, p in ((0, e.left), (1, e.right)):
                        sh = (G2.TAG.get(p.token),) if p.token is not None else shape_of(toks[p.span[0]:p.span[1]])
                        self.seen_shape[(K, pl, pr, side)].add(sh)

    def _count_name(self, leaf, sets, k):
        key = ("N", leaf.id, id(sets), k)
        r = self.memo.get(key)
        if r is None:
            if k == INF:
                r = leaf
            else:
                p = path_of(leaf)
                r = next((n for n in p if len(sets.get(n.id, ())) >= k), p[-1])
            self.memo[key] = r
        return r

    def cname(self, e):
        return ("C", self._count_name(e.leaf, self.cw, self.kc).id)

    def kname(self, e):
        return ("K", self._count_name(e.cleaf, self.ky, self.k).id)

    def part(self, p):                      # R5: every part, word or composite, is named by its context concept
        return self.cname(p) if p.leaf is not None else None


def frame8(gram, rng):
    """R2b.frame with the (parent rule, part) of every chunk expansion logged to gram.last_exps."""
    slots, exps = [], []

    def expand(part, d, key):
        if d > R2.MAXD or len(slots) > 30:
            raise LookupError
        if part[0] == "K":
            rl = gram.rules.get(part)
            if not rl:
                raise LookupError
            l, r = R2.draw(rng, rl)
            return (part, [expand(l, d + 1, (part, l, r, 0)), expand(r, d + 1, (part, l, r, 1))])
        w, c = gram.words.get(part), gram.chunks.get(part)
        tw = sum(w.values()) if w else 0.0
        tc = sum(c.values()) if c else 0.0
        if tw + tc <= 0:
            raise LookupError
        if rng.random() * (tw + tc) < tw:
            cell = [part, None]
            slots.append(cell)
            return cell
        node = (part, expand(R2.draw(rng, c), d + 1, None))
        exps.append((key, node))
        return node
    gram.last_exps = []
    if not gram.roots:
        return None
    try:
        der = expand(R2.draw(rng, gram.roots), 0, None)
    except (LookupError, RecursionError):
        return None
    gram.last_exps = exps
    gram.fc["frames"] += 1
    gram.fc["word_exp"] += len(slots)
    gram.fc["chunk_exp"] += len(exps)
    return slots, der


def yield_of(d):
    if isinstance(d, list):
        return [d[1]]
    part, sub = d
    if part[0] == "K":
        return [w for x in sub for w in yield_of(x)]
    return yield_of(sub)


R2b.frame = frame8


class Gated8(R6.Gated6):
    def __init__(self, gram, rd, L, mode):
        super().__init__(gram, rd, L, mode)
        self.logs, self.ders = {}, {}

    def try1(self, rng):
        self.g.last_exps = []
        r = super().try1(rng)
        if r is not None:
            t = tuple(r[0])
            if t not in self.logs:
                self.ders[t] = r[1]
                ent = []
                for key, node in self.g.last_exps:
                    if key is None:
                        continue
                    sh = shape_of(yield_of(node)) if self.g.g2 else None
                    ent.append([" ".join(sh) if sh else None, (sh in self.g.seen_shape[key]) if sh else None])
                self.logs[t] = {"chunk": ent, "n_word": sum(1 for _ in self.cells(r[1])), "n_chunk": len(self.g.last_exps)}
        return r

    def cells(self, d):
        if isinstance(d, list):
            yield d
        else:
            part, sub = d
            if part[0] == "K":
                for x in sub:
                    yield from self.cells(x)
            else:
                yield from self.cells(sub)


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
    res = {"seed": seed, "n": n, "grammar": gr, "conds": {}, "stats": {}, "grammar_stats": {}, "sent_log": {}, "frame_counts": {}}
    for cd in conds:
        p = cd.split(":")
        kind = p[0]
        kc, k = (INF, INF) if kind == "leaf" else (float(p[1]), float(p[2]))
        gram = Gram8(L, EXP, kc, k, gr == "g2")
        g = Gated8(gram, rd, L, "stored" if kind == "stored" else "full")
        R2b.show = make_show(gram)
        t1 = time.time()
        res["conds"][cd] = c0 = R7.run(cd, lambda r, s_, g=g: g.gen(r, s_), seen, seed, n, judge)
        res["sent_log"][cd] = {" ".join(t): v for t, v in g.logs.items() if " ".join(t) in {s for s, _ in res["conds"][cd]["sentences"]}}
        if gr == "g2":
            newsem = sorted(t for t, lb in c0["sentences"] if lb == "sem" and shape_of(t.split()) not in {shape_of(x) for x in train})
            rr = random.Random("newder-%d-%d-%s" % (seed, n, cd))
            res["conds"][cd]["new_struct_sem"] = len(newsem)
            res["conds"][cd]["new_struct_samples"] = [[t, R2b.show(g.ders[tuple(t.split())])] for t in rr.sample(newsem, min(15, len(newsem))) if tuple(t.split()) in g.ders]
        res["frame_counts"][cd] = dict(gram.fc)
        res["grammar_stats"][cd] = dict(gram.stats(), sentence_records=len(gram.sents))
        res["stats"][cd] = dict(g.stat)
        res["stats"][cd]["secs"] = round(time.time() - t1)
        c = res["conds"][cd]
        print(json.dumps({"cond": cd, **{x: c[x] for x in ("written", "distinct_new", "syn", "sem", "non")}, "stat": res["stats"][cd], "frames": res["frame_counts"][cd], "grammar": res["grammar_stats"][cd]}), flush=True)
    json.dump(res, open("%s/r5_%s_%s_s%d_n%d.json" % (OUT, tag, gr, seed, n), "w"), indent=1)


if __name__ == "__main__":
    main()

"""Round 240 R3: chunks of named concepts at a band, soft compatibility (registration: r240_concept_chunks.md "R3 registration").
usage: r240_cgen6.py <tag dev|test|smoke> <seed> <n> <conds comma list>   conds: full:<b> | stored:<b> | leaf   (b = bits below the root)
Names = first node on the root->leaf path with -log2(count/root.count) >= b (content tree for chunks, context tree for slots);
reads = aggregate committed counts under the named concept; fill = product of experts + pair gate; slot accepted w.p. min(1, Z).
stored = a committed whole-sentence record's own derivation, slots renamed at band b, filled the same way.  leaf = full with b = inf."""
import json
import math
import os
import random
import sys
import time
from collections import Counter

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r230_grammar as G  # noqa: E402
import r240_cgen as R2  # noqa: E402
import r240_cgen2 as R2b  # noqa: E402
import r240_cgen3 as R3  # noqa: E402
from trellis2.trellis3_r233 import Trellis3R233  # noqa: E402

OUT, LO, HI, TRIES = R2.OUT, R2.LO, R2.HI, R3.TRIES
INF = float("inf")


class Gram6(R3.Gram3):
    def __init__(self, L, EXP, b):
        self.b = b
        self.sents = []                        # committed whole-sentence composite records (a draw by count: one each)
        super().__init__(L, EXP, "band", True)
        for toks, a0, a1 in EXP:
            for e in L.records[a0:a1]:
                if e.token is None and e.span == (0, len(toks)) and R3.committed(e) and e.cleaf is not None and e.leaf is not None:
                    self.sents.append(e)

    def _band(self, leaf, root):
        key = ("B", leaf.id, id(root))
        r = self.memo.get(key)
        if r is None:
            path, n = [], leaf
            while n is not None:
                path.append(n)
                n = n.parent
            path.reverse()
            rc = max(root.count, 1e-9)
            r = leaf
            for n in path:
                if -math.log2(max(n.count, 1e-9) / rc) >= self.b:
                    r = n
                    break
            self.memo[key] = r
        return r

    def cname(self, e):
        return ("C", self._band(e.leaf, self.xroot).id)

    def kname(self, e):
        return ("K", self._band(e.cleaf, self.croot).id)

    def stored_frame(self, rng):
        """derivation of a committed whole-sentence record: (slots, der) with the record's words dropped."""
        slots = []

        def sub(p):
            if p.token is None:
                if p.cleaf is None:
                    raise LookupError
                return (self.kname(p), [sub(p.left), sub(p.right)])
            if p.leaf is None:
                raise LookupError
            cell = [self.cname(p), None]
            slots.append(cell)
            return cell
        e = self.sents[int(rng.random() * len(self.sents))]
        try:
            der = sub(e)
        except (LookupError, AttributeError):
            return None
        return slots, der


class Gated6(R3.Gated):
    def __init__(self, gram, rd, L, mode):
        super().__init__(gram, rd, L)
        self.mode = mode

    def try1(self, rng):
        self.stat["tries"] += 1
        f = self.g.stored_frame(rng) if self.mode == "stored" else R2b.frame(self.g, rng)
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
            self.stat["slot_try"] += 1
            if Z <= 0 or rng.random() >= min(1.0, Z):
                self.stat["z_abandon"] += 1
                return None
            self.stat["slot_acc"] += 1
            t = rng.random() * Z
            for w, x in ws.items():
                t -= x
                if t <= 0:
                    break
            out.append(w)
            cell[1] = w
        return out, der


def make_show(gram):
    def nm(part):
        return "%s%d" % (part[0], part[1])

    def show(d):
        if isinstance(d, list):                       # slot cell [C name, word]
            return "%s[%dw]:%s" % (nm(d[0]), len(gram.words.get(d[0], ())), d[1])
        part, sub = d
        if part[0] == "K":
            return "%s[%dy](%s)" % (nm(part), len(gram.yields.get(part, ())), " ".join(show(x) for x in sub))
        return "%s{%s}" % (nm(part), show(sub))        # slot-concept holding a sub-chunk
    return show


def main():
    tag, seed, n, conds = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4].split(",")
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
    print(json.dumps({"seed": seed, "n": n, "learn s": round(time.time() - t0), "records": len(L.records)}), flush=True)
    L.edge_exact = True
    rd = R2b.Reader(L)
    res = {"seed": seed, "n": n, "conds": {}, "stats": {}, "grammar": {}}
    for cd in conds:
        kind, _, bs = cd.partition(":")
        b = INF if kind == "leaf" else float(bs)
        mode = "stored" if kind == "stored" else "full"
        gram = Gram6(L, EXP, b)
        g = Gated6(gram, rd, L, mode)
        R2b.show = make_show(gram)
        t1 = time.time()
        res["conds"][cd] = R3.run(cd, lambda r, s_, g=g: g.gen(r, s_), seen, seed, n)
        res["grammar"][cd] = dict(gram.stats(), sentence_records=len(gram.sents))
        res["stats"][cd] = dict(g.stat)
        res["stats"][cd]["secs"] = round(time.time() - t1)
        c = res["conds"][cd]
        print(json.dumps({"cond": cd, **{k: c[k] for k in ("written", "distinct_new", "syn", "sem", "non")}, "stat": res["stats"][cd], "grammar": res["grammar"][cd]}), flush=True)
    json.dump(res, open("%s/r3_%s_s%d_n%d.json" % (OUT, tag, seed, n), "w"), indent=1)


if __name__ == "__main__":
    main()

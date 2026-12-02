"""Round 240 R2b: chunk frames filled by a product of the two hierarchies (registration: r240_concept_chunks.md, "R2b registration").
usage: r240_cgen2.py <tag dev|test> <seed> <n> <filled bands> [<R2 bands>]
weight(w) = P_C(w) * M(w | l1..l5) / P_root(w); abandon at the first slot with Z <= 1.  Conditions: filled_b<b>, filled_leaf, frameoff, (R2 concept_b<b>).
Writes results/story_gen/r240/r2b_<tag>_s<seed>_n<n>.json (distinct new sentences with labels kept for NCh)."""
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r230_grammar as G  # noqa: E402
import r240_cgen as R2  # noqa: E402
from trellis2.trellis3 import BOS, EOS  # noqa: E402
from trellis2.trellis3_r233 import Trellis3R233  # noqa: E402

OUT, ATT, LO, HI = R2.OUT, R2.ATT, R2.LO, R2.HI
INF = float("inf")


class Reader:
    """M(w | l1..l5): L._gap_fills over word fillers, normalised; cached."""
    def __init__(self, L):
        self.L, self.cache = L, {}

    def q(self, out):
        t = [BOS] * 5 + out
        return {"l%d" % (i + 1): t[-1 - i] for i in range(5)}

    def read(self, out, end):
        q = self.q(out)
        k = (tuple(q.items()), end)
        if k not in self.cache:
            f = self.L._gap_fills({**q, "r1": EOS} if end else q)
            m = {v[1]: x for v, x in f.items() if v[0] == "w" and x > 0}
            z = sum(m.values())
            self.cache[k] = {w: x / z for w, x in m.items()} if z > 0 else {}
        return self.cache[k]

    def read_both(self, out):
        q = self.q(out)
        k = (tuple(q.items()), "both")
        if k not in self.cache:
            a, e = self.L._gap_fills(q), self.L._gap_fills({**q, "r1": EOS})
            vs, ws = [], []
            for v, m in a.items():
                if v[0] != "w":
                    continue
                me = e.get(v, 0.0)
                vs += [(v[1], True), (v[1], False)]
                ws += [me, max(m - me, 0.0)]
            self.cache[k] = (vs, ws)
        return self.cache[k]


def frame(gram, rng):
    """leftmost R2 derivation -> (slots [C names], derivation with slot cells) or None."""
    slots = []

    def expand(part, d):
        if d > R2.MAXD or len(slots) > 30:
            raise LookupError
        if part[0] == "K":
            rl = gram.rules.get(part)
            if not rl:
                raise LookupError
            l, r = R2.draw(rng, rl)
            return (part, [expand(l, d + 1), expand(r, d + 1)])
        w, c = gram.words.get(part), gram.chunks.get(part)
        tw = sum(w.values()) if w else 0.0
        tc = sum(c.values()) if c else 0.0
        if tw + tc <= 0:
            raise LookupError
        if rng.random() * (tw + tc) < tw:
            cell = [part, None]
            slots.append(cell)
            return cell
        return (part, expand(R2.draw(rng, c), d + 1))
    if not gram.roots:
        return None
    try:
        der = expand(R2.draw(rng, gram.roots), 0)
    except (LookupError, RecursionError):
        return None
    return slots, der


def show(d):
    if isinstance(d, list):                           # a slot cell [concept, word]
        return "%s%d:%s" % (d[0][0], d[0][1], d[1])
    part, sub = d
    nm = "%s%d" % (part[0], part[1])
    if isinstance(sub, str):                          # R2 word
        return "%s:%s" % (nm, sub)
    if part[0] == "K":
        return "%s(%s)" % (nm, " ".join(show(x) for x in sub))
    return "%s[%s]" % (nm, show(sub))


R2.show = show


class Filled:
    def __init__(self, gram, rd):
        self.g, self.rd = gram, rd
        self.tot = {c: sum(w.values()) for c, w in gram.words.items()}
        self.root = Counter()
        for w in gram.words.values():
            self.root.update(w)
        self.rtot = sum(self.root.values())
        self.stat = Counter()

    def gen(self, rng):
        self.stat["tries"] += 1
        f = frame(self.g, rng)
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
            if not wc:                      # slot concept holds no word (only sub-chunks): no P_C
                self.stat["no_words"] += 1
                return None
            M = self.rd.read(out, i == len(slots) - 1)
            ws = {w: (wc[w] / self.tot[c]) * m / (self.root[w] / self.rtot) for w, m in M.items() if w in wc}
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
        self.stat["ok"] += 1
        return out, der


class Off:
    """frame-off: left to right from M, the end read decides stop, 3-8 words (the word generator without its pair gate)."""
    def __init__(self, rd):
        self.rd, self.stat = rd, Counter()

    def gen(self, rng):
        self.stat["tries"] += 1
        out, done = [], False
        while not done and len(out) <= 8:
            vs, ws = self.rd.read_both(out)
            if not vs or sum(ws) <= 0:
                break
            w, done = rng.choices(vs, weights=ws)[0]
            out.append(w)
        if done and LO <= len(out) <= HI:
            self.stat["ok"] += 1
            return out, None
        self.stat["fail"] += 1
        return None


def main():
    tag, seed, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    bands = [float(x) for x in sys.argv[4].split(",") if x]
    r2b = [float(x) for x in sys.argv[5].split(",")] if len(sys.argv) > 5 and sys.argv[5] else []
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
    print(json.dumps({"seed": seed, "n": n, "learn s": round(time.time() - t0), "records": len(L.records), "window": getattr(L, "window", None)}), flush=True)
    L.edge_exact = True                                   # as the word generator's arm (edge "exact"); never learns again
    rd = Reader(L)
    res = {"seed": seed, "n": n, "tag": tag, "conds": {}, "stats": {}}
    conds = [("filled_b%g" % b, b) for b in bands] + [("filled_leaf", INF)]
    for name, b in conds:
        gram = Grammar_(L, EXP, b)
        fo = Filled(gram, rd)
        t1 = time.time()
        res["conds"][name] = R2.run_cond(name, fo.gen, seen, seed, n)
        res["stats"][name] = dict(fo.stat)
        res["stats"][name]["secs"] = round(time.time() - t1)
        print(json.dumps({"cond": name, **{k: res["conds"][name][k] for k in ("written", "distinct_new", "syn", "sem", "non")}, "stat": res["stats"][name]}), flush=True)
    off = Off(rd)
    res["conds"]["frameoff"] = R2.run_cond("frameoff", off.gen, seen, seed, n)
    res["stats"]["frameoff"] = dict(off.stat)
    print(json.dumps({"cond": "frameoff", "stat": dict(off.stat), "distinct_new": res["conds"]["frameoff"]["distinct_new"], "syn": res["conds"]["frameoff"]["syn_consistent"]}), flush=True)
    L.edge_exact = False
    for b in r2b:
        gram = Grammar_(L, EXP, b)
        res["conds"]["r2_b%g" % b] = R2.run_cond("r2_b%g" % b, lambda r, g=gram: R2.generate(g, r), seen, seed, n)
    # keep the distinct new sentences with labels (NCh is computed by the aggregator from them)
    json.dump(res, open("%s/r2b_%s_s%d_n%d.json" % (OUT, tag, seed, n), "w"), indent=1)


Grammar_ = R2.Grammar
if __name__ == "__main__":
    main()

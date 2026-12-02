"""Round 240 R6: a composite part is named by the PAIR (context concept C, coarse content concept Kc) (registration: r240_concept_chunks.md "R6 registration").
usage: r240_cgen9.py <tag dev|test|smoke> <g1|g2> <seed> <n> <conds comma list>
conds: full:<kc>:<k>:<kK> | stored:<kc>:<k>:<kK> | leaf    (kK = distinct committed word yields for the coarse content name; inf = content root)
Word parts: context-named exactly as R5 (they may expand to a word slot or a chunk of chunks[C]).
Composite parts: part = ("P", C, Kc); chunks[("P", C, Kc)][K] = committed counts of fine concepts K (count name, k) whose composites stood under C and have Kc on their content path.
A P part always expands to a chunk drawn by those counts.  Everything else is R5 (r240_cgen8.py)."""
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
import r240_cgen8 as R8  # noqa: E402
from trellis2.trellis3_r233 import Trellis3R233  # noqa: E402

OUT = R2.OUT
INF = float("inf")
path_of = R7.path_of
shape_of = R8.shape_of


class Gram9(R8.Gram8):
    def __init__(self, L, EXP, kc, k, kK, g2):
        self.kK = kK
        super().__init__(L, EXP, kc, k, g2)
        self.pshapes = defaultdict(set)    # (C,Kc) key -> distinct tag shapes (g2) of committed composites standing there
        self.pyields = defaultdict(set)
        added = 0
        for toks, a0, a1 in EXP:
            for e in L.records[a0:a1]:
                if R3.committed(e) is None or e.token is not None or e.cleaf is None or e.leaf is None:
                    continue
                if self.part(e.left) is None or self.part(e.right) is None:
                    continue                 # same condition under which Gram3 counted chunks[C][K]
                P = self.part(e)
                y = tuple(toks[e.span[0]:e.span[1]])
                self.chunks[P][self.kname(e)] += 1.0
                self.pyields[P].add(y)
                if g2:
                    sh = shape_of(y)
                    if sh is not None:
                        self.pshapes[P].add(sh)
                added += 1

    def kcname(self, cleaf):
        key = ("Kc", cleaf.id, self.kK)
        r = self.memo.get(key)
        if r is None:
            p = path_of(cleaf)
            r = p[-1] if self.kK == INF else next((n for n in p if len(self.ky.get(n.id, ())) >= self.kK), p[-1])
            self.memo[key] = r
        return r

    def part(self, p):
        if p.leaf is None:
            return None
        C = self.cname(p)
        if p.token is None and p.cleaf is not None:
            return ("P", C[1], self.kcname(p.cleaf).id)
        return C

    def stats(self):
        s = super().stats()
        Pk = [k for k in self.chunks if k[0] == "P"]
        Ck = [k for k in self.chunks if k[0] == "C"]
        s.update({"chunk_classes": len(Ck), "P_classes": len(Pk),
                  "chunk_entries_C": sum(len(self.chunks[k]) for k in Ck), "chunk_entries_P": sum(len(self.chunks[k]) for k in Pk),
                  "avg_distinct_yields_per_P": sum(len(self.pyields[k]) for k in Pk) / max(len(Pk), 1)})
        if self.g2:
            s["avg_distinct_shapes_per_P"] = sum(len(self.pshapes[k]) for k in Pk) / max(len(Pk), 1)
        return s


def make_show(gram):
    def nm(part):
        return "%s%d" % (part[0], part[1]) if part[0] != "P" else "P%d.%d" % (part[1], part[2])

    def show(d):
        if isinstance(d, list):
            return "%s[%dw]:%s" % (nm(d[0]), len(gram.cw.get(d[0][1], ())), d[1])
        part, sub = d
        if part[0] == "K":
            return "K%d[%dy](%s)" % (part[1], len(gram.ky.get(part[1], ())), " ".join(show(x) for x in sub))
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
    train_shapes = {shape_of(x) for x in train} if gr == "g2" else None
    for cd in conds:
        p = cd.split(":")
        kind = p[0]
        if kind == "leaf":
            kc = k = kK = INF
        else:
            kc, k, kK = float(p[1]), float(p[2]), float(p[3])
        gram = Gram9(L, EXP, kc, k, kK, gr == "g2")
        g = R8.Gated8(gram, rd, L, "stored" if kind == "stored" else "full")
        R2b.show = make_show(gram)
        t1 = time.time()
        res["conds"][cd] = c0 = R7.run(cd, lambda r, s_, g=g: g.gen(r, s_), seen, seed, n, judge)
        keep = {s for s, _ in c0["sentences"]}
        res["sent_log"][cd] = {" ".join(t): v for t, v in g.logs.items() if " ".join(t) in keep}
        if gr == "g2":
            newsem = sorted(t for t, lb in c0["sentences"] if lb == "sem" and shape_of(t.split()) not in train_shapes)
            rr = random.Random("newder-%d-%d-%s" % (seed, n, cd))
            res["conds"][cd]["new_struct_sem"] = len(newsem)
            res["conds"][cd]["new_struct_samples"] = [[t, R2b.show(g.ders[tuple(t.split())])] for t in rr.sample(newsem, min(15, len(newsem))) if tuple(t.split()) in g.ders]
        res["frame_counts"][cd] = dict(gram.fc)
        res["grammar_stats"][cd] = dict(gram.stats(), sentence_records=len(gram.sents))
        res["stats"][cd] = dict(g.stat)
        res["stats"][cd]["secs"] = round(time.time() - t1)
        c = res["conds"][cd]
        print(json.dumps({"cond": cd, **{x: c[x] for x in ("written", "distinct_new", "syn", "sem", "non")}, "stat": res["stats"][cd], "frames": res["frame_counts"][cd], "grammar": res["grammar_stats"][cd]}), flush=True)
    json.dump(res, open("%s/r6_%s_%s_s%d_n%d.json" % (OUT, tag, gr, seed, n), "w"), indent=1)


if __name__ == "__main__":
    main()

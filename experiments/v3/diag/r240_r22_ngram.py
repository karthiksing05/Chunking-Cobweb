"""R22 report arm: interpolated Kneser-Ney 5-gram (discount .75) trained on the same n training sentences, sampled left to right under
the same rules as the word generator: 1,600 attempts per tau; an attempt samples words until </s> (a sentence longer than the length cap
fails); it is written iff 3 <= length <= cap (8 g1 / 14 g2) and not a training sentence; distinct written sentences are judged.
Temperature tau: P(w | h) is raised to 1/tau and renormalised.  usage: r240_r22_ngram.py <phase> <g1|g2> <seed> <n>
Output results/story_gen/r240/r22/<phase>/<gr>_s<seed>_n<n>/ngram.json  ({tau: {sentences: [[sentence, label, detail]], ...}})."""
import json
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r230_grammar as G1  # noqa: E402
import r234_grammar2 as G2  # noqa: E402

ORDER, DISC, ATT = 5, 0.75, 1600
TAUS = (0.5, 0.7, 1.0)


class KN:
    def __init__(self, sents):
        N = ORDER
        raw = [defaultdict(Counter) for _ in range(N + 1)]          # raw[k][history tuple of k-1][w]
        for s in sents:
            t = ["<s>"] * (N - 1) + list(s) + ["</s>"]
            for i in range(N - 1, len(t)):
                for k in range(1, N + 1):
                    raw[k][tuple(t[i - k + 1:i])][t[i]] += 1
        # continuation counts for lower orders: N1+(. h w)
        cont = [defaultdict(Counter) for _ in range(N + 1)]
        for k in range(2, N + 1):
            for h, c in raw[k].items():
                for w in c:
                    cont[k - 1][h[1:]][w] += 1
        self.c = [None] + [raw[k] if k == N else cont[k] for k in range(1, N + 1)]
        self.vocab = sorted({w for s in sents for w in s} | {"</s>"})
        self.tot = [None] + [{h: sum(c.values()) for h, c in self.c[k].items()} for k in range(1, N + 1)]

    def p(self, k, h, w):
        h = h[len(h) - (k - 1):] if k > 1 else ()
        if k == 1:
            c = self.c[1][()]
            return (c.get(w, 0) + 0.01) / (self.tot[1][()] + 0.01 * len(self.vocab))
        c = self.c[k].get(h)
        lower = self.p(k - 1, h, w)
        if not c:
            return lower
        T = self.tot[k][h]
        return max(c.get(w, 0) - DISC, 0) / T + DISC * len(c) / T * lower

    def dist(self, h):
        ps = [self.p(ORDER, h, w) for w in self.vocab]
        z = sum(ps)
        return [x / z for x in ps]


def main():
    phase, gr, seed, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    if gr == "g2":
        train = [list(s) for s, _ in G2.load_corpus_full(seed, n)["train"]][:n]
        judge, hi = G2.judge, 14
    else:
        train = [list(s) for s, _ in G1.load_corpus(seed, n)["train"]][:n]
        judge, hi = G1.judge, 8
    seen = {tuple(s) for s in train}
    lm = KN(train)
    out = {"seed": seed, "n": n, "grammar": gr, "taus": {}}
    for tau in TAUS:
        rng = random.Random("ng-%d-%d-%s" % (seed, n, tau))
        cache = {}
        uniq, written = set(), 0
        for _ in range(ATT):
            h, ws = ["<s>"] * (ORDER - 1), []
            while True:
                key = tuple(h[-(ORDER - 1):])
                d = cache.get(key)
                if d is None:
                    ps = [x ** (1.0 / tau) for x in lm.dist(key)]
                    z = sum(ps)
                    d = cache[key] = [x / z for x in ps]
                w = rng.choices(lm.vocab, weights=d)[0]
                if w == "</s>":
                    break
                ws.append(w)
                h.append(w)
                if len(ws) > hi:
                    break
            if 3 <= len(ws) <= hi and tuple(ws) not in seen:
                written += 1
                uniq.add(tuple(ws))
        lab = {t: judge(list(t)) for t in uniq}
        c = Counter(v[0] for v in lab.values())
        out["taus"][str(tau)] = {"attempts": ATT, "written": written, "distinct_new": len(uniq), "syn": c["syn"], "sem": c["sem"], "non": c["non"],
                                 "sentences": [[" ".join(t), lab[t][0], str(lab[t][1])] for t in sorted(uniq)]}
        print(json.dumps({k: v for k, v in out["taus"][str(tau)].items() if k != "sentences"}, default=str), flush=True)
    d = "experiments/v3/results/story_gen/r240/r22/%s/%s_s%d_n%d" % (phase, gr, seed, n)
    os.makedirs(d, exist_ok=True)
    json.dump(out, open(d + "/ngram.json", "w", encoding="utf-8"))


if __name__ == "__main__":
    main()

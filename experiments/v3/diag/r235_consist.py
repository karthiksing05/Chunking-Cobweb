"""Round 235: parse consistency. Saves the full tree (span set) of every test sentence for one parser.
usage: r235_consist.py <g1|g2> <parser> <seed> [n list, default 1000,4000]
parser: full | nochunk (TRELLIS, learning incrementally as r233_goldparse) | ccm20 (r233_ccm, Viterbi, 20 EM) | exactchunk (count CKY)
        | exactpmi (PMI CKY) | rb (right-branching).
Test set A: the seed's own 500 held_unseen sentences. Test set B: 500 sentences sampled with Random(777) from the grammar, kept only if
absent from the first 4,000 training sentences of every seed in SEEDS (identical across seeds). Learning is off at test time.
Output experiments/v3/results/story_gen/r235/trees_{grammar}_{parser}_s{seed}.json:
 {A_sents, A_tags, A_gold, B_sents, trees: {n: {A: [[[i,j],..],..], B: [...]}}}; spans are 2 <= j-i < len(s) (as r233 tree_spans)."""
import json
import os
import random
import sys

GR = sys.argv[1]
os.environ["R233_GRAMMAR"] = "g2" if GR == "g2" else "g1"
sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r233_goldparse as GP  # noqa: E402
import r233_ccm as CC  # noqa: E402
import r233_exactchunk as EC  # noqa: E402

G = GP.G
SEEDS = [13, 17, 19, 23, 29, 31]
OUT = "experiments/v3/results/story_gen/r235"


def shared_test(k=500, n_max=4000):
    seen = set()
    for sd in SEEDS:
        seen |= {tuple(s) for s, _ in G.load_corpus(sd, n_max)["train"][:n_max]}
    rng = random.Random(777)
    out, got = [], set()
    while len(out) < k:
        s = G.sample_sentence(rng)
        s = s[0] if isinstance(s, tuple) else s
        t = tuple(s)
        if t in seen or t in got:
            continue
        got.add(t)
        out.append(list(s))
    return out


def main():
    parser, seed = sys.argv[2], int(sys.argv[3])
    ns = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [1000, 4000]
    nmax = max(ns)
    C = G.load_corpus(seed, max(nmax, 4000))
    stream = [s for s, _ in C["train"]]
    A = GP.held_unseen(C, 4000)
    B = shared_test()
    res = {"grammar": GR, "parser": parser, "seed": seed, "A_sents": A, "B_sents": B, "A_tags": [[G.TAG[w] for w in s] for s in A],
           "A_gold": [sorted(GP.gold(s)) for s in A], "trees": {}}
    ser = lambda ts: [sorted([i, j] for i, j in t) for t in ts]
    if parser in ("full", "nochunk"):
        cfg = json.load(open("experiments/v3/results/story_gen/r214p01/cfg_w5.json"))
        ck, kw = GP.ARMS[parser]
        L = GP.Trellis3R225(seed=seed, **{**cfg, **ck}, **kw)
        done = 0
        for n in ns:
            for s in stream[done:n]:
                L.learn(s)
            done = n
            pr = lambda S: [GP.tree_spans(L.parse(s)["chosen"], len(s)) for s in S]
            res["trees"][n] = {"A": ser(pr(A)), "B": ser(pr(B))}
            print(json.dumps({"n": n, **GP.score(pr(A), [GP.gold(s) for s in A])}), flush=True)
    else:
        for n in ns:
            if parser == "ccm20":
                m = CC.CCM(CC.Data(stream[:n]))
                m.fit(CC.ITERS)
                pr = lambda S: [m.viterbi(s) for s in S]
            elif parser in ("exactchunk", "exactpmi"):
                import math
                c = EC.counts(stream[:n])
                N = sum(v for k, v in c.items() if len(k) == 1)
                if parser == "exactchunk":
                    f = lambda s, i, j: math.log(1 + c[tuple(s[i:j])])
                else:
                    def f(s, i, j):
                        y = tuple(s[i:j])
                        return max(math.log2((c[y] + 0.5) * N / ((c[y[:k]] + 0.5) * (c[y[k:]] + 0.5))) for k in range(1, len(y)))
                pr = lambda S: [EC.parse(s, f) for s in S]
            elif parser == "rb":
                pr = lambda S: [GP.rb(len(s)) for s in S]
            else:
                raise SystemExit("unknown parser")
            res["trees"][n] = {"A": ser(pr(A)), "B": ser(pr(B))}
            print(json.dumps({"n": n, **GP.score(pr(A), [GP.gold(s) for s in A])}), flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(f"{OUT}/trees_{GR}_{parser}_s{seed}.json", "w", encoding="utf-8"), separators=(",", ":"))


if __name__ == "__main__":
    main()

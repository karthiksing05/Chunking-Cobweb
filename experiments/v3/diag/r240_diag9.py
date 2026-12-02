"""Round 240 R6 diagnosis, part 3: length survival.  usage: r240_diag9.py <seed> <n> <mode mbr|gold> <frames>
Draws <frames> frames (no fill) per arm (R5 full 2:2, R6 full 2:2:8, leaf) and fills the same number with the R6 fill
(PoE + pair gate + soft Z); reports the slot-count histogram of drawn frames, of filled outputs, and the survival rate by
frame length, against the training length histogram.  Writes results/story_gen/r240/diag9_<mode>_s<seed>_n<n>.json"""
import json
import os
import random
import sys
from collections import Counter

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r234_grammar2 as G2  # noqa: E402
import r240_cgen as R2  # noqa: E402
import r240_cgen2 as R2b  # noqa: E402
import r240_cgen6 as R6  # noqa: E402
import r240_cgen8 as R8  # noqa: E402
import r240_cgen9 as R9  # noqa: E402
from trellis2.trellis3_r233 import Trellis3R233  # noqa: E402

INF = float("inf")


def main():
    seed, n, mode, F = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    cfg = json.load(open("experiments/v3/results/story_gen/r214p01/cfg_w5.json"))
    train = [s for s, _ in G2.load_corpus_full(seed, n)["train"]][:n]
    R6.LO, R6.HI, R2.MAXD = 3, 14, 20
    if mode == "gold":
        L = Trellis3R233(seed=seed, parse_min_bits=0, force="gold", force_gold=lambda t: G2.gold(t), **cfg)
    else:
        L = Trellis3R233(seed=seed, parse_min_bits=0, **cfg)
    EXP = []
    for s in train:
        a0 = len(L.records)
        L.learn(s, follows=False)
        EXP.append((list(s), a0, len(L.records)))
    L.edge_exact = True
    rd = R2b.Reader(L)
    res = {"seed": seed, "n": n, "mode": mode, "train_len": dict(sorted(Counter(len(s) for s in train).items())), "arms": {}}
    for arm, mk in (("R5_full_2_2", lambda: R8.Gram8(L, EXP, 2, 2, True)), ("R6_full_2_2_8", lambda: R9.Gram9(L, EXP, 2, 2, 8, True)),
                    ("leaf", lambda: R8.Gram8(L, EXP, INF, INF, True))):
        gram = mk()
        g = R8.Gated8(gram, rd, L, "full")
        rng = random.Random("d9-" + arm)
        fl, fail = Counter(), 0
        for _ in range(F):
            f = R2b.frame(gram, rng)
            if f is None:
                fail += 1
                continue
            fl[len(f[0])] += 1
        ol = Counter()
        tried = Counter()
        st0 = dict(g.stat)
        for _ in range(F):
            r = g.try1(rng)
            if r is not None:
                ol[len(r[0])] += 1
        tf = sum(fl.values())
        to = sum(ol.values())
        surv = {L_: (ol[L_] / to) / (fl[L_] / tf) if fl[L_] and to else None for L_ in sorted(fl)}
        res["arms"][arm] = {"frame_fail": fail / F, "frame_len": dict(sorted(fl.items())), "output_len": dict(sorted(ol.items())),
                            "relative_survival_by_len": surv, "mean_frame_len": sum(k * v for k, v in fl.items()) / max(tf, 1),
                            "mean_output_len": sum(k * v for k, v in ol.items()) / max(to, 1), "outputs": to,
                            "slot_accept": g.stat["slot_acc"] / max(g.stat["slot_try"], 1)}
        print(arm, json.dumps(res["arms"][arm]), flush=True)
    json.dump(res, open("%s/diag9_%s_s%d_n%d.json" % (R2.OUT, mode, seed, n), "w"), indent=1)


if __name__ == "__main__":
    main()

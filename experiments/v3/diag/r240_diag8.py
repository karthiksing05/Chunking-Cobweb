"""Round 240 R6 diagnosis, part 2 (no new mechanism; nothing tuned): do the chunk generators make new consistent structures on
grammar 2 when the learner's analyses are different?  usage: r240_diag8.py <seed> <n> <mode> <attempts>
mode: mbr (the learner as in R4-R6) | regen | deriv (learner readout = max log-probability of regenerating the chunks, the
user's 2026-10-18 readout; learning commits that tree) | gold (oracle control: force = gold tree completed right-branching).
Reports (A) committed-tree metrics as r240_diag7.py, (C) R5 full (2,2), R6 full (2,2,8) and leaf generation with the cgen run()
(<attempts> attempts, 50 tries each, new only): distinct, syn share, sem, new-structure sem, verb-less share;
(D) one-swap reachability with learner units and learner classes (R5 name), and three oracle restrictions:
units = gold constituents; swap only between units of equal main-verb status; both.
Writes results/story_gen/r240/diag8_<mode>_s<seed>_n<n>.json"""
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r234_grammar2 as G2  # noqa: E402
import r240_cgen as R2  # noqa: E402
import r240_cgen2 as R2b  # noqa: E402
import r240_cgen3 as R3  # noqa: E402
import r240_cgen6 as R6  # noqa: E402
import r240_cgen7 as R7  # noqa: E402
import r240_cgen8 as R8  # noqa: E402
import r240_cgen9 as R9  # noqa: E402
from r240_diag7 import LEX, mv_index, shape, brackets, gold_parts, tree_metrics  # noqa: E402
from trellis2.trellis3_r233 import Trellis3R233  # noqa: E402

OUT = R2.OUT
INF = float("inf")


def main():
    seed, n, mode, ATT = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    cfg = json.load(open("experiments/v3/results/story_gen/r214p01/cfg_w5.json"))
    train = [s for s, _ in G2.load_corpus_full(seed, n)["train"]][:n]
    R6.LO, R6.HI, R2.MAXD = 3, 14, 20
    seen = {tuple(s) for s in train}
    tshapes = {shape(s) for s in train}
    kw = dict(cfg)
    if mode in ("regen", "deriv"):
        kw["readout"] = mode
    if mode == "gold":
        L = Trellis3R233(seed=seed, parse_min_bits=0, force="gold", force_gold=lambda t: G2.gold(t), **kw)
    else:
        L = Trellis3R233(seed=seed, parse_min_bits=0, **kw)
    t0 = time.time()
    EXP = []
    for s in train:
        a0 = len(L.records)
        L.learn(s, follows=False)
        EXP.append((list(s), a0, len(L.records)))
    L.edge_exact = True
    res = {"seed": seed, "n": n, "mode": mode, "learn_s": round(time.time() - t0)}
    print(json.dumps(res), flush=True)
    comm = []
    for toks, a0, a1 in EXP:
        comm.append([e for e in L.records[a0:a1] if e.token is None and R3.committed(e) == "c"])
    spansets = [{e.span for e in cs} for cs in comm]
    res["A_metrics"] = tree_metrics(train, spansets)
    print("A", json.dumps({c: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()} for c, m in res["A_metrics"].items()}), flush=True)
    res["A_examples"] = []
    k = Counter()
    for i, toks in enumerate(train):
        f = gold_parts(toks)["flags"][0]
        if k[f] < 3:
            k[f] += 1
            res["A_examples"].append([f, brackets(toks, spansets[i])])
            print("  ", f, brackets(toks, spansets[i]), flush=True)

    # C generation with the registered run() (new-only, 50 tries per attempt)
    rd = R2b.Reader(L)
    res["C"] = {}
    for arm, mk in (("R5_full_2_2", lambda: R8.Gram8(L, EXP, 2, 2, True)), ("R6_full_2_2_8", lambda: R9.Gram9(L, EXP, 2, 2, 8, True)),
                    ("leaf", lambda: R8.Gram8(L, EXP, INF, INF, True)), ("stored_2_2", lambda: R8.Gram8(L, EXP, 2, 2, True))):
        gram = mk()
        g = R8.Gated8(gram, rd, L, "stored" if arm.startswith("stored") else "full")
        R2b.show = R9.make_show(gram)
        t1 = time.time()
        c = R7.run(arm, lambda r, s_, g=g: g.gen(r, s_), seen, seed, n, G2.judge, ATT=ATT)
        sents = c["sentences"]
        ns = [s for s, lb in sents if lb == "sem" and shape(s.split()) not in tshapes]
        nsn = [s for s, lb in sents if lb != "sem" and shape(s.split()) not in tshapes]
        vb = sum(1 for s, lb in sents if lb == "non" and G2.judge(s.split())[1] == "verb")
        res["C"][arm] = {"attempts": ATT, "distinct_new": c["distinct_new"], "syn_share": c["syn_share"], "sem": c["sem"],
                         "sem_share": c["sem_share"], "new_structure_sem": len(ns), "new_structure_other": len(nsn),
                         "verbless_share": vb / max(c["distinct_new"], 1), "mean_len": sum(len(s.split()) for s, _ in sents) / max(len(sents), 1),
                         "new_structure_sem_examples": ns[:10], "secs": round(time.time() - t1)}
        print("C", arm, json.dumps({x: (round(v, 3) if isinstance(v, float) else v) for x, v in res["C"][arm].items()}), flush=True)

    # D one-swap reachability with oracle restrictions
    g5 = R8.Gram8(L, EXP, 2, 2, True)
    mvs = [mv_index(t) for t in train]
    inst = []
    for si, cs in enumerate(comm):
        gs = G2.gold(train[si])
        for e in cs:
            if e.span != (0, len(train[si])) and e.leaf is not None:
                m = mvs[si]
                inst.append((si, e, e.span in gs, e.span[0] <= m < e.span[1]))
    groups = defaultdict(list)
    for si, e, isg, hasmv in inst:
        groups[g5.cname(e)].append((si, e.span, isg, hasmv))
    res["D"] = {}
    for var in ("learner", "gold_units", "same_mv_status", "gold_units+same_mv"):
        rng = random.Random("swap8-" + var)
        made, swaps = {}, 0
        for key, mem in groups.items():
            for si, (a, b), isg, hasmv in mem:
                if var in ("gold_units", "gold_units+same_mv") and not isg:
                    continue
                cand = [x for x in mem if x[0] != si and (var in ("learner", "same_mv_status") or x[2])
                        and (var in ("learner", "gold_units") or x[3] == hasmv)]
                if not cand:
                    continue
                for _ in range(10):
                    sj, (c_, d), _, _ = cand[int(rng.random() * len(cand))]
                    new = tuple(train[si][:a]) + tuple(train[sj][c_:d]) + tuple(train[si][b:])
                    swaps += 1
                    if new in seen or not 3 <= len(new) <= 14 or new in made:
                        continue
                    made[new] = G2.judge(list(new))
        cc = Counter(v[0] for v in made.values())
        ns = [w for w, v in made.items() if v[0] == "sem" and shape(w) not in tshapes]
        res["D"][var] = {"units": sum(1 for x in inst if var in ("learner", "same_mv_status") or x[2]), "swaps": swaps,
                         "distinct_new": len(made), "syn_share": (cc["syn"] + cc["sem"]) / max(len(made), 1), "sem": cc["sem"],
                         "new_structure_sem": len(ns), "examples": [" ".join(w) for w in ns[:5]]}
        print("D", var, json.dumps(res["D"][var]), flush=True)
    json.dump(res, open("%s/diag8_%s_s%d_n%d.json" % (OUT, mode, seed, n), "w"), indent=1)


if __name__ == "__main__":
    main()

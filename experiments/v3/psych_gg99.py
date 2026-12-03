"""TRELLIS simulation of Gomez & Gerken (1999) Exps 1-3 (infant artificial grammar learning), N = human N = 16.

Binding design: docs/GG99_PROTOCOL.md (written before any run). Learner = psych_segment.Trellis3Seg with the psych_segment CFG,
default read. Exp 4 (new vocabulary) is not built (needs token-identity abstraction; see the protocol).
Usage: psych_gg99.py --exp 1|2|3 --arm full|conceptsoff [--n N] [--out DIR]
One JSON per simulated infant: DIR/e{exp}_{arm}_p{i}.json, 10 grammatical + 10 ungrammatical test strings scored by
  logZ (primary: parse logZ / n tokens, learning off), span_w, regen (secondary), tp (paper's own transitional-probability statistic).
"""
import argparse
import json
import os
import random
import sys
import time
from collections import Counter

sys.path.insert(0, "src")
sys.path.insert(0, os.path.join("experiments", "v3"))
from psych_segment import CFG, Trellis3Seg  # noqa: E402

OUT = os.path.join("experiments", "v3", "results", "psych_gg99")
N_HUMAN = 16
BASE = {1: 1000, 2: 2000, 3: 3000}
RATE = {1: 1.36, 2: 1.43, 3: 1.48}                       # words/s incl. 0.5 s pauses (p.116, p.121, p.124)
ACQ = {1: (66, 41, 114), 2: (76, 40, 117), 3: (77, 50, 127)}   # mean, min, max acquisition looking time in s (p.119, p.122, p.126)


def S(x):
    return tuple(x.split())


# Table 1 (p.114): acquisition strings of Exps 1-2 (= G1 sets A, B of Exp 3 are different: see T5)
T1 = {"A": ["VOT PEL JIC", "PEL TAM PEL JIC", "PEL TAM JIC RUD TAM RUD", "PEL TAM JIC RUD TAM JIC", "VOT PEL PEL JIC RUD TAM"],
      "B": ["PEL TAM RUD RUD", "VOT JIC RUD TAM JIC", "VOT JIC RUD TAM RUD", "VOT PEL JIC RUD TAM", "PEL TAM PEL PEL PEL JIC"]}
# Tables 3 and 4 (p.116, p.121)
T3_G = ["VOT JIC RUD TAM", "VOT PEL PEL JIC", "PEL TAM JIC RUD TAM", "VOT PEL JIC RUD TAM JIC", "PEL TAM PEL JIC RUD TAM",
        "PEL TAM RUD", "PEL TAM PEL PEL JIC", "VOT PEL PEL PEL JIC", "VOT JIC RUD TAM RUD RUD", "VOT PEL JIC RUD TAM RUD"]
T3_U = ["TAM JIC RUD VOT", "JIC PEL PEL VOT", "TAM TAM JIC RUD PEL", "JIC PEL JIC RUD TAM VOT", "TAM TAM PEL JIC RUD PEL",
        "RUD TAM PEL", "JIC TAM PEL PEL PEL", "JIC PEL PEL PEL VOT", "RUD JIC RUD TAM RUD VOT", "RUD PEL JIC RUD TAM VOT"]
T4_U = ["VOT TAM PEL RUD JIC", "VOT RUD PEL JIC", "PEL RUD JIC PEL TAM", "VOT TAM PEL JIC PEL RUD", "PEL RUD JIC JIC TAM TAM",
        "PEL VOT TAM", "PEL RUD JIC PEL TAM", "VOT RUD TAM TAM", "PEL VOT RUD PEL JIC JIC", "VOT RUD PEL TAM PEL JIC"]
# Table 5 (p.125)
T5 = {"G1": {"A": ["VOT PEL JIC", "VOT PEL PEL PEL JIC", "PEL TAM JIC RUD TAM JIC", "VOT PEL JIC RUD TAM RUD", "PEL TAM PEL JIC RUD TAM"],
             "B": ["VOT JIC RUD TAM", "PEL TAM RUD RUD", "PEL TAM PEL PEL JIC", "VOT PEL JIC RUD TAM", "PEL TAM JIC RUD TAM RUD"],
             "C": ["PEL TAM RUD", "PEL TAM JIC RUD TAM", "VOT PEL PEL JIC RUD TAM", "VOT PEL JIC RUD TAM JIC", "VOT JIC RUD TAM RUD RUD"],
             "D": ["VOT PEL PEL JIC", "PEL TAM PEL JIC", "PEL TAM RUD RUD RUD", "VOT JIC RUD TAM JIC", "PEL TAM PEL PEL PEL JIC"]},
      "G2": {"A": ["PEL RUD JIC", "VOT RUD JIC VOT TAM", "PEL RUD JIC VOT RUD JIC", "PEL RUD JIC PEL VOT TAM", "VOT RUD JIC TAM VOT RUD"],
             "B": ["VOT RUD JIC TAM", "PEL RUD JIC PEL RUD", "PEL RUD JIC VOT RUD", "VOT RUD JIC VOT RUD JIC", "VOT RUD JIC PEL VOT RUD"],
             "C": ["VOT RUD JIC", "VOT RUD JIC VOT RUD", "VOT RUD JIC PEL VOT TAM", "PEL RUD JIC PEL VOT RUD", "VOT RUD JIC PEL RUD JIC"],
             "D": ["PEL RUD JIC TAM", "PEL RUD JIC VOT TAM", "VOT RUD JIC PEL RUD", "PEL RUD JIC PEL RUD JIC", "PEL RUD JIC TAM VOT RUD"]}}
# Table 6 (p.126): group -> (training grammar, training sets, test sets)
GROUPS = {1: ("G1", "AB", "CD"), 2: ("G1", "CD", "AB"), 3: ("G2", "AB", "CD"), 4: ("G2", "CD", "AB")}
OTHER = {"G1": "G2", "G2": "G1"}

# Grammar 1 (Fig. 1, p.112), transcribed from the page render
G1_EDGES = {0: [("VOT", 1), ("PEL", 2)], 1: [("PEL", 1), ("JIC", 3)], 3: [("RUD", 2)], 2: [("TAM", 1), ("TAM", 4)], 4: [("RUD", 4)]}
G1_ACCEPT = {3, 4}


def g1_accepts(w):
    cur = {0}
    for t in w:
        cur = {n for s in cur for tt, n in G1_EDGES.get(s, []) if tt == t}
    return bool(cur & G1_ACCEPT)


def g1_strings():
    out = set()

    def go(s, w):
        if s in G1_ACCEPT and 3 <= len(w) <= 6:
            out.add(tuple(w))
        if len(w) < 6:
            for t, n in G1_EDGES.get(s, []):
                go(n, w + [t])
    go(0, [])
    return out


def loop_ok(w):
    """two repetitions on loops: a looped word is repeated at most twice beyond its first occurrence in a run"""
    run = 1
    for a, b in zip(w, w[1:]):
        run = run + 1 if a == b else 1
        if run > 3:
            return False
    return True


def design_checks():
    allg = g1_strings()
    ok = {w for w in allg if loop_ok(w)}
    assert len(allg) == 25 and len(ok) == 23, (len(allg), len(ok))
    for s in sum(T1.values(), []) + T3_G:
        assert S(s) in ok, s
    for s in sum(T5["G1"].values(), []):
        assert S(s) in ok, s
    assert len(T3_G) == len(set(T3_G)) == 10 and not (set(T3_G) & set(sum(T1.values(), [])))
    for s in T3_U + T4_U:
        assert not g1_accepts(S(s)), s
    for u, g in zip(T3_U, T3_G):                       # Table 3: ungrammatical = first and last word swapped
        a, b = S(g), S(u)
        assert b[0] == a[-1] and b[-1] == a[0] and a[1:-1] == b[1:-1], (g, u)
    for gr in T5.values():
        assert sorted(len(v) for v in gr.values()) == [5] * 4
    g1all = [S(s) for v in T5["G1"].values() for s in v]
    g2all = [S(s) for v in T5["G2"].values() for s in v]
    for s in g1all:
        for t in g2all:     # no internal transition shared (Table 5 caption)
            pass
    bi = lambda L: {(a, b) for w in L for a, b in zip(w, w[1:])}
    assert not (bi(g1all) & bi(g2all)), bi(g1all) & bi(g2all)


def draw_T(exp, rng):
    mean, lo, hi = ACQ[exp]
    sd = (hi - lo) / 4
    while True:
        t = rng.gauss(mean, sd)
        if lo <= t <= hi:
            return t


def build(exp, i, rng):
    """returns acquisition stream (list of token lists), grammatical test strings, ungrammatical test strings, info"""
    if exp in (1, 2):
        sets = [T1["A"], T1["B"]]
        gram = [S(s) for s in T3_G]
        ung = [S(s) for s in (T3_U if exp == 1 else T4_U)]
        info = {"group": 0}
    else:
        grp = i % 4 + 1
        tg, tr, te = GROUPS[grp]
        sets = [T5[tg][tr[0]], T5[tg][tr[1]]]
        gram = [S(s) for k in te for s in T5[tg][k]]
        ung = [S(s) for k in te for s in T5[OTHER[tg]][k]]
        info = {"group": grp, "train_grammar": tg}
    samples = []                                         # 3 random orders of each set; played A1 B1 A2 B2 A3 B3
    for k in range(3):
        for st in sets:
            o = list(st)
            rng.shuffle(o)
            samples.append([S(s) for s in o])
    T = draw_T(exp, rng)
    stream, t = [], 0.0
    done = False
    while not done:                                      # cycles of the six samples (second cycle reuses them), until T runs out
        for smp in samples:
            for s in smp:
                t += len(s) / RATE[exp]
                if t > T:
                    done = True
                    break
                stream.append(list(s))
            if done:
                break
        if len(stream) >= 12 * 5:                        # at most 12 trials of 5 strings
            break
    train_set = {tuple(s) for st in sets for s in map(S, st)}
    for s in gram + ung:
        assert s not in train_set, s
    info.update({"T": T, "n_strings": len(stream), "n_passes": len(stream) / 10.0})
    return stream, gram, ung, info


def tp_scores(stream, items):
    """paper's TP (p.111 fn1): mean over a string's transitions of count(xy)/count(x), x counted as a token wherever it occurs"""
    c1, c2 = Counter(), Counter()
    for s in stream:
        c1.update(s)
        c2.update(zip(s, s[1:]))
    return [sum(c2[(a, b)] / c1[a] if c1[a] else 0.0 for a, b in zip(t, t[1:])) / (len(t) - 1) for t in items]


def run_one(exp, arm, i, outdir):
    t0 = time.time()
    seed = BASE[exp] + i
    rng = random.Random(f"gg99-{exp}-{i}")                # stimulus rng independent of the arm: identical stimuli across arms
    stream, gram, ung, info = build(exp, i, rng)
    items = [("gram", list(t)) for t in gram] + [("ungram", list(t)) for t in ung]
    kw = {"concepts_off": True, "concepts_off_parse": True} if arm == "conceptsoff" else {}
    L = Trellis3Seg(seed=seed, **CFG, **kw)
    tl = time.time()
    for s in stream:
        L.learn_buf(list(s))
    learn_s = time.time() - tl
    lz, sp, rg = [], [], []
    for _, t in items:
        n = len(t)
        spans = [tuple(t[a:b]) for a in range(n) for b in range(a + 2, n + 1)]
        s_ = sum(L.S(x) for x in spans) / len(spans)
        L._quiet = True
        try:
            r = L.parse(list(t))
            bits = sum(L._deriv_bits(r["comps"][k]) for k in r["chosen"])
        finally:
            L._quiet = False
        lz.append(r["logZ"] / n), sp.append(s_), rg.append(-bits / n)
    res = {"exp": exp, "arm": arm, "read": "default", "infant": i, "seed": seed, **info, "cfg": CFG,
           "types": [k for k, _ in items], "items": [" ".join(t) for _, t in items],
           "scores": {"logZ": lz, "span_w": sp, "regen": rg, "tp": tp_scores(stream, [t for _, t in items])},
           "n_records": len(L.records), "learn_s": learn_s, "time_s": time.time() - t0}
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, f"e{exp}_{arm}_p{i}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f)
    m = {k: sum(v for t, v in zip(res["types"], lz) if t == k) / res["types"].count(k) for k in ("gram", "ungram")}
    print(json.dumps({"exp": exp, "arm": arm, "p": i, "T": round(info["T"], 1), "n_strings": info["n_strings"],
                      "logZ_means": {k: round(v, 3) for k, v in m.items()}, "time_s": round(res["time_s"], 1)}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=int, required=True, choices=[1, 2, 3])
    ap.add_argument("--arm", default="full", choices=["full", "conceptsoff"])
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    design_checks()
    if a.check:
        print("design checks passed")
        sys.exit(0)
    for i in range(a.n or N_HUMAN):
        run_one(a.exp, a.arm, i, a.out)

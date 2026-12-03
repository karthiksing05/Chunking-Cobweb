"""RNA13b: Reeder, Newport & Aslin (2013) Exps 1-4 with the paper's own materials (docs/RNA13_MATERIALS.md).

Corrections relative to psych_rna13.py (not edited; reused by import): Table 1 words, Table 2 H/z/s sets, Exp 2 novel subsets
counterbalanced, Exp 3/4 every A_B frame heard as in the paper, test = 9 familiar + 9 novel (each twice) + 18 different ungrammatical items.
Learner, CFG, N, seeds (BASE+i), score (logZ/token), per-participant min-max scaling: unchanged from psych_rna13.py.
Usage: psych_rna13b.py --exp 1|2|3|4 --arm full|conceptsoff [--n N] [--out DIR] [--read default|backoff (step 1 only)]
"""
import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, "src")
sys.path.insert(0, os.path.join("experiments", "v3"))
from psych_rna13 import BASE, N_HUMAN, PASSES, tp_scores  # noqa: E402
from psych_segment import CFG, Trellis3Seg  # noqa: E402

OUT = os.path.join("experiments", "v3", "results", "psych_rna13b")

# Table 1 (p. 35). Order within a category = order printed (A1,A2,A3 = first, second, third listed); the paper does not state it.
LANG = {
    1: {"Q": ["spad", "klidum"], "A": ["flairb", "daffin", "glim"], "X": ["tomber", "zub", "lapal"],
        "B": ["fluggit", "mawg", "bleggin"], "R": ["gentif", "frag"]},
    2: {"Q": ["frag", "daffin"], "A": ["gentif", "mawg", "klidum"], "X": ["spad", "fluggit", "bleggin"],
        "B": ["zub", "tomber", "glim"], "R": ["lapal", "flairb"]},
}

# Table 2 (p. 36), 0-indexed (a, x, b). Read from the page image.
ALL = [(a, x, b) for a in range(3) for x in range(3) for b in range(3)]
STAR = [t for t in ALL if sum(t) % 3 != 1]        # Exp 1 shown (18); withheld = sum % 3 == 1
CROSS = [t for t in ALL if sum(t) % 3 == 2]       # Exp 2 shown (9)
CIRCLE = [(0, 0, 2), (1, 0, 1), (1, 0, 2),       # Exp 3/4 shown (9): X1 A1B3 A2B2 A2B3
          (1, 1, 0), (2, 1, 0), (2, 1, 2),       #                    X2 A2B1 A3B1 A3B3
          (0, 2, 0), (0, 2, 1), (2, 2, 1)]       #                    X3 A1B1 A1B2 A3B2
assert len(STAR) == 18 and len(CROSS) == 9 and len(CIRCLE) == 9 and set(CROSS) <= set(STAR) and set(CIRCLE) <= set(STAR)
assert len({(a, b) for a, x, b in CIRCLE}) == 9 and len({(a, b) for a, x, b in CROSS}) == 9


def shown_types(exp):
    return {1: STAR, 2: CROSS, 3: CIRCLE, 4: CIRCLE}[exp]


def familiar_types(exp):
    # Exp 1: the paper does not say which 9 of the 18 shown strings are tested (Supplementary); choice = the Exp 2 set (CROSS).
    return CROSS if exp == 1 else shown_types(exp)


def novel_types(exp, subset=0):
    if exp == 1:
        return [t for t in ALL if sum(t) % 3 == 1]                 # the 9 withheld
    if exp == 2:                                                   # 18 unseen; two counterbalanced subsets of 9 (p. 39)
        return [t for t in ALL if sum(t) % 3 == (0 if subset == 0 else 1)]
    out = []                                                       # Exp 3/4: 9 of the 18 unseen; 3 per X (my choice)
    for x in range(3):
        sa = sorted({a for a, xx, b in CIRCLE if xx == x})
        sb = sorted({b for a, xx, b in CIRCLE if xx == x})
        am, bm = [a for a in range(3) if a not in sa][0], [b for b in range(3) if b not in sb][0]
        seen = {(a, b) for a, xx, b in CIRCLE if xx == x}
        two = [(a, b) for a in sa for b in sb if (a, b) not in seen]
        assert len(two) == 1
        out += [(two[0][0], x, two[0][1]),       # heard-2-bigram: both AX and XB heard, trigram unseen
                (am, x, sb[0]),                  # A never with X, B heard with X
                (sa[-1], x, bm)]                 # B never with X, A heard with X
    return out


def ungram_items():
    """18 different ungrammatical strings (my choice; Supplementary unavailable): for each X and j=0..2,
    A_j X A_{j+1} and B_j X B_{j+1} (indices mod 3): never a repeated token. Half = which test half (9 + 9)."""
    h1, h2 = [], []
    for x in range(3):
        h1 += [("A", x, x, (x + 1) % 3), ("B", x, x, (x + 1) % 3), ("A", (x + 1) % 3, x, (x + 2) % 3)]
        h2 += [("B", (x + 1) % 3, x, (x + 2) % 3), ("A", (x + 2) % 3, x, x), ("B", (x + 2) % 3, x, x)]
    out = h1 + h2
    assert len(set(out)) == 18
    return out


def flank_assign(shown):
    """Q index per type: within each A the types (sorted by x, b) alternate Q1,Q2,... starting at OFF[a]; R likewise within each B
    (sorted by x, a). Gives each A both Q's and each B both R's (flanker not informative of A/B) and each X every Q and R (p. 36).
    Offsets (0,0,1,0,0,1) = first offset vector in lexicographic order that satisfies this for Exps 1-4 (searched before any run)."""
    off = (0, 0, 1, 0, 0, 1)
    q, r = {}, {}
    for a in range(3):
        for k, t in enumerate(sorted([t for t in shown if t[0] == a], key=lambda t: (t[1], t[2]))):
            q[t] = (k + off[a]) % 2
    for b in range(3):
        for k, t in enumerate(sorted([t for t in shown if t[2] == b], key=lambda t: (t[1], t[0]))):
            r[t] = (k + off[3 + b]) % 2
    return q, r


def build(exp, lang, subset=0):
    R = LANG[lang]
    shown = shown_types(exp)
    qi, ri = flank_assign(shown)
    sents = []
    for t in shown:
        a, x, b = t
        core = [R["A"][a], R["X"][x], R["B"][b]]
        q, r = R["Q"][qi[t]], R["R"][ri[t]]
        sents += [core, [q] + core, core + [r], [q] + core + [r]]
    items = []                                                      # first half, then second half (each: 9 fam, 9 nov... see below)
    fam = [("familiar", [R["A"][a], R["X"][x], R["B"][b]]) for a, x, b in familiar_types(exp)]
    nov = [("novel", [R["A"][a], R["X"][x], R["B"][b]]) for a, x, b in novel_types(exp, subset)]
    ung = [("ungram", [R[c][p], R["X"][x], R[c][q]]) for c, p, x, q in ungram_items()]
    assert len(fam) == 9 and len(nov) == 9 and len(ung) == 18
    items = fam + nov + ung[:9] + fam + nov + ung[9:]               # 54 test trials: 2 halves x (9 fam + 9 nov + 9 ung)
    shown_set = {tuple(s) for s in sents}
    for k, t in nov + ung:
        assert tuple(t) not in shown_set
    for k, t in fam:
        assert tuple(t) in shown_set
    return sents, items


def design_checks():
    for exp in (1, 2, 3, 4):
        for lang in (1, 2):
            for subset in (0, 1):
                sents, items = build(exp, lang, subset)
                assert len(sents) == (72 if exp == 1 else 36)
                core = [s for s in sents if len(s) == 3]
                assert len(core) == len(shown_types(exp))
                frames = {}
                for a, x, b in shown_types(exp):
                    frames[(a, b)] = frames.get((a, b), 0) + 1
                assert len(frames) == 9 and len(set(frames.values())) == 1     # each A_B frame equally often
                R = LANG[lang]
                for x in range(3):       # each X seen with every Q and every R
                    xs = [s for s in sents if R["X"][x] in s]
                    assert {w for s in xs for w in s} >= set(R["Q"]) | set(R["R"])
                for cat, flank in (("A", "Q"), ("B", "R")):    # flank words not deterministic given A / B
                    for w in R[cat]:
                        ws = [s for s in sents if w in s]
                        assert len({f for s in ws for f in s if f in R[flank]}) == 2


def run_one(exp, arm, i, outdir, read="default"):
    t0 = time.time()
    seed = BASE[exp] + i
    lang = 1 if i % 2 == 0 else 2
    if exp == 1:
        lang = 1 if i < 8 else 2
    subset = (i // 2) % 2 if exp == 2 else 0
    sents, items = build(exp, lang, subset)
    rng = random.Random(f"rna13-{seed}")
    stream = []
    for _ in range(PASSES[exp]):
        p = list(sents)
        rng.shuffle(p)
        stream += p
    kw = {"concepts_off": True, "concepts_off_parse": True} if arm == "conceptsoff" else {}
    if read == "backoff":
        from trellis2.trellis3_backoff import with_backoff  # noqa: E402
        Learner = with_backoff(Trellis3Seg)
    else:
        Learner = Trellis3Seg
    L = Learner(seed=seed, **CFG, **kw)
    tl = time.time()
    for s in stream:
        L.learn_buf(list(s))
    learn_s = time.time() - tl
    cache = {}
    lz, sp, rg = [], [], []
    for _, t in items:
        key = tuple(t)
        if key not in cache:             # frozen learner, deterministic parse: a repeated item gets the identical score
            n = len(t)
            spans = [tuple(t[a:b]) for a in range(n) for b in range(a + 2, n + 1)]
            s_ = sum(L.S(x) for x in spans) / len(spans)
            L._quiet = True
            try:
                r = L.parse(list(t))
                bits = sum(L._deriv_bits(r["comps"][k]) for k in r["chosen"])
            finally:
                L._quiet = False
            cache[key] = (r["logZ"] / n, s_, -bits / n)
        a_, b_, c_ = cache[key]
        lz.append(a_), sp.append(b_), rg.append(c_)
    res = {"exp": exp, "arm": arm, "read": read, "participant": i, "seed": seed, "lang": lang, "subset": subset,
           "n_sentences": len(sents), "n_exposures": len(stream), "cfg": CFG, "types": [k for k, _ in items],
           "items": [" ".join(t) for _, t in items],
           "scores": {"logZ": lz, "span_w": sp, "regen": rg, "tp": tp_scores(stream, items)},
           "n_records": len(L.records), "learn_s": learn_s, "time_s": time.time() - t0}
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, f"e{exp}_{arm}_p{i}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f)
    m = {k: sum(v for t, v in zip(res["types"], lz) if t == k) / res["types"].count(k) for k in ("familiar", "novel", "ungram")}
    print(json.dumps({"exp": exp, "arm": arm, "p": i, "logZ_means": {k: round(v, 3) for k, v in m.items()},
                      "n_records": res["n_records"], "time_s": round(res["time_s"], 1)}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=int, required=True, choices=[1, 2, 3, 4])
    ap.add_argument("--arm", default="full", choices=["full", "conceptsoff"])
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--read", default="default", choices=["default", "backoff"])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    design_checks()
    if a.check:
        print("design checks passed")
        sys.exit(0)
    for i in range(a.n or N_HUMAN[a.exp]):
        run_one(a.exp, a.arm, i, a.out, a.read)

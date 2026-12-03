"""TRELLIS simulation of Gomez (2002) Exp 1 (48 adults), Exp 2 (48 infants), follow-up (36 adults).

Binding design: docs/G02_PROTOCOL.md (written before any code). Learner = psych_segment.Trellis3Seg with CFG (C3), default read.
Usage: psych_g02.py --exp 1|2|3 (3 = follow-up) --arm full|conceptsoff [--n N] [--out DIR] [--check]
One JSON per simulated participant: DIR/e{exp}_{arm}_p{i}.json with all test-string scores: span_w (primary), logZ (per token),
b1 (word-bigram TP), b2 (exemplar count). Participant index i -> (set size, language) is interleaved (see cell()).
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

OUT = os.path.join("experiments", "v3", "results", "psych_g02")
A_, B_, C_ = ["pel", "vot", "dak"], ["rud", "jic", "tood"], None
XPOOL = ("wadim kicey puser fengle coomo loga gople taspu hiftam deecha vamey skiger benez gensim feenam laeljeen chila roosa "
         "plizet balip malsig suleb nilbo wiffle").split()
assert len(XPOOL) == 24 and len(set(XPOOL)) == 24
# Exp 1 / follow-up: L1 = aXd bXe cXf ; L2 = aXe bXf cXd
DEPS1 = {1: [("pel", "rud"), ("vot", "jic"), ("dak", "tood")], 2: [("pel", "jic"), ("vot", "tood"), ("dak", "rud")]}
# Exp 2: two dependencies
DEPS2 = {1: [("pel", "rud"), ("vot", "jic")], 2: [("pel", "jic"), ("vot", "rud")]}
BASE = {1: 5000, 2: 6000, 3: 7000}
SIZES = {1: (2, 6, 12, 24), 2: (3, 12, 24), 3: (2, 6, 12)}
NPART = {1: 48, 2: 48, 3: 36}
XTEST = {1: XPOOL[:2], 2: XPOOL[:3], 3: XPOOL[:2]}


def cell(exp, i):
    """interleaved assignment: language = i % 2, set size cycles through the exp's sizes: 6/6/6/6 (Exp1), 8/8/8 per language (Exp 2),
    6/6/6 per language (follow-up)"""
    sz = SIZES[exp]
    return sz[(i // 2) % len(sz)], 1 + i % 2


def deps(exp, lang):
    return (DEPS2 if exp == 2 else DEPS1)[lang]


def strings(exp, lang, k):
    return [(a, x, d) for a, d in deps(exp, lang) for x in XPOOL[:k]]


def iterations(exp, k):
    nd = len(deps(exp, 1))
    if exp == 1:
        return 432 // (nd * k)
    if exp == 2:
        return 48 // (nd * k)
    return 6


def design_checks():
    for exp in (1, 2, 3):
        for k in SIZES[exp]:
            n1 = strings(exp, 1, k)
            n2 = strings(exp, 2, k)
            assert len(n1) == len(n2) == len(deps(exp, 1)) * k
            tot = len(n1) * iterations(exp, k)
            if exp == 1:
                assert tot == 432
            if exp == 2:
                assert tot == 48
            if exp == 3:
                assert tot == {2: 36, 6: 108, 12: 216}[k], tot
            bi = lambda L: {(a, b) for w in L for a, b in zip(w, w[1:])}
            assert bi(n1) == bi(n2), (exp, k)
            assert {w[0] for w in n1} == {w[0] for w in n2} and {w[-1] for w in n1} == {w[-1] for w in n2}
            assert not (set(n1) & set(n2))
            for lang in (1, 2):
                tr, un = test_strings(exp, lang)
                tr_set = set(strings(exp, lang, k))
                assert all(s in tr_set for s in tr), (exp, k, lang)
                assert not any(s in tr_set for s in un), (exp, k, lang)
                assert len(tr) == len(un) == (6 if exp != 3 else 6) and (len(tr) == len(deps(exp, lang)) * len(XTEST[exp]))
    # Exp 1 counts per cell
    from collections import Counter as C
    assert C(cell(1, i) for i in range(48)) == C({(k, l): 6 for k in SIZES[1] for l in (1, 2)})
    assert C(cell(2, i) for i in range(48)) == C({(k, l): 8 for k in SIZES[2] for l in (1, 2)})
    assert C(cell(3, i) for i in range(36)) == C({(k, l): 6 for k in SIZES[3] for l in (1, 2)})
    # paper Table 1 / 3 test strings
    t1, u1 = test_strings(1, 1)
    assert {" ".join(s) for s in t1} == {"pel wadim rud", "vot wadim jic", "dak wadim tood", "pel kicey rud", "vot kicey jic", "dak kicey tood"}
    assert {" ".join(s) for s in u1} == {"pel wadim jic", "vot wadim tood", "dak wadim rud", "pel kicey jic", "vot kicey tood", "dak kicey rud"}


def test_strings(exp, lang):
    other = 3 - lang
    X = XTEST[exp]
    tr = [(a, x, d) for x in X for a, d in deps(exp, lang)]
    un = [(a, x, d) for x in X for a, d in deps(exp, other)]
    return tr, un


def b1_scores(stream, items):
    """word-bigram TP: mean over a string's transitions of count(xy)/count(x), x counted as a token wherever it occurs"""
    c1, c2 = Counter(), Counter()
    for s in stream:
        c1.update(s)
        c2.update(zip(s, s[1:]))
    return [sum(c2[(a, b)] / c1[a] if c1[a] else 0.0 for a, b in zip(t, t[1:])) / (len(t) - 1) for t in items]


def run_one(exp, arm, i, outdir):
    t0 = time.time()
    seed = BASE[exp] + i
    k, lang = cell(exp, i)
    rng = random.Random(f"g02-{exp}-{i}")                 # stimulus order independent of arm
    stream = [list(s) for s in strings(exp, lang, k) for _ in range(iterations(exp, k))]
    rng.shuffle(stream)
    tr, un = test_strings(exp, lang)
    tr_set = {tuple(s) for s in stream}
    assert all(s in tr_set for s in tr) and not any(s in tr_set for s in un)
    items = [("trained", list(t)) for t in tr] + [("untrained", list(t)) for t in un]
    kw = {"concepts_off": True, "concepts_off_parse": True} if arm == "conceptsoff" else {}
    L = Trellis3Seg(seed=seed, **CFG, **kw)
    tl = time.time()
    for s in stream:
        L.learn_buf(list(s))
    learn_s = time.time() - tl
    lz, sp = [], []
    for _, t in items:
        n = len(t)
        spans = [tuple(t[a:b]) for a in range(n) for b in range(a + 2, n + 1)]
        sp.append(sum(L.S(x) for x in spans) / len(spans))
        L._quiet = True
        try:
            r = L.parse(list(t))
        finally:
            L._quiet = False
        lz.append(r["logZ"] / n)
    ex = Counter(tuple(s) for s in stream)
    res = {"exp": exp, "arm": arm, "read": "default", "participant": i, "seed": seed, "set_size": k, "lang": lang,
           "n_train": len(stream), "cfg": CFG, "types": [t for t, _ in items], "items": [" ".join(t) for _, t in items],
           "scores": {"span_w": sp, "logZ": lz, "b1": b1_scores(stream, [t for _, t in items]), "b2": [float(ex[tuple(t)]) for _, t in items]},
           "n_records": len(L.records), "learn_s": learn_s, "time_s": time.time() - t0}
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, f"e{exp}_{arm}_p{i}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f)
    m = {t: sum(v for ty, v in zip(res["types"], sp) if ty == t) / 6 for t in ("trained", "untrained")}
    print(json.dumps({"exp": exp, "arm": arm, "p": i, "k": k, "lang": lang, "n_train": len(stream),
                      "span_w_means": {a: round(b, 4) for a, b in m.items()}, "time_s": round(res["time_s"], 1)}), flush=True)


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
    for i in range(a.n or NPART[a.exp]):
        run_one(a.exp, a.arm, i, a.out)

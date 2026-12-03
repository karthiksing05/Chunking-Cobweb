"""TRELLIS simulation of Reeder, Newport & Aslin (2013) Exps 1-4 (distributional category learning), N = human N.

Binding design: docs/RNA13_PROTOCOL.md (written before any run). Learner = psych_segment.Trellis3Seg with the psych_segment CFG.

Usage: psych_rna13.py --exp 1|2|3|4 --arm full|conceptsoff [--n N] [--out DIR]
One JSON per simulated participant: DIR/e{exp}_{arm}_p{i}.json with 27 test items scored by
  logZ (primary: parse logZ / n tokens, learning off), span_w, regen (secondary), tp (word-bigram baseline, mean of P(X|A), P(B|X)).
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

OUT = os.path.join("experiments", "v3", "results", "psych_rna13")
N_HUMAN = {1: 17, 2: 16, 3: 24, 4: 16}
PASSES = {1: 4, 2: 4, 3: 4, 4: 12}
BASE = {1: 1000, 2: 2000, 3: 3000, 4: 4000}
POOL = ["jux", "dak", "pel", "rud", "tam", "vot", "sib", "kem", "lef", "nug", "bol", "wim", "fid"]


def roles(lang):
    """Word-to-category assignment: language 1 or 2 (two fixed permutations of the 13-word pool)."""
    pool = POOL if lang == 1 else POOL[6:] + POOL[:6]
    return {"A": pool[0:3], "X": pool[3:6], "B": pool[6:9], "Q": pool[9:11], "R": pool[11:13]}


def shown_types(exp):
    """(a, x, b) index triples shown in exposure."""
    allt = [(a, x, b) for a in range(3) for x in range(3) for b in range(3)]
    if exp == 1:
        return [t for t in allt if sum(t) % 3 != 0]
    if exp == 2:
        return [t for t in allt if sum(t) % 3 == 0]
    ts = []
    for i in range(3):
        ts += [(i, i, i), ((i + 1) % 3, i, (i + 1) % 3), (i, i, (i + 1) % 3)]
    return ts


def novel_types(exp):
    if exp == 1:
        return [t for t in [(a, x, b) for a in range(3) for x in range(3) for b in range(3)] if sum(t) % 3 == 0]
    if exp == 2:
        return [t for t in [(a, x, b) for a in range(3) for x in range(3) for b in range(3)] if sum(t) % 3 == 1]
    ts = []
    for i in range(3):
        ts += [((i + 1) % 3, i, i), ((i + 2) % 3, i, i), (i, i, (i + 2) % 3)]
    return ts


def ungram_items():
    out = []
    for i in range(3):
        out.append(("AXA", i, i, (i + 1) % 3))
        out.append(("BXB", i, i, (i + 1) % 3))
        out.append(("AXA", (i + 1) % 3, i, i) if i % 2 == 0 else ("BXB", (i + 1) % 3, i, i))
    return out


def build(exp, lang):
    R = roles(lang)
    shown = shown_types(exp)
    assert len(set(shown)) == (18 if exp == 1 else 9)
    sents = []
    for k, (a, x, b) in enumerate(shown):
        core = [R["A"][a], R["X"][x], R["B"][b]]
        q, r = R["Q"][k % 2], R["R"][(k // 2) % 2]
        sents += [core, [q] + core, core + [r], [q] + core + [r]]
    # familiar: 9 shown types (Exp 1: shown with (a+x+b) mod 3 == 1; Exp 2-4: all 9 shown)
    fam = [t for t in shown if sum(t) % 3 == 1] if exp == 1 else shown
    assert len(fam) == 9
    items = [("familiar", [R["A"][a], R["X"][x], R["B"][b]]) for a, x, b in fam]
    items += [("novel", [R["A"][a], R["X"][x], R["B"][b]]) for a, x, b in novel_types(exp)]
    for kind, p, x, q in ungram_items():
        if kind == "AXA":
            items.append(("ungram", [R["A"][p], R["X"][x], R["A"][q]]))
        else:
            items.append(("ungram", [R["B"][p], R["X"][x], R["B"][q]]))
    assert len(items) == 27
    shown_set = {tuple(s) for s in sents}
    for k, t in items[9:18]:
        assert tuple(t) not in shown_set
    return sents, items


def tp_scores(stream, items):
    c1, c2 = Counter(), Counter()
    for s in stream:
        q = ["#"] + s + ["#"]
        for a, b in zip(q, q[1:]):
            c1[a] += 1
            c2[(a, b)] += 1
    return [sum(c2[(a, b)] / c1[a] if c1[a] else 0.0 for a, b in zip(t, t[1:])) / (len(t) - 1) for _, t in items]


def run_one(exp, arm, i, outdir):
    t0 = time.time()
    seed = BASE[exp] + i
    lang = 1 if i % 2 == 0 else 2
    if exp == 1:                       # 8 in language 1, 9 in language 2 (human split)
        lang = 1 if i < 8 else 2
    sents, items = build(exp, lang)
    rng = random.Random(f"rna13-{seed}")
    stream = []
    for _ in range(PASSES[exp]):
        p = list(sents)
        rng.shuffle(p)
        stream += p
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
        sp.append(sum(L.S(x) for x in spans) / len(spans))
        L._quiet = True
        try:
            r = L.parse(list(t))
            bits = sum(L._deriv_bits(r["comps"][k]) for k in r["chosen"])
        finally:
            L._quiet = False
        lz.append(r["logZ"] / n)
        rg.append(-bits / n)
    res = {"exp": exp, "arm": arm, "participant": i, "seed": seed, "lang": lang, "n_sentences": len(sents),
           "n_exposures": len(stream), "cfg": CFG, "types": [k for k, _ in items], "items": [" ".join(t) for _, t in items],
           "scores": {"logZ": lz, "span_w": sp, "regen": rg, "tp": tp_scores(stream, items)},
           "n_records": len(L.records), "learn_s": learn_s, "time_s": time.time() - t0}
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, f"e{exp}_{arm}_p{i}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f)
    m = {k: sum(v for t, v in zip(res["types"], lz) if t == k) / 9 for k in ("familiar", "novel", "ungram")}
    print(json.dumps({"exp": exp, "arm": arm, "p": i, "logZ_means": {k: round(v, 3) for k, v in m.items()},
                      "n_records": res["n_records"], "time_s": round(res["time_s"], 1)}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=int, required=True, choices=[1, 2, 3, 4])
    ap.add_argument("--arm", default="full", choices=["full", "conceptsoff"])
    ap.add_argument("--n", type=int, default=0, help="participants (default = human N)")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    for i in range(a.n or N_HUMAN[a.exp]):
        run_one(a.exp, a.arm, i, a.out)

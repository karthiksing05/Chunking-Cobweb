"""TRELLIS simulation of Thompson & Newport (2007), Language Learning and Development 3:1-42, Exps 1-4, N = human N.

Binding design and criteria: docs/TN07_PROTOCOL.md (written before any run other than a 2-participant pipeline smoke).
Learner = psych_segment.Trellis3Seg with the psych_segment CFG, default read (same as psych_rna13b / psych_s01).

Usage: psych_tn07.py --cond opt|optc|rep|repc|mov|movc|cls|clsc|comb|combc|c5|c5c --arm full|conceptsoff
                     [--n N] [--start S] [--out DIR] [--check] [--smoke]
One JSON per simulated participant: DIR/{cond}_{arm}_p{i}.json. --check prints the design (no learner is built).
"""
import argparse
import itertools
import json
import os
import random
import sys
import time
from collections import Counter

sys.path.insert(0, "src")
sys.path.insert(0, os.path.join("experiments", "v3"))

OUT = os.path.join("experiments", "v3", "results", "psych_tn07")

# ------------------------------------------------------------------------------------------------ materials (paper)
# Table 1 (p. 9): word-to-class assignment of the baseline language (3 words per class). Table 3 (p. 19): class size variation.
T1 = {"A": "KOF DAZ MER", "B": "HOX NEB LEV", "C": "JES REL TID", "D": "SOT ZOR LUM", "E": "FAL TAF RUD", "F": "KER NAV SIB"}
T3 = {"A": "KOF DAZ MER HOX", "B": "NEB LEV", "C": "JES REL TID SOT", "D": "ZOR LUM", "E": "FAL TAF RUD KER", "F": "NAV SIB"}
T1 = {k: v.split() for k, v in T1.items()}
T3 = {k: v.split() for k, v in T3.items()}
COMMON = {k: [w for w in T1[k] if w in T3[k]] for k in "ABCDEF"}      # the 15 words with identical class in all languages (p. 20, fn 9)
assert sum(len(v) for v in COMMON.values()) == 15

# condition -> (experiment, class table, participants, language kind). N: Exp 1 32 = 16 + 16 (t(30), p. 14); Exp 2 98 over six cells
# (F(.,92), p. 21: group sizes not printed; 16,16,16,16,17,17); Exp 3 24 = 12 + 12 (t(22), p. 29); Exp 4 20 = 10 + 10 (t(18), p. 31).
COND = {
    "opt": (1, T1, 16), "optc": (1, T1, 16),
    "rep": (2, T1, 16), "repc": (2, T1, 16), "mov": (2, T1, 16), "movc": (2, T1, 16), "cls": (2, T3, 17), "clsc": (2, T1, 17),
    "comb": (3, T3, 12), "combc": (3, T3, 12), "c5": (4, T3, 10), "c5c": (4, T3, 10),
}
ORDER = list(COND)
PASSES_PER_DAY = 4          # presentation set looped 4 times per day, 20 min (p. 12)
DAYS = 5                    # tests after Day 1 (4 passes) and Day 5 (20 passes)
DESIGN_SEED = {1: 1101, 2: 1202, 3: 1303, 4: 1303, "test": 1999}

# Table 2 (p. 10): class-level TP A->B, B->C, C->D, D->E, E->F
TABLE2 = {"opt": [1, .8, 1, .8, 1], "optc": [.9] * 5, "rep": [1, .86, 1, .86, 1], "repc": [.92, .94, .92, .94, .93],
          "mov": [1, .6, 1, .6, 1], "movc": [.78] * 5, "cls": [1] * 5, "clsc": [1] * 5,
          "comb": [1, .56, 1, .52, 1], "combc": [.80, .83, .74, .77, .74], "c5": [1, .33, 1, .22, 1], "c5c": [.67, .71, .58, .59, .47]}


# ------------------------------------------------------------------------------------------------ sentence generation
def gen(struct, classes, rng):
    """Words for a class string like 'ABCDEFAB'; no word repeats within a sentence (p. 17, 26). None if impossible."""
    used, out = set(), []
    for c in struct:
        pool = [w for w in classes[c] if w not in used]
        if not pool:
            return None
        w = rng.choice(pool)
        used.add(w)
        out.append(w)
    return out


def distinct(struct, n, classes, rng, exclude=()):
    """n distinct sentences of the given class structure."""
    seen, out = {tuple(e) for e in exclude}, []
    for _ in range(100000):
        if len(out) == n:
            return out
        s = gen(struct, classes, rng)
        if s is not None and tuple(s) not in seen:
            seen.add(tuple(s))
            out.append(s)
    raise RuntimeError(f"cannot draw {n} distinct sentences of {struct}")


def class_tps(structs):
    """Class-level forward TP A->B ... E->F: (tokens of c1 immediately followed by c2) / (tokens of c1), over sentence structures."""
    n, nn = Counter(), Counter()
    for s in structs:
        n.update(s)
        nn.update(zip(s, s[1:]))
    return [nn[(a, b)] / n[a] if n[a] else 0.0 for a, b in zip("ABCDE", "BCDEF")]


def struct_of(sent, classes):
    w2c = {w: c for c, ws in classes.items() for w in ws}
    return "".join(w2c[w] for w in sent)


P = {1: "AB", 2: "CD", 3: "EF"}
CANON = "ABCDEF"


def comb_candidates():
    """Phrase sequences of 2-4 phrases, each phrase at most twice (p. 26), except the canonical one."""
    out = []
    for n in (2, 3, 4):
        for seq in itertools.product((1, 2, 3), repeat=n):
            if max(Counter(seq).values()) <= 2 and seq != (1, 2, 3):
                out.append("".join(P[k] for k in seq))
    return out


def combc_candidates():
    """Control: 2-4 word pairs from {AB,BC,CD,DE,EF,AF}, each pair type at most twice; not a canonical string; every class has enough
    words for a no-repeat sentence in the Table 3 assignment."""
    pairs = ["AB", "BC", "CD", "DE", "EF", "AF"]
    out = []
    for n in (2, 3, 4):
        for seq in itertools.product(pairs, repeat=n):
            if max(Counter(seq).values()) > 2:
                continue
            s = "".join(seq)
            if s == CANON or any(s.count(c) > len(T3[c]) for c in "ABCDEF"):
                continue
            out.append(s)
    return sorted(set(out))


def match_structs(cands, targets3, targets4, rng, n=37, iters=40000):
    """Choose the n noncanonical class structures so that the class-level TPs of (37 canonical + n) and (2 canonical + n) match the
    printed Table 2 rows (targets3, targets4). Hill climbing on the summed absolute error; materials only, no model involved."""
    def err(ss):
        e = 0.0
        for canon, tg in ((37, targets3), (2, targets4)):
            tp = class_tps([CANON] * canon + ss)
            e += sum(abs(a - b) for a, b in zip(tp, tg))
        return e
    cur = [rng.choice(cands) for _ in range(n)]
    ce = err(cur)
    for _ in range(iters):
        j = rng.randrange(n)
        old = cur[j]
        cur[j] = rng.choice(cands)
        e = err(cur)
        if e <= ce:
            ce = e
        else:
            cur[j] = old
    return cur, ce


def build_sets():
    """All presentation sets (lists of token lists, in the fixed presentation order of the human recording) per condition."""
    sets = {}
    # ---- Exp 1 (p. 9-11)
    r = random.Random(DESIGN_SEED[1])
    canon = distinct(CANON, 48, T1, r)
    other = {t: distinct(t, 16, T1, r) for t in ("ABCD", "CDEF", "ABEF")}
    sets["opt"] = canon + other["ABCD"] + other["CDEF"] + other["ABEF"]
    new = {t: distinct(t, 8, T1, r) for t in ("ADEF", "ABCF", "BCDE")}
    sets["optc"] = canon + other["ABCD"][:8] + other["CDEF"][:8] + other["ABEF"][:8] + new["ADEF"] + new["ABCF"] + new["BCDE"]
    # ---- Exp 2 (p. 16-20)
    r = random.Random(DESIGN_SEED[2])
    canon = distinct(CANON, 34, T1, r)
    rep = {"AB": distinct("ABCDEFAB", 11, T1, r), "CD": distinct("ABCDEFCD", 11, T1, r), "EF": distinct("ABCDEFEF", 12, T1, r)}
    sets["rep"] = canon + rep["AB"] + rep["CD"] + rep["EF"]
    repn = {"BC": distinct("ABCDEFBC", 6, T1, r), "DE": distinct("ABCDEFDE", 6, T1, r), "AF": distinct("ABCDEFAF", 5, T1, r)}
    sets["repc"] = canon + rep["AB"][:6] + rep["CD"][:6] + rep["EF"][:5] + repn["BC"] + repn["DE"] + repn["AF"]
    canon40 = distinct(CANON, 40, T1, r)
    mtypes = ["ABEFCD", "CDABEF", "CDEFAB", "EFABCD", "EFCDAB"]
    mov = {t: distinct(t, 8, T1, r) for t in mtypes}
    sets["mov"] = canon40 + [s for t in mtypes for s in mov[t]]
    share = dict(zip(mtypes, (5, 5, 4, 4, 4)))
    ntypes = ["BCAFDE", "AFDEBC", "DEAFBC", "DEBCAF"]
    newm = {t: distinct(t, k, T1, r) for t, k in zip(ntypes, (5, 5, 4, 4))}
    sets["movc"] = canon40 + [s for t in mtypes for s in mov[t][:share[t]]] + [s for t in ntypes for s in newm[t]]
    sets["cls"] = distinct(CANON, 80, T3, r)
    sets["clsc"] = distinct(CANON, 80, T1, r)
    # ---- Exp 3 / 4 (p. 25-31)
    r = random.Random(DESIGN_SEED[3])
    canon37 = distinct(CANON, 37, T3, r)
    s_comb, e_comb = match_structs(comb_candidates(), TABLE2["comb"], TABLE2["c5"], r)
    s_ctrl, e_ctrl = match_structs(combc_candidates(), TABLE2["combc"], TABLE2["c5c"], r)
    nc = [gen(s, T3, r) for s in s_comb]
    ncc = [gen(s, T3, r) for s in s_ctrl]
    assert all(x is not None for x in nc + ncc)
    sets["comb"] = canon37 + nc
    sets["combc"] = canon37 + ncc
    sets["c5"] = canon37[:2] + nc
    sets["c5c"] = canon37[:2] + ncc
    for c in ORDER:                       # one fixed random order per condition, looped (p. 11)
        rr = random.Random(f"tn07-order-{c}")
        rr.shuffle(sets[c])
    return sets, {"comb_match_err": e_comb, "combc_match_err": e_ctrl}


# ------------------------------------------------------------------------------------------------ tests
def adjacent(sets):
    return Counter((a, b) for s in sets for a, b in zip(s, s[1:]))


def build_tests(sets):
    """Sentence Test (30 pairs, 15 common words, all conditions) and the two Phrase Test families (18 pairs each).
    Family 1 = all 18 words (Exps 1, 2 except class size); family 2 = 15 common words (class size, Exps 3, 4)."""
    r = random.Random(DESIGN_SEED["test"])
    union = {tuple(s) for ss in sets.values() for s in ss}
    # Sentence Test (p. 12): 6 removed classes x 5 replacement classes; correct = novel canonical sentence
    sent = []
    for rm in range(6):
        for rp in range(6):
            if rp == rm:
                continue
            while True:
                good = [r.choice(COMMON[c]) for c in CANON]
                if tuple(good) not in union:
                    break
            bad = list(good)
            bad[rm] = r.choice([w for w in COMMON[CANON[rp]] if w != good[rp]])
            sent.append((good, bad, f"{CANON[rm]}->{CANON[rp]}"))
    r.shuffle(sent)
    # Phrase Test (p. 12): phrasal pair vs boundary-spanning pair; 6 per phrase type
    fam = {1: ([c for c in ("opt", "optc", "rep", "repc", "mov", "movc", "clsc")], T1),
           2: ([c for c in ("cls", "clsc", "comb", "combc", "c5", "c5c")], COMMON)}
    out = {}
    for f, (conds, words) in fam.items():
        adj = [adjacent(sets[c]) for c in conds]
        ok = lambda a, b: all(ad[(a, b)] > 0 for ad in adj)
        plan = [("AB", "BC", 6), ("CD", "BC", 3), ("CD", "DE", 3), ("EF", "DE", 6)]
        items = []
        used_g, used_w = set(), set()
        for ph, sp, k in plan:
            cands = []
            if ph == "AB":                     # (a,b) vs (b,c)
                cands = [((a, b), (b, c)) for a in words["A"] for b in words["B"] for c in words["C"] if ok(a, b) and ok(b, c)]
            elif ph == "CD" and sp == "BC":    # (c,d) vs (b,c)
                cands = [((c, d), (b, c)) for b in words["B"] for c in words["C"] for d in words["D"] if ok(c, d) and ok(b, c)]
            elif ph == "CD":                   # (c,d) vs (d,e)
                cands = [((c, d), (d, e)) for c in words["C"] for d in words["D"] for e in words["E"] if ok(c, d) and ok(d, e)]
            else:                              # (e,f) vs (d,e)
                cands = [((e, ff), (d, e)) for d in words["D"] for e in words["E"] for ff in words["F"] if ok(e, ff) and ok(d, e)]
            r.shuffle(cands)
            fixed = []
            if f == 1 and ph == "EF":          # p. 35: Item 1 = SOT FAL (wrong) vs FAL SIB (right)
                fixed = [(("FAL", "SIB"), ("SOT", "FAL"))]
                cands = [c for c in cands if c not in fixed]
            assert len(cands) + len(fixed) >= k, (f, ph, sp, len(cands))
            pick = list(fixed)                 # prefer items whose phrasal pair and spanning pair are both new in this family
            for c in fixed:
                used_g.add(c[0]); used_w.add(c[1])
            for c in cands:
                if len(pick) == k:
                    break
                if c[0] not in used_g and c[1] not in used_w:
                    pick.append(c); used_g.add(c[0]); used_w.add(c[1])
            for c in cands:
                if len(pick) == k:
                    break
                if c not in pick:
                    pick.append(c)
            for c in pick:
                items.append((list(c[0]), list(c[1]), f"{ph}/{sp}"))
        r.shuffle(items)
        out[f] = items
    return sent, out


def tps(stream, items, w2c=None):
    """Word-bigram (w2c None) or oracle class-level forward TP, mean over the internal bigrams of each string; for pair items TP(w1->w2)."""
    c1, c2 = Counter(), Counter()
    for s in stream:
        q = ["#"] + (list(s) if w2c is None else [w2c[w] for w in s]) + ["#"]
        for a, b in zip(q, q[1:]):
            c1[a] += 1
            c2[(a, b)] += 1
    out = []
    for t in items:
        t = list(t) if w2c is None else [w2c[w] for w in t]
        out.append(sum(c2[(a, b)] / c1[a] if c1[a] else 0.0 for a, b in zip(t, t[1:])) / (len(t) - 1))
    return out


def score(L, strings, cache):
    for t in strings:
        k = tuple(t)
        if k in cache:
            continue
        n = len(t)
        spans = [tuple(t[a:b]) for a in range(n) for b in range(a + 2, n + 1)]
        sw = sum(L.S(x) for x in spans) / len(spans)
        n0 = len(L.records)
        L._quiet = True
        try:
            r = L.parse(list(t))
        finally:
            L._quiet = False
        assert len(L.records) == n0, "scoring changed the learner state"
        cache[k] = (r["logZ"] / n, sw)


def run_tests(L, sent, phr):
    cache = {}
    score(L, [t for g, b, _ in sent for t in (g, b)] + [t for g, b, _ in phr for t in (g, b)], cache)
    return {"sent": [[cache[tuple(g)][0], cache[tuple(b)][0], cache[tuple(g)][1], cache[tuple(b)][1]] for g, b, _ in sent],
            "phrase": [[cache[tuple(g)][0], cache[tuple(b)][0], cache[tuple(g)][1], cache[tuple(b)][1]] for g, b, _ in phr]}


def run_one(cond, arm, i, outdir, smoke=False):
    from psych_segment import CFG, Trellis3Seg  # noqa: E402  (imports cobweb_cu: compute nodes only)
    t0 = time.time()
    exp, classes, _ = COND[cond]
    seed = 20000 + 100 * ORDER.index(cond) + i
    sets, _ = build_sets()
    sent, phr_fams = build_tests(sets)
    phr = phr_fams[1 if cond in ("opt", "optc", "rep", "repc", "mov", "movc") else 2]
    ps = sets[cond]
    kw = {"concepts_off": True, "concepts_off_parse": True} if arm == "conceptsoff" else {}
    L = Trellis3Seg(seed=seed, **CFG, **kw)
    res_days = {}
    nexp = 0
    n_days = 1 if smoke else DAYS
    for day in range(1, n_days + 1):
        for _ in range(PASSES_PER_DAY):
            for s in ps:
                L.learn_buf(list(s))
                nexp += 1
        if day in (1, DAYS) or smoke:
            res_days[str(day)] = run_tests(L, sent, phr)
    stream = ps * (PASSES_PER_DAY * n_days)
    w2c = {w: c for c, ws in classes.items() for w in ws}
    sentf = [(g, b) for g, b, _ in sent]
    tp = {"sent": [[a, b] for a, b in zip(tps(stream, [g for g, _ in sentf]), tps(stream, [b for _, b in sentf]))],
          "phrase": [[a, b] for a, b in zip(tps(stream, [g for g, b, _ in phr]), tps(stream, [b for g, b, _ in phr]))]}
    tpc = {"sent": [[a, b] for a, b in zip(tps(stream, [g for g, _ in sentf], w2c), tps(stream, [b for _, b in sentf], w2c))],
           "phrase": [[a, b] for a, b in zip(tps(stream, [g for g, b, _ in phr], w2c), tps(stream, [b for g, b, _ in phr], w2c))]}
    res = {"cond": cond, "arm": arm, "participant": i, "seed": seed, "exp": exp, "n_sentences": len(ps), "n_exposures": nexp,
           "cfg": CFG, "days": res_days, "tp": tp, "tpc": tpc,
           "sent_items": [[" ".join(g), " ".join(b), k] for g, b, k in sent],
           "phrase_items": [[" ".join(g), " ".join(b), k] for g, b, k in phr],
           "n_records": len(L.records), "time_s": time.time() - t0}
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, f"{cond}_{arm}_p{i}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f)
    acc = {}
    for d, v in res_days.items():
        acc[d] = {k: round(sum(1.0 if a > b else 0.5 if a == b else 0.0 for a, b, _, _ in v[k]) / len(v[k]), 3) for k in ("sent", "phrase")}
    print(json.dumps({"cond": cond, "arm": arm, "p": i, "n_exp": nexp, "acc_logZ": acc, "n_records": res["n_records"],
                      "time_s": round(res["time_s"], 1)}), flush=True)


def check():
    sets, info = build_sets()
    sent, fams = build_tests(sets)
    print("matching error (sum |TP - Table 2| over Exp 3 + Exp 4 rows)", info)
    for c in ORDER:
        exp, classes, n = COND[c]
        ss = sets[c]
        structs = [struct_of(s, classes) for s in ss]
        tp = class_tps(structs)
        toks = sum(len(s) for s in ss)
        assert all(len(set(s)) == len(s) for s in ss), c
        print(f"{c:6s} exp{exp} N={n:2d} sentences={len(ss)} tokens/pass={toks} types={len(set(structs))} distinct_sent={len({tuple(s) for s in ss})} "
              f"classTP={[round(x, 2) for x in tp]} Table2={TABLE2[c]}")
    for a, b in (("comb", "c5"), ("combc", "c5c")):
        tp = class_tps([struct_of(s, T3) for s in sets[b]])
        print(f"{b} classTP={[round(x, 2) for x in tp]} Table2={TABLE2[b]}")
    c = Counter(); n = Counter()
    for s in sets["cls"]:
        n.update(s); c.update(zip(s, s[1:]))
    print("cls word TP DAZ>NEB", round(c[("DAZ", "NEB")] / n["DAZ"], 2), "NEB>REL", round(c[("NEB", "REL")] / n["NEB"], 2), "(Table 4: .50, .25)")
    c = Counter(); n = Counter()
    for s in sets["clsc"]:
        n.update(s); c.update(zip(s, s[1:]))
    print("clsc word TP DAZ>NEB", round(c[("DAZ", "NEB")] / n["DAZ"], 2), "NEB>REL", round(c[("NEB", "REL")] / n["NEB"], 2), "(Table 4: .33, .33)")
    for f in (1, 2):
        print(f"Phrase Test family {f}:")
        for g, b, k in fams[f]:
            print("   ", k, " ".join(g), "vs", " ".join(b))
    print("Sentence Test: 30 items, first 3:", [(" ".join(g), " ".join(b), k) for g, b, k in sent[:3]])
    # attested counts of test pairs per condition
    for f, conds in ((1, ["opt", "optc", "rep", "repc", "mov", "movc", "clsc"]), (2, ["cls", "clsc", "comb", "combc", "c5", "c5c"])):
        for c in conds:
            adj = adjacent(sets[c])
            g = [adj[tuple(x[0])] for x in fams[f]]
            b = [adj[tuple(x[1])] for x in fams[f]]
            print(f"fam{f} {c:6s} mean count right pair {sum(g) / 18:.1f}  wrong pair {sum(b) / 18:.1f}  (per pass)")
    os.makedirs(OUT, exist_ok=True)
    json.dump({"sets": {c: [" ".join(s) for s in sets[c]] for c in ORDER}, "info": info,
               "phrase_tests": {str(f): [[" ".join(g), " ".join(b), k] for g, b, k in fams[f]] for f in fams},
               "sentence_test": [[" ".join(g), " ".join(b), k] for g, b, k in sent]},
              open(os.path.join(OUT, "design.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", choices=ORDER)
    ap.add_argument("--arm", default="full", choices=["full", "conceptsoff"])
    ap.add_argument("--n", type=int, default=0, help="number of participants (default: human N)")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=0, help="exclusive end index (default: human N)")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="Day 1 only, tests after every day; pipeline check")
    a = ap.parse_args()
    if a.check:
        check()
        sys.exit(0)
    end = a.end or (a.start + a.n if a.n else COND[a.cond][2])
    for i in range(a.start, end):
        run_one(a.cond, a.arm, i, a.out, a.smoke)

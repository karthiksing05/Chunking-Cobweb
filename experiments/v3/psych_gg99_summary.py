"""Summary of the GG99 simulation: docs/GG99_PROTOCOL.md criteria. Usage: psych_gg99_summary.py [DIR]  -> DIR/summary.txt"""
import glob
import json
import os
import sys
from scipy import stats

D = sys.argv[1] if len(sys.argv) > 1 else os.path.join("experiments", "v3", "results", "psych_gg99")
HUMAN = {1: dict(g=6.71, u=4.61, k=10, F="F(1,15)=9.09, p=.009", acq=66, r=.20),
         2: dict(g=8.00, u=5.99, k=12, F="F(1,15)=5.56, p=.032", acq=76, r=.10),
         3: dict(g=8.82, u=6.45, k=13, F="F(1,12)=13.51, p=.003", acq=77, r=.03)}


def mean(x):
    return sum(x) / len(x)


def load(exp, arm):
    return [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(D, f"e{exp}_{arm}_p*.json")))]


def cell(p, score):
    s = p["scores"][score]
    g = [v for v, t in zip(s, p["types"]) if t == "gram"]
    u = [v for v, t in zip(s, p["types"]) if t == "ungram"]
    return mean(g), mean(u)


def paired(d):
    if all(v == d[0] for v in d):
        return float("inf") if d[0] > 0 else float("-inf") if d[0] < 0 else 0.0, (0.0 if d[0] > 0 else 1.0)
    t, p2 = stats.ttest_1samp(d, 0.0)
    return t, (p2 / 2 if t > 0 else 1 - p2 / 2)


def analyse(exp, arm, score):
    P = load(exp, arm)
    if not P:
        return None
    c = [cell(p, score) for p in P]
    d = [g - u for g, u in c]
    t, pv = paired(d)
    sd = stats.tstd(d) if len(d) > 1 else float("nan")
    r = {"N": len(P), "G": mean([g for g, _ in c]), "U": mean([u for _, u in c]), "d": d, "diff": mean(d), "t": t, "p": pv,
         "dz": mean(d) / sd if sd and sd == sd and sd > 0 else float("nan"), "k": sum(1 for x in d if x > 0), "ties": sum(1 for x in d if x == 0),
         "T": [p["T"] for p in P], "grp": [p.get("train_grammar", "") for p in P]}
    r["rT"] = stats.pearsonr(r["T"], d)[0] if len(set(d)) > 1 else float("nan")
    return r


def passes(r):
    return r["p"] < .05 and r["k"] >= 9


def fmt(r):
    return (f"G {r['G']:.4f}  U {r['U']:.4f}  diff {r['diff']:+.4f}  d_z {r['dz']:.2f}  paired one-sided p {r['p']:.3g}  "
            f"k/{r['N']} prefer grammatical = {r['k']} (ties {r['ties']})  r(T, diff) {r['rT']:.2f}")


out = ["GG99 (Gomez & Gerken 1999) Exps 1-3, TRELLIS simulation, N=16 per experiment. Criteria: docs/GG99_PROTOCOL.md section 6. Primary score logZ/token (higher = more familiar). Exp 4 not built.",
       "Human: looking time (s) grammatical vs ungrammatical; k = infants longer to grammatical.", ""]
A = {}
for e in (1, 2, 3):
    h = HUMAN[e]
    out.append(f"##### Exp {e}: human {h['g']:.2f} s vs {h['u']:.2f} s, {h['F']}, {h['k']}/16, acquisition {h['acq']} s, r(acq, diff) = {h['r']} #####")
    for score in ("logZ", "span_w", "regen", "tp"):
        for arm in (("full", "conceptsoff") if score != "tp" else ("full",)):
            r = analyse(e, arm, score)
            if r is None:
                out.append(f"  {score}/{arm}: no results")
                continue
            A[(e, score, arm)] = r
            lab = "word-bigram TP baseline (paper's own statistic)" if score == "tp" else f"{score} ({'PRIMARY' if score == 'logZ' else 'secondary'}), arm {arm}"
            out.append(f"  {lab}: {fmt(r)}")
    if e == 3:
        r = A.get((3, "logZ", "full"))
        if r:
            for g in ("G1", "G2"):
                dd = [x for x, gg in zip(r["d"], r["grp"]) if gg == g]
                out.append(f"  Exp 3 logZ full, {g}-trained infants (n={len(dd)}): mean diff {mean(dd):+.4f}, k = {sum(1 for x in dd if x > 0)}/{len(dd)}")
    out.append("")
out.append("##### PRE-REGISTERED CRITERIA #####")
for e in (1, 2, 3):
    r = A.get((e, "logZ", "full"))
    if not r:
        continue
    ok = passes(r)
    extra = ""
    if e == 3:
        halves = []
        for g in ("G1", "G2"):
            dd = [x for x, gg in zip(r["d"], r["grp"]) if gg == g]
            halves.append(mean(dd))
        okh = all(h > 0 for h in halves)
        ok = ok and okh
        extra = f"; both grammar halves positive ({halves[0]:+.4f}, {halves[1]:+.4f}) {'ok' if okh else 'NO'}"
    out.append(f"  GG{e} {'PASS' if ok else 'FAIL'}: paired p {r['p']:.3g} ({'ok' if r['p'] < .05 else 'no'}), k={r['k']}/16 ({'ok' if r['k'] >= 9 else 'no'}){extra}; model diff {r['diff']:+.4f}, human 10/12/13 of 16 = {HUMAN[e]['k']}/16")
out.append("")
out.append("Removal control C1 (span_w, both arms): concepts needed iff full passes and conceptsoff does not; chunks suffice iff both pass")
for e in (1, 2, 3):
    f, c = A.get((e, "span_w", "full")), A.get((e, "span_w", "conceptsoff"))
    if f and c:
        cls = "concepts needed" if passes(f) and not passes(c) else "chunks suffice" if passes(f) and passes(c) else "neither/other (full span_w fails)"
        out.append(f"  Exp {e}: {cls}; span_w full p {f['p']:.3g} k {f['k']}; conceptsoff p {c['p']:.3g} k {c['k']}")
    lz = A.get((e, "logZ", "conceptsoff"))
    if lz:
        out.append(f"    (conceptsoff logZ for reference: diff {lz['diff']:+.4f}, p {lz['p']:.3g}, k {lz['k']}, ties {lz['ties']})")
out.append("")
out.append("Chunk-free baseline TP, same rule as GG1-GG3 (if it passes, the criterion is not evidence for chunks/concepts beyond TP)")
for e in (1, 2, 3):
    r = A.get((e, "tp", "full"))
    if r:
        out.append(f"  Exp {e} TP {'passes' if passes(r) else 'fails'}: p {r['p']:.3g}, k {r['k']}/16, diff {r['diff']:+.4f}")
out.append("")
out.append("POST HOC (descriptive, not a criterion): the registered primary logZ score fails GG1 (endpoint swap: ungrammatical strings score higher in all 16 infants) and GG3 (positive only for G2-trained infants, negative for G1-trained: the score depends on which string set is scored, since Exp 3 compares different strings, not matched swaps). The stored-span readout span_w passes in all three experiments in both arms with identical outcome, so the grammatical-string preference it shows is carried by stored word-pair/triple chunks that exist with concepts off, and the TP baseline passes everywhere by construction (the paper's own TP gap .42 vs .24, .42 vs .01, .40 vs 0). span_w is 0 for any unstored sub-span, so it reads shared stored fragments, not generalization beyond them.")
out.append("Exp 4 (new vocabulary) not simulated: needs token-identity abstraction (docs/GG99_PROTOCOL.md section 2). Deviations: docs/GG99_PROTOCOL.md section 7.")
txt = "\n".join(out) + "\n"
open(os.path.join(D, "summary.txt"), "w", encoding="utf-8").write(txt)
print(txt)

"""PSYCH2 readout re-registration summary (docs/PSYCH2_READOUT.md): every registered criterion of RNA13b, GG99, S01, TN07 evaluated with
the paper-1 stored-chunk score span_w as PRIMARY, printed next to the originally registered logZ verdict.
Pure JSON aggregation (no learner import). Usage: psych2_readout_summary.py  -> results/psych2_readout/summary.txt
Criteria, thresholds, tests, zero-variance conventions and the bootstrap seed are copied from psych_{rna13b,gg99,s01,tn07}_summary.py; only the score changes."""
import glob
import json
import os
import random
import sys
from scipy import stats

# R37 path-parameterised copy of psych2_readout_summary.py (criteria, tests, thresholds, bootstrap seed UNCHANGED).
# usage: r240_r37_psych2_summary.py <config dir with gg99/ s01/ rna13b/ tn07/ subdirs>  -> <dir>/psych2_summary.txt, psych2_detail.json
# Only differences: (1) data root; (2) removal-arm (conceptsoff) files are not rerun in R37: they are read from the published dirs
# results/psych_* (used only by uncounted descriptive/removal lines M1/M2/C1); (3) per-criterion detail strings are dumped to JSON.
R = os.path.join("experiments", "v3", "results")
PUB = R
R37 = sys.argv[1]
OUT = R37
DET = {}


def mean(x):
    return sum(x) / len(x)


def jload(d, pat):
    if "conceptsoff" in pat:
        return [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(PUB, d, pat)))]
    return [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(R37, d.replace("psych_", ""), pat)))]


def paired_gt(a, b):
    d = [x - y for x, y in zip(a, b)]
    if len(d) < 2:
        return mean(d), float("nan")
    if max(d) == min(d):
        return mean(d), (0.0 if d[0] > 0 else 1.0)
    t, p2 = stats.ttest_1samp(d, 0.0)
    return mean(d), (p2 / 2 if t > 0 else 1 - p2 / 2)


def welch_gt(a, b):
    if (max(a) == min(a)) and (max(b) == min(b)):
        d = mean(a) - mean(b)
        return d, (0.0 if d > 0 else 1.0)
    t, p2 = stats.ttest_ind(a, b, equal_var=False)
    return mean(a) - mean(b), (p2 / 2 if t > 0 else 1 - p2 / 2)


def pv(p):
    return f"{p:.3g}"


# ================================================================================================ RNA13b
RH = {1: (3.78, 3.69, 2.58), 2: (3.54, 3.47, 2.74), 3: (3.79, 3.48, 2.85), 4: (4.01, 3.458, 2.014)}
KINDS = ("familiar", "novel", "ungram")


def scale(v):
    lo, hi = min(v), max(v)
    return [1 + 4 * (x - lo) / (hi - lo) if hi > lo else 3.0 for x in v]


def rna_an(exp, arm, score):
    P = jload("psych_rna13b", f"e{exp}_{arm}_p*.json")
    if not P:
        return None
    c = []
    for p in P:
        sc = scale(p["scores"][score])
        c.append({k: mean([s for s, t in zip(sc, p["types"]) if t == k]) for k in KINDS})
    f, n, u = ([x[k] for x in c] for k in KINDS)
    r = {"N": len(P), "f": f, "n": n, "u": u, "gap": [a - b for a, b in zip(f, n)], "mean": [mean(f), mean(n), mean(u)]}
    r["R"] = (mean(f) - mean(n)) / (mean(f) - mean(u)) if mean(f) != mean(u) else float("nan")
    r["fn"], r["nu"], r["fu"] = paired_gt(f, n), paired_gt(n, u), paired_gt(f, u)
    return r


def rna_verdicts(score, arm):
    g = lambda e: rna_an(e, arm, score)
    V = {}
    for e in (1, 2):
        r = g(e)
        if not r:
            continue
        a = r["nu"][0] >= .5 and r["nu"][1] < .05
        b = r["fu"][0] >= .5 and r["fu"][1] < .05
        c = abs(r["R"]) < .25
        V[f"E{e}"] = (a and b and c, f"nov>ung {r['nu'][0]:.2f} p={pv(r['nu'][1])}; fam>ung {r['fu'][0]:.2f} p={pv(r['fu'][1])}; |R|={abs(r['R']):.2f}")
    r2, r3, r4 = g(2), g(3), g(4)
    if r3 and r2:
        p = welch_gt(r3["gap"], r2["gap"])[1]
        V["E3"] = (r3["fn"][1] < .05 and r3["nu"][1] < .05 and p < .05, f"fam>nov p={pv(r3['fn'][1])}; nov>ung p={pv(r3['nu'][1])}; gap E3 {mean(r3['gap']):.2f} vs E2 {mean(r2['gap']):.2f} p={pv(p)}")
    if r4 and r3:
        p = welch_gt(r4["gap"], r3["gap"])[1]
        V["E4"] = (r4["fn"][1] < .05 and r4["nu"][1] < .05 and p < .05, f"fam>nov p={pv(r4['fn'][1])}; nov>ung p={pv(r4['nu'][1])}; gap E4 {mean(r4['gap']):.2f} vs E3 {mean(r3['gap']):.2f} p={pv(p)}")
    return V


def rna_M(score):
    V = {}
    for e, m in ((1, "M1"), (2, "M2")):
        f, c = rna_an(e, "full", score), rna_an(e, "conceptsoff", score)
        if f and c:
            d, p = welch_gt(c["gap"], f["gap"])
            V[m] = (p < .05, f"gap conceptsoff {mean(c['gap']):.2f} vs full {mean(f['gap']):.2f} p={pv(p)}")
    return V


def study_rna():
    L = ["#" * 8 + " RNA13b: Reeder, Newport & Aslin 2013 Exps 1-4 (docs/RNA13_PROTOCOL.md section 5; scaled 1-5 per participant) " + "#" * 8]
    L.append("Model scaled means (familiar / novel / ungram) vs human 1-5 ratings:")
    for score in ("span_w", "logZ"):
        for arm in ("full", "conceptsoff"):
            for e in (1, 2, 3, 4):
                r = rna_an(e, arm, score)
                if r:
                    h = RH[e]
                    L.append(f"  {score:6s} {arm:11s} Exp{e} N={r['N']}: model {r['mean'][0]:.2f} / {r['mean'][1]:.2f} / {r['mean'][2]:.2f} (R {r['R']:.2f}) | human {h[0]:.2f} / {h[1]:.2f} / {h[2]:.2f} (R {(h[0]-h[1])/(h[0]-h[2]):.2f})")
    for e in (1, 2, 3, 4):
        r = rna_an(e, "full", "tp")
        if r:
            L.append(f"  tp     baseline    Exp{e}: {r['mean'][0]:.2f} / {r['mean'][1]:.2f} / {r['mean'][2]:.2f} (R {r['R']:.2f})")
    S, Z, T = rna_verdicts("span_w", "full"), rna_verdicts("logZ", "full"), rna_verdicts("tp", "full")
    C = rna_verdicts("span_w", "conceptsoff")
    MS, MZ = rna_M("span_w"), rna_M("logZ")
    rows = {}
    L.append("Criteria (full model), span_w PRIMARY vs logZ originally registered; TP baseline and conceptsoff-span_w descriptive:")
    for k in ("E1", "E2", "E3", "E4"):
        if k in S:
            L.append(f"  {k}: span_w {'PASS' if S[k][0] else 'FAIL'} [{S[k][1]}] | logZ {'PASS' if Z[k][0] else 'FAIL'} [{Z[k][1]}] | TP {'PASS' if T[k][0] else 'FAIL'} | conceptsoff span_w {'PASS' if C[k][0] else 'FAIL'}")
            rows[k] = (S[k][0], Z[k][0], T[k][0], C[k][0])
            DET[("RNA13b", k)] = (bool(S[k][0]), S[k][1], bool(Z[k][0]), Z[k][1])
    for k in ("M1", "M2"):
        if k in MS:
            L.append(f"  {k} (concepts needed, gap conceptsoff > gap full): span_w {'PASS' if MS[k][0] else 'FAIL'} [{MS[k][1]}] | logZ {'PASS' if MZ[k][0] else 'FAIL'} [{MZ[k][1]}]")
            rows[k] = (MS[k][0], MZ[k][0], None, None)
    return L, rows


# ================================================================================================ GG99
GH = {1: dict(g=6.71, u=4.61, k=10), 2: dict(g=8.00, u=5.99, k=12), 3: dict(g=8.82, u=6.45, k=13)}


def gg_an(e, arm, score):
    P = jload("psych_gg99", f"e{e}_{arm}_p*.json")
    if not P:
        return None
    d, grp = [], []
    G, U = [], []
    for p in P:
        s = p["scores"][score]
        g = mean([v for v, t in zip(s, p["types"]) if t == "gram"])
        u = mean([v for v, t in zip(s, p["types"]) if t == "ungram"])
        G.append(g), U.append(u), d.append(g - u), grp.append(p.get("train_grammar", ""))
    diff, pval = paired_gt(G, U)
    return {"N": len(P), "G": mean(G), "U": mean(U), "d": d, "diff": diff, "p": pval, "k": sum(x > 0 for x in d), "ties": sum(x == 0 for x in d), "grp": grp}


def gg_pass(r):
    return r["p"] < .05 and r["k"] >= 9


def gg_crit(score, arm="full"):
    V = {}
    for e in (1, 2, 3):
        r = gg_an(e, arm, score)
        if not r:
            continue
        ok, extra = gg_pass(r), ""
        if e == 3:
            hs = [mean([x for x, g in zip(r["d"], r["grp"]) if g == gg]) for gg in ("G1", "G2")]
            okh = all(h > 0 for h in hs)
            ok = ok and okh
            extra = f"; halves G1 {hs[0]:+.4g} G2 {hs[1]:+.4g} {'both positive' if okh else 'NOT both positive'}"
        V[f"GG{e}"] = (ok, f"diff {r['diff']:+.4g} p={pv(r['p'])} k={r['k']}/{r['N']} ties {r['ties']}{extra}")
    return V


def study_gg():
    L = ["#" * 8 + " GG99: Gomez & Gerken 1999 Exps 1-3 (docs/GG99_PROTOCOL.md section 6), N=16 infants " + "#" * 8]
    for e in (1, 2, 3):
        h = GH[e]
        L.append(f"  Exp{e} human: looking time grammatical {h['g']:.2f} s vs ungrammatical {h['u']:.2f} s, {h['k']}/16 longer to grammatical")
        for score in ("span_w", "logZ", "tp"):
            for arm in (("full", "conceptsoff") if score != "tp" else ("full",)):
                r = gg_an(e, arm, score)
                if r:
                    L.append(f"    {score:6s} {arm:11s}: G {r['G']:.4g} U {r['U']:.4g} diff {r['diff']:+.4g} p={pv(r['p'])} k={r['k']}/{r['N']} ties {r['ties']}")
    S, Z, T, C = gg_crit("span_w"), gg_crit("logZ"), gg_crit("tp"), gg_crit("span_w", "conceptsoff")
    rows = {}
    L.append("Criteria (full model), span_w PRIMARY vs logZ originally registered; TP and conceptsoff-span_w descriptive:")
    for k in ("GG1", "GG2", "GG3"):
        if k in S:
            L.append(f"  {k}: span_w {'PASS' if S[k][0] else 'FAIL'} [{S[k][1]}] | logZ {'PASS' if Z[k][0] else 'FAIL'} [{Z[k][1]}] | TP {'PASS' if T[k][0] else 'FAIL'} | conceptsoff span_w {'PASS' if C[k][0] else 'FAIL'}")
            rows[k] = (S[k][0], Z[k][0], T[k][0], C[k][0])
            DET[("GG99", k)] = (bool(S[k][0]), S[k][1], bool(Z[k][0]), Z[k][1])
    L.append("C1 removal classification (span_w both arms; unchanged by this re-registration since the protocol already used span_w):")
    for e in (1, 2, 3):
        f, c = gg_an(e, "full", "span_w"), gg_an(e, "conceptsoff", "span_w")
        if f and c:
            cls = "concepts needed" if gg_pass(f) and not gg_pass(c) else "chunks suffice" if gg_pass(f) and gg_pass(c) else "neither/other"
            L.append(f"  Exp{e}: {cls} (full p={pv(f['p'])} k={f['k']}; conceptsoff p={pv(c['p'])} k={c['k']})")
            rows.setdefault("C1", []).append(cls)
    return L, rows


# ================================================================================================ S01
SH = {"adult": {"rt1": 16.06, "rt2": 17.03, "frag": 14.35, "ctl": {"rt1": 13.1, "rt2": 12.0, "frag": 11.8}},
      "child": {"rt1": 14.0, "rt2": 14.7, "frag": 13.6, "ctl": {"rt1": 12.3, "rt2": 11.8, "frag": 12.0}}}


def s_choice(p, key):
    a, b = p[key]
    return 1.0 if a > b else 0.5 if a == b else 0.0


def s_parts(P, key):
    out = {"rt1": [], "rt2": [], "frag": [], "R2": {r: [] for r in range(1, 7)}, "F": {k: [] for k in "ABC"}}
    for part in P:
        acc = {"rt1": 0, "rt2": 0, "frag": 0}
        rr = {r: 0 for r in range(1, 7)}
        ff = {k: 0 for k in "ABC"}
        for p in part["pairs"]:
            c = s_choice(p, key)
            acc[p["test"]] += c
            if p["test"] == "rt2":
                rr[int(p["key"][4:])] += c
            elif p["test"] == "frag":
                ff[p["key"][0]] += c
        for t in acc:
            out[t].append(acc[t])
        for r in range(1, 7):
            out["R2"][r].append(rr[r])
        for k in "ABC":
            out["F"][k].append(ff[k])
    return out


def s_chance(x, c):
    if max(x) == min(x):
        return 0.0 if x[0] > c else 1.0
    t, p2 = stats.ttest_1samp(x, c)
    return p2 / 2 if t > 0 else 1 - p2 / 2


def s_group(x, y):
    if len(set(y)) == 1 and len(set(x)) == 1:
        return 0.0 if x[0] > y[0] else 1.0
    if len(set(y)) == 1:
        return s_chance(x, y[0])
    if len(set(x)) == 1:
        t, p2 = stats.ttest_1samp(y, x[0])
        return 0.0 if x[0] > mean(y) and p2 < 1e-12 else (p2 / 2 if t < 0 else 1 - p2 / 2)
    t, p2 = stats.ttest_ind(x, y, equal_var=False)
    return p2 / 2 if t > 0 else 1 - p2 / 2


def s_paired(a, b):
    d = [u - v for u, v in zip(a, b)]
    if max(d) == min(d):
        return 0.0 if d[0] > 0 else 1.0
    t, p2 = stats.ttest_1samp(d, 0.0)
    return p2 / 2 if t > 0 else 1 - p2 / 2


def s_load(group, arm):
    return jload("psych_s01", f"{group}_{arm}_p*.json")


def s_crit(key, arm="full", ctrl_key=None):
    """key: 'span_w' or 'logZ_tok' or 'tp'. Returns dict of S1-S4 (+S5, M1, M2 when applicable)."""
    ok = lambda p: p < .05
    V = {}
    A = s_load("adult", arm if key not in ("tp",) else "full")
    if not A:
        return V
    S = s_parts(A, key)
    Cp = s_load("adult", "control")
    C = s_parts(Cp, ctrl_key or key) if Cp and key != "tp" else None
    s1 = all(ok(s_chance(S[t], 12)) and (C is None or ok(s_group(S[t], C[t]))) for t in ("rt1", "rt2", "frag"))
    V["S1"] = (s1, "; ".join(f"{t} {mean(S[t]):.2f} p>ch {pv(s_chance(S[t], 12))}" + (f" p>ctl {pv(s_group(S[t], C[t]))}" if C else "") for t in ("rt1", "rt2", "frag")))
    ps = {r: s_chance(S["R2"][r], 2) for r in (1, 4, 5, 6)}
    V["S2"] = (all(ok(p) for p in ps.values()), "RT2 rules " + ", ".join(f"R{r} {mean(S['R2'][r]):.2f} p={pv(p)}" for r, p in ps.items()))
    pb, pc = s_chance(S["F"]["B"], 4), s_chance(S["F"]["C"], 4)
    a, b, c = (mean(S["F"][k]) for k in "ABC")
    V["S3"] = (ok(pb) and ok(pc) and a < b and a < c, f"A {a:.2f} B {b:.2f} (p={pv(pb)}) C {c:.2f} (p={pv(pc)})")
    rules = [(x + y) / 2 for x, y in zip(S["rt1"], S["rt2"])]
    p4 = s_paired(rules, S["frag"])
    V["S4"] = (ok(p4), f"mean(RT1,RT2) {mean(rules):.2f} vs Fragment {mean(S['frag']):.2f} paired p={pv(p4)}")
    if key != "tp" and arm == "full":
        Ch = s_load("child", "full")
        if Ch:
            Sc = s_parts(Ch, key)
            Cc = s_load("child", "control")
            Ccp = s_parts(Cc, ctrl_key or key) if Cc else None
            s5 = all(ok(s_chance(Sc[t], 12)) and (Ccp is None or ok(s_group(Sc[t], Ccp[t]))) for t in ("rt1", "rt2")) and ok(s_chance(Sc["frag"], 12))
            V["S5"] = (s5, "; ".join(f"{t} {mean(Sc[t]):.2f} p>ch {pv(s_chance(Sc[t], 12))}" for t in ("rt1", "rt2", "frag")))
        Co = s_load("adult", "conceptsoff")
        if Co:
            Sco = s_parts(Co, key)
            for m, t in (("M1", "rt2"), ("M2", "rt1")):
                p = s_group(S[t], Sco[t])
                V[m] = (ok(p), f"{t.upper()} full {mean(S[t]):.2f} vs conceptsoff {mean(Sco[t]):.2f} p={pv(p)}")
            V["Mdesc"] = (None, f"Fragment full {mean(S['frag']):.2f} vs conceptsoff {mean(Sco['frag']):.2f} p={pv(s_group(S['frag'], Sco['frag']))}")
    return V


def study_s01():
    L = ["#" * 8 + " S01: Saffran 2001 Exps 1-2 (docs/S01_PROTOCOL.md section 3; forced choice, tie = 0.5) " + "#" * 8]
    L.append("Mean score out of 24 (chance 12): model vs human (adult human verified sums; controls read from figure)")
    for score, ck in (("span_w", "span_w"), ("logZ_tok", "logZ_tok")):
        for arm in ("full", "conceptsoff", "control"):
            P = s_load("adult", arm)
            if P:
                S = s_parts(P, score)
                L.append(f"  adult {score:8s} {arm:11s} N={len(P)}: RT1 {mean(S['rt1']):.2f} RT2 {mean(S['rt2']):.2f} Frag {mean(S['frag']):.2f}")
    h = SH["adult"]
    L.append(f"  adult human: RT1 {h['rt1']} RT2 {h['rt2']} Frag {h['frag']} | human control {h['ctl']['rt1']}/{h['ctl']['rt2']}/{h['ctl']['frag']}")
    S = s_crit("span_w")
    Z = s_crit("logZ_tok")
    T = s_crit("tp")
    C = s_crit("span_w", "conceptsoff")
    rows = {}
    L.append("Criteria, span_w PRIMARY vs logZ originally registered; TP and conceptsoff-span_w descriptive (the span_w control arm is an untrained learner, which scores all ties):")
    for k in ("S1", "S2", "S3", "S4", "S5", "M1", "M2"):
        if k in S:
            tp_ = ("PASS" if T[k][0] else "FAIL") if k in T else "n/a"
            co_ = ("PASS" if C[k][0] else "FAIL") if k in C else "n/a"
            L.append(f"  {k}: span_w {'PASS' if S[k][0] else 'FAIL'} [{S[k][1]}] | logZ {'PASS' if Z[k][0] else 'FAIL'} [{Z[k][1]}] | TP {tp_} | conceptsoff span_w {co_}")
            rows[k] = (S[k][0], Z[k][0], T[k][0] if k in T else None, C[k][0] if k in C else None)
            DET[("S01", k)] = (bool(S[k][0]), S[k][1], bool(Z[k][0]), Z[k][1])
    if "Mdesc" in S:
        L.append(f"  M-desc (not a criterion): span_w {S['Mdesc'][1]}; logZ {Z['Mdesc'][1]}")
    return L, rows


# ================================================================================================ TN07
MIN = 0.04
PAIRS = [("opt", "optc"), ("rep", "repc"), ("mov", "movc"), ("cls", "clsc"), ("comb", "combc"), ("c5", "c5c")]
rng = random.Random(7)
SIDX = {"logZ": (0, 1), "span_w": (2, 3)}
_cache = {}


def t_load(cond, arm):
    k = (cond, arm)
    if k not in _cache:
        _cache[k] = jload("psych_tn07", f"{cond}_{arm}_p*.json")
    return _cache[k]


def acc_of(pairs):
    return sum(1.0 if a > b else 0.5 if a == b else 0.0 for a, b in pairs) / len(pairs)


def t_accs(cond, arm, score, test, day):
    P = t_load(cond, arm if score in SIDX else "full")
    out = []
    for p in P:
        if score in SIDX:
            i, j = SIDX[score]
            out.append(acc_of([(r[i], r[j]) for r in p["days"][str(day)][test]]))
        else:
            out.append(acc_of([tuple(r) for r in p[score][test]]))
    return out


def var0(x):
    return len(x) < 2 or max(x) == min(x)


def t_welch(a, b):
    if var0(a) and var0(b):
        d = mean(a) - mean(b)
        return d, (0.0 if d > 0 else 1.0)
    t, p2 = stats.ttest_ind(a, b, equal_var=False)
    return mean(a) - mean(b), (p2 / 2 if t > 0 else 1 - p2 / 2)


def t_paired(a, b):
    d = [x - y for x, y in zip(a, b)]
    if var0(d):
        return mean(d), (0.0 if d[0] > 0 else 1.0)
    t, p2 = stats.ttest_1samp(d, 0.0)
    return mean(d), (p2 / 2 if t > 0 else 1 - p2 / 2)


def t_above(a):
    if var0(a):
        return mean(a), (0.0 if mean(a) > .5 else 1.0)
    t, p2 = stats.ttest_1samp(a, .5)
    return mean(a), (p2 / 2 if t > 0 else 1 - p2 / 2)


def dd_boot(a1, b1, a2, b2, B=10000):
    obs = (mean(a1) - mean(b1)) - (mean(a2) - mean(b2))
    if all(var0(x) for x in (a1, b1, a2, b2)):
        return obs, (0.0 if obs > 0 else 1.0)
    c = 0
    for _ in range(B):
        r = lambda x: mean([rng.choice(x) for _ in x])
        if (r(a1) - r(b1)) - (r(a2) - r(b2)) <= 0:
            c += 1
    return obs, c / B


def t_eff(cond, ctrl, arm, score, test, day):
    a, b = t_accs(cond, arm, score, test, day), t_accs(ctrl, arm, score, test, day)
    if not a or not b:
        return None
    d, p = t_welch(a, b)
    return {"d": d, "p": p, "present": d >= MIN and p < .05, "a": a, "b": b}


def t_verdicts(arm, score):
    e = {(c, t, d): t_eff(c, k, arm, score, t, d) for c, k in PAIRS for t in ("sent", "phrase") for d in (1, 5)}
    g = lambda c, t, d: e[(c, t, d)]
    f = lambda x: f"{x['d'] * 100:+.1f}pts p={pv(x['p'])}"
    V = {}
    V["E1-P"] = (g("opt", "phrase", 1)["present"] and g("opt", "phrase", 5)["present"], f"D1 {f(g('opt', 'phrase', 1))}; D5 {f(g('opt', 'phrase', 5))}")
    V["E1-S"] = (g("opt", "sent", 5)["present"], f"D5 {f(g('opt', 'sent', 5))}")
    d, p = t_paired(t_accs("opt", arm, score, "phrase", 5), t_accs("opt", arm, score, "phrase", 1))
    V["E1-D"] = (p < .05, f"opt Phrase D5-D1 {d * 100:+.1f}pts p={pv(p)}")
    for c, n in (("rep", "E2-P-rep"), ("mov", "E2-P-mov")):
        V[n] = (g(c, "phrase", 1)["present"] and g(c, "phrase", 5)["present"], f"D1 {f(g(c, 'phrase', 1))}; D5 {f(g(c, 'phrase', 5))}")
    ref = (g("rep", "phrase", 5)["d"] + g("mov", "phrase", 5)["d"]) / 2
    s5 = g("cls", "phrase", 5)["d"]
    V["E2-P-size"] = ((not g("cls", "phrase", 1)["present"]) and (not g("cls", "phrase", 5)["present"]) and s5 < .5 * ref,
                      f"D1 {f(g('cls', 'phrase', 1))}; D5 {f(g('cls', 'phrase', 5))} vs half(rep,mov) {.5 * ref * 100:.1f}pts")
    pooled = [t_accs(c, arm, score, "sent", 5) for c in ("rep", "mov", "cls", "repc", "movc", "clsc")]
    d, p = t_welch(pooled[0] + pooled[1] + pooled[2], pooled[3] + pooled[4] + pooled[5])
    V["E2-S"] = (d > 0 and p < .05, f"pooled D5 sentence {d * 100:+.1f}pts p={pv(p)}")
    okd, tx = True, []
    for c in ("cls", "clsc"):
        d, p = t_paired(t_accs(c, arm, score, "phrase", 5), t_accs(c, arm, score, "phrase", 1))
        okd = okd and p >= .05
        tx.append(f"{c} {d * 100:+.1f}pts p={pv(p)}")
    V["E2-D"] = (okd, "; ".join(tx))
    V["E3-P"] = (g("comb", "phrase", 1)["present"] and g("comb", "phrase", 5)["present"], f"D1 {f(g('comb', 'phrase', 1))}; D5 {f(g('comb', 'phrase', 5))}")
    V["E3-S"] = ((not g("comb", "sent", 1)["present"]) and (not g("comb", "sent", 5)["present"]), f"D1 {f(g('comb', 'sent', 1))}; D5 {f(g('comb', 'sent', 5))}")
    d, p = dd_boot(g("comb", "phrase", 1)["a"], g("comb", "phrase", 1)["b"], g("opt", "phrase", 1)["a"], g("opt", "phrase", 1)["b"])
    V["E3-X"] = (p < .05, f"D1 Phrase Exp3-Exp1 {d * 100:+.1f}pts boot p={pv(p)}")
    V["E4-P"] = (g("c5", "phrase", 1)["present"] and g("c5", "phrase", 5)["present"], f"D1 {f(g('c5', 'phrase', 1))}; D5 {f(g('c5', 'phrase', 5))}")
    V["E4-S"] = ((not g("c5", "sent", 1)["present"]) and g("c5", "sent", 5)["present"], f"D1 {f(g('c5', 'sent', 1))}; D5 {f(g('c5', 'sent', 5))}")
    ok, tx = True, []
    for d_ in (1, 5):
        m, p = t_above(g("c5", "phrase", d_)["b"])
        ok = ok and p >= .05
        tx.append(f"D{d_} ctrl {m * 100:.1f}% p={pv(p)}")
    V["E4-C"] = (ok, "; ".join(tx))
    d, p = dd_boot(g("c5", "sent", 5)["a"], g("c5", "sent", 5)["b"], g("comb", "sent", 5)["a"], g("comb", "sent", 5)["b"])
    V["E4-X"] = (p < .05, f"D5 Sentence Exp4-Exp3 {d * 100:+.1f}pts boot p={pv(p)}")
    return V


def study_tn():
    L = ["#" * 8 + " TN07: Thompson & Newport 2007 Exps 1-4 (docs/TN07_PROTOCOL.md section 5; effects = experimental minus control accuracy) " + "#" * 8]
    L.append("Model effect (exp - ctrl, points) by score; human effects from figures (+-1.5) in psych_tn07_summary.py:")
    for c, k in PAIRS:
        for test in ("phrase", "sent"):
            row = []
            for score in ("span_w", "logZ"):
                for day in (1, 5):
                    e_ = t_eff(c, k, "full", score, test, day)
                    row.append(f"{score} D{day} {e_['d'] * 100:+.1f}")
            L.append(f"  {c:5s} {test:6s}: " + "; ".join(row))
    S, Z = t_verdicts("full", "span_w"), t_verdicts("full", "logZ")
    T, TC = t_verdicts("full", "tp"), t_verdicts("full", "tpc")
    C = t_verdicts("conceptsoff", "span_w")
    rows = {}
    L.append("Criteria (full model), span_w PRIMARY vs logZ originally registered; word TP, oracle class TP and conceptsoff-span_w descriptive:")
    for k in S:
        L.append(f"  {k}: span_w {'PASS' if S[k][0] else 'FAIL'} [{S[k][1]}] | logZ {'PASS' if Z[k][0] else 'FAIL'} | wordTP {'PASS' if T[k][0] else 'FAIL'} | classTP {'PASS' if TC[k][0] else 'FAIL'} | conceptsoff span_w {'PASS' if C[k][0] else 'FAIL'}")
        rows[k] = (S[k][0], Z[k][0], T[k][0], C[k][0])
        DET[("TN07", k)] = (bool(S[k][0]), S[k][1], bool(Z[k][0]), Z[k][1])
    f_, c_ = t_eff("cls", "clsc", "full", "span_w", "phrase", 5), t_eff("cls", "clsc", "conceptsoff", "span_w", "phrase", 5)
    d, p = dd_boot(c_["a"], c_["b"], f_["a"], f_["b"])
    m1 = c_["present"] and p < .05
    L.append(f"  M1 (concepts needed for class-size signature, span_w both arms, registered amendment; unchanged by this re-registration): {'PASS' if m1 else 'FAIL'} [conceptsoff {c_['d'] * 100:+.1f}pts present={c_['present']}; full {f_['d'] * 100:+.1f}pts; diff {d * 100:+.1f} boot p={pv(p)}]")
    rows["M1"] = (m1, None, None, None)
    return L, rows


# ================================================================================================ overview
def fam(rows, names):
    ks = [k for k in names if k in rows]
    if not ks:
        return "n/a"
    return f"{sum(rows[k][0] for k in ks)}/{len(ks)} span_w vs {sum(bool(rows[k][1]) for k in ks)}/{len(ks)} logZ"


out = ["PSYCH2 readout re-registration (docs/PSYCH2_READOUT.md): span_w (paper-1 stored-chunk score) PRIMARY, logZ (originally registered primary) alongside.",
       "STEP 2 CHECK (read code, no re-run needed): psych_rna13b.py l.173-174, psych_gg99.py l.190-191, psych_s01.py l.142-143, psych_tn07.py l.281-282 all compute",
       "  spans = [tuple(t[a:b]) for a in range(n) for b in range(a+2, n+1)]; span_w = sum(L.S(x) for x in spans)/len(spans)  -- identical to psych_agl.py (sub-spans of length >= 2, mean, unseen = 0 via L.S).",
       "  The per-participant JSONs therefore already hold the registered paper-1 span_w for every arm; nothing was recomputed or re-run.",
       "The switch from logZ to span_w is post hoc (logZ outcomes were known). 'span_w' PASS/FAIL is the new primary; 'logZ' is the originally registered verdict. span_w is 0 for unstored sub-spans.", ""]
rna_L, rna_r = study_rna()
gg_L, gg_r = study_gg()
s_L, s_r = study_s01()
t_L, t_r = study_tn()
for Lx in (rna_L, gg_L, s_L, t_L):
    out += Lx + [""]

out.append("#" * 8 + " OVERVIEW: criterion families, number of criteria PASS (full model), span_w primary vs logZ " + "#" * 8)
out.append(f"{'study':8s} {'family':44s} {'result'}")
fams = [("RNA13b", "novel=familiar > ungram, E1-E2 (Exps 1-2)", rna_r, ["E1", "E2"]),
        ("RNA13b", "fam>nov gap grows with overlap/exposure, E3-E4", rna_r, ["E3", "E4"]),
        ("RNA13b", "concepts needed M1-M2", rna_r, ["M1", "M2"]),
        ("GG99", "grammatical > ungrammatical GG1-GG3", gg_r, ["GG1", "GG2", "GG3"]),
        ("S01", "rule/fragment above chance+control S1-S4", s_r, ["S1", "S2", "S3", "S4"]),
        ("S01", "children S5", s_r, ["S5"]),
        ("S01", "concepts needed M1-M2", s_r, ["M1", "M2"]),
        ("TN07", "Exp1 E1-P E1-S E1-D", t_r, ["E1-P", "E1-S", "E1-D"]),
        ("TN07", "Exp2 repeated/moved/size/sentence/day", t_r, ["E2-P-rep", "E2-P-mov", "E2-P-size", "E2-S", "E2-D"]),
        ("TN07", "Exps 3-4 E3-P E3-S E3-X E4-P E4-S E4-C E4-X", t_r, ["E3-P", "E3-S", "E3-X", "E4-P", "E4-S", "E4-C", "E4-X"]),
        ("TN07", "concepts needed M1 (unchanged, span_w)", t_r, ["M1"])]
for s, nm, rr, ks in fams:
    out.append(f"{s:8s} {nm:44s} {fam(rr, ks)}")
if "C1" in gg_r:
    out.append(f"GG99 C1 removal classification per Exp (span_w, unchanged): {gg_r['C1']}")
out.append("")
out.append("TP baseline passes (full-model criteria also met by a chunk/concept-free baseline; flagged as not evidence beyond TP):")
for nm, rr in (("RNA13b", rna_r), ("GG99", gg_r), ("S01", s_r), ("TN07", t_r)):
    out.append(f"  {nm}: " + (", ".join(k for k, v in rr.items() if k != "C1" and v[2]) or "none"))
out.append("conceptsoff-span_w passes (concepts-off arm, same score):")
for nm, rr in (("RNA13b", rna_r), ("GG99", gg_r), ("S01", s_r), ("TN07", t_r)):
    out.append(f"  {nm}: " + (", ".join(k for k, v in rr.items() if k != "C1" and v[3]) or "none"))
out.append("")
out.append("Paper 1 (read from existing summaries, NOT re-run; stored-chunk span_w was already the primary there):")
out.append("  P2 segmentation (results/psych_segment/SUMMARY.txt): Frank Exp 1/2 full Luce correlates with human condition means r=.93/.95 (Exp1) and .90/.94 (Exp2) (Pearson/Spearman); concepts-off .77/.90 and .63/-.03; TP .76/.95 and .75/.49; Frank Exp 3 negative for every arm incl. TP (-.96, -.99, -.94). SAN96: full words more familiar in 16/16 infants in both experiments. Project verdict: replicates.")
out.append("  P4 AGL (results/psych_agl/SUMMARY.txt, KS96 Exp 1, span_w primary): full grammaticality effect G-NG +1.4 (H -10.4, L +13.2) vs human +22.0; chunk-strength effect 32.6 vs human 14.4; r with human cell means .641 (TP .803); mechanism criterion 'exceeds' acs (-10.4) and conceptsoff (0.0), but P4c stage 1 failed and the project verdict is negative (docs/PLAN_PSYCH.md P4c).")
txt = "\n".join(out) + "\n"
open(os.path.join(OUT, "psych2_summary.txt"), "w", encoding="utf-8").write(txt)
json.dump({f"{a}/{b}": {"span_w": {"pass": v[0], "detail": v[1]}, "logZ": {"pass": v[2], "detail": v[3]}} for (a, b), v in DET.items()},
          open(os.path.join(OUT, "psych2_detail.json"), "w", encoding="utf-8"), indent=1)
print(txt)

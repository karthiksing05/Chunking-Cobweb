"""Summary of the S01 (Saffran 2001) simulation against docs/S01_PROTOCOL.md section 3. Usage: psych_s01_summary.py [DIR] -> DIR/summary.txt"""
import glob
import json
import os
import sys
from scipy import stats

D = sys.argv[1] if len(sys.argv) > 1 else os.path.join("experiments", "v3", "results", "psych_s01")
HUM_AD = {"rt1": 16.06, "rt2": 17.03, "frag": 14.35, "ctl": {"rt1": 13.1, "rt2": 12.0, "frag": 11.8}}     # exp: Tables 4/5 sums; control: Fig 1 (read from figure)
HUM_CH = {"rt1": 14.0, "rt2": 14.7, "frag": 13.6, "ctl": {"rt1": 12.3, "rt2": 11.8, "frag": 12.0}}        # Fig 2 (read from figure)
HUM_RULE = {1: (3.31, 2.52, 1.17, 3.48, 3.03, 2.55), 2: (3.10, 2.59, 1.72, 3.45, 3.03, 3.14)}            # Table 4
HUM_FRAG = (4.00, 5.21, 5.14)                                                                           # Table 5 (A, B, C)
HUM_FRAG_CH = (4.39, 4.69, 4.39)                                                                        # Table 9


def mean(x):
    return sum(x) / len(x)


def load(group, arm):
    return [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(D, f"{group}_{arm}_p*.json")))]


def choice(p, key):
    a, b = p[key]
    return 1.0 if a > b else 0.5 if a == b else 0.0


def part_scores(P, key):
    out = {"rt1": [], "rt2": [], "frag": [], "R1": {r: [] for r in range(1, 7)}, "R2": {r: [] for r in range(1, 7)}, "F": {k: [] for k in "ABC"}}
    for part in P:
        acc = {"rt1": 0, "rt2": 0, "frag": 0}
        rr = {1: {r: 0 for r in range(1, 7)}, 2: {r: 0 for r in range(1, 7)}}
        ff = {k: 0 for k in "ABC"}
        for p in part["pairs"]:
            c = choice(p, key)
            acc[p["test"]] += c
            if p["test"] in ("rt1", "rt2"):
                rr[int(p["test"][2])][int(p["key"][4:])] += c
            else:
                ff[p["key"][0]] += c
        for t in acc:
            out[t].append(acc[t])
        for t in (1, 2):
            for r in range(1, 7):
                out[f"R{t}"][r].append(rr[t][r])
        for k in "ABC":
            out["F"][k].append(ff[k])
    return out


def gt_chance(x, c):
    if len(x) < 2:
        return float("nan")
    if all(v == x[0] for v in x):
        return 0.0 if x[0] > c else 1.0
    t, p2 = stats.ttest_1samp(x, c)
    return p2 / 2 if t > 0 else 1 - p2 / 2


def gt_group(x, y):
    if len(set(y)) == 1 and len(set(x)) == 1:
        return 0.0 if x[0] > y[0] else 1.0
    if len(set(y)) == 1:
        return gt_chance(x, y[0])
    if len(set(x)) == 1:
        t, p2 = stats.ttest_1samp(y, x[0])
        return 0.0 if x[0] > mean(y) and p2 < 1e-12 else (p2 / 2 if t < 0 else 1 - p2 / 2)
    t, p2 = stats.ttest_ind(x, y, equal_var=False)
    return p2 / 2 if t > 0 else 1 - p2 / 2


def gt_paired(a, b):
    d = [u - v for u, v in zip(a, b)]
    if all(v == d[0] for v in d):
        return 0.0 if d[0] > 0 else 1.0
    t, p2 = stats.ttest_1samp(d, 0.0)
    return p2 / 2 if t > 0 else 1 - p2 / 2


def ok(p):
    return p < .05


def table(name, S, C, hum, humf, group):
    """S: part_scores of the arm; C: control part_scores or None"""
    L = [f"  [{name}] N={len(S['rt1'])}"]
    for t, lab in (("rt1", "Rule Test 1"), ("rt2", "Rule Test 2"), ("frag", "Fragment Test")):
        s = f"    {lab}: model {mean(S[t]):.2f}/24 (chance 12), human {hum[t]:.2f}; p>chance {gt_chance(S[t], 12):.3g}"
        if C:
            s += f"; control model {mean(C[t]):.2f} (human control {hum['ctl'][t]:.1f}); p>control {gt_group(S[t], C[t]):.3g}"
        L.append(s)
    for t in (1, 2):
        L.append(f"    Rule Test {t} rules (model / human, out of 4): " + "  ".join(
            f"R{r} {mean(S[f'R{t}'][r]):.2f}/{HUM_RULE[t][r-1]:.2f}" for r in range(1, 7)) if group == "adult" else
            f"    Rule Test {t} rules (model, out of 4): " + "  ".join(f"R{r} {mean(S[f'R{t}'][r]):.2f}" for r in range(1, 7)))
    hf = HUM_FRAG if group == "adult" else HUM_FRAG_CH
    L.append("    Fragment by phrase (model / human, out of 8): " + "  ".join(
        f"{k} {mean(S['F'][k]):.2f}/{hf[i]:.2f} (p>chance {gt_chance(S['F'][k], 4):.3g})" for i, k in enumerate("ABC")))
    return L


def verdict_adult(S, C, tag):
    L = []
    s1 = all(ok(gt_chance(S[t], 12)) and (C is None or ok(gt_group(S[t], C[t]))) for t in ("rt1", "rt2", "frag"))
    L.append(f"  [{tag}] S1 {'PASS' if s1 else 'FAIL'}: " + "; ".join(
        f"{t} {mean(S[t]):.2f} p>chance {gt_chance(S[t], 12):.3g}" + (f" p>ctl {gt_group(S[t], C[t]):.3g}" if C else "") for t in ("rt1", "rt2", "frag")))
    ps = {r: gt_chance(S["R2"][r], 2) for r in (1, 4, 5, 6)}
    L.append(f"  [{tag}] S2 {'PASS' if all(ok(p) for p in ps.values()) else 'FAIL'}: RT2 rules p>chance " + ", ".join(f"R{r} {mean(S['R2'][r]):.2f} p={p:.3g}" for r, p in ps.items()))
    pb, pc = gt_chance(S["F"]["B"], 4), gt_chance(S["F"]["C"], 4)
    a, b, c = (mean(S["F"][k]) for k in "ABC")
    L.append(f"  [{tag}] S3 {'PASS' if ok(pb) and ok(pc) and a < b and a < c else 'FAIL'}: B {b:.2f} p={pb:.3g}, C {c:.2f} p={pc:.3g}, A {a:.2f} < B and C: {a < b and a < c}")
    rules = [(x + y) / 2 for x, y in zip(S["rt1"], S["rt2"])]
    p4 = gt_paired(rules, S["frag"])
    L.append(f"  [{tag}] S4 {'PASS' if ok(p4) else 'FAIL'}: mean(RT1,RT2) {mean(rules):.2f} > Fragment {mean(S['frag']):.2f}, paired p={p4:.3g}")
    return L


out = ["S01: Saffran (2001) JML 44:493-515 Exps 1 (adults) and 2 (children), TRELLIS simulation. Criteria: docs/S01_PROTOCOL.md section 3. Primary score: parse logZ per token, forced choice (ties .5).",
       "Human numbers: rule means / fragment means VERIFIED (Tables 4,5,8,9); test-level means = sums of those tables (exp) or READ FROM FIGURE 1 / 2 (controls, children).", ""]
G = {}
for group, hum in (("adult", HUM_AD), ("child", HUM_CH)):
    arms = {a: load(group, a) for a in ("full", "conceptsoff", "control")}
    if not arms["full"]:
        out.append(f"{group}: no results")
        continue
    ctrl = part_scores(arms["control"], "logZ_tok") if arms["control"] else None
    for score, lab in (("logZ_tok", "PRIMARY logZ/token"), ("logZ", "secondary total logZ"), ("span_w", "secondary span_w"), ("tp", "word-bigram TP baseline"), ("tpb", "TP with boundaries (secondary baseline)")):
        out.append(f"=== {group}: score {lab} ===")
        cs = part_scores(arms["control"], score) if arms["control"] else None
        for arm in ("full", "conceptsoff"):
            if arms[arm] and not (score in ("tp", "tpb") and arm == "conceptsoff"):
                S = part_scores(arms[arm], score)
                G[(group, score, arm)] = S
                out += table(arm if score not in ("tp", "tpb") else "baseline (from full-arm exposure)", S, cs if score not in ("tp", "tpb") else None, hum, None, group)
        out.append("")
out.append("##### PRE-REGISTERED CRITERIA (primary score logZ/token) #####")
if ("adult", "logZ_tok", "full") in G:
    ctrl = part_scores(load("adult", "control"), "logZ_tok") if load("adult", "control") else None
    out += verdict_adult(G[("adult", "logZ_tok", "full")], ctrl, "full")
    f, c = G[("adult", "logZ_tok", "full")], G.get(("adult", "logZ_tok", "conceptsoff"))
    if c:
        for m, t in (("M1", "rt2"), ("M2", "rt1")):
            p = gt_group(f[t], c[t])
            out.append(f"  [{m}] {'PASS' if ok(p) else 'FAIL'}: {t.upper()} full {mean(f[t]):.2f} vs conceptsoff {mean(c[t]):.2f}, Welch p={p:.3g}")
        out.append(f"  [M-desc] Fragment full {mean(f['frag']):.2f} vs conceptsoff {mean(c['frag']):.2f}, p(full>cof)={gt_group(f['frag'], c['frag']):.3g}")
if ("child", "logZ_tok", "full") in G:
    S = G[("child", "logZ_tok", "full")]
    C = part_scores(load("child", "control"), "logZ_tok") if load("child", "control") else None
    s5 = all(ok(gt_chance(S[t], 12)) and (C is None or ok(gt_group(S[t], C[t]))) for t in ("rt1", "rt2")) and ok(gt_chance(S["frag"], 12))
    out.append(f"  [full] S5 (children) {'PASS' if s5 else 'FAIL'}: " + "; ".join(
        f"{t} {mean(S[t]):.2f} p>chance {gt_chance(S[t], 12):.3g}" + (f" p>ctl {gt_group(S[t], C[t]):.3g}" if C else "") for t in ("rt1", "rt2", "frag")))
    if ("adult", "logZ_tok", "full") in G:
        A = G[("adult", "logZ_tok", "full")]
        out.append("  [descriptive] child vs adult overall mean (model): " + f"{mean([mean(S[t]) for t in ('rt1', 'rt2', 'frag')]):.2f} vs {mean([mean(A[t]) for t in ('rt1', 'rt2', 'frag')]):.2f} (human adults > children, F(1,53)=10.52)")
out.append("")
out.append("Descriptive: the same S1-S4 criteria on the removal arm and on the TP baselines (a criterion the TP baseline meets is not evidence for chunks or concepts)")
for score, tag in (("logZ_tok", "conceptsoff"), ("tp", "word-bigram TP"), ("tpb", "TP with boundaries")):
    key = ("adult", score, "conceptsoff" if tag == "conceptsoff" else "full")
    if key in G:
        ctrl = part_scores(load("adult", "control"), score if score != "tpb" else "tpb") if score == "logZ_tok" and load("adult", "control") else None
        out += verdict_adult(G[key], ctrl, tag)
out.append("")
out.append("Notes: TP scores are identical across participants (deterministic given exposure counts), so p-values are 0/1 by convention. Generation not done (see protocol section 2). Language P vs N not run.")
txt = "\n".join(out) + "\n"
open(os.path.join(D, "summary.txt"), "w", encoding="utf-8").write(txt)
print(txt)

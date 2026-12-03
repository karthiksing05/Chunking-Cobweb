"""Evaluate docs/PSYCH_FIX_EVIDENCE.md section 5 on experiments/v3/results/psych_fix/ -> psych_fix/summary.txt.
Runs the existing summary scripts on the new directories (unchanged criteria) and checks the registered thresholds. Run via srun."""
import glob
import json
import math
import os
import re
import subprocess
import sys
from scipy import stats

R = os.path.join("experiments", "v3", "results")
F = os.path.join(R, "psych_fix")
PY = sys.executable
V3 = os.path.join("experiments", "v3")


def run(*a):
    return subprocess.run([PY, *a], capture_output=True, text=True, check=True).stdout


out = ["PSYCH_FIX_EVIDENCE step 1: back-off concept read (read=backoff), registered criteria docs/PSYCH_FIX_EVIDENCE.md section 5.", ""]
keep = {}

# ------------------------------------------------------------------ Reeder (RNA13b)
txt = run(os.path.join(V3, "psych_rna13b_summary.py"), os.path.join(F, "rna13b"))
old = open(os.path.join(R, "psych_rna13b", "summary.txt"), encoding="utf-8").read()
ver_new = {m.group(1): m.group(2) for m in re.finditer(r"\[full\] (E\d) (PASS|FAIL)", txt)}
ver_old = {m.group(1): m.group(2) for m in re.finditer(r"\[full\] (E\d) (PASS|FAIL)", old)}
out.append("== Reeder et al. 2013, corrected materials (psych_rna13b); model = logZ/token, min-max scaled ==")
out.append("current read: " + ", ".join(f"{k} {v}" for k, v in sorted(ver_old.items())))
out.append("back-off read: " + ", ".join(f"{k} {v}" for k, v in sorted(ver_new.items())))
for l in txt.splitlines():
    if re.search(r"\[full\] E\d|M1 Exp|M2 Exp", l):
        out.append("  " + l.strip())


def gaps(d):
    g = []
    for fn in sorted(glob.glob(os.path.join(d, "e4_full_p*.json"))):
        p = json.load(open(fn, encoding="utf-8"))
        v = p["scores"]["logZ"]
        lo, hi = min(v), max(v)
        sc = [1 + 4 * (x - lo) / (hi - lo) if hi > lo else 3.0 for x in v]
        m = {k: sum(s for s, t in zip(sc, p["types"]) if t == k) / p["types"].count(k) for k in ("familiar", "novel")}
        g.append(m["familiar"] - m["novel"])
    return g


gn, go = gaps(os.path.join(F, "rna13b")), gaps(os.path.join(R, "psych_rna13b"))
t, p2 = stats.ttest_ind(gn, go, equal_var=False)
p = p2 / 2 if t > 0 else 1 - p2 / 2
cur_fails = ver_old.get("E3") == "FAIL" or ver_old.get("E4") == "FAIL"
new_pass = ver_new.get("E3") == "PASS" and ver_new.get("E4") == "PASS"
rc = cur_fails and new_pass and p < .05
out.append(f"Exp 4 familiar-novel gap: new {sum(gn)/len(gn):.2f} (N={len(gn)}) vs current {sum(go)/len(go):.2f} (N={len(go)}), Welch one-sided p={p:.3g}")
out.append(f"REMOVAL-CONTROL CRITERION: current fails E3 or E4 = {cur_fails}; new passes E3 and E4 = {new_pass}; gap(new) > gap(current) p<.05 = {p < .05} -> {'MET' if rc else 'NOT MET'}")
e_all = all(ver_new.get(f"E{i}") == "PASS" for i in (1, 2, 3, 4))
out.append(f"E1-E4 all pass with the new read: {e_all}")
out.append("")

# ------------------------------------------------------------------ Frank / SAN96
S = os.path.join(F, "segment")
txt = run(os.path.join(V3, "psych_segment_summary.py"), S)
open(os.path.join(S, "SUMMARY.txt"), "w", encoding="utf-8").write(txt)
secs = re.split(r"\n(?==== )", txt)
r = {}
for s in secs:
    m = re.match(r"=== (Frank Exp (\d)|SAN96 infants Exp (\d))", s)
    if not m:
        continue
    if m.group(2):
        f = re.search(r"TRELLIS full Luce:\s+(-?[\d.]+)", s)
        c = re.search(r"TRELLIS c-off Luce:\s+(-?[\d.]+)", s)
        r[f"f{m.group(2)}"] = (float(f.group(1)), float(c.group(1)))
    else:
        k = re.search(r"words more familiar \(full arm\): (\d+) of (\d+)", s)
        r[f"i{m.group(3)}"] = (int(k.group(1)), int(k.group(2)))
out.append("== Frank et al. 2010 / Saffran, Aslin & Newport 1996 (psych_segment, back-off read); full tables: psych_fix/segment/SUMMARY.txt ==")
ok = {}
ok["F1"] = r["f1"][0] >= .78
ok["F2"] = r["f2"][0] >= .75
ok["F2d"] = (r["f2"][0] - r["f2"][1]) >= .15
out.append(f"Frank Exp 1 Pearson r (full Luce vs human means) {r['f1'][0]:.2f} (old .93; need >= .78): {'PASS' if ok['F1'] else 'FAIL'}")
out.append(f"Frank Exp 2 r {r['f2'][0]:.2f} (old .90; need >= .75): {'PASS' if ok['F2'] else 'FAIL'}")
out.append(f"Frank Exp 2 r(full) - r(conceptsoff) = {r['f2'][0]:.2f} - {r['f2'][1]:.2f} = {r['f2'][0]-r['f2'][1]:.2f} (old .27; need >= .15): {'PASS' if ok['F2d'] else 'FAIL'}")
out.append(f"Frank Exp 3 (reported, not a criterion): full r {r['f3'][0]:.2f}, conceptsoff r {r['f3'][1]:.2f} (old -.96 / -.99)")
for e in ("i1", "i2"):
    k, n = r[e]
    pv = sum(math.comb(n, j) for j in range(k, n + 1)) / 2 ** n
    ok[e] = k >= 12 and pv < .05
    out.append(f"Infants {e}: words more familiar in {k}/{n}, one-sided sign test p={pv:.4f} (need >= 12/16 and p<.05): {'PASS' if ok[e] else 'FAIL'}")
out.append("")

# ------------------------------------------------------------------ AGL
A = os.path.join(F, "agl")
for sub in ("acs", "tp"):
    for d, tgt in ((os.path.join(R, "psych_agl", sub), os.path.join(A, sub)),
                   *[(os.path.join(R, "psych_agl", e, sub), os.path.join(A, e, sub)) for e in ("mvdl2a", "mvdl2b")],
                   (os.path.join(R, "psych_agl", "mvdl2a", "limit"), os.path.join(A, "mvdl2a", "limit")),
                   (os.path.join(R, "psych_agl", "mvdl2b", "limit"), os.path.join(A, "mvdl2b", "limit"))):
        if os.path.isdir(d) and not os.path.exists(tgt):
            os.makedirs(os.path.dirname(tgt), exist_ok=True)
            os.symlink(os.path.abspath(d), tgt)       # learner-independent baselines reused (registration section 4)
ks = run(os.path.join(V3, "psych_agl.py"), "summary", "--exp", "ks96", "--out", A)
mv = run(os.path.join(V3, "psych_agl.py"), "summary", "--exp", "mvdl2b", "--out", A)
m = re.search(r"\[full\] score = span_w \(PRIMARY\).*?interaction \(CS effect NG - CS effect G\)\s+(-?[\d.]+).*?Pearson r with human cell means: (-?[\d.]+)", ks, re.S)
inter, rks = float(m.group(1)), float(m.group(2))
sec2a = mv.split("=== Experiment 2a ===")[1].split("=== Experiment 2b")[0]
m2 = re.search(r"\[full\] score = span_w \(PRIMARY\).*?Pearson r \(4 cells\) (-?[\d.]+)", sec2a, re.S)
r2a = float(m2.group(1))
ok["K1"], ok["K2"], ok["M"] = inter >= 12, rks >= .49, r2a >= .78
out.append("== Knowlton & Squire 1996 / Meulemans & Van der Linden 1997 (psych_agl, back-off read); full: psych_fix/agl/SUMMARY*.txt ==")
out.append(f"KS96 interaction {inter:.1f} (old 23.6; need >= 12): {'PASS' if ok['K1'] else 'FAIL'}")
out.append(f"KS96 Pearson r {rks:.2f} (old .64; need >= .49): {'PASS' if ok['K2'] else 'FAIL'}")
out.append(f"MVdL 2a Pearson r {r2a:.2f} (old .93; need >= .78): {'PASS' if ok['M'] else 'FAIL'}")
out.append("P4 / P4b verdicts by their own rules (old: KS96 full grammaticality effect 1.4 'exceeds' acs and conceptsoff; MVdL 'CRITERION DOES NOT HOLD'):")
for l in ks.splitlines():
    if re.match(r"\s+full .* -> ", l) or "Pre-registered mechanism" in l:
        out.append("  KS96: " + l.strip())
for l in mv.splitlines():
    if "CRITERION" in l or "grammaticality shift" in l:
        out.append("  MVdL: " + l.strip())
out.append("")

# ------------------------------------------------------------------ decision
allkeep = all(ok.values())
out.append("== DECISION (registered rule: adopt iff E1-E4 all pass AND every keep criterion holds; else a registered negative, keep the current configuration) ==")
out.append(f"E1-E4 all pass: {e_all}; keep criteria all hold: {allkeep} ({', '.join(k for k, v in ok.items() if not v) or 'none failed'}); removal-control criterion: {'MET' if rc else 'NOT MET'}")
out.append("DECISION: " + ("ADOPT the back-off read" if e_all and allkeep else "REGISTERED NEGATIVE: do not adopt; keep the current configuration"))
txt = "\n".join(out) + "\n"
open(os.path.join(F, "summary.txt"), "w", encoding="utf-8").write(txt)
print(txt)

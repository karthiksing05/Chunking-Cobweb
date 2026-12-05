"""R37 aggregator (registration + amendments A1-A7 in results/story_gen/r240_concept_chunks.md).
Input: results/story_gen/r240/r37/<config>/psych2_detail.json (r240_r37_psych2_summary.py) and <config>/g02/summary.json (psych_g02_summary.py).
Output: r240/r37/summary.txt, summary.json.  Pure JSON, no learner."""
import json, os, sys
ROOT = os.path.join("experiments", "v3", "results", "story_gen", "r240", "r37")
CFGS = ["CU", "CUa", "SNa", "SNp", "CUxa"]
CRIT = ([("GG99", k) for k in ("GG1", "GG2", "GG3")] + [("S01", k) for k in ("S1", "S2", "S3", "S4", "S5")]
        + [("TN07", k) for k in ("E1-P", "E1-S", "E1-D", "E2-P-rep", "E2-P-mov", "E2-P-size", "E2-S", "E2-D", "E3-P", "E3-S", "E3-X", "E4-P", "E4-S", "E4-C", "E4-X")]
        + [("RNA13b", k) for k in ("E1", "E2", "E3", "E4")] + [("G02", k) for k in ("G1", "G2", "G3", "G4")])
assert len(CRIT) == 31
NULLPAT = {("TN07", "E2-P-size"), ("TN07", "E2-D"), ("TN07", "E3-S"), ("TN07", "E4-C"), ("G02", "G2")}
READ = ("span_w", "logZ")
HUMAN_D = {2: 20, 6: 33, 12: 30, 24: 80}
name = lambda c: f"{c[0]}:{c[1]}"


def load(cfg):
    d = json.load(open(os.path.join(ROOT, cfg, "psych2_detail.json"), encoding="utf-8"))
    g = json.load(open(os.path.join(ROOT, cfg, "g02", "summary.json"), encoding="utf-8"))
    res = {}
    for r in READ:
        for s, k in CRIT:
            if s == "G02":
                v = g["verdicts"].get(f"full/{r}/{k}")
                res[(r, s, k)] = None if v is None else (v["pass"], v["detail"] + ("  [logZ G02 verdict applied post hoc (A1)]" if r == "logZ" else ""))
            else:
                v = d.get(f"{s}/{k}")
                res[(r, s, k)] = None if v is None else (v[r]["pass"], v[r]["detail"])
    return res, g


def verdict(X, C, r):
    lost = [c for c in CRIT if C[(r, *c)] and C[(r, *c)][0] and not (X[(r, *c)] and X[(r, *c)][0])]
    gain = [c for c in CRIT if (not (C[(r, *c)] and C[(r, *c)][0])) and X[(r, *c)] and X[(r, *c)][0]]
    gc = [c for c in gain if c not in NULLPAT]
    if gain and not lost:
        v = "BETTER" if gc else "null-pattern-only (weaker discrimination, not better)"
    elif gain and lost:
        v = "TRADE-OFF"
    elif lost:
        v = "WORSE (loses only)"
    else:
        v = "SAME pass set"
    return v, gain, lost


def counts(R, r):
    per = {}
    for s, k in CRIT:
        v = R[(r, s, k)]
        per.setdefault(s, [0, 0])
        per[s][1] += 1
        per[s][0] += bool(v and v[0])
    return per


D = {}
out, js = [], {"criteria": {}, "verdicts": {}}
avail = [c for c in CFGS if os.path.exists(os.path.join(ROOT, c, "psych2_detail.json")) and os.path.exists(os.path.join(ROOT, c, "g02", "summary.json"))]
for c in avail:
    D[c] = load(c)
out.append("R37 summary (registration + amendments A1-A7). 31 counted criteria per readout, full arm only; removal criteria and baseline flags not counted.")
out.append("Configs with complete summaries: " + ", ".join(avail))
out.append("Null-pattern criteria (A2): " + ", ".join(name(c) for c in sorted(NULLPAT)))
out.append("")
for r in READ:
    out.append("=" * 20 + f" readout {r}: criteria PASS/FAIL per config (p-values / details from the registered summary code) " + "=" * 20)
    for s, k in CRIT:
        row = [f"{c}:{'PASS' if D[c][0][(r, s, k)] and D[c][0][(r, s, k)][0] else 'FAIL' if D[c][0][(r, s, k)] else 'n/a'}" for c in avail]
        out.append(f"{s}:{k}{' (null-pattern)' if (s, k) in NULLPAT else ''}  " + "  ".join(row))
        for c in avail:
            v = D[c][0][(r, s, k)]
            out.append(f"      {c:5s} {'PASS' if v and v[0] else 'FAIL'} [{v[1] if v else 'no data'}]")
            js["criteria"][f"{r}/{c}/{s}:{k}"] = None if v is None else {"pass": bool(v[0]), "detail": v[1]}
    out.append("")
    out.append(f"Counts per study ({r}):")
    for c in avail:
        pc = counts(D[c][0], r)
        out.append(f"  {c:5s} " + ", ".join(f"{s} {a}/{b}" for s, (a, b) in pc.items()) + f" | total {sum(a for a, b in pc.values())}/31")
    out.append("")
if "CU" in D:
    out.append("=" * 20 + " A2 verdicts vs CU (BETTER iff passes every criterion CU passes and at least one more) " + "=" * 20)
    heads = {}
    for X in ("CUa", "SNa", "SNp"):
        if X not in D:
            out.append(f"{X}: not available")
            continue
        vv = {}
        for r in READ:
            v, gain, lost = verdict(D[X][0], D["CU"][0], r)
            vv[r] = (v, gain, lost)
            pcX, pcC = counts(D[X][0], r), counts(D["CU"][0], r)
            draft = all(pcX[s][0] >= pcC[s][0] for s in pcC) and sum(a for a, b in pcX.values()) > sum(a for a, b in pcC.values())
            out.append(f"{X} vs CU on {r}: {v}; draft count rule (>= CU on every study and > CU total): {'better' if draft else 'not better'} (totals {sum(a for a,b in pcX.values())} vs {sum(a for a,b in pcC.values())})")
            out.append(f"    gained: {', '.join(name(c) for c in gain) or 'none'}")
            out.append(f"    lost:   {', '.join(name(c) for c in lost) or 'none'}")
            for c in gain + lost:
                out.append(f"    flipped {name(c)} ({r}): CU {'PASS' if D['CU'][0][(r, *c)][0] else 'FAIL'} [{D['CU'][0][(r, *c)][1]}]  ->  {X} {'PASS' if D[X][0][(r, *c)][0] else 'FAIL'} [{D[X][0][(r, *c)][1]}]")
            js["verdicts"][f"{X}/{r}"] = {"verdict": v, "draft_count_rule_better": bool(draft), "gained": [name(c) for c in gain], "lost": [name(c) for c in lost]}
        head = vv["span_w"][0] == "BETTER" and not vv["logZ"][2]
        heads[X] = head
        out.append(f"{X} HEADLINE 'better on psych set 2' (BETTER on span_w AND no criterion lost on logZ): {'YES' if head else 'NO'}")
        js["verdicts"][f"{X}/headline"] = bool(head)
        out.append("")
    if "CUxa" in D:
        out.append("=" * 20 + " CUxa (A7, report-only, no decision role): criteria differing from CU " + "=" * 20)
        for r in READ:
            v, gain, lost = verdict(D["CUxa"][0], D["CU"][0], r)
            out.append(f"CUxa vs CU on {r}: {v}; gained {', '.join(name(c) for c in gain) or 'none'}; lost {', '.join(name(c) for c in lost) or 'none'}")
            if "CUa" in D:
                v2, g2, l2 = verdict(D["CUxa"][0], D["CUa"][0], r)
                out.append(f"CUxa vs CUa on {r} (exact_alone at alpha=-1): {v2}; gained {', '.join(name(c) for c in g2) or 'none'}; lost {', '.join(name(c) for c in l2) or 'none'}")
        out.append("")
out.append("=" * 20 + " G02 human set-size signature (Exp 1 D = trained% - untrained% by set size; human 2:20 6:33 12:30 24:80), per config " + "=" * 20)
for c in avail:
    g = D[c][1]
    for r in READ:
        d1 = g["D"][f"full/{r}"]["exp1"]
        ks = sorted(d1, key=int)
        ms = {k: sum(d1[k]) / len(d1[k]) for k in ks}
        out.append(f"  {c:5s} {r:7s} mean D: " + "  ".join(f"set {k}: {ms[k]:.1f}" for k in ks) + f" | G1 {'PASS' if D[c][0][(r, 'G02', 'G1')][0] else 'FAIL'}, G2 {'PASS' if D[c][0][(r, 'G02', 'G2')][0] else 'FAIL'}, G3 {'PASS' if D[c][0][(r, 'G02', 'G3')][0] else 'FAIL'}, G4 {'PASS' if D[c][0][(r, 'G02', 'G4')][0] else 'FAIL'}")
        js.setdefault("g02_D", {})[f"{c}/{r}"] = ms
txt = "\n".join(out) + "\n"
open(os.path.join(ROOT, "summary.txt"), "w", encoding="utf-8").write(txt)
json.dump(js, open(os.path.join(ROOT, "summary.json"), "w", encoding="utf-8"), indent=1)
print(txt)

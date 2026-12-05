"""R40 aggregator (compute node).  usage: r240_r40_agg.py dev | confirm <cell>
Reuses r240_r32_agg (loaders, F, criteria arithmetic copied from its dev()/confirm()); only the cells, directories and the registered criteria text differ.
Identity gate: r40 CU-N0 E1 s13 vs r32 CU-N0 E1 s13 (E1 + E5 blocks must be identical).  Pass -> CU reference = R32 CU-N0 dev files; fail -> CU from r40 (all seeds).
dev -> r40/summary_dev.txt/.json ; confirm -> r40/summary_conf.txt/.json (seeds 641.., CU and the cell both from r40)."""
import itertools
import json
import os
import sys

MODE = sys.argv[1]
_argv = sys.argv
sys.argv = ["x", "dev"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r240_r32_agg as G  # noqa: E402
import r240_r40_arms as A40  # noqa: E402
sys.argv = _argv
from scipy import stats  # noqa: E402

R32 = "experiments/v3/results/story_gen/r240/r32"
R40 = "experiments/v3/results/story_gen/r240/r40"
DEV, TEST, F = G.DEV, G.TEST, G.F
mean, fm, fl, ok, m_, vals = G.mean, G.fm, G.fl, G.ok, G.m_, G.vals
REF = "CU-N0"


def loadc(cell, seeds, root):
    G.R = root
    return G.load([cell], seeds)


def gate():
    a = json.load(open("%s/e1_CU-N0_s13.json" % R32, encoding="utf-8"))
    p = "%s/e1_CU-N0_s13.json" % R40
    if not os.path.exists(p):
        return None, ["gate: r40 CU-N0 e1 s13 missing"]
    b = json.load(open(p, encoding="utf-8"))
    L = []
    same = True
    for k in ("8", "32"):
        eq = a["E1"][k] == b["E1"][k]
        same &= eq
        L.append("  E1 k=%s: r32 %.4f r40 %.4f; full E1 block (counts, sizes, examples) identical: %s" % (k, a["E1"][k]["syn_share"], b["E1"][k]["syn_share"], eq))
    e5 = a["E5"] == b["E5"]
    same &= e5
    L.append("  E5 block (incl. B_trees) identical: %s ; memory r32 %s r40 %s" % (e5, a["memory"], b["memory"]))
    return same, L


def dev():
    ok_gate, GL = gate()
    L = ["R40 DEV summary (seeds %s; n=1000).  Criteria exactly as registered (r240_concept_chunks.md, R40 registration; copied from R32)." % list(DEV), "",
         "IDENTITY GATE (CU-N0 s13 via R40 scripts vs R32): %s" % ({True: "PASS", False: "FAIL", None: "INCOMPLETE"}[ok_gate])] + GL
    D = {}
    cuRoot = R32 if ok_gate else R40
    L.append("CU reference source: %s" % ("R32 CU-N0 dev files" if ok_gate else "R40 reruns on all dev seeds"))
    D.update(loadc(REF, DEV, cuRoot))
    for c in A40.ARMS_NEW:
        D.update(loadc(c, DEV, R40))
    cells = A40.CELLS
    res = {"gate": ok_gate, "cu_source": cuRoot, "cells": {}}
    L += ["", "E1 = g2 intrinsic consistency: syn share of 2,000 substitution draws (per seed 13 17 19); ns = syn-consistent new-structure count"]
    L.append("%-8s %-9s %-24s %-9s %-24s %s" % ("cell", "E1 k=8", "per seed", "E1 k=32", "per seed", "ns(k8/k32) mean"))
    for c in cells:
        v8, v32 = (vals(D, c, DEV, F[k]) for k in ("e1_8", "e1_32"))
        n8, n32 = (vals(D, c, DEV, F[k]) for k in ("e1_8ns", "e1_32ns"))
        L.append("%-8s %-9s %-24s %-9s %-24s %s/%s" % (c, fm(m_(v8)), fl(v8), fm(m_(v32)), fl(v32), fm(m_(n8), 1), fm(m_(n32), 1)))
    L += ["", "E2 = g2 generation (1,600 attempts): syn share of distinct new, distinct new count.  E3 = g1: parse recall / micro-F1 (500 held-out), generation sem share, syn share, distinct new."]
    L.append("%-8s %-8s %-9s | %-7s %-7s | %-8s %-8s %-8s" % ("cell", "E2 syn", "E2 new", "E3 rec", "E3 F1", "E3 sem", "g1 syn", "g1 new"))
    for c in cells:
        L.append("%-8s %-8s %-9s | %-7s %-7s | %-8s %-8s %-8s" % (c, fm(m_(vals(D, c, DEV, F["e2_syn"]))), fm(m_(vals(D, c, DEV, F["e2_new"])), 1), fm(m_(vals(D, c, DEV, F["e3_rec"]))),
                                                                  fm(m_(vals(D, c, DEV, F["e3_f1"]))), fm(m_(vals(D, c, DEV, F["e3_sem"]))), fm(m_(vals(D, c, DEV, F["e3_gsyn"]))),
                                                                  fm(m_(vals(D, c, DEV, F["e3_gnew"])), 1)))
        L.append("         per seed: E2 syn %s | E2 new %s | E3 rec %s | E3 sem %s" % (fl(vals(D, c, DEV, F["e2_syn"])), fl(vals(D, c, DEV, F["e2_new"]), 0), fl(vals(D, c, DEV, F["e3_rec"])), fl(vals(D, c, DEV, F["e3_sem"]))))
    L += ["", "E5 (report only; g2, n=1000, set A 500 held-out): C1, C2, C2(>=3), gold recall, F1; C3 = mean bracket F1 between trees on shared set B across dev-seed pairs"]
    import r235_consist_table as T5
    for c in cells:
        B = [D[(c, s)]["e1"]["E5"]["B_trees"] if D[(c, s)]["e1"] else None for s in DEV]
        pr = [T5.f1(T5.fs(B[i]), T5.fs(B[j])) for i, j in itertools.combinations(range(len(DEV)), 2) if B[i] and B[j]]
        L.append("  %-8s C1 %s C2 %s C2(>=3) %s recall %s F1 %s C3 %s" % (c, fm(m_(vals(D, c, DEV, F["e5_C1"]))), fm(m_(vals(D, c, DEV, F["e5_C2"]))), fm(m_(vals(D, c, DEV, F["e5_C23"]))),
                                                                        fm(m_(vals(D, c, DEV, F["e5_rec"]))), fm(m_(vals(D, c, DEV, F["e5_F1"]))), fm(mean(pr) if pr else None)))
    # M
    L += ["", "M (report only): cnt share of the parser score on g2 committed trees, s13 n=1000 (cnt/(cnt+ctx) of per-sentence mean bits, Trellis3._gain on cnt vs ctx tree); online = memory before storing, final = first 300 sentences re-parsed"]
    res["M"] = {}
    for c in cells:
        p = "%s/m/diag_%s_g2_s13_n1000.json" % (R40, c)
        if not os.path.exists(p):
            L.append("  %-8s n/a" % c)
            continue
        j = json.load(open(p, encoding="utf-8"))
        row = {}
        for mem in ("online", "final"):
            v = j[mem]["all"]["comm"]
            cn, cx = v["all:cnt"], v["all:ctx"]
            row[mem] = {"cnt_bits": cn, "ctx_bits": cx, "cnt_share": cn / (cn + cx) if cn + cx else float("nan")}
        res["M"][c] = row
        L.append("  %-8s online cnt %.2f ctx %.2f share %.3f | final cnt %.2f ctx %.2f share %.3f" % (
            c, row["online"]["cnt_bits"], row["online"]["ctx_bits"], row["online"]["cnt_share"], row["final"]["cnt_bits"], row["final"]["ctx_bits"], row["final"]["cnt_share"]))
    # criteria
    L += ["", "CRITERIA vs %s (3-seed means)" % REF]
    ref = {k: vals(D, REF, DEV, F[k]) for k in F}
    passed = []
    for c in A40.ARMS_NEW:
        x = {k: vals(D, c, DEV, F[k]) for k in F}
        if not (ok(ref["e1_8"]) and ok(x["e1_8"]) and ok(x["e1_32"]) and ok(ref["e1_32"])):
            L.append("  %-8s P1 n/a (E1 missing)" % c)
            continue
        d8 = [a - b for a, b in zip(x["e1_8"], ref["e1_8"])]
        d32 = [a - b for a, b in zip(x["e1_32"], ref["e1_32"])]
        P1 = mean(d8) >= .03 and mean(d32) >= .03 and all(v > 0 for v in d8) and all(v > 0 for v in d32)
        g1 = g2 = None
        if ok(x["e2_syn"]) and ok(ref["e2_syn"]):
            g1 = mean(x["e2_syn"]) >= mean(ref["e2_syn"]) - .03 and mean(x["e2_new"]) >= 0.8 * mean(ref["e2_new"])
        if ok(x["e3_rec"]) and ok(ref["e3_rec"]) and ok(x["e3_sem"]) and ok(ref["e3_sem"]):
            g2 = mean(x["e3_rec"]) >= mean(ref["e3_rec"]) - .03 and mean(x["e3_sem"]) >= mean(ref["e3_sem"]) - .03
        gain = (mean(d8) + mean(d32)) / 2
        allp = bool(P1 and g1 and g2)
        if allp:
            passed.append((gain, c))
        t = {True: "PASS", False: "FAIL", None: "n/a"}
        L.append("  %-8s E1 gain k8 %+.3f (per seed %s) k32 %+.3f (per seed %s) -> P1 %s | G1 %s (syn %+.3f, new x%.2f) | G2 %s (recall %+.3f, sem %+.3f)%s" % (
            c, mean(d8), " ".join("%+.3f" % v for v in d8), mean(d32), " ".join("%+.3f" % v for v in d32), t[P1], t[g1],
            mean(x["e2_syn"]) - mean(ref["e2_syn"]) if g1 is not None else float("nan"), mean(x["e2_new"]) / mean(ref["e2_new"]) if g1 is not None else float("nan"),
            t[g2], mean(x["e3_rec"]) - mean(ref["e3_rec"]) if g2 is not None else float("nan"), mean(x["e3_sem"]) - mean(ref["e3_sem"]) if g2 is not None else float("nan"),
            "  <- passes P1 + G1 + G2" if allp else ""))
        res["cells"][c] = {"P1": bool(P1), "G1": g1, "G2": g2, "gain": gain}
    sel = max(passed)[1] if passed else None
    L += ["", "SELECTION: " + (("%s (largest mean E1 gain %+.3f among %d cell(s) passing P1 + G1 + G2)" % (sel, max(passed)[0], len(passed))) if sel else "no dev cell passes P1 + G1 + G2 -> stop after dev")]
    res["selected"] = sel
    open("%s/summary_dev.txt" % R40, "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(res, open("%s/summary_dev.json" % R40, "w", encoding="utf-8"))
    print("\n".join(L))


def confirm(cell):
    D = {}
    D.update(loadc(REF, TEST, R40))
    D.update(loadc(cell, TEST, R40))
    L = ["R40 CONFIRMATION (seeds %s; cell %s vs %s, both run in R40).  P1 = paired t(5) 95%% CI of the E1 syn-share difference excludes 0 (positive) at both k; G1/G2 on the 6-seed means." % (list(TEST), cell, REF), ""]
    ref = {k: vals(D, REF, TEST, F[k]) for k in F}
    x = {k: vals(D, cell, TEST, F[k]) for k in F}
    for lab, k in (("E1 k=8 syn share", "e1_8"), ("E1 k=32 syn share", "e1_32"), ("E2 g2 syn share", "e2_syn"), ("E2 g2 distinct new", "e2_new"), ("E3 g1 parse recall", "e3_rec"),
                   ("E3 g1 parse F1", "e3_f1"), ("E3 g1 sem share", "e3_sem")):
        L.append("%-20s %s: %s | %s: %s | ref per seed %s | cell per seed %s" % (lab, cell, fm(m_(x[k])), REF, fm(m_(ref[k])), fl(ref[k]), fl(x[k])))
    L.append("")
    ci = {}
    for k in ("e1_8", "e1_32"):
        if ok(x[k]) and ok(ref[k]):
            d = [a - b for a, b in zip(x[k], ref[k])]
            m, h = G.tci(d)
            ci[k] = (m, h, m - h > 0)
            L.append("P1 %s: diff %+.4f +-%.4f, CI [%+.4f, %+.4f], t=%.2f per seed %s -> %s" % (k, m, h, m - h, m + h, m / (h / stats.t.ppf(.975, len(d) - 1)) if h else float("nan"),
                                                                                        " ".join("%+.3f" % v for v in d), "CI excludes 0" if m - h > 0 else "CI includes 0"))
    p1 = len(ci) == 2 and all(v[2] for v in ci.values())
    g1 = g2 = None
    if ok(x["e2_syn"]) and ok(ref["e2_syn"]):
        g1 = mean(x["e2_syn"]) >= mean(ref["e2_syn"]) - .03 and mean(x["e2_new"]) >= 0.8 * mean(ref["e2_new"])
    if ok(x["e3_rec"]) and ok(ref["e3_rec"]) and ok(x["e3_sem"]) and ok(ref["e3_sem"]):
        g2 = mean(x["e3_rec"]) >= mean(ref["e3_rec"]) - .03 and mean(x["e3_sem"]) >= mean(ref["e3_sem"]) - .03
    L.append("P1 %s | G1 %s | G2 %s" % ("PASS" if p1 else "FAIL", g1, g2))
    L.append("CONFIRMED (improves g2 intrinsic consistency; candidate only)" if (p1 and g1 and g2) else "NOT CONFIRMED")
    open("%s/summary_conf.txt" % R40, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    dev() if MODE == "dev" else confirm(sys.argv[2])

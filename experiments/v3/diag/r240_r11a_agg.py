"""r240 R11a aggregator (dev seeds 13/17/19). usage: r240_r11a_agg.py -> results/story_gen/r240/r11a/r11a_summary.txt + r11a_summary.json
Per arm (learner S1 = R240B gold-forced with roles | G0 = cfg_w5 gold-forced no roles) x generator (R4 full:2, R5 full:2:2 / stored:2:2 / leaf, word gen)
x grammar x n: mean over seeds of distinct new, syn share, sem share, syn+sem count, g2 new-structure sem count (gold TAG sequence absent from the
training tag sequences), g1 sem count at word edit distance >= 2 (r240_novelty6), verb-less share (judge detail 'verb' among distinct new g2 outputs).
Reading (registered): best chunk arm on S1 vs word generator on S1, g2 new-structure sem mean over dev seeds (n=1000 and n=125 both reported)."""
import json
import os
import statistics
import sys

sys.path.insert(0, "src")
sys.path.insert(0, "experiments/v3/diag")
import r230_grammar as G1  # noqa: E402
import r234_grammar2 as G2  # noqa: E402
import r240_novelty6 as NV  # noqa: E402
OUT = "experiments/v3/results/story_gen/r240/r11a"
DEV, SIZES, GRS = (13, 17, 19), (125, 1000), ("g1", "g2")
GM = {"g1": G1, "g2": G2}
ARMS = ("S1", "G0")
GEN = [("R4 full k2", "r4", "full:2"), ("R5 full 2,2", "r5", "full:2:2"), ("R5 stored", "r5", "stored:2:2"), ("R5 leaf", "r5", "leaf"), ("word gen", "wg", None)]


def struct(t):
    return tuple(G2.TAG[w] for w in t)


def prep(gr, s, n):
    if gr == "g2":
        tr = [list(x) for x, _ in G2.load_corpus_full(s, n)["train"][:n]]
        return {"seen": {tuple(x) for x in tr}, "struct": {struct(x) for x in tr}}
    tr = [list(x) for x, _ in G1.load_corpus(s, n)["train"][:n]]
    seen = {tuple(x) for x in tr}
    return {"seen": seen, "idx": NV.build_index(seen)}


def load(arm, g, gr, s, n, P):
    """distinct new sentences -> (label, detail)"""
    if g[1] == "wg":
        p = "%s/wg/%s/%s_s%d_n%d/story_s%d_n%d_arm0.jsonl" % (OUT, arm, gr, s, n, s, n)
        if not os.path.exists(p):
            return None
        hi, u = (14 if gr == "g2" else 8), {}
        for x in list(open(p, encoding="utf-8"))[1:]:
            t = json.loads(x).get("gen")
            if t and 3 <= len(t.split()) <= hi and tuple(t.split()) not in P["seen"]:
                u[t] = GM[gr].judge(t.split())
        return u
    p = "%s/%s_r11a%s_%s_s%d_n%d.json" % (OUT, g[1], arm, gr, s, n)
    if not os.path.exists(p):
        return None
    c = json.load(open(p))["conds"][g[2]]
    return {t: GM[gr].judge(t.split()) for t, _ in c["sentences"]}, c


def cell(arm, g, gr, n):
    rows, samples = [], {}
    for s in DEV:
        P = prep(gr, s, n)
        r = load(arm, g, gr, s, n, P)
        if r is None:
            continue
        u = r[0] if isinstance(r, tuple) else r
        N = len(u)
        syn = sum(1 for v in u.values() if v[0] in ("syn", "sem"))
        sem = [t for t, v in u.items() if v[0] == "sem"]
        d = {"seed": s, "N": N, "syn_share": syn / N if N else float("nan"), "sem_share": len(sem) / syn if syn else float("nan"), "syn_sem": syn, "sem": len(sem)}
        if gr == "g2":
            ns = [t for t in sem if struct(t.split()) not in P["struct"]]
            d["new_struct_sem"] = len(ns)
            d["verbless"] = sum(1 for v in u.values() if v[0] == "non" and v[1] == "verb") / N if N else float("nan")
            samples[s] = sorted(ns)
        else:
            d["d2_sem"] = sum(1 for t in sem if NV.nearest(t.split(), P["idx"]) >= 2)
        rows.append(d)
    return rows, samples


def mean(rows, k):
    xs = [r[k] for r in rows if k in r and r[k] == r[k]]
    return statistics.mean(xs) if xs else float("nan")


def main():
    L, J = ["R11a ORACLE pipeline ceiling (dev seeds 13/17/19; never counts as a pass). Learner arms: S1 = Trellis3R240B gold-forced (roles), G0 = cfg_w5 Trellis3R233 gold-forced (no roles).",
            "Mean over seeds (seeds present in brackets). distinct new = distinct new sentences of 1,600 attempts; syn share = (syn+sem)/distinct; sem share = sem/(syn+sem).", ""], {}
    for gr in GRS:
        for n in SIZES:
            L += ["== %s n=%d" % (gr, n), "| arm | generator | seeds | distinct new | syn share | sem share | syn+sem | sem | %s | verb-less share |" % (
                "g2 new-struct sem" if gr == "g2" else "g1 sem d>=2"), "|" + "---|" * 10]
            for arm in ARMS:
                for g in GEN:
                    rows, sm = cell(arm, g, gr, n)
                    J["%s|%s|%s|%d" % (arm, g[0], gr, n)] = {"rows": rows, "samples": sm}
                    if not rows:
                        L.append("| %s | %s | 0 | missing |||||||" % (arm, g[0]))
                        continue
                    k = "new_struct_sem" if gr == "g2" else "d2_sem"
                    per = "/".join(str(r[k]) for r in rows)
                    L.append("| %s | %s | %d | %.0f | %.3f | %.3f | %.0f | %.0f | %.1f (%s) | %s |" % (
                        arm, g[0], len(rows), mean(rows, "N"), mean(rows, "syn_share"), mean(rows, "sem_share"), mean(rows, "syn_sem"), mean(rows, "sem"),
                        mean(rows, k), per, ("%.3f" % mean(rows, "verbless")) if gr == "g2" else "-"))
            L.append("")
    L.append("== Registered reading: g2 new-structure sem, mean over dev seeds; best chunk arm (R4 full / R5 full / R5 stored / R5 leaf) on S1 vs word generator on S1")
    out = {}
    for n in SIZES:
        v = {}
        for g in GEN:
            rows = J["S1|%s|g2|%d" % (g[0], n)]["rows"]
            v[g[0]] = (mean(rows, "new_struct_sem"), len(rows))
        chunk = {k: x for k, x in v.items() if k != "word gen"}
        best = max(chunk, key=lambda k: chunk[k][0] if chunk[k][0] == chunk[k][0] else -1)
        wg = v["word gen"][0]
        verdict = "chunk arm BEATS word generator" if chunk[best][0] > wg else "chunk arm does NOT beat word generator"
        L.append("  n=%d: %s | best chunk = %s %.1f (seeds %d) vs word gen %.1f (seeds %d) -> %s" % (
            n, ", ".join("%s %.1f" % (k, x[0]) for k, x in v.items()), best, chunk[best][0], chunk[best][1], wg, v["word gen"][1], verdict))
        out[n] = {"best": best, "best_val": chunk[best][0], "wg": wg, "beats": chunk[best][0] > wg}
    L.append("")
    L.append("== g2 new-structure sem sentences per chunk arm (up to 15 per arm and n, pooled over seeds 13/17/19; fewer than 15 exist, so all are listed)")
    import random
    for arm in ARMS:
        for g in GEN[:4]:
            for n in SIZES:
                ss = [(s_, t) for s_, v in J["%s|%s|g2|%d" % (arm, g[0], n)]["samples"].items() for t in v]
                r = random.Random("r11a-%s-%s-%d" % (arm, g[0], n))
                L.append("  [%s | %s | n=%d | %d new-structure sem over 3 seeds]" % (arm, g[0], n, len(ss)))
                for s_, t in r.sample(ss, min(15, len(ss))):
                    L.append("    (seed %d) %s" % (s_, t))
    open(OUT + "/r11a_summary.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump({"reading": out, "cells": J}, open(OUT + "/r11a_summary.json", "w"))
    print("\n".join(L))


if __name__ == "__main__":
    main()

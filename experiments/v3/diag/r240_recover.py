"""r240 recover (stage 1): how much of the generating grammar does a generator recover?  Evaluator only; no gold parse is a training signal.
usage (compute node):  python experiments/v3/diag/r240_recover.py dev|test
  dev : seeds 13/17/19, dumps r20/r20_dev_<g>_s<seed>_n<n>_{content,context}.json + wg7 word generator
  test: seeds 433..461, dumps r20/r20_test_<g>_s<seed>_n<n>.json + wg20; runs only if every r20_test_g2_*_n1000.json exists.
Output: results/story_gen/r240/recover/recover_<mode>.txt/.json   (dev is the stage-1 file recover_stage1.*)

Unit of analysis: the DISTINCT generated sentences that are not training sentences ("distinct new": what the dumps store, 1,600 attempts per arm).
Structure = TAG sequence.  Syntactically consistent = judge in {syn, sem}.  Labels in the dumps are re-computed with the grammar's judge()
(mismatch count reported).  Grammar structure distribution = 200,000 sample_sentence draws (fixed rng).
"""
import glob
import json
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r230_grammar as G1  # noqa: E402
import r234_grammar2 as G2  # noqa: E402

MODE = sys.argv[1] if len(sys.argv) > 1 else "dev"
OUT = "experiments/v3/results/story_gen/r240"
RD = OUT + "/r20"
WG = OUT + ("/wg7" if MODE == "dev" else "/wg20")
SEEDS = (13, 17, 19) if MODE == "dev" else (433, 439, 443, 449, 457, 461)
SIZES, GRS = (125, 1000), ("g1", "g2")
GM = {"g1": G1, "g2": G2}
HI = {"g1": 8, "g2": 14}
NSAMP = 200000
KS = (50, 200)
TAG = {"g1": G1.TAG, "g2": G2.TAG}


def struct(gr, t):
    return tuple(TAG[gr].get(w, "?") for w in t)


# ---------------------------------------------------------------------------------------------- constructions (from the grammar's parse)
def feats(gr, t):
    """Construction flags of a syntactically consistent sentence, read off the grammar's own parse (g2) / lexicon entries (g1).
    Returns (set of construction names, combination key) or None if it does not parse."""
    L = G1.LEX
    if gr == "g2":
        ok, st = G2.parse(t)
        if ok != "ok":
            return None
        fr = G1.VERBS[st["verb"]][1]
        num = L[st["subj"][0]][2]
        rcf = G1.VERBS[st["rc"][0]][1] if st["rc"] else None
        f = {"frame:" + fr, "num:" + num}
        if st["subj"][1]:
            f.add("subj_adj")
        if st["obj"] and st["obj"][1]:
            f.add("obj_adj")
        if st["rc"]:
            f |= {"rc(subject)", "rc_frame:" + rcf}
        if st["swith"]:
            f.add("with-PP(on subject)")
        if st["owith"]:
            f.add("with-PP(on object)")
        if st["at"]:
            f.add("at-PP")
        if num == "pl":
            f.add("plural agreement")
        key = (fr, num, rcf, bool(st["swith"]), bool(st["owith"]), bool(st["at"]))
        return f, key
    j = G1.judge(t)
    if j[0] == "non":
        return None
    vi = next(i for i, w in enumerate(t) if L[w][0] == "v")
    fr = G1.VERBS[L[t[vi]][1]][1]
    num = L[t[vi]][2]
    sadj = any(L[w][0] == "adj" for w in t[:vi])
    oadj = any(L[w][0] == "adj" for w in t[vi + 1:])
    f = {"frame:" + fr, "num:" + num}
    if sadj:
        f.add("subj_adj")
    if oadj:
        f.add("obj_adj")
    if num == "pl":
        f.add("plural agreement")
    return f, (fr, num, sadj, oadj)


# ---------------------------------------------------------------------------------------------- grammar distribution
def grammar_dist(gr):
    rng = random.Random(240001)
    cs, cc = Counter(), Counter()
    tags = TAG[gr]
    for _ in range(NSAMP):
        s = GM[gr].sample_sentence(rng)
        t = s[0] if gr == "g2" else s
        cs[tuple(tags[w] for w in t)] += 1
        r = feats(gr, t)
        cc[r[1]] += 1
    return cs, cc


def train_sets(gr, s, n):
    tr = [list(x) for x, _ in GM[gr].load_corpus(s, n)["train"][:n]]
    seen = {tuple(x) for x in tr}
    structs = {struct(gr, x) for x in tr}
    combos = set()
    for x in tr:
        r = feats(gr, x)
        if r:
            combos.add(r[1])
    return seen, structs, combos


# ---------------------------------------------------------------------------------------------- loading
def load_wg(gr, s, n, seen):
    p = "%s/%s_s%d_n%d/story_s%d_n%d_arm0.jsonl" % (WG, gr, s, n, s, n)
    if not os.path.exists(p):
        return None
    lines = list(open(p, encoding="utf-8"))[1:]
    u = {}
    for x in lines:
        g = json.loads(x).get("gen")
        if g and 3 <= len(g.split()) <= HI[gr] and tuple(g.split()) not in seen:
            u[g] = 1
    return {"rows": len(lines), "sentences": list(u)}


def load_r20(gr, s, n):
    """arm -> {'attempts', 'sentences': [(sentence, stored label)]}"""
    fs = []
    if MODE == "dev":
        for nm in ("content", "context"):
            fs += glob.glob("%s/r20_dev_%s_s%d_n%d_%s.json" % (RD, gr, s, n, nm))
    else:
        fs = glob.glob("%s/r20_test_%s_s%d_n%d.json" % (RD, gr, s, n))
    arms = {}
    for f in sorted(fs):
        d = json.load(open(f, encoding="utf-8"))
        for k, c in d["conds"].items():
            arms[k] = {"attempts": c["attempts"], "written": c["written"], "sentences": [(a, b) for a, b in c["sentences"]]}
    return arms


# ---------------------------------------------------------------------------------------------- one cell
def evaluate(gr, sents, labels_stored, GS, GC, tr_structs, tr_combos, attempts):
    J = GM[gr].judge
    lab = [J(t.split())[0] for t in sents]
    mism = sum(1 for a, b in zip(lab, labels_stored) if b is not None and a != b)
    syn_ok = [l != "non" for l in lab]
    st = [struct(gr, t.split()) for t in sents]
    newst = [x not in tr_structs for x in st]
    nd, ns = len(sents), sum(syn_ok)
    nnew = sum(newst)
    nnew_syn = sum(1 for a, b in zip(syn_ok, newst) if a and b)
    gen_structs = {x for x, a in zip(st, syn_ok) if a}
    tot = sum(GS.values())
    mass = sum(c for x, c in GS.items() if x in gen_structs) / tot
    top = GS.most_common()
    rec = {}
    for K in KS:
        tk = [x for x, _ in top[:K]]
        rec["top%d" % K] = sum(1 for x in tk if x in gen_structs) / len(tk)
    gnew = [(x, c) for x, c in GS.items() if x not in tr_structs]
    newmass_tot = sum(c for _, c in gnew)
    new_mass_rec = sum(c for x, c in gnew if x in gen_structs) / newmass_tot if newmass_tot else None
    new_type_rec = sum(1 for x, _ in gnew if x in gen_structs) / len(gnew) if gnew else None
    off = len({x for x in gen_structs if x not in GS})            # syn-consistent structures never seen in the 200k grammar sample
    # constructions
    cons = Counter()
    cons_newcombo = Counter()
    ncombo_new_out = 0
    gen_combos = set()
    for t, a in zip(sents, syn_ok):
        if not a:
            continue
        f, key = feats(gr, t.split())
        gen_combos.add(key)
        isnew = key not in tr_combos
        ncombo_new_out += isnew
        for c in f:
            cons[c] += 1
            cons_newcombo[c] += isnew
    gc_new = {k: c for k, c in GC.items() if k not in tr_combos}
    combo_new_rec = sum(c for k, c in gc_new.items() if k in gen_combos) / sum(gc_new.values()) if gc_new else None
    return {"attempts": attempts, "distinct_new": nd, "syn_consistent": ns, "precision": ns / nd if nd else None,
            "newstruct_outputs": nnew, "newstruct_syn": nnew_syn, "precision_newstruct": nnew_syn / nnew if nnew else None,
            "mass_recall": mass, "top50_recall": rec["top50"], "top200_recall": rec["top200"],
            "newstruct_mass_recall": new_mass_rec, "newstruct_type_recall": new_type_rec,
            "n_newstruct_grammar_types": len(gnew), "newstruct_grammar_mass": newmass_tot / tot,
            "n_gen_structs": len(gen_structs), "offsample_structs": off,
            "label_mismatch": mism, "cons_counts": dict(cons), "cons_in_new_combo": dict(cons_newcombo),
            "outputs_new_combo": ncombo_new_out, "n_gen_combos": len(gen_combos),
            "newcombo_mass_recall": combo_new_rec, "labels": dict(Counter(lab)),
            "_newst_examples": [(t, l) for t, l, nw in zip(sents, lab, newst) if nw]}


# ---------------------------------------------------------------------------------------------- statistics
def boot(xs, B=10000, seed=7):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None, None
    rng = random.Random(seed)
    ms = sorted(sum(rng.choice(xs) for _ in xs) / len(xs) for _ in range(B))
    return sum(xs) / len(xs), ms[int(0.025 * B)], ms[int(0.975 * B)]


def fmt(t, d=3):
    return "n/a" if t[0] is None else "%.*f [%.*f, %.*f]" % (d, t[0], d, t[1], d, t[2])


METRICS = ["precision", "precision_newstruct", "mass_recall", "top50_recall", "top200_recall", "newstruct_mass_recall", "newstruct_type_recall",
           "newcombo_mass_recall"]
COUNTS = ["distinct_new", "syn_consistent", "newstruct_outputs", "newstruct_syn", "n_gen_structs", "offsample_structs", "outputs_new_combo"]


def main():
    res = {"mode": MODE, "seeds": list(SEEDS), "cells": {}}
    notes = []
    if MODE == "test":
        need = ["%s/r20_test_g2_s%d_n1000.json" % (RD, s) for s in SEEDS]
        miss = [p for p in need if not os.path.exists(p)]
        if miss:
            print("TEST not run: missing", miss)
            return
    GD = {gr: grammar_dist(gr) for gr in GRS}
    for gr in GRS:
        GS, GC = GD[gr]
        tot = sum(GS.values())
        res["grammar_" + gr] = {"structures_in_sample": len(GS), "combos": len(GC), "top50_mass": sum(c for _, c in GS.most_common(50)) / tot,
                                "top200_mass": sum(c for _, c in GS.most_common(200)) / tot}
    per = defaultdict(dict)                                       # (gr, n, arm) -> seed -> result
    examples = defaultdict(list)
    for gr in GRS:
        GS, GC = GD[gr]
        for n in SIZES:
            for s in SEEDS:
                seen, trs, trc = train_sets(gr, s, n)
                wg = load_wg(gr, s, n, seen)
                if wg is not None:
                    notes.append("%s s%d n%d word generator: rows=%d (budget 1600) distinct-new=%d" % (gr, s, n, wg["rows"], len(wg["sentences"])))
                    r = evaluate(gr, wg["sentences"], [None] * len(wg["sentences"]), GS, GC, trs, trc, wg["rows"])
                    per[(gr, n, "word generator")][s] = r
                arms = load_r20(gr, s, n)
                for k, a in arms.items():
                    nm = k
                    sl = [x for x, _ in a["sentences"]]
                    r = evaluate(gr, sl, [b for _, b in a["sentences"]], GS, GC, trs, trc, a["attempts"])
                    per[(gr, n, nm)][s] = r
                    if a["attempts"] != 1600:
                        notes.append("ATTEMPT BUDGET != 1600: %s %s s%d n%d: %d" % (gr, nm, s, n, a["attempts"]))
    for (gr, n, arm), d in per.items():
        for s, r in d.items():
            examples[(gr, n, arm)] += [(s, t, l) for t, l in r.pop("_newst_examples")]
    # tables
    L = ["r240 recover, %s seeds %s.  Distinct NEW (non-training) generated sentences, 1,600 attempts per arm; syntactically consistent = judge syn|sem." % (MODE, list(SEEDS)),
         "Grammar sample: %d draws; g1 %d structures (top50 mass %.3f, top200 %.3f); g2 %d structures (top50 mass %.3f, top200 %.3f)." % (
             NSAMP, res["grammar_g1"]["structures_in_sample"], res["grammar_g1"]["top50_mass"], res["grammar_g1"]["top200_mass"],
             res["grammar_g2"]["structures_in_sample"], res["grammar_g2"]["top50_mass"], res["grammar_g2"]["top200_mass"]),
         "Cells: mean over seeds [95% percentile bootstrap over seeds, 10000 resamples; with 3 dev seeds the interval only spans the 3 seed values].", ""]
    allmis = sum(r["label_mismatch"] for d in per.values() for r in d.values())
    L.append("Re-judged labels vs stored labels (R20 dumps): %d mismatches in total." % allmis)
    L += ["", "BUDGET: " + "; ".join(sorted({"%s %s s%d n%d attempts=%d" % (gr, arm, s, n, r["attempts"]) for (gr, n, arm), d in per.items() for s, r in d.items()
                                             if arm == "word generator" and s == SEEDS[0]})), ""]
    jres = {}
    for gr in GRS:
        for n in SIZES:
            arms = sorted(a for (g, nn, a) in per if g == gr and nn == n)
            arms = ["word generator"] + [a for a in arms if a != "word generator"] if "word generator" in arms else arms
            L.append("=== %s n=%d ===" % (gr, n))
            for m in METRICS:
                L.append("  %-24s" % m)
                for a in arms:
                    v = [per[(gr, n, a)][s][m] for s in SEEDS if s in per[(gr, n, a)]]
                    b = boot(v)
                    jres.setdefault("%s_n%d" % (gr, n), {}).setdefault(a, {})[m] = {"mean": b[0], "lo": b[1], "hi": b[2], "per_seed": v}
                    line = "      %-22s %s" % (a, fmt(b))
                    if a != "word generator" and "word generator" in arms:
                        dv = [per[(gr, n, a)][s][m] - per[(gr, n, "word generator")][s][m] for s in SEEDS
                              if s in per[(gr, n, a)] and per[(gr, n, a)][s][m] is not None and per[(gr, n, "word generator")][s][m] is not None]
                        db = boot(dv)
                        jres[("%s_n%d" % (gr, n))][a][m]["diff_vs_wordgen"] = {"mean": db[0], "lo": db[1], "hi": db[2]}
                        line += "   diff vs wg %s" % fmt(db)
                    L.append(line)
            L.append("  counts (mean over seeds):")
            for a in arms:
                cs = {c: sum(per[(gr, n, a)][s][c] for s in SEEDS if s in per[(gr, n, a)]) / len(per[(gr, n, a)]) for c in COUNTS}
                jres["%s_n%d" % (gr, n)][a]["counts"] = cs
                L.append("      %-22s " % a + "  ".join("%s=%.1f" % (c, v) for c, v in cs.items()))
            L.append("")
    # rule-level
    L.append("=== rule-level view (diagnostic): syntactically consistent outputs, pooled over seeds; share containing a construction | of those, share whose combination "
             "(frame, number, rc frame, with-PP subj/obj, at-PP) is absent from that seed's training sentences ===")
    for gr in GRS:
        for n in SIZES:
            arms = sorted(a for (g, nn, a) in per if g == gr and nn == n)
            for a in arms:
                d = per[(gr, n, a)]
                ns = sum(r["syn_consistent"] for r in d.values())
                cons = Counter()
                nc = Counter()
                for r in d.values():
                    cons.update(r["cons_counts"])
                    nc.update(r["cons_in_new_combo"])
                keys = [c for c in ("rc(subject)", "with-PP(on subject)", "with-PP(on object)", "at-PP", "plural agreement") if c in cons or gr == "g2"]
                L.append("  %s n=%d %-22s outputs=%d  newcombo outputs=%d  distinct gen combos(mean)=%.1f newcombo_mass_recall=%s  | " % (
                    gr, n, a, ns, sum(r["outputs_new_combo"] for r in d.values()), sum(r["n_gen_combos"] for r in d.values()) / len(d),
                    fmt(boot([r["newcombo_mass_recall"] for r in d.values()]))) +
                    "; ".join("%s %.2f/%.2f" % (c, cons.get(c, 0) / ns if ns else 0, nc.get(c, 0) / cons[c] if cons.get(c) else 0) for c in keys))
    L.append("")
    # spot check
    L.append("=== spot-check: 10 random NEW-structure outputs per arm, g2 n=1000 (pooled over seeds; label = judge()) ===")
    rng = random.Random(99)
    for a in sorted(a for (g, nn, a) in per if g == "g2" and nn == 1000):
        ex = examples[("g2", 1000, a)]
        pick = rng.sample(ex, min(10, len(ex)))
        L.append("  [%s] new-structure outputs pooled: %d" % (a, len(ex)))
        for s, t, l in pick:
            L.append("      s%d %-4s %s   <%s>" % (s, l, t, " ".join(struct("g2", t.split()))))
    out = "%s/recover" % OUT
    os.makedirs(out, exist_ok=True)
    name = "recover_stage1" if MODE == "dev" else "recover_test"
    L += ["", "NOTES:"] + sorted(set(notes))[:6] + ["(%d note lines total)" % len(notes)]
    open("%s/%s.txt" % (out, name), "w", encoding="utf-8").write("\n".join(L) + "\n")
    jres["grammar"] = {k: res[k] for k in res if k.startswith("grammar_")}
    json.dump(jres, open("%s/%s.json" % (out, name), "w", encoding="utf-8"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()

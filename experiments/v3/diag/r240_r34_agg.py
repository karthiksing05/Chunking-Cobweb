"""R34 aggregator (registration: r240_concept_chunks.md "R34 REGISTRATION").  usage (compute node): r240_r34_agg.py
-> results/story_gen/r240/r34/summary.txt / summary.json"""
import glob, json, math, os, sys
from collections import defaultdict
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_a = sys.argv
sys.argv = ["x", "none"]
import r240_r32_agg as G  # noqa: E402
sys.argv = _a
A = G.A
R34 = "experiments/v3/results/story_gen/r240/r34"
R33 = "experiments/v3/results/story_gen/r240/r33"
CELLS = ["CU-N0", "SN-N0", "SNp-N0", "SNpF-N0", "SNt-N0", "SNpA-N0"]
NEWC = ["SNpF-N0", "SNt-N0", "SNpA-N0"]
SEEDS = (641, 643, 647, 653, 659, 661)
SIZES = (2, 6, 12, 24)
mean = lambda x: sum(x) / len(x)
L = ["R34 summary.  Criteria exactly as registered (results/story_gen/r240_concept_chunks.md, R34 REGISTRATION).",
     "separation = within-participant mean logZ(trained-type items) - mean logZ(untrained-type items); AUC = within-participant P(trained > untrained), ties .5.", ""]
res = {}
P = {}
for c in CELLS:
    P[c] = {}
    for f in sorted(glob.glob("%s/psych/%s/p*.json" % (R34, c))):
        d = json.load(open(f, encoding="utf-8"))
        P[c][d["participant"]] = d
    L.append("psych %-8s n participants %d (expected 48)" % (c, len(P[c])))


def sep_auc(d, name):
    z = d[name]
    t = [v for ty, v in zip(z["types"], z["logZ"]) if ty == "trained"]
    u = [v for ty, v in zip(z["types"], z["logZ"]) if ty == "untrained"]
    auc = mean([1.0 if a > b else 0.5 if a == b else 0.0 for a in t for b in u])
    return mean(t) - mean(u), auc


S = {}   # (cell, name) -> {participant: (sep, auc, set_size)}
for c in CELLS:
    for name in ("Xstar", "trainedX"):
        S[(c, name)] = {i: sep_auc(d, name) + (d["set_size"],) for i, d in P[c].items()}


def welch_g(a, b):
    if len(a) > 1 and len(b) > 1 and (np.std(a) + np.std(b)) > 0:
        return float(stats.ttest_ind(a, b, equal_var=False, alternative="greater").pvalue)
    return float("nan")


def one_g(a):
    if len(a) > 1 and np.std(a) > 0:
        r = stats.ttest_1samp(a, 0.0, alternative="greater")
        return float(r.statistic), float(r.pvalue)
    return float("nan"), float("nan")


def by_size(c, name, j):
    out = defaultdict(list)
    for i, v in S[(c, name)].items():
        out[v[2]].append(v[j])
    return out


res["H3"] = {}
for name, lab in (("Xstar", "(a) UNSEEN-MIDDLE X* items (novel mosk tarlen dovit brenel)"), ("trainedX", "R33 trained-X items")):
    L += ["", "=" * 8 + " " + lab + ": logZ separation and AUC by set size (mean over participants; n per set size shown)"]
    L.append("  cell      " + " | ".join("set %-2d sep    AUC   (n)" % k for k in SIZES) + " | trend: set24-set2 sep, one-sided Welch p")
    res.setdefault(name, {})
    for c in CELLS:
        sp, au = by_size(c, name, 0), by_size(c, name, 1)
        cells = []
        for k in SIZES:
            cells.append("%+.4f  %.3f (%d)" % (mean(sp[k]), mean(au[k]), len(sp[k])) if sp[k] else "n/a")
        tr = (mean(sp[24]) - mean(sp[2]), welch_g(sp[24], sp[2])) if sp[24] and sp[2] else (float("nan"), float("nan"))
        L.append("  %-9s " % c + " | ".join(cells) + " | %+.4f  p=%.4g" % tr)
        res[name][c] = {"sep": {k: mean(sp[k]) for k in SIZES if sp[k]}, "auc": {k: mean(au[k]) for k in SIZES if au[k]}, "trend": tr,
                        "pos_frac": {k: mean([x > 0 for x in sp[k]]) for k in SIZES if sp[k]}}
    if name == "Xstar":
        L.append("")
        L.append("  H3: logZ separation at set 24 > 0, one-sample t(11), one-sided p < .025 (Bonferroni over 2): SN-N0 and SNp-N0")
        for c in ("SN-N0", "SNp-N0"):
            sp = by_size(c, name, 0)[24]
            t, p = one_g(sp)
            ok = bool(len(sp) == 12 and p < .025 and mean(sp) > 0)
            res["H3"][c] = {"mean_sep_24": mean(sp) if sp else None, "t": t, "p": p, "n": len(sp), "pass": ok,
                            "n_positive": int(sum(x > 0 for x in sp))}
            L.append("    %-8s mean sep %+.4f  t(%d)=%.3f  p=%.4g  positive in %d/%d -> %s" % (c, mean(sp), len(sp) - 1, t, p, sum(x > 0 for x in sp), len(sp), "PASS" if ok else "FAIL"))
        L.append("    CU-N0 (reported only): set 24 mean sep %+.6f" % mean(by_size("CU-N0", name, 0)[24]))

# ---------------------------------------------------------------- (c) paired vs SNp-N0
L += ["", "=" * 8 + " (c) ATTRIBUTION: paired by participant index vs SNp-N0 (difference = arm - SNp-N0 in logZ separation; two-sided paired t; report only)"]
res["paired"] = {}
for name in ("Xstar", "trainedX"):
    L.append("  items %s" % name)
    for c in [x for x in CELLS if x != "SNp-N0"]:
        ids = sorted(set(S[(c, name)]) & set(S[("SNp-N0", name)]))
        d = {i: S[(c, name)][i][0] - S[("SNp-N0", name)][i][0] for i in ids}
        sz = {i: S[("SNp-N0", name)][i][2] for i in ids}
        row = {}
        parts = []
        for lab, sel in (("all", ids), ("set24", [i for i in ids if sz[i] == 24]), ("set2", [i for i in ids if sz[i] == 2])):
            v = [d[i] for i in sel]
            if len(v) > 1 and np.std(v) > 0:
                r = stats.ttest_1samp(v, 0.0)
                parts.append("%s mean diff %+.4f t(%d)=%.2f p=%.3g" % (lab, mean(v), len(v) - 1, r.statistic, r.pvalue))
                row[lab] = {"diff": mean(v), "t": float(r.statistic), "p": float(r.pvalue), "n": len(v)}
            else:
                parts.append("%s mean diff %+.4f (n=%d, no variance)" % (lab, mean(v) if v else float("nan"), len(v)))
        a24 = [d[i] for i in ids if sz[i] == 24]; a2 = [d[i] for i in ids if sz[i] == 2]
        if a24 and a2:
            parts.append("trend diff (set24-set2 of arm-SNp diffs) %+.4f" % (mean(a24) - mean(a2)))
        L.append("    %-8s vs SNp-N0: %s" % (c, "; ".join(parts)))
        res["paired"].setdefault(name, {})[c] = row

# ---------------------------------------------------------------- g1 generation SNpF
L += ["", "=" * 8 + " (c) SNpF-N0 on g1 generation (seeds %s), vs R33 CU-N0 / CUx-N0 (same seeds); sem share among distinct new syn-consistent" % list(SEEDS)]


def gen_u(rootdir, cell, s):
    d = "%s/gen/g1_%s_s%d_n1000" % (rootdir, cell, s)
    p = "%s/story_s%d_n1000_arm0.jsonl" % (d, s)
    if not os.path.exists(d + "/.done") or not os.path.exists(p):
        return None
    u = {}
    for x in list(open(p, encoding="utf-8"))[1:]:
        g = json.loads(x).get("gen")
        if g and 3 <= len(g.split()) <= A.HI["g1"] and tuple(g.split()) not in A.train_of("g1", s, 1000)[1]:
            u[g] = tuple(A.GM["g1"].judge(g.split()))
    return u


def sub1(t, T, mask):
    """one substitution of a training sentence (same length): t not in T, t with one position wildcarded equals a training sentence's mask"""
    return t not in T and any(t[:i] + ("*",) + t[i + 1:] in mask for i in range(len(t)))


GEN = {}
for c, root in (("CU-N0", R33), ("CUx-N0", R33), ("SNpF-N0", R34)):
    for s in SEEDS:
        u = gen_u(root, c, s)
        if u is None:
            GEN[(c, s)] = None
            continue
        tr, T, trs, del1, mask = A.train_of("g1", s, 1000)
        maskset = {t[:i] + ("*",) + t[i + 1:] for t in T for i in range(len(t))}
        st = A.cell_stats("g1", s, 1000, u)
        near = defaultdict(lambda: [0, 0])      # near? -> [n syn+sem, n sem]
        for x, (lab, _) in u.items():
            if lab == "non":
                continue
            k = sub1(tuple(x.split()), T, maskset)
            near[k][0] += 1
            near[k][1] += lab == "sem"
        st["near_n"], st["near_sem"], st["far_n"], st["far_sem"] = near[True][0], near[True][1], near[False][0], near[False][1]
        GEN[(c, s)] = st
miss = [k for k, v in GEN.items() if v is None]
if miss:
    L.append("MISSING g1 cells: %s" % miss)
res["g1"] = {}
if not miss:
    g = lambda c, k: [GEN[(c, s)][k] for s in SEEDS]
    for k, lab in (("sem_share", "sem share"), ("syn_share", "syn share"), ("distinct_new", "distinct new"), ("syn_sem", "n syn-consistent (syn+sem)"), ("near_n", "n syn-consistent that are one-substitution near-copies"), ("far_n", "n syn-consistent farther"), ("near_sem", "n sem near-copy"), ("far_sem", "n sem farther")):
        for c in ("CU-N0", "CUx-N0", "SNpF-N0"):
            v = g(c, k)
            fmt = "%.4f" if k.endswith("share") else "%.1f"
            L.append("  g1 %-52s %-8s mean %s | %s" % (lab, c, fmt % mean(v), " ".join(fmt % x for x in v)))
    L.append("  sem share within near-copies / farther (pooled over seeds): ")
    for c in ("CU-N0", "CUx-N0", "SNpF-N0"):
        nn, ns, fn, fs = (sum(g(c, k)) for k in ("near_n", "near_sem", "far_n", "far_sem"))
        L.append("    %-8s near-copy share of syn-consistent new %.3f (%d/%d); sem share near %.3f (%d/%d), farther %.3f (%d/%d)" % (
            c, nn / (nn + fn), nn, nn + fn, ns / nn if nn else float("nan"), ns, nn, fs / fn if fn else float("nan"), fs, fn))
    T95 = stats.t.ppf(.975, 5)
    L.append("  paired SNpF-N0 - ref, per-seed differences, 95%% t(5) CI (t quantile %.3f):" % T95)
    for ref in ("CU-N0", "CUx-N0"):
        res["g1"][ref] = {}
        for k in ("sem_share", "syn_share", "distinct_new"):
            d = [a - b for a, b in zip(g("SNpF-N0", k), g(ref, k))]
            m, h = mean(d), T95 * stats.sem(d)
            res["g1"][ref][k] = {"diff": m, "lo": m - h, "hi": m + h, "per_seed": d}
            L.append("    vs %-7s %-13s diff %+.4f CI [%+.4f, %+.4f] per seed %s" % (ref, k, m, m - h, m + h, " ".join("%+.3f" % x for x in d)))

# ---------------------------------------------------------------- (b) decomposition
L += ["", "=" * 8 + " (b) DECOMPOSITION (report only; 4 participants per set size per cell: set 2 -> 48,49,56,57; set 24 -> 54,55,62,63)"]
mx = 0.0
mxp = 0.0
nitem = 0
for c in CELLS:
    for i, d in P[c].items():
        for name in ("trainedX", "Xstar"):
            for dc in d[name].get("decomp", []):
                mx = max(mx, dc["abs_err"])
                mxp = max(mxp, abs(dc["post_B1"] - dc["post_parser_B1"]), abs(dc["post_B2"] - dc["post_parser_B2"]))
                nitem += 1
L.append("  decomposition check: %d items; max |logZ(recomputed from per-node factors) - parser logZ| = %.3g nats; max |bracketing posterior - parser posterior| = %.3g" % (nitem, mx, mxp))
mo = max([abs(n["other"]) for c in CELLS for d in P[c].values() for name in ("trainedX", "Xstar") for dc in d[name].get("decomp", []) for n in dc["nodes"].values()] or [0])
L.append("  max |other additive term| (factor - content gain - context gain) = %.3g bits" % mo)
res["decomp_check"] = {"n_items": nitem, "max_abs_logZ_err": mx, "max_abs_post_err": mxp, "max_abs_other": mo}


def gaps(d, name):
    """within-participant mean (trained - untrained) of: logZ/token, post_B1, per-bracketing bits and content/context gain sums"""
    z, dcs = d[name], d[name]["decomp"]
    out = defaultdict(lambda: {"trained": [], "untrained": []})
    for ty, lz, dc in zip(z["types"], z["logZ"], dcs):
        n = dc["nodes"]
        vals = {"logZ_per_tok": lz, "post_B1[[aX]d]": dc["post_B1"],
                "B1_bits": dc["B1_bits"], "B2_bits": dc["B2_bits"],
                "B1_content": n["0,1,2"]["gc"] + n["0,2,3"]["gc"], "B1_context": n["0,1,2"]["gx"] + n["0,2,3"]["gx"],
                "B2_content": n["1,2,3"]["gc"] + n["0,1,3"]["gc"], "B2_context": n["1,2,3"]["gx"] + n["0,1,3"]["gx"]}
        for k, v in vals.items():
            out[k][ty].append(v)
    return {k: mean(v["trained"]) - mean(v["untrained"]) for k, v in out.items()}


KEYS = ["logZ_per_tok", "post_B1[[aX]d]", "B1_bits", "B1_content", "B1_context", "B2_bits", "B2_content", "B2_context"]
res["decomp"] = {}
for name in ("trainedX", "Xstar"):
    L.append("  items %s: mean over 4 participants of the within-participant trained-minus-untrained gap (bits for gains; logZ per token in nats; posterior of [[a X] d])" % name)
    L.append("    %-8s %-4s " % ("cell", "set") + " ".join("%14s" % k for k in KEYS))
    for c in CELLS:
        for k, ids in ((2, (48, 49, 56, 57)), (24, (54, 55, 62, 63))):
            rows = [gaps(P[c][i], name) for i in ids if i in P[c] and "decomp" in P[c][i][name]]
            if not rows:
                L.append("    %-8s %-4d n/a" % (c, k))
                continue
            m = {key: mean([r[key] for r in rows]) for key in KEYS}
            res["decomp"].setdefault(name, {}).setdefault(c, {})[k] = m
            L.append("    %-8s %-4d " % (c, k) + " ".join("%14.4f" % m[key] for key in KEYS))
    L.append("  items %s: mean bracketing posterior [[a X] d] / [a [X d]] in trained-type and untrained-type items (4 participants)" % name)
    for c in CELLS:
        for k, ids in ((2, (48, 49, 56, 57)), (24, (54, 55, 62, 63))):
            pt, pu = [], []
            for i in ids:
                if i in P[c] and "decomp" in P[c][i][name]:
                    d = P[c][i][name]
                    pt += [dc["post_B1"] for ty, dc in zip(d["types"], d["decomp"]) if ty == "trained"]
                    pu += [dc["post_B1"] for ty, dc in zip(d["types"], d["decomp"]) if ty == "untrained"]
            if pt:
                L.append("    %-8s set %-2d  P([[aX]d]) trained %.3f untrained %.3f   (P([a[Xd]]) = 1 - these)" % (c, k, mean(pt), mean(pu)))

# naming readout
L += ["", "  NAMING readout: the part names the content tree uses (facet L / R of the content record, from the parser's _content = _ctx_name(part, part=True)).",
      "  a-word name = L facet of node [a X] (0,1,2) over test items (and L facet of stored 3-word records split [a [X d]]); d-word name = R facet of node [X d] (1,2,3) (and R facet of stored records split [[a X] d]).",
      "  A name = the sorted set of band ids in the facet bag. Distinct names per word, pooled over the participant's test items (12 trained-type + 12 untrained-type); mean over the 4 participants per set size."]
res["naming"] = {}
for c in CELLS:
    for k, ids in ((2, (48, 49, 56, 57)), (24, (54, 55, 62, 63))):
        for src in ("parse:trainedX", "parse:Xstar", "records"):
            per_a, per_d, tot_a, tot_d, shared_a, shared_d = [], [], [], [], [], []
            for i in ids:
                if i not in P[c] or "decomp" not in P[c][i]["trainedX"]:
                    continue
                d = P[c][i]
                na, nd = defaultdict(set), defaultdict(set)
                if src.startswith("parse"):
                    nm = src.split(":")[1]
                    for it, dc in zip(d[nm]["items"], d[nm]["decomp"]):
                        a, x, dd = it.split()
                        na[a].add(dc["nodes"]["0,1,2"]["L"])
                        nd[dd].add(dc["nodes"]["1,2,3"]["R"])
                else:
                    for r in d["records3"]:
                        a, x, dd = r["toks"]
                        if r["split"] == 1:
                            na[a].add(r["L"])
                        elif r["split"] == 2:
                            nd[dd].add(r["R"])
                if not na or not nd:
                    continue
                per_a.append(mean([len(v) for v in na.values()])); per_d.append(mean([len(v) for v in nd.values()]))
                tot_a.append(len(set().union(*na.values()))); tot_d.append(len(set().union(*nd.values())))
                shared_a.append(len(set.intersection(*na.values()))); shared_d.append(len(set.intersection(*nd.values())))
            if per_a:
                res["naming"].setdefault(c, {}).setdefault(k, {})[src] = {"per_a": mean(per_a), "per_d": mean(per_d), "tot_a": mean(tot_a), "tot_d": mean(tot_d), "shared_a": mean(shared_a), "shared_d": mean(shared_d), "n": len(per_a)}
                L.append("    %-8s set %-2d %-15s (n=%d) distinct names per a-word %.1f, per d-word %.1f | distinct over all a-words %.1f, d-words %.1f | names shared by ALL 3 a-words %.1f, all 3 d-words %.1f" % (
                    c, k, src, len(per_a), mean(per_a), mean(per_d), mean(tot_a), mean(tot_d), mean(shared_a), mean(shared_d)))
open("%s/summary.txt" % R34, "w", encoding="utf-8").write("\n".join(L) + "\n")
json.dump(res, open("%s/summary.json" % R34, "w", encoding="utf-8"), default=float)
print("\n".join(L))

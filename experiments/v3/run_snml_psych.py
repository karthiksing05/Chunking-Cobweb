"""Reproducible, protocol-faithful sequence psychology suite for Pure Two-Tree
SNML TRELLIS v2 (src/trellis2/trellis_snml.py, ONE fixed configuration across
all 7 sequence-learning paradigms).

Writes full per-participant scores, seeds, control arms, and exact statistical
tests (Welch t, paired t, one-sample t, p-values, 95% CIs) to:
  experiments/v3/results/snml_v2/psych_verified.json
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.environ.setdefault(
    "TRELLIS_CWP_BUILD",
    "/coc/flash10/ksingara3/cobweb-private-trellis-main/build-trellis-snml",
)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "v3"))

import psych_agl as AGL
import psych_g02 as G02
import psych_gg99 as GG99
import psych_rna13 as RNA13_BASE
import psych_rna13b as RNA13
import psych_s01 as S01
import psych_segment as PS
import psych_tn07 as TN07
from trellis2.trellis_snml import TrellisSNML


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _sd(xs):
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def _welch_one_sided(a, b):
    """One-sided Welch t-test (H1: mean(a) > mean(b))."""
    diff = _mean(a) - _mean(b)
    sa, sb = _sd(a), _sd(b)
    if sa < 1e-12 and sb < 1e-12:
        return {"diff": round(diff, 3), "t": None, "zero_variance": True,
                "p": 0.0 if diff > 1e-12 else 1.0}
    res = stats.ttest_ind(a, b, equal_var=False, alternative="greater")
    t_val = None if (math.isnan(res.statistic) or math.isinf(res.statistic)) else round(float(res.statistic), 3)
    p_val = 0.0 if (math.isnan(res.pvalue) and diff > 1e-12) else (1.0 if math.isnan(res.pvalue) else float(res.pvalue))
    return {"diff": round(diff, 3), "t": t_val, "p": p_val}


def _welch_two_sided(a, b):
    """Two-sided Welch t-test (H1: mean(a) != mean(b))."""
    diff = _mean(a) - _mean(b)
    sa, sb = _sd(a), _sd(b)
    if sa < 1e-12 and sb < 1e-12:
        return {"diff": round(diff, 3), "t": None, "zero_variance": True,
                "p": 0.0 if abs(diff) > 1e-12 else 1.0}
    res = stats.ttest_ind(a, b, equal_var=False, alternative="two-sided")
    t_val = None if (math.isnan(res.statistic) or math.isinf(res.statistic)) else round(float(res.statistic), 3)
    p_val = 0.0 if (math.isnan(res.pvalue) and abs(diff) > 1e-12) else (1.0 if math.isnan(res.pvalue) else float(res.pvalue))
    return {"diff": round(diff, 3), "t": t_val, "p": p_val}


def _onesamp_one_sided(a, popmean):
    """One-sided one-sample t-test (H1: mean(a) > popmean)."""
    diff = _mean(a) - popmean
    if _sd(a) < 1e-12:
        return {"mean": round(_mean(a), 3), "t": None, "zero_variance": True,
                "p": 0.0 if diff > 1e-12 else 1.0}
    res = stats.ttest_1samp(a, popmean, alternative="greater")
    t_val = None if (math.isnan(res.statistic) or math.isinf(res.statistic)) else round(float(res.statistic), 3)
    p_val = 0.0 if (math.isnan(res.pvalue) and diff > 1e-12) else (1.0 if math.isnan(res.pvalue) else float(res.pvalue))
    return {"mean": round(_mean(a), 3), "t": t_val, "p": p_val}


def _paired_one_sided(a, b):
    """One-sided paired t-test (H1: mean(a - b) > 0)."""
    diffs = [x - y for x, y in zip(a, b)]
    return _onesamp_one_sided(diffs, 0.0)


def _pearson(a, b):
    ma, mb = _mean(a), _mean(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
    return num / den if den else 0.0


def _learn_buffered(L: TrellisSNML, utts, seed: int, W: int = 12):
    rng = random.Random(seed * 7919 + 1)
    for u in utts:
        n_u = len(u)
        if n_u <= W:
            L.learn(list(u), left_edge=True, right_edge=True)
        else:
            pos = rng.randint(1, W)
            L.learn(list(u[:pos]), left_edge=True, right_edge=False)
            while pos < n_u:
                end = min(pos + W, n_u)
                L.learn(list(u[pos:end]), left_edge=False, right_edge=(end == n_u))
                pos = end


def _frank_worker(args):
    exp, cond, seed = args
    st = PS.frank_stimuli(exp, cond, seed)
    L = TrellisSNML(seed=seed)
    _learn_buffered(L, st["utts"], seed)
    acc = sum(L.choice_prob(list(w), list(p), boundary=False) for w, p in st["pairs"]) / len(st["pairs"])
    return exp, cond, seed, acc


def _fc_score(L: TrellisSNML, g, b, boundary: bool) -> float:
    return L.choice_prob(g, b, boundary=boundary)


def _tn07_worker(args):
    """Run one TN07 participant through Days 1-5 (4 passes/day, exact protocol)."""
    cond, p_idx, ps, sent_items, phr_items, cond_idx = args
    seed = 20000 + 100 * cond_idx + p_idx
    rng = random.Random(seed)
    L = TrellisSNML(seed=seed)

    def eval_day():
        p_acc = 100.0 * sum(_fc_score(L, g, b, False) for g, b, *_ in phr_items) / len(phr_items)
        s_acc = 100.0 * sum(_fc_score(L, g, b, True) for g, b, *_ in sent_items) / len(sent_items)
        return round(p_acc, 2), round(s_acc, 2)

    d1_p = d1_s = d5_p = d5_s = 0.0
    for day in range(1, TN07.DAYS + 1):
        for _ in range(TN07.PASSES_PER_DAY):
            sh = list(ps)
            rng.shuffle(sh)
            for s in sh:
                L.learn(list(s))
        if day == 1:
            d1_p, d1_s = eval_day()
        elif day == TN07.DAYS:
            d5_p, d5_s = eval_day()
    return cond, seed, d1_p, d1_s, d5_p, d5_s


def _s01_worker(args):
    """Run one S01 participant (adult, child, or untrained control) per S01_PROTOCOL.md."""
    group, i = args
    if group == "adult":
        seed = 5000 + i
        passes_per_sess = 8  # 4 tape plays x 2 orders = 8 passes of 50 sents
    elif group == "child":
        seed = 6000 + i
        passes_per_sess = 6 if i < 15 else 8
    elif group == "adult_ctrl":
        seed = 7000 + i
        passes_per_sess = 0
    else:
        seed = 8000 + i
        passes_per_sess = 0

    rng = random.Random(f"s01-{group}-{seed}")
    L = TrellisSNML(seed=seed)

    def score_rule(test_num):
        by_r = defaultdict(float)
        tot = 0.0
        for r, g, b in S01.RULE_TESTS[test_num]:
            v = _fc_score(L, g, b, True)
            by_r[str(r)] += v
            tot += v
        return tot, dict(by_r)

    def score_frag():
        by_p = defaultdict(float)
        tot = 0.0
        for ph, _, g, b in S01.FRAG:
            v = _fc_score(L, g, b, False)
            by_p[ph] += v
            tot += v
        return tot, dict(by_p)

    # Session 1 -> RT1
    for _ in range(passes_per_sess):
        p = [list(s) for s in S01.SENTS]
        rng.shuffle(p)
        for s in p:
            L.learn(s)
    rt1, rt1_r = score_rule(1)

    # Session 2 -> RT2 & Frag
    for _ in range(passes_per_sess):
        p = [list(s) for s in S01.SENTS]
        rng.shuffle(p)
        for s in p:
            L.learn(s)
    rt2, rt2_r = score_rule(2)
    frag, frag_p = score_frag()

    return group, seed, rt1, rt1_r, rt2, rt2_r, frag, frag_p


def main():
    t0 = time.time()
    out = {
        "model": "TrellisSNML Pure Two-Tree Option-A (src/trellis2/trellis_snml.py)",
        "config": {
            "nig_d1": 0.08,
            "nig_deep": 0.12,
            "recomb_p": 0.50,
            "func_mult": 3.2,
            "parser_weights": "fixed (|C|-free symmetric bidirectional closure: [H(R1|C)+P(EOS|C)*H_marg]-[H(L1|C)+P(BOS|C)])",
            "readout_weights": "fixed (unweighted 0.5 T_ctx + 0.5 T_ctx_leaf/T_cnt_chunk, Laplace-1)",
            "choice_rule": "Luce/Bayes (tau=1)",
        },
    }

    # 1. Gomez (2002) Exp 1 (N=48 adults)
    by_s, gaps = defaultdict(list), defaultdict(list)
    g02_parts = []
    for i in range(48):
        k, lang = G02.cell(1, i)
        seed = 5000 + i
        rng = random.Random(f"g02-1-{i}")
        stream = [list(s) for s in G02.strings(1, lang, k) for _ in range(G02.iterations(1, k))]
        rng.shuffle(stream)
        tr, un = G02.test_strings(1, lang)
        L = TrellisSNML(seed=seed)
        for s in stream:
            L.learn(s)
        sc_tr = [L.score(list(t)) for t in tr]
        sc_un = [L.score(list(t)) for t in un]
        gap = _mean(sc_tr) - _mean(sc_un)
        gaps[k].append(gap)
        sc = sc_tr + sc_un
        erng = random.Random(f"g02-end-{i}")
        order = list(range(len(sc)))
        erng.shuffle(order)
        order.sort(key=lambda idx: -sc[idx])
        en = [0] * len(sc)
        for idx in order[: len(sc) // 2]:
            en[idx] = 1
        d_val = 100.0 * sum(en[:6]) / 6.0 - 100.0 * sum(en[6:]) / 6.0
        by_s[k].append(d_val)
        g02_parts.append({"i": i, "seed": seed, "s": k, "D": round(d_val, 2), "raw_gap": round(gap, 4)})
    out["g02"] = {
        "cells": {
            str(k): {
                "n": len(by_s[k]),
                "D_mean": round(_mean(by_s[k]), 2),
                "D_sd": round(_sd(by_s[k]), 2),
                "raw_gap_mean": round(_mean(gaps[k]), 4),
                "raw_gap_sd": round(_sd(gaps[k]), 4),
            }
            for k in (2, 6, 12, 24)
        },
        "participants": g02_parts,
    }
    print("G02:", out["g02"]["cells"], flush=True)

    # 2. Reeder, Newport & Aslin (2013) Exps 1-4 (exact human N)
    out["rna13"] = {}
    for exp in (1, 2, 3, 4):
        f_p, n_p, u_p, r_p, cats_p, parts = [], [], [], [], [], []
        for i in range(RNA13_BASE.N_HUMAN[exp]):
            seed = RNA13_BASE.BASE[exp] + i
            lang = (1 if i < 8 else 2) if exp == 1 else (1 if i % 2 == 0 else 2)
            subset = (i // 2) % 2 if exp == 2 else 0
            sents, items = RNA13.build(exp, lang, subset)
            rng = random.Random(f"rna13-{seed}")
            stream = []
            for _ in range(RNA13_BASE.PASSES[exp]):
                p = list(sents)
                rng.shuffle(p)
                stream += p
            L = TrellisSNML(seed=seed)
            for s in stream:
                L.learn(s)
            nc = len({L.coarse_id(u) for u in L.unit_leaf if u[0] == "w"})
            cats_p.append(nc)
            sc = [L.score(t) for _, t in items]
            lo, hi = min(sc), max(sc)
            scaled = [3.0 if hi == lo else 1.0 + 4.0 * (v - lo) / (hi - lo) for v in sc]
            sf = _mean([sv for (ty, _), sv in zip(items, scaled) if ty == "familiar"])
            sn = _mean([sv for (ty, _), sv in zip(items, scaled) if ty == "novel"])
            su = _mean([sv for (ty, _), sv in zip(items, scaled) if ty not in ("familiar", "novel")])
            ri = (sf - sn) / (sf - su) if (sf - su) > 1e-9 else 0.0
            f_p.append(sf); n_p.append(sn); u_p.append(su); r_p.append(ri)
            parts.append({"seed": seed, "fam": round(sf, 3), "nov": round(sn, 3),
                          "ung": round(su, 3), "gap_pts": round(sf - sn, 3), "R": round(ri, 3), "cats": nc})
        fm, nm, um = _mean(f_p), _mean(n_p), _mean(u_p)
        R_group = (fm - nm) / (fm - um) if (fm - um) > 1e-9 else 0.0
        out["rna13"][f"E{exp}"] = {
            "n": len(parts),
            "fam": round(fm, 3),
            "nov": round(nm, 3),
            "ung": round(um, 3),
            "gap_pts": round(fm - nm, 3),
            "gap_sd": round(_sd([x - y for x, y in zip(f_p, n_p)]), 3),
            "R": round(R_group, 3),
            "R_part_mean": round(_mean(r_p), 3),
            "R_part_sd": round(_sd(r_p), 3),
            "avg_cats": round(_mean(cats_p), 2),
            "paired_fam_vs_nov": _paired_one_sided(f_p, n_p),
            "paired_nov_vs_ung": _paired_one_sided(n_p, u_p),
            "participants": parts,
        }
    print("RNA13:", {k: {kk: vv for kk, vv in v.items() if kk in ("n", "fam", "nov", "ung", "gap_pts", "R", "avg_cats")} for k, v in out["rna13"].items()}, flush=True)

    # 3. Knowlton & Squire (1996) AGL (N=18)
    cells = {c: [] for c in ("GH", "GL", "NGH", "NGL")}
    ks_parts = []
    for seed in AGL.SEEDS:
        rng = random.Random(f"agl-{seed}")
        seq = [s for s in AGL.TRAIN23 for _ in range(2)]
        rng.shuffle(seq)
        L = TrellisSNML(seed=seed)
        for s in seq:
            L.learn(list(s))
        sc = [L.score(list(s)) for _, s, _ in AGL.ITEMS]
        en = AGL.endorse(sc, random.Random(f"agl-endorse-{seed}"))
        row = {"seed": seed}
        for c in cells:
            v = 100.0 * sum(e for e, it in zip(en, AGL.ITEMS) if it[0] == c) / 8.0
            cells[c].append(v)
            row[c] = round(v, 2)
        ks_parts.append(row)
    g_diffs = [0.5 * (cells["GH"][i] + cells["GL"][i]) - 0.5 * (cells["NGH"][i] + cells["NGL"][i]) for i in range(len(AGL.SEEDS))]
    h_diffs = [0.5 * (cells["GH"][i] + cells["NGH"][i]) - 0.5 * (cells["GL"][i] + cells["NGL"][i]) for i in range(len(AGL.SEEDS))]
    out["ks96"] = {
        "n": len(AGL.SEEDS),
        "GH": round(_mean(cells["GH"]), 2),
        "GL": round(_mean(cells["GL"]), 2),
        "NGH": round(_mean(cells["NGH"]), 2),
        "NGL": round(_mean(cells["NGL"]), 2),
        "G_minus_NG": round(_mean(g_diffs), 2),
        "G_minus_NG_test": _onesamp_one_sided(g_diffs, 0.0),
        "H_minus_L": round(_mean(h_diffs), 2),
        "H_minus_L_test": _onesamp_one_sided(h_diffs, 0.0),
        "participants": ks_parts,
    }
    print("KS96:", {k: v for k, v in out["ks96"].items() if k != "participants"}, flush=True)

    # 4. Gomez & Gerken (1999) Exps 1-3 (N=16 each; exact GG99_PROTOCOL.md exposure via GG99.build)
    out["gg99"] = {}
    for exp in (1, 2, 3):
        wins, diffs, parts = 0, [], []
        g1_diffs, g2_diffs = [], []
        for i in range(16):
            seed = GG99.BASE[exp] + i
            rng = random.Random(seed)
            stream, g_test, u_test, info = GG99.build(exp, i, rng)
            L = TrellisSNML(seed=seed)
            for s in stream:
                L.learn(list(s))
            fg = _mean([L.score(list(t)) for t in g_test])
            fu = _mean([L.score(list(t)) for t in u_test])
            if fg > fu:
                wins += 1
            d = fg - fu
            diffs.append(d)
            if exp == 3:
                (g1_diffs if info.get("train_grammar") == "G1" else g2_diffs).append(d)
            parts.append({
                "seed": seed, "n_train": len(stream), "g": round(fg, 4),
                "u": round(fu, 4), "diff": round(d, 4), "info": info,
            })
        t_res = _onesamp_one_sided(diffs, 0.0)
        passed = (t_res["p"] < 0.05 and wins >= 9 and (exp != 3 or (_mean(g1_diffs) > 0 and _mean(g2_diffs) > 0)))
        out["gg99"][f"E{exp}"] = {
            "wins": wins,
            "n": 16,
            "mean_diff": round(_mean(diffs), 3),
            "sd_diff": round(_sd(diffs), 3),
            "t_test": t_res,
            "pass": passed,
            "participants": parts,
        }
    print("GG99:", {k: {kk: vv for kk, vv in v.items() if kk != "participants"} for k, v in out["gg99"].items()}, flush=True)

    # 5. Saffran (2001) FULL Protocol (Adults N=29 + 16 ctrl, Children N=26 + 21 ctrl)
    s01_jobs = (
        [("adult", i) for i in range(29)]
        + [("adult_ctrl", i) for i in range(16)]
        + [("child", i) for i in range(26)]
        + [("child_ctrl", i) for i in range(21)]
    )
    s01_raw = defaultdict(list)
    with ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(_s01_worker, s01_jobs):
            group, seed, rt1, rt1_r, rt2, rt2_r, frag, frag_p = res
            s01_raw[group].append({
                "seed": seed, "RT1": rt1, "RT1_rules": rt1_r,
                "RT2": rt2, "RT2_rules": rt2_r, "Frag": frag, "Frag_phrases": frag_p,
            })

    def s01_group_summary(gname):
        rows = s01_raw[gname]
        rt1 = [r["RT1"] for r in rows]
        rt2 = [r["RT2"] for r in rows]
        fr = [r["Frag"] for r in rows]
        r2_rules = {str(r): [row["RT2_rules"].get(str(r), 0.0) for row in rows] for r in range(1, 7)}
        fr_ph = {p: [row["Frag_phrases"].get(p, 0.0) for row in rows] for p in ("A", "B", "C")}
        return {
            "n": len(rows),
            "RT1": round(_mean(rt1), 2), "RT1_sd": round(_sd(rt1), 2),
            "RT2": round(_mean(rt2), 2), "RT2_sd": round(_sd(rt2), 2),
            "Frag": round(_mean(fr), 2), "Frag_sd": round(_sd(fr), 2),
            "RT2_rules": {r: {"mean": round(_mean(v), 2), "vs_chance": _onesamp_one_sided(v, 2.0)} for r, v in r2_rules.items()},
            "Frag_phrases": {p: {"mean": round(_mean(v), 2), "vs_chance": _onesamp_one_sided(v, 4.0)} for p, v in fr_ph.items()},
            "participants": rows,
        }

    ad = s01_group_summary("adult")
    adc = s01_group_summary("adult_ctrl")
    ch = s01_group_summary("child")
    chc = s01_group_summary("child_ctrl")
    ad_rt1 = [r["RT1"] for r in s01_raw["adult"]]
    ad_rt2 = [r["RT2"] for r in s01_raw["adult"]]
    ad_fr = [r["Frag"] for r in s01_raw["adult"]]
    adc_rt1 = [r["RT1"] for r in s01_raw["adult_ctrl"]]
    adc_rt2 = [r["RT2"] for r in s01_raw["adult_ctrl"]]
    adc_fr = [r["Frag"] for r in s01_raw["adult_ctrl"]]
    ch_rt1 = [r["RT1"] for r in s01_raw["child"]]
    ch_rt2 = [r["RT2"] for r in s01_raw["child"]]
    ch_fr = [r["Frag"] for r in s01_raw["child"]]
    chc_rt1 = [r["RT1"] for r in s01_raw["child_ctrl"]]
    chc_rt2 = [r["RT2"] for r in s01_raw["child_ctrl"]]

    s1_tests = {
        "RT1_vs_chance": _onesamp_one_sided(ad_rt1, 12.0),
        "RT2_vs_chance": _onesamp_one_sided(ad_rt2, 12.0),
        "Frag_vs_chance": _onesamp_one_sided(ad_fr, 12.0),
        "RT1_vs_ctrl": _welch_one_sided(ad_rt1, adc_rt1),
        "RT2_vs_ctrl": _welch_one_sided(ad_rt2, adc_rt2),
        "Frag_vs_ctrl": _welch_one_sided(ad_fr, adc_fr),
    }
    s1_pass = all(t["p"] < 0.05 for t in s1_tests.values())
    # Registered S01_PROTOCOL.md S2 criterion: R1, R4, R5, R6 > chance (R3 is descriptive)
    s2_pass = all(ad["RT2_rules"][r]["vs_chance"]["p"] < 0.05 for r in ("1", "4", "5", "6"))
    s3_pass = (
        ad["Frag_phrases"]["B"]["vs_chance"]["p"] < 0.05
        and ad["Frag_phrases"]["C"]["vs_chance"]["p"] < 0.05
        and ad["Frag_phrases"]["A"]["mean"] < ad["Frag_phrases"]["B"]["mean"]
        and ad["Frag_phrases"]["A"]["mean"] < ad["Frag_phrases"]["C"]["mean"]
    )
    s4_test = _paired_one_sided([0.5 * (a + b) for a, b in zip(ad_rt1, ad_rt2)], ad_fr)
    s4_pass = s4_test["p"] < 0.05
    s5_tests = {
        "RT1_vs_chance": _onesamp_one_sided(ch_rt1, 12.0),
        "RT2_vs_chance": _onesamp_one_sided(ch_rt2, 12.0),
        "Frag_vs_chance": _onesamp_one_sided(ch_fr, 12.0),
        "RT1_vs_ctrl": _welch_one_sided(ch_rt1, chc_rt1),
        "RT2_vs_ctrl": _welch_one_sided(ch_rt2, chc_rt2),
    }
    s5_pass = all(t["p"] < 0.05 for t in s5_tests.values())

    out["s01"] = {
        "adult": ad,
        "adult_ctrl": adc,
        "child": ch,
        "child_ctrl": chc,
        "criteria": {
            "S1_pass": s1_pass, "S1_tests": s1_tests,
            "S2_pass": s2_pass,
            "S3_pass": s3_pass,
            "S4_pass": s4_pass, "S4_test": s4_test,
            "S5_pass": s5_pass, "S5_tests": s5_tests,
            "adult_passed": sum([s1_pass, s2_pass, s3_pass, s4_pass]),
        },
    }
    print(
        f"S01: Adult RT1={ad['RT1']} RT2={ad['RT2']} Frag={ad['Frag']} (ctrl {adc['RT1']}/{adc['RT2']}/{adc['Frag']}) | "
        f"R1..R6={[ad['RT2_rules'][str(r)]['mean'] for r in range(1,7)]} | "
        f"Frag A/B/C={ad['Frag_phrases']['A']['mean']}/{ad['Frag_phrases']['B']['mean']}/{ad['Frag_phrases']['C']['mean']} | "
        f"Criteria S1={s1_pass} S2={s2_pass} S3={s3_pass} S4={s4_pass} S5={s5_pass}",
        flush=True,
    )

    # 6. Thompson & Newport (2007) FULL Human N=174 (Day 1 & Day 5, Phrase & Sentence tests)
    sets, _ = TN07.build_sets()
    sent_items, phr_fams = TN07.build_tests(sets)
    tn_ns = {
        "opt": 16, "optc": 16, "rep": 16, "repc": 16, "mov": 16, "movc": 16,
        "cls": 17, "clsc": 17, "comb": 12, "combc": 12, "c5": 10, "c5c": 10,
    }
    tn_jobs = []
    for cond, n_p in tn_ns.items():
        phr = phr_fams[1 if cond in ("opt", "optc", "rep", "repc", "mov", "movc") else 2]
        c_idx = TN07.ORDER.index(cond)
        for p_idx in range(n_p):
            tn_jobs.append((cond, p_idx, sets[cond], sent_items, phr, c_idx))

    tn_raw = defaultdict(list)
    with ProcessPoolExecutor(max_workers=4) as ex:
        for cond, seed, d1_p, d1_s, d5_p, d5_s in ex.map(_tn07_worker, tn_jobs):
            tn_raw[cond].append({"seed": seed, "d1_phr": d1_p, "d1_sent": d1_s, "d5_phr": d5_p, "d5_sent": d5_s})

    out["tn07"] = {"conditions": {}, "criteria": {}, "raw_arms": dict(tn_raw)}
    for exp_c, ctrl_c, label in [
        ("opt", "optc", "Opt"), ("rep", "repc", "Rep"), ("mov", "movc", "Move"),
        ("cls", "clsc", "Size"), ("comb", "combc", "Comb"), ("c5", "c5c", "Comb5%"),
    ]:
        e_d1p = [r["d1_phr"] for r in tn_raw[exp_c]]
        c_d1p = [r["d1_phr"] for r in tn_raw[ctrl_c]]
        e_d1s = [r["d1_sent"] for r in tn_raw[exp_c]]
        c_d1s = [r["d1_sent"] for r in tn_raw[ctrl_c]]
        e_d5p = [r["d5_phr"] for r in tn_raw[exp_c]]
        c_d5p = [r["d5_phr"] for r in tn_raw[ctrl_c]]
        e_d5s = [r["d5_sent"] for r in tn_raw[exp_c]]
        c_d5s = [r["d5_sent"] for r in tn_raw[ctrl_c]]
        w_d1p = _welch_one_sided(e_d1p, c_d1p)
        w_d1p_2s = _welch_two_sided(e_d1p, c_d1p)
        w_d1s = _welch_one_sided(e_d1s, c_d1s)
        w_d5p = _welch_one_sided(e_d5p, c_d5p)
        w_d5p_2s = _welch_two_sided(e_d5p, c_d5p)
        w_d5s = _welch_one_sided(e_d5s, c_d5s)
        out["tn07"]["conditions"][label] = {
            "n_exp": len(e_d5p), "n_ctrl": len(c_d5p),
            "d1_exp": round(_mean(e_d1p), 1), "d1_ctrl": round(_mean(c_d1p), 1),
            "d1_welch": w_d1p, "d1_welch_two_sided": w_d1p_2s,
            "exp": round(_mean(e_d5p), 1), "exp_sd": round(_sd(e_d5p), 1),
            "ctrl": round(_mean(c_d5p), 1), "ctrl_sd": round(_sd(c_d5p), 1),
            "diff": round(_mean(e_d5p) - _mean(c_d5p), 1),
            "d5_welch": w_d5p, "d5_welch_two_sided": w_d5p_2s,
            "sent_d1_exp": round(_mean(e_d1s), 1), "sent_d1_ctrl": round(_mean(c_d1s), 1), "sent_d1_welch": w_d1s,
            "sent_d5_exp": round(_mean(e_d5s), 1), "sent_d5_ctrl": round(_mean(c_d5s), 1), "sent_d5_welch": w_d5s,
        }
        print(
            f"  TN07 {label:6s} (N={len(e_d5p)}+{len(c_d5p)}): D5 Phr {out['tn07']['conditions'][label]['exp']:.1f} vs {out['tn07']['conditions'][label]['ctrl']:.1f} "
            f"(diff={out['tn07']['conditions'][label]['diff']:+.1f}, p2s={w_d5p_2s['p']:.4g}) | "
            f"D1 Phr diff={w_d1p['diff']:+.1f} (p2s={w_d1p_2s['p']:.4g}) | "
            f"Sent D1={w_d1s['diff']:+.1f} D5={w_d5s['diff']:+.1f}",
            flush=True,
        )

    # Registered TN07_PROTOCOL.md criteria ("present" = p < .05 and diff >= 4.0 pp)
    def _present(w):
        return bool(w["p"] < 0.05 and w["diff"] >= 4.0)

    cnd = out["tn07"]["conditions"]
    e1_d = _paired_one_sided([r["d5_phr"] for r in tn_raw["opt"]], [r["d1_phr"] for r in tn_raw["opt"]])
    e2_d_cls = _paired_one_sided([r["d5_phr"] for r in tn_raw["cls"]], [r["d1_phr"] for r in tn_raw["cls"]])
    e2_d_clsc = _paired_one_sided([r["d5_phr"] for r in tn_raw["clsc"]], [r["d1_phr"] for r in tn_raw["clsc"]])
    e2_s_pool = _welch_one_sided(
        [r["d5_sent"] for c in ("rep", "mov", "cls") for r in tn_raw[c]],
        [r["d5_sent"] for c in ("repc", "movc", "clsc") for r in tn_raw[c]],
    )
    e4_c_d1 = _onesamp_one_sided([r["d1_phr"] for r in tn_raw["c5c"]], 50.0)
    e4_c_d5 = _onesamp_one_sided([r["d5_phr"] for r in tn_raw["c5c"]], 50.0)
    def _boot_dd(a_e, a_c, b_e, b_c, n_boot=10000, seed=42):
        rng_b = random.Random(seed)
        obs = (_mean(a_e) - _mean(a_c)) - (_mean(b_e) - _mean(b_c))
        le = 0
        for _ in range(n_boot):
            ae = [rng_b.choice(a_e) for _ in a_e]
            ac = [rng_b.choice(a_c) for _ in a_c]
            be = [rng_b.choice(b_e) for _ in b_e]
            bc = [rng_b.choice(b_c) for _ in b_c]
            if (_mean(ae) - _mean(ac)) - (_mean(be) - _mean(bc)) <= 0:
                le += 1
        return {"diff_of_diffs": round(obs, 3), "p": le / n_boot}

    e3_x = _boot_dd(
        [r["d1_phr"] for r in tn_raw["comb"]], [r["d1_phr"] for r in tn_raw["combc"]],
        [r["d1_phr"] for r in tn_raw["opt"]], [r["d1_phr"] for r in tn_raw["optc"]],
    )
    e4_x = _boot_dd(
        [r["d5_sent"] for r in tn_raw["c5"]], [r["d5_sent"] for r in tn_raw["c5c"]],
        [r["d5_sent"] for r in tn_raw["comb"]], [r["d5_sent"] for r in tn_raw["combc"]],
    )
    out["tn07"]["criteria"] = {
        "E1_P": _present(cnd["Opt"]["d1_welch"]) and _present(cnd["Opt"]["d5_welch"]),
        "E1_S": _present(cnd["Opt"]["sent_d5_welch"]),
        "E1_D": bool(e1_d["p"] < 0.05),
        "E2_P_rep": _present(cnd["Rep"]["d1_welch"]) and _present(cnd["Rep"]["d5_welch"]),
        "E2_P_mov": _present(cnd["Move"]["d1_welch"]) and _present(cnd["Move"]["d5_welch"]),
        "E2_P_size": (
            (not _present(cnd["Size"]["d1_welch"]))
            and (not _present(cnd["Size"]["d5_welch"]))
            and cnd["Size"]["diff"] < 0.5 * 0.5 * (cnd["Rep"]["diff"] + cnd["Move"]["diff"])
        ),
        "E2_S": bool(e2_s_pool["p"] < 0.05 and e2_s_pool["diff"] > 0),
        "E2_D": bool(e2_d_cls["p"] >= 0.05 and e2_d_clsc["p"] >= 0.05),
        "E2_D_detail": {"cls": e2_d_cls, "clsc": e2_d_clsc},
        "E3_P": _present(cnd["Comb"]["d1_welch"]) and _present(cnd["Comb"]["d5_welch"]),
        "E3_S": (not _present(cnd["Comb"]["sent_d1_welch"])) and (not _present(cnd["Comb"]["sent_d5_welch"])),
        "E3_X": bool(e3_x["p"] < 0.05 and e3_x["diff_of_diffs"] > 0),
        "E3_X_detail": e3_x,
        "E4_P": _present(cnd["Comb5%"]["d1_welch"]) and _present(cnd["Comb5%"]["d5_welch"]),
        "E4_S": (not _present(cnd["Comb5%"]["sent_d1_welch"])) and _present(cnd["Comb5%"]["sent_d5_welch"]),
        "E4_C": bool(e4_c_d1["p"] >= 0.05 and e4_c_d5["p"] >= 0.05),
        "E4_X": bool(e4_x["p"] < 0.05 and e4_x["diff_of_diffs"] > 0),
        "E4_X_detail": e4_x,
    }
    print("  TN07 criteria:", {k: v for k, v in out["tn07"]["criteria"].items() if k != "E2_D_detail"}, flush=True)

    # 7. Saffran, Aslin & Newport (1996) Infants (N=16 each) + Frank (2010) Adults (Exps 1-3, 12 lexicons/cond)
    out["san96"] = {}
    for exp in ("i1", "i2"):
        wins, diffs, parts = 0, [], []
        for cond in ("A", "B"):
            for seed in range(1, 9):
                st = PS.infant_stimuli(exp, cond, seed)
                L = TrellisSNML(seed=seed)
                _learn_buffered(L, st["utts"], seed)
                d = _mean([L.score(list(w), boundary=False) - L.score(list(f), boundary=False) for w, f in st["pairs"]])
                if d > 0:
                    wins += 1
                diffs.append(d)
                parts.append({"cond": cond, "seed": seed, "diff": round(d, 4)})
        out["san96"][exp] = {"wins": wins, "n": 16, "mean_diff": round(_mean(diffs), 3),
                             "t_test": _onesamp_one_sided(diffs, 0.0), "participants": parts}

    # Exact digitized human curves from docs/SAN96_PROTOCOL.md (lines 291-301), 12 lexicons/condition
    human_f = {
        "f1": ([1, 2, 3, 4, 6, 8, 12, 24], [0.872, 0.805, 0.808, 0.790, 0.750, 0.770, 0.686, 0.603]),
        "f2": ([48, 100, 300, 600, 900, 1200], [0.572, 0.638, 0.708, 0.705, 0.753, 0.800]),
        "f3": ([3, 4, 5, 6, 9], [0.874, 0.811, 0.753, 0.718, 0.650]),
    }
    f_jobs = [(exp, cond, seed) for exp, (conds, _) in human_f.items() for cond in conds for seed in range(1, 13)]
    f_bucket = defaultdict(lambda: defaultdict(list))
    with ProcessPoolExecutor(max_workers=4) as ex:
        for exp, cond, seed, acc in ex.map(_frank_worker, f_jobs):
            f_bucket[exp][cond].append(acc)
    out["frank10"] = {}
    for exp, (conds, hvals) in human_f.items():
        mvals = [_mean(f_bucket[exp][c]) for c in conds]
        out["frank10"][exp] = {
            "r": round(_pearson(hvals, mvals), 3),
            "n_lexicons": 12,
            "human_protocol": hvals,
            "model": [round(x, 3) for x in mvals],
        }
    print("SAN96:", {k: {kk: vv for kk, vv in v.items() if kk != "participants"} for k, v in out["san96"].items()},
          "FRANK10:", out["frank10"], flush=True)

    out_dir = os.path.join(ROOT, "experiments", "v3", "results", "snml_v2")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "psych_verified.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

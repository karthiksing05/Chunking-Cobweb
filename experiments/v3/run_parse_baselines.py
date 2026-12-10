"""Compute exact unsupervised parse baselines (Backward TP, Forward TP, PMI,
Random binary), paired comparisons (Full vs. RB/BTP, P2-off vs. Full/BTP,
Fresh12 vs. Prior18 Welch tests), and T_cnt noun-left-head leakage audit on
Fresh12 G1.

Does NOT modify trellis_snml.py. Writes:
  experiments/v3/results/snml_v2/parse_baselines.json
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
from collections import Counter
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
sys.path.insert(0, os.path.join(ROOT, "experiments", "v3", "diag"))

import r230_grammar as G1
import r234_grammar2 as G2
from trellis2.trellis_snml import TrellisSNML

SPLITS = {
    "fresh12": [2003, 2011, 2017, 2027, 2029, 2039, 2053, 2063, 2069, 2081, 2083, 2087],
    "prior18": [
        641, 643, 647, 653, 659, 661,
        701, 709, 719, 727, 733, 739,
        809, 811, 821, 823, 827, 829,
    ],
}


def mean_ci(xs):
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return round(m, 4), 0.0
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
    t_crit = float(stats.t.ppf(0.975, len(xs) - 1))
    return round(m, 4), round(t_crit * sd / math.sqrt(len(xs)), 4)


def paired_ci(xs, ys):
    ds = [a - b for a, b in zip(xs, ys)]
    m, ci = mean_ci(ds)
    wins = sum(1 for d in ds if d > 0)
    return {"mean": m, "ci95": ci, "wins": f"{wins}/{len(ds)}"}


def g1_gold(s):
    n = len(s)
    spans = set()
    _, _, i = G1._parse_np(s, 0)
    if i >= 2:
        spans.add((0, i))
    if n - i >= 2:
        spans.add((i, n))
    if i + 1 < n:
        nxt = i + 1
        if s[nxt] in ("to", "in"):
            if n - nxt >= 2:
                spans.add((nxt, n))
            if n - (nxt + 1) >= 2:
                spans.add((nxt + 1, n))
        elif n - nxt >= 2:
            spans.add((nxt, n))
    return {(a, b) for a, b in spans if 2 <= b - a < n}


def greedy_parse(sent, mode, uni, bi, total_tok, rng):
    """Repeatedly merge adjacent pair maximizing seam score until 2 units remain."""
    n = len(sent)
    if n <= 2:
        return set()
    units = [(i, i + 1) for i in range(n)]
    spans = set()
    while len(units) > 2:
        best_i = 0
        best_sc = -1e18
        for idx in range(len(units) - 1):
            w_l = sent[units[idx][1] - 1]
            w_r = sent[units[idx + 1][0]]
            c_lr = bi.get((w_l, w_r), 0)
            if mode == "btp":
                sc = c_lr / max(uni.get(w_r, 0), 1)
            elif mode == "ftp":
                sc = c_lr / max(uni.get(w_l, 0), 1)
            elif mode == "pmi":
                if c_lr > 0:
                    sc = math.log2(
                        (c_lr * total_tok)
                        / max(uni.get(w_l, 1) * uni.get(w_r, 1), 1)
                    )
                else:
                    sc = -1e9
            elif mode == "rand":
                sc = rng.random()
            else:
                raise ValueError(mode)
            if sc > best_sc:
                best_sc = sc
                best_i = idx
        a = units[best_i][0]
        b = units[best_i + 1][1]
        if 2 <= b - a < n:
            spans.add((a, b))
        units = units[:best_i] + [(a, b)] + units[best_i + 2:]
    return spans


def eval_baselines_seed(args):
    name, split, seed = args
    mod = G1 if name == "G1" else G2
    gfn = g1_gold if name == "G1" else G2.gold
    corp = mod.load_corpus(seed, 1000)
    uni = Counter()
    bi = Counter()
    total_tok = 0
    for s, _ in corp["train"]:
        for i, w in enumerate(s):
            uni[w] += 1
            total_tok += 1
            if i + 1 < len(s):
                bi[(w, s[i + 1])] += 1
    held = corp["held"][:500]
    res = {"name": name, "split": split, "seed": seed}
    mode_seeds = {"btp": 1, "ftp": 2, "pmi": 3, "rand": 4}
    for mode in ("btp", "ftp", "pmi", "rand"):
        rng = random.Random(seed * 31 + mode_seeds[mode])
        tp = fp = fn = 0
        for s in held:
            pred = greedy_parse(s, mode, uni, bi, total_tok, rng)
            g = gfn(s)
            tp += len(pred & g)
            fp += len(pred - g)
            fn += len(g - pred)
        rec = tp / max(tp + fn, 1)
        prec = tp / max(tp + fp, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        res[mode] = round(f1, 4)
    return res


def audit_tcnt_noun_mass(seed):
    corp = G1.load_corpus(seed, 1000)
    L = TrellisSNML(seed=seed)
    for s, _ in corp["train"]:
        L.learn(s)
    tot = 0.0
    noun_lh_tot = 0.0
    noun_lh_verb_rh = 0.0
    noun_lh_noun_rh = 0.0
    for lh, ctr in L.cnt_rh_counts.items():
        lh_pos = G1.LEX.get(lh, ("?",))[0]
        for rh, c in ctr.items():
            tot += c
            if lh_pos == "n":
                noun_lh_tot += c
                rh_pos = G1.LEX.get(rh, ("?",))[0]
                if rh_pos == "v":
                    noun_lh_verb_rh += c
                elif rh_pos == "n":
                    noun_lh_noun_rh += c
    return {
        "seed": seed,
        "total_mass": round(tot, 1),
        "noun_lh_share": round(noun_lh_tot / max(tot, 1e-9), 4),
        "noun_lh_verb_rh_share": round(noun_lh_verb_rh / max(tot, 1e-9), 4),
        "noun_lh_noun_rh_share": round(noun_lh_noun_rh / max(tot, 1e-9), 4),
    }


def main():
    base = os.path.join(ROOT, "experiments", "v3", "results", "snml_v2")
    hg = json.load(open(os.path.join(base, "heldout_g1g2.json")))
    ab = json.load(open(os.path.join(base, "ablations.json")))

    tasks = [
        (g, sp, s)
        for g in ("G1", "G2")
        for sp, seeds in SPLITS.items()
        for s in seeds
    ]
    out = {"baselines": {}, "paired": {}, "welch_fresh12_vs_prior18": {}, "tcnt_noun_audit_fresh12_g1": {}}
    with ProcessPoolExecutor(max_workers=8) as ex:
        b_rows = list(ex.map(eval_baselines_seed, tasks))
        audit_rows = list(ex.map(audit_tcnt_noun_mass, SPLITS["fresh12"]))

    for g in ("G1", "G2"):
        out["baselines"][g] = {}
        out["paired"][g] = {}
        for sp in ("fresh12", "prior18"):
            rows = [r for r in b_rows if r["name"] == g and r["split"] == sp]
            rows.sort(key=lambda r: SPLITS[sp].index(r["seed"]))
            out["baselines"][g][sp] = {
                "rows": rows,
                "summary": {m: mean_ci([r[m] for r in rows]) for m in ("btp", "ftp", "pmi", "rand")},
            }
            full_f1 = [r["parse_f1"] for r in hg[g][sp]["rows"]]
            rb_f1 = [r["rb_f1"] for r in hg[g][sp]["rows"]]
            p2_f1 = [r["parse_f1"] for r in ab["p2_off_g1g2"][g][sp]["rows"]]
            btp_f1 = [r["btp"] for r in rows]
            out["paired"][g][sp] = {
                "full_minus_rb": paired_ci(full_f1, rb_f1),
                "full_minus_btp": paired_ci(full_f1, btp_f1),
                "p2off_minus_full": paired_ci(p2_f1, full_f1),
                "p2off_minus_btp": paired_ci(p2_f1, btp_f1),
            }
        f12 = [r["parse_f1"] for r in hg[g]["fresh12"]["rows"]]
        p18 = [r["parse_f1"] for r in hg[g]["prior18"]["rows"]]
        t_stat, p_val = stats.ttest_ind(f12, p18, equal_var=False)
        out["welch_fresh12_vs_prior18"][g] = {
            "fresh12_mean": round(sum(f12) / len(f12), 4),
            "prior18_mean": round(sum(p18) / len(p18), 4),
            "diff": round(sum(f12) / len(f12) - sum(p18) / len(p18), 4),
            "welch_t": round(float(t_stat), 3),
            "welch_p": round(float(p_val), 4),
        }

    out["tcnt_noun_audit_fresh12_g1"] = {
        "rows": audit_rows,
        "mean_noun_lh_share": mean_ci([r["noun_lh_share"] for r in audit_rows]),
        "mean_noun_lh_verb_rh_share": mean_ci([r["noun_lh_verb_rh_share"] for r in audit_rows]),
        "mean_noun_lh_noun_rh_share": mean_ci([r["noun_lh_noun_rh_share"] for r in audit_rows]),
    }

    out_path = os.path.join(base, "parse_baselines.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("Wrote", out_path)
    print(json.dumps({
        "baselines_summary": {g: {sp: out["baselines"][g][sp]["summary"] for sp in ("fresh12", "prior18")} for g in ("G1", "G2")},
        "paired": out["paired"],
        "welch": out["welch_fresh12_vs_prior18"],
        "tcnt_audit": {k: v for k, v in out["tcnt_noun_audit_fresh12_g1"].items() if k != "rows"},
        "tcnt_seed_2003": audit_rows[0],
    }, indent=2))


if __name__ == "__main__":
    main()

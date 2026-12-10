"""Sensitivity sweep over the remaining architectural constants and choice temperature:
  1) NIG depth-1 cut threshold: nig_d1 in {0.04, 0.08, 0.14}
  2) NIG deeper cut threshold: nig_deep in {0.15, 0.22, 0.30}
  3) Chunk recombination probability: recomb_p in {0.0, 0.50, 0.80}
  4) Luce choice temperature on per-transition log score: tau in {0.5, 1.0, 2.0}

Saves full sweep results to:
  experiments/v3/results/snml_v2/sensitivity.json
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

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.environ.setdefault(
    "TRELLIS_CWP_BUILD",
    "/coc/flash10/ksingara3/cobweb-private-trellis-main/build-trellis-snml",
)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "v3"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "v3", "diag"))

import psych_agl as AGL
import psych_rna13 as RNA13_BASE
import psych_rna13b as RNA13
import psych_s01 as S01
import psych_segment as PS
import psych_tn07 as TN07
import r230_grammar as G1
import r234_grammar2 as G2
from run_snml_g1g2 import g1_gold
from run_snml_psych import _learn_buffered, _mean, _pearson
from trellis2.trellis_snml import TrellisSNML


def _sig_tau(d: float, tau: float) -> float:
    x = max(-30.0, min(30.0, d / tau))
    return 1.0 / (1.0 + math.exp(-x))


def _tau_tn07_worker(args):
    cond, p_idx, sents, phr, c_idx = args
    seed = 20000 + 100 * c_idx + p_idx
    rng = random.Random(seed)
    L = TrellisSNML(seed=seed)
    for _ in range(TN07.DAYS):
        for _ in range(TN07.PASSES_PER_DAY):
            sh = list(sents)
            rng.shuffle(sh)
            for s in sh:
                L.learn(list(s))
    diffs = [L.score(list(g), boundary=False) - L.score(list(b), boundary=False) for g, b, *_ in phr]
    return cond, {str(t): 100.0 * _mean([_sig_tau(d, t) for d in diffs]) for t in (0.5, 1.0, 2.0)}


def _tau_s01_worker(i: int):
    seed = 5000 + i
    rng = random.Random(f"s01-adult-{seed}")
    L = TrellisSNML(seed=seed)
    for _ in range(8):
        p = [list(s) for s in S01.SENTS]
        rng.shuffle(p)
        for s in p:
            L.learn(s)
    r1_d = [L.score(list(g), boundary=True) - L.score(list(b), boundary=True) for _, g, b in S01.RULE_TESTS[1]]
    for _ in range(8):
        p = [list(s) for s in S01.SENTS]
        rng.shuffle(p)
        for s in p:
            L.learn(s)
    r2_d = [(rule, L.score(list(g), boundary=True) - L.score(list(b), boundary=True)) for rule, g, b in S01.RULE_TESTS[2]]
    fr_d = [(ph, L.score(list(g), boundary=False) - L.score(list(b), boundary=False)) for ph, _, g, b in S01.FRAG]
    out = {}
    for t in (0.5, 1.0, 2.0):
        rt1 = sum(_sig_tau(d, t) for d in r1_d)
        rt2 = sum(_sig_tau(d, t) for _, d in r2_d)
        r3 = sum(_sig_tau(d, t) for rule, d in r2_d if rule == 3)
        frag = sum(_sig_tau(d, t) for _, d in fr_d)
        ph_s = {p: sum(_sig_tau(d, t) for ph, d in fr_d if ph == p) for p in ("A", "B", "C")}
        out[str(t)] = {"rt1": rt1, "rt2": rt2, "frag": frag, "r3": r3, **ph_s}
    return out


def _tau_f2_worker(args):
    lv, seed = args
    st = PS.frank_stimuli("f2", lv, seed)
    L = TrellisSNML(seed=seed)
    _learn_buffered(L, st["utts"], seed)
    diffs = [L.score(list(w), boundary=False) - L.score(list(f), boundary=False) for w, f in st["pairs"]]
    return lv, {str(t): _mean([_sig_tau(d, t) for d in diffs]) for t in (0.5, 1.0, 2.0)}


def eval_tau_sweep(ex: ProcessPoolExecutor):
    """Luce choice temperature sweep tau in {0.5, 1.0, 2.0} across TN07 Day-5 phrase diffs,
    Saffran (2001) adult tests, and Frank (2010) Exp 2 (12 lexicons/cond, exact SAN96_PROTOCOL.md)."""
    taus = ("0.5", "1.0", "2.0")
    out = {t: {} for t in taus}

    # 1) TN07 Day-5 phrase diffs (full N=174)
    sets, _ = TN07.build_sets()
    _, phr_fams = TN07.build_tests(sets)
    tn_ns = {
        "opt": 16, "optc": 16, "rep": 16, "repc": 16, "mov": 16, "movc": 16,
        "cls": 17, "clsc": 17, "comb": 12, "combc": 12, "c5": 10, "c5c": 10,
    }
    tn_jobs = [
        (cond, p_idx, sets[cond], phr_fams[1 if cond in ("opt", "optc", "rep", "repc", "mov", "movc") else 2], TN07.ORDER.index(cond))
        for cond, n_p in tn_ns.items() for p_idx in range(n_p)
    ]
    tn_acc = {t: defaultdict(list) for t in taus}
    for cond, res in ex.map(_tau_tn07_worker, tn_jobs):
        for t in taus:
            tn_acc[t][cond].append(res[t])
    for t in taus:
        out[t]["tn07_d5_diffs"] = {
            lbl: round(_mean(tn_acc[t][ec]) - _mean(tn_acc[t][cc]), 1)
            for ec, cc, lbl in [("opt", "optc", "Opt"), ("rep", "repc", "Rep"), ("mov", "movc", "Move"),
                                ("cls", "clsc", "Size"), ("comb", "combc", "Comb"), ("c5", "c5c", "Comb5%")]
        }

    # 2) Saffran (2001) adults (N=29)
    s01_rows = list(ex.map(_tau_s01_worker, range(29)))
    for t in taus:
        out[t]["s01_adult"] = {
            k: round(_mean([r[t][k] for r in s01_rows]), 2)
            for k in ("rt1", "rt2", "frag", "r3", "A", "B", "C")
        }

    # 3) Frank (2010) Exp 2 (12 lexicons/cond, exact SAN96_PROTOCOL.md human curve)
    lvs = [48, 100, 300, 600, 900, 1200]
    hum = [0.572, 0.638, 0.708, 0.705, 0.753, 0.800]
    f2_acc = {t: {lv: [] for lv in lvs} for t in taus}
    for lv, res in ex.map(_tau_f2_worker, [(lv, s) for lv in lvs for s in range(1, 13)]):
        for t in taus:
            f2_acc[t][lv].append(res[t])
    for t in taus:
        ms = [_mean(f2_acc[t][lv]) for lv in lvs]
        out[t]["frank_e2"] = {
            "r": round(_pearson(ms, hum), 3),
            "lo": round(ms[0], 3),
            "hi": round(ms[-1], 3),
            "n_lexicons": 12,
        }
    return out


def eval_rna13(kwargs, n_per_exp=8):
    res = {}
    for exp in (1, 2, 3, 4):
        fa, na, ua = [], [], []
        for i in range(n_per_exp):
            seed = RNA13_BASE.BASE[exp] + i
            lang = (1 if i < n_per_exp // 2 else 2) if exp == 1 else (1 if i % 2 == 0 else 2)
            subset = (i // 2) % 2 if exp == 2 else 0
            sents, items = RNA13.build(exp, lang, subset)
            rng = random.Random(f"rna13-{seed}")
            stream = []
            for _ in range(RNA13_BASE.PASSES[exp]):
                p = list(sents)
                rng.shuffle(p)
                stream += p
            L = TrellisSNML(seed=seed, **kwargs)
            for s in stream:
                L.learn(s)
            sc = [L.score(t) for _, t in items]
            lo, hi = min(sc), max(sc)
            scaled = [3.0 if hi == lo else 1.0 + 4.0 * (v - lo) / (hi - lo) for v in sc]
            for (ty, _), sv in zip(items, scaled):
                (fa if ty == "familiar" else na if ty == "novel" else ua).append(sv)
        fm, nm, um = sum(fa) / len(fa), sum(na) / len(na), sum(ua) / len(ua)
        res[f"E{exp}"] = round((fm - nm) / max(fm - um, 1e-9), 3)
    return res


def eval_ks96(kwargs):
    cells = {c: [] for c in ("GH", "GL", "NGH", "NGL")}
    for seed in AGL.SEEDS:
        rng = random.Random(f"agl-{seed}")
        seq = [s for s in AGL.TRAIN23 for _ in range(2)]
        rng.shuffle(seq)
        L = TrellisSNML(seed=seed, **kwargs)
        for s in seq:
            L.learn(list(s))
        sc = [L.score(list(s)) for _, s, _ in AGL.ITEMS]
        en = AGL.endorse(sc, random.Random(f"agl-endorse-{seed}"))
        for c in cells:
            cells[c].append(100.0 * sum(e for e, it in zip(en, AGL.ITEMS) if it[0] == c) / 8.0)
    ms = {c: sum(v) / len(v) for c, v in cells.items()}
    return {
        "G_minus_NG": round(0.5 * (ms["GH"] + ms["GL"]) - 0.5 * (ms["NGH"] + ms["NGL"]), 1),
        "H_minus_L": round(0.5 * (ms["GH"] + ms["NGH"]) - 0.5 * (ms["GL"] + ms["NGL"]), 1),
    }


def eval_parse_dev(mod, gfn, kwargs, seeds=(13, 17, 19)):
    f1s, pfps = [], []
    for s in seeds:
        corp = mod.load_corpus(s, 1000)
        L = TrellisSNML(seed=s, **kwargs)
        for w, _ in corp["train"]:
            L.learn(w)
        tp = fp = fn = pfp = totp = 0
        for w in corp["held"][:300]:
            pred = L.parse(w)
            g = gfn(w)
            tp += len(pred & g)
            fp += len(pred - g)
            fn += len(g - pred)
            totp += len(pred)
            for a, b in (pred - g):
                if a == 0 and w[b - 1] in ("that", "with", "at", "to", "in"):
                    pfp += 1
        rec = tp / max(tp + fn, 1)
        prec = tp / max(tp + fp, 1)
        f1s.append(2 * prec * rec / max(prec + rec, 1e-9))
        pfps.append(pfp / max(totp, 1))
    return {"f1": round(sum(f1s) / len(f1s), 3), "pref_fp": round(sum(pfps) / len(pfps), 4)}


def _eval_job(job):
    group, val = job
    if group == "nig_d1":
        res = {
            "rna13_R": eval_rna13({"nig_d1": val}, n_per_exp=8),
            "g1_dev": eval_parse_dev(G1, g1_gold, {"nig_d1": val}),
            "g2_dev": eval_parse_dev(G2, G2.gold, {"nig_d1": val}),
        }
    elif group == "nig_deep":
        res = {
            "rna13_R": eval_rna13({"nig_deep": val}, n_per_exp=8),
            "ks96": eval_ks96({"nig_deep": val}),
            "g1_dev": eval_parse_dev(G1, g1_gold, {"nig_deep": val}),
            "g2_dev": eval_parse_dev(G2, G2.gold, {"nig_deep": val}),
        }
    elif group == "func_share":
        # Sweep the closed-class function-word share floor that gates T_cnt & generation
        from collections import Counter
        from run_snml_g1g2 import _eval_unseen_semantic_2afc, _lemma
        g1_syn, g1_sem, g2_syn, g2_sem, u2afc = [], [], [], [], []
        for s in (13, 17, 19):
            for mod, sb, mb, is_g1 in [(G1, g1_syn, g1_sem, True), (G2, g2_syn, g2_sem, False)]:
                corp = mod.load_corpus(s, 1000)
                tr_set = {tuple(w) for w, _ in corp["train"]}
                L = TrellisSNML(seed=s, func_share=val)
                obs_vn, obs_vnl = set(), set()
                wf = Counter()
                for w, _ in corp["train"]:
                    L.learn(w)
                    if is_g1:
                        for tok in w:
                            wf[tok] += 1
                            e = G1.LEX[tok]
                            if e[0] == "v" and G1.VERBS[e[1]][1] == "vt":
                                obs_vn.add((tok, w[-1]))
                                obs_vnl.add((e[1], _lemma(w[-1])))
                if is_g1:
                    u2afc.append(_eval_unseen_semantic_2afc(L, obs_vn, obs_vnl, wf, s)["full_acc"])
                grng = random.Random(9000 + s)
                seen = set()
                syn_ok = sem_ok = 0
                for _ in range(1200):
                    g = L.generate(grng)
                    if not g:
                        continue
                    tg = tuple(g)
                    if tg in tr_set or tg in seen:
                        continue
                    seen.add(tg)
                    cls, _ = mod.judge(g)
                    if cls in ("syn", "sem"):
                        syn_ok += 1
                        if cls == "sem":
                            sem_ok += 1
                sb.append(syn_ok / max(len(seen), 1))
                mb.append(sem_ok / max(syn_ok, 1))
        res = {
            "rna13_R": eval_rna13({"func_share": val}, n_per_exp=8),
            "g1_syn": round(sum(g1_syn) / 3, 3), "g1_sem": round(sum(g1_sem) / 3, 3),
            "g2_syn": round(sum(g2_syn) / 3, 3), "g2_sem": round(sum(g2_sem) / 3, 3),
            "g1_unseen_2afc": round(sum(u2afc) / 3, 3),
        }
    else:
        g1_syn, g1_sem, g2_syn, g2_sem = [], [], [], []
        for s in (13, 17, 19):
            for mod, sb, mb in [(G1, g1_syn, g1_sem), (G2, g2_syn, g2_sem)]:
                corp = mod.load_corpus(s, 1000)
                tr_set = {tuple(w) for w, _ in corp["train"]}
                L = TrellisSNML(seed=s, recomb_p=val)
                for w, _ in corp["train"]:
                    L.learn(w)
                grng = random.Random(9000 + s)
                seen = set()
                syn_ok = sem_ok = 0
                for _ in range(1200):
                    g = L.generate(grng)
                    if not g:
                        continue
                    tg = tuple(g)
                    if tg in tr_set or tg in seen:
                        continue
                    seen.add(tg)
                    cls, _ = mod.judge(g)
                    if cls in ("syn", "sem"):
                        syn_ok += 1
                        if cls == "sem":
                            sem_ok += 1
                sb.append(syn_ok / max(len(seen), 1))
                mb.append(sem_ok / max(syn_ok, 1))
        res = {
            "g1_syn": round(sum(g1_syn) / 3, 3), "g1_sem": round(sum(g1_sem) / 3, 3),
            "g2_syn": round(sum(g2_syn) / 3, 3), "g2_sem": round(sum(g2_sem) / 3, 3),
        }
    return group, val, res


def main():
    t0 = time.time()
    out = {"nig_d1": {}, "nig_deep": {}, "recomb_p": {}, "func_share": {}}
    jobs = (
        [("nig_d1", v) for v in (0.04, 0.08, 0.14)]
        + [("nig_deep", v) for v in (0.15, 0.22, 0.30)]
        + [("recomb_p", v) for v in (0.0, 0.50, 0.80)]
        + [("func_share", v) for v in (0.006, 0.012, 0.024)]
    )
    with ProcessPoolExecutor(max_workers=4) as ex:
        for group, val, res in ex.map(_eval_job, jobs):
            out[group][str(val)] = res
            print(f"{group}={val}: {res}", flush=True)
        out["tau"] = eval_tau_sweep(ex)
        for t, res in out["tau"].items():
            print(f"tau={t}: {res}", flush=True)

    out_dir = os.path.join(ROOT, "experiments", "v3", "results", "snml_v2")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "sensitivity.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

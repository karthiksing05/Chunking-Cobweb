"""12-Blind-Seed Grammar Ablations & Constituent-Type Recall Breakdown (Review v22 A2 & B2).

Computes across the exact 12 blind seeds (fresh12) on G1 and G2 at n=1,000 and n=2,000:
  1. Constituent-type recall breakdown (simple NP, simple VP, with-PP, at-PP, to/in-PP,
     NP+with-PP, NP+that-clause, that-clause, VP+at-PP) for Full and True Cat.
  2. No-Anchors ablation (func_mult = 1e9 — pure local L1/R1 Cobweb with no Zipfian anchors).
  3. Anchors-Only ablation (high-frequency anchors vs open words ONLY — no Cobweb word categories).
  4. Exact counts of seeds reaching F1 = 1.000 at 1k and 2k separately.
Saves: experiments/v3/results/snml_v2/v22_grammar_ablations_12seed.json
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.environ.setdefault("TRELLIS_CWP_BUILD", "/coc/flash10/ksingara3/cobweb-private-trellis-main/build-trellis-snml")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "v3", "diag"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "v3"))

import r230_grammar as G1  # noqa: E402
import r234_grammar2 as G2  # noqa: E402
from run_snml_g1g2 import SPLITS, g1_gold  # noqa: E402
from run_v21_grammar_suite import ControlledTrellis, _true_pos_map, eval_parse  # noqa: E402
from trellis2.trellis_snml import TrellisSNML  # noqa: E402


class AnchorsOnlyTrellis(ControlledTrellis):
    """Ablation (Review v23 B1): keeps high-frequency anchors (each anchor word in its
    own class) and pools ALL non-anchor open words into ONE class OPEN_ (no Cobweb
    categorization of open words; chunks keep their T_ctx category as in Fixed POS)."""
    def __init__(self, seed: int = 0, **kw):
        super().__init__(seed=seed, **kw)
        self._fs_snap = None

    def coarse_node(self, u):
        if u[0] == "w":
            if u not in self.unit_leaf:
                return None
            k = ("A", u[1]) if u[1] in self.func_set else ("A", "OPEN_")
            nd = self._get_fnode(k)
            if self._fs_snap != self.func_set:
                self._fs_snap = set(self.func_set)
                self._fid_to_units.clear()
                for w in list(self.unit_leaf):
                    if w[0] == "w":
                        kk = ("A", w[1]) if w[1] in self.func_set else ("A", "OPEN_")
                        self._fid_to_units[self._get_fnode(kk).id].add(w)
            self._fid_to_units[nd.id].add(u)
            return nd
        return TrellisSNML.coarse_node(self, u)

    def _subtree_units(self, node):
        if node.id in self._fid_to_units:
            return list(self._fid_to_units[node.id])
        return TrellisSNML._subtree_units(self, node)


def classify_span(gname: str, toks: list[str], i: int, j: int) -> str:
    sub = toks[i:j]
    w0 = sub[0]
    if w0 in ("a", "the", "some"):
        if "that" in sub:
            return "NP+that-clause"
        if "with" in sub:
            return "NP+with-PP"
        return "simple NP"
    if w0 == "that":
        return "that-clause"
    if w0 == "with":
        return "with-PP"
    if w0 == "at":
        return "at-PP"
    if w0 in ("to", "in"):
        return "to/in-PP"
    if "at" in sub:
        return "VP+at-PP"
    return "simple VP"


def constituent_recall(learner, held, gname, gold_fn):
    hit, tot = Counter(), Counter()
    for s in held:
        g = set(gold_fn(s))
        p = set(learner.parse(s))
        for sp in g:
            cat = classify_span(gname, s, sp[0], sp[1])
            tot[cat] += 1
            if sp in p:
                hit[cat] += 1
    return dict(hit), dict(tot)


def _worker(args):
    gname, seed = args
    corp = G1.load_corpus(seed, 2000) if gname == "G1" else G2.load_corpus(seed, 2000)
    gold_fn = g1_gold if gname == "G1" else G2.gold
    train = [s for s, _ in corp["train"]]
    held = corp["held"][:500]

    # 1. Full
    Lf = TrellisSNML(seed=seed)
    # 2. True Cat
    Lt = ControlledTrellis(seed=seed, word_map=_true_pos_map(gname))
    # 3. No Anchors
    Lna = TrellisSNML(seed=seed, func_mult=1e9)
    # 4. Anchors Only (no Cobweb categories)
    Lao = AnchorsOnlyTrellis(seed=seed)

    res = {}
    for idx, s in enumerate(train, 1):
        Lf.learn(s)
        Lt.learn(s)
        Lna.learn(s)
        Lao.learn(s)
        if idx in (1000, 2000):
            res[str(idx)] = {
                "full": eval_parse(Lf, held, gold_fn),
                "true_cat": eval_parse(Lt, held, gold_fn),
                "no_anchors": eval_parse(Lna, held, gold_fn),
                "anchors_only": eval_parse(Lao, held, gold_fn),
                "func_set": sorted(Lf.func_set),
            }
            if idx == 2000:
                fh, ft = constituent_recall(Lf, held, gname, gold_fn)
                th, tt = constituent_recall(Lt, held, gname, gold_fn)
                res["constituents_2000"] = {"full_hit": fh, "full_tot": ft, "true_hit": th, "true_tot": tt}
    return gname, seed, res


def mean_ci(xs):
    m = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
    return round(m, 3), round(float(stats.t.ppf(0.975, len(xs) - 1)) * sd / math.sqrt(len(xs)), 3)


def main():
    t0 = time.time()
    seeds = SPLITS["fresh12"]
    tasks = [(g, s) for g in ("G1", "G2") for s in seeds]
    raw = {"G1": {}, "G2": {}}
    with ProcessPoolExecutor(max_workers=int(os.environ.get("SLURM_CPUS_PER_TASK", 12))) as ex:
        for gname, seed, res in ex.map(_worker, tasks):
            raw[gname][str(seed)] = res

    summary = {}
    for g in ("G1", "G2"):
        summary[g] = {}
        print(f"\n=== {g} (12 blind seeds) ===", flush=True)
        for ck in ("1000", "2000"):
            summary[g][ck] = {}
            for arm in ("full", "true_cat", "no_anchors", "anchors_only"):
                f1s = [raw[g][str(s)][ck][arm]["f1"] for s in seeds]
                m, ci = mean_ci(f1s)
                exact1 = sum(1 for x in f1s if x >= 0.9999)
                summary[g][ck][arm] = {"f1": m, "ci95": ci, "n_exact_1": exact1}
                print(f"  n={ck} {arm:14s}: F1={m:.3f}±{ci:.3f} (exact 1.000: {exact1}/12)", flush=True)
        # Aggregate constituent recall at n=2000
        fh_all, ft_all, th_all, tt_all = Counter(), Counter(), Counter(), Counter()
        for s in seeds:
            c = raw[g][str(s)]["constituents_2000"]
            fh_all.update(c["full_hit"]); ft_all.update(c["full_tot"])
            th_all.update(c["true_hit"]); tt_all.update(c["true_tot"])
        cons = {}
        print(f"  Constituent recall ({g}, n=2000):", flush=True)
        for cat in sorted(ft_all, key=lambda k: -ft_all[k]):
            fr = fh_all[cat] / max(ft_all[cat], 1)
            tr = th_all[cat] / max(tt_all[cat], 1)
            cons[cat] = {"n": ft_all[cat], "full_rec": round(fr, 3), "true_rec": round(tr, 3)}
            print(f"    {cat:16s} (n={ft_all[cat]:5d}): Full={fr:.3f} | TrueCat={tr:.3f}", flush=True)
        summary[g]["constituents_2000"] = cons

    out_path = os.path.join(ROOT, "experiments", "v3", "results", "snml_v2", "v22_grammar_ablations_12seed.json")
    with open(out_path, "w") as fh:
        json.dump({"seeds": seeds, "summary": summary, "elapsed_sec": round(time.time() - t0, 1)}, fh, indent=2)
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()


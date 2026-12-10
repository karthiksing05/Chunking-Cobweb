"""Reproducible Review-v16 diagnostics for frozen Zero-Weight Two-Tree SNML TRELLIS
(src/trellis2/trellis_snml.py, UNMODIFIED) across all 30 seeds (Fresh12* + Prior18)
of both G1 and G2:

  1. Shuffled-category control (`wrong_cat`):
       - Preserves T_ctx's exact learned word-category count and category sizes
         from Full on each seed, randomly permuting which words belong to which
         category, while running the parser normally (chunk categories learned).
  2. True word-category diagnostic (`true_cat`):
       - Supplies ground-truth word syntactic categories (agreement + verb frame;
         supervised diagnostic), keeping chunk categories learned and everything
         else unchanged.
  3. Floor-removed comparison (`full_no_floor` vs. `no_cat_no_floor`):
       - Lowers the co-occurrence floor from 2 to 1 on both arms.
  4. Per-seed category quality (`ARI` vs. ground-truth syncat, `n_word_cats`)
     and Spearman correlation with Full Parse F1 (all 30 seeds & blind 12 seeds).

Writes:
  experiments/v3/results/snml_v2/v16_tests.json
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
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
sys.path.insert(0, os.path.join(ROOT, "experiments", "v3", "diag"))

import r230_grammar as G1
import r234_grammar2 as G2
from run_psych_dissociation import _SingletonNode
from run_snml_g1g2 import SPLITS, g1_gold, mean_ci
from trellis2.trellis_snml import BOS, EOS, TrellisSNML


def true_syncat(w: str):
    """Ground-truth syntactic category (encodes agreement & verb frame)."""
    if w in G1.LEX:
        return G1.syncat(w)
    if w in ("with", "at"):
        return ("prep", w)
    if w == "that":
        return ("rel",)
    return ("other", w)


def adjusted_rand_index(labels_true, labels_pred) -> float:
    """Exact Adjusted Rand Index (zero external dependency)."""
    n = len(labels_true)
    if n < 2:
        return 0.0
    comb2 = lambda k: k * (k - 1) / 2.0
    ct = Counter(zip(labels_true, labels_pred))
    a_cnt = Counter(labels_true)
    b_cnt = Counter(labels_pred)
    sum_comb = sum(comb2(v) for v in ct.values())
    sum_a = sum(comb2(v) for v in a_cnt.values())
    sum_b = sum(comb2(v) for v in b_cnt.values())
    tot = comb2(n)
    expected = (sum_a * sum_b) / tot if tot > 0 else 0.0
    max_idx = 0.5 * (sum_a + sum_b)
    denom = max_idx - expected
    return (sum_comb - expected) / denom if abs(denom) > 1e-12 else 0.0


class _GroupNode:
    """Proxy concept node grouping a fixed set of word units."""
    __slots__ = ("id", "units", "count", "children")

    def __init__(self, gid, units):
        self.id = gid
        self.units = units
        self.count = float(len(units))
        self.children = ()


class V16Trellis(TrellisSNML):
    """Frozen TrellisSNML subclass for v16 category-mapping & floor diagnostics."""

    def __init__(self, seed: int, word_map: dict | None = None, no_cat: bool = False, min_cooc: float = 2.0):
        super().__init__(seed=seed)
        self._word_map = word_map  # {word_str -> group_id}
        self._no_cat = no_cat
        self._min_cooc = min_cooc
        self._group_members = defaultdict(list)
        if word_map is not None:
            for w, g in word_map.items():
                self._group_members[g].append(("w", w))
        self._n_w_cache = None

    def _invalidate_cache(self):
        super()._invalidate_cache()
        self._n_w_cache = None

    def _n_word_cats(self) -> int:
        if self._n_w_cache is None:
            if self._no_cat:
                self._n_w_cache = max(sum(1 for u in self.unit_leaf if u[0] == "w"), 2)
            elif self._word_map is not None:
                cats = {self._word_map[u[1]] for u in self.unit_leaf if u[0] == "w" and u[1] in self._word_map}
                self._n_w_cache = max(len(cats), 2)
            else:
                self._n_w_cache = super()._n_word_cats()
        return self._n_w_cache

    def coarse_node(self, u):
        if self._no_cat:
            uc = self.unit_counts.get(u)
            return _SingletonNode(u, uc) if uc is not None else None
        if self._word_map is not None and isinstance(u, tuple) and len(u) == 2 and u[0] == "w":
            g = self._word_map.get(u[1])
            if g is not None:
                return _GroupNode(("G", g), self._group_members[g])
        return super().coarse_node(u)

    def _subtree_units(self, node):
        if isinstance(node, _SingletonNode):
            return [node.u]
        if isinstance(node, _GroupNode):
            return node.units
        return super()._subtree_units(node)

    def _r1_concept_dist(self, node):
        if isinstance(node, (_SingletonNode, _GroupNode)):
            self._ensure_cache()
            if node.id in self._r1_cat_cache:
                return self._r1_cat_cache[node.id]
            dist = Counter()
            for u in self._subtree_units(node):
                for nbr, cnt in self.frontier_r1.get(u, {}).items():
                    if nbr == EOS or nbr == BOS:
                        dist[nbr] += cnt
                    else:
                        dist[self.coarse_id(nbr)] += cnt
            self._r1_cat_cache[node.id] = dist
            return dist
        return super()._r1_concept_dist(node)

    def _pair_score(self, frontier, idx: int) -> float:
        if self._min_cooc == 2.0:
            return super()._pair_score(frontier, idx)
        n_f = len(frontier)
        u_a = frontier[idx][2]
        u_b = frontier[idx + 1][2]
        na = self.coarse_node(u_a)
        nb = self.coarse_node(u_b)
        if na is None or nb is None:
            return -10.0
        ca_id = f"C{na.id}"
        cb_id = f"C{nb.id}"
        r1_a = self._r1_concept_dist(na)
        tot_a = sum(r1_a.values())
        if tot_a < self._min_cooc or r1_a.get(cb_id, 0.0) < self._min_cooc:
            return -10.0
        cl_a = self._closure(na)
        cl_b = self._closure(nb)
        delta_cl = cl_b - cl_a
        if idx + 2 < n_f:
            nr = self.coarse_node(frontier[idx + 2][2])
            cl_r = self._closure(nr) if nr is not None else 0.0
            right_pull = max(0.0, cl_r - cl_b)
        else:
            right_pull = 0.0
        ckey = self._chunk_key(u_a, u_b)
        endo = (
            1.0
            if (ca_id != cb_id and right_pull <= 0.0 and ckey in self.unit_leaf and self.coarse_id(ckey) == ca_id)
            else 0.0
        )
        return delta_cl - right_pull + endo


def _eval_parse(L, held, gfn) -> float:
    tp = fp = fn = 0
    for s in held:
        pred = L.parse(s)
        g = gfn(s)
        tp += len(pred & g)
        fp += len(pred - g)
        fn += len(g - pred)
    rec = tp / max(tp + fn, 1)
    prec = tp / max(tp + fp, 1)
    return round(2 * prec * rec / max(prec + rec, 1e-9), 4)


def _seed_worker(args):
    gname, split, seed = args
    mod = G1 if gname == "G1" else G2
    gfn = g1_gold if gname == "G1" else G2.gold
    corp = mod.load_corpus(seed, 1000)
    train_sents = [s for s, _ in corp["train"]]
    held_500 = corp["held"][:500]

    # 1. Full (extract learned word categories, ARI, n_word_cats, and verify F1)
    L_full = TrellisSNML(seed=seed)
    for s in train_sents:
        L_full.learn(s)
    f1_full = _eval_parse(L_full, held_500, gfn)

    seen_words = sorted(u[1] for u in L_full.unit_leaf if u[0] == "w")
    learned_labels = [L_full.coarse_id(("w", w)) for w in seen_words]
    true_labels = [true_syncat(w) for w in seen_words]
    ari = round(adjusted_rand_index(true_labels, learned_labels), 4)
    n_word_cats = len(set(learned_labels))

    # 2. Wrong categories (exact same category count & sizes, randomly shuffled words)
    shuf_labels = list(learned_labels)
    random.Random(160000 + seed + (0 if gname == "G1" else 50000)).shuffle(shuf_labels)
    wrong_map = dict(zip(seen_words, shuf_labels))
    L_wrong = V16Trellis(seed=seed, word_map=wrong_map)
    for s in train_sents:
        L_wrong.learn(s)
    f1_wrong = _eval_parse(L_wrong, held_500, gfn)

    # 3. True categories (supervised word syncat diagnostic; chunk categories still learned)
    true_map = {w: true_syncat(w) for w in seen_words}
    L_true = V16Trellis(seed=seed, word_map=true_map)
    for s in train_sents:
        L_true.learn(s)
    f1_true = _eval_parse(L_true, held_500, gfn)

    # 4. Floor-removed comparison (min_cooc = 1.0 on both Full and No categories)
    L_full_nf = V16Trellis(seed=seed, min_cooc=1.0)
    for s in train_sents:
        L_full_nf.learn(s)
    f1_full_nf = _eval_parse(L_full_nf, held_500, gfn)

    L_nocat_nf = V16Trellis(seed=seed, no_cat=True, min_cooc=1.0)
    for s in train_sents:
        L_nocat_nf.learn(s)
    f1_nocat_nf = _eval_parse(L_nocat_nf, held_500, gfn)

    return gname, split, seed, {
        "full": f1_full,
        "wrong_cat": f1_wrong,
        "true_cat": f1_true,
        "full_no_floor": f1_full_nf,
        "no_cat_no_floor": f1_nocat_nf,
        "ari": ari,
        "n_word_cats": n_word_cats,
    }


def main():
    t0 = time.time()
    pb = json.load(open(os.path.join(ROOT, "experiments", "v3", "results", "snml_v2", "parse_baselines.json")))
    jobs = []
    for gname in ("G1", "G2"):
        for split in ("fresh12", "prior18"):
            for seed in SPLITS[split]:
                jobs.append((gname, split, seed))

    rows = defaultdict(lambda: defaultdict(dict))
    with ProcessPoolExecutor(max_workers=16) as ex:
        for gname, split, seed, res in ex.map(_seed_worker, jobs):
            rows[gname][split][seed] = res

    out = {"elapsed_s": round(time.time() - t0, 1), "grammars": {}}
    for gname in ("G1", "G2"):
        g_out = {}
        all_ari, all_f1 = [], []
        for split in ("fresh12", "prior18"):
            seeds = SPLITS[split]
            sp_rows = [rows[gname][split][s] for s in seeds]
            btp_by_seed = {int(r["seed"]): float(r["btp"]) for r in pb["baselines"][gname][split]["rows"]}

            def _summ(key):
                xs = [r[key] for r in sp_rows]
                m, ci = mean_ci(xs)
                return {"mean": round(m, 4), "ci95": round(ci, 4), "min": round(min(xs), 4), "max": round(max(xs), 4)}

            def _paired(k1, k2):
                ds = [r[k1] - r[k2] for r in sp_rows]
                m, ci = mean_ci(ds)
                return {"mean": round(m, 4), "ci95": round(ci, 4), "wins": sum(1 for d in ds if d > 0), "n": len(ds)}

            btp_ds = [rows[gname][split][s]["true_cat"] - btp_by_seed[s] for s in seeds]
            btp_m, btp_ci = mean_ci(btp_ds)

            aris = [r["ari"] for r in sp_rows]
            f1s = [r["full"] for r in sp_rows]
            all_ari.extend(aris)
            all_f1.extend(f1s)
            sp_rho, sp_p = stats.spearmanr(aris, f1s)

            g_out[split] = {
                "full": _summ("full"),
                "wrong_cat": _summ("wrong_cat"),
                "true_cat": _summ("true_cat"),
                "full_no_floor": _summ("full_no_floor"),
                "no_cat_no_floor": _summ("no_cat_no_floor"),
                "ari": _summ("ari"),
                "n_word_cats": _summ("n_word_cats"),
                "paired_full_minus_wrong": _paired("full", "wrong_cat"),
                "paired_full_nf_minus_nocat_nf": _paired("full_no_floor", "no_cat_no_floor"),
                "paired_true_minus_btp": {
                    "mean": round(btp_m, 4), "ci95": round(btp_ci, 4),
                    "wins": sum(1 for d in btp_ds if d > 0), "n": len(btp_ds),
                },
                "ari_f1_spearman": {"rho": round(float(sp_rho), 4), "p": float(sp_p)},
                "by_seed": {str(s): rows[gname][split][s] for s in seeds},
            }
            print(
                f"{gname} {split}: full={g_out[split]['full']['mean']:.3f} | "
                f"wrong={g_out[split]['wrong_cat']['mean']:.3f} (diff {g_out[split]['paired_full_minus_wrong']['mean']:+.3f}±{g_out[split]['paired_full_minus_wrong']['ci95']:.3f}, {g_out[split]['paired_full_minus_wrong']['wins']}/{len(seeds)}) | "
                f"true={g_out[split]['true_cat']['mean']:.3f} ({g_out[split]['true_cat']['min']:.2f}-{g_out[split]['true_cat']['max']:.2f}; vs btp {btp_m:+.3f}±{btp_ci:.3f}) | "
                f"no_floor={g_out[split]['full_no_floor']['mean']:.3f} vs {g_out[split]['no_cat_no_floor']['mean']:.3f} (diff {g_out[split]['paired_full_nf_minus_nocat_nf']['mean']:+.3f}±{g_out[split]['paired_full_nf_minus_nocat_nf']['ci95']:.3f}) | "
                f"ARI={g_out[split]['ari']['mean']:.3f} cats={g_out[split]['n_word_cats']['mean']:.1f} rho={sp_rho:.3f} (p={sp_p:.4f})",
                flush=True,
            )

        all_rho, all_p = stats.spearmanr(all_ari, all_f1)
        g_out["all30_ari_f1_spearman"] = {"rho": round(float(all_rho), 4), "p": float(all_p)}
        print(f"{gname} ALL 30: ARI-F1 Spearman rho={all_rho:.4f} (p={all_p:.6f})", flush=True)
        out["grammars"][gname] = g_out

    out_path = os.path.join(ROOT, "experiments", "v3", "results", "snml_v2", "v16_tests.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {out_path} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()

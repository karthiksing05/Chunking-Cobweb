"""Reproducible Review-v17 category-error decomposition across all 30 seeds
(Fresh12* + Prior18) of G1 and G2 using frozen Zero-Weight Two-Tree SNML TRELLIS
(src/trellis2/trellis_snml.py, UNMODIFIED):

  1. `fixed_full`: Full's own final learned word-category map, fixed from sentence 1
     (measures incremental learning-order cost vs. online Full).
  2. `repair_merge`: intersects Full's final map with true_syncat (repairs over-merging
     only; keeps over-splits intact).
  3. `repair_split`: merges Full's learned clusters that share the same majority
     true_syncat (repairs over-splitting only; keeps over-merges intact).
  4. `three_words` (G2 only): Full's own final word-category map with ONLY `with`,
     `at`, `that` separated into their own categories; also counts how many of the
     30 seeds merge `with`, `at`, `that` with a transitive verb in Full.
  5. `six_broad` (G2 only): six broad POS classes (G2.TAG: NN, VB, JJ, DT, IN, WDT).

Writes:
  experiments/v3/results/snml_v2/v17_decomp.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter, defaultdict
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

import r230_grammar as G1
import r234_grammar2 as G2
from run_snml_g1g2 import SPLITS, g1_gold, mean_ci
from run_v16_tests import V16Trellis, _eval_parse, true_syncat
from trellis2.trellis_snml import TrellisSNML


def _is_vt_word(w: str) -> bool:
    e = G1.LEX.get(w)
    return bool(e and e[0] == "v" and G1.VERBS[e[1]][1] == "vt")


def _seed_worker(args):
    gname, split, seed = args
    mod = G1 if gname == "G1" else G2
    gfn = g1_gold if gname == "G1" else G2.gold
    corp = mod.load_corpus(seed, 1000)
    train_sents = [s for s, _ in corp["train"]]
    held_500 = corp["held"][:500]

    # 1. Online Full
    L_full = TrellisSNML(seed=seed)
    for s in train_sents:
        L_full.learn(s)
    f1_full = _eval_parse(L_full, held_500, gfn)

    seen_words = sorted(u[1] for u in L_full.unit_leaf if u[0] == "w")
    learned_map = {w: L_full.coarse_id(("w", w)) for w in seen_words}

    # Check whether with, at, that share a learned category with a transitive verb
    vt_cats = {learned_map[w] for w in seen_words if _is_vt_word(w)}
    merged_with_vt = {}
    if gname == "G2":
        for fw in ("with", "at", "that"):
            merged_with_vt[fw] = bool(fw in learned_map and learned_map[fw] in vt_cats)

    def _run_map(wmap):
        L = V16Trellis(seed=seed, word_map=wmap)
        for s in train_sents:
            L.learn(s)
        return _eval_parse(L, held_500, gfn)

    # 2. Full's own final categories fixed from sentence 1
    f1_fixed_full = _run_map(learned_map)

    # 3. Repair over-merging only: (learned_cat, true_syncat)
    rmerge_map = {w: (learned_map[w], true_syncat(w)) for w in seen_words}
    f1_repair_merge = _run_map(rmerge_map)

    # 4. Repair over-splitting only: merge learned clusters via connected components of
    #    shared true_syncat? Or merge clusters with same majority true_syncat.
    #    Use majority true_syncat of each learned cluster (preserves all over-merges!).
    by_lcat = defaultdict(list)
    for w, cid in learned_map.items():
        by_lcat[cid].append(w)
    lcat_maj = {}
    for cid, ws in by_lcat.items():
        lcat_maj[cid] = Counter(true_syncat(w) for w in ws).most_common(1)[0][0]
    rsplit_map = {w: lcat_maj[learned_map[w]] for w in seen_words}
    f1_repair_split = _run_map(rsplit_map)

    res = {
        "full": f1_full,
        "fixed_full": f1_fixed_full,
        "repair_merge": f1_repair_merge,
        "repair_split": f1_repair_split,
    }

    if gname == "G2":
        # 5. Only separate with, at, that from Full's own final categories
        three_map = dict(learned_map)
        for fw in ("with", "at", "that"):
            if fw in three_map:
                three_map[fw] = ("SEP", fw)
        res["three_words"] = _run_map(three_map)
        res["merged_with_vt"] = merged_with_vt

        # 6. Six broad POS classes (G2.TAG)
        six_map = {w: G2.TAG[w] for w in seen_words}
        res["six_broad"] = _run_map(six_map)

    return gname, split, seed, res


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
        for split in ("fresh12", "prior18"):
            seeds = SPLITS[split]
            sp_rows = [rows[gname][split][s] for s in seeds]
            btp_by_seed = {int(r["seed"]): float(r["btp"]) for r in pb["baselines"][gname][split]["rows"]}

            def _summ(k):
                xs = [r[k] for r in sp_rows]
                m, ci = mean_ci(xs)
                return {"mean": round(m, 4), "ci95": round(ci, 4), "min": round(min(xs), 4), "max": round(max(xs), 4)}

            def _paired(k1, k2):
                ds = [r[k1] - r[k2] for r in sp_rows]
                m, ci = mean_ci(ds)
                return {"mean": round(m, 4), "ci95": round(ci, 4), "wins": sum(1 for d in ds if d > 0), "n": len(ds)}

            sp_out = {
                "full": _summ("full"),
                "fixed_full": _summ("fixed_full"),
                "repair_merge": _summ("repair_merge"),
                "repair_split": _summ("repair_split"),
                "paired_fixed_minus_full": _paired("fixed_full", "full"),
                "paired_rmerge_minus_fixed": _paired("repair_merge", "fixed_full"),
                "paired_rsplit_minus_fixed": _paired("repair_split", "fixed_full"),
                "by_seed": {str(s): rows[gname][split][s] for s in seeds},
            }
            if gname == "G2":
                sp_out["three_words"] = _summ("three_words")
                sp_out["six_broad"] = _summ("six_broad")
                tw_btp = [rows[gname][split][s]["three_words"] - btp_by_seed[s] for s in seeds]
                tm, tci = mean_ci(tw_btp)
                sp_out["paired_three_minus_btp"] = {
                    "mean": round(tm, 4), "ci95": round(tci, 4),
                    "wins": sum(1 for d in tw_btp if d > 0), "n": len(tw_btp),
                }
                sp_out["merged_with_vt_counts"] = {
                    fw: sum(1 for r in sp_rows if r["merged_with_vt"][fw]) for fw in ("with", "at", "that")
                }
            g_out[split] = sp_out
            extra = ""
            if gname == "G2":
                extra = (
                    f" | three={sp_out['three_words']['mean']:.3f} (vs btp {sp_out['paired_three_minus_btp']['mean']:+.3f}±{sp_out['paired_three_minus_btp']['ci95']:.3f}, "
                    f"{sp_out['paired_three_minus_btp']['wins']}/{len(seeds)}) | six={sp_out['six_broad']['mean']:.3f} | vt_merge={sp_out['merged_with_vt_counts']}"
                )
            print(
                f"{gname} {split}: full={sp_out['full']['mean']:.3f} | fixed={sp_out['fixed_full']['mean']:.3f} "
                f"(+{sp_out['paired_fixed_minus_full']['mean']:.3f}±{sp_out['paired_fixed_minus_full']['ci95']:.3f}, {sp_out['paired_fixed_minus_full']['wins']}/{len(seeds)}) | "
                f"rmerge={sp_out['repair_merge']['mean']:.3f} | rsplit={sp_out['repair_split']['mean']:.3f} "
                f"(+{sp_out['paired_rsplit_minus_fixed']['mean']:.3f}±{sp_out['paired_rsplit_minus_fixed']['ci95']:.3f}){extra}",
                flush=True,
            )

        if gname == "G2":
            all_rows = [rows[gname][sp][s] for sp in ("fresh12", "prior18") for s in SPLITS[sp]]
            g_out["all30_merged_with_vt_counts"] = {
                fw: sum(1 for r in all_rows if r["merged_with_vt"][fw]) for fw in ("with", "at", "that")
            }
            print("G2 ALL 30 merged_with_vt:", g_out["all30_merged_with_vt_counts"], flush=True)
        out["grammars"][gname] = g_out

    out_path = os.path.join(ROOT, "experiments", "v3", "results", "snml_v2", "v17_decomp.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {out_path} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()

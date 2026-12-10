"""Within-model isolating ablations for Principle 1 (shared-context unit types)
and Principle 2 (compression-gated closure) in TrellisSNML, holding the rest of
the learner, SNML trees, and unified readout fixed.

1) P1-off (occurrence-level leaves in T_ctx):
   Each word/chunk occurrence is inserted as a separate leaf in T_ctx (weight 1.0)
   rather than accumulating shared outer-context counts into one leaf per unit type.
   Evaluated on Reeder (2013) Exps 1-4 (same N and seeds as psych_verified.json)
   using the EXACT same unified readout.

2) P2-off (forced complete binarization):
   In parse(), removes the compression gate (best_sc < 0.0 -> break) so every
   sentence after warmup is forced into a complete binary tree (stopping only
   when len(frontier) <= 2), holding T_ctx, T_cnt, and top-down generation fixed.
   Evaluated on G1 and G2 across both dev/conf (641-661) and blind (701-739) seeds.

Saves reproducible results to:
  experiments/v3/results/snml_v2/ablations.json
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

import psych_rna13 as RNA13_BASE
import psych_rna13b as RNA13
import r230_grammar as G1
import r234_grammar2 as G2
from run_snml_g1g2 import eval_arm, g1_gold
from trellis2.trellis_snml import BOS, EOS, NONE_VAL, TrellisSNML


def mean_ci(xs):
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return m, 0.0
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
    t_crit = float(stats.t.ppf(0.975, len(xs) - 1))
    return m, t_crit * sd / math.sqrt(len(xs))


class TrellisP1Off(TrellisSNML):
    """Principle 1 ablated: inserts each token occurrence as an isolated leaf in T_ctx
    rather than accumulating shared outer-context counts per unit type.
    Readout queries the unit's majority coarse concept across its occurrence leaves."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.occ_leaves = defaultdict(list)

    def _update_unit_ctx(self, u, l1=None, r1=None, par_r=None):
        x = {
            "L1": {l1: 1.0} if l1 is not None else {NONE_VAL: 1.0},
            "R1": {r1: 1.0} if r1 is not None else {NONE_VAL: 1.0},
            "par_R": {par_r: 1.0} if par_r is not None else {NONE_VAL: 1.0},
        }
        lf = self.t_ctx.ifit(x, 1.0)
        self.occ_leaves[u].append(lf)
        self.unit_leaf[u] = lf
        self.unit_last_w[u] = self.unit_last_w.get(u, 0.0) + 1.0
        self.leaf_units[lf.id].add(u)
        self._invalidate_cache()

    def coarse_node(self, u):
        self._ensure_cache()
        if u in self._coarse_cache:
            return self._coarse_cache[u]
        lfs = self.occ_leaves.get(u)
        if not lfs:
            return None
        # Assign u to the modal basic-level NIG concept across its occurrence leaves
        votes = Counter()
        node_by_id = {}
        for lf in lfs:
            path = list(reversed(self.t_ctx.ancestors(lf)))
            chosen = path[0]
            for idx in range(len(path) - 1):
                cur, nxt = path[idx], path[idx + 1]
                thr = 0.0 if idx == 0 else (self.nig_d1 if idx == 1 else self.nig_deep)
                if self._node_split_nig(cur) >= thr:
                    chosen = nxt
                else:
                    break
            votes[chosen.id] += 1
            node_by_id[chosen.id] = chosen
        best_id = votes.most_common(1)[0][0]
        res = node_by_id[best_id]
        self._coarse_cache[u] = res
        return res


class TrellisP2Off(TrellisSNML):
    """Principle 2 ablated: forces a complete binary tree on every sentence
    by removing the compression gate (never stops early on best_sc < 0.0)."""

    def parse(self, tokens, return_trace=False):
        toks = list(tokens)
        n = len(toks)
        frontier = [(i, i + 1, ("w", toks[i]), toks[i], ("w", toks[i])) for i in range(n)]
        spans = set()
        merges = []
        frontiers_seen = [list(frontier)]
        while len(frontier) > 2:
            best_i = None
            best_sc = -1e9
            for i in range(len(frontier) - 1):
                sc = self._pair_score(frontier, i)
                if sc > best_sc:
                    best_sc = sc
                    best_i = i
            if best_i is None:
                break
            left = frontier[best_i]
            right = frontier[best_i + 1]
            l_out = frontier[best_i - 1][2] if best_i > 0 else BOS
            r_out = frontier[best_i + 2][2] if best_i + 2 < len(frontier) else EOS
            ckey = self._chunk_key(left[2], right[2])
            subtree = (ckey, left[4], right[4])
            if right[1] - left[0] < n:
                spans.add((left[0], right[1]))
            merges.append((left, right, ckey, l_out, r_out, subtree))
            frontier = frontier[:best_i] + [(left[0], right[1], ckey, None, subtree)] + frontier[best_i + 2:]
            frontiers_seen.append(list(frontier))
        if return_trace:
            return spans, frontier, merges, frontiers_seen
        return spans


class _MemShim:
    def __init__(self, av, leaf):
        self.av = av
        self.id = getattr(leaf, "id", -1)
        self.count = getattr(leaf, "count", 0.0)


def _run_p1_rna_exp(args):
    """Run Principle 1 ablation on Reeder (2013) with use_tcnt=False in ALL arms
    (full_notcnt, p1_off, p1_off_memrestored) so T_cnt never contaminates the T_ctx ablation."""
    exp, mode = args  # mode in ("full_notcnt", "p1_off", "p1_off_memrestored")
    f_p, n_p, u_p, cats_p = [], [], [], []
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
        L = TrellisSNML(seed=seed) if mode == "full_notcnt" else TrellisP1Off(seed=seed)
        for s in stream:
            L.learn(s)
        if mode == "full_notcnt":
            cats_p.append(len({L.coarse_id(u) for u in L.unit_leaf if u[0] == "w"}))
        else:
            cats_p.append(len({L.coarse_id(u) for u in L.occ_leaves if u[0] == "w"}))
        if mode == "p1_off_memrestored":
            for u in list(L.unit_leaf):
                L.coarse_id(u)
                L.fine_node(u)
            for _, t in items:
                for w in t:
                    L.coarse_id(("w", w))
            l1, r1 = defaultdict(Counter), defaultdict(Counter)
            for s in stream:
                seq = [BOS] + [("w", w) for w in s] + [EOS]
                for j in range(1, len(seq) - 1):
                    l1[seq[j]][seq[j - 1]] += 1.0
                    r1[seq[j]][seq[j + 1]] += 1.0
            L.unit_leaf = {
                u: (_MemShim({"L1": dict(l1[u]), "R1": dict(r1[u])}, lf) if u[0] == "w" else lf)
                for u, lf in L.unit_leaf.items()
            }
        sc = [L.score(t, use_tcnt=False) for _, t in items]
        lo, hi = min(sc), max(sc)
        scaled = [3.0 if hi == lo else 1.0 + 4.0 * (v - lo) / (hi - lo) for v in sc]
        sf = sum(sv for (ty, _), sv in zip(items, scaled) if ty == "familiar") / sum(1 for ty, _ in items if ty == "familiar")
        sn = sum(sv for (ty, _), sv in zip(items, scaled) if ty == "novel") / sum(1 for ty, _ in items if ty == "novel")
        su = sum(sv for (ty, _), sv in zip(items, scaled) if ty not in ("familiar", "novel")) / sum(1 for ty, _ in items if ty not in ("familiar", "novel"))
        f_p.append(sf); n_p.append(sn); u_p.append(su)
    fm, nm, um = sum(f_p) / len(f_p), sum(n_p) / len(n_p), sum(u_p) / len(u_p)
    R = (fm - nm) / (fm - um) if (fm - um) > 1e-9 else 0.0
    return mode, f"E{exp}", {
        "n": len(f_p), "fam": round(fm, 3), "nov": round(nm, 3), "ung": round(um, 3),
        "fam_nov": round(fm - nm, 3), "nov_ung": round(nm - um, 3),
        "R": round(R, 3), "avg_cats": round(sum(cats_p) / len(cats_p), 2),
    }


def _run_p3_ctrl_seed(args):
    """Evaluate raw head-pair lookup controls (raw_anchor and raw_global) against
    T_cnt concept generalization on the exact same trained TrellisSNML model & RNG."""
    name, split, seed = args
    mod = G1 if name == "G1" else G2
    corp = mod.load_corpus(seed, 1000)
    train_set = {tuple(s) for s, _ in corp["train"]}
    train_tags = {tuple(mod.TAG[w] for w in s) for s, _ in corp["train"]}
    obs_pairs = set()
    for s, _ in corp["train"]:
        for i in range(len(s)):
            for j in range(i + 1, len(s)):
                obs_pairs.add((s[i], s[j]))
    L = TrellisSNML(seed=seed)
    for s, _ in corp["train"]:
        L.learn(s)

    by_anchor_l = defaultdict(set)
    by_anchor_r = defaultdict(set)
    by_global_l = defaultdict(set)
    by_global_r = defaultdict(set)
    for (al, ar, lh, rh, kind), _ in L.cnt_counts.items():
        by_anchor_l[(al, ar, kind, rh)].add(lh)
        by_anchor_r[(al, ar, kind, lh)].add(rh)
        by_global_l[rh].add(lh)
        by_global_r[lh].add(rh)

    orig_fn = L._cnt_concept_partners
    res = {"seed": seed}
    for mode in ("raw_anchor", "raw_global"):
        if mode == "raw_anchor":
            def _raw_anchor(ckey, lh, rh, kind="adj"):
                return (
                    by_anchor_l.get((ckey[1], ckey[2], kind, rh), {lh}),
                    by_anchor_r.get((ckey[1], ckey[2], kind, lh), {rh}),
                )
            L._cnt_concept_partners = _raw_anchor
        else:
            def _raw_global(ckey, lh, rh, kind="adj"):
                return by_global_l.get(rh, {lh}), by_global_r.get(lh, {rh})
            L._cnt_concept_partners = _raw_global
        res[mode] = eval_arm(L, train_set, train_tags, mod.TAG, mod.judge, seed, use_cnt=True, obs_pairs=obs_pairs)
    L._cnt_concept_partners = orig_fn
    return name, split, res


def _run_p2_seed(args):
    name, split, seed = args
    mod = G1 if name == "G1" else G2
    gfn = g1_gold if name == "G1" else G2.gold
    corp = mod.load_corpus(seed, 1000)
    train_set = {tuple(s) for s, _ in corp["train"]}
    train_tags = {tuple(mod.TAG[w] for w in s) for s, _ in corp["train"]}
    L = TrellisP2Off(seed=seed)
    for s, _ in corp["train"]:
        L.learn(s)
    tp = fp = fn = pfp = totp = 0
    for s in corp["held"][:500]:
        pred = L.parse(s)
        g = gfn(s)
        tp += len(pred & g); fp += len(pred - g); fn += len(g - pred); totp += len(pred)
        for a, b in (pred - g):
            if a == 0 and s[b - 1] in ("that", "with", "at", "to", "in"):
                pfp += 1
    rec = tp / max(tp + fn, 1)
    prec = tp / max(tp + fp, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    full_gen = eval_arm(L, train_set, train_tags, mod.TAG, mod.judge, seed, use_cnt=True)
    return name, split, {
        "seed": seed, "parse_rec": rec, "parse_prec": prec, "parse_f1": f1,
        "pref_fp": pfp / max(totp, 1), "full": full_gen,
    }


def main():
    t0 = time.time()
    out = {
        "full_notcnt_rna13": {},
        "p1_off_rna13": {},
        "p1_off_memrestored_rna13": {},
        "p2_off_g1g2": {},
    }

    # 1. Principle 1 ablation on Reeder E1-E4 (all arms with use_tcnt=False to isolate pure T_ctx!)
    p1_jobs = [(e, mode) for mode in ("full_notcnt", "p1_off", "p1_off_memrestored") for e in (1, 2, 3, 4)]
    with ProcessPoolExecutor(max_workers=4) as ex:
        for mode, k, v in ex.map(_run_p1_rna_exp, p1_jobs):
            out[f"{mode}_rna13"][k] = v
    print("Full (use_tcnt=False) RNA13:", out["full_notcnt_rna13"], flush=True)
    print("P1-off (use_tcnt=False) RNA13:", out["p1_off_rna13"], flush=True)
    print("P1-off mem-restored (use_tcnt=False) RNA13:", out["p1_off_memrestored_rna13"], flush=True)

    # 2. Principle 2 off (forced binarization) on G1 & G2 (fresh12 + prior18)
    splits = {
        "fresh12": [2003, 2011, 2017, 2027, 2029, 2039, 2053, 2063, 2069, 2081, 2083, 2087],
        "prior18": [
            641, 643, 647, 653, 659, 661,
            701, 709, 719, 727, 733, 739,
            809, 811, 821, 823, 827, 829,
        ],
    }
    jobs = [(name, sp, s) for name in ("G1", "G2") for sp, seeds in splits.items() for s in seeds]
    bucket = {name: {sp: [] for sp in splits} for name in ("G1", "G2")}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for name, sp, row in ex.map(_run_p2_seed, jobs):
            bucket[name][sp].append(row)
            print(
                f"  P2-off {name}/{sp:7s} s{row['seed']}: F1={row['parse_f1']:.3f} rec={row['parse_rec']:.3f} "
                f"pfp={row['pref_fp']:.4f} | New={row['full']['distinct_new']:4d} "
                f"Syn={row['full']['syn_share']:.3f} Sem|Syn={row['full']['sem_given_syn']:.3f}",
                flush=True,
            )
    for name in ("G1", "G2"):
        out["p2_off_g1g2"][name] = {}
        for sp in splits:
            rows = sorted(bucket[name][sp], key=lambda r: r["seed"])
            summ = {}
            for k in ("parse_rec", "parse_prec", "parse_f1", "pref_fp"):
                m, ci = mean_ci([r[k] for r in rows])
                summ[k] = [round(m, 4), round(ci, 4)]
            for k in ("distinct_new", "syn_share", "sem_given_syn"):
                m, ci = mean_ci([r["full"][k] for r in rows])
                summ[k] = [round(m, 4), round(ci, 4)]
            out["p2_off_g1g2"][name][sp] = {"rows": rows, "summary": summ}
            print(f"SUMMARY P2-off {name}/{sp}: {json.dumps(summ)}", flush=True)

    out_path = os.path.join(ROOT, "experiments", "v3", "results", "snml_v2", "ablations.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

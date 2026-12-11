"""Comprehensive 12-Blind-Seed Grammar Benchmark (G1 & G2) for Upgraded Two-Tree SNML TRELLIS.
Evaluates:
  - Incremental learning curves over n in [25, 50, 100, 200, 350, 500, 750, 1000, 1500, 2000]:
      * Held-out Parse F1, Precision, Recall (500 held-out sentences, 0 gold trees in training!)
      * Top-down Generation: distinct novel strings, Syntactic accuracy, Sem|Syn (1,200 draws)
  - Full adversarial baseline suite at n=1,000 and n=2,000:
      * Full (learned)
      * True Cat (diagnostic: true POS tags held constant with same bidirectional closure)
      * Shuffled (ctrl: Full's own final cluster sizes randomly permuted across words)
      * Parse Off (per-word singletons during parsing, closure on)
      * Counting (Review v21 baseline: no categories, no closure — merge commonest adjacent pair >= 2)
      * Backward TP (unsupervised incremental backward-TP greedy bracketer)
      * Right-branching
  - G1 Zero-shot unseen semantic-pair 2AFC (surface-unseen & lemma-unseen, frequency-matched foils)

Saves JSON to: experiments/v3/results/snml_v2/v21_grammar_blind12.json
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.environ.setdefault("TRELLIS_CWP_BUILD", "/coc/flash10/ksingara3/cobweb-private-trellis-main/build-trellis-snml")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "v3", "diag"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "v3"))

import r230_grammar as G1
import r234_grammar2 as G2
from run_snml_g1g2 import SPLITS, g1_gold, _lemma, mean_ci
from trellis2.trellis_snml import TrellisSNML, BOS, EOS

CKPTS = [25, 50, 100, 200, 350, 500, 750, 1000, 1500, 2000]


class _FakeNode:
    """Lightweight node wrapper for fixed-category / singleton / counting controls."""
    __slots__ = ("id", "av", "children", "count")

    def __init__(self, nid: int):
        self.id = nid
        self.av = {}
        self.children = []
        self.count = 1.0


class ControlledTrellis(TrellisSNML):
    """Exact ablation subclass of TrellisSNML supporting fixed word_map, no_cat (Parse Off),
    and counting (Review v21: no categories, no closure, merge commonest pair >= 2)."""

    def __init__(self, seed=0, word_map=None, no_cat=False, counting=False, **kw):
        super().__init__(seed=seed, **kw)
        self.word_map = word_map
        self.no_cat = no_cat
        self.counting = counting
        self._fmap = {}
        self._fid_to_units = defaultdict(set)

    def _get_fnode(self, key):
        if key not in self._fmap:
            self._fmap[key] = _FakeNode(1000000 + len(self._fmap))
        return self._fmap[key]

    def coarse_node(self, u):
        if self.no_cat:
            if u not in self.unit_counts and u not in self.unit_leaf:
                return None
            nd = self._get_fnode(("S", u))
            self._fid_to_units[nd.id].add(u)
            return nd
        if self.word_map is not None and u[0] == "w":
            lbl = self.word_map.get(u[1], f"UNK:{u[1]}")
            nd = self._get_fnode(("M", lbl))
            self._fid_to_units[nd.id].add(u)
            return nd
        return super().coarse_node(u)

    def _subtree_units(self, node):
        if isinstance(node, _FakeNode):
            return list(self._fid_to_units.get(node.id, ()))
        return super()._subtree_units(node)

    def _pair_score(self, frontier, idx):
        if self.counting:
            u_a = frontier[idx][2]
            u_b = frontier[idx + 1][2]
            na = self.coarse_node(u_a)
            nb = self.coarse_node(u_b)
            if na is None or nb is None:
                return -10.0
            cb_id = f"C{nb.id}"
            c = self._r1_concept_dist(na).get(cb_id, 0.0)
            return c if c >= 2.0 else -10.0
        return super()._pair_score(frontier, idx)


def _true_pos_map(gname: str):
    """Exact fine grammatical word categories (oracle diagnostic, as in Table 3)."""
    m = {}
    for w, e in G1.LEX.items():
        if e[0] == "n":
            m[w] = "NN"
        elif e[0] == "adj":
            m[w] = "JJ"
        elif e[0] == "det":
            m[w] = "DT"
        elif e[0] == "prep":
            m[w] = "IN_vpp"
        elif e[0] == "v":
            _, fr, _, _, _ = G1.VERBS[e[1]]
            m[w] = f"V_{fr}"
    if gname == "G2":
        m["with"] = "IN_with"
        m["at"] = "IN_at"
        m["that"] = "WDT"
    return m


def eval_parse(learner, held, gold_fn):
    tp = fp = fn = 0
    for s in held:
        pred = learner.parse(s)
        g = gold_fn(s)
        tp += len(pred & g)
        fp += len(pred - g)
        fn += len(g - pred)
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"f1": round(f1, 4), "p": round(p, 4), "r": round(r, 4)}


def eval_right_branching(held, gold_fn):
    tp = fp = fn = 0
    for s in held:
        n = len(s)
        pred = {(i, n) for i in range(1, n - 1)}
        g = gold_fn(s)
        tp += len(pred & g)
        fp += len(pred - g)
        fn += len(g - pred)
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return round(f1, 4)


def eval_backward_tp(train, held, gold_fn):
    bg = Counter()
    uni = Counter()
    for s in train:
        for i in range(len(s)):
            uni[s[i]] += 1
            if i > 0:
                bg[(s[i - 1], s[i])] += 1
    tp = fp = fn = 0
    for s in held:
        n = len(s)
        fr = [(i, i + 1, s[i], s[i]) for i in range(n)]
        pred = set()
        while len(fr) > 2:
            best_i = -1
            best_sc = -1.0
            for i in range(len(fr) - 1):
                a_r = fr[i][3]
                b_l = fr[i + 1][2]
                sc = bg[(a_r, b_l)] / max(uni[b_l], 1)
                if sc > best_sc:
                    best_sc = sc
                    best_i = i
            if best_i < 0 or best_sc <= 0.0:
                break
            a0, _, al, _ = fr[best_i]
            _, b1, _, br = fr[best_i + 1]
            if 2 <= b1 - a0 < n:
                pred.add((a0, b1))
            fr[best_i : best_i + 2] = [(a0, b1, al, br)]
        g = gold_fn(s)
        tp += len(pred & g)
        fp += len(pred - g)
        fn += len(g - pred)
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return round(f1, 4)


def eval_generation(learner, seen_set, judge_fn, seed, n_draws=1200):
    rng = random.Random(seed + 77777)
    distinct_new = set()
    syn = sem = 0
    for _ in range(n_draws):
        s = learner.generate(rng)
        if not s:
            continue
        t = tuple(s)
        if t in seen_set:
            continue
        distinct_new.add(t)
        reg, _ = judge_fn(s)
        if reg == "syn":
            syn += 1
        elif reg == "sem":
            syn += 1
            sem += 1
    # Evaluate unique novel strings for clean rates
    syn_u = sem_u = 0
    for t in distinct_new:
        reg, _ = judge_fn(list(t))
        if reg == "syn":
            syn_u += 1
        elif reg == "sem":
            syn_u += 1
            sem_u += 1
    nu = max(len(distinct_new), 1)
    return {
        "distinct_new": len(distinct_new),
        "syn": round(syn_u / nu, 4),
        "sem_given_syn": round(sem_u / syn_u, 4) if syn_u else 0.0,
        "sem_all": round(sem_u / nu, 4),
    }


def eval_g1_zeroshot_2afc(learner, train_sents, seed):
    """Frequency-matched zero-shot unseen semantic-pair 2AFC on G1 (surface-unseen & lemma-unseen)."""
    rng = random.Random(seed + 55555)
    seen_surf_vn = set()
    seen_lem_vn = set()
    noun_freq = Counter()
    for s in train_sents:
        for w in s:
            if w in G1.LEX and G1.LEX[w][0] == "n":
                noun_freq[w] += 1
        # Parse verb + object noun in G1
        for i, w in enumerate(s):
            if w in G1.LEX and G1.LEX[w][0] == "v":
                for j in range(i + 1, len(s)):
                    if s[j] in G1.LEX and G1.LEX[s[j]][0] == "n":
                        seen_surf_vn.add((w, s[j]))
                        seen_lem_vn.add((_lemma(w), _lemma(s[j])))
                        break

    # Build surface-unseen and lemma-unseen valid (v, det, n) pairs with frequency-matched invalid foil n'
    nouns_by_type = defaultdict(list)
    for w, e in G1.LEX.items():
        if e[0] == "n" and noun_freq[w] >= 2:
            nouns_by_type[(e[1], e[2])].append(w)

    surf_accs, lem_accs = [], []
    for v_base, (v_sg, fr, subj_tys, obj_tys, prep) in G1.VERBS.items():
        if fr != "vt" or not obj_tys:
            continue
        for v_form, num in ((v_sg, "sg"), (v_base, "pl")):
            if ("w", v_form) not in learner.unit_leaf:
                continue
            valid_ns = [w for ty in obj_tys for nm in ("sg", "pl") for w in nouns_by_type[(ty, nm)]]
            invalid_ns = [w for ty in G1.NOUNS if ty not in obj_tys for nm in ("sg", "pl") for w in nouns_by_type[(ty, nm)]]
            if not valid_ns or not invalid_ns:
                continue
            for n_good in valid_ns:
                if (v_form, n_good) in seen_surf_vn:
                    continue
                # Frequency-matched foil of same number
                ng_num = G1.LEX[n_good][2]
                same_num_bad = [w for w in invalid_ns if G1.LEX[w][2] == ng_num]
                if not same_num_bad:
                    continue
                n_bad = min(same_num_bad, key=lambda w: abs(noun_freq[w] - noun_freq[n_good]))
                det = "the"
                subj = "boy" if num == "sg" else "boys"
                s_good = ["the", subj, v_form, det, n_good]
                s_bad = ["the", subj, v_form, det, n_bad]
                p = learner.choice_prob(s_good, s_bad, boundary=True)
                surf_accs.append(p)
                if (_lemma(v_form), _lemma(n_good)) not in seen_lem_vn:
                    lem_accs.append(p)
    return {
        "surface_unseen": round(sum(surf_accs) / len(surf_accs), 4) if surf_accs else 0.5,
        "surface_n": len(surf_accs),
        "lemma_unseen": round(sum(lem_accs) / len(lem_accs), 4) if lem_accs else 0.5,
        "lemma_n": len(lem_accs),
    }


def run_seed(args):
    gname, seed = args
    t0 = time.time()
    if gname == "G1":
        corp = G1.load_corpus(seed, 2000)
        gold_fn, judge_fn = g1_gold, G1.judge
    else:
        corp = G2.load_corpus(seed, 2000)
        gold_fn, judge_fn = G2.gold, G2.judge
    train = [s for s, _ in corp["train"]]
    held = corp["held"][:500]

    # 1. Full learner with complete learning curve n=25..2000
    L = TrellisSNML(seed=seed)
    seen = set()
    curve = {}
    snap_cats_1000 = None
    zs_1000 = None
    for idx, s in enumerate(train, 1):
        seen.add(tuple(s))
        L.learn(s)
        if idx in CKPTS:
            pe = eval_parse(L, held, gold_fn)
            ge = eval_generation(L, seen, judge_fn, seed + idx, n_draws=1200)
            curve[str(idx)] = {**pe, **ge, "n_cats": L._n_word_cats()}
            if idx == 1000:
                snap_cats_1000 = {u[1]: L.coarse_id(u) for u in L.unit_leaf if u[0] == "w"}
                if gname == "G1":
                    zs_1000 = eval_g1_zeroshot_2afc(L, train[:1000], seed)

    zs_2000 = eval_g1_zeroshot_2afc(L, train[:2000], seed) if gname == "G1" else None

    # 2. Adversarial baselines at n=1000 (standard benchmark point) AND n=2000
    # True Cat (diagnostic)
    L_true = ControlledTrellis(seed=seed, word_map=_true_pos_map(gname))
    # Shuffled (Full's own final n=1000 cluster sizes shuffled across words)
    ws = sorted(snap_cats_1000.keys())
    labs = [snap_cats_1000[w] for w in ws]
    random.Random(99 + seed).shuffle(labs)
    L_shuf = ControlledTrellis(seed=seed, word_map=dict(zip(ws, labs)))
    # Parse Off (singletons during parsing, closure on)
    L_poff = ControlledTrellis(seed=seed, no_cat=True)
    # Counting (Review v21: no categories, no closure, merge commonest pair >= 2)
    L_cnt = ControlledTrellis(seed=seed, no_cat=True, counting=True)

    bl_1000, bl_2000 = {}, {}
    for name, mod in (("true_cat", L_true), ("shuffled", L_shuf), ("parse_off", L_poff), ("counting", L_cnt)):
        for idx, s in enumerate(train, 1):
            mod.learn(s)
            if idx == 1000:
                bl_1000[name] = eval_parse(mod, held, gold_fn)["f1"]
            elif idx == 2000:
                bl_2000[name] = eval_parse(mod, held, gold_fn)["f1"]

    bl_1000["backward_tp"] = eval_backward_tp(train[:1000], held, gold_fn)
    bl_2000["backward_tp"] = eval_backward_tp(train[:2000], held, gold_fn)
    rb = eval_right_branching(held, gold_fn)
    bl_1000["right_branch"] = rb
    bl_2000["right_branch"] = rb

    out = {
        "grammar": gname,
        "seed": seed,
        "curve": curve,
        "baselines_1000": bl_1000,
        "baselines_2000": bl_2000,
        "zeroshot_1000": zs_1000,
        "zeroshot_2000": zs_2000,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(
        f"[{gname} s={seed}] 1000: Full={curve['1000']['f1']:.3f} True={bl_1000['true_cat']:.3f} "
        f"Shuf={bl_1000['shuffled']:.3f} Cnt={bl_1000['counting']:.3f} POff={bl_1000['parse_off']:.3f} "
        f"BTP={bl_1000['backward_tp']:.3f} | Syn={curve['1000']['syn']:.3f} Sem|Syn={curve['1000']['sem_given_syn']:.3f} | "
        f"2000: Full={curve['2000']['f1']:.3f} Syn={curve['2000']['syn']:.3f} Sem|Syn={curve['2000']['sem_given_syn']:.3f} ({out['elapsed_s']}s)",
        flush=True,
    )
    return out


def main():
    t0 = time.time()
    seeds = SPLITS["fresh12"]
    jobs = [(g, s) for g in ("G1", "G2") for s in seeds]
    rows = []
    out_dir = os.path.join(ROOT, "experiments", "v3", "results", "snml_v2")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "v21_grammar_blind12.json")
    n_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 12))
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(run_seed, j) for j in jobs]
        for f in as_completed(futs):
            rows.append(f.result())
            with open(out_path, "w", encoding="utf-8") as fp:
                json.dump({"seeds": seeds, "ckpts": CKPTS, "per_seed": rows}, fp)

    summary = {"G1": {}, "G2": {}}
    for g in ("G1", "G2"):
        sub = [r for r in rows if r["grammar"] == g]
        summary[g]["curve"] = {}
        for ck in CKPTS:
            k = str(ck)
            summary[g]["curve"][k] = {
                m: [round(x, 4) for x in mean_ci([r["curve"][k][m] for r in sub])]
                for m in ("f1", "p", "r", "syn", "sem_given_syn", "distinct_new")
            }
        for tag in ("baselines_1000", "baselines_2000"):
            summary[g][tag] = {
                b: [round(x, 4) for x in mean_ci([r[tag][b] for r in sub])]
                for b in ("true_cat", "shuffled", "parse_off", "counting", "backward_tp", "right_branch")
            }
        if g == "G1":
            for tag in ("zeroshot_1000", "zeroshot_2000"):
                summary[g][tag] = {
                    m: [round(x, 4) for x in mean_ci([r[tag][m] for r in sub])]
                    for m in ("surface_unseen", "lemma_unseen")
                }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"seeds": seeds, "ckpts": CKPTS, "summary": summary, "per_seed": rows}, f, indent=2)

    print("\n================ BLIND-12 SUMMARY ================")
    for g in ("G1", "G2"):
        print(f"\n--- {g} (n=12 blind seeds, mean ± 95% t-CI) ---")
        for ck in CKPTS:
            c = summary[g]["curve"][str(ck)]
            print(
                f"  n={ck:4d} | F1={c['f1'][0]:.3f}±{c['f1'][1]:.3f} (P={c['p'][0]:.3f} R={c['r'][0]:.3f}) | "
                f"Syn={c['syn'][0]:.3f}±{c['syn'][1]:.3f} Sem|Syn={c['sem_given_syn'][0]:.3f}±{c['sem_given_syn'][1]:.3f} "
                f"new={c['distinct_new'][0]:.0f}"
            )
        for tag in ("baselines_1000", "baselines_2000"):
            b = summary[g][tag]
            print(f"  {tag}: " + " | ".join(f"{k}={v[0]:.3f}±{v[1]:.3f}" for k, v in b.items()))
        if g == "G1":
            for tag in ("zeroshot_1000", "zeroshot_2000"):
                z = summary[g][tag]
                print(f"  {tag}: surf={z['surface_unseen'][0]:.3f}±{z['surface_unseen'][1]:.3f} lem={z['lemma_unseen'][0]:.3f}±{z['lemma_unseen'][1]:.3f}")
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

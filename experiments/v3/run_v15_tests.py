"""Reproducible Review-v15 tests for frozen Zero-Weight Two-Tree SNML TRELLIS
(src/trellis2/trellis_snml.py, UNMODIFIED):

  1. Grammar category ablations (G1 & G2 on blind Fresh12* 2003-2087 and Prior18):
       - full (reproduces heldout_g1g2.json)
       - no_cat (strict singleton categories during parsing, normal halting)
       - no_cat_forced_bin (strict singleton categories, forced binary)
       - chunk_cat_off (word categories kept; each chunk type stays its own singleton)
  2. True 4th cell of the 2x2 parsing-vs-scoring matrix (`parse_no_cat_score_cat`):
       - strict singleton categories during parsing, normal T_ctx categories during scoring
       - evaluated on full TN07 (N=174), Saffran (2001) (N=92), Reeder (2013) (N=73),
         Knowlton & Squire (1996) (N=18), GG99, and G02.
  3. TN07 Size mechanism & T_ctx class-recovery verification (Day 5, cls vs clsc):
       - stored chunks per tested phrase (with vs without categories)
       - A->B closure rise in bits without categories (Size vs Control)
       - T_ctx word-pair class recovery accuracy (Size vs Control)
       - TN07 Size D5 phrase effect under chunk_cat_off
  4. Fully strict no-categories check on Reeder E1-E4 (leaf memory read from
     per-word unit_counts rather than shared T_ctx leaves).

Writes:
  experiments/v3/results/snml_v2/v15_tests.json
"""
from __future__ import annotations

import itertools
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

import psych_agl as AGL
import psych_g02 as G02
import psych_gg99 as GG99
import psych_rna13 as RNA13_BASE
import psych_rna13b as RNA13
import psych_s01 as S01
import psych_tn07 as TN07
import r230_grammar as G1
import r234_grammar2 as G2
from run_psych_dissociation import _SingletonNode
from run_snml_g1g2 import SPLITS, g1_gold, mean_ci
from trellis2.trellis_snml import BOS, EOS, TrellisSNML, _predictability_dict


class V15Trellis(TrellisSNML):
    """Frozen TrellisSNML subclass supporting v15 ablations without modifying trellis_snml.py."""

    MODE = "full"
    FORCED_BIN = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._in_score = False
        self._n_w_cache = None

    def _invalidate_cache(self):
        super()._invalidate_cache()
        self._n_w_cache = None

    def _n_word_cats(self) -> int:
        if self._n_w_cache is None:
            if self.MODE in ("no_cat", "fully_strict_no_cat") or (
                self.MODE == "parse_no_cat_score_cat" and not self._in_score
            ):
                self._n_w_cache = max(sum(1 for u in self.unit_leaf if u[0] == "w"), 2)
            else:
                self._n_w_cache = super()._n_word_cats()
        return self._n_w_cache

    def _use_singleton_for(self, u) -> bool:
        if self.MODE in ("no_cat", "fully_strict_no_cat"):
            return True
        if self.MODE == "parse_no_cat_score_cat":
            return not self._in_score
        if self.MODE == "chunk_cat_off":
            return isinstance(u, tuple) and len(u) > 0 and u[0] != "w"
        return False

    def coarse_node(self, u):
        if self._use_singleton_for(u):
            uc = self.unit_counts.get(u)
            return _SingletonNode(u, uc) if uc is not None else None
        return super().coarse_node(u)

    def _subtree_units(self, node):
        if isinstance(node, _SingletonNode):
            return [node.u]
        return super()._subtree_units(node)

    def _r1_concept_dist(self, node):
        if isinstance(node, _SingletonNode):
            self._ensure_cache()
            if node.id in self._r1_cat_cache:
                return self._r1_cat_cache[node.id]
            dist = Counter()
            for nbr, cnt in self.frontier_r1.get(node.u, {}).items():
                if nbr == EOS or nbr == BOS:
                    dist[nbr] += cnt
                else:
                    dist[self.coarse_id(nbr)] += cnt
            self._r1_cat_cache[node.id] = dist
            return dist
        return super()._r1_concept_dist(node)

    def _word_r1_concept_dist(self, node):
        if isinstance(node, _SingletonNode):
            raw = node.av.get("R1") or {}
            dist = Counter()
            for nbr, cnt in raw.items():
                if nbr == EOS or nbr == BOS:
                    dist[nbr] += cnt
                elif isinstance(nbr, tuple) and nbr[0] == "w":
                    dist[self.coarse_id(nbr)] += cnt
            return dist
        return super()._word_r1_concept_dist(node)

    def _word_l1_concept_dist(self, node):
        if isinstance(node, _SingletonNode):
            raw = node.av.get("L1") or {}
            dist = Counter()
            for nbr, cnt in raw.items():
                if nbr == EOS or nbr == BOS:
                    dist[nbr] += cnt
                elif isinstance(nbr, tuple) and nbr[0] == "w":
                    dist[self.coarse_id(nbr)] += cnt
            return dist
        return super()._word_l1_concept_dist(node)

    def parse(self, tokens, return_trace: bool = False):
        if not self.FORCED_BIN:
            return super().parse(tokens, return_trace=return_trace)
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

    def score(self, tokens, boundary: bool = True, use_tcnt: bool = True) -> float:
        if self.MODE == "parse_no_cat_score_cat":
            self._in_score = True
            self._invalidate_cache()
            try:
                return super().score(tokens, boundary=boundary, use_tcnt=use_tcnt)
            finally:
                self._in_score = False
                self._invalidate_cache()
        if self.MODE != "fully_strict_no_cat":
            return super().score(tokens, boundary=boundary, use_tcnt=use_tcnt)

        # Fully strict: use per-word unit_counts for BOTH categories AND leaf memory!
        toks = list(tokens)
        seq = ([BOS] + [("w", w) for w in toks] + [EOS]) if boundary else [("w", w) for w in toks]
        n = len(seq)
        if n < 2:
            return 0.0
        coarse_ids = [self.coarse_id(u) for u in seq]
        word_units = [u for u in self.unit_counts if u[0] == "w"]
        v_cat = max(len(word_units), 2)
        v_tok = max(len(word_units), 2)
        n_tok_tot = max(sum(self.unit_last_w.get(u, 0.0) for u in word_units), 1.0)
        n_chk_tot = sum(self.chunk_span_counts.values())
        total = 0.0
        steps = 0
        for i in range(1, n):
            u_prev, u_cur = seq[i - 1], seq[i]
            c_prev, c_cur = coarse_ids[i - 1], coarse_ids[i]
            if u_prev == BOS:
                uc = self.unit_counts.get(u_cur) or {}
                bos_c = (uc.get("L1") or {}).get(BOS, 0.0)
                cat_lp = math.log(max((bos_c + 1.0 / v_cat) / (self.n_sents + 1.0), 1e-12))
                mem_lp = math.log((bos_c + 1.0) / (self.n_sents / v_tok + 1.0)) if self.n_sents > 0 else 0.0
            elif u_cur == EOS:
                np_ = self.coarse_node(u_prev)
                if np_ is not None:
                    r1c = self._word_r1_concept_dist(np_)
                    p_c = (r1c.get(EOS, 0.0) + 1.0 / v_cat) / (sum(r1c.values()) + 1.0)
                else:
                    p_c = 1.0 / v_cat
                cat_lp = math.log(max(p_c, 1e-12))
                uc = self.unit_counts.get(u_prev) or {}
                eos_l = (uc.get("R1") or {}).get(EOS, 0.0)
                mem_lp = math.log((eos_l + 1.0) / (self.n_sents / v_tok + 1.0)) if self.n_sents > 0 else 0.0
            else:
                np_ = self.coarse_node(u_prev)
                nc = self.coarse_node(u_cur)
                if np_ is not None:
                    r1c = self._word_r1_concept_dist(np_)
                    pc_f = (r1c.get(c_cur, 0.0) + 1.0 / v_cat) / (sum(r1c.values()) + 1.0)
                else:
                    pc_f = 1.0 / v_cat
                if nc is not None:
                    l1c = self._word_l1_concept_dist(nc)
                    pc_b = (l1c.get(c_prev, 0.0) + 1.0 / v_cat) / (sum(l1c.values()) + 1.0)
                else:
                    pc_b = 1.0 / v_cat
                cat_lp = 0.5 * math.log(max(pc_f, 1e-12)) + 0.5 * math.log(max(pc_b, 1e-12))

                ucp = self.unit_counts.get(u_prev) or {}
                c_bg = (ucp.get("R1") or {}).get(u_cur, 0.0)
                mem_lp = 0.5 * math.log(max((c_bg + 1.0) / (n_tok_tot / (v_tok * v_tok) + 1.0), 1e-12))
                if n_chk_tot > 0 and i >= 2 and seq[i - 2] != BOS:
                    tri = (seq[i - 2][1], u_prev[1], u_cur[1])
                    c3 = self.chunk_span_counts.get(tri, 0.0)
                    ucp2 = self.unit_counts.get(seq[i - 2]) or {}
                    c_bg_prev = (ucp2.get("R1") or {}).get(u_prev, 0.0)
                    p_tri_cond = (c3 + 1.0 / v_tok) / (c_bg_prev + 1.0)
                    mem_lp += 0.5 * math.log(max(p_tri_cond * v_tok, 1e-12))

            gap_lp = 0.0
            if i >= 2 and seq[i - 2] != BOS and u_cur != EOS:
                a_tok, b_tok = seq[i - 2][1], u_cur[1]
                tot_ga = self.gap_a_tot.get(a_tok, 0.0)
                if tot_ga > 1.0:
                    uca = self.unit_counts.get(seq[i - 2]) or {}
                    pi_adj = _predictability_dict(uca.get("R1") or {})
                    pi_gap = sum((c / tot_ga) ** 2 for (aa, _), c in self.gap_counts.items() if aa == a_tok)
                    wg = max(0.0, pi_gap - pi_adj) * ((1.0 - pi_adj) ** 2)
                    if wg > 0.0:
                        p_gap = (self.gap_counts[(a_tok, b_tok)] + 1.0 / v_tok) / (tot_ga + 1.0)
                        gap_lp = wg * math.log(max(p_gap, 1e-12))
            total += 0.5 * cat_lp + 0.5 * mem_lp + gap_lp
            steps += 1

        if not boundary and 2 <= len(toks) <= 4 and n_chk_tot > 0:
            cw = self.chunk_span_counts.get(tuple(toks), 0.0)
            total += 0.5 * math.log((cw + 1.0) / (n_chk_tot / (v_tok * v_tok) + 1.0))

        base = total / max(steps, 1)
        if use_tcnt and len(toks) >= 2 and self.t_cnt.root.count > 0.0:
            _, _, merges, _ = self.parse(toks, return_trace=True)
            cnt_vals = []
            for left, right, _, _, _, _ in merges:
                lh = self._tree_left_head(left[4])
                rh = self._tree_right_head(right[4])
                if self._is_func_word(lh) or self._is_func_word(rh):
                    continue
                lo = self.tcnt_pair_logodds(lh, rh)
                if lo != 0.0:
                    cnt_vals.append(lo)
            if cnt_vals:
                base += 0.5 * (sum(cnt_vals) / len(cnt_vals))
        return base


def _make_cls(mode: str, forced_bin: bool = False):
    class _Sub(V15Trellis):
        MODE = mode
        FORCED_BIN = forced_bin
    return _Sub


# ------------------------------------------------------------------ #
# 1. Grammar ablations (G1 & G2, Fresh12* & Prior18)
# ------------------------------------------------------------------ #
def _grammar_worker(args):
    gname, split, seed, arm_name, mode, forced_bin = args
    mod = G1 if gname == "G1" else G2
    gfn = g1_gold if gname == "G1" else G2.gold
    corp = mod.load_corpus(seed, 1000)
    cls = _make_cls(mode, forced_bin)
    L = cls(seed=seed)
    for s, _ in corp["train"]:
        L.learn(s)
    tp = fp = fn = 0
    for s in corp["held"][:500]:
        pred = L.parse(s)
        g = gfn(s)
        tp += len(pred & g)
        fp += len(pred - g)
        fn += len(g - pred)
    rec = tp / max(tp + fn, 1)
    prec = tp / max(tp + fp, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return gname, split, seed, arm_name, round(f1, 4)


def run_grammar_ablations(ex: ProcessPoolExecutor):
    hg = json.load(open(os.path.join(ROOT, "experiments", "v3", "results", "snml_v2", "heldout_g1g2.json")))
    arms = [
        ("no_cat", "no_cat", False),
        ("no_cat_forced_bin", "no_cat", True),
        ("chunk_cat_off", "chunk_cat_off", False),
    ]
    jobs = []
    for gname in ("G1", "G2"):
        for split in ("fresh12", "prior18"):
            for seed in SPLITS[split]:
                for arm_name, mode, fb in arms:
                    jobs.append((gname, split, seed, arm_name, mode, fb))
    raw = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for gname in ("G1", "G2"):
        for split in ("fresh12", "prior18"):
            for r in hg[gname][split]["rows"]:
                raw[gname][split]["full"][int(r["seed"])] = round(float(r["parse_f1"]), 4)
    for gname, split, seed, arm_name, f1 in ex.map(_grammar_worker, jobs):
        raw[gname][split][arm_name][seed] = f1

    out = {}
    all_arms = ["full", "no_cat", "no_cat_forced_bin", "chunk_cat_off"]
    for gname in ("G1", "G2"):
        out[gname] = {}
        for split in ("fresh12", "prior18"):
            seeds = SPLITS[split]
            full_xs = [raw[gname][split]["full"][s] for s in seeds]
            sp_out = {}
            for arm_name in all_arms:
                xs = [raw[gname][split][arm_name][s] for s in seeds]
                m, ci = mean_ci(xs)
                entry = {"mean": round(m, 4), "ci95": round(ci, 4), "by_seed": {str(s): raw[gname][split][arm_name][s] for s in seeds}}
                if arm_name != "full":
                    diffs = [f - a for f, a in zip(full_xs, xs)]
                    dm, dci = mean_ci(diffs)
                    wins = sum(1 for d in diffs if d > 0)
                    entry["full_minus_arm"] = {"mean": round(dm, 4), "ci95": round(dci, 4), "full_wins": wins, "n": len(seeds)}
                sp_out[arm_name] = entry
            out[gname][split] = sp_out
    return out


# ------------------------------------------------------------------ #
# 2. TN07 worker (4th cell + mechanism + chunk_cat_off)
# ------------------------------------------------------------------ #
def _tn07_worker(args):
    mode, cond, p_idx, ps, sent_items, phr_items, cond_idx, measure_mech = args
    seed = 20000 + 100 * cond_idx + p_idx
    rng = random.Random(seed)
    L = _make_cls(mode)(seed=seed)

    def eval_day():
        p_acc = 100.0 * sum(L.choice_prob(g, b, boundary=False) for g, b, *_ in phr_items) / len(phr_items)
        s_acc = 100.0 * sum(L.choice_prob(g, b, boundary=True) for g, b, *_ in sent_items) / len(sent_items)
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

    mech = None
    if measure_mech:
        # 1) Stored chunks per tested grammatical phrase (2-word phrases)
        chk_counts = [L.chunk_span_counts.get(tuple(g), 0.0) for g, b, *_ in phr_items]
        mean_chk = sum(chk_counts) / max(len(chk_counts), 1)
        # 2) Closure per ground-truth class A..F
        cls_tbl = TN07.T3 if cond == "cls" else TN07.T1
        cl_by_class = {}
        for cname, words in cls_tbl.items():
            vals = []
            for w in words:
                nd = L.coarse_node(("w", w))
                if nd is not None:
                    vals.append(L._closure(nd))
            cl_by_class[cname] = sum(vals) / max(len(vals), 1)
        # 3) T_ctx word-pair class recovery accuracy (using real T_ctx coarse_id)
        w2c = {w: cname for cname, ws in cls_tbl.items() for w in ws}
        all_w = sorted(w2c.keys())
        correct_pairs = 0
        tot_pairs = 0
        for w1, w2 in itertools.combinations(all_w, 2):
            same_true = (w2c[w1] == w2c[w2])
            same_pred = (L.coarse_id(("w", w1)) == L.coarse_id(("w", w2)))
            if same_true == same_pred:
                correct_pairs += 1
            tot_pairs += 1
        mech = {
            "mean_stored_chunks_per_phrase": mean_chk,
            "closure_by_class": cl_by_class,
            "closure_B_minus_A": cl_by_class["B"] - cl_by_class["A"],
            "pair_class_acc": correct_pairs / max(tot_pairs, 1),
            "n_cats": len({L.coarse_id(("w", w)) for w in all_w}),
        }
    return mode, cond, seed, d1_p, d1_s, d5_p, d5_s, mech


def _s01_worker(args):
    mode, group, i = args
    if group == "adult":
        seed, passes_per_sess = 5000 + i, 8
    elif group == "child":
        seed, passes_per_sess = 6000 + i, (6 if i < 15 else 8)
    elif group == "adult_ctrl":
        seed, passes_per_sess = 7000 + i, 0
    else:
        seed, passes_per_sess = 8000 + i, 0

    rng = random.Random(f"s01-{group}-{seed}")
    L = _make_cls(mode)(seed=seed)

    def score_rule(test_num):
        by_r = defaultdict(float)
        tot = 0.0
        for r, g, b in S01.RULE_TESTS[test_num]:
            v = L.choice_prob(g, b, boundary=True)
            by_r[str(r)] += v
            tot += v
        return tot, dict(by_r)

    def score_frag():
        by_p = defaultdict(float)
        tot = 0.0
        for ph, _, g, b in S01.FRAG:
            v = L.choice_prob(g, b, boundary=False)
            by_p[ph] += v
            tot += v
        return tot, dict(by_p)

    for _ in range(passes_per_sess):
        p = [list(s) for s in S01.SENTS]
        rng.shuffle(p)
        for s in p:
            L.learn(s)
    rt1, rt1_r = score_rule(1)
    for _ in range(passes_per_sess):
        p = [list(s) for s in S01.SENTS]
        rng.shuffle(p)
        for s in p:
            L.learn(s)
    rt2, rt2_r = score_rule(2)
    frag, frag_p = score_frag()
    return group, seed, rt1, rt1_r, rt2, rt2_r, frag, frag_p


def _welch_one_sided(a, b):
    res = stats.ttest_ind(a, b, equal_var=False, alternative="greater")
    return {"diff": round(sum(a) / len(a) - sum(b) / len(b), 3), "t": round(float(res.statistic), 3), "p": float(res.pvalue)}


def _welch_two_sided(a, b):
    res = stats.ttest_ind(a, b, equal_var=False, alternative="two-sided")
    return {"diff": round(sum(a) / len(a) - sum(b) / len(b), 3), "t": round(float(res.statistic), 3), "p": float(res.pvalue)}


def _onesamp_one_sided(a, mu):
    res = stats.ttest_1samp(a, popmean=mu, alternative="greater")
    return {"mean": round(sum(a) / len(a), 3), "t": round(float(res.statistic), 3), "p": float(res.pvalue)}


def _eval_reeder(mode: str):
    out = {}
    for exp in (1, 2, 3, 4):
        f_p, n_p, u_p = [], [], []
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
            L = _make_cls(mode)(seed=seed)
            for s in stream:
                L.learn(s)
            sc = [L.score(t) for _, t in items]
            lo, hi = min(sc), max(sc)
            scaled = [3.0 if hi == lo else 1.0 + 4.0 * (v - lo) / (hi - lo) for v in sc]
            sf = sum(sv for (ty, _), sv in zip(items, scaled) if ty == "familiar") / sum(1 for ty, _ in items if ty == "familiar")
            sn = sum(sv for (ty, _), sv in zip(items, scaled) if ty == "novel") / sum(1 for ty, _ in items if ty == "novel")
            su = sum(sv for (ty, _), sv in zip(items, scaled) if ty not in ("familiar", "novel")) / sum(1 for ty, _ in items if ty not in ("familiar", "novel"))
            f_p.append(sf); n_p.append(sn); u_p.append(su)
        fm, nm, um = sum(f_p) / len(f_p), sum(n_p) / len(n_p), sum(u_p) / len(u_p)
        out[f"E{exp}"] = {
            "fam": round(fm, 3), "nov": round(nm, 3), "ung": round(um, 3),
            "gap_pts": round(fm - nm, 3), "nov_ung": round(nm - um, 3),
            "R": round((fm - nm) / max(fm - um, 1e-9), 3),
        }
    return out


def _eval_ks96(mode: str):
    cells = {c: [] for c in ("GH", "GL", "NGH", "NGL")}
    for seed in AGL.SEEDS:
        rng = random.Random(f"agl-{seed}")
        seq = [s for s in AGL.TRAIN23 for _ in range(2)]
        rng.shuffle(seq)
        L = _make_cls(mode)(seed=seed)
        for s in seq:
            L.learn(list(s))
        sc = [L.score(list(s)) for _, s, _ in AGL.ITEMS]
        en = AGL.endorse(sc, random.Random(f"agl-endorse-{seed}"))
        for c in cells:
            cells[c].append(100.0 * sum(e for e, it in zip(en, AGL.ITEMS) if it[0] == c) / 8.0)
    g_ng = [0.5 * (cells["GH"][i] + cells["GL"][i]) - 0.5 * (cells["NGH"][i] + cells["NGL"][i]) for i in range(len(AGL.SEEDS))]
    h_l = [0.5 * (cells["GH"][i] + cells["NGH"][i]) - 0.5 * (cells["GL"][i] + cells["NGL"][i]) for i in range(len(AGL.SEEDS))]
    return {
        "G_minus_NG": round(sum(g_ng) / len(g_ng), 2),
        "G_minus_NG_p": float(stats.ttest_1samp(g_ng, 0.0, alternative="greater").pvalue),
        "H_minus_L": round(sum(h_l) / len(h_l), 2),
        "H_minus_L_p": float(stats.ttest_1samp(h_l, 0.0, alternative="greater").pvalue),
    }


def main():
    t0 = time.time()
    # 0. Fast sanity checks first (Reeder + KS96 4th cell & fully strict Reeder B3)
    rna_4th = _eval_reeder("parse_no_cat_score_cat")
    ks_4th = _eval_ks96("parse_no_cat_score_cat")
    rna_fully_strict = _eval_reeder("fully_strict_no_cat")
    print("[0/4] Reeder 4th cell:", rna_4th, "KS96 4th cell:", ks_4th, flush=True)
    print("      Reeder fully_strict_no_cat (B3):", rna_fully_strict, flush=True)

    with ProcessPoolExecutor(max_workers=16) as ex:
        # 1. Grammar ablations (Fresh12* + Prior18 on G1 & G2)
        t_g = time.time()
        gram = run_grammar_ablations(ex)
        print(f"[1/4] Grammar ablations done in {time.time() - t_g:.1f}s", flush=True)
        for g in ("G1", "G2"):
            for sp in ("fresh12", "prior18"):
                d = gram[g][sp]
                print(
                    f"  {g} {sp}: full={d['full']['mean']:.3f} | no_cat={d['no_cat']['mean']:.3f} "
                    f"(diff {d['no_cat']['full_minus_arm']['mean']:+.3f}±{d['no_cat']['full_minus_arm']['ci95']:.3f}, "
                    f"{d['no_cat']['full_minus_arm']['full_wins']}/{d['no_cat']['full_minus_arm']['n']}) | "
                    f"no_cat_bin={d['no_cat_forced_bin']['mean']:.3f} | "
                    f"chunk_off={d['chunk_cat_off']['mean']:.3f} "
                    f"(diff {d['chunk_cat_off']['full_minus_arm']['mean']:+.3f}±{d['chunk_cat_off']['full_minus_arm']['ci95']:.3f})",
                    flush=True,
                )

        # 2. TN07: full 4th cell (N=174) + mechanism (cls/clsc for full, no_cat, chunk_cat_off)
        t_tn = time.time()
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
                tn_jobs.append(("parse_no_cat_score_cat", cond, p_idx, sets[cond], sent_items, phr, c_idx, False))
        for m in ("full", "no_cat", "chunk_cat_off"):
            for cond in ("cls", "clsc"):
                phr = phr_fams[2]
                c_idx = TN07.ORDER.index(cond)
                for p_idx in range(17):
                    tn_jobs.append((m, cond, p_idx, sets[cond], sent_items, phr, c_idx, True))

        tn_by_mode = defaultdict(lambda: defaultdict(list))
        for mode, cond, seed, d1_p, d1_s, d5_p, d5_s, mech in ex.map(_tn07_worker, tn_jobs):
            tn_by_mode[mode][cond].append({"seed": seed, "d1_phr": d1_p, "d1_sent": d1_s, "d5_phr": d5_p, "d5_sent": d5_s, "mech": mech})
        print(f"[2/4] TN07 4th cell + mechanism done in {time.time() - t_tn:.1f}s", flush=True)

        # Evaluate 4th cell TN07 criteria
        tn4 = tn_by_mode["parse_no_cat_score_cat"]
        tn4_conds = {}
        for exp_c, ctrl_c, label in [
            ("opt", "optc", "Opt"), ("rep", "repc", "Rep"), ("mov", "movc", "Move"),
            ("cls", "clsc", "Size"), ("comb", "combc", "Comb"), ("c5", "c5c", "Comb5%"),
        ]:
            e_d1p = [r["d1_phr"] for r in tn4[exp_c]]; c_d1p = [r["d1_phr"] for r in tn4[ctrl_c]]
            e_d5p = [r["d5_phr"] for r in tn4[exp_c]]; c_d5p = [r["d5_phr"] for r in tn4[ctrl_c]]
            e_d1s = [r["d1_sent"] for r in tn4[exp_c]]; c_d1s = [r["d1_sent"] for r in tn4[ctrl_c]]
            e_d5s = [r["d5_sent"] for r in tn4[exp_c]]; c_d5s = [r["d5_sent"] for r in tn4[ctrl_c]]
            tn4_conds[label] = {
                "d1_diff": round(sum(e_d1p) / len(e_d1p) - sum(c_d1p) / len(c_d1p), 1),
                "d5_diff": round(sum(e_d5p) / len(e_d5p) - sum(c_d5p) / len(c_d5p), 1),
                "d5_p2s": _welch_two_sided(e_d5p, c_d5p)["p"],
                "d5_p1s": _welch_one_sided(e_d5p, c_d5p)["p"],
                "sent_d1_diff": round(sum(e_d1s) / len(e_d1s) - sum(c_d1s) / len(c_d1s), 1),
                "sent_d5_diff": round(sum(e_d5s) / len(e_d5s) - sum(c_d5s) / len(c_d5s), 1),
            }
        # Summarize TN07 mechanism
        mech_out = {}
        for m in ("full", "no_cat", "chunk_cat_off"):
            e_d5p = [r["d5_phr"] for r in tn_by_mode[m]["cls"]]
            c_d5p = [r["d5_phr"] for r in tn_by_mode[m]["clsc"]]
            m_entry = {"size_d5_diff": round(sum(e_d5p) / len(e_d5p) - sum(c_d5p) / len(c_d5p), 2), "size_d5_p2s": _welch_two_sided(e_d5p, c_d5p)["p"]}
            for cond, cname in (("cls", "size_lang"), ("clsc", "ctrl_lang")):
                ms = [r["mech"] for r in tn_by_mode[m][cond]]
                m_entry[cname] = {
                    "stored_chunks_per_phrase": round(sum(x["mean_stored_chunks_per_phrase"] for x in ms) / len(ms), 2),
                    "closure_A": round(sum(x["closure_by_class"]["A"] for x in ms) / len(ms), 3),
                    "closure_B": round(sum(x["closure_by_class"]["B"] for x in ms) / len(ms), 3),
                    "closure_B_minus_A": round(sum(x["closure_B_minus_A"] for x in ms) / len(ms), 3),
                    "pair_class_acc": round(sum(x["pair_class_acc"] for x in ms) / len(ms), 4),
                    "n_cats": round(sum(x["n_cats"] for x in ms) / len(ms), 2),
                }
            mech_out[m] = m_entry
        print("  TN07 4th cell Size:", tn4_conds["Size"], flush=True)
        print("  TN07 Mechanism:", json.dumps(mech_out, indent=2), flush=True)

        # 3. Saffran (2001) 4th cell (N=92)
        t_s01 = time.time()
        s01_jobs = []
        for g, n_p in [("adult", 29), ("adult_ctrl", 24), ("child", 29), ("child_ctrl", 10)]:
            for i in range(n_p):
                s01_jobs.append(("parse_no_cat_score_cat", g, i))
        s01_raw = defaultdict(list)
        for group, seed, rt1, rt1_r, rt2, rt2_r, frag, frag_p in ex.map(_s01_worker, s01_jobs):
            s01_raw[group].append({"seed": seed, "RT1": rt1, "RT2": rt2, "Frag": frag, "Frag_phrases": frag_p})
        ad = s01_raw["adult"]
        ad_fr_p = {p: [r["Frag_phrases"][p] for r in ad] for p in ("A", "B", "C")}
        s3_pass = (
            _onesamp_one_sided(ad_fr_p["B"], 4.0)["p"] < 0.05
            and _onesamp_one_sided(ad_fr_p["C"], 4.0)["p"] < 0.05
            and (sum(ad_fr_p["A"]) / len(ad)) < (sum(ad_fr_p["B"]) / len(ad))
            and (sum(ad_fr_p["A"]) / len(ad)) < (sum(ad_fr_p["C"]) / len(ad))
        )
        s01_4th = {
            "RT1": round(sum(r["RT1"] for r in ad) / len(ad), 2),
            "RT2": round(sum(r["RT2"] for r in ad) / len(ad), 2),
            "Frag": round(sum(r["Frag"] for r in ad) / len(ad), 2),
            "Frag_A": round(sum(ad_fr_p["A"]) / len(ad), 2),
            "Frag_B": round(sum(ad_fr_p["B"]) / len(ad), 2),
            "Frag_C": round(sum(ad_fr_p["C"]) / len(ad), 2),
            "S3_pass": bool(s3_pass),
        }
        print(f"[3/4] Saffran 4th cell done in {time.time() - t_s01:.1f}s: {s01_4th}", flush=True)

    out = {
        "elapsed_s": round(time.time() - t0, 1),
        "grammar_ablations": gram,
        "fourth_cell_parse_no_cat_score_cat": {
            "tn07_conditions": tn4_conds,
            "s01_adult": s01_4th,
            "rna13": rna_4th,
            "ks96": ks_4th,
        },
        "tn07_mechanism": mech_out,
        "fully_strict_no_cat_rna13": rna_fully_strict,
    }
    out_path = os.path.join(ROOT, "experiments", "v3", "results", "snml_v2", "v15_tests.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {out_path} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()

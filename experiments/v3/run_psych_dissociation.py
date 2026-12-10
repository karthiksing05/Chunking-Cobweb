"""Strict 2x2 parsing-vs-scoring category ablation and chunk-memory ablation suite
across all 7 human paradigms for frozen Zero-Weight SNML TRELLIS
(src/trellis2/trellis_snml.py, UNMODIFIED).

Arms evaluated alongside `full` (loaded from psych_verified.json):
  1. `score_no_cat`:       normal T_ctx during learning/parsing; strictly singleton
                           word categories during score() (keeps transition strength).
  2. `no_span_readout`:    normal T_ctx during learning/parsing; committed
                           chunk_span_counts = 0 in score().
  3. `strict_no_cat`:      strictly singleton word categories during BOTH learning/parsing
                           and score() (no shared T_ctx leaves even on identical contexts).
  4. `parse_no_cat_noctx`: strictly singleton word categories during learning/parsing,
                           and l_ctx deleted in score() (isolates parsing effect on TN07 Size).
  5. `no_ctx_readout`:     normal T_ctx during learning/parsing; l_ctx deleted in score()
                           (documents confound between categories and transition strength).

Also computes Reeder E1-E2 nov-ung with use_tcnt=False under `strict_no_cat` to
compare against Full and P1-off cleanly.

Writes:
  experiments/v3/results/snml_v2/psych_dissociation.json
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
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
sys.path.insert(0, os.path.join(ROOT, "experiments", "v3"))

from trellis2.trellis_snml import BOS, EOS, TrellisSNML, _predictability_dict


class _SingletonNode:
    """Strictly unit-specific proxy node (never shares counts across word types)."""
    __slots__ = ("id", "u", "av", "count", "children")

    def __init__(self, u, uc):
        self.id = ("S", u)
        self.u = u
        self.av = uc
        self.count = sum(uc["L1"].values()) or sum(uc["R1"].values()) or 1.0
        self.children = ()


class AblatedTrellis(TrellisSNML):
    """Subclass of frozen TrellisSNML supporting strict 2x2 parsing/scoring
    category ablations and chunk-count ablation without editing trellis_snml.py."""

    MODE = "full"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._in_score = False

    def _strict_active(self) -> bool:
        if self.MODE in ("strict_no_cat", "parse_no_cat_noctx"):
            return True
        if self.MODE == "score_no_cat" and self._in_score:
            return True
        return False

    def coarse_node(self, u):
        if self._strict_active():
            uc = self.unit_counts.get(u)
            return _SingletonNode(u, uc) if uc is not None else None
        return super().coarse_node(u)

    def _subtree_units(self, node):
        if isinstance(node, _SingletonNode):
            return [node.u]
        return super()._subtree_units(node)

    def _r1_concept_dist(self, node):
        if isinstance(node, _SingletonNode):
            dist = Counter()
            for nbr, cnt in self.frontier_r1.get(node.u, {}).items():
                if nbr == EOS or nbr == BOS:
                    dist[nbr] += cnt
                else:
                    dist[self.coarse_id(nbr)] += cnt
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

    def score(self, tokens, boundary: bool = True, use_tcnt: bool = True) -> float:
        if self.MODE == "full":
            return super().score(tokens, boundary=boundary, use_tcnt=use_tcnt)

        use_ctx = self.MODE not in ("no_ctx_readout", "parse_no_cat_noctx")
        use_span = self.MODE != "no_span_readout"

        self._in_score = True
        try:
            toks = list(tokens)
            seq = ([BOS] + [("w", w) for w in toks] + [EOS]) if boundary else [("w", w) for w in toks]
            n = len(seq)
            if n < 2:
                return 0.0

            coarse_ids = [self.coarse_id(u) for u in seq]
            word_units = [u for u in self.unit_leaf if u[0] == "w"]
            v_cat = max(len({self.coarse_id(u) for u in word_units}), 2)
            v_tok = max(len(word_units), 2)
            n_tok_tot = max(sum(self.unit_last_w.get(u, 0.0) for u in word_units), 1.0)
            n_chk_tot = sum(self.chunk_span_counts.values()) if use_span else 0.0

            total = 0.0
            steps = 0

            for i in range(1, n):
                u_prev = seq[i - 1]
                u_cur = seq[i]
                c_prev = coarse_ids[i - 1]
                c_cur = coarse_ids[i]

                if u_prev == BOS:
                    if use_ctx:
                        cn = self.coarse_node(u_cur)
                        bos_c = (cn.av.get("L1") or {}).get(BOS, 0.0) if cn is not None else 0.0
                        cat_lp = math.log(max((bos_c + 1.0 / v_cat) / (self.n_sents + 1.0), 1e-12))
                    else:
                        cat_lp = 0.0
                    lf = self.unit_leaf.get(u_cur)
                    bos_l = (lf.av.get("L1") or {}).get(BOS, 0.0) if lf is not None else 0.0
                    mem_lp = math.log((bos_l + 1.0) / (self.n_sents / v_tok + 1.0)) if self.n_sents > 0 else 0.0
                elif u_cur == EOS:
                    if use_ctx:
                        np_ = self.coarse_node(u_prev)
                        if np_ is not None:
                            r1c = self._word_r1_concept_dist(np_)
                            p_c = (r1c.get(EOS, 0.0) + 1.0 / v_cat) / (sum(r1c.values()) + 1.0)
                        else:
                            p_c = 1.0 / v_cat
                        cat_lp = math.log(max(p_c, 1e-12))
                    else:
                        cat_lp = 0.0
                    lf = self.unit_leaf.get(u_prev)
                    eos_l = (lf.av.get("R1") or {}).get(EOS, 0.0) if lf is not None else 0.0
                    mem_lp = math.log((eos_l + 1.0) / (self.n_sents / v_tok + 1.0)) if self.n_sents > 0 else 0.0
                else:
                    if use_ctx:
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
                    else:
                        cat_lp = 0.0

                    lfp = self.unit_leaf.get(u_prev)
                    c_bg = (lfp.av.get("R1") or {}).get(u_cur, 0.0) if lfp is not None else 0.0
                    mem_lp = 0.5 * math.log(max((c_bg + 1.0) / (n_tok_tot / (v_tok * v_tok) + 1.0), 1e-12))
                    if use_span and n_chk_tot > 0 and i >= 2 and seq[i - 2] != BOS:
                        tri = (seq[i - 2][1], u_prev[1], u_cur[1])
                        c3 = self.chunk_span_counts.get(tri, 0.0)
                        lfp2 = self.unit_leaf.get(seq[i - 2])
                        c_bg_prev = (lfp2.av.get("R1") or {}).get(u_prev, 0.0) if lfp2 is not None else 0.0
                        p_tri_cond = (c3 + 1.0 / v_tok) / (c_bg_prev + 1.0)
                        mem_lp += 0.5 * math.log(max(p_tri_cond * v_tok, 1e-12))

                gap_lp = 0.0
                if i >= 2 and seq[i - 2] != BOS and u_cur != EOS:
                    a_tok = seq[i - 2][1]
                    b_tok = u_cur[1]
                    tot_ga = self.gap_a_tot.get(a_tok, 0.0)
                    if tot_ga > 1.0:
                        lfa = self.unit_leaf.get(seq[i - 2])
                        pi_adj = _predictability_dict(lfa.av.get("R1") or {}) if lfa is not None else 0.0
                        pi_gap = sum((c / tot_ga) ** 2 for (aa, _), c in self.gap_counts.items() if aa == a_tok)
                        wg = max(0.0, pi_gap - pi_adj) * ((1.0 - pi_adj) ** 2)
                        if wg > 0.0:
                            p_gap = (self.gap_counts[(a_tok, b_tok)] + 1.0 / v_tok) / (tot_ga + 1.0)
                            gap_lp = wg * math.log(max(p_gap, 1e-12))

                total += (0.5 * cat_lp if use_ctx else 0.0) + 0.5 * mem_lp + gap_lp
                steps += 1

            if use_span and not boundary and 2 <= len(toks) <= 4 and n_chk_tot > 0:
                cw = self.chunk_span_counts.get(tuple(toks), 0.0)
                total += 0.5 * math.log((cw + 1.0) / (n_chk_tot / (v_tok * v_tok) + 1.0))

            base = total / max(steps, 1)
        finally:
            self._in_score = False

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


def _run_arm_subprocess(mode: str, tmp_json: str):
    code = f"""
import sys, os, builtins
sys.path.insert(0, {os.path.join(ROOT, 'src')!r})
sys.path.insert(0, {os.path.join(ROOT, 'experiments', 'v3')!r})
import run_psych_dissociation as RPD
import run_snml_psych as RSP

class _ArmTrellis(RPD.AblatedTrellis):
    MODE = {mode!r}

RSP.TrellisSNML = _ArmTrellis

_orig_open = open
target_path = os.path.join({ROOT!r}, "experiments", "v3", "results", "snml_v2", "psych_verified.json")
def _patched_open(path, *args, **kwargs):
    if os.path.abspath(str(path)) == os.path.abspath(target_path) and args and "w" in args[0]:
        return _orig_open({tmp_json!r}, *args, **kwargs)
    return _orig_open(path, *args, **kwargs)

builtins.open = _patched_open
RSP.main()
"""
    env = dict(os.environ)
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    subprocess.run([sys.executable, "-c", code], env=env, check=True)
    return json.load(open(tmp_json))


def _welch_greater(a, b):
    res = stats.ttest_ind(a, b, equal_var=False, alternative="greater")
    diff = sum(a) / len(a) - sum(b) / len(b)
    return {"diff": round(float(diff), 4), "t": round(float(res.statistic), 3), "p": float(res.pvalue)}


def _eval_rna13_registered(arm_rna):
    out = {}
    for e in ("E1", "E2"):
        d = arm_rna[e]
        nov_ung = d["paired_nov_vs_ung"]["mean"]
        fam_ung = d["fam"] - d["ung"]
        p_nu = d["paired_nov_vs_ung"]["p"]
        out[e] = {
            "pass": bool(p_nu < 0.05 and nov_ung >= 0.5 and fam_ung >= 0.5 and abs(d["R"]) < 0.25),
            "R": d["R"], "gap_pts": d["gap_pts"], "nov_ung": round(nov_ung, 3),
        }
    gaps = {e: [p["gap_pts"] for p in arm_rna[e]["participants"]] for e in ("E1", "E2", "E3", "E4")}
    w32 = _welch_greater(gaps["E3"], gaps["E2"])
    w43 = _welch_greater(gaps["E4"], gaps["E3"])
    for e, w in (("E3", w32), ("E4", w43)):
        d = arm_rna[e]
        p_fn = d["paired_fam_vs_nov"]["p"]
        p_nu = d["paired_nov_vs_ung"]["p"]
        out[e] = {
            "pass": bool(p_fn < 0.05 and p_nu < 0.05 and w["p"] < 0.05 and w["diff"] > 0),
            "R": d["R"], "gap_pts": d["gap_pts"], "vs_prev_welch": w,
        }
    return out


def _summarize_arm(d):
    tn_crits = {k: v for k, v in d["tn07"]["criteria"].items() if isinstance(v, bool)}
    s01_c = d["s01"]["criteria"]
    return {
        "rna13_reg": _eval_rna13_registered(d["rna13"]),
        "s01": {
            "RT1": d["s01"]["adult"]["RT1"], "RT2": d["s01"]["adult"]["RT2"], "Frag": d["s01"]["adult"]["Frag"],
            "child_Frag": d["s01"]["child"]["Frag"],
            "S1": s01_c["S1_pass"], "S2": s01_c["S2_pass"], "S3": s01_c["S3_pass"], "S4": s01_c["S4_pass"], "S5": s01_c["S5_pass"],
            "adult_passed": s01_c["adult_passed"],
        },
        "tn07": {
            "passed": sum(1 for v in tn_crits.values() if v),
            "total": len(tn_crits),
            "size_d5_diff": d["tn07"]["conditions"]["Size"]["diff"],
            "size_d5_p2s": d["tn07"]["conditions"]["Size"]["d5_welch_two_sided"]["p"],
            "criteria": tn_crits,
        },
        "frank10": {
            "E1_r": d["frank10"]["f1"]["r"], "E1_curve": d["frank10"]["f1"]["model"],
            "E2_r": d["frank10"]["f2"]["r"], "E2_curve": d["frank10"]["f2"]["model"],
            "E3_r": d["frank10"]["f3"]["r"], "E3_curve": d["frank10"]["f3"]["model"],
        },
        "ks96": {
            "G_minus_NG": d["ks96"]["G_minus_NG"], "G_minus_NG_p": d["ks96"]["G_minus_NG_test"]["p"],
            "H_minus_L": d["ks96"]["H_minus_L"], "H_minus_L_p": d["ks96"]["H_minus_L_test"]["p"],
        },
        "san96": {"i1_wins": d["san96"]["i1"]["wins"], "i2_wins": d["san96"]["i2"]["wins"]},
        "gg99": {e: d["gg99"][e]["wins"] for e in ("E1", "E2", "E3")},
        "g02": {s: {"D": v["D_mean"], "raw_gap": v["raw_gap_mean"]} for s, v in d["g02"]["cells"].items()},
    }


def _eval_registered_m_tests(full_d, off_d):
    out = {}
    for mname, e in (("RNA13_M1", "E1"), ("RNA13_M2", "E2")):
        g_full = [p["gap_pts"] for p in full_d["rna13"][e]["participants"]]
        g_off = [p["gap_pts"] for p in off_d["rna13"][e]["participants"]]
        w = _welch_greater(g_off, g_full)
        out[mname] = {"pass": bool(w["p"] < 0.05 and w["diff"] > 0), "full_gap": full_d["rna13"][e]["gap_pts"],
                      "off_gap": off_d["rna13"][e]["gap_pts"], "welch": w}
    for mname, col in (("S01_M1_RT2", "RT2"), ("S01_M2_RT1", "RT1")):
        v_full = [p[col] for p in full_d["s01"]["adult"]["participants"]]
        v_off = [p[col] for p in off_d["s01"]["adult"]["participants"]]
        w = _welch_greater(v_full, v_off)
        out[mname] = {"pass": bool(w["p"] < 0.05 and w["diff"] > 0), "full": full_d["s01"]["adult"][col],
                      "off": off_d["s01"]["adult"][col], "welch": w}
    sz = off_d["tn07"]["conditions"]["Size"]
    d1_pres = bool(sz["d1_welch"]["p"] < 0.05 and sz["d1_welch"]["diff"] >= 4.0)
    d5_pres = bool(sz["d5_welch"]["p"] < 0.05 and sz["d5_welch"]["diff"] >= 4.0)
    out["TN07_M1"] = {
        "pass": bool(d1_pres or d5_pres),
        "off_size_d1_diff": sz["d1_welch"]["diff"], "off_size_d1_p": sz["d1_welch"]["p"],
        "off_size_d5_diff": sz["diff"], "off_size_d5_p": sz["d5_welch"]["p"],
    }
    out["GG99_C1"] = {
        e: ("chunks_suffice" if (full_d["gg99"][e]["pass"] and off_d["gg99"][e]["pass"]) else
            ("concepts_needed" if full_d["gg99"][e]["pass"] else "neither"))
        for e in ("E1", "E2", "E3")
    }
    out["G02_C1"] = {
        "full_raw_gaps": [full_d["g02"]["cells"][s]["raw_gap_mean"] for s in ("2", "6", "12", "24")],
        "off_raw_gaps": [off_d["g02"]["cells"][s]["raw_gap_mean"] for s in ("2", "6", "12", "24")],
    }
    return out


def _eval_rna13_notcnt_strict():
    """Evaluate Reeder E1-E2 nov-ung with use_tcnt=False under strict_no_cat."""
    import random
    import psych_rna13 as RNA13_BASE
    import psych_rna13b as RNA13

    class _StrictNoCat(AblatedTrellis):
        MODE = "strict_no_cat"

    out = {}
    for exp in (1, 2):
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
            L = _StrictNoCat(seed=seed)
            for s in stream:
                L.learn(s)
            sc = [L.score(t, boundary=True, use_tcnt=False) for _, t in items]
            lo, hi = min(sc), max(sc)
            scaled = [3.0 if hi == lo else 1.0 + 4.0 * (v - lo) / (hi - lo) for v in sc]
            sf = sum(sv for (ty, _), sv in zip(items, scaled) if ty == "familiar") / sum(1 for ty, _ in items if ty == "familiar")
            sn = sum(sv for (ty, _), sv in zip(items, scaled) if ty == "novel") / sum(1 for ty, _ in items if ty == "novel")
            su = sum(sv for (ty, _), sv in zip(items, scaled) if ty not in ("familiar", "novel")) / sum(1 for ty, _ in items if ty not in ("familiar", "novel"))
            f_p.append(sf); n_p.append(sn); u_p.append(su)
        fm = sum(f_p) / len(f_p)
        nm = sum(n_p) / len(n_p)
        um = sum(u_p) / len(u_p)
        out[f"E{exp}"] = {
            "fam": round(fm, 3),
            "nov": round(nm, 3),
            "ung": round(um, 3),
            "nov_ung": round(nm - um, 3),
            "gap_pts": round(fm - nm, 3),
            "R": round((fm - nm) / max(fm - um, 1e-9), 3),
        }
    return out


def main():
    t0 = time.time()
    base = os.path.join(ROOT, "experiments", "v3", "results", "snml_v2")
    full_d = json.load(open(os.path.join(base, "psych_verified.json")))

    rna13_strict_notcnt = _eval_rna13_notcnt_strict()
    print("RNA13 strict_no_cat (use_tcnt=False):", rna13_strict_notcnt, flush=True)

    arms = ["score_no_cat", "no_span_readout", "strict_no_cat", "parse_no_cat_noctx", "no_ctx_readout"]
    tmp_paths = {m: os.path.join(base, f"_tmp_{m}.json") for m in arms}
    arm_data = {"full": full_d}

    with ProcessPoolExecutor(max_workers=5) as ex:
        futs = {m: ex.submit(_run_arm_subprocess, m, tmp_paths[m]) for m in arms}
        for m, f in futs.items():
            arm_data[m] = f.result()

    out = {
        "elapsed_s": round(time.time() - t0, 1),
        "arms": {m: _summarize_arm(d) for m, d in arm_data.items()},
        "registered_m_tests_strict_no_cat": _eval_registered_m_tests(arm_data["full"], arm_data["strict_no_cat"]),
        "registered_m_tests_score_no_cat": _eval_registered_m_tests(arm_data["full"], arm_data["score_no_cat"]),
        "rna13_strict_notcnt": rna13_strict_notcnt,
    }
    out_path = os.path.join(base, "psych_dissociation.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    for p in tmp_paths.values():
        if os.path.exists(p):
            os.remove(p)
    print(f"Wrote {out_path} in {out['elapsed_s']}s")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

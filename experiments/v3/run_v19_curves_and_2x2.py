"""Online grammar learning curves (TRELLIS v1 style: Parse F1 + Generation Syn/Sem
across training sentences) on frozen unmodified TrellisSNML, PLUS the complete
Parse-Off / Score-On (P-S+) cell across all 7 human paradigms to eliminate every
dash from Table 2.

Writes:
  experiments/v3/results/snml_v2/v19_curves_2x2.json
"""
from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.environ.setdefault(
    "TRELLIS_CWP_BUILD",
    "/coc/flash10/ksingara3/cobweb-private-trellis-main/build-trellis-snml",
)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "v3"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "v3", "diag"))

import r230_grammar as G1  # noqa: E402
import r234_grammar2 as G2  # noqa: E402
from trellis2.trellis_snml import TrellisSNML  # noqa: E402
from run_snml_g1g2 import SPLITS, g1_gold  # noqa: E402
import run_psych_dissociation as RPD  # noqa: E402

CHECKPOINTS = [25, 50, 100, 200, 300, 500, 750, 1000]


def _mean_sd_ci(xs):
    n = len(xs)
    m = sum(xs) / max(n, 1)
    if n < 2:
        return {"mean": m, "sd": 0.0, "ci95": 0.0}
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    t_crit = float(stats.t.ppf(0.975, n - 1))
    return {"mean": m, "sd": sd, "ci95": t_crit * sd / math.sqrt(n)}


def _true_class(w: str, gname: str) -> str:
    if gname == "G2":
        if w in ("with", "at"):
            return f"prep_{w}"
        if w == "that":
            return "rel_that"
    e = G1.LEX.get(w)
    if not e:
        return w
    if e[0] == "det":
        return f"det_{e[1]}"
    if e[0] == "adj":
        return "adj"
    if e[0] == "n":
        return f"n_{e[2]}"
    if e[0] == "v":
        frame = G1.VERBS[e[1]][1]
        return f"v_{frame}_{e[2]}"
    if e[0] == "p":
        return f"p_{w}"
    return e[0]


def _ari(true_labels, pred_labels) -> float:
    from collections import Counter
    n = len(true_labels)
    if n < 2:
        return 0.0
    ct = Counter(zip(true_labels, pred_labels))
    a = Counter(true_labels)
    b = Counter(pred_labels)
    c2 = lambda k: k * (k - 1) / 2.0
    sum_ij = sum(c2(v) for v in ct.values())
    sum_i = sum(c2(v) for v in a.values())
    sum_j = sum(c2(v) for v in b.values())
    tot = c2(n)
    exp_idx = sum_i * sum_j / tot if tot > 0 else 0.0
    max_idx = 0.5 * (sum_i + sum_j)
    denom = max_idx - exp_idx
    return (sum_ij - exp_idx) / denom if abs(denom) > 1e-12 else 0.0


def _curve_worker(args):
    gname, split, seed = args
    mod = G1 if gname == "G1" else G2
    gfn = g1_gold if gname == "G1" else G2.gold
    judge_fn = G1.judge if gname == "G1" else G2.judge
    corp = mod.load_corpus(seed, 1000)
    held = corp["held"][:500]
    gold_held = [gfn(s) for s in held]

    L = TrellisSNML(seed=seed)
    seen_train = set()
    cp_set = set(CHECKPOINTS)
    curve = {}

    for idx, (s, _) in enumerate(corp["train"], start=1):
        L.learn(s)
        seen_train.add(tuple(s))
        if idx in cp_set:
            # 1) Held-out Parse F1
            tp = fp = fn = 0
            for hs, gs in zip(held, gold_held):
                pred = L.parse(hs)
                tp += len(pred & gs)
                fp += len(pred - gs)
                fn += len(gs - pred)
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

            # 2) Generation accuracy (1 - errors of commission; 400 draws at intermediate, 1600 at 1000)
            n_draws = 1600 if idx == 1000 else 500
            grng = random.Random(9000 + seed)
            seen_new = set()
            syn_ok = 0
            sem_ok = 0
            for _ in range(n_draws):
                gs_gen = L.generate(grng)
                if not gs_gen:
                    continue
                ts = tuple(gs_gen)
                if ts in seen_train or ts in seen_new:
                    continue
                seen_new.add(ts)
                cls, _ = judge_fn(gs_gen)
                if cls in ("syn", "sem"):
                    syn_ok += 1
                    if cls == "sem":
                        sem_ok += 1
            dn = len(seen_new)
            syn = syn_ok / max(dn, 1)
            sem_g_syn = sem_ok / max(syn_ok, 1)

            # 3) Word-category ARI
            words = sorted(u[1] for u in L.unit_leaf if u[0] == "w")
            t_lbls = [_true_class(w, gname) for w in words]
            p_lbls = [L.coarse_id(("w", w)) for w in words]
            ari = _ari(t_lbls, p_lbls)

            curve[str(idx)] = {
                "parse_f1": round(f1, 4),
                "syn": round(syn, 4),
                "sem_given_syn": round(sem_g_syn, 4),
                "distinct_new": dn,
                "ari": round(ari, 4),
            }
    return gname, split, seed, curve


def _run_parse_off_score_on_psych():
    """Run the EXACT Parse-Off / Score-On (P-S+) cell across all 7 human paradigms
    through run_snml_psych.main()."""
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        tmp_json = tf.name
    code = f"""
import sys, os, builtins
sys.path.insert(0, {os.path.join(ROOT, 'src')!r})
sys.path.insert(0, {os.path.join(ROOT, 'experiments', 'v3')!r})
import run_psych_dissociation as RPD
import run_snml_psych as RSP

class _ParseOffScoreOn(RPD.AblatedTrellis):
    MODE = "parse_no_cat_score_cat"
    def _strict_active(self) -> bool:
        return not self._in_score

RSP.TrellisSNML = _ParseOffScoreOn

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
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[k] = "1"
    subprocess.run([sys.executable, "-c", code], env=env, check=True)
    raw = json.load(open(tmp_json))
    os.unlink(tmp_json)
    return RPD._summarize_arm(raw)


def main():
    t0 = time.time()
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    out_dir = os.path.join(ROOT, "experiments", "v3", "results", "snml_v2")
    os.makedirs(out_dir, exist_ok=True)

    if mode in ("all", "curves"):
        n_workers = min(16, os.cpu_count() or 4)
        print(f"Running online grammar learning curves ({n_workers} workers)...", flush=True)
        tasks = []
        for gname in ("G1", "G2"):
            for split in ("fresh12", "prior18"):
                for seed in SPLITS[split]:
                    tasks.append((gname, split, seed))

        raw_curves = {g: {sp: {} for sp in ("fresh12", "prior18")} for g in ("G1", "G2")}
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for gname, split, seed, curve in ex.map(_curve_worker, tasks):
                raw_curves[gname][split][str(seed)] = curve

        summary = {}
        for gname in ("G1", "G2"):
            summary[gname] = {}
            for split in ("fresh12", "prior18"):
                summary[gname][split] = {}
                for cp in CHECKPOINTS:
                    k = str(cp)
                    rows = [raw_curves[gname][split][str(s)][k] for s in SPLITS[split]]
                    summary[gname][split][k] = {
                        m: _mean_sd_ci([r[m] for r in rows])
                        for m in ("parse_f1", "syn", "sem_given_syn", "ari")
                    }
                print(f"{gname} {split} F1 curve:",
                      [(cp, round(summary[gname][split][str(cp)]["parse_f1"]["mean"], 3)) for cp in CHECKPOINTS],
                      flush=True)
                print(f"{gname} {split} Syn curve:",
                      [(cp, round(summary[gname][split][str(cp)]["syn"]["mean"], 3)) for cp in CHECKPOINTS],
                      flush=True)
                print(f"{gname} {split} Sem|Syn curve:",
                      [(cp, round(summary[gname][split][str(cp)]["sem_given_syn"]["mean"], 3)) for cp in CHECKPOINTS],
                      flush=True)

        c_path = os.path.join(out_dir, "v19_grammar_curves.json")
        with open(c_path, "w") as fh:
            json.dump({
                "checkpoints": CHECKPOINTS,
                "summary": summary,
                "per_seed": raw_curves,
                "elapsed_sec": round(time.time() - t0, 1),
            }, fh, indent=2)
        print(f"Wrote {c_path} in {time.time() - t0:.1f}s", flush=True)

    if mode in ("all", "psych"):
        t1 = time.time()
        print("Running full Parse-Off / Score-On (P-S+) psych suite...", flush=True)
        p_minus_s_plus = _run_parse_off_score_on_psych()
        print("P-S+ summary:",
              "TN07:", p_minus_s_plus["tn07"]["passed"], "size:", p_minus_s_plus["tn07"]["size_d5_diff"],
              "Frank E2 r:", p_minus_s_plus["frank10"]["E2_r"],
              "KS96:", p_minus_s_plus["ks96"]["G_minus_NG"], p_minus_s_plus["ks96"]["H_minus_L"],
              "GG99:", p_minus_s_plus["gg99"], "SAN96:", p_minus_s_plus["san96"], flush=True)
        p_path = os.path.join(out_dir, "v19_p_minus_s_plus.json")
        with open(p_path, "w") as fh:
            json.dump({
                "parse_off_score_on": p_minus_s_plus,
                "elapsed_sec": round(time.time() - t1, 1),
            }, fh, indent=2)
        print(f"Wrote {p_path} in {time.time() - t1:.1f}s", flush=True)


if __name__ == "__main__":
    main()

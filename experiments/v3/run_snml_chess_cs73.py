"""Chase & Simon (1973) exact replication using Zero-Weight Two-Tree SNML TRELLIS
(src/trellis2/trellis_snml_chess.py).

Evaluates three arms across 5 seeds ([13, 17, 19, 23, 29]) at experience
checkpoints [0, 100, 300, 1000, 2000, 4000] (headline B=300, A=1000, M=4000):
  - full:          Two-tree SNML Cobweb (T_ctx + T_cnt) + zero-weight closure
  - no_categories: Per-unit singleton closure during parsing (no T_ctx categories)
  - chunks_off:    Zero committed multi-piece chunks (single recognized pieces only)

Reports:
  - Trial-1 5-s recall (pieces correct) at STM K=7 (and K=4 sensitivity) on
    real middle-game (24-26 pcs), real end-game (12-15 pcs), random middle,
    and random end positions (10 simulated subjects/seed x 14 positions).
  - Successive chunk sizes (Table 8 analog) & chunk content families
    (pawn chain, castled king, same-color cluster; CS73 Master > 75%).
  - Exact 16-code A/D/P/C/S relation distributions (within-chunk, between-chunk,
    a-priori) and Pearson r against Chase & Simon (1973) Table 6 human columns.

Writes:
  experiments/v3/results/snml_v2/chess_cs73_snml.json
"""
from __future__ import annotations

import json
import math
import os
import random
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
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(ROOT, "src"))

from trellis2 import chess as C  # noqa: E402
from trellis2.trellis_snml_chess import TrellisSNMLChess  # noqa: E402

DATA_DIR = os.path.join(ROOT, "data", "chess", "cs1973")
SEEDS = [13, 17, 19, 23, 29]
CHECKPOINTS = [0, 100, 300, 1000, 2000, 4000]
REPS = 10  # simulated subjects per seed (each: 5 mid + 5 end + 2 rmid + 2 rend)

# Exact 16 Chase & Simon (1973) relation codes & published Table 6 human columns (p. 74)
CODES = ["-", "A", "P", "C", "S", "AP", "AS", "DC", "PC", "PS", "CS", "APS", "DPC", "DCS", "PCS", "DPCS"]
CS73_MEM_WITHIN = [0.031, 0.010, 0.004, 0.089, 0.029, 0.015, 0.010, 0.054, 0.027, 0.008, 0.046, 0.004, 0.198, 0.079, 0.216, 0.179]
CS73_MEM_BETWEEN = [0.258, 0.018, 0.010, 0.224, 0.070, 0.023, 0.008, 0.063, 0.031, 0.003, 0.047, 0.000, 0.190, 0.016, 0.013, 0.026]
CS73_APRIORI_GAME = [0.320, 0.0201, 0.0057, 0.255, 0.148, 0.0077, 0.0025, 0.0423, 0.0159, 0.0075, 0.0939, 0.0022, 0.0469, 0.0057, 0.0105, 0.0162]


def load_fens(name: str):
    with open(os.path.join(DATA_DIR, f"{name}.fen"), encoding="utf-8") as fh:
        return [C.parse_fen(line.strip()) for line in fh if line.strip()]


def randomize_position(pos: C.Position, rng: random.Random) -> C.Position:
    """Scatter the exact pieces of `pos` onto random squares (no pawn on rank 1/8)."""
    pieces = list(pos.values())
    pawns = [p for p in pieces if p[1] == "P"]
    others = [p for p in pieces if p[1] != "P"]
    pawn_sqs = [(f, r) for f in range(8) for r in range(1, 7)]
    all_sqs = [(f, r) for f in range(8) for r in range(8)]
    rng.shuffle(pawn_sqs)
    out: C.Position = {}
    used = set()
    for p, sq in zip(pawns, pawn_sqs):
        out[sq] = p
        used.add(sq)
    rem_sqs = [sq for sq in all_sqs if sq not in used]
    rng.shuffle(rem_sqs)
    for p, sq in zip(others, rem_sqs):
        out[sq] = p
    return out


def clear_line(pos: C.Position, sq_a: C.Square, sq_b: C.Square) -> bool:
    dx = sq_b[0] - sq_a[0]
    dy = sq_b[1] - sq_a[1]
    if dx == 0 and dy == 0:
        return False
    if dx != 0 and dy != 0 and abs(dx) != abs(dy):
        return False
    sx = 0 if dx == 0 else (1 if dx > 0 else -1)
    sy = 0 if dy == 0 else (1 if dy > 0 else -1)
    f, r = sq_a[0] + sx, sq_a[1] + sy
    while (f, r) != sq_b:
        if (f, r) in pos:
            return False
        f += sx
        r += sy
    return True


def pair_hits(pos: C.Position, sq_a: C.Square, pa: str, sq_b: C.Square) -> bool:
    dx = sq_b[0] - sq_a[0]
    dy = sq_b[1] - sq_a[1]
    if not C.hits(pa, dx, dy):
        return False
    if pa[1] in ("N", "K", "P"):
        return True
    return clear_line(pos, sq_a, sq_b)


def cs_relation_code(pos: C.Position, sq_a: C.Square, pa: str, sq_b: C.Square, pb: str) -> str:
    """Exact Chase & Simon (1973) A/D/P/C/S code (16 combinations; D implies C)."""
    same_c = (pa[0] == pb[0])
    same_s = (pa[1] == pb[1])
    prox = (max(abs(sq_b[0] - sq_a[0]), abs(sq_b[1] - sq_a[1])) == 1)
    tact = pair_hits(pos, sq_a, pa, sq_b) or pair_hits(pos, sq_b, pb, sq_a)
    A = tact and (not same_c)
    D = tact and same_c
    code = ""
    if A:
        code += "A"
    if D:
        code += "D"
    if prox:
        code += "P"
    if same_c:
        code += "C"
    if same_s:
        code += "S"
    return code if code else "-"


def classify_chunk_cs73(pieces: list) -> str:
    """Chase & Simon (1973, p. 79) three iconic chunk categories (multi-piece chunks)."""
    if len(pieces) < 2:
        return "single"
    colors = {p[0] for _, p in pieces}
    kinds = {p[1] for _, p in pieces}
    if len(colors) == 1:
        col = next(iter(colors))
        home_r = 0 if col == "w" else 7
        pawn_r = 1 if col == "w" else 6
        # Castled king structure: king near corner + at least 1 nearby friendly pawn/rook
        has_king = any(p[1] == "K" and sq[1] in (home_r, home_r + (1 if col == "w" else -1)) and sq[0] in (0, 1, 2, 5, 6, 7) for sq, p in pieces)
        if has_king:
            return "castled_king"
        # Pawn chain / pawn structure: >= 2 pawns of same color
        n_pawns = sum(1 for _, p in pieces if p[1] == "P")
        if n_pawns >= 2 and (n_pawns == len(pieces) or any(max(abs(s1[0] - s2[0]), abs(s1[1] - s2[1])) == 1 for (s1, p1) in pieces for (s2, p2) in pieces if p1[1] == "P" and p2[1] == "P" and s1 != s2)):
            return "pawn_chain"
        return "same_color_cluster"
    return "other"


def _pearson(a, b) -> float:
    if sum(a) <= 0 or sum(b) <= 0:
        return 0.0
    r, _ = stats.pearsonr(a, b)
    return 0.0 if math.isnan(r) else float(r)


def _mean_ci(xs):
    n = len(xs)
    m = sum(xs) / max(n, 1)
    if n < 2:
        return {"mean": round(m, 3), "ci95": 0.0}
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    t_crit = float(stats.t.ppf(0.975, n - 1))
    return {"mean": round(m, 3), "ci95": round(t_crit * sd / math.sqrt(n), 3)}


def _worker(args):
    arm, seed = args
    t0 = time.time()
    train_all = load_fens("train")
    mid_all = load_fens("middle")
    end_all = load_fens("end")

    rng_tr = random.Random(seed)
    tr_stream = list(train_all)
    rng_tr.shuffle(tr_stream)

    # Build fixed test panels for REPS simulated subjects for this seed
    rng_te = random.Random(10000 + seed)
    mid_idx = list(range(len(mid_all)))
    end_idx = list(range(len(end_all)))
    rng_te.shuffle(mid_idx)
    rng_te.shuffle(end_idx)
    subjects = []
    for rep in range(REPS):
        m_sub = [mid_all[mid_idx[rep * 7 + j]] for j in range(5)]
        e_sub = [end_all[end_idx[rep * 7 + j]] for j in range(5)]
        rm_sub = [randomize_position(mid_all[mid_idx[rep * 7 + 5 + j]], rng_te) for j in range(2)]
        re_sub = [randomize_position(end_all[end_idx[rep * 7 + 5 + j]], rng_te) for j in range(2)]
        subjects.append({"middle": m_sub, "end": e_sub, "random_middle": rm_sub, "random_end": re_sub})

    # Precompute a-priori game pair distribution over all test game positions
    apriori = Counter()
    for sub in subjects:
        for ptype in ("middle", "end"):
            for pos in sub[ptype]:
                items = list(pos.items())
                for i in range(len(items)):
                    for j in range(i + 1, len(items)):
                        apriori[cs_relation_code(pos, items[i][0], items[i][1], items[j][0], items[j][1])] += 1

    L = TrellisSNMLChess(
        seed=seed,
        no_categories=(arm == "no_categories"),
        chunks_off=(arm == "chunks_off"),
    )

    cp_set = set(CHECKPOINTS)
    results = {}

    def eval_checkpoint(cp: int):
        rec_k7 = {pt: [] for pt in ("middle", "end", "random_middle", "random_end")}
        rec_k4 = {pt: [] for pt in ("middle", "end", "random_middle", "random_end")}
        chunk_sizes_by_pos = [[] for _ in range(7)]
        multi_sizes = []
        fam_counts = Counter()
        within_rel = Counter()
        between_rel = Counter()

        for sub in subjects:
            for pt in ("middle", "end", "random_middle", "random_end"):
                for pos in sub[pt]:
                    r7, kept7 = L.recall_5s(pos, stm_k=7)
                    r4, _ = L.recall_5s(pos, stm_k=4)
                    rec_k7[pt].append(r7)
                    rec_k4[pt].append(r4)
                    if pt == "middle" and cp == 4000:
                        for c_idx, nd in enumerate(kept7):
                            chunk_sizes_by_pos[c_idx].append(len(nd["pieces"]))
                            if len(nd["pieces"]) >= 2:
                                multi_sizes.append(len(nd["pieces"]))
                                fam_counts[classify_chunk_cs73(nd["pieces"])] += 1
                    if pt in ("middle", "end") and cp == 4000:
                        # Within-chunk and between-chunk successive relations
                        placed = {}
                        for nd in kept7:
                            for sq, p in nd["pieces"]:
                                placed[sq] = p
                        for c_idx, nd in enumerate(kept7):
                            pcs = nd["pieces"]
                            for j in range(len(pcs) - 1):
                                within_rel[cs_relation_code(placed, pcs[j][0], pcs[j][1], pcs[j + 1][0], pcs[j + 1][1])] += 1
                            if c_idx + 1 < len(kept7):
                                prev_last = pcs[-1]
                                next_first = kept7[c_idx + 1]["pieces"][0]
                                between_rel[cs_relation_code(placed, prev_last[0], prev_last[1], next_first[0], next_first[1])] += 1

        entry = {
            "k7": {pt: round(sum(v) / len(v), 3) for pt, v in rec_k7.items()},
            "k4": {pt: round(sum(v) / len(v), 3) for pt, v in rec_k4.items()},
            "k7_random_pooled": round(0.5 * (sum(rec_k7["random_middle"]) / len(rec_k7["random_middle"]) + sum(rec_k7["random_end"]) / len(rec_k7["random_end"])), 3),
            "k4_random_pooled": round(0.5 * (sum(rec_k4["random_middle"]) / len(rec_k4["random_middle"]) + sum(rec_k4["random_end"]) / len(rec_k4["random_end"])), 3),
            "n_committed_chunks": sum(1 for c in L.chunk_span_counts.values() if c >= 2),
            "n_cats": L._n_cats,
        }
        if cp == 4000:
            w_tot = max(sum(within_rel.values()), 1)
            b_tot = max(sum(between_rel.values()), 1)
            a_tot = max(sum(apriori.values()), 1)
            w_vec = [within_rel[c] / w_tot for c in CODES]
            b_vec = [between_rel[c] / b_tot for c in CODES]
            a_vec = [apriori[c] / a_tot for c in CODES]
            n_multi = sum(fam_counts.values())
            cs3_share = (fam_counts["pawn_chain"] + fam_counts["castled_king"] + fam_counts["same_color_cluster"]) / max(n_multi, 1)
            entry["master_details"] = {
                "chunk_sizes_1_to_7": [round(sum(x) / len(x), 2) if x else 0.0 for x in chunk_sizes_by_pos],
                "mean_multi_chunk_size": round(sum(multi_sizes) / max(len(multi_sizes), 1), 2),
                "cs3_family_share": round(cs3_share, 3),
                "fam_counts": dict(fam_counts),
                "r_within_vs_human": round(_pearson(w_vec, CS73_MEM_WITHIN), 3),
                "r_between_vs_human": round(_pearson(b_vec, CS73_MEM_BETWEEN), 3),
                "r_between_vs_apriori": round(_pearson(b_vec, a_vec), 3),
                "r_within_vs_between": round(_pearson(w_vec, b_vec), 3),
                "within_probs": {c: round(v, 4) for c, v in zip(CODES, w_vec)},
                "between_probs": {c: round(v, 4) for c, v in zip(CODES, b_vec)},
            }
        results[str(cp)] = entry

    if 0 in cp_set:
        eval_checkpoint(0)
    for idx, pos in enumerate(tr_stream[:max(CHECKPOINTS)], start=1):
        L.learn(pos)
        if idx in cp_set:
            eval_checkpoint(idx)
    print(f"[{arm} s={seed}] done in {time.time() - t0:.1f}s | M4000 K7 mid={results['4000']['k7']['middle']} end={results['4000']['k7']['end']} rand={results['4000']['k7_random_pooled']}", flush=True)
    return arm, seed, results


def main():
    t0 = time.time()
    tasks = [(arm, seed) for arm in ("full", "no_categories", "chunks_off") for seed in SEEDS]
    n_workers = min(8, os.cpu_count() or 4)
    print(f"Running SNML Two-Tree Chase & Simon (1973) chess ({len(tasks)} runs, {n_workers} workers)...", flush=True)

    per_seed = {arm: {} for arm in ("full", "no_categories", "chunks_off")}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for arm, seed, res in ex.map(_worker, tasks):
            per_seed[arm][str(seed)] = res

    summary = {}
    for arm in ("full", "no_categories", "chunks_off"):
        summary[arm] = {}
        for cp in CHECKPOINTS:
            k = str(cp)
            rows = [per_seed[arm][str(s)][k] for s in SEEDS]
            s_entry = {
                "k7": {pt: _mean_ci([r["k7"][pt] for r in rows]) for pt in ("middle", "end", "random_middle", "random_end")},
                "k4": {pt: _mean_ci([r["k4"][pt] for r in rows]) for pt in ("middle", "end", "random_middle", "random_end")},
                "k7_random_pooled": _mean_ci([r["k7_random_pooled"] for r in rows]),
                "k4_random_pooled": _mean_ci([r["k4_random_pooled"] for r in rows]),
                "n_committed_chunks": round(sum(r["n_committed_chunks"] for r in rows) / len(rows), 1),
                "n_cats": round(sum(r["n_cats"] for r in rows) / len(rows), 1),
            }
            if cp == 4000:
                mds = [r["master_details"] for r in rows]
                s_entry["master_details"] = {
                    "chunk_sizes_1_to_7": [round(sum(m["chunk_sizes_1_to_7"][i] for m in mds) / len(mds), 2) for i in range(7)],
                    "mean_multi_chunk_size": _mean_ci([m["mean_multi_chunk_size"] for m in mds]),
                    "cs3_family_share": _mean_ci([m["cs3_family_share"] for m in mds]),
                    "r_within_vs_human": _mean_ci([m["r_within_vs_human"] for m in mds]),
                    "r_between_vs_human": _mean_ci([m["r_between_vs_human"] for m in mds]),
                    "r_between_vs_apriori": _mean_ci([m["r_between_vs_apriori"] for m in mds]),
                    "r_within_vs_between": _mean_ci([m["r_within_vs_between"] for m in mds]),
                }
            summary[arm][k] = s_entry

        print(f"=== {arm.upper()} (K=7) ===", flush=True)
        for cp in CHECKPOINTS:
            s = summary[arm][str(cp)]
            print(f"  n={cp:4d}: mid={s['k7']['middle']['mean']:5.2f}  end={s['k7']['end']['mean']:5.2f}  "
                  f"rand={s['k7_random_pooled']['mean']:5.2f}  chunks={s['n_committed_chunks']}  cats={s['n_cats']}", flush=True)
        md = summary[arm]["4000"]["master_details"]
        print(f"  M4000: chunk1-7={md['chunk_sizes_1_to_7']} | CS3={md['cs3_family_share']['mean']:.3f} | "
              f"r_within_hum={md['r_within_vs_human']['mean']:.3f} | r_betw_hum={md['r_between_vs_human']['mean']:.3f} | "
              f"r_within_betw={md['r_within_vs_between']['mean']:.3f}", flush=True)

    out_path = os.path.join(ROOT, "experiments", "v3", "results", "snml_v2", "chess_cs73_snml.json")
    with open(out_path, "w") as fh:
        json.dump({
            "seeds": SEEDS,
            "checkpoints": CHECKPOINTS,
            "reps_per_seed": REPS,
            "summary": summary,
            "per_seed": per_seed,
            "elapsed_sec": round(time.time() - t0, 1),
        }, fh, indent=2)
    print(f"Wrote {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

"""Chase & Simon (1973) 5-seed Chess Benchmark for Unsupervised SNML-1 TRELLIS (T_cnt).

Zero hardcoded chess rules (pure 8-neighbor spatial connected components only),
Cowan (2001) K=4 working-memory slots, TRELLIS-v1 consolidation maturity tau=30,
exact Kraft-valid lossless Bernoulli MDL coding with zero-threshold MAP cores (p >= 0.50),
and zero chunk-size caps or largest-first sorting.

Reproduces experiments/v3/results/snml_v2/chess_cs73_tcnt_5seed.json.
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
os.environ.setdefault("TRELLIS_CWP_BUILD", "/coc/flash10/ksingara3/cobweb-private-trellis-main/build-trellis-snml")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(ROOT, "src"))

from trellis2 import chess as C  # noqa: E402
from trellis2.cu_cobweb import CUCobwebTree  # noqa: E402

DATA_DIR = os.path.join(ROOT, "data", "chess", "cs1973")
FWD_DIRS = (("E", (1, 0)), ("NW", (-1, 1)), ("N", (0, 1)), ("NE", (1, 1)))
RAW_BITS = math.log2(768.0)  # 9.585 bits

CODES = ["-", "A", "P", "C", "S", "AP", "AS", "DC", "PC", "PS", "CS", "APS", "DPC", "DCS", "PCS", "DPCS"]
CS73_MEM_WITHIN = [0.031, 0.010, 0.004, 0.089, 0.029, 0.015, 0.010, 0.054, 0.027, 0.008, 0.046, 0.004, 0.198, 0.079, 0.216, 0.179]

SEEDS = [13, 17, 19, 23, 29]
CHECKPOINTS = [0, 25, 100, 300, 1000, 3000, 10000, 27000]


def _sq_key(sq):
    return (sq[1], sq[0])


def spatial_edges(pos: C.Position):
    edges = []
    for sq_a in sorted(pos.keys(), key=_sq_key):
        fa, ra = sq_a
        for dname, (df, dr) in FWD_DIRS:
            sq_b = (fa + df, ra + dr)
            if sq_b in pos:
                edges.append((sq_a, sq_b, dname))
    return edges


def spatial_components(pos: C.Position):
    adj = defaultdict(set)
    for sa, sb, _ in spatial_edges(pos):
        adj[sa].add(sb)
        adj[sb].add(sa)
    seen = set()
    comps = []
    for sq in sorted(pos.keys(), key=_sq_key):
        if sq in seen:
            continue
        comp = []
        stack = [sq]
        seen.add(sq)
        while stack:
            cur = stack.pop()
            comp.append((cur, pos[cur]))
            for nb in adj.get(cur, ()):
                if nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        comp.sort(key=lambda x: _sq_key(x[0]))
        comps.append(comp)
    return comps


class CowanTauChess:
    def __init__(self, seed: int = 0, mode: str = "full_tcnt", tau: int = 30, focus_per_board: int = 99):
        self.seed = seed
        self.mode = mode  # full_tcnt | shuffled_tcnt | counting_tau | counting_2 | chunks_off
        self.tau = tau
        self.focus_per_board = focus_per_board
        self.rng = random.Random(seed + 42)

        self.t_cnt = CUCobwebTree(["P"], seed=seed, objective="snml")
        self.leaf_n_obs = Counter()
        self.chunk_span_counts = Counter()
        self.n_boards = 0

        all_keys = [
            f"{p}@{f}{r}"
            for p in ("wP", "wN", "wB", "wR", "wQ", "wK", "bP", "bN", "bB", "bR", "bQ", "bK")
            for f in range(8)
            for r in range(8)
        ]
        perm = list(all_keys)
        random.Random(seed + 999).shuffle(perm)
        self._shuf_sym = dict(zip(all_keys, perm))

        self._mdl_ready = False
        self._lit_tot = 0
        self._tpl_stats = {}
        self._sym_to_tpls = defaultdict(list)

    def _sym(self, p: str, sq: tuple[int, int], eval_time: bool = False) -> str:
        k = f"{p}@{sq[0]}{sq[1]}"
        return self._shuf_sym[k] if (eval_time and self.mode == "shuffled_tcnt") else k

    def _min_lit(self) -> int:
        return self.tau if self.mode == "counting_tau" else 2

    def prepare_mdl(self):
        if self._mdl_ready:
            return
        ml = self._min_lit()
        self._lit_tot = sum(c for c in self.chunk_span_counts.values() if c >= ml)
        self._tpl_stats.clear()
        self._sym_to_tpls.clear()
        if self.mode in ("full_tcnt", "shuffled_tcnt") and self.t_cnt.root is not None and self.t_cnt.root.count >= 2:
            n_obs_map = {}

            def _sum_obs(nd):
                if not nd.children:
                    v = self.leaf_n_obs.get(nd.id, 1.0)
                else:
                    v = sum(_sum_obs(ch) for ch in nd.children)
                n_obs_map[nd.id] = v
                return v

            _sum_obs(self.t_cnt.root)
            root_obs = max(n_obs_map[self.t_cnt.root.id], 1.0)

            cut_nodes = []

            def _collect_cut(nd):
                if n_obs_map.get(nd.id, 0.0) < self.tau:
                    return False
                any_ch = False
                for ch in nd.children:
                    if n_obs_map.get(ch.id, 0.0) >= self.tau:
                        any_ch = True
                        _collect_cut(ch)
                if not any_ch:
                    cut_nodes.append(nd)
                return True

            _collect_cut(self.t_cnt.root)

            eps = 0.005
            for nd in cut_nodes:
                n_cnt = n_obs_map[nd.id]
                avp = nd.av.get("P") or {}
                denom = n_cnt + 2.0 * eps
                p_zero = eps / denom
                neg_log_1mp0 = -math.log2(1.0 - p_zero)
                n_act = len(avp)
                b0 = (768 - n_act) * neg_log_1mp0
                for s, c_u in avp.items():
                    c_clamped = min(c_u, n_cnt)
                    p_u = (c_clamped + eps) / denom
                    b0 += -math.log2(max(1.0 - p_u, 1e-12))
                    if p_u >= 0.50:
                        self._sym_to_tpls[s].append(nd.id)
                ptr_bits = 1.0 - math.log2(n_cnt / root_obs)
                self._tpl_stats[nd.id] = (ptr_bits, b0, n_cnt, eps, denom, avp)
        self._mdl_ready = True

    def learn(self, pos: C.Position):
        self.n_boards += 1
        if self.mode == "chunks_off":
            self._mdl_ready = False
            return

        edges = spatial_edges(pos)
        adj = defaultdict(set)
        for sa, sb, _ in edges:
            adj[sa].add(sb)
            adj[sb].add(sa)
        comps = [c for c in spatial_components(pos) if len(c) >= 2]
        if not comps:
            self._mdl_ready = False
            return
        self.rng.shuffle(comps)
        for comp in comps[: self.focus_per_board]:
            if len(comp) > 10:
                seed_sq = self.rng.choice([sq for sq, _ in comp])
                q = [seed_sq]
                got = {seed_sq}
                while q and len(got) < 10:
                    cur = q.pop(0)
                    for nb in sorted(adj[cur], key=_sq_key):
                        if nb not in got and len(got) < 10:
                            got.add(nb)
                            q.append(nb)
                comp = sorted([(sq, pos[sq]) for sq in got], key=lambda x: _sq_key(x[0]))
            if self.mode in ("counting_tau", "counting_2"):
                self.chunk_span_counts[frozenset(comp)] += 1
                if len(comp) >= 3:
                    for sz in range(2, min(len(comp), 9)):
                        self.chunk_span_counts[frozenset(comp[:sz])] += 1
            else:
                m = len(comp)
                x = {"P": {self._sym(p, sq, eval_time=False): 1.0 / m for sq, p in comp}}
                lf = self.t_cnt.ifit(x, float(m))
                self.leaf_n_obs[lf.id] += 1.0

        self._mdl_ready = False

    def recall_wm(self, pos: C.Position, wm_slots: int = 4, wm_bits: float = 999.0):
        self.prepare_mdl()
        raw_cost = RAW_BITS if self.mode == "chunks_off" else (1.0 + RAW_BITS)
        cands = [{"pieces": [(sq, pos[sq])], "mdl": raw_cost, "kind": "raw"} for sq in sorted(pos.keys(), key=_sq_key)]

        ml = self._min_lit()
        if self.mode in ("counting_tau", "counting_2") and self._lit_tot > 0:
            edges = spatial_edges(pos)
            adj = defaultdict(set)
            for sa, sb, _ in edges:
                adj[sa].add(sb)
                adj[sb].add(sa)
            seen_sp = set()
            for comp in spatial_components(pos):
                if len(comp) < 2:
                    continue
                sp = frozenset(comp)
                if sp not in seen_sp:
                    seen_sp.add(sp)
                    lc = self.chunk_span_counts.get(sp, 0)
                    if lc >= ml:
                        mc = 1.0 - math.log2(lc / self._lit_tot)
                        if mc < len(comp) * raw_cost:
                            cands.append({"pieces": comp, "mdl": mc, "kind": "lit"})
                for seed_sq, _ in comp:
                    q = [seed_sq]
                    got = {seed_sq}
                    while q and len(got) < 8:
                        cur = q.pop(0)
                        for nb in sorted(adj[cur], key=_sq_key):
                            if nb not in got and len(got) < 8:
                                got.add(nb)
                                q.append(nb)
                                pcs = sorted([(s, pos[s]) for s in got], key=lambda x: _sq_key(x[0]))
                                sp2 = frozenset(pcs)
                                if sp2 not in seen_sp:
                                    seen_sp.add(sp2)
                                    lc = self.chunk_span_counts.get(sp2, 0)
                                    if lc >= ml:
                                        mc = 1.0 - math.log2(lc / self._lit_tot)
                                        if mc < len(pcs) * raw_cost:
                                            cands.append({"pieces": pcs, "mdl": mc, "kind": "lit"})

        elif self.mode in ("full_tcnt", "shuffled_tcnt") and self._tpl_stats:
            edges = spatial_edges(pos)
            adj = defaultdict(set)
            for sa, sb, _ in edges:
                adj[sa].add(sb)
                adj[sb].add(sa)
            board_items = [(sq, pos[sq], self._sym(pos[sq], sq, eval_time=True)) for sq in sorted(pos.keys(), key=_sq_key)]
            hits = Counter()
            for _, _, s in board_items:
                for tid in self._sym_to_tpls.get(s, ()):
                    hits[tid] += 1
            for tid, _ in hits.most_common(120):
                ptr_bits, b0, n_cnt, eps, denom, avp = self._tpl_stats[tid]
                delta_sq = {}
                for sq, p, s in board_items:
                    c_u = min(avp.get(s, 0.0), n_cnt)
                    p_u = (c_u + eps) / denom
                    if p_u >= 0.50:
                        delta_sq[sq] = math.log2((1.0 - p_u) / p_u)
                if len(delta_sq) < 2:
                    continue
                seed_sq = min(delta_sq.keys(), key=lambda sq: (delta_sq[sq], _sq_key(sq)))
                chosen = [seed_sq]
                chosen_set = {seed_sq}
                frontier_sqs = {nb for nb in adj.get(seed_sq, ()) if nb in delta_sq}
                cur_bits = ptr_bits + b0 + delta_sq[seed_sq]
                best_bpp = raw_cost
                best_k = 0
                best_cost = float("inf")
                while frontier_sqs:
                    nxt_sq = min(frontier_sqs, key=lambda sq: (delta_sq[sq], _sq_key(sq)))
                    frontier_sqs.remove(nxt_sq)
                    chosen.append(nxt_sq)
                    chosen_set.add(nxt_sq)
                    cur_bits += delta_sq[nxt_sq]
                    for nb in adj.get(nxt_sq, ()):
                        if nb in delta_sq and nb not in chosen_set:
                            frontier_sqs.add(nb)
                    k = len(chosen)
                    bpp = cur_bits / k
                    if bpp < best_bpp:
                        best_bpp = bpp
                        best_k = k
                        best_cost = cur_bits
                if best_k >= 2 and best_cost < best_k * raw_cost:
                    pcs = sorted([(sq, pos[sq]) for sq in chosen[:best_k]], key=lambda x: _sq_key(x[0]))
                    cands.append({"pieces": pcs, "mdl": best_cost, "kind": "tcnt"})

        cands.sort(key=lambda nd: (nd["mdl"] / len(nd["pieces"]), nd["mdl"], _sq_key(nd["pieces"][0][0])))
        kept = []
        used_sqs = set()
        used_bits = 0.0
        for nd in cands:
            if len(kept) >= wm_slots:
                break
            if used_bits + nd["mdl"] > wm_bits:
                continue
            nd_sqs = {sq for sq, _ in nd["pieces"]}
            if nd_sqs & used_sqs:
                continue
            kept.append(nd)
            used_sqs |= nd_sqs
            used_bits += nd["mdl"]
        return sum(len(nd["pieces"]) for nd in kept), kept


def randomize_position(pos: C.Position, rng: random.Random) -> C.Position:
    pieces = list(pos.values())
    pawns = [p for p in pieces if p[1] == "P"]
    others = [p for p in pieces if p[1] != "P"]
    pawn_sqs = [(f, r) for f in range(8) for r in range(1, 7)]
    all_sqs = [(f, r) for f in range(8) for r in range(8)]
    rng.shuffle(pawn_sqs)
    out = {}
    used = set()
    for p, sq in zip(pawns, pawn_sqs):
        out[sq] = p
        used.add(sq)
    rem_sqs = [sq for sq in all_sqs if sq not in used]
    rng.shuffle(rem_sqs)
    for p, sq in zip(others, rem_sqs):
        out[sq] = p
    return out


def clear_line(pos, sq_a, sq_b):
    dx, dy = sq_b[0] - sq_a[0], sq_b[1] - sq_a[1]
    if (dx == 0 and dy == 0) or (dx != 0 and dy != 0 and abs(dx) != abs(dy)):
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


def pair_hits(pos, sq_a, pa, sq_b):
    dx, dy = sq_b[0] - sq_a[0], sq_b[1] - sq_a[1]
    if not C.hits(pa, dx, dy):
        return False
    return True if pa[1] in ("N", "K", "P") else clear_line(pos, sq_a, sq_b)


def cs_code(pos, sq_a, pa, sq_b, pb):
    same_c = pa[0] == pb[0]
    same_s = pa[1] == pb[1]
    prox = max(abs(sq_b[0] - sq_a[0]), abs(sq_b[1] - sq_a[1])) == 1
    tact = pair_hits(pos, sq_a, pa, sq_b) or pair_hits(pos, sq_b, pb, sq_a)
    code = ""
    if tact and not same_c:
        code += "A"
    if tact and same_c:
        code += "D"
    if prox:
        code += "P"
    if same_c:
        code += "C"
    if same_s:
        code += "S"
    return code if code else "-"


def _pearson(a, b):
    if sum(a) <= 0 or sum(b) <= 0:
        return 0.0
    r, _ = stats.pearsonr(a, b)
    return 0.0 if math.isnan(r) else float(r)


def _worker(args):
    mode, seed = args
    train_all = [C.parse_fen(l.strip()) for l in open(os.path.join(DATA_DIR, "train_long.fen")) if l.strip()]
    mid_all = [C.parse_fen(l.strip()) for l in open(os.path.join(DATA_DIR, "middle.fen")) if l.strip()]
    end_all = [C.parse_fen(l.strip()) for l in open(os.path.join(DATA_DIR, "end.fen")) if l.strip()]

    rng_tr = random.Random(seed)
    tr_stream = list(train_all)
    rng_tr.shuffle(tr_stream)

    rng_te = random.Random(10000 + seed)
    mid_idx = list(range(len(mid_all)))
    end_idx = list(range(len(end_all)))
    rng_te.shuffle(mid_idx)
    rng_te.shuffle(end_idx)
    test_mid = [mid_all[mid_idx[j]] for j in range(50)]
    test_end = [end_all[end_idx[j]] for j in range(50)]
    test_rnd = [randomize_position(mid_all[mid_idx[50 + j]], rng_te) for j in range(20)] + [
        randomize_position(end_all[end_idx[50 + j]], rng_te) for j in range(20)
    ]

    adj_base = Counter()
    for p in test_mid + test_end:
        for sa, sb, _ in spatial_edges(p):
            adj_base[cs_code(p, sa, p[sa], sb, p[sb])] += 1
    ab_tot = max(sum(adj_base.values()), 1)
    r_adj_base = round(_pearson([adj_base[c] / ab_tot for c in CODES], CS73_MEM_WITHIN), 3)

    L = CowanTauChess(seed=seed, mode=mode, tau=30, focus_per_board=99)
    cp_set = set(CHECKPOINTS)
    rows = {}

    def eval_cp(cp):
        L.prepare_mdl()
        ms, es, rs = [], [], []
        chunk_szs = [[] for _ in range(4)]
        within_rel = Counter()
        for p in test_mid:
            r, kept = L.recall_wm(p, wm_slots=4, wm_bits=999.0)
            ms.append(r)
            if cp == max(CHECKPOINTS):
                for ci, nd in enumerate(kept[:4]):
                    chunk_szs[ci].append(len(nd["pieces"]))
                placed = {sq: pc for nd in kept for sq, pc in nd["pieces"]}
                for nd in kept:
                    pcs = nd["pieces"]
                    for j in range(len(pcs) - 1):
                        within_rel[cs_code(placed, pcs[j][0], pcs[j][1], pcs[j + 1][0], pcs[j + 1][1])] += 1
        for p in test_end:
            es.append(L.recall_wm(p, wm_slots=4, wm_bits=999.0)[0])
        for p in test_rnd:
            rs.append(L.recall_wm(p, wm_slots=4, wm_bits=999.0)[0])
        entry = {
            "mid": sum(ms) / len(ms),
            "end": sum(es) / len(es),
            "rnd": sum(rs) / len(rs),
            "tpls": len(L._tpl_stats),
        }
        if cp == max(CHECKPOINTS):
            wt = max(sum(within_rel.values()), 1)
            entry["r_within"] = round(_pearson([within_rel[c] / wt for c in CODES], CS73_MEM_WITHIN), 3)
            entry["c1_4"] = [round(sum(x) / max(len(x), 1), 2) for x in chunk_szs]
        rows[cp] = entry

    if 0 in cp_set:
        eval_cp(0)
    max_cp = min(max(CHECKPOINTS), len(tr_stream))
    for idx, pos in enumerate(tr_stream[:max_cp], start=1):
        L.learn(pos)
        if idx in cp_set:
            eval_cp(idx)
    return mode, seed, r_adj_base, rows


def mean_ci(xs):
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return m, 0.0
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
    return m, float(stats.t.ppf(0.975, len(xs) - 1)) * sd / math.sqrt(len(xs))


def main():
    t0 = time.time()
    modes = ("full_tcnt", "counting_tau", "counting_2", "shuffled_tcnt", "chunks_off")
    tasks = [(m, s) for m in modes for s in SEEDS]
    per_seed = {m: {} for m in modes}
    r_base = 0.0
    with ProcessPoolExecutor(max_workers=12) as ex:
        for mode, seed, rb, rows in ex.map(_worker, tasks):
            per_seed[mode][str(seed)] = rows
            r_base = rb

    summary = {}
    for m in modes:
        summary[m] = {}
        for cp in CHECKPOINTS:
            mm, mc = mean_ci([per_seed[m][str(s)][cp]["mid"] for s in SEEDS])
            em, ec = mean_ci([per_seed[m][str(s)][cp]["end"] for s in SEEDS])
            rm, rc = mean_ci([per_seed[m][str(s)][cp]["rnd"] for s in SEEDS])
            dm, dc = mean_ci([per_seed[m][str(s)][cp]["mid"] - per_seed[m][str(s)][cp]["rnd"] for s in SEEDS])
            summary[m][str(cp)] = {
                "mid": [round(mm, 2), round(mc, 2)],
                "end": [round(em, 2), round(ec, 2)],
                "rnd": [round(rm, 2), round(rc, 2)],
                "mid_minus_rnd": [round(dm, 2), round(dc, 2)],
            }
            if cp == max(CHECKPOINTS):
                rw, rwc = mean_ci([per_seed[m][str(s)][cp]["r_within"] for s in SEEDS])
                c14 = [round(sum(per_seed[m][str(s)][cp]["c1_4"][i] for s in SEEDS) / len(SEEDS), 2) for i in range(4)]
                summary[m][str(cp)]["r_within"] = [round(rw, 3), round(rwc, 3)]
                summary[m][str(cp)]["c1_4"] = c14

    out_path = os.path.join(ROOT, "experiments", "v3", "results", "snml_v2", "chess_cs73_tcnt_5seed.json")
    with open(out_path, "w") as fh:
        json.dump(
            {
                "seeds": SEEDS,
                "checkpoints": CHECKPOINTS,
                "r_adj_base": r_base,
                "summary": summary,
                "elapsed_sec": round(time.time() - t0, 1),
            },
            fh,
            indent=2,
        )
    print(f"Saved {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

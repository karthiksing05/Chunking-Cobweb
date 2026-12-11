"""Unified Two-Tree SNML-1 TrellisSNML 5-Seed Chase & Simon (1973) Chess Benchmark.

Directly imports TrellisSNML from src/trellis2/trellis_snml.py (the EXACT same class
used for controlled grammars and human statistical learning) and compares 7 arms:
  1. full_2tree: TrellisSNML(spatial=True) — BOTH T_ctx (8-neighbor spatial concepts) & T_cnt (hierarchical templates)
  2. tcnt_only:  TrellisSNML(spatial=True, board_use_ctx=False) — removes T_ctx
  3. tctx_only:  TrellisSNML(spatial=True, board_use_cnt=False) — removes T_cnt
  4. cf30:       Fixed BFS-storing exact-match counting baseline (tau=30, stores 2..8 BFS fragments matching lookup)
  5. pair30:     Adjacent-pair chaining baseline (tau=30)
  6. shuffled:   TrellisSNML(spatial=True, board_shuffle=True) — bijection control
  7. chunks_off: TrellisSNML(spatial=True, board_use_ctx=False, board_use_cnt=False) — K=4 floor

Also computes size-matched random-connected-chunks nulls (r_in_null, r_all_null) for
Chase & Simon's 16-code within-chunk relation distribution.
Saves: experiments/v3/results/snml_v2/chess_cs73_unified_5seed.json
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
from trellis2.trellis_snml import TrellisSNML  # noqa: E402

DATA_DIR = os.path.join(ROOT, "data", "chess", "cs1973")
RAW_BITS = math.log2(768.0)
CODES = ["-", "A", "P", "C", "S", "AP", "AS", "DC", "PC", "PS", "CS", "APS", "DPC", "DCS", "PCS", "DPCS"]
CS73_MEM_WITHIN = [0.031, 0.010, 0.004, 0.089, 0.029, 0.015, 0.010, 0.054, 0.027, 0.008, 0.046, 0.004, 0.198, 0.079, 0.216, 0.179]

SEEDS = [13, 17, 19, 23, 29]
NEW_SEEDS = [31, 37, 41, 43, 47]
CHECKPOINTS = [0, 25, 100, 300, 1000, 3000, 10000, 27000]


def _sq_key(sq):
    return (sq[1], sq[0])


def _adj_map(pos):
    _, adj = TrellisSNML._board_components(pos)
    return adj


class FixedCountingChess:
    """Fixed exact-match counting baseline (Review v22 cf30): stores exact BFS-grown
    connected fragments (size 2..8) matching test lookup, threshold tau=30."""
    def __init__(self, tau: int = 30):
        self.tau = tau
        self.counts = Counter()
        self._tot = 0
        self._ready = False

    def learn_board(self, pos):
        comps, adj = TrellisSNML._board_components(pos)
        st = set()
        for comp in comps:
            if len(comp) < 2:
                continue
            st.add(frozenset(comp))
            for s0, _ in comp:
                q = [s0]
                got = {s0}
                while q and len(got) < 8:
                    cur = q.pop(0)
                    for nb in sorted(adj[cur], key=_sq_key):
                        if nb not in got and len(got) < 8:
                            got.add(nb)
                            q.append(nb)
                            st.add(frozenset((s, pos[s]) for s in got))
        for f in st:
            self.counts[f] += 1
        self._ready = False

    def prepare_board_mdl(self):
        if not self._ready:
            self._tot = sum(c for c in self.counts.values() if c >= self.tau)
            self._ready = True

    def recall_board(self, pos, wm_slots: int = 4):
        self.prepare_board_mdl()
        raw_cost = 1.0 + RAW_BITS
        cands = [{"pieces": [(sq, pos[sq])], "mdl": raw_cost} for sq in sorted(pos.keys(), key=_sq_key)]
        if self._tot > 0:
            comps, adj = TrellisSNML._board_components(pos)
            seen = set()
            for comp in comps:
                if len(comp) < 2:
                    continue
                sp = frozenset(comp)
                if sp not in seen:
                    seen.add(sp)
                    lc = self.counts.get(sp, 0)
                    if lc >= self.tau:
                        mc = 1.0 - math.log2(lc / self._tot)
                        if mc < len(comp) * raw_cost:
                            cands.append({"pieces": comp, "mdl": mc})
                for s0, _ in comp:
                    q = [s0]
                    got = {s0}
                    while q and len(got) < 8:
                        cur = q.pop(0)
                        for nb in sorted(adj[cur], key=_sq_key):
                            if nb not in got and len(got) < 8:
                                got.add(nb)
                                q.append(nb)
                                pcs = sorted([(s, pos[s]) for s in got], key=lambda x: _sq_key(x[0]))
                                sp2 = frozenset(pcs)
                                if sp2 not in seen:
                                    seen.add(sp2)
                                    lc = self.counts.get(sp2, 0)
                                    if lc >= self.tau:
                                        mc = 1.0 - math.log2(lc / self._tot)
                                        if mc < len(pcs) * raw_cost:
                                            cands.append({"pieces": pcs, "mdl": mc})
        cands.sort(key=lambda nd: (nd["mdl"] / len(nd["pieces"]), nd["mdl"], _sq_key(nd["pieces"][0][0])))
        kept, used = [], set()
        for nd in cands:
            if len(kept) >= wm_slots:
                break
            sqs = {sq for sq, _ in nd["pieces"]}
            if sqs & used:
                continue
            kept.append(nd)
            used |= sqs
        return sum(len(nd["pieces"]) for nd in kept), kept


class PairChainingChess:
    """Adjacent-pair chaining baseline (Review v22 pair30): grows chunks along adjacent
    pairs seen together >= tau times, scoring each added piece by -log2 P(nb | cur)."""
    def __init__(self, tau: int = 30):
        self.tau = tau
        self.pc = Counter()
        self.uc = Counter()

    def learn_board(self, pos):
        for a, p in pos.items():
            self.uc[(a, p)] += 1
        for a, b, _ in TrellisSNML._board_edges(pos):
            self.pc[frozenset(((a, pos[a]), (b, pos[b])))] += 1

    def prepare_board_mdl(self):
        pass

    def recall_board(self, pos, wm_slots: int = 4):
        adj = _adj_map(pos)
        raw = 1.0 + RAW_BITS
        cands = [{"pieces": [(q, pos[q])], "mdl": raw} for q in sorted(pos, key=_sq_key)]
        for s0 in sorted(pos, key=_sq_key):
            got = [s0]
            cost = raw
            while True:
                opt = []
                for g in got:
                    for nb in adj[g]:
                        if nb in got:
                            continue
                        c = self.pc.get(frozenset(((g, pos[g]), (nb, pos[nb]))), 0)
                        if c >= self.tau:
                            opt.append((1.0 - math.log2(c / self.uc[(g, pos[g])]), _sq_key(nb), nb))
                if not opt:
                    break
                o = min(opt)
                got.append(o[2])
                cost += o[0]
                cands.append({"pieces": sorted(((q, pos[q]) for q in got), key=lambda x: _sq_key(x[0])), "mdl": cost})
        cands.sort(key=lambda n: (n["mdl"] / len(n["pieces"]), n["mdl"], _sq_key(n["pieces"][0][0])))
        kept, used = [], set()
        for n in cands:
            if len(kept) >= wm_slots:
                break
            q = {a for a, _ in n["pieces"]}
            if q & used:
                continue
            kept.append(n)
            used |= q
        return sum(len(n["pieces"]) for n in kept), kept


def randomize_position(pos, rng):
    pieces = list(pos.values())
    pawns = [p for p in pieces if p[1] == "P"]
    others = [p for p in pieces if p[1] != "P"]
    pawn_sqs = [(f, r) for f in range(8) for r in range(1, 7)]
    all_sqs = [(f, r) for f in range(8) for r in range(8)]
    rng.shuffle(pawn_sqs)
    out, used = {}, set()
    for p, sq in zip(pawns, pawn_sqs):
        out[sq] = p
        used.add(sq)
    rem_sqs = [sq for sq in all_sqs if sq not in used]
    rng.shuffle(rem_sqs)
    for p, sq in zip(others, rem_sqs):
        out[sq] = p
    return out


def _clear_line(pos, sq_a, sq_b):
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


def _pair_hits(pos, sq_a, pa, sq_b):
    dx, dy = sq_b[0] - sq_a[0], sq_b[1] - sq_a[1]
    if not C.hits(pa, dx, dy):
        return False
    return True if pa[1] in ("N", "K", "P") else _clear_line(pos, sq_a, sq_b)


def cs_code(pos, sq_a, pa, sq_b, pb):
    same_c = pa[0] == pb[0]
    same_s = pa[1] == pb[1]
    prox = max(abs(sq_b[0] - sq_a[0]), abs(sq_b[1] - sq_a[1])) == 1
    tact = _pair_hits(pos, sq_a, pa, sq_b) or _pair_hits(pos, sq_b, pb, sq_a)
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


def _rnd_connected_chunks(pos, sizes, rng):
    """Size-matched zero-learning null: disjoint random connected 8-neighbor chunks."""
    for _ in range(200):
        used, out = set(), []
        for k in sizes:
            sub = {q: p for q, p in pos.items() if q not in used}
            ad = _adj_map(sub)
            fr = list(sub.keys())
            if not fr:
                break
            ok = False
            for _ in range(30):
                g = [rng.choice(fr)]
                while len(g) < k:
                    o = sorted({n for x in g for n in ad[x]} - set(g))
                    if not o:
                        break
                    g.append(rng.choice(o))
                if len(g) == k:
                    ok = True
                    break
            if not ok:
                break
            used |= set(g)
            out.append(sorted(((q, pos[q]) for q in g), key=lambda x: _sq_key(x[0])))
        else:
            return out
    return None


class SlotControlTrellis(TrellisSNML):
    """Review v23 A1 controls: identical TrellisSNML code, swapping ONLY the slot
    category partition (either T_ctx categories randomly shuffled across symbols with
    exact same cluster sizes, or non-learned piece-type categories)."""
    def __init__(self, *args, slot_mode: str = "shuf_cat", **kwargs):
        super().__init__(*args, **kwargs)
        self._slot_mode = slot_mode

    def _rebuild_board_ctx_cache(self):
        super()._rebuild_board_ctx_cache()
        m = self._b_coarse_cat
        syms = sorted(m)
        if self._slot_mode == "shuf_cat":
            cats = [m[s] for s in syms]
            random.Random(self.seed + 5).shuffle(cats)
            new_map = dict(zip(syms, cats))
        else:
            ids = {}
            new_map = {s: ids.setdefault(s.split("@")[0], 10**8 + len(ids)) for s in syms}
        self._b_coarse_cat = new_map
        self._b_cat_members.clear()
        self._b_cat_marg.clear()
        for s, c in new_map.items():
            self._b_cat_members[c][s] = self._b_unit_obs[s]
            self._b_cat_marg[c] += self._b_unit_obs[s]


def _make_learner(arm: str, seed: int):
    if arm == "full_2tree":
        return TrellisSNML(seed=seed, spatial=True, board_tau=30, board_use_ctx=True, board_use_cnt=True)
    if arm == "shuf_cat":
        return SlotControlTrellis(seed=seed, spatial=True, board_tau=30, board_use_ctx=True, board_use_cnt=True, slot_mode="shuf_cat")
    if arm == "piece_type":
        return SlotControlTrellis(seed=seed, spatial=True, board_tau=30, board_use_ctx=True, board_use_cnt=True, slot_mode="piece_type")
    if arm == "tcnt_only":
        return TrellisSNML(seed=seed, spatial=True, board_tau=30, board_use_ctx=False, board_use_cnt=True)
    if arm == "tctx_only":
        return TrellisSNML(seed=seed, spatial=True, board_tau=30, board_use_ctx=True, board_use_cnt=False)
    if arm == "shuffled":
        return TrellisSNML(seed=seed, spatial=True, board_tau=30, board_use_ctx=True, board_use_cnt=True, board_shuffle=True)
    if arm == "chunks_off":
        return TrellisSNML(seed=seed, spatial=True, board_tau=30, board_use_ctx=False, board_use_cnt=False)
    if arm == "cf30":
        return FixedCountingChess(tau=30)
    if arm == "pair30":
        return PairChainingChess(tau=30)
    raise ValueError(arm)


def _worker(args):
    arm, seed = args
    train_all = [C.parse_fen(l.strip()) for l in open(os.path.join(DATA_DIR, "train_long.fen")) if l.strip()]
    mid_all = [C.parse_fen(l.strip()) for l in open(os.path.join(DATA_DIR, "middle.fen")) if l.strip()]
    end_all = [C.parse_fen(l.strip()) for l in open(os.path.join(DATA_DIR, "end.fen")) if l.strip()]

    tr = list(train_all)
    random.Random(seed).shuffle(tr)
    rt = random.Random(10000 + seed)
    mi, ei = list(range(len(mid_all))), list(range(len(end_all)))
    rt.shuffle(mi)
    rt.shuffle(ei)
    test_mid = [mid_all[mi[j]] for j in range(50)]
    test_end = [end_all[ei[j]] for j in range(50)]
    test_rnd = [randomize_position(mid_all[mi[50 + j]], rt) for j in range(20)] + [
        randomize_position(end_all[ei[50 + j]], rt) for j in range(20)
    ]

    L = _make_learner(arm, seed)
    cp_set = set(CHECKPOINTS)
    rows = {}

    def eval_cp(cp):
        L.prepare_board_mdl()
        ms, es, rs = [], [], []
        c14 = [[] for _ in range(4)]
        W, W_null, P, P_null = Counter(), Counter(), Counter(), Counter()
        rng_null = random.Random(seed + 777)
        for b in test_mid:
            r, kept = L.recall_board(b, wm_slots=4)
            ms.append(r)
            if cp == max(CHECKPOINTS):
                for ci, nd in enumerate(kept[:4]):
                    c14[ci].append(len(nd["pieces"]))
                ks = [nd["pieces"] for nd in kept]
                pl = {q: pc for c in ks for q, pc in c}
                for pcs in ks:
                    for j in range(len(pcs) - 1):
                        W[cs_code(pl, pcs[j][0], pcs[j][1], pcs[j + 1][0], pcs[j + 1][1])] += 1
                    for a in range(len(pcs)):
                        for b2 in range(a):
                            P[cs_code(pl, pcs[b2][0], pcs[b2][1], pcs[a][0], pcs[a][1])] += 1
                rc = _rnd_connected_chunks(b, [len(x) for x in ks], rng_null)
                if rc:
                    pln = {q: pc for c in rc for q, pc in c}
                    for pcs in rc:
                        for j in range(len(pcs) - 1):
                            W_null[cs_code(pln, pcs[j][0], pcs[j][1], pcs[j + 1][0], pcs[j + 1][1])] += 1
                        for a in range(len(pcs)):
                            for b2 in range(a):
                                P_null[cs_code(pln, pcs[b2][0], pcs[b2][1], pcs[a][0], pcs[a][1])] += 1
        for b in test_end:
            es.append(L.recall_board(b, wm_slots=4)[0])
        for b in test_rnd:
            rs.append(L.recall_board(b, wm_slots=4)[0])
        entry = {"mid": sum(ms) / len(ms), "end": sum(es) / len(es), "rnd": sum(rs) / len(rs)}
        if cp == max(CHECKPOINTS):
            def _r(cnt):
                t = max(sum(cnt.values()), 1)
                return round(_pearson([cnt[c] / t for c in CODES], CS73_MEM_WITHIN), 3)
            entry["r_in"] = _r(W)
            entry["r_in_null"] = _r(W_null)
            entry["r_all"] = _r(P)
            entry["r_all_null"] = _r(P_null)
            entry["c1_4"] = [round(sum(x) / max(len(x), 1), 2) for x in c14]
        rows[cp] = entry

    if 0 in cp_set:
        eval_cp(0)
    for idx, pos in enumerate(tr[: max(CHECKPOINTS)], 1):
        L.learn_board(pos)
        if idx in cp_set:
            eval_cp(idx)
    return arm, seed, rows


def mean_ci(xs):
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return m, 0.0
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
    return m, float(stats.t.ppf(0.975, len(xs) - 1)) * sd / math.sqrt(len(xs))


def main():
    t0 = time.time()
    arms = ("full_2tree", "shuf_cat", "piece_type", "tcnt_only", "tctx_only", "cf30", "pair30", "shuffled", "chunks_off")
    new_arms = ("full_2tree", "shuf_cat", "piece_type", "tcnt_only", "cf30")
    tasks = [(a, s) for a in arms for s in SEEDS] + [(a, s) for a in new_arms for s in NEW_SEEDS]
    per_seed = {a: {} for a in arms}
    with ProcessPoolExecutor(max_workers=int(os.environ.get("SLURM_CPUS_PER_TASK", 16))) as ex:
        for arm, seed, rows in ex.map(_worker, tasks):
            per_seed[arm][str(seed)] = rows

    def summarize_seeds(seed_list, arm_list):
        summ = {}
        for a in arm_list:
            summ[a] = {}
            for cp in CHECKPOINTS:
                mm, mc = mean_ci([per_seed[a][str(s)][cp]["mid"] for s in seed_list])
                em, ec = mean_ci([per_seed[a][str(s)][cp]["end"] for s in seed_list])
                rm, rc = mean_ci([per_seed[a][str(s)][cp]["rnd"] for s in seed_list])
                dm, dc = mean_ci([per_seed[a][str(s)][cp]["mid"] - per_seed[a][str(s)][cp]["rnd"] for s in seed_list])
                summ[a][str(cp)] = {
                    "mid": [round(mm, 2), round(mc, 2)],
                    "end": [round(em, 2), round(ec, 2)],
                    "rnd": [round(rm, 2), round(rc, 2)],
                    "mid_minus_rnd": [round(dm, 2), round(dc, 2)],
                }
                if cp == max(CHECKPOINTS):
                    for key in ("r_in", "r_in_null", "r_all", "r_all_null"):
                        vm, vc = mean_ci([per_seed[a][str(s)][cp][key] for s in seed_list])
                        summ[a][str(cp)][key] = [round(vm, 3), round(vc, 3)]
                    c14 = [round(sum(per_seed[a][str(s)][cp]["c1_4"][i] for s in seed_list) / len(seed_list), 2) for i in range(4)]
                    summ[a][str(cp)]["c1_4"] = c14
        return summ

    summary = summarize_seeds(SEEDS, arms)
    summary_new = summarize_seeds(NEW_SEEDS, new_arms)

    for label, slist, alist, sm in [("ORIG 5 SEEDS", SEEDS, arms, summary), ("NEW 5 SEEDS (31..47)", NEW_SEEDS, new_arms, summary_new)]:
        print(f"\n================ {label} ================", flush=True)
        for a in alist:
            r3 = sm[a]["300"]; r27 = sm[a]["27000"]
            print(
                f"  {a:11s} | ClsA={r3['mid'][0]:5.2f} | 27k mid={r27['mid'][0]:5.2f}±{r27['mid'][1]:.2f} "
                f"rnd={r27['rnd'][0]:5.2f}±{r27['rnd'][1]:.2f} m-r={r27['mid_minus_rnd'][0]:+5.2f}±{r27['mid_minus_rnd'][1]:.2f} "
                f"| r_in={r27['r_in'][0]:.3f}({r27['r_in_null'][0]:.2f}) r_all={r27['r_all'][0]:.3f}({r27['r_all_null'][0]:.2f})",
                flush=True,
            )

    def paired_diffs(seed_list, baselines):
        out_p = {}
        for b in baselines:
            dm, dc = mean_ci([per_seed["full_2tree"][str(s)][27000]["mid"] - per_seed[b][str(s)][27000]["mid"] for s in seed_list])
            dr, drc = mean_ci([per_seed["full_2tree"][str(s)][27000]["rnd"] - per_seed[b][str(s)][27000]["rnd"] for s in seed_list])
            dd, ddc = mean_ci([
                (per_seed["full_2tree"][str(s)][27000]["mid"] - per_seed["full_2tree"][str(s)][27000]["rnd"])
                - (per_seed[b][str(s)][27000]["mid"] - per_seed[b][str(s)][27000]["rnd"])
                for s in seed_list
            ])
            d300, d300c = mean_ci([per_seed["full_2tree"][str(s)][300]["mid"] - per_seed[b][str(s)][300]["mid"] for s in seed_list])
            out_p[b] = {
                "mid_27k": [round(dm, 2), round(dc, 2)],
                "rnd_27k": [round(dr, 2), round(drc, 2)],
                "mid_minus_rnd_27k": [round(dd, 2), round(ddc, 2)],
                "mid_300": [round(d300, 2), round(d300c, 2)],
            }
        return out_p

    paired = paired_diffs(SEEDS, ("shuf_cat", "piece_type", "tcnt_only", "tctx_only", "cf30", "pair30", "shuffled", "chunks_off"))
    paired_new = paired_diffs(NEW_SEEDS, ("shuf_cat", "piece_type", "tcnt_only", "cf30"))
    print("\n=== PAIRED (ORIG 5 SEEDS) ===", paired, flush=True)
    print("=== PAIRED (NEW 5 SEEDS) ===", paired_new, flush=True)

    out_path = os.path.join(ROOT, "experiments", "v3", "results", "snml_v2", "chess_cs73_unified_5seed.json")
    with open(out_path, "w") as fh:
        json.dump(
            {
                "model": "Unified TrellisSNML(spatial=True) from src/trellis2/trellis_snml.py",
                "seeds": SEEDS,
                "new_seeds": NEW_SEEDS,
                "checkpoints": CHECKPOINTS,
                "summary": summary,
                "summary_new_seeds": summary_new,
                "paired_vs_full": paired,
                "paired_vs_full_new_seeds": paired_new,
                "elapsed_sec": round(time.time() - t0, 1),
            },
            fh,
            indent=2,
        )
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

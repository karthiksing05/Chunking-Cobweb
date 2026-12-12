"""Extract genuine, reproducible chess and grammar case studies from unmodified TrellisSNML.

Runs on a compute node via SLURM (single seed=13, matching run_v22_chess_unified.py and
run_v21_grammar_suite.py) and writes:
  experiments/v3/results/snml_v2/case_studies_seed13.json

Nothing in src/trellis2/trellis_snml.py is modified.
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.environ.setdefault("TRELLIS_CWP_BUILD", "/coc/flash10/ksingara3/cobweb-private-trellis-main/build-trellis-snml")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "v3"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "v3", "diag"))

from trellis2 import chess as C
from trellis2.trellis_snml import TrellisSNML
from run_v22_chess_unified import DATA_DIR, FixedCountingChess, randomize_position, cs_code
import r230_grammar as G1
import r234_grammar2 as G2
from run_snml_g1g2 import g1_gold


def recall_with_roles(L: TrellisSNML, pos, wm_slots: int = 4):
    """Exact mirror of L.recall_board() that additionally annotates each recalled piece as
    'core' (content tree), 'slot' (context-tree variable slot), or 'raw' (single-piece fallback),
    and verifies exact parity with L.recall_board()."""
    L.prepare_board_mdl()
    ref_n, ref_kept = L.recall_board(pos, wm_slots=wm_slots)

    raw_bits = math.log2(768.0)
    raw_cost = 1.0 + raw_bits
    cands = [
        {
            "pieces": [(sq, pos[sq])],
            "roles": {sq: "raw"},
            "mdl": raw_cost,
            "kind": "raw",
            "tpl_id": None,
            "tpl_n": 0,
        }
        for sq in sorted(pos.keys(), key=L._sq_key)
    ]
    _, adj = L._board_components(pos)

    if L._b_tpl_stats:
        # Build node-id -> obs count map from t_cnt
        nid_to_n = {}
        if L.t_cnt.root is not None:
            def _sum_obs(nd):
                v = L._b_leaf_n_obs.get(nd.id, 1.0) if not nd.children else sum(_sum_obs(ch) for ch in nd.children)
                nid_to_n[nd.id] = int(round(v))
                return v
            _sum_obs(L.t_cnt.root)

        board_items = [(sq, pos[sq], L._board_sym(pos[sq], sq, eval_time=True)) for sq in sorted(pos.keys(), key=L._sq_key)]
        hits = Counter()
        for _, _, s in board_items:
            for tid in L._b_sym_to_tpls.get(s, ()):
                hits[tid] += 1
        min_core = 2 if L.board_use_ctx else 1
        for tid, _ in hits.most_common(150):
            ptr_bits, b0, core_deltas, slot_syms = L._b_tpl_stats[tid]
            piece_info = {}
            n_core = 0
            for sq, p, s in board_items:
                if s in core_deltas:
                    piece_info[sq] = (core_deltas[s], None)
                    n_core += 1
                elif s in slot_syms:
                    cid, s_delta, id_b = slot_syms[s]
                    piece_info[sq] = (s_delta + id_b, cid)
            if len(piece_info) < 2 or n_core < min_core:
                continue
            core_sqs = [sq for sq, (_, cid) in piece_info.items() if cid is None]
            seed_sq = min(core_sqs, key=lambda sq: (piece_info[sq][0], L._sq_key(sq)))
            chosen = [seed_sq]
            chosen_set = {seed_sq}
            used_slots = set()
            d0, _ = piece_info[seed_sq]
            frontier = {nb for nb in adj.get(seed_sq, ()) if nb in piece_info}
            cur_bits = ptr_bits + b0 + d0
            best_bpp = raw_cost
            best_k = 0
            best_cost = float("inf")
            n_core_in = 1
            while frontier:
                valid_f = [sq for sq in frontier if piece_info[sq][1] is None or piece_info[sq][1] not in used_slots]
                if not valid_f:
                    break
                nxt_sq = min(valid_f, key=lambda sq: (piece_info[sq][0], L._sq_key(sq)))
                frontier.remove(nxt_sq)
                dn, cn = piece_info[nxt_sq]
                if cn is not None:
                    used_slots.add(cn)
                else:
                    n_core_in += 1
                chosen.append(nxt_sq)
                chosen_set.add(nxt_sq)
                cur_bits += dn
                for nb in adj.get(nxt_sq, ()):
                    if nb in piece_info and nb not in chosen_set:
                        frontier.add(nb)
                k = len(chosen)
                bpp = cur_bits / k
                if bpp < best_bpp and n_core_in >= min_core:
                    best_bpp = bpp
                    best_k = k
                    best_cost = cur_bits
            if best_k >= 2 and best_cost < best_k * raw_cost:
                sel = chosen[:best_k]
                pcs = sorted([(sq, pos[sq]) for sq in sel], key=lambda x: L._sq_key(x[0]))
                roles = {sq: ("core" if piece_info[sq][1] is None else "slot") for sq in sel}
                cands.append({
                    "pieces": pcs,
                    "roles": roles,
                    "mdl": best_cost,
                    "kind": "2tree",
                    "tpl_id": tid,
                    "tpl_n": nid_to_n.get(tid, 0),
                })

    cands.sort(key=lambda nd: (nd["mdl"] / len(nd["pieces"]), nd["mdl"], L._sq_key(nd["pieces"][0][0])))
    kept = []
    used_sqs = set()
    for nd in cands:
        if len(kept) >= wm_slots:
            break
        nd_sqs = {sq for sq, _ in nd["pieces"]}
        if nd_sqs & used_sqs:
            continue
        kept.append(nd)
        used_sqs |= nd_sqs

    assert sum(len(nd["pieces"]) for nd in kept) == ref_n
    for a, b in zip(kept, ref_kept):
        assert a["pieces"] == b["pieces"]
    return kept


def sq_to_alg(sq):
    return "abcdefgh"[sq[0]] + str(sq[1] + 1)


def serialize_board_case(pos, kept_full, kept_cf=None, kept_class_a=None, board_idx=0, kind="mid"):
    def ser_chunks(kept, has_roles=True):
        out = []
        for nd in kept:
            pcs = []
            for sq, p in nd["pieces"]:
                role = nd["roles"][sq] if has_roles else ("chunk" if len(nd["pieces"]) >= 2 else "raw")
                pcs.append({"file": sq[0], "rank": sq[1], "alg": sq_to_alg(sq), "piece": p, "role": role})
            # Compute Chase & Simon pairwise codes inside this chunk
            codes = Counter()
            for i in range(len(nd["pieces"])):
                for j in range(i):
                    sqa, pa = nd["pieces"][j]
                    sqb, pb = nd["pieces"][i]
                    codes[cs_code(pos, sqa, pa, sqb, pb)] += 1
            out.append({
                "size": len(pcs),
                "n_core": sum(1 for x in pcs if x["role"] == "core"),
                "n_slot": sum(1 for x in pcs if x["role"] == "slot"),
                "mdl_bits": round(nd["mdl"], 2),
                "bpp": round(nd["mdl"] / len(pcs), 2),
                "kind": nd.get("kind", "chunk" if len(pcs) >= 2 else "raw"),
                "tpl_n": nd.get("tpl_n", 0),
                "pieces": pcs,
                "cs_codes": dict(codes),
            })
        return out

    return {
        "board_idx": board_idx,
        "kind": kind,
        "n_total_pieces": len(pos),
        "board": [{"file": sq[0], "rank": sq[1], "alg": sq_to_alg(sq), "piece": p} for sq, p in sorted(pos.items())],
        "master_full_n": sum(len(nd["pieces"]) for nd in kept_full),
        "master_full_chunks": ser_chunks(kept_full, has_roles=True),
        "master_cf_n": sum(len(nd["pieces"]) for nd in kept_cf) if kept_cf is not None else None,
        "master_cf_chunks": ser_chunks(kept_cf, has_roles=False) if kept_cf is not None else None,
        "class_a_full_n": sum(len(nd["pieces"]) for nd in kept_class_a) if kept_class_a is not None else None,
        "class_a_full_chunks": ser_chunks(kept_class_a, has_roles=True) if kept_class_a is not None else None,
    }


def extract_chess(seed: int = 13):
    t0 = time.time()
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
    test_rnd = [randomize_position(mid_all[mi[50 + j]], rt) for j in range(20)]

    L = TrellisSNML(seed=seed, spatial=True, board_tau=30, board_use_ctx=True, board_use_cnt=True)
    CF = FixedCountingChess(tau=30)

    # Train to Class A (300) first to capture same-board progression
    class_a_mid = {}
    for idx, pos in enumerate(tr[:27000], 1):
        L.learn_board(pos)
        CF.learn_board(pos)
        if idx == 300:
            for bi, b in enumerate(test_mid):
                class_a_mid[bi] = recall_with_roles(L, b, wm_slots=4)

    # Evaluate Master (27,000) on all 50 middlegame & 20 random boards
    mid_cases = []
    for bi, b in enumerate(test_mid):
        kf = recall_with_roles(L, b, wm_slots=4)
        _, kcf = CF.recall_board(b, wm_slots=4)
        mid_cases.append(serialize_board_case(b, kf, kcf, class_a_mid[bi], board_idx=bi, kind="mid"))

    rnd_cases = []
    for bi, b in enumerate(test_rnd):
        kf = recall_with_roles(L, b, wm_slots=4)
        _, kcf = CF.recall_board(b, wm_slots=4)
        rnd_cases.append(serialize_board_case(b, kf, kcf, None, board_idx=bi, kind="rnd"))

    # Select top illustrative middlegame cases: high recall, >= 2 slot pieces, beats Fixed Counting,
    # clear progression from Class A -> Master
    def mid_score(c):
        n_slot = sum(ch["n_slot"] for ch in c["master_full_chunks"])
        n_core = sum(ch["n_core"] for ch in c["master_full_chunks"])
        n_2tree = sum(1 for ch in c["master_full_chunks"] if ch["kind"] == "2tree")
        gain_cf = c["master_full_n"] - (c["master_cf_n"] or 0)
        gain_ca = c["master_full_n"] - (c["class_a_full_n"] or 0)
        return (
            1 if (14 <= c["master_full_n"] <= 20 and n_slot >= 2 and n_2tree >= 3 and gain_cf >= 2 and gain_ca >= 4) else 0,
            min(n_slot, 4),
            gain_cf,
            gain_ca,
            n_core,
        )

    mid_sorted = sorted(mid_cases, key=mid_score, reverse=True)
    # Select representative random boards (near mean ~4-5 pieces)
    rnd_sorted = sorted(rnd_cases, key=lambda c: (abs(c["master_full_n"] - 5), -c["n_total_pieces"]))

    print(f"Chess extracted in {time.time() - t0:.1f}s; top mid: n={mid_sorted[0]['master_full_n']} "
          f"(Class A={mid_sorted[0]['class_a_full_n']}, CF={mid_sorted[0]['master_cf_n']}), "
          f"top rnd: n={rnd_sorted[0]['master_full_n']}", flush=True)
    return {
        "seed": seed,
        "mean_mid": round(sum(c["master_full_n"] for c in mid_cases) / len(mid_cases), 2),
        "mean_rnd": round(sum(c["master_full_n"] for c in rnd_cases) / len(rnd_cases), 2),
        "top_mid_cases": mid_sorted[:8],
        "top_rnd_cases": rnd_sorted[:4],
    }


def extract_grammar(seed: int = 13):
    t0 = time.time()
    out = {}
    for gname, gmod, gfn in [("G1", G1, g1_gold), ("G2", G2, G2.gold)]:
        corp = gmod.load_corpus(seed, 2000)
        train = [s for s, _ in corp["train"]]
        held = corp["held"][:500]
        train_set = {tuple(s) for s in train}
        L = TrellisSNML(seed=seed)
        for s in train:
            L.learn(s)

        # Basic-level word categories in T_ctx
        cats = defaultdict(list)
        for u in L.unit_leaf:
            if u[0] == "w":
                cats[L.coarse_id(u)].append(u[1])
        cat_list = sorted([sorted(ws) for ws in cats.values()], key=lambda x: -len(x))

        # Concrete parse examples
        exact_ok = []
        rc_miss = []
        pp_ok = []
        for s in held:
            pred = L.parse(s)
            gold = gfn(s)
            if pred == gold and 6 <= len(s) <= 10:
                if "with" in s or "at" in s:
                    pp_ok.append({"sent": s, "pred": sorted(pred), "gold": sorted(gold)})
                else:
                    exact_ok.append({"sent": s, "pred": sorted(pred), "gold": sorted(gold)})
            if gname == "G2" and "that" in s and 7 <= len(s) <= 11:
                rc_miss.append({"sent": s, "pred": sorted(pred), "gold": sorted(gold)})

        # Novel generated sentences
        rng = random.Random(seed + 999)
        novel_ok = []
        seen_nov = set()
        for _ in range(300):
            s = L.generate(rng)
            if not s:
                continue
            st = tuple(s)
            if st in train_set or st in seen_nov:
                continue
            j = gmod.judge(s)
            if j == "R-sem" and 5 <= len(s) <= 10:
                seen_nov.add(st)
                novel_ok.append(" ".join(s))
                if len(novel_ok) >= 12:
                    break

        out[gname] = {
            "categories": cat_list,
            "exact_ok": exact_ok[:6],
            "pp_ok": pp_ok[:6],
            "rc_miss": rc_miss[:6],
            "novel_sem_ok": novel_ok,
        }
    print(f"Grammar extracted in {time.time() - t0:.1f}s", flush=True)
    return out


def main():
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=2) as ex:
        f_gram = ex.submit(extract_grammar, 13)
        f_chess = ex.submit(extract_chess, 13)
        res = {"grammar": f_gram.result(), "chess": f_chess.result()}
    out_path = os.path.join(ROOT, "experiments", "v3", "results", "snml_v2", "case_studies_seed13.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print("Wrote", out_path, flush=True)


if __name__ == "__main__":
    main()

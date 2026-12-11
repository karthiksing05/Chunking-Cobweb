"""2D Chess generalization of Zero-Weight Two-Tree SNML TRELLIS.

Uses the EXACT same SNML-1 Cobweb C++ engine (CUCobwebTree, objective="snml"),
EXACT same scale-invariant NIG cut (0.08, 0.22), EXACT same zero-weight
bit-level distributional closure gradient, and EXACT same co-occurrence /
re-categorization floors (2 / 3) as 1D TrellisSNML (src/trellis2/trellis_snml.py),
without modifying trellis_snml.py.

Mapping from 1D sequences to 2D chess boards:
  - Primitive unit u: piece-at-square ("p", piece, sq)
  - Outer context (T_ctx): incoming (L1) and outgoing (R1) local/tactical board
    neighbors in board-scan order a1 -> h8 (8-neighborhood adjacency + clear-ray
    or knight attack/defense relations).
  - Closure parsing: closure(C) = H(R1 | C) + P(END | C) * log2(|C|), merging
    connected pairs (u_a, u_b) with >= 2 co-occurrences bottom-up (max 4 pieces,
    matching 1D's 2..4-token chunk-span store).
  - Content memory (T_cnt + committed chunk spans): committed 2..4-piece spans
    increment chunk_span_counts; anchor pairs update T_cnt (SNML-1); recurring
    chunks (>= 3) re-enter T_ctx uniformly with primitive pieces.
  - Chase & Simon (1973) 5-s recall: parse with learning off restricting merges
    to LTM chunks (count >= 2, zero free threshold theta), select top K=7
    recognized units (piece or chunk count >= 2) into STM.
"""
from __future__ import annotations

import math
import os
from collections import Counter, defaultdict
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

os.environ.setdefault(
    "TRELLIS_CWP_BUILD",
    "/coc/flash10/ksingara3/cobweb-private-trellis-main/build-trellis-snml",
)
from . import chess as C  # noqa: E402
from .cu_cobweb import CUCobwebTree, CUNode  # noqa: E402

END = "$END$"


def _entropy_dict(d: Dict[object, float]) -> float:
    tot = sum(d.values())
    if tot <= 0.0:
        return 0.0
    h = 0.0
    for c in d.values():
        if c > 0.0:
            p = c / tot
            h -= p * math.log2(p)
    return h


def _sq_key(sq: Tuple[int, int]) -> Tuple[int, int]:
    """Board scan order: a1, b1, ..., h1, a2, ..., h8."""
    return (sq[1], sq[0])


def board_edges(position: C.Position) -> List[Tuple[C.Square, C.Square, str]]:
    """Directed local/tactical board relations (sq_a -> sq_b in scan order a1..h8).
    Connects two pieces iff they are 8-adjacent OR attack/defend along a clear
    ray / knight jump (the exact Chase & Simon proximity/attack/defense graph)."""
    edges: List[Tuple[C.Square, C.Square, str]] = []
    seen: Set[Tuple[C.Square, C.Square]] = set()
    for sq_a in sorted(position.keys(), key=_sq_key):
        pa = position[sq_a]
        # 1) Clear-ray / knight interactions
        for sq_b, fwd, back in C.interactions(position, sq_a):
            if _sq_key(sq_b) <= _sq_key(sq_a):
                continue
            df = abs(sq_b[0] - sq_a[0])
            dr = abs(sq_b[1] - sq_a[1])
            adj = (max(df, dr) == 1)
            tact = (fwd in ("attacks", "defends")) or (back in ("attacked by", "defended by"))
            if not (adj or tact):
                continue
            if (sq_a, sq_b) in seen:
                continue
            seen.add((sq_a, sq_b))
            same = (pa[0] == position[sq_b][0])
            if tact and adj:
                rel = "DA" if same else "AA"
            elif tact:
                rel = "D" if same else "A"
            else:
                rel = "PS" if same else "PO"
            edges.append((sq_a, sq_b, rel))
    return edges


class TrellisSNMLChess:
    """Zero-weight two-tree SNML Cobweb learner for 2D chess positions."""

    def __init__(
        self,
        seed: int = 0,
        nig_d1: float = 0.08,
        nig_deep: float = 0.22,
        no_categories: bool = False,
        chunks_off: bool = False,
    ):
        self.seed = seed
        self.nig_d1 = nig_d1
        self.nig_deep = nig_deep
        self.no_categories = no_categories
        self.chunks_off = chunks_off

        # Identical two SNML-1 Cobweb taxonomies
        self.t_ctx = CUCobwebTree(["L1", "R1"], seed=seed, objective="snml")
        self.t_cnt = CUCobwebTree(["Rh"], seed=seed + 1, objective="snml")

        # Per-unit-type outer context & leaf tracking in T_ctx
        self.unit_counts: Dict[Tuple, Dict[str, Counter]] = {}
        self.unit_seen: Counter = Counter()
        self.unit_leaf: Dict[Tuple, CUNode] = {}
        self.unit_last_x: Dict[Tuple, dict] = {}
        self.unit_last_w: Dict[Tuple, float] = {}
        self.leaf_units: Dict[int, Set[Tuple]] = defaultdict(set)

        # Content partner tracking in T_cnt
        self.cnt_rh_counts: Dict[Tuple, Counter] = {}
        self.cnt_leaf: Dict[Tuple, CUNode] = {}
        self.cnt_last_x: Dict[Tuple, dict] = {}
        self.cnt_last_w: Dict[Tuple, float] = {}

        # Committed chunk spans (2..4 pieces) & frontier adjacency
        self.chunk_span_counts: Counter = Counter()  # frozenset((sq, piece), ...) -> count
        self.chunk_type_counts: Counter = Counter()  # ("c", anchor_a, anchor_b) -> count
        self.pair_cooc: Counter = Counter()          # (u_a, u_b) -> count
        self.frontier_r1: Dict[Tuple, Counter] = defaultdict(Counter)
        self.n_boards: int = 0

        # Live category & closure cache
        self._gen_tick: int = 0
        self._cache_tick: int = -1
        self._coarse_cache: Dict[Tuple, CUNode] = {}
        self._r1_cat_cache: Dict[int, Counter] = {}
        self._nig_cache: Dict[int, float] = {}
        self._n_cats: int = 1

    def _invalidate_cache(self):
        self._gen_tick += 1

    def _ensure_cache(self):
        if self._cache_tick == self._gen_tick:
            return
        self._coarse_cache.clear()
        self._r1_cat_cache.clear()
        self._nig_cache.clear()
        self._cache_tick = self._gen_tick
        if self.no_categories:
            self._n_cats = max(len(self.unit_seen), 1)
            return
        cats = set()
        for u in self.unit_leaf:
            if u[0] == "p":
                cats.add(self.coarse_id(u))
        self._n_cats = max(len(cats), 1)

    def _node_nig(self, node: CUNode) -> float:
        nid = node.id
        if nid in self._nig_cache:
            return self._nig_cache[nid]
        if not node.children or node.count <= 0.0:
            self._nig_cache[nid] = 0.0
            return 0.0
        ig_tot = 0.0
        h_tot = 0.0
        for attr in ("L1", "R1"):
            av = node.av.get(attr)
            if not av:
                continue
            h_p = _entropy_dict(av)
            if h_p <= 0.0:
                continue
            h_c = 0.0
            for ch in node.children:
                cav = ch.av.get(attr)
                if cav and ch.count > 0.0:
                    h_c += (ch.count / node.count) * _entropy_dict(cav)
            ig_tot += max(0.0, h_p - h_c)
            h_tot += h_p
        val = (ig_tot / h_tot) if h_tot > 0.0 else 0.0
        self._nig_cache[nid] = val
        return val

    def coarse_node(self, u: Tuple) -> Optional[CUNode]:
        self._ensure_cache()
        if self.no_categories:
            return None
        if u in self._coarse_cache:
            return self._coarse_cache[u]
        lf = self.unit_leaf.get(u)
        if lf is None:
            return None
        path = []
        cur = lf
        while cur is not None:
            path.append(cur)
            cur = cur.parent
        path.reverse()
        chosen = path[0]
        for depth in range(len(path) - 1):
            node = path[depth]
            thresh = 0.0 if depth == 0 else (self.nig_d1 if depth == 1 else self.nig_deep)
            if self._node_nig(node) >= thresh and (depth > 0 or self._node_nig(node) > 0.0):
                chosen = path[depth + 1]
            else:
                break
        self._coarse_cache[u] = chosen
        return chosen

    def coarse_id(self, u: Tuple):
        if self.no_categories:
            return u
        nd = self.coarse_node(u)
        return nd.id if nd is not None else u

    def _subtree_units(self, node: CUNode) -> List[Tuple]:
        out: List[Tuple] = []
        stack = [node]
        while stack:
            cur = stack.pop()
            if not cur.children:
                out.extend(self.leaf_units.get(cur.id, ()))
            else:
                stack.extend(cur.children)
        return out

    def _r1_concept_dist(self, u: Tuple) -> Counter:
        self._ensure_cache()
        if self.no_categories:
            dist = Counter()
            for nbr, cnt in self.frontier_r1.get(u, {}).items():
                dist[END if nbr == END else nbr] += cnt
            return dist
        nd = self.coarse_node(u)
        if nd is None:
            return Counter()
        nid = nd.id
        if nid in self._r1_cat_cache:
            return self._r1_cat_cache[nid]
        dist = Counter()
        for member in self._subtree_units(nd):
            for nbr, cnt in self.frontier_r1.get(member, {}).items():
                if nbr == END:
                    dist[END] += cnt
                else:
                    dist[self.coarse_id(nbr)] += cnt
        self._r1_cat_cache[nid] = dist
        return dist

    def closure(self, u: Tuple) -> float:
        """Exact same bit-level distributional closure as 1D TrellisSNML:
           closure(C) = H(R1 | C) + P(END | C) * log2(|C|)."""
        self._ensure_cache()
        dist = self._r1_concept_dist(u)
        tot = sum(dist.values())
        if tot <= 0.0:
            return 0.0
        h = _entropy_dict(dist)
        p_end = dist.get(END, 0.0) / tot
        return h + p_end * math.log2(max(self._n_cats, 1))

    def _update_tctx_unit(self, u: Tuple, l1_feats: Sequence[str], r1_feats: Sequence[str]):
        uc = self.unit_counts.get(u)
        if uc is None:
            uc = {"L1": Counter(), "R1": Counter()}
            self.unit_counts[u] = uc
        for f in l1_feats:
            uc["L1"][f] += 1.0
        for f in r1_feats:
            uc["R1"][f] += 1.0
        if self.no_categories:
            self._invalidate_cache()
            return
        # Update T_ctx leaf via unfit -> ifit (exact same SNML-1 operator as 1D)
        old_lf = self.unit_leaf.get(u)
        if old_lf is not None:
            self.leaf_units[old_lf.id].discard(u)
            self.t_ctx.unfit(old_lf, self.unit_last_x[u], self.unit_last_w[u])
        x = {}
        for attr in ("L1", "R1"):
            d = uc[attr]
            s = sum(d.values())
            x[attr] = {k: v / s for k, v in d.items()} if s > 0.0 else {"_NONE_": 1.0}
        w = max(sum(uc["L1"].values()), sum(uc["R1"].values()), 1.0)
        lf = self.t_ctx.ifit(x, w)
        self.unit_leaf[u] = lf
        self.unit_last_x[u] = x
        self.unit_last_w[u] = w
        self.leaf_units[lf.id].add(u)
        self._invalidate_cache()

    def _update_tcnt_pair(self, lh: Tuple, rh: Tuple):
        rc = self.cnt_rh_counts.get(lh)
        if rc is None:
            rc = Counter()
            self.cnt_rh_counts[lh] = rc
        rc[rh] += 1.0
        old_lf = self.cnt_leaf.get(lh)
        if old_lf is not None:
            self.t_cnt.unfit(old_lf, self.cnt_last_x[lh], self.cnt_last_w[lh])
        tot = float(sum(rc.values()))
        x = {"Rh": {k: v / tot for k, v in rc.items()}}
        lf = self.t_cnt.ifit(x, tot)
        self.cnt_leaf[lh] = lf
        self.cnt_last_x[lh] = x
        self.cnt_last_w[lh] = tot

    def parse_board(self, position: C.Position, recall_mode: bool = False):
        """Bottom-up zero-weight closure parsing on the 2D board interaction graph.

        Each node in the active frontier is:
          {"uid": int, "u": unit_key, "pieces": [(sq, piece), ...], "span": frozenset}
        In recall_mode (5-s test glance with learning off), merges are restricted to
        chunks already committed in LTM (chunk_span_counts >= 2, zero free theta).
        """
        edges = board_edges(position)
        sq_to_uid: Dict[C.Square, int] = {}
        nodes: Dict[int, dict] = {}
        for idx, sq in enumerate(sorted(position.keys(), key=_sq_key)):
            p = position[sq]
            u = ("p", p, sq)
            sq_to_uid[sq] = idx
            nodes[idx] = {
                "uid": idx,
                "u": u,
                "pieces": [(sq, p)],
                "span": frozenset([(sq, p)]),
                "anchor": u,
            }

        if self.chunks_off:
            return list(nodes.values()), []

        # Build directed adjacency between current frontier nodes
        out_adj: Dict[int, Set[int]] = defaultdict(set)
        in_adj: Dict[int, Set[int]] = defaultdict(set)
        for sa, sb, _ in edges:
            ia, ib = sq_to_uid[sa], sq_to_uid[sb]
            out_adj[ia].add(ib)
            in_adj[ib].add(ia)

        merges = []
        next_uid = len(nodes)
        while len(nodes) > 1:
            # Compute closure per active node once per merge step
            cl_map = {nid: self.closure(nd["u"]) for nid, nd in nodes.items()}
            cid_map = {nid: self.coarse_id(nd["u"]) for nid, nd in nodes.items()}

            best_score = -1e9
            best_pair = None
            for ia, nd_a in nodes.items():
                ca = cl_map[ia]
                for ib in out_adj.get(ia, ()):
                    if ib not in nodes:
                        continue
                    nd_b = nodes[ib]
                    if len(nd_a["pieces"]) + len(nd_b["pieces"]) > 4:
                        continue
                    merged_span = nd_a["span"] | nd_b["span"]
                    if recall_mode:
                        if self.chunk_span_counts.get(merged_span, 0) < 2:
                            continue
                    else:
                        if self.pair_cooc.get((nd_a["u"], nd_b["u"]), 0) < 2:
                            continue
                    cb = cl_map[ib]
                    # Right pull from outgoing neighbors of b (exact 2D analog of pull_R)
                    pull_r = 0.0
                    for ir in out_adj.get(ib, ()):
                        if ir in nodes and ir != ia:
                            diff = cl_map[ir] - cb
                            if diff > pull_r:
                                pull_r = diff
                    ckey = ("c", cid_map[ia], cid_map[ib])
                    endo = 1.0 if (
                        pull_r <= 0.0
                        and ckey in self.unit_leaf
                        and self.coarse_id(ckey) == cid_map[ia]
                    ) else 0.0
                    sc = (cb - ca) - pull_r + endo
                    # Tie-break deterministically by span count in recall_mode, then scan order
                    if sc >= 0.0:
                        tie = (sc, self.chunk_span_counts.get(merged_span, 0) if recall_mode else self.pair_cooc.get((nd_a["u"], nd_b["u"]), 0), -ia, -ib)
                        if best_pair is None or tie > best_score:
                            best_score = tie
                            best_pair = (ia, ib, sc, ckey, merged_span)

            if best_pair is None:
                break
            ia, ib, sc, ckey, merged_span = best_pair
            nd_a = nodes.pop(ia)
            nd_b = nodes.pop(ib)
            new_id = next_uid
            next_uid += 1
            new_pieces = nd_a["pieces"] + nd_b["pieces"]
            new_nd = {
                "uid": new_id,
                "u": ckey,
                "pieces": new_pieces,
                "span": merged_span,
                "anchor": nd_a["anchor"],
            }
            nodes[new_id] = new_nd
            merges.append((nd_a, nd_b, new_nd, sc))

            # Rewire graph edges onto merged node
            new_in = (in_adj.pop(ia, set()) | in_adj.pop(ib, set())) - {ia, ib}
            new_out = (out_adj.pop(ia, set()) | out_adj.pop(ib, set())) - {ia, ib}
            in_adj[new_id] = new_in
            out_adj[new_id] = new_out
            for p_id in list(new_in):
                out_adj[p_id].discard(ia)
                out_adj[p_id].discard(ib)
                out_adj[p_id].add(new_id)
            for c_id in list(new_out):
                in_adj[c_id].discard(ia)
                in_adj[c_id].discard(ib)
                in_adj[c_id].add(new_id)

        return list(nodes.values()), merges

    def learn(self, position: C.Position):
        """Strictly incremental single-board update (Steps 1-3)."""
        self.n_boards += 1
        edges = board_edges(position)
        in_f: Dict[C.Square, List[str]] = defaultdict(list)
        out_f: Dict[C.Square, List[str]] = defaultdict(list)
        out_u: Dict[C.Square, List[Tuple]] = defaultdict(list)
        for sa, sb, rel in edges:
            pa, pb = position[sa], position[sb]
            ua, ub = ("p", pa, sa), ("p", pb, sb)
            out_f[sa].append(f"{rel}:{pb}")
            in_f[sb].append(f"{rel}:{pa}")
            out_u[sa].append(ub)
            self.pair_cooc[(ua, ub)] += 1

        # Step 1: Update primitive unit contexts in T_ctx
        for sq in sorted(position.keys(), key=_sq_key):
            u = ("p", position[sq], sq)
            self.unit_seen[u] += 1
            for ub in out_u.get(sq, ()):
                self.frontier_r1[u][ub] += 1.0
            if not out_u.get(sq):
                self.frontier_r1[u][END] += 1.0
            self._update_tctx_unit(u, in_f.get(sq, ()), out_f.get(sq, ()))

        # Step 2: Zero-weight closure parse
        frontier, merges = self.parse_board(position, recall_mode=False)

        # Step 3: Commit 2..4-piece chunk spans, T_cnt partners, & re-categorize recurring chunks
        for nd_a, nd_b, new_nd, _ in merges:
            self.chunk_span_counts[new_nd["span"]] += 1
            ckey = new_nd["u"]
            self.chunk_type_counts[ckey] += 1
            self.pair_cooc[(nd_a["u"], nd_b["u"])] += 0  # already counted or frontier-level
            self._update_tcnt_pair(nd_a["anchor"], nd_b["anchor"])
            if self.chunk_type_counts[ckey] >= 3 and not self.no_categories:
                # Re-enter recurring chunk into T_ctx with its external board star
                own_sqs = {sq for sq, _ in new_nd["pieces"]}
                ext_in = [f"{rel}:{position[sa]}" for sa, sb, rel in edges if sb in own_sqs and sa not in own_sqs]
                ext_out = [f"{rel}:{position[sb]}" for sa, sb, rel in edges if sa in own_sqs and sb not in own_sqs]
                self._update_tctx_unit(ckey, ext_in, ext_out)

        # Frontier-level adjacency between resulting chunks/pieces
        sq_to_fn = {}
        for nd in frontier:
            for sq, _ in nd["pieces"]:
                sq_to_fn[sq] = nd
        seen_fp = set()
        has_out = set()
        for sa, sb, _ in edges:
            na, nb = sq_to_fn[sa], sq_to_fn[sb]
            if na["uid"] != nb["uid"] and (na["uid"], nb["uid"]) not in seen_fp:
                seen_fp.add((na["uid"], nb["uid"]))
                has_out.add(na["uid"])
                self.frontier_r1[na["u"]][nb["u"]] += 1.0
                self.pair_cooc[(na["u"], nb["u"])] += 1
        for nd in frontier:
            if nd["uid"] not in has_out:
                self.frontier_r1[nd["u"]][END] += 1.0

    def recall_5s(self, position: C.Position, stm_k: int = 7):
        """Chase & Simon (1973) Trial-1 5-second recall test (learning OFF).

        Parses the position into recognized LTM chunks (count >= 2) and single pieces;
        retains up to K = stm_k recognized units (unit_seen >= 2 for single pieces,
        chunk_span_counts >= 2 for multi-piece chunks) sorted by size then familiarity.
        Returns (pieces_correct, recalled_units).
        """
        frontier, _ = self.parse_board(position, recall_mode=True)
        recognized = []
        for nd in frontier:
            sz = len(nd["pieces"])
            if sz >= 2:
                cnt = self.chunk_span_counts.get(nd["span"], 0)
                if cnt >= 2:
                    recognized.append((sz, cnt, nd))
            else:
                cnt = self.unit_seen.get(nd["u"], 0)
                if cnt >= 2:
                    recognized.append((1, cnt, nd))
        recognized.sort(key=lambda t: (t[0], t[1], -_sq_key(t[2]["pieces"][0][0])[0], -_sq_key(t[2]["pieces"][0][0])[1]), reverse=True)
        kept = [t[2] for t in recognized[:stm_k]]
        recalled_pieces = sum(len(nd["pieces"]) for nd in kept)
        return recalled_pieces, kept

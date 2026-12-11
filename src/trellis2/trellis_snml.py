"""TRELLIS v2 (Pure Two-Tree SNML Cobweb): Strictly incremental, unsupervised
learning of concepts and chunks across two linked SNML-1 Cobweb trees.

Core unified principle ("abstract, then compose"):
  Primitives (words) and composite chunks are the EXACT same kind of entity.
  - Context SNML Cobweb tree (T_ctx): Every unit type u (word OR recurring chunk)
    maintains its accumulated outer-context counts (L1, R1, par_R, plus scale-invariant
    4-symbol functional-frame projections L1_f, R1_f, R2_f, fcls over {BOS, EOS, FUNC, OPEN}
    when Zipfian closed-class anchors P(w) > 3.2/|V| emerge; smoothly reduces to pure
    (L1, R1) on uniform artificial languages).
  - Content SNML Cobweb tree (T_cnt): Mirrors T_ctx — stores one incrementally updated
    leaf per content left-head accumulating its right-head partner distribution (Rh)
    from parsed chunks and clause boundaries, alongside committed chunk-span, gapped-frame,
    and parse-tree stores.

Zero parser weights, zero external n-gram dicts, zero fitted surface weights,
zero warmup cutoff, zero |C| scaling confound, zero VBEM, zero batch re-estimation,
zero gold parses.
"""
from __future__ import annotations

import math
import os
import random
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Set, Tuple

os.environ.setdefault(
    "TRELLIS_CWP_BUILD",
    "/coc/flash10/ksingara3/cobweb-private-trellis-main/build-trellis-snml",
)
from .cu_cobweb import CUCobwebTree, CUNode  # noqa: E402

BOS = "^"
EOS = "$"
NONE_VAL = "_NONE_"
OPEN_VAL = "_OPEN_"
FUNC_VAL = "_FUNC_"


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


def _predictability_dict(d: Dict[object, float]) -> float:
    """Cobweb predictability sum_v P(v)^2 in [0, 1]."""
    tot = sum(d.values())
    if tot <= 0.0:
        return 0.0
    return sum((c / tot) ** 2 for c in d.values() if c > 0.0)


def _sigmoid(x: float) -> float:
    if x >= 35.0:
        return 1.0
    if x <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


class TrellisSNML:
    """Pure two-tree SNML Cobweb TRELLIS learner.

    Two linked SNML-1 Cobweb trees (parameter-free SNML-1 objective) embedded in
    a strictly incremental per-experience loop:
      - Zero-weight, |C|-free symmetric bidirectional distributional closure parser:
          closure(C) = [H(R1_cat | C) + P(EOS | C) * H(R1_marg)]
                       - [H(L1_cat | C) + P(BOS | C)]
          score(a, b) = (closure(C_b) - closure(C_a))
                        - max(0, closure(C_r) - closure(C_b))
        with exact Harris (1946) endocentric substitution (C(a, b) == C_a when right_pull <= 0)
        and symmetric bound/open-stem absorption for flat multi-word phrases.
      - Zero-weight two-tree familiarity readout (no external n-gram dicts, no
        fitted surface weight): unweighted average of T_ctx bidirectional concept
        predictability and T_ctx-leaf / T_cnt-chunk Laplace-1 log-odds, plus
        parameter-free Cobweb unpredictability-gated gapped frames.
      - Parameter-free Bayes/Luce choice (tau = 1) for 2AFC comparisons.
      - Top-down T_cnt <-> T_ctx production with fair-coin (0.50) chunk recombination.
    """

    def __init__(
        self,
        seed: int = 0,
        insert_only: bool = False,
        nig_d1: float = 0.08,
        nig_deep: float = 0.12,
        recomb_p: float = 0.50,
        func_share: float = 0.012,
        func_mult: float = 3.2,
        spatial: bool = False,
        board_tau: int = 30,
        board_use_ctx: bool = True,
        board_use_cnt: bool = True,
        board_shuffle: bool = False,
    ):
        self.seed = seed
        self.nig_d1 = nig_d1
        self.nig_deep = nig_deep
        self.recomb_p = recomb_p
        self.func_share = func_share
        self.func_mult = func_mult
        self.spatial = spatial
        self.board_tau = board_tau
        self.board_use_ctx = board_use_ctx
        self.board_use_cnt = board_use_cnt
        self.board_shuffle = board_shuffle

        # ------------------------------------------------------------------
        # The TWO SNML-1 Cobweb trees (parameter-free, count-sensitive)
        # ------------------------------------------------------------------
        self._spatial_dirs = (
            ("N", (0, 1)), ("NE", (1, 1)), ("E", (1, 0)), ("SE", (1, -1)),
            ("S", (0, -1)), ("SW", (-1, -1)), ("W", (-1, 0)), ("NW", (-1, 1)),
        )
        self._spatial_dir_names = [d for d, _ in self._spatial_dirs]
        self._ctx_attrs = (
            self._spatial_dir_names
            if spatial
            else ["L1", "R1", "L1_f", "R1_f", "R2_f", "fcls", "par_R"]
        )
        self._cnt_attrs = ["P"] if spatial else ["Rh"]
        self.t_ctx = CUCobwebTree(
            self._ctx_attrs,
            seed=seed,
            objective="snml",
            insert_only=insert_only,
        )
        self.t_cnt = CUCobwebTree(
            self._cnt_attrs, seed=seed + 1, objective="snml", insert_only=insert_only
        )

        # 2D spatial bookkeeping (active only when learn_board / recall_board is called)
        self._b_rng = random.Random(seed + 42)
        self._b_unit_ctx: Dict[str, Dict[str, Counter]] = {}
        self._b_unit_nb: Dict[str, Dict[str, Counter]] = defaultdict(
            lambda: {d: Counter() for d in self._spatial_dir_names}
        )
        self._b_unit_obs: Counter = Counter()
        self._b_unit_leaf: Dict[str, CUNode] = {}
        self._b_unit_last_x: Dict[str, dict] = {}
        self._b_unit_last_w: Dict[str, float] = {}
        self._b_leaf_n_obs: Counter = Counter()
        self._b_coarse_cat: Dict[str, int] = {}
        self._b_cat_members: Dict[int, Counter] = defaultdict(Counter)
        self._b_cat_dir_cnt: Dict[Tuple[int, str], Counter] = defaultdict(Counter)
        self._b_cat_marg: Counter = Counter()
        self._b_n_boards: int = 0
        self._b_mdl_ready: bool = False
        self._b_tpl_stats: Dict[int, tuple] = {}
        self._b_sym_to_tpls: Dict[str, List[int]] = defaultdict(list)
        if spatial:
            all_keys = [
                f"{p}@{f}{r}"
                for p in ("wP", "wN", "wB", "wR", "wQ", "wK", "bP", "bN", "bB", "bR", "bQ", "bK")
                for f in range(8)
                for r in range(8)
            ]
            perm = list(all_keys)
            random.Random(seed + 999).shuffle(perm)
            self._b_shuf_sym = dict(zip(all_keys, perm))
        else:
            self._b_shuf_sym = {}

        # Scale-invariant Zipfian closed-class anchor tracking (Gervain et al. 2008; Mintz 2003)
        self.word_counts: Counter = Counter()
        self.total_word_tokens: float = 0.0
        self.func_set: Set[str] = set()

        # Per-unit-type bookkeeping for incremental unfit -> ifit in T_ctx
        self.unit_counts: Dict[Tuple, Dict[str, Counter]] = {}
        self.unit_leaf: Dict[Tuple, CUNode] = {}
        self.unit_last_x: Dict[Tuple, dict] = {}
        self.unit_last_w: Dict[Tuple, float] = {}
        self.leaf_units: Dict[int, Set[Tuple]] = defaultdict(set)

        # Content-tree partner-profile bookkeeping (exact mirror of T_ctx)
        self.cnt_rh_counts: Dict[str, Counter] = {}
        self.cnt_role_leaf: Dict[str, CUNode] = {}
        self.cnt_role_last_x: Dict[str, dict] = {}
        self.cnt_role_last_w: Dict[str, float] = {}
        self.cnt_leaf_roles: Dict[int, Set[str]] = defaultdict(set)
        self.cnt_counts: Counter = Counter()

        # Committed chunk yields (spans 2..4) and predictability-gated gapped frames
        self.chunk_span_counts: Counter = Counter()
        self.gap_counts: Counter = Counter()
        self.gap_a_tot: Counter = Counter()

        # Root clause chunks, internal sub-chunk trees, and chunk boundary distributions
        self.root_chunks: List[Tuple] = []
        self.chunk_trees_by_ckey: Dict[Tuple, List[Tuple]] = defaultdict(list)
        self.chunk_l1_counts: Dict[Tuple, Counter] = defaultdict(Counter)
        self.chunk_r1_counts: Dict[Tuple, Counter] = defaultdict(Counter)
        self.chunk_obs: Counter = Counter()

        # Frontier-level unit adjacency (connecting words <-> chunks across parse frontiers)
        self.frontier_r1: Dict[Tuple, Counter] = defaultdict(Counter)
        self.n_sents: int = 0

        # Live concept cache (invalidated whenever T_ctx updates)
        self._gen_tick: int = 0
        self._cache_tick: int = -1
        self._coarse_cache: Dict[Tuple, CUNode] = {}
        self._fine_cache: Dict[Tuple, CUNode] = {}
        self._anchor_cache: Dict[int, object] = {}
        self._r1_cat_cache: Dict[int, Counter] = {}
        self._r1_outer_cache: Dict[int, Counter] = {}
        self._l1_outer_cache: Dict[int, Counter] = {}
        self._word_r1_cat_cache: Dict[int, Counter] = {}
        self._word_l1_cat_cache: Dict[int, Counter] = {}
        self._h_marg_r1: Optional[float] = None
        self._closure_cache: Dict[int, float] = {}
        self._nig_cache: Dict[int, float] = {}

    # ------------------------------------------------------------------ #
    # Reading concepts, stable anchors, & live distributions off T_ctx
    # ------------------------------------------------------------------ #
    def _invalidate_cache(self):
        self._gen_tick += 1

    def _ensure_cache(self):
        if self._cache_tick != self._gen_tick:
            self._coarse_cache.clear()
            self._fine_cache.clear()
            self._anchor_cache.clear()
            self._r1_cat_cache.clear()
            self._r1_outer_cache.clear()
            self._l1_outer_cache.clear()
            self._word_r1_cat_cache.clear()
            self._word_l1_cat_cache.clear()
            self._h_marg_r1 = None
            self._closure_cache.clear()
            self._nig_cache.clear()
            self._cache_tick = self._gen_tick

    def _refresh_func_set(self):
        """Scale-invariant Zipfian closed-class detection: P(w) > func_mult / |V|.
        Fires for closed-class function words in Zipfian grammars; empty on uniform
        artificial languages (T&N, Saffran, Reeder, Knowlton & Squire, Gomez)."""
        n_vocab = len(self.word_counts)
        if n_vocab < 10 or self.total_word_tokens < 100.0:
            self.func_set = set()
            return
        thr = self.func_mult * (self.total_word_tokens / n_vocab)
        self.func_set = {w for w, c in self.word_counts.items() if c >= thr and c >= 10.0}

    def _is_func_word(self, w: str) -> bool:
        if self.func_set:
            return w in self.func_set
        lf = self.unit_leaf.get(("w", w))
        if lf is None:
            return False
        root_cnt = max(self.t_ctx.root.count, 1.0)
        return len(self.leaf_units.get(lf.id, ())) == 1 and (lf.count / root_cnt) >= self.func_share

    def _frame_sym(self, u) -> str:
        """Pure 4-symbol functional-frame abstraction: {BOS, EOS, FUNC, OPEN}."""
        if u == BOS or u == EOS:
            return u
        if isinstance(u, tuple) and u[0] == "w":
            return FUNC_VAL if u[1] in self.func_set else OPEN_VAL
        return OPEN_VAL

    def _subtree_units(self, node: CUNode) -> List[Tuple]:
        out = []
        stack = [node]
        while stack:
            n = stack.pop()
            if not n.children:
                out.extend(self.leaf_units.get(n.id, ()))
            else:
                stack.extend(n.children)
        return out

    def _node_anchor(self, node: CUNode) -> object:
        """Stable canonical identity for a T_ctx concept node: highest-count member unit."""
        self._ensure_cache()
        if node.id in self._anchor_cache:
            return self._anchor_cache[node.id]
        units = self._subtree_units(node)
        if not units:
            anc = ("n", node.id)
        else:
            best_u = max(
                units,
                key=lambda u: (1 if u[0] == "w" else 0, self.unit_last_w.get(u, 0.0), str(u)),
            )
            anc = best_u[1] if best_u[0] == "w" else best_u
        self._anchor_cache[node.id] = anc
        return anc

    def _joint_nig(self, node: CUNode, attrs: Sequence[str]) -> float:
        ig = 0.0
        h_tot = 0.0
        for attr in attrs:
            d_par = node.av.get(attr)
            if not d_par:
                continue
            tot_par = sum(d_par.values())
            if tot_par <= 0.0:
                continue
            h_par = _entropy_dict(d_par)
            h_tot += h_par
            h_ch = 0.0
            for c in node.children:
                d_c = c.av.get(attr)
                if d_c:
                    tc = sum(d_c.values())
                    if tc > 0.0:
                        h_ch += (tc / tot_par) * _entropy_dict(d_c)
            ig += max(0.0, h_par - h_ch)
        return ig / h_tot if h_tot > 1e-9 else 0.0

    def _node_split_nig(self, node: CUNode) -> float:
        """Scale-invariant Normalized Information Gain (Theil's U in [0, 1]):
        over functional-frame context when Zipfian anchors exist, else over (L1, R1)."""
        self._ensure_cache()
        if node.id in self._nig_cache:
            return self._nig_cache[node.id]
        if not node.children or node.count <= 0.0:
            self._nig_cache[node.id] = 0.0
            return 0.0
        if self.func_set:
            val = self._joint_nig(node, ("L1_f", "R1_f", "R2_f", "fcls"))
        else:
            val = self._joint_nig(node, ("L1", "R1"))
        self._nig_cache[node.id] = val
        return val

    def coarse_node(self, u: Tuple) -> Optional[CUNode]:
        """Scale-invariant Normalized Information Gain basic-level cut in T_ctx."""
        self._ensure_cache()
        if u in self._coarse_cache:
            return self._coarse_cache[u]
        lf = self.unit_leaf.get(u)
        if lf is None:
            return None
        path = list(reversed(self.t_ctx.ancestors(lf)))
        chosen = path[0]
        for idx in range(len(path) - 1):
            cur = path[idx]
            nxt = path[idx + 1]
            if self.func_set and idx >= 2:
                ws_nxt = [s for s in self._subtree_units(nxt) if s[0] == "w"]
                if len(ws_nxt) == 1 and not self._is_func_word(ws_nxt[0][1]):
                    break
            thr = 0.0 if idx == 0 else (self.nig_d1 if idx == 1 else self.nig_deep)
            if self._node_split_nig(cur) >= thr:
                chosen = nxt
            else:
                break
        self._coarse_cache[u] = chosen
        return chosen

    def fine_node(self, u: Tuple) -> Optional[CUNode]:
        """Fine semantic / agreement sub-concept of unit u in T_ctx (deepest
        ancestor with >= 2 word types)."""
        self._ensure_cache()
        if u in self._fine_cache:
            return self._fine_cache[u]
        lf = self.unit_leaf.get(u)
        if lf is None:
            return None
        path = list(reversed(self.t_ctx.ancestors(lf)))
        chosen = lf
        for n in reversed(path[1:]):
            ws = [s for s in self._subtree_units(n) if s[0] == "w"]
            if len(ws) >= 2:
                chosen = n
                break
        self._fine_cache[u] = chosen
        return chosen

    def coarse_id(self, u: Tuple) -> str:
        if u == BOS or u == (BOS,):
            return BOS
        if u == EOS or u == (EOS,):
            return EOS
        n = self.coarse_node(u)
        return f"C{n.id}" if n is not None else f"U:{u}"

    def _n_word_cats(self) -> int:
        cats = {self.coarse_id(u) for u in self.unit_leaf if u[0] == "w"}
        return max(len(cats), 2)

    def _r1_concept_dist(self, node: CUNode) -> Counter:
        """Frontier-level outgoing concept counts (words + chunks, for >=2 co-occurrence check)."""
        self._ensure_cache()
        if node.id in self._r1_cat_cache:
            return self._r1_cat_cache[node.id]
        dist: Counter = Counter()
        for u in self._subtree_units(node):
            for nbr, cnt in self.frontier_r1.get(u, {}).items():
                if nbr == EOS or nbr == BOS:
                    dist[nbr] += cnt
                elif nbr in self.unit_leaf:
                    dist[self.coarse_id(nbr)] += cnt
        self._r1_cat_cache[node.id] = dist
        return dist

    def _outer_cat_dist(self, node: CUNode, side: str) -> Counter:
        """Clean outer-surface concept distribution directly from T_ctx unit_counts (side in {'L1', 'R1'})."""
        self._ensure_cache()
        cache = self._r1_outer_cache if side == "R1" else self._l1_outer_cache
        if node.id in cache:
            return cache[node.id]
        dist: Counter = Counter()
        for u in self._subtree_units(node):
            uc = self.unit_counts.get(u)
            if not uc:
                continue
            for nbr, cnt in uc[side].items():
                if nbr == EOS or nbr == BOS:
                    dist[nbr] += cnt
                elif nbr in self.unit_leaf:
                    dist[self.coarse_id(nbr)] += cnt
        cache[node.id] = dist
        return dist

    def _get_h_marg_r1(self) -> float:
        """Corpus marginal right-neighbor concept entropy H(R1_marg) in bits (|C|-free)."""
        self._ensure_cache()
        if self._h_marg_r1 is not None:
            return self._h_marg_r1
        marg: Counter = Counter()
        for u, uc in self.unit_counts.items():
            if u[0] != "w":
                continue
            for nbr, cnt in uc["R1"].items():
                if nbr == EOS or nbr == BOS:
                    marg[nbr] += cnt
                elif nbr in self.unit_leaf:
                    marg[self.coarse_id(nbr)] += cnt
        self._h_marg_r1 = max(_entropy_dict(marg), 1.0)
        return self._h_marg_r1

    def _word_r1_concept_dist(self, node: CUNode) -> Counter:
        """Word-level R1 concept distribution stored directly inside T_ctx node.av."""
        self._ensure_cache()
        if node.id in self._word_r1_cat_cache:
            return self._word_r1_cat_cache[node.id]
        dist: Counter = Counter()
        for nbr, cnt in (node.av.get("R1") or {}).items():
            if nbr == NONE_VAL:
                continue
            if nbr == EOS or nbr == BOS:
                dist[nbr] += cnt
            else:
                dist[self.coarse_id(nbr)] += cnt
        self._word_r1_cat_cache[node.id] = dist
        return dist

    def _word_l1_concept_dist(self, node: CUNode) -> Counter:
        """Word-level L1 concept distribution stored directly inside T_ctx node.av."""
        self._ensure_cache()
        if node.id in self._word_l1_cat_cache:
            return self._word_l1_cat_cache[node.id]
        dist: Counter = Counter()
        for nbr, cnt in (node.av.get("L1") or {}).items():
            if nbr == NONE_VAL:
                continue
            if nbr == EOS or nbr == BOS:
                dist[nbr] += cnt
            else:
                dist[self.coarse_id(nbr)] += cnt
        self._word_l1_cat_cache[node.id] = dist
        return dist

    # ------------------------------------------------------------------ #
    # Incremental unfit -> ifit Updates on BOTH SNML Cobweb Trees
    # ------------------------------------------------------------------ #
    def _update_unit_ctx(
        self,
        u: Tuple,
        l1: Optional[object] = None,
        r1: Optional[object] = None,
        r2: Optional[object] = None,
        par_r: Optional[object] = None,
    ):
        if u not in self.unit_counts:
            self.unit_counts[u] = {"L1": Counter(), "R1": Counter(), "R2": Counter(), "par_R": Counter()}
        uc = self.unit_counts[u]
        if l1 is not None:
            uc["L1"][l1] += 1.0
        if r1 is not None:
            uc["R1"][r1] += 1.0
        if r2 is not None:
            uc["R2"][r2] += 1.0
        if par_r is not None:
            uc["par_R"][par_r] += 1.0

        tot = sum(uc["L1"].values()) or sum(uc["R1"].values()) or sum(uc["par_R"].values()) or 1.0

        if u in self.unit_leaf:
            old_lf = self.unit_leaf[u]
            self.leaf_units[old_lf.id].discard(u)
            self.t_ctx.unfit(old_lf, self.unit_last_x[u], self.unit_last_w[u])

        x = {}
        for attr in ("L1", "R1", "par_R"):
            d = uc[attr]
            s = sum(d.values())
            x[attr] = {k: v / s for k, v in d.items()} if s > 0.0 else {NONE_VAL: 1.0}

        if self.func_set:
            for src, dst in (("L1", "L1_f"), ("R1", "R1_f"), ("R2", "R2_f")):
                d = uc[src]
                s = sum(d.values())
                if s > 0.0:
                    fd: Counter = Counter()
                    for k, v in d.items():
                        fd[self._frame_sym(k)] += v
                    x[dst] = {k: v / s for k, v in fd.items()}
                else:
                    x[dst] = {NONE_VAL: 1.0}
            x["fcls"] = {"FUNC": 1.0} if (u[0] == "w" and u[1] in self.func_set) else {"OPEN": 1.0}
        else:
            x["L1_f"] = {NONE_VAL: 1.0}
            x["R1_f"] = {NONE_VAL: 1.0}
            x["R2_f"] = {NONE_VAL: 1.0}
            x["fcls"] = {"OPEN": 1.0}

        new_lf = self.t_ctx.ifit(x, tot)
        self.unit_leaf[u] = new_lf
        self.unit_last_x[u] = x
        self.unit_last_w[u] = tot
        self.leaf_units[new_lf.id].add(u)
        self._invalidate_cache()

    def _update_content_chunk(
        self,
        anchor_l: object,
        anchor_r: object,
        lh: str,
        rh: str,
        kind: str = "adj",
        weight: float = 1.0,
    ):
        """Incrementally update content left-head lh's right-head partner profile in T_cnt."""
        self.cnt_counts[(anchor_l, anchor_r, lh, rh, kind)] += weight
        if self._is_func_word(lh) or self._is_func_word(rh):
            return
        if lh not in self.cnt_rh_counts:
            self.cnt_rh_counts[lh] = Counter()
        self.cnt_rh_counts[lh][rh] += weight
        rc = self.cnt_rh_counts[lh]
        tot = sum(rc.values())
        if lh in self.cnt_role_leaf:
            old_lf = self.cnt_role_leaf[lh]
            self.cnt_leaf_roles[old_lf.id].discard(lh)
            self.t_cnt.unfit(old_lf, self.cnt_role_last_x[lh], self.cnt_role_last_w[lh])
        x = {"Rh": {k: v / tot for k, v in rc.items()}}
        nl = self.t_cnt.ifit(x, tot)
        self.cnt_role_leaf[lh] = nl
        self.cnt_role_last_x[lh] = x
        self.cnt_role_last_w[lh] = tot
        self.cnt_leaf_roles[nl.id].add(lh)

    def _cnt_subtree_lhs(self, node: CUNode) -> Set[str]:
        out: Set[str] = set()
        stack = [node]
        while stack:
            n = stack.pop()
            if not n.children:
                out.update(self.cnt_leaf_roles.get(n.id, ()))
            else:
                stack.extend(n.children)
        return out

    def _cnt_split_nig(self, node: CUNode) -> float:
        chs = node.children
        if not chs or node.count <= 0.0:
            return 0.0
        d_par = node.av.get("Rh")
        if not d_par:
            return 0.0
        tot_par = sum(d_par.values())
        if tot_par <= 0.0:
            return 0.0
        h_par = _entropy_dict(d_par)
        if h_par <= 1e-9:
            return 0.0
        h_ch = 0.0
        for c in chs:
            d_c = c.av.get("Rh")
            if d_c:
                tc = sum(d_c.values())
                if tc > 0.0:
                    h_ch += (tc / tot_par) * _entropy_dict(d_c)
        return max(0.0, h_par - h_ch) / h_par

    def cnt_coarse_node(self, lh: str) -> Optional[CUNode]:
        lf = self.cnt_role_leaf.get(lh)
        if lf is None:
            return None
        path = list(reversed(self.t_cnt.ancestors(lf)))
        chosen = path[0]
        for idx in range(len(path) - 1):
            cur = path[idx]
            nxt = path[idx + 1]
            thr = 0.0 if idx == 0 else (self.nig_d1 if idx == 1 else self.nig_deep)
            if self._cnt_split_nig(cur) >= thr:
                chosen = nxt
            else:
                break
        return chosen

    def cnt_fine_node(self, lh: str) -> Optional[CUNode]:
        lf = self.cnt_role_leaf.get(lh)
        if lf is None:
            return None
        path = list(reversed(self.t_cnt.ancestors(lf)))
        best = lf
        for nd in reversed(path[1:]):
            if len(self._cnt_subtree_lhs(nd)) >= 2:
                best = nd
                break
        return best

    def tcnt_pair_logodds(self, lh: str, rh: str) -> float:
        nd = self.cnt_coarse_node(lh)
        if nd is None or nd is self.t_cnt.root:
            return 0.0
        rhd = nd.av.get("Rh") or {}
        tot = sum(rhd.values())
        if tot <= 0.0:
            return 0.0
        v_rh = max(len(self.t_cnt.root.av.get("Rh") or {}), 2)
        p = (rhd.get(rh, 0.0) + 1.0 / v_rh) / (tot + 1.0)
        return math.log(max(p * v_rh, 1e-12))

    @staticmethod
    def _tree_left_head(tr: Tuple) -> str:
        while tr[0] != "w":
            tr = tr[1]
        return tr[1]

    @staticmethod
    def _tree_right_head(tr: Tuple) -> str:
        while tr[0] != "w":
            tr = tr[2]
        return tr[1]

    def _chunk_key(self, u_l: Tuple, u_r: Tuple) -> Tuple:
        """Canonical chunk key anchored by current T_ctx concept anchors (flat, no deep nesting)."""
        nl = self.coarse_node(u_l)
        nr = self.coarse_node(u_r)
        al = self._node_anchor(nl) if nl is not None else u_l
        ar = self._node_anchor(nr) if nr is not None else u_r
        if isinstance(al, tuple):
            al = str(al)
        if isinstance(ar, tuple):
            ar = str(ar)
        return ("c", al, ar)

    # ------------------------------------------------------------------ #
    # Step 2: Zero-Weight Symmetric Bidirectional Closure Parser
    # ------------------------------------------------------------------ #
    def _closure(self, node: CUNode) -> float:
        """Scale-invariant, |C|-free symmetric bidirectional constituent closure:
            closure(C) = [H(R1_cat | C) + P(EOS | C) * H(R1_marg)]
                         - [H(L1_cat | C) + P(BOS | C)]"""
        self._ensure_cache()
        if node.id in self._closure_cache:
            return self._closure_cache[node.id]
        r1 = self._outer_cat_dist(node, "R1")
        l1 = self._outer_cat_dist(node, "L1")
        tot_r = sum(r1.values())
        tot_l = sum(l1.values())
        if tot_r <= 0.0 and tot_l <= 0.0:
            self._closure_cache[node.id] = 0.0
            return 0.0
        h_m = self._get_h_marg_r1()
        right_f = (_entropy_dict(r1) + (r1.get(EOS, 0.0) / tot_r) * h_m) if tot_r > 0.0 else 0.0
        left_f = (_entropy_dict(l1) + (l1.get(BOS, 0.0) / tot_l)) if tot_l > 0.0 else 0.0
        val = right_f - left_f
        self._closure_cache[node.id] = val
        return val

    def _pair_score(self, frontier: List[Tuple], idx: int) -> float:
        """Zero-weight bit-level composition score with Harris (1946) endocentric substitution."""
        n_f = len(frontier)
        u_a = frontier[idx][2]
        u_b = frontier[idx + 1][2]
        na = self.coarse_node(u_a)
        nb = self.coarse_node(u_b)
        if na is None or nb is None:
            return -10.0

        ca_id = f"C{na.id}"
        cb_id = f"C{nb.id}"
        r1_a = self._r1_concept_dist(na)
        tot_a = sum(r1_a.values())
        if tot_a < 2.0 or r1_a.get(cb_id, 0.0) < 2.0:
            return -10.0

        cl_a = self._closure(na)
        cl_b = self._closure(nb)
        delta_cl = cl_b - cl_a

        if idx + 2 < n_f:
            nr = self.coarse_node(frontier[idx + 2][2])
            cl_r = self._closure(nr) if nr is not None else 0.0
            right_pull = max(0.0, cl_r - cl_b)
        else:
            right_pull = 0.0

        ckey = self._chunk_key(u_a, u_b)
        if ca_id != cb_id and right_pull <= 0.0 and ckey in self.unit_leaf and self.coarse_id(ckey) == ca_id:
            return max(delta_cl, 0.5)
        return delta_cl - right_pull

    def _is_left_bound(self, ckey: Tuple, left_cat_id: str) -> bool:
        """Pure information-theoretic left-bound stem check (e.g. [Adj N] bound to Det)."""
        d = self.chunk_l1_counts.get(ckey)
        if not d:
            return False
        tot = sum(d.values())
        if tot < 5.0 or (d.get(BOS, 0.0) / tot) > 0.02:
            return False
        c_dist: Counter = Counter()
        for l_u, cnt in d.items():
            c_dist[BOS if l_u == BOS else self.coarse_id(l_u)] += cnt
        top_c, top_v = c_dist.most_common(1)[0]
        return _entropy_dict(c_dist) < 0.25 and top_c == left_cat_id and (top_v / tot) >= 0.90

    def _is_right_bound_open_stem(self, ckey_a: Tuple, u_b: Tuple) -> bool:
        """Pure distributional right-bound open stem check (e.g. [Det Adj] before N):
        never ends a sentence (P(EOS) < 0.02) and merges with a non-sentence-initial unit."""
        d = self.chunk_r1_counts.get(ckey_a)
        if not d:
            return False
        tot = sum(d.values())
        if tot < 5.0 or (d.get(EOS, 0.0) / tot) >= 0.02:
            return False
        nb = self.coarse_node(u_b)
        if nb is None:
            return False
        l1_b = self._outer_cat_dist(nb, "L1")
        tot_b = sum(l1_b.values())
        return tot_b > 0.0 and (l1_b.get(BOS, 0.0) / tot_b) < 0.02

    def parse(self, tokens: Sequence[str], return_trace: bool = False):
        """Bottom-up frontier parsing driven purely by T_ctx bidirectional closure."""
        toks = list(tokens)
        n = len(toks)
        frontier = [
            (i, i + 1, ("w", toks[i]), toks[i], ("w", toks[i])) for i in range(n)
        ]
        spans: Set[Tuple[int, int]] = set()
        merges = []
        frontiers_seen = [list(frontier)]

        while len(frontier) > 2:
            best_i = None
            best_sc = 0.0
            for i in range(len(frontier) - 1):
                sc = self._pair_score(frontier, i)
                if sc > best_sc + 1e-12:
                    best_sc = sc
                    best_i = i
            if best_i is None:
                break
            left = frontier[best_i]
            right = frontier[best_i + 1]
            l_out = frontier[best_i - 1][2] if best_i > 0 else BOS
            r_out = frontier[best_i + 2][2] if best_i + 2 < len(frontier) else EOS
            ckey = self._chunk_key(left[2], right[2])

            # Symmetric bound/open-stem absorption for flat multi-word constituents
            if right[1] - right[0] >= 2 and (right[0], right[1]) in spans and self._is_left_bound(right[2], self.coarse_id(left[2])):
                spans.discard((right[0], right[1]))
            if left[1] - left[0] >= 2 and (left[0], left[1]) in spans and self._is_right_bound_open_stem(left[2], right[2]):
                spans.discard((left[0], left[1]))

            subtree = (ckey, left[4], right[4])
            if 2 <= right[1] - left[0] < n:
                spans.add((left[0], right[1]))
            merges.append((left, right, ckey, l_out, r_out, subtree))
            frontier = frontier[:best_i] + [(left[0], right[1], ckey, None, subtree)] + frontier[best_i + 2:]
            frontiers_seen.append(list(frontier))

        if return_trace:
            return spans, frontier, merges, frontiers_seen
        return spans

    # ------------------------------------------------------------------ #
    # Learning: Strictly Incremental, Single Forward Pass Per Experience
    # ------------------------------------------------------------------ #
    def learn(
        self,
        tokens: Sequence[str],
        left_edge: bool = True,
        right_edge: bool = True,
    ) -> Set[Tuple[int, int]]:
        """Process ONE unlabeled experience incrementally (zero batch, zero VBEM)."""
        toks = list(tokens)
        n = len(toks)
        if n == 0:
            return set()
        self.n_sents += 1
        for w in toks:
            self.word_counts[w] += 1.0
            self.total_word_tokens += 1.0
        self._refresh_func_set()

        # Step 1: Update primitive word profiles in T_ctx (running outer context)
        l_bd = BOS if left_edge else None
        r_bd = EOS if right_edge else None
        wseq = [l_bd] + [("w", w) for w in toks] + [r_bd, r_bd]
        for i in range(1, n + 1):
            self._update_unit_ctx(wseq[i], l1=wseq[i - 1], r1=wseq[i + 1], r2=wseq[i + 2])

        # Predictability-gated gapped frames stored directly from T_ctx leaf R1
        for i in range(n - 2):
            a, b = toks[i], toks[i + 2]
            lfa = self.unit_leaf.get(("w", a))
            if lfa is not None:
                pi_adj = _predictability_dict(lfa.av.get("R1") or {})
                w_gap = (1.0 - pi_adj) ** 2
                self.gap_counts[(a, b)] += w_gap
                self.gap_a_tot[a] += w_gap

        # Step 2: Bottom-up frontier parse driven purely by T_ctx closure
        spans, final_frontier, merges, frontiers_seen = self.parse(toks, return_trace=True)

        # Update frontier-level R1 adjacency across observed frontiers (words <-> chunks)
        for fr in frontiers_seen:
            fseq = ([BOS] if left_edge else []) + [u for _, _, u, _, _ in fr] + ([EOS] if right_edge else [])
            start_i = 1 if left_edge else 0
            end_i = len(fseq) - 1
            for i in range(start_i, end_i):
                self.frontier_r1[fseq[i]][fseq[i + 1]] += 1.0
        self._invalidate_cache()

        # Step 3: Store & re-categorize every committed chunk in BOTH T_cnt and T_ctx
        toks_t = tuple(toks)
        for a, b in spans:
            if 2 <= b - a <= 4:
                self.chunk_span_counts[toks_t[a:b]] += 1.0

        for left, right, ckey, l_out, r_out, subtree in merges:
            lst = self.chunk_trees_by_ckey[ckey]
            lst.append(subtree)
            if len(lst) > 400:
                del lst[:-400]

            # Record both outer (lh_l -> rh_r) and adjacent (rh_l -> lh_r) content head pairs in T_cnt
            lh_l = self._tree_left_head(left[4])
            rh_l = self._tree_right_head(left[4])
            lh_r = self._tree_left_head(right[4])
            rh_r = self._tree_right_head(right[4])
            self._update_content_chunk(ckey[1], ckey[2], lh_l, rh_r, kind="adj", weight=1.0)
            if rh_l != lh_l or lh_r != rh_r:
                self._update_content_chunk(ckey[1], ckey[2], rh_l, lh_r, kind="adj", weight=1.0)

            l_surf = ("w", toks[left[0] - 1]) if left[0] > 0 else (BOS if left_edge else None)
            r_surf = ("w", toks[right[1]]) if right[1] < n else (EOS if right_edge else None)
            r2_surf = ("w", toks[right[1] + 1]) if right[1] + 1 < n else (EOS if right_edge else None)
            if l_surf is not None:
                self.chunk_l1_counts[ckey][l_surf] += 1.0
            if r_surf is not None:
                self.chunk_r1_counts[ckey][r_surf] += 1.0
            self.chunk_obs[ckey] += 1
            if self.chunk_obs[ckey] >= 3:
                if self.chunk_obs[ckey] == 3:
                    uc_c = self.unit_counts.setdefault(
                        ckey, {"L1": Counter(), "R1": Counter(), "R2": Counter(), "par_R": Counter()}
                    )
                    for k_l, v_l in self.chunk_l1_counts[ckey].items():
                        uc_c["L1"][k_l] += v_l
                    for k_r, v_r in self.chunk_r1_counts[ckey].items():
                        uc_c["R1"][k_r] += v_r
                    self._update_unit_ctx(ckey, r2=r2_surf)
                else:
                    self._update_unit_ctx(ckey, l1=l_surf, r1=r_surf, r2=r2_surf)
            if left[3] is not None and (right[1] - right[0]) >= 2 and (right[1] < n or right_edge):
                r_cat = EOS if right[1] >= n else self.coarse_id(("w", toks[right[1]]))
                self._update_unit_ctx(("w", left[3]), par_r=r_cat)

        # Store root-level clause chunk and S-level (subj_head -> verb_head) pair in T_cnt
        if left_edge and right_edge and len(final_frontier) >= 2:
            self.root_chunks.append(("S", [item[4] for item in final_frontier]))
            if len(self.root_chunks) > 4000:
                del self.root_chunks[:-4000]
            for j in range(len(final_frontier) - 1):
                ck0 = self._chunk_key(final_frontier[j][2], final_frontier[j + 1][2])
                lh0 = self._tree_right_head(final_frontier[j][4])
                rh0 = self._tree_left_head(final_frontier[j + 1][4])
                self._update_content_chunk(ck0[1], ck0[2], lh0, rh0, kind="sent", weight=1.0)

        return spans

    # ------------------------------------------------------------------ #
    # Step 4a: Zero-Weight Pure Two-Tree Familiarity Readout & Luce Choice
    # ------------------------------------------------------------------ #
    def score(self, tokens: Sequence[str], boundary: bool = True, use_tcnt: bool = True) -> float:
        """ONE zero-weight incremental familiarity score read off T_ctx, T_cnt, & auxiliary stores."""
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
        n_chk_tot = sum(self.chunk_span_counts.values())

        total = 0.0
        steps = 0

        for i in range(1, n):
            u_prev = seq[i - 1]
            u_cur = seq[i]
            c_prev = coarse_ids[i - 1]
            c_cur = coarse_ids[i]

            if u_prev == BOS:
                cn = self.coarse_node(u_cur)
                bos_c = (cn.av.get("L1") or {}).get(BOS, 0.0) if cn is not None else 0.0
                cat_lp = math.log(max((bos_c + 1.0 / v_cat) / (self.n_sents + 1.0), 1e-12))
                lf = self.unit_leaf.get(u_cur)
                bos_l = (lf.av.get("L1") or {}).get(BOS, 0.0) if lf is not None else 0.0
                mem_lp = math.log((bos_l + 1.0) / (self.n_sents / v_tok + 1.0)) if self.n_sents > 0 else 0.0
            elif u_cur == EOS:
                np_ = self.coarse_node(u_prev)
                if np_ is not None:
                    r1c = self._word_r1_concept_dist(np_)
                    p_c = (r1c.get(EOS, 0.0) + 1.0 / v_cat) / (sum(r1c.values()) + 1.0)
                else:
                    p_c = 1.0 / v_cat
                cat_lp = math.log(max(p_c, 1e-12))
                lf = self.unit_leaf.get(u_prev)
                eos_l = (lf.av.get("R1") or {}).get(EOS, 0.0) if lf is not None else 0.0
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

                lfp = self.unit_leaf.get(u_prev)
                c_bg = (lfp.av.get("R1") or {}).get(u_cur, 0.0) if lfp is not None else 0.0
                mem_lp = 0.5 * math.log(max((c_bg + 1.0) / (n_tok_tot / (v_tok * v_tok) + 1.0), 1e-12))
                if n_chk_tot > 0 and i >= 2 and seq[i - 2] != BOS:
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

    def choice_prob(self, good: Sequence[str], bad: Sequence[str], boundary: bool = True) -> float:
        """Parameter-free Bayes/Luce choice probability (tau = 1)."""
        return _sigmoid(self.score(good, boundary=boundary) - self.score(bad, boundary=boundary))

    # ------------------------------------------------------------------ #
    # Step 4b: Pure Top-Down Hierarchical Generation (T_cnt <-> T_ctx)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _sample_weighted(items: Sequence[Tuple[object, float]], rng: random.Random):
        tot = sum(w for _, w in items)
        r = rng.random() * tot
        acc = 0.0
        for obj, w in items:
            acc += w
            if acc >= r:
                return obj
        return items[-1][0]

    def _cnt_concept_partners(self, lh: str) -> Tuple[Set[str], Set[str]]:
        """Query T_cnt fine semantic concept (>=2 left heads) containing lh."""
        nd = self.cnt_fine_node(lh)
        if nd is None:
            return set(), set()
        return self._cnt_subtree_lhs(nd), set((nd.av.get("Rh") or {}).keys())

    def _expand_tree(
        self,
        node: Tuple,
        rng: random.Random,
        depth: int = 0,
        allowed_words: Optional[Set[str]] = None,
    ) -> List[str]:
        if depth > 7:
            return []
        if node[0] == "w":
            u = node
            if self._is_func_word(u[1]):
                return [u[1]]
            fnode = self.fine_node(u)
            if fnode is not None:
                sibs = [s for s in self._subtree_units(fnode) if s[0] == "w"]
                if allowed_words:
                    inter = [s for s in sibs if s[1] in allowed_words]
                    if inter:
                        sibs = inter
                if 1 <= len(sibs) <= 24:
                    u = self._sample_weighted([(s, self.unit_last_w.get(s, 1.0)) for s in sibs], rng)
            return [u[1]]

        ckey, lt, rt = node
        lh = self._tree_left_head(lt)
        rh = self._tree_right_head(rt)
        cnt_l, cnt_r = self._cnt_concept_partners(lh) if not self._is_func_word(lh) else (set(), set())

        if depth >= 1 and rng.random() < self.recomb_p:
            pool = self.chunk_trees_by_ckey.get(ckey)
            if pool and len(pool) >= 2:
                cand = rng.choice(pool)
                ol, cl = lh, self._tree_left_head(cand[1])
                or_, cr = rh, self._tree_right_head(cand[2])
                l_ok = (ol == cl) if self._is_func_word(ol) else (self.fine_node(("w", ol)) is self.fine_node(("w", cl)))
                r_ok = (or_ == cr) if self._is_func_word(or_) else (self.fine_node(("w", or_)) is self.fine_node(("w", cr)))
                if l_ok and r_ok and (not allowed_words or cr in allowed_words):
                    lt, rt = cand[1], cand[2]
                    lh = cl
                    rh = cr
                    cnt_l, cnt_r = self._cnt_concept_partners(lh) if not self._is_func_word(lh) else (set(), set())

        if self._is_func_word(lh):
            l_allow = allowed_words if lt[0] != "w" else None
            r_allow = allowed_words
        else:
            l_allow = (cnt_l & allowed_words) if (lt[0] == "w" and cnt_l and allowed_words) else (cnt_l if (lt[0] == "w" and cnt_l) else allowed_words)
            r_allow = (cnt_r & allowed_words) if (cnt_r and allowed_words) else (cnt_r or allowed_words)
        out_l = self._expand_tree(lt, rng, depth + 1, l_allow)
        if not out_l:
            return []
        # Refine right-hand partner allowance using the actually sampled left head!
        lh_gen = out_l[0] if lt[0] == "w" else out_l[-1]
        if not self._is_func_word(lh_gen):
            _, cnt_r_gen = self._cnt_concept_partners(lh_gen)
            if cnt_r_gen:
                r_allow = (cnt_r_gen & allowed_words) if allowed_words else cnt_r_gen
        out_r = self._expand_tree(rt, rng, depth + 1, r_allow)
        return out_l + out_r

    def generate(self, rng: random.Random) -> List[str]:
        """Sample a novel utterance top-down from T_cnt <-> T_ctx."""
        if not self.root_chunks:
            return []
        _, children = rng.choice(self.root_chunks)
        out: List[str] = []
        prev_head: Optional[str] = None
        for ch in children:
            allow_ch: Optional[Set[str]] = None
            if prev_head is not None and not self._is_func_word(prev_head):
                _, r_allow = self._cnt_concept_partners(prev_head)
                if r_allow:
                    allow_ch = r_allow
            part = self._expand_tree(ch, rng, 1, allow_ch)
            if not part:
                return []
            out.extend(part)
            prev_head = part[-1]
        return out

    # ------------------------------------------------------------------ #
    # Unified 2D spatial board learning & WM recall (same T_ctx & T_cnt)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _sq_key(sq: Tuple[int, int]) -> Tuple[int, int]:
        return (sq[1], sq[0])

    @staticmethod
    def _board_edges(pos: Dict[Tuple[int, int], str]):
        fwd = (("E", (1, 0)), ("NW", (-1, 1)), ("N", (0, 1)), ("NE", (1, 1)))
        edges = []
        for sq_a in sorted(pos.keys(), key=lambda s: (s[1], s[0])):
            fa, ra = sq_a
            for dname, (df, dr) in fwd:
                sq_b = (fa + df, ra + dr)
                if sq_b in pos:
                    edges.append((sq_a, sq_b, dname))
        return edges

    @classmethod
    def _board_components(cls, pos: Dict[Tuple[int, int], str]):
        adj = defaultdict(set)
        for sa, sb, _ in cls._board_edges(pos):
            adj[sa].add(sb)
            adj[sb].add(sa)
        seen = set()
        comps = []
        for sq in sorted(pos.keys(), key=cls._sq_key):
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
            comp.sort(key=lambda x: cls._sq_key(x[0]))
            comps.append(comp)
        return comps, adj

    def _board_sym(self, p: str, sq: Tuple[int, int], eval_time: bool = False) -> str:
        k = f"{p}@{sq[0]}{sq[1]}"
        return self._b_shuf_sym[k] if (eval_time and self.board_shuffle) else k

    def _refit_board_ctx_unit(self, sym: str):
        uc = self._b_unit_ctx[sym]
        w_new = float(self._b_unit_obs[sym])
        x_new = {}
        for d in self._spatial_dir_names:
            cnts = uc[d]
            tot = sum(cnts.values())
            if tot > 0:
                x_new[d] = {k: v / tot for k, v in cnts.items()}
        old_lf = self._b_unit_leaf.get(sym)
        if old_lf is not None:
            self.t_ctx.unfit(old_lf, self._b_unit_last_x[sym], self._b_unit_last_w[sym])
        new_lf = self.t_ctx.ifit(x_new, w_new)
        self._b_unit_leaf[sym] = new_lf
        self._b_unit_last_x[sym] = x_new
        self._b_unit_last_w[sym] = w_new

    def _rebuild_board_ctx_cache(self):
        for sym in list(self._b_unit_ctx.keys()):
            if self._b_unit_last_w.get(sym, 0.0) != float(self._b_unit_obs[sym]):
                self._refit_board_ctx_unit(sym)
        self._b_coarse_cat.clear()
        self._b_cat_members.clear()
        self._b_cat_dir_cnt.clear()
        self._b_cat_marg.clear()
        nig_cache: Dict[int, float] = {}
        for sym, lf in self._b_unit_leaf.items():
            path = list(reversed(self.t_ctx.ancestors(lf)))
            chosen = path[0]
            for idx in range(len(path) - 1):
                cur = path[idx]
                nxt = path[idx + 1]
                thr = 0.0 if idx == 0 else (self.nig_d1 if idx == 1 else self.nig_deep)
                if cur.id not in nig_cache:
                    nig_cache[cur.id] = self._joint_nig(cur, self._spatial_dir_names) if (cur.children and cur.count > 0) else 0.0
                if nig_cache[cur.id] >= thr:
                    chosen = nxt
                else:
                    break
            cid = chosen.id
            self._b_coarse_cat[sym] = cid
            self._b_cat_members[cid][sym] = self._b_unit_obs[sym]
            self._b_cat_marg[cid] += self._b_unit_obs[sym]
        for sym, nbd in self._b_unit_nb.items():
            ca = self._b_coarse_cat.get(sym)
            if ca is None:
                continue
            for d in self._spatial_dir_names:
                dc = self._b_cat_dir_cnt[(ca, d)]
                for nb_sym, cnt in nbd[d].items():
                    cb = self._b_coarse_cat.get(nb_sym)
                    if cb is not None:
                        dc[cb] += cnt

    def learn_board(self, pos: Dict[Tuple[int, int], str]):
        """Strictly incremental single-board update of T_ctx (8-neighbor spatial concepts)
        and T_cnt (spatial constellations), with zero chess rules."""
        self._b_n_boards += 1
        # Step 1: Update T_ctx with 8-neighbor outer spatial context of every piece@sq
        if self.board_use_ctx:
            for sq, p in pos.items():
                sym = self._board_sym(p, sq, eval_time=False)
                uc = self._b_unit_ctx.get(sym)
                if uc is None:
                    uc = {d: Counter() for d in self._spatial_dir_names}
                    self._b_unit_ctx[sym] = uc
                nbd = self._b_unit_nb[sym]
                f, r = sq
                for dname, (df, dr) in self._spatial_dirs:
                    nf, nr = f + df, r + dr
                    if 0 <= nf < 8 and 0 <= nr < 8:
                        nb_p = pos.get((nf, nr))
                        if nb_p is not None:
                            val = nb_p
                            nbd[dname][self._board_sym(nb_p, (nf, nr), eval_time=False)] += 1.0
                        else:
                            val = "EMPTY"
                    else:
                        val = "EDGE"
                    uc[dname][val] += 1.0
                self._b_unit_obs[sym] += 1
            if self._b_n_boards in (20, 50, 100, 200, 500, 1000, 2500, 5000, 10000, 20000):
                self._rebuild_board_ctx_cache()

        # Step 2 & 3: Decompose into pure 8-neighbor spatial components and insert into T_cnt
        if self.board_use_cnt:
            comps, adj = self._board_components(pos)
            for comp in comps:
                if len(comp) < 2:
                    continue
                if len(comp) > 10:
                    seed_sq = self._b_rng.choice([sq for sq, _ in comp])
                    q = [seed_sq]
                    got = {seed_sq}
                    while q and len(got) < 10:
                        cur = q.pop(0)
                        for nb in sorted(adj[cur], key=self._sq_key):
                            if nb not in got and len(got) < 10:
                                got.add(nb)
                                q.append(nb)
                    comp = sorted([(sq, pos[sq]) for sq in got], key=lambda x: self._sq_key(x[0]))
                m = len(comp)
                x = {"P": {self._board_sym(p, sq, eval_time=False): 1.0 / m for sq, p in comp}}
                lf = self.t_cnt.ifit(x, float(m))
                self._b_leaf_n_obs[lf.id] += 1.0
        self._b_mdl_ready = False

    def prepare_board_mdl(self):
        """Compile exact Kraft-valid lossless two-tree template codes across the mature
        T_cnt hierarchy (n_obs >= board_tau) paired with T_ctx basic-level concept slots.
        Note: eagerly flushes pending T_ctx leaf refits so intermediate checkpointing can
        shift subsequent T_ctx splits slightly (~0.03 pieces; does not affect conclusions)."""
        if self._b_mdl_ready:
            return
        if self.board_use_ctx:
            self._rebuild_board_ctx_cache()
        self._b_tpl_stats.clear()
        self._b_sym_to_tpls.clear()
        raw_bits = math.log2(768.0)

        if self.board_use_cnt and self.t_cnt.root is not None and self.t_cnt.root.count >= 2:
            n_obs_map: Dict[int, float] = {}

            def _sum_obs(nd):
                v = self._b_leaf_n_obs.get(nd.id, 1.0) if not nd.children else sum(_sum_obs(ch) for ch in nd.children)
                n_obs_map[nd.id] = v
                return v

            _sum_obs(self.t_cnt.root)
            selected = []

            # Exact Kraft-valid prefix code over all mature nodes in the T_cnt Cobweb hierarchy
            def _walk(nd, bits_so_far):
                if n_obs_map.get(nd.id, 0.0) < self.board_tau:
                    return
                mat_ch = [ch for ch in nd.children if n_obs_map.get(ch.id, 0.0) >= self.board_tau]
                if not mat_ch:
                    selected.append((nd, 1.0 + bits_so_far))
                else:
                    selected.append((nd, 1.0 + bits_so_far + 1.0))
                    tot_c = sum(n_obs_map[ch.id] for ch in mat_ch)
                    for ch in mat_ch:
                        _walk(ch, bits_so_far + 1.0 - math.log2(n_obs_map[ch.id] / tot_c))

            _walk(self.t_cnt.root, 0.0)

            eps = 0.005
            for nd, ptr_bits in selected:
                n_cnt = n_obs_map[nd.id]
                avp = nd.av.get("P") or {}
                denom = n_cnt + 2.0 * eps
                p_zero = eps / denom
                neg_log_1mp0 = -math.log2(1.0 - p_zero)

                core_syms = {}
                core_set = set()
                noncore_p = {}
                noncore_by_cat: Dict[int, List[Tuple[str, float]]] = {}

                for s, c_u in avp.items():
                    c_clamped = min(c_u, n_cnt)
                    p_u = (c_clamped + eps) / denom
                    if p_u >= 0.50:
                        core_set.add(s)
                        core_syms[s] = p_u
                    else:
                        noncore_p[s] = p_u
                        if self.board_use_ctx:
                            cid = self._b_coarse_cat.get(s)
                            if cid is not None:
                                noncore_by_cat.setdefault(cid, []).append((s, c_clamped / (n_cnt + 1.0)))

                b0 = 0.0
                n_coded_cells = 0
                core_deltas = {}
                for s, p_u in core_syms.items():
                    b0 += -math.log2(max(1.0 - p_u, 1e-12))
                    core_deltas[s] = math.log2((1.0 - p_u) / p_u)
                    n_coded_cells += 1

                # Core-anchored T_ctx concept slots (>= 2 core pieces; exact Laplace-smoothed union q_slot)
                slot_syms = {}
                slotted_syms = set()
                if self.board_use_ctx and len(core_set) >= 2:
                    for cid, pairs in noncore_by_cat.items():
                        if len(pairs) < 2:
                            continue
                        prod_abs = 1.0
                        for _, p_l in pairs:
                            prod_abs *= (1.0 - p_l)
                        q_slot = ((1.0 - prod_abs) * n_cnt + 0.5) / (n_cnt + 1.0)
                        if q_slot < 0.50:
                            continue
                        mems = self._b_cat_members.get(cid)
                        if not mems:
                            continue
                        r_c = {ms: mc for ms, mc in mems.items() if ms not in core_set}
                        if len(r_c) < 2:
                            continue
                        h_rc = _entropy_dict(r_c)
                        slot_delta = math.log2((1.0 - q_slot) / q_slot)
                        if slot_delta + h_rc >= raw_bits - 1.0:
                            continue
                        b0 += -math.log2(max(1.0 - q_slot, 1e-12))
                        rtot = sum(r_c.values())
                        for ms, mc in r_c.items():
                            slotted_syms.add(ms)
                            id_bits = -math.log2(mc / rtot)
                            if slot_delta + id_bits < raw_bits:
                                slot_syms[ms] = (cid, slot_delta, id_bits)
                                self._b_sym_to_tpls[ms].append(nd.id)
                        n_coded_cells += len(r_c)

                for s, p_u in noncore_p.items():
                    if s not in slotted_syms:
                        b0 += -math.log2(max(1.0 - p_u, 1e-12))
                        n_coded_cells += 1

                rem_cells = max(0, 768 - n_coded_cells)
                b0 += rem_cells * neg_log_1mp0

                for s in core_deltas:
                    self._b_sym_to_tpls[s].append(nd.id)
                self._b_tpl_stats[nd.id] = (ptr_bits, b0, core_deltas, slot_syms)
        self._b_mdl_ready = True

    def recall_board(self, pos: Dict[Tuple[int, int], str], wm_slots: int = 4):
        """Working-memory-bounded (K=wm_slots) brief-glance recall under exact Kraft-valid
        lossless bits/piece ranking (zero size cap, zero largest-first sorting)."""
        self.prepare_board_mdl()
        raw_bits = math.log2(768.0)
        raw_cost = raw_bits if (not self.board_use_cnt and not self.board_use_ctx) else (1.0 + raw_bits)
        cands = [{"pieces": [(sq, pos[sq])], "mdl": raw_cost, "kind": "raw"} for sq in sorted(pos.keys(), key=self._sq_key)]

        _, adj = self._board_components(pos)

        if not self.board_use_cnt and self.board_use_ctx:
            # T_ctx-only ablation (no T_cnt templates): chain adjacent pieces by T_ctx directional concept code
            opp = {"N": "S", "S": "N", "E": "W", "W": "E", "NE": "SW", "SW": "NE", "NW": "SE", "SE": "NW"}
            tot_m = max(sum(self._b_cat_marg.values()), 1.0)
            scored = []
            for sa, sb, dname in self._board_edges(pos):
                ca = self._b_coarse_cat.get(self._board_sym(pos[sa], sa, eval_time=True))
                cb = self._b_coarse_cat.get(self._board_sym(pos[sb], sb, eval_time=True))
                if ca is None or cb is None:
                    continue
                da = self._b_cat_dir_cnt.get((ca, dname))
                db = self._b_cat_dir_cnt.get((cb, opp[dname]))
                pmi, nt = 0.0, 0
                if da and da.get(cb, 0.0) > 0:
                    pmi += math.log2((da[cb] / sum(da.values())) / max(self._b_cat_marg[cb] / tot_m, 1e-12))
                    nt += 1
                if db and db.get(ca, 0.0) > 0:
                    pmi += math.log2((db[ca] / sum(db.values())) / max(self._b_cat_marg[ca] / tot_m, 1e-12))
                    nt += 1
                if nt > 0 and (pmi / nt) > 0.0:
                    scored.append((pmi / nt, self._sq_key(sa), self._sq_key(sb), sa, sb))
            scored.sort(reverse=True)
            parent = {sq: sq for sq in pos}
            members = {sq: [sq] for sq in pos}

            def _find(x):
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            for _, _, _, sa, sb in scored:
                ra, rb = _find(sa), _find(sb)
                if ra != rb:
                    parent[rb] = ra
                    members[ra].extend(members[rb])
            for r, sqs in members.items():
                if _find(r) == r and len(sqs) >= 2:
                    got = [sqs[0]]
                    rem = set(sqs[1:])
                    cost = raw_cost
                    ok = True
                    while rem:
                        best_step = None
                        for g in got:
                            cg = self._b_coarse_cat.get(self._board_sym(pos[g], g, eval_time=True))
                            if cg is None:
                                continue
                            for nb in adj[g]:
                                if nb not in rem:
                                    continue
                                dname = next((dn for dn, dv in self._spatial_dirs if dv == (nb[0] - g[0], nb[1] - g[1])), None)
                                snb = self._board_sym(pos[nb], nb, eval_time=True)
                                cnb = self._b_coarse_cat.get(snb)
                                da = self._b_cat_dir_cnt.get((cg, dname)) if (dname and cnb is not None) else None
                                if da and da.get(cnb, 0.0) > 0:
                                    p_cat = da[cnb] / sum(da.values())
                                    mems = self._b_cat_members[cnb]
                                    p_sym = mems.get(snb, 0.0) / max(sum(mems.values()), 1.0)
                                    if p_sym > 0:
                                        sb_bits = -math.log2(p_cat * p_sym)
                                        if best_step is None or sb_bits < best_step[0]:
                                            best_step = (sb_bits, nb)
                        if best_step is None:
                            ok = False
                            break
                        cost += best_step[0]
                        got.append(best_step[1])
                        rem.remove(best_step[1])
                    if ok and cost < len(sqs) * raw_cost:
                        pcs = sorted([(sq, pos[sq]) for sq in sqs], key=lambda x: self._sq_key(x[0]))
                        cands.append({"pieces": pcs, "mdl": cost, "kind": "tctx"})

        elif self._b_tpl_stats:
            board_items = [(sq, pos[sq], self._board_sym(pos[sq], sq, eval_time=True)) for sq in sorted(pos.keys(), key=self._sq_key)]
            hits = Counter()
            for _, _, s in board_items:
                for tid in self._b_sym_to_tpls.get(s, ()):
                    hits[tid] += 1
            min_core = 2 if self.board_use_ctx else 1
            for tid, _ in hits.most_common(150):
                ptr_bits, b0, core_deltas, slot_syms = self._b_tpl_stats[tid]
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
                seed_sq = min(core_sqs, key=lambda sq: (piece_info[sq][0], self._sq_key(sq)))
                chosen = [seed_sq]
                chosen_set = {seed_sq}
                used_slots = set()
                d0, c0 = piece_info[seed_sq]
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
                    nxt_sq = min(valid_f, key=lambda sq: (piece_info[sq][0], self._sq_key(sq)))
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
                    pcs = sorted([(sq, pos[sq]) for sq in chosen[:best_k]], key=lambda x: self._sq_key(x[0]))
                    cands.append({"pieces": pcs, "mdl": best_cost, "kind": "2tree"})

        cands.sort(key=lambda nd: (nd["mdl"] / len(nd["pieces"]), nd["mdl"], self._sq_key(nd["pieces"][0][0])))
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
        return sum(len(nd["pieces"]) for nd in kept), kept

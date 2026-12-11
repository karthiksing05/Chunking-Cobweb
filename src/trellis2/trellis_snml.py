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
    ):
        self.seed = seed
        self.nig_d1 = nig_d1
        self.nig_deep = nig_deep
        self.recomb_p = recomb_p
        self.func_share = func_share
        self.func_mult = func_mult

        # ------------------------------------------------------------------
        # The TWO SNML-1 Cobweb trees (parameter-free, count-sensitive)
        # ------------------------------------------------------------------
        self.t_ctx = CUCobwebTree(
            ["L1", "R1", "L1_f", "R1_f", "R2_f", "fcls", "par_R"],
            seed=seed,
            objective="snml",
            insert_only=insert_only,
        )
        self.t_cnt = CUCobwebTree(
            ["Rh"], seed=seed + 1, objective="snml", insert_only=insert_only
        )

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

"""TRELLIS v2 (Pure Two-Tree SNML Cobweb): Strictly incremental, unsupervised
learning of concepts and chunks across two linked SNML-1 Cobweb trees.

Core unified principle:
  Primitives (words) and composite chunks are the EXACT same kind of entity.
  - Context SNML Cobweb tree (T_ctx): Every unit type u (word OR recurring chunk)
    maintains its accumulated outer-context counts (L1, R1, and par_R when u heads
    a phrase) as ONE incrementally updated leaf (unfit -> ifit, with SNML-1
    Cobweb's native add / create / merge / split operators).
  - Content SNML Cobweb tree (T_cnt): Stores committed composite chunks by their
    constituents' T_ctx concept anchors, lexical head pairs (Lh, Rh), exact
    committed chunk yields, and predictability-gated gapped frames.

Zero parser weights, zero external n-gram dicts, zero fitted surface weights,
zero warmup cutoff, zero VBEM, zero batch re-estimation, zero gold parses.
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
    """Pure two-tree SNML Cobweb TRELLIS v2 learner.

    Two linked SNML-1 Cobweb trees (parameter-free SNML-1 objective) embedded in
    a strictly incremental per-experience loop:
      - Zero-weight bit-level distributional closure parser:
          closure(C) = H(R1 | C) + P(EOS | C) * log2(|C|)
          score(a, b) = (closure(C_b) - closure(C_a))
                        - max(0, closure(C_r) - closure(C_b))
                        + I[C(a, b) == C_a and right_pull <= 0]
      - Zero-weight two-tree familiarity readout (no external n-gram dicts, no
        fitted surface weight): unweighted average of T_ctx bidirectional concept
        predictability and T_ctx-leaf / T_cnt-chunk Laplace-1 log-odds, plus
        parameter-free Cobweb unpredictability-gated gapped frames.
      - Parameter-free Bayes/Luce choice (tau = 1) for 2AFC comparisons.
      - Top-down T_cnt <-> T_ctx production with fair-coin (0.50) chunk recombination.

    Only the two-step scale-invariant NIG basic-level cut (nig_d1, nig_deep) is
    retained as a configurable threshold (swept in sensitivity analysis).
    """

    def __init__(
        self,
        seed: int = 0,
        insert_only: bool = False,
        nig_d1: float = 0.08,
        nig_deep: float = 0.22,
        recomb_p: float = 0.50,
        func_share: float = 0.012,
    ):
        self.seed = seed
        self.nig_d1 = nig_d1
        self.nig_deep = nig_deep
        self.recomb_p = recomb_p
        self.func_share = func_share

        # ------------------------------------------------------------------
        # The TWO SNML-1 Cobweb trees (parameter-free, count-sensitive)
        # ------------------------------------------------------------------
        # 1) Context Cobweb tree: stores EVERY unit type (words AND recurring chunks)
        #    by its accumulated outer context across appearances (L1, R1, par_R).
        self.t_ctx = CUCobwebTree(
            ["L1", "R1", "par_R"], seed=seed, objective="snml", insert_only=insert_only
        )
        # 2) Content Cobweb tree: symmetric to T_ctx — stores ONE incrementally updated
        #    leaf per content left-head accumulating its running right-head partner
        #    distribution (Rh), so SNML-1 T_cnt induces semantic selectional families
        #    (food-selectors, place-selectors, animate-selectors) at the exact same NIG
        #    cut (comprehension) and >=2-head fine level (production) as T_ctx.
        self.t_cnt = CUCobwebTree(
            ["Rh"], seed=seed + 1, objective="snml", insert_only=insert_only
        )

        # Per-unit-type bookkeeping for incremental unfit -> ifit in T_ctx
        # Unit key: ("w", word) for primitives; ("c", anchor_L, anchor_R) for chunks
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
        self.cnt_counts: Counter = Counter()  # (anchor_L, anchor_R, lh, rh, kind) -> count (for raw-pair control)

        # Committed chunk yields (spans 2..4) and predictability-gated gapped frames stored in T_cnt
        self.chunk_span_counts: Counter = Counter()
        self.gap_counts: Counter = Counter()
        self.gap_a_tot: Counter = Counter()

        # Root clause chunks & internal sub-chunk trees indexed by ckey (for T_cnt <-> T_ctx generation)
        self.root_chunks: List[Tuple] = []
        self.chunk_trees_by_ckey: Dict[Tuple, List[Tuple]] = defaultdict(list)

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
        self._word_r1_cat_cache: Dict[int, Counter] = {}
        self._word_l1_cat_cache: Dict[int, Counter] = {}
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
            self._word_r1_cat_cache.clear()
            self._word_l1_cat_cache.clear()
            self._nig_cache.clear()
            self._cache_tick = self._gen_tick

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
        """Stable canonical identity for a T_ctx concept node: its highest-count
        member unit (deterministic tie-break by key). Survives Cobweb merge/split!"""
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

    def _node_split_nig(self, node: CUNode) -> float:
        """Scale-invariant Normalized Information Gain (Theil's U in [0, 1]) of
        splitting node into its children over outer-context attributes L1 and R1."""
        self._ensure_cache()
        if node.id in self._nig_cache:
            return self._nig_cache[node.id]
        chs = node.children
        if not chs or node.count <= 0.0:
            self._nig_cache[node.id] = 0.0
            return 0.0
        ig = 0.0
        h_tot = 0.0
        for attr in ("L1", "R1"):
            d_par = node.av.get(attr)
            if not d_par:
                continue
            tot_par = sum(d_par.values())
            if tot_par <= 0.0:
                continue
            h_par = _entropy_dict(d_par)
            h_tot += h_par
            h_ch = 0.0
            for c in chs:
                d_c = c.av.get(attr)
                if d_c:
                    tc = sum(d_c.values())
                    if tc > 0.0:
                        h_ch += (tc / tot_par) * _entropy_dict(d_c)
            ig += max(0.0, h_par - h_ch)
        val = ig / h_tot if h_tot > 1e-9 else 0.0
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
        path = list(reversed(self.t_ctx.ancestors(lf)))  # [root, d1, d2, ..., leaf]
        chosen = path[0]
        for idx in range(len(path) - 1):
            cur = path[idx]
            nxt = path[idx + 1]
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
        return max(len({self.coarse_id(u) for u in self.unit_leaf if u[0] == "w"}), 2)

    def _r1_concept_dist(self, node: CUNode) -> Counter:
        """Live concept-level outgoing distribution R1 across word + chunk frontiers."""
        self._ensure_cache()
        if node.id in self._r1_cat_cache:
            return self._r1_cat_cache[node.id]
        dist = Counter()
        for u in self._subtree_units(node):
            for nbr, cnt in self.frontier_r1.get(u, {}).items():
                if nbr == EOS or nbr == BOS:
                    dist[nbr] += cnt
                else:
                    dist[self.coarse_id(nbr)] += cnt
        self._r1_cat_cache[node.id] = dist
        return dist

    def _word_r1_concept_dist(self, node: CUNode) -> Counter:
        """Word-level outgoing distribution directly from T_ctx node.av['R1']
        projected onto current T_ctx concepts."""
        self._ensure_cache()
        if node.id in self._word_r1_cat_cache:
            return self._word_r1_cat_cache[node.id]
        raw = node.av.get("R1") or {}
        dist = Counter()
        for nbr, cnt in raw.items():
            if nbr == EOS or nbr == BOS:
                dist[nbr] += cnt
            elif isinstance(nbr, tuple) and nbr[0] == "w":
                dist[self.coarse_id(nbr)] += cnt
        self._word_r1_cat_cache[node.id] = dist
        return dist

    def _word_l1_concept_dist(self, node: CUNode) -> Counter:
        """Word-level incoming distribution directly from T_ctx node.av['L1']
        projected onto current T_ctx concepts."""
        self._ensure_cache()
        if node.id in self._word_l1_cat_cache:
            return self._word_l1_cat_cache[node.id]
        raw = node.av.get("L1") or {}
        dist = Counter()
        for nbr, cnt in raw.items():
            if nbr == EOS or nbr == BOS:
                dist[nbr] += cnt
            elif isinstance(nbr, tuple) and nbr[0] == "w":
                dist[self.coarse_id(nbr)] += cnt
        self._word_l1_cat_cache[node.id] = dist
        return dist

    # ------------------------------------------------------------------ #
    # Incremental T_ctx & T_cnt updates (uniform for primitives & chunks!)
    # ------------------------------------------------------------------ #
    def _update_unit_ctx(self, u: Tuple, l1: object = None, r1: object = None, par_r: object = None):
        """Incrementally update unit u's running outer-context profile in T_ctx."""
        if u not in self.unit_counts:
            self.unit_counts[u] = {"L1": Counter(), "R1": Counter(), "par_R": Counter()}
        if u in self.unit_leaf:
            old_lf = self.unit_leaf[u]
            self.leaf_units[old_lf.id].discard(u)
            self.t_ctx.unfit(old_lf, self.unit_last_x[u], self.unit_last_w[u])

        uc = self.unit_counts[u]
        if l1 is not None:
            uc["L1"][l1] += 1.0
        if r1 is not None:
            uc["R1"][r1] += 1.0
        if par_r is not None:
            uc["par_R"][par_r] += 1.0

        tot = sum(uc["L1"].values()) or sum(uc["R1"].values()) or sum(uc["par_R"].values()) or 1.0
        x = {}
        for attr in ("L1", "R1", "par_R"):
            d = uc[attr]
            s = sum(d.values())
            x[attr] = {k: v / s for k, v in d.items()} if s > 0.0 else {NONE_VAL: 1.0}

        new_lf = self.t_ctx.ifit(x, tot)
        self.unit_leaf[u] = new_lf
        self.unit_last_x[u] = x
        self.unit_last_w[u] = tot
        self.leaf_units[new_lf.id].add(u)
        self._invalidate_cache()

    def _is_func_word(self, w: str) -> bool:
        """Closed-class high-frequency leaf (single unit in T_ctx leaf with root share >= func_share)."""
        lf = self.unit_leaf.get(("w", w))
        if lf is None:
            return False
        root_cnt = max(self.t_ctx.root.count, 1.0)
        return len(self.leaf_units.get(lf.id, ())) == 1 and (lf.count / root_cnt) >= self.func_share

    def _update_content_chunk(self, anc_l: object, anc_r: object, lh: str, rh: str,
                              kind: str = "adj", weight: float = 1.0):
        """Incrementally update content-head partner profile in T_cnt (symmetric to T_ctx)."""
        self.cnt_counts[(anc_l, anc_r, lh, rh, kind)] += weight
        if kind != "adj" or self._is_func_word(lh) or self._is_func_word(rh):
            return
        if lh not in self.cnt_rh_counts:
            self.cnt_rh_counts[lh] = Counter()
        if lh in self.cnt_role_leaf:
            old_lf = self.cnt_role_leaf[lh]
            self.cnt_leaf_roles[old_lf.id].discard(lh)
            self.t_cnt.unfit(old_lf, self.cnt_role_last_x[lh], self.cnt_role_last_w[lh])
        rc = self.cnt_rh_counts[lh]
        rc[rh] += weight
        tot = sum(rc.values())
        x = {"Rh": {k: v / tot for k, v in rc.items()}}
        new_lf = self.t_cnt.ifit(x, tot)
        self.cnt_role_leaf[lh] = new_lf
        self.cnt_role_last_x[lh] = x
        self.cnt_role_last_w[lh] = tot
        self.cnt_leaf_roles[new_lf.id].add(lh)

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
        """Scale-invariant NIG (Theil's U) of splitting node over Rh (exact mirror of T_ctx)."""
        if not node.children:
            return 0.0
        d_par = node.av.get("Rh") or {}
        tot = sum(d_par.values())
        if tot <= 0.0:
            return 0.0
        h_par = _entropy_dict(d_par)
        if h_par <= 1e-12:
            return 0.0
        h_cond = 0.0
        for ch in node.children:
            dc = ch.av.get("Rh") or {}
            tc = sum(dc.values())
            if tc > 0.0:
                h_cond += (tc / tot) * _entropy_dict(dc)
        return max(0.0, h_par - h_cond) / h_par

    def cnt_coarse_node(self, lh: str) -> Optional[CUNode]:
        """Basic-level partner concept in T_cnt using the EXACT same NIG cut rule as T_ctx.coarse_node:
        always descend from root (depth 0 thr 0.0), nig_d1 at depth 1, nig_deep deeper."""
        lf = self.cnt_role_leaf.get(lh)
        if lf is None:
            return None
        path = list(reversed(self.t_cnt.ancestors(lf)))  # [root, d1, d2, ..., leaf]
        chosen = path[0]
        for idx in range(len(path) - 1):
            cur, nxt = path[idx], path[idx + 1]
            thr = 0.0 if idx == 0 else (self.nig_d1 if idx == 1 else self.nig_deep)
            if self._cnt_split_nig(cur) >= thr:
                chosen = nxt
            else:
                break
        return chosen

    def cnt_fine_node(self, lh: str) -> Optional[CUNode]:
        """Fine semantic concept in T_cnt: deepest ancestor holding >= 2 left heads (mirror of T_ctx.fine_node)."""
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
        """Zero-weight Laplace-1 log-odds of right head rh given T_cnt coarse concept of lh."""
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
        """Canonical chunk key anchored by current T_ctx concept anchors."""
        nl = self.coarse_node(u_l)
        nr = self.coarse_node(u_r)
        al = self._node_anchor(nl) if nl is not None else u_l
        ar = self._node_anchor(nr) if nr is not None else u_r
        if isinstance(al, tuple) and len(al) == 3 and al[0] == "c":
            al = ("C", al[1], al[2])
        if isinstance(ar, tuple) and len(ar) == 3 and ar[0] == "c":
            ar = ("C", ar[1], ar[2])
        return ("c", al, ar)

    # ------------------------------------------------------------------ #
    # Step 2: Zero-Weight Pure Information-Theoretic Closure Parser
    # ------------------------------------------------------------------ #
    def _closure(self, node: CUNode) -> float:
        """Pure bit-level constituent closure read directly from T_ctx:
          closure(C) = H(R1 | C) + P(EOS | C) * log2(|C|)
        EOS adds exact residual boundary freedom log2(|C|) bits (zero free weight)."""
        r1 = self._r1_concept_dist(node)
        tot = sum(r1.values())
        if tot <= 0.0:
            return 0.0
        p_eos = r1.get(EOS, 0.0) / tot
        return _entropy_dict(r1) + p_eos * math.log2(self._n_word_cats())

    def _pair_score(self, frontier: List[Tuple], idx: int) -> float:
        """Zero-weight bit-level composition score:
          score(a, b) = (closure(C_b) - closure(C_a))
                        - max(0, closure(C_r) - closure(C_b))
                        + I[C(a, b) == C_a and right_pull <= 0]"""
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
        endo = (
            1.0
            if (ca_id != cb_id and right_pull <= 0.0 and ckey in self.unit_leaf and self.coarse_id(ckey) == ca_id)
            else 0.0
        )
        return delta_cl - right_pull + endo

    def parse(self, tokens: Sequence[str], return_trace: bool = False):
        """Compression-gated bottom-up frontier parsing driven purely by T_ctx."""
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
            best_sc = -1e9
            for i in range(len(frontier) - 1):
                sc = self._pair_score(frontier, i)
                if sc > best_sc:
                    best_sc = sc
                    best_i = i
            if best_i is None or best_sc < 0.0:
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

    # ------------------------------------------------------------------ #
    # Learning: Strictly Incremental, Single Forward Pass Per Experience
    # ------------------------------------------------------------------ #
    def learn(
        self,
        tokens: Sequence[str],
        left_edge: bool = True,
        right_edge: bool = True,
    ) -> Set[Tuple[int, int]]:
        """Process ONE unlabeled experience incrementally (zero batch, zero VBEM).
        left_edge/right_edge mark true utterance/stream boundaries (True by default);
        when False (internal buffer cuts in continuous streams), no artificial BOS/EOS
        is injected at the cut."""
        toks = list(tokens)
        n = len(toks)
        self.n_sents += 1

        # Step 1: Update primitive word profiles in T_ctx (running outer context)
        l_bd = BOS if left_edge else None
        r_bd = EOS if right_edge else None
        wseq = [l_bd] + [("w", w) for w in toks] + [r_bd]
        for i in range(1, n + 1):
            self._update_unit_ctx(wseq[i], l1=wseq[i - 1], r1=wseq[i + 1])

        # Predictability-gated gapped frames stored directly from T_ctx leaf R1
        # Weight = (1 - pi_adj)^2 (pure Cobweb unpredictability, zero free beta!)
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
            self.chunk_trees_by_ckey[ckey].append(subtree)
            lh = self._tree_left_head(left[4])
            rh = self._tree_right_head(right[4])
            self._update_content_chunk(ckey[1], ckey[2], lh, rh, kind="adj", weight=1.0)
            l_surf = ("w", toks[left[0] - 1]) if left[0] > 0 else (BOS if left_edge else None)
            r_surf = ("w", toks[right[1]]) if right[1] < n else (EOS if right_edge else None)
            if len(self.chunk_trees_by_ckey[ckey]) >= 3:
                self._update_unit_ctx(ckey, l1=l_surf, r1=r_surf)
            if left[3] is not None and (right[1] - right[0]) >= 2 and (right[1] < n or right_edge):
                r_cat = EOS if right[1] >= n else self.coarse_id(("w", toks[right[1]]))
                self._update_unit_ctx(("w", left[3]), par_r=r_cat)

        # Store root-level clause chunk in T_cnt (only for true bounded utterances)
        if left_edge and right_edge and len(final_frontier) >= 2:
            self.root_chunks.append(("S", [item[4] for item in final_frontier]))
            if len(final_frontier) == 2:
                ck0 = self._chunk_key(final_frontier[0][2], final_frontier[1][2])
                lh0 = self._tree_right_head(final_frontier[0][4])
                rh0 = self._tree_left_head(final_frontier[1][4])
                self._update_content_chunk(ck0[1], ck0[2], lh0, rh0, kind="sent", weight=1.0)

        return spans

    # ------------------------------------------------------------------ #
    # Step 4a: Zero-Weight Pure Two-Tree Familiarity Readout & Luce Choice
    # ------------------------------------------------------------------ #
    def score(self, tokens: Sequence[str], boundary: bool = True, use_tcnt: bool = True) -> float:
        """ONE zero-weight incremental familiarity score read off T_ctx, T_cnt, & auxiliary stores:
          - 0.5 * T_ctx coarse bidirectional concept log-prob (Laplace-1)
          - 0.5 * T_ctx leaf + committed-span Laplace-1 log-odds vs. uniform
          - + Cobweb unpredictability-gated gapped-frame term when pi_gap > pi_adj
          - + whole-chunk span evidence on short candidate spans (boundary=False)
          - + 0.5 * mean T_cnt basic-level concept partner log-odds on parsed content chunks."""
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
        """Parameter-free Bayes/Luce choice probability (tau = 1):
          P(good > bad) = sigma(score(good) - score(bad))."""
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

    def _cnt_concept_partners(self, ckey: Tuple, lh: str, rh: str, kind: str = "adj") -> Tuple[Set[str], Set[str]]:
        """Query T_cnt fine semantic concept (>=2 left heads) containing lh."""
        if kind != "adj":
            return set(), set()
        nd = self.cnt_fine_node(lh)
        if nd is None:
            return set(), set()
        return self._cnt_subtree_lhs(nd), set((nd.av.get("Rh") or {}).keys())

    def _expand_tree(self, node: Tuple, rng: random.Random, depth: int = 0,
                     allowed_words: Optional[Set[str]] = None) -> List[str]:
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
        cnt_l, cnt_r = self._cnt_concept_partners(ckey, lh, rh, kind="adj")
        if depth >= 1 and rng.random() < self.recomb_p:
            pool = self.chunk_trees_by_ckey.get(ckey)
            if pool and len(pool) >= 2:
                cand = rng.choice(pool)
                hw_orig = ("w", rh)
                hw_cand = ("w", self._tree_right_head(cand))
                if self.fine_node(hw_orig) is self.fine_node(hw_cand):
                    if not allowed_words or hw_cand[1] in allowed_words:
                        lt, rt = cand[1], cand[2]
                        lh = self._tree_left_head(lt)
                        rh = self._tree_right_head(rt)
                        cnt_l, cnt_r = self._cnt_concept_partners(ckey, lh, rh, kind="adj")

        if self._is_func_word(lh):
            l_allow = allowed_words if lt[0] != "w" else None
            r_allow = allowed_words
        else:
            l_allow = cnt_l if (lt[0] == "w" and cnt_l) else allowed_words
            r_allow = (cnt_r & allowed_words) if (cnt_r and allowed_words) else (cnt_r or allowed_words)
        return self._expand_tree(lt, rng, depth + 1, l_allow) + self._expand_tree(rt, rng, depth + 1, r_allow)

    def generate(self, rng: random.Random) -> List[str]:
        """Sample a novel utterance top-down from T_cnt <-> T_ctx."""
        if not self.root_chunks:
            return []
        _, children = rng.choice(self.root_chunks)
        out: List[str] = []
        for ch in children:
            out.extend(self._expand_tree(ch, rng, 1, None))
        return out

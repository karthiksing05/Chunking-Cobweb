"""Evidence-weighted concept read (docs/PSYCH_FIX_EVIDENCE.md section 2), opt-in; trellis3.py / trellis3_r225.py are untouched.

BackoffRead replaces the parser's `_gain` (the concept read inside the factor) by the posterior predictive with hierarchical
Dirichlet back-off, the read `_gap_fills` already uses for generation (beta = 1; root = Laplace with self.alpha = 1):
  A    = deepest concept on x's sorting path (excluding the root) holding >= support instances, else the root (g = 0).
  P_0  = (n_root(a=u) + alpha) / (n_root + alpha S_a),  S_a = |values of a at the root| + 1.
  P_k  = (n_{C_k}(a=u) + beta P_{k-1}) / (n_{C_k} + beta)   along the path C_1..C_A (every concept on the path).
  g    = sum_a sum_u w_u [ln P_A(u) - ln P_0(u)] / ln 2     (a bag is read as the expected log over its members; no max, no share term, no floor).
Concepts off (concepts_off_parse): the instance's leaf (deepest concept on the path) backs off straight to P_0
  (P_leaf = (n_leaf(u) + beta P_0(u)) / (n_leaf + beta)), skipping every concept between; g = 0 if the leaf is the root.
_climb (v1's recognition, the secondary readout) is unchanged.
"""
from __future__ import annotations

import math

from .trellis3 import LN2
from .trellis3_r225 import Trellis3R225

BETA = 1.0


class BackoffRead:
    """Mixin: put it BEFORE the learner class in the bases, so its _gain wins."""

    def _gain(self, tree, x: dict) -> float:
        root = tree.root
        if root.count <= 0 or not x:
            return 0.0
        path = tree.categorize(x)
        if getattr(self, "concepts_off_parse", False):
            leaf = path[-1]
            if leaf is root or leaf.count <= 0:
                return 0.0
            chain = [leaf]
        else:
            idx = 0
            for k in range(1, len(path)):
                if path[k].count >= self.support:
                    idx = k
            if idx == 0:
                return 0.0
            chain = path[1:idx + 1]
        al = self.alpha
        total = 0.0
        for a, v in x.items():
            rd = root.av.get(a, {})
            size = len(rd) + 1
            members = v.items() if isinstance(v, dict) else ((v, 1.0),)
            for u, w in members:
                p0 = (rd.get(u, 0.0) + al) / (root.count + al * size)
                p = p0
                for n in chain:
                    p = (n.av.get(a, {}).get(u, 0.0) + BETA * p) / (n.count + BETA)
                total += w * (math.log(p) - math.log(p0))
        return total / LN2


class Trellis3Backoff(BackoffRead, Trellis3R225):
    """Trellis3R225 with the back-off read (read="backoff")."""


def with_backoff(cls):
    """The same learner class with the back-off read (e.g. psych_segment.Trellis3Seg)."""
    return type(cls.__name__ + "Backoff", (BackoffRead, cls), {})

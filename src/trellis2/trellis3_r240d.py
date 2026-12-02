"""Round 240 R13 (registration: experiments/v3/results/story_gen/r240_concept_chunks.md "R13 registration"): a concept's
prediction backs off to its parent's (opt-in subclass; trellis3.py and every earlier subclass are unchanged).

Trellis3._gain scores a description x at a concept C by P(v | C) = (n_C(v) + 1) / (n_C + V), V = the number of values the
attribute has taken anywhere in memory (Laplace, alpha = 1). For an attribute whose values are concept ids (a part's name L / R,
a part's content LC / RC, the own content cc), V is the number of concepts memory has named there (thousands), so every concept
below the root predicts these facets WORSE than the root and the parser's content gain is 0 for every composite (R13 diagnosis):
the more concepts memory forms, the less any of them can say.

Trellis3R240D(backoff_beta=b, backoff_on=...) scores the same sorting path with hierarchical back-off:
    P_root(v) = the root's Laplace estimate (unchanged),
    P_C(v)    = (n_C(v) + b * P_parent(C)(v)) / (n_C + b)      for each concept C below the root on x's path,
so a concept with little mass predicts like its parent and departs from it only as far as its own records do. The gain is, as
before, the best over the path of log2 [share(C) P(x | C) / P(x | root)], clamped at 0; a bag is scored by the expected log
probability of its members. backoff_on: "all" (every attribute) or "concepts" (only attributes whose value is not a raw window
token: L, R, LC, RC, cc, pv; window slots l_k / r_k keep the Laplace estimate). Sorting, storage, descriptions and every other
read are unchanged; only the parser's factor (and so the posterior that storage weights by) changes.
"""
from __future__ import annotations

import math

from .trellis3 import LN2
from .trellis3_r233 import Trellis3R233


def _is_window(a: str) -> bool:
    return a[0] in "lr" and a[1:].isdigit()


class Trellis3R240D(Trellis3R233):
    def __init__(self, *args, backoff_beta: float = 1.0, backoff_on: str = "all", **kw):
        super().__init__(*args, **kw)
        self.backoff_beta, self.backoff_on = float(backoff_beta), backoff_on

    def _gain(self, tree, x: dict) -> float:
        if self.parse_min_bits not in (None, 0) or self.gain_alpha is not None:
            raise ValueError("Trellis3R240D: back-off gain is defined for parse_min_bits 0 and gain_alpha None")
        root = tree.root
        if root.count <= 0:
            return 0.0
        b = self.backoff_beta
        bags = {a: (v if isinstance(v, dict) else {v: 1.0}) for a, v in x.items()}
        # root: Laplace, as Trellis3.log_prob with alpha = self.alpha
        prev, lroot = {}, 0.0
        for a, bag in bags.items():
            d = root.av.get(a, {})
            size = len(d) + 1
            al = self.alpha if self.alpha >= 0 else -self.alpha / size
            prev[a] = {u: (d.get(u, 0.0) + al) / (root.count + al * size) for u in bag}
        p0 = {a: dict(p) for a, p in prev.items()}
        lap = {a: self.backoff_on == "concepts" and _is_window(a) for a in bags}
        best = 0.0
        for node in tree.categorize(x)[1:]:
            c = node.count
            if c <= 0:
                continue
            cur, lr = {}, 0.0
            for a, bag in bags.items():
                d = node.av.get(a, {})
                if lap[a]:
                    rd = root.av.get(a, {})
                    size = len(rd) + 1
                    al = self.alpha if self.alpha >= 0 else -self.alpha / size
                    cur[a] = {u: (d.get(u, 0.0) + al) / (c + al * size) for u in bag}
                else:
                    cur[a] = {u: (d.get(u, 0.0) + b * prev[a][u]) / (c + b) for u in bag}
                lr += sum(p * math.log(cur[a][u] / p0[a][u]) for u, p in bag.items())
            prev = cur
            best = max(best, (math.log(c / root.count) + lr) / LN2)
        return best

"""Round 240 R18 (registration: experiments/v3/results/story_gen/r240_concept_chunks.md "R18 registration"): the parse factor
contrasts units with non-units in both hierarchies (opt-in subclass; trellis3.py and every earlier subclass are unchanged).

Trellis3._gain scores a span by the best over its sorting path of log2 [share(C) P(x|C) / P(x|root)]: typicality against all of
memory (the root holds every stored span, prefixes and distituents included), so the objective takes its notion of unit from what
memory stored, and its content term is silent (Laplace over the number of concepts named, R13 M4).

Trellis3R240G(r18_beta=b, r18_prior="split"|"uniform") replaces the factor of a composite (i, k, j) by Klein & Manning's
constituent-context contrast read at Cobweb concepts:
    phi = [logit q(C_cnt) - logit q(root_cnt)] + [logit q(C_ctx) - logit q(root_ctx)]   (bits)
          + log2 1 / (j - i - 1)                                                       (r18_prior="split" only)
C = the deepest concept on the description's sorting path (content tree for the content description, context tree for the context
description); q(C) = P(unit | C) estimated down the path with back-off to the parent:
    q(root) = (u_root + .5) / (n_root + 1),   q(C) = (u_C + b q(parent)) / (n_C + b),
u = the concept's unit mass (the passive CONST count), n = its count. logit q(C) - logit q(root) = log2 P(C | unit) / P(C | non-unit).
Memory holds unit-hood as Trellis3.learn's existing store="ccm" path does (forced here): every span of an experience is one
observation of weight 1 shared among its splits by P(split | span), its unit mass is its posterior; words are units in the context
tree. The split-uniform prior makes the posterior of an experience analysed under an empty memory the split-uniform tree
distribution (Klein & Manning's initializer); r18_prior="uniform" leaves the uniform-over-trees prior (the start ablation)."""
from __future__ import annotations

import math

from .trellis3 import CONST, LN2
from .trellis3_r233 import Trellis3R233


def _logit2(q: float) -> float:
    return math.log2(q / (1.0 - q))


class Trellis3R240G(Trellis3R233):
    def __init__(self, *args, r18_beta: float = 1.0, r18_prior: str = "split", **kw):
        kw["store"] = "ccm"
        super().__init__(*args, **kw)
        assert r18_prior in ("split", "uniform"), r18_prior
        self.r18_beta, self.r18_prior = float(r18_beta), r18_prior

    @staticmethod
    def _unit_mass(node) -> float:
        return sum(node.pav.get(CONST, {}).values())

    def _odds(self, tree, x: dict) -> float:
        """log2 P(C | unit) / P(C | non-unit) at the deepest concept C on x's sorting path (back-off estimate of P(unit | C))."""
        root = tree.root
        if root.count <= 0:
            return 0.0
        b = self.r18_beta
        uR = min(max(self._unit_mass(root), 0.0), root.count)
        q0 = (uR + 0.5) / (root.count + 1.0)
        q = q0
        for node in tree.categorize(x)[1:]:
            n = node.count
            if n <= 0:
                break
            u = min(max(self._unit_mass(node), 0.0), n)
            q = (u + b * q) / (n + b)
        q = min(max(q, 1e-9), 1.0 - 1e-9)
        return _logit2(q) - _logit2(q0)

    def r18_terms(self, e):
        """(content term, context term, prior term) of a composite, in bits."""
        if "r18" not in e.memo:
            prior = -math.log2(e.span[1] - e.span[0] - 1) if self.r18_prior == "split" else 0.0
            e.memo["r18"] = (self._odds(self.cnt, e.cnt), self._odds(self.ctx, e.ctx), prior)
        return e.memo["r18"]

    def _factor(self, e) -> float:
        e.memo.pop("r18", None)         # the chart may re-describe an element (neighbour chunks); read it afresh
        c, x, p = self.r18_terms(e)
        return c + x + p

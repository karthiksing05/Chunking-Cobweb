"""Round 240 R11b: R10's ancestor-window roles, each weighted by the confidence of its enclosing unit.

Registration: experiments/v3/results/story_gen/r240_concept_chunks.md "R11b (bootstrap: confidence-weighted roles)" and
"R11b implementation (stated before any run)". Opt-in subclass of Trellis3R240B (trellis3_r240b.py); nothing else changes.
A role attribute a{k}_* of an element is the bag {token: p_k, BLANK: 1 - p_k}, where p_k = the inside-outside posterior of the
k-th enclosing unit's SPAN under the parse the roles are read from (sum over splits of the learner's composite posteriors
post[(i, split, j)]; the whole experience has p = 1). Levels above the whole experience (R10's '#') get p = 0 (not a unit).
With p = 0 every role attribute is the constant BLANK, which adds the same amount to every concept's category utility, so with no
confident structure the context tree sorts as cfg_w5's."""
from __future__ import annotations

from .trellis3 import BLANK, BOS, EOS
from .trellis3_r240 import Trellis3R240
from .trellis3_r240b import Trellis3R240B


class Trellis3R240C(Trellis3R240B):
    def __init__(self, *args, **kw):
        self._spost = None
        super().__init__(*args, **kw)

    def _compute_roles(self, tokens, r):
        out = super()._compute_roles(tokens, r)
        sp = {}
        for (i, k, j), p in r.get("post", {}).items():
            sp[(i, j)] = sp.get((i, j), 0.0) + p
        sp[(0, len(tokens))] = 1.0
        self._spost = sp
        return out

    @staticmethod
    def _wbag(v, p):
        p = min(max(p, 0.0), 1.0)
        if p >= 1.0:
            return v
        if p <= 0.0:
            return BLANK
        return {v: p, BLANK: 1.0 - p}

    def _context(self, tokens, e, analysed: bool) -> dict:
        x = super(Trellis3R240, self)._context(tokens, e, analysed=False)   # as Trellis3R240B: no par / sib
        if self._roles is not None:
            units = self._roles[0]
            n = len(tokens)
            w = self.role_w
            u = e.span
            for k in range(1, self.role_levels + 1):
                q = self._containing(u, units, n) if (u is not None and n >= 2 and units) else None
                p = 0.0 if q is None else self._spost.get(q, 0.0)
                for i in range(1, w + 1):
                    if q is None:
                        x[f"a{k}_l{i}"] = x[f"a{k}_r{i}"] = BLANK
                    else:
                        x[f"a{k}_l{i}"] = self._wbag(tokens[q[0] - i] if q[0] - i >= 0 else BOS, p)
                        x[f"a{k}_r{i}"] = self._wbag(tokens[q[1] + i - 1] if q[1] + i - 1 < n else EOS, p)
                u = q
        return x

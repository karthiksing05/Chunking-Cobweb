"""Round 240 R10: the role of an element in the analysis carried as its ancestors' OUTER WINDOWS (raw tokens).

Registration: experiments/v3/results/story_gen/r240_concept_chunks.md "R10 registration". Opt-in subclass of R9's
Trellis3R240 (trellis3_r240.py: same alternation machinery -- round 0 parses with partial descriptions, ``role_rounds`` further
rounds re-describe every chart element with the previous analysis' roles and re-parse, the committed analysis' roles go into
every stored element). Only the FORM of the role changes: in place of R9's one bag of concept ids (``par``), the context
description gets, for the smallest ``role_levels`` units of the current analysis strictly containing the element (its parent,
grandparent, ...), each unit's outer surface window of ``role_w`` tokens per side as raw-token attributes
a{k}_l{w}..a{k}_l1, a{k}_r1..a{k}_r{w} (k = 1 parent, 2 grandparent, ...; <s> / </s> past the experience's edge; '#' above the
whole experience) -- the R9 ceiling's A3 variant. The values are tokens, so stored roles never go stale and nothing needs
re-describing across experiences (R9's role_refresh is off). The base spine attributes par / sib exist (R9 sets spine) but are
never written (blank in every stored record)."""
from __future__ import annotations

from .trellis3 import BOS, EOS
from .trellis3_r240 import Trellis3R240

ABOVE = "#"


class Trellis3R240B(Trellis3R240):
    def __init__(self, *args, role_levels: int = 3, role_w: int = 2, **kw):
        self.role_levels, self.role_w = role_levels, role_w      # before the parent builds its attribute list
        kw["role_refresh"] = False
        kw["role_sib"] = False
        super().__init__(*args, **kw)

    def _role_names(self) -> tuple:
        w = self.__dict__.get("role_w", 2)
        return tuple(f"a{k}_{s}" for k in range(1, self.__dict__.get("role_levels", 3) + 1)
                     for s in [f"l{i}" for i in range(w, 0, -1)] + [f"r{i}" for i in range(1, w + 1)])

    def _surface_names(self, window: int) -> tuple:
        return super()._surface_names(window) + self._role_names()

    def _context(self, tokens, e, analysed: bool) -> dict:
        x = super(Trellis3R240, self)._context(tokens, e, analysed=False)   # no par / sib
        if self._roles is not None:
            units = self._roles[0]
            n = len(tokens)
            w = self.role_w
            u = e.span
            for k in range(1, self.role_levels + 1):
                p = self._containing(u, units, n) if (u is not None and n >= 2 and units) else None
                for i in range(1, w + 1):
                    if p is None:
                        x[f"a{k}_l{i}"] = x[f"a{k}_r{i}"] = ABOVE
                    else:
                        x[f"a{k}_l{i}"] = tokens[p[0] - i] if p[0] - i >= 0 else BOS
                        x[f"a{k}_r{i}"] = tokens[p[1] + i - 1] if p[1] + i - 1 < n else EOS
                u = p
        return x

    def _compute_roles(self, tokens, r):
        """The analysis' units (span -> split); no sorting needed (roles are raw windows)."""
        chosen = list(r["chosen"])
        units = {(i, j): k for i, k, j in chosen}
        elem = {(i, j): r["comps"][(i, k, j)] for i, k, j in chosen}
        for wd in r["words"]:
            elem[wd.span] = wd
        self._roles = (units, {}, {})
        return units, {}, {}, elem

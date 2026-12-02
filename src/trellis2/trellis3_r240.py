"""Round 240 R9: a word described by the role of the unit it forms in the analysis; analysis and description alternate.

Registration: experiments/v3/results/story_gen/r240_concept_chunks.md "R9 registration". Opt-in subclass; trellis3.py and
trellis3_r233.py are unchanged.

One principle: an element's context description carries a ROLE facet ``par`` = the context concept (bands name) of the
smallest unit of the current analysis that strictly contains it, where that unit's own concept is sorted from its full
description INCLUDING its own role facet. Roles are therefore computed top-down (the whole experience's role is the marker
"^"), so a word's role carries its parent's, grandparent's, ... roles through the concepts they sort to (the R9 ceiling,
results/story_gen/r240/rep9c: one level of parent windows leaves the verb / "with" confound, ancestors up to three levels
remove it). The facet is defined for EVERY span of the chart (constituent of the current analysis or not), so the parse
compares candidates on equal terms.

Alternation (raw tokens only; no gold):
  * within an experience: round 0 parses with partial descriptions (no role, as Trellis3); each further round
    (``role_rounds`` of them) re-describes every chart element with the roles read off the previous round's analysis and
    parses again; the last analysis is committed, and every stored element (word or composite) carries the role facet of
    that analysis.
  * across experiences (``role_refresh``): a stored record keeps a link to the record of its containing unit; whenever the
    learner's existing refresh visits a record (new records + the repair_use pool), its role facet is re-read from that
    unit's CURRENT context leaf (relabelled in place) before the existing placement check (refresh="verify") runs, so
    categories learned later re-describe earlier analyses.
``role_sib``: also the existing ``sib`` facet: for an element that is a unit of the analysis, the bands name of its
sibling's context concept (sorted from the sibling's description without role); blank otherwise.
Uses the existing spine attributes (``spine=True`` puts ``par`` / ``sib`` into the context tree's attributes); the base
class's one-level parent / sibling ids (Trellis3.learn) are not used."""
from __future__ import annotations

from .trellis3 import BLANK
from .trellis3_r233 import Trellis3R233

ROOT = "^"


class Trellis3R240(Trellis3R233):
    def __init__(self, *args, role_rounds: int = 1, role_refresh: bool = True, role_sib: bool = False, **kw):
        kw["spine"] = True
        super().__init__(*args, **kw)
        self.role_rounds, self.role_refresh, self.role_sib = role_rounds, role_refresh, role_sib
        self._roles = None          # (units {span: split}, names {span: par ids}, sibs {span: sib ids}) in force, or None
        self._link = {}             # record id -> the Elem of its containing unit (stored record), for role_refresh
        self._last_r = None
        self.stats["role relabelled"] = 0

    # ------------------------------------------------------------------ roles
    def _containing(self, span, units, n):
        """The smallest unit of the analysis strictly containing ``span`` (None for the whole experience)."""
        if span == (0, n):
            return None
        cur = (0, n)
        while True:
            k = units[cur]
            nxt = None
            for ch in ((cur[0], k), (k, cur[1])):
                if ch[0] <= span[0] and span[1] <= ch[1] and ch != span and ch[1] - ch[0] >= 2:
                    nxt = ch
            if nxt is None:
                return cur
            cur = nxt

    def _role_ids(self, span, n):
        units, names, _ = self._roles
        if n < 2 or not units:
            return [ROOT]
        u = self._containing(span, units, n)
        return [ROOT] if u is None else names[u]

    def _context(self, tokens, e, analysed: bool) -> dict:
        x = super()._context(tokens, e, analysed=False)      # never the base class's one-level spine ids
        if self._roles is not None:
            n = len(tokens)
            self._facet(x, "par", self._role_ids(e.span, n))
            if self.role_sib:
                sibs = self._roles[2]
                self._facet(x, "sib", sibs.get(e.span, [BLANK]))
        return x

    def _compute_roles(self, tokens, r):
        """Top-down names of the analysis' units: each unit's context sorted WITH its own role facet."""
        n = len(tokens)
        chosen = list(r["chosen"])
        units = {(i, j): k for i, k, j in chosen}
        elem = {(i, j): r["comps"][(i, k, j)] for i, k, j in chosen}
        for w in r["words"]:
            elem[w.span] = w
        names, sibs = {}, {}
        if self.role_sib:
            for (i, j), k in units.items():
                for a, b in (((i, k), (k, j)), ((k, j), (i, k))):
                    s = elem[b]
                    x = super()._context(tokens, s, analysed=False)
                    sibs[a] = self._path_ids(self.ctx.categorize(x))
        self._roles = (units, names, sibs)
        for span in sorted(units, key=lambda s: -(s[1] - s[0])):
            x = self._context(tokens, elem[span], analysed=True)   # par from the larger units already named
            names[span] = self._path_ids(self.ctx.categorize(x))
        return units, names, sibs, elem

    def parse(self, tokens, *a, **k):
        prev = self._roles
        self._roles = None
        r = super().parse(tokens, *a, **k)                          # round 0: no role facet (partial descriptions)
        tokens = list(tokens)
        if len(tokens) >= 2:
            for _ in range(self.role_rounds):
                self._compute_roles(tokens, r)
                r = super().parse(tokens, *a, **k)                  # re-described with the previous analysis' roles
                self._roles = None
            units, names, sibs, elem = self._compute_roles(tokens, r)   # the committed analysis' roles (stay in force)
            r = dict(r)
            r["roles"] = (units, names, sibs, elem)
        self._last_r = r
        if not self._r233_learning:
            self._roles = prev
        return r

    def learn(self, tokens, *a, **k):
        try:
            out = super().learn(tokens, *a, **k)
            r = self._last_r
            if self.role_refresh and r is not None and "roles" in r:
                units, _, _, elem = r["roles"]
                n = len(list(tokens))
                for e in list(r["words"]) + list(r["comps"].values()):
                    if e.rid is None:
                        continue
                    u = self._containing(e.span, units, n)
                    if u is not None:
                        self._link[e.rid] = elem[u]
            return out
        finally:
            self._roles = None

    # ------------------------------------------------------------------ re-description across experiences
    def _refresh_todo(self, todo, b, recs, first) -> None:
        if self.role_refresh:
            for e in todo:
                p = self._link.get(e.rid)
                if p is None or p.leaf is None or e.leaf is None or e.ctx is None:
                    continue
                x = {}
                self._facet(x, "par", self._path_ids(self.ctx.ancestors(p.leaf)[::-1]))
                if x["par"] != e.ctx.get("par"):
                    new = dict(e.ctx)
                    new["par"] = x["par"]
                    self.ctx.relabel(e.leaf, e.ctx, new, e.weight)
                    e.ctx = new
                    self.stats["role relabelled"] += 1
        super()._refresh_todo(todo, b, recs, first)

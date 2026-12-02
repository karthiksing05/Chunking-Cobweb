"""Round 240 R14 (registration: experiments/v3/results/story_gen/r240_concept_chunks.md "R14 registration"): substitution evidence
(Harris's constituency test) read from the context tree (opt-in subclass; trellis3.py and every earlier subclass are unchanged).

A span is a unit when the place it stands (its frame: its surface window alone, l5..l1 / r1..r5 with the boundary markers, no cc / pv
facet) is also a place where shorter units stand. The context tree holds both kinds of fillers: every word record (weight 1) and every
composite record (its posterior weight), sorted by where they stood. For a chart composite e of width m:
    path  = a QUIET sort of e's frame in the context tree (no repair / use marks: the sort changes nothing in memory)
    S_C   = stored mass at concept C of fillers of the class, N_C = C's mass
    p_root = (S_root + 1) / (N_root + 2);  p_C = (S_C + b p_parent) / (N_C + b) down the path;  p = the estimate at the path's end
    sub(e) = log2 [p / (1 - p)] - log2 [p_root / (1 - p_root)]  (bits; clamped at 0 when sub_clamp)
The parser's factor is gain(cnt) + gain(ctx) + sub_weight * sub(e); the sentence span (0, n) gets 0 (it is in every analysis).
sub_fill: "shorter" = fillers of width < m, read from one passive count per stored record (WIDTH, its width, weight = its storage weight;
moved with the record as WORD / FILL are; never sorted on); "words" = word fillers, read from the existing WORD passive.
sub_mode="off": the factor is unchanged (only the passive width count is kept; learning must reproduce Trellis3R233 exactly), for the
offline pre-check, which calls sub_of(e, fill, clamp) on the final memory.

Learning-time statistics (self.stats): "r14 cnt bits", "r14 ctx bits", "r14 sub bits", "r14 sub abs" summed over the composites of each
committed (MBR) tree, below the sentence span; self.r14_trees: (tokens, chosen keys) of the first 400 experiences."""
from __future__ import annotations

import math

from .trellis3 import BOS, EOS, WORD
from .trellis3_r233 import Trellis3R233

WIDTH = "width"


def _lo(p: float) -> float:
    return math.log2(p / (1.0 - p))


def sub_on_path(path, shorter_mass, b: float = 1.0, clamp: bool = False) -> float:
    """The R14 term from a sort path (root first) and a function node -> stored mass of the class's fillers at the node."""
    root = path[0]
    N = root.count
    if N <= 0:
        return 0.0
    S = min(max(shorter_mass(root), 0.0), N)
    # p and q = 1 - p carried separately (same recursion on the complement), so the log-odds stay finite when p rounds to 0 or 1
    p, q = (S + 1.0) / (N + 2.0), (N - S + 1.0) / (N + 2.0)
    lo0 = math.log2(p / q)
    for node in path[1:]:
        c = node.count
        if c <= 0:
            break
        s = min(max(shorter_mass(node), 0.0), c)
        p, q = (s + b * p) / (c + b), (c - s + b * q) / (c + b)
    if p <= 0.0 or q <= 0.0:          # underflow beyond double range: saturate
        v = (-1074.0 if p <= 0.0 else 1074.0) - lo0
    else:
        v = math.log2(p) - math.log2(q) - lo0
    return max(v, 0.0) if clamp else v


class Trellis3R240E(Trellis3R233):
    def __init__(self, *args, sub_mode: str = "on", sub_fill: str = "shorter", sub_clamp: bool = False, sub_b: float = 1.0,
                 sub_weight: float = 1.0, **kw):
        super().__init__(*args, **kw)
        assert sub_mode in ("on", "off") and sub_fill in ("shorter", "words")
        self.sub_mode, self.sub_fill, self.sub_clamp, self.sub_b, self.sub_weight = sub_mode, sub_fill, bool(sub_clamp), float(sub_b), float(sub_weight)
        self._r14_n = None
        self._r14_cache = {}
        self.r14_trees = []
        for k in ("r14 cnt bits", "r14 ctx bits", "r14 sub bits", "r14 sub abs", "r14 committed comps"):
            self.stats[k] = 0.0

    # ---------------------------------------------------------------- the passive width count
    def _at_add(self, e, which: str) -> None:
        super()._at_add(e, which)
        if which == "ctx" and e.leaf is not None and not any(p[1] == WIDTH for p in e.pas):
            self._pas(e, "ctx", WIDTH, "w%d" % (e.span[1] - e.span[0]), e.weight)

    # ---------------------------------------------------------------- the term
    @staticmethod
    def _frame(e) -> dict:
        return {a: v for a, v in e.ctx.items() if a[0] in "lr" and a[1:].isdigit()}

    def _frame_path(self, e):
        keep = self._quiet
        self._quiet = True
        try:
            return self.ctx.categorize(self._frame(e))
        finally:
            self._quiet = keep

    def _mass(self, fill: str, m: int):
        if fill == "words":
            return lambda node: sum(node.pav.get(WORD, {}).values())

        def f(node):
            d = node.pav.get(WIDTH, {})
            return sum(v for k, v in d.items() if int(k[1:]) < m)
        return f

    def sub_of(self, e, fill=None, clamp=None, path=None) -> float:
        """The R14 term of a composite (memory unchanged)."""
        fill = self.sub_fill if fill is None else fill
        clamp = self.sub_clamp if clamp is None else clamp
        m = e.span[1] - e.span[0]
        path = path if path is not None else self._frame_path(e)
        return sub_on_path(path, self._mass(fill, m), self.sub_b, clamp)

    def _chart(self, tokens):
        self._r14_n = len(tokens)
        self._r14_cache = {}
        return super()._chart(tokens)

    def _factor(self, e) -> float:
        g = super()._factor(e)
        if self.sub_mode == "off" or e.span == (0, self._r14_n):
            e.memo["r14"] = 0.0
            return g
        s = self._r14_cache.get(e.span)
        if s is None:
            s = self._r14_cache[e.span] = self.sub_of(e)
        e.memo["r14"] = s
        return g + self.sub_weight * s

    # ---------------------------------------------------------------- learning-time statistics
    def parse(self, tokens, *a, **k):
        r = super().parse(tokens, *a, **k)
        if self._r233_learning and r.get("chosen") is not None:
            n = len(list(tokens))
            keep = self._quiet
            self._quiet = True
            try:
                for key in r["chosen"]:
                    if (key[0], key[2]) == (0, n):
                        continue
                    e = r["comps"][key]
                    gc, gx = self._gain(self.cnt, e.cnt), self._gain(self.ctx, e.ctx)
                    s = e.memo.get("r14", 0.0) * (self.sub_weight if self.sub_mode == "on" else 0.0)
                    self.stats["r14 cnt bits"] += gc
                    self.stats["r14 ctx bits"] += gx
                    self.stats["r14 sub bits"] += s
                    self.stats["r14 sub abs"] += abs(s)
                    self.stats["r14 committed comps"] += 1
            finally:
                self._quiet = keep
            if len(self.r14_trees) < 400:
                self.r14_trees.append((list(tokens), sorted(r["chosen"])))
        return r

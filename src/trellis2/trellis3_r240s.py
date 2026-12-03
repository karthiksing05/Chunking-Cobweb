"""Round 240 R24: junction records (registry "R24 registration"; design experiments/v3/results/story_gen/r240/R24_UNITS_PROPOSAL.md sec 2/3).

Trellis3R240S(junctions=None | "on" | "scrambled"):
  None         identical to Trellis3R233 (learn() delegates at once; no state is touched).
  "on"  (J)    after the experience is parsed and stored, one junction record for every boundary b = 1..n (b = n is the end of the
               experience; b = 0 is not a junction: nothing precedes it).  Its description is a word record with nothing in it:
               _full({**_surface(tokens, b, b), cc: BLANK, pv: BLANK}, ctx_attrs) -- l1..l5 = tokens[b-1..b-5], r1..r5 = tokens[b..b+4],
               markers past the edges.  Stored in the context tree only, weight 1; registered in self._at["ctx"] (so repair can move it
               like any record); NOT in self.records; no FILL / LPART / RPART / SENT count; the content tree is untouched.
  "scrambled" (N) the same records at the same weight and moment; each keeps its left half (l1..l5) and takes its right half (r1..r5)
               from another junction of the same experience by a random derangement seeded per experience.
The record is an Elem with token "" (a word-like record: the refresh / repair code treats it as a word, whose cc / pv facets are blank
under cfg_w5); its rid stays None.  self.junctions lists them for diagnostics only; the learner never reads it."""
from __future__ import annotations

import random

from .trellis3 import BLANK, Elem
from .trellis3_r233 import Trellis3R233


def derangement(n, rng):
    """A uniformly random permutation of range(n) with no fixed point (n >= 2); n < 2 -> identity (no derangement exists)."""
    if n < 2:
        return list(range(n))
    while True:
        p = list(range(n))
        rng.shuffle(p)
        if all(p[i] != i for i in range(n)):
            return p


class Trellis3R240S(Trellis3R233):
    def __init__(self, *args, junctions=None, **kw):
        assert junctions in (None, "on", "scrambled"), junctions
        super().__init__(*args, **kw)
        self.junction_mode = junctions
        self._r24_seed = kw.get("seed", args[0] if args else 0)
        self.junctions = []
        self.last_junctions = None          # (list of junction descriptions as stored, permutation or None) of the latest experience

    def learn(self, tokens, *a, **k):
        tokens = list(tokens)
        tree = super().learn(tokens, *a, **k)
        if self.junction_mode is None:
            return tree
        n = len(tokens)
        halves = []
        for b in range(1, n + 1):
            s = self._surface(tokens, b, b)
            halves.append(({q: v for q, v in s.items() if q[0] == "l"}, {q: v for q, v in s.items() if q[0] == "r"}))
        perm = None
        if self.junction_mode == "scrambled":
            perm = derangement(n, random.Random("r24-null-%s-%d" % (self._r24_seed, self.stats["experiences"])))
        stored = []
        for i, (lh, _) in enumerate(halves):
            rh = halves[perm[i]][1] if perm is not None else halves[i][1]
            x = self._full({**lh, **rh, "cc": BLANK, "pv": BLANK}, self.ctx_attrs)
            e = Elem((i + 1, i + 1), token="")
            e.weight = 1.0
            e.ctx = x
            e.leaf = self.ctx.ifit(x, 1.0)
            self._at_add(e, "ctx")
            self.junctions.append(e)
            stored.append(x)
        self.last_junctions = (stored, perm)
        return tree

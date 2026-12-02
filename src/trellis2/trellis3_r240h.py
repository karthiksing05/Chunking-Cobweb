"""Round 240 R19 (registration: experiments/v3/results/story_gen/r240_concept_chunks.md "R18 spot-check + R19 registration" and
"R19 implementation + third setting"): R18's unit / non-unit contrast (Trellis3R240G) with bounded per-experience revision of stored
unit mass (stepwise EM; no batch pass).  Opus subclass; trellis3.py and every earlier subclass are unchanged.

After each learn call, r stored experiences (not the one just learned) are re-parsed under the CURRENT memory (quiet: nothing is
stored or marked for repair) and each of their stored composite records gets its unit mass (passive CONST, in both trees) REWRITTEN
from w * P_old(span) to w * P_new(span), w = the record's split share fixed at storage.  Weights, descriptions, placement and the
committed analysis are untouched.
r19_select: "uniform" (seeded uniform sample of stored experiences) | "oldest" (least recently revised first, ties in storage order)."""
from __future__ import annotations

import random
import time

from .trellis3 import CONST
from .trellis3_r240g import Trellis3R240G


class Trellis3R240H(Trellis3R240G):
    def __init__(self, *args, r19_r: int = 2, r19_select: str = "uniform", **kw):
        super().__init__(*args, **kw)
        assert r19_select in ("uniform", "oldest"), r19_select
        self.r19_r, self.r19_select = int(r19_r), r19_select
        self._r19_rng = random.Random(kw.get("seed", 0) * 1000 + 19)
        self._r19_exps = []          # per stored experience: [tokens, {(i, k, j): record}, last revised step]
        self.r19_stats = {"revisions": 0, "records_rewritten": 0, "abs_unit_change": 0.0, "revise_s": 0.0}

    def learn(self, tokens, *a, **k):
        tokens = list(tokens)
        n0 = len(self.records)
        out = super().learn(tokens, *a, **k)
        recs = {}
        for e in self.records[n0:]:
            if e.token is None and e.split is not None:
                recs[(e.span[0], e.split, e.span[1])] = e
        t0 = time.time()
        self._r19_revise()
        self.r19_stats["revise_s"] += time.time() - t0
        if len(tokens) >= 2:
            self._r19_exps.append([tokens, recs, -1])
        return out

    def _r19_pick(self):
        m, r = len(self._r19_exps), self.r19_r
        if m == 0 or r <= 0:
            return []
        if m <= r:
            return list(range(m))
        if self.r19_select == "uniform":
            return self._r19_rng.sample(range(m), r)
        return sorted(range(m), key=lambda i: (self._r19_exps[i][2], i))[:r]

    def _r19_revise(self) -> None:
        step = self.stats["experiences"]
        quiet = self._quiet
        self._quiet = True
        try:
            for idx in self._r19_pick():
                exp = self._r19_exps[idx]
                exp[2] = step
                self._r19_rewrite(exp[0], exp[1])
                self.r19_stats["revisions"] += 1
        finally:
            self._quiet = quiet

    def _r19_rewrite(self, tokens, recs) -> None:
        r = self.parse(tokens)
        span_post = {}
        for (i, k, j), p in r["post"].items():
            span_post[(i, j)] = span_post.get((i, j), 0.0) + p
        for (i, k, j), e in recs.items():
            new = e.weight * min(max(span_post.get((i, j), 0.0), 0.0), 1.0)
            pas = []
            for ent in e.pas:
                which, attr, value, w = ent
                if attr == CONST:
                    tree, leaf = (self.ctx, e.leaf) if which == "ctx" else (self.cnt, e.cleaf)
                    if leaf is not None and abs(new - w) > 0.0:
                        tree.add_passive(leaf, CONST, value, -w)
                        if new > 0.0:
                            tree.add_passive(leaf, CONST, value, new)
                        self.r19_stats["abs_unit_change"] += abs(new - w)
                    if new > 0.0:
                        pas.append((which, attr, value, new))
                else:
                    pas.append(ent)
            if not any(t[1] == CONST for t in e.pas) and new > 0.0:
                # stored with zero unit mass (posterior 0 at storage): add the entries now
                for which, tree, leaf in (("cnt", self.cnt, e.cleaf), ("ctx", self.ctx, e.leaf)):
                    if leaf is not None:
                        tree.add_passive(leaf, CONST, "c", new)
                        pas.append((which, CONST, "c", new))
                        self.r19_stats["abs_unit_change"] += new
            e.pas[:] = pas
            e.const = new
            self.r19_stats["records_rewritten"] += 1

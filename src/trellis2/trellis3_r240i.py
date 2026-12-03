"""Round 240 R22: a word occurrence described by its frame class (registry: r240_concept_chunks.md "R22 registration";
design: experiments/v3/results/story_gen/r240/R22_SEM_PROPOSAL.md).  Opt-in subclass; trellis3.py and trellis3_r233.py are unchanged.

word_cc="frame": a word occurrence's own-content facet ``cc`` in its CONTEXT description is its type's frame class f:<root>;
a type with no attested substitute (a singleton class) keeps exactly the value the current recipe (word_cc off) writes.
Classes are learned online, one pass, from raw tokens only.  Before ``learn(s)``: for every hole i the whole-sentence frame
(s[:i], s[i+1:]) is looked up in the frame index (frame -> set of filler types); a filler w new to that frame adds 1 to
link[w, u] for every other filler u of the frame; link >= m joins the classes of w and u (union-find by size); then w is
added to the frame.  The partition therefore equals the connected components of {pairs sharing >= m frames}
(r240_r21d1.word_classes(train, m, raw_frame)).  s's occurrences are described with the classes in force after this update.
After ``learn(s)`` at most ``frame_rekey`` (r = 8) of the OLDEST word records whose stored class facet is out of date (their type's
facet value changed since they were described) are re-described through Trellis3._move(e, "ctx", new): bounded per-experience
revision, no batch pass.
frame_perm=True (removal control X-perm): a word's facet is the class of pi(w), pi an online uniform permutation of the types seen so
far (inside-out Fisher-Yates, seeded): the same partition, class sizes, re-key and attribute count, with the class membership scrambled.
frame_m = inf links nothing (every type a singleton): the learner is then BASE.
No TAG / gold / judge / grammar is imported or read here."""
from __future__ import annotations

import heapq
import random
import sys
from collections import Counter

from .trellis3_r233 import Trellis3R233


class FrameClasses:
    def __init__(self, m, perm=False, seed=0):
        self.m, self.perm = m, perm
        self.idx = {}                       # frame -> set of filler types
        self.link = Counter()               # (a, b) with a < b -> number of shared frames
        self.parent, self.size = {}, {}
        self.types = []                     # types in order of first appearance
        self.tix = {}
        self.img = []                       # perm: img[i] = pi(types[i])
        self.rng = random.Random(f"r22-perm-{seed}")

    def find(self, x):
        p = self.parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a == b:
            return
        if self.size[a] < self.size[b]:
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b]

    def add_type(self, w):
        if w in self.parent:
            return
        self.parent[w], self.size[w] = w, 1
        k = len(self.types)
        self.tix[w] = k
        self.types.append(w)
        if self.perm:                       # inside-out Fisher-Yates: a uniform random permutation of the types seen so far
            j = self.rng.randint(0, k)
            if j == k:
                self.img.append(w)
            else:
                self.img.append(self.img[j])
                self.img[j] = w

    def step(self, toks):
        for w in toks:
            self.add_type(w)
        for i, w in enumerate(toks):
            fillers = self.idx.setdefault((tuple(toks[:i]), tuple(toks[i + 1:])), set())
            if w in fillers:
                continue
            for u in fillers:
                key = (u, w) if u < w else (w, u)
                self.link[key] += 1
                if self.link[key] >= self.m:
                    self.union(w, u)
            fillers.add(w)

    def fval(self, w):
        """The facet value of type w (None = no class: the current recipe's value)."""
        u = self.img[self.tix[w]] if self.perm else w
        r = self.find(u)
        return "f:" + r if self.size[r] > 1 else None

    def partition(self):
        return {w: self.find(w) for w in self.types}

    def group_sizes(self):
        c = Counter(v for v in (self.fval(w) for w in self.types) if v is not None)
        return sorted(c.values())

    def index_bytes(self):
        n = sys.getsizeof(self.idx)
        for k, s in self.idx.items():
            n += sys.getsizeof(k) + sys.getsizeof(k[0]) + sys.getsizeof(k[1]) + sys.getsizeof(s)
        return n + sys.getsizeof(self.link) + sum(sys.getsizeof(k) for k in self.link)


class Trellis3R240i(Trellis3R233):
    def __init__(self, *args, word_cc=False, frame_m=1, frame_rekey=8, frame_perm=False, **kw):
        fm = word_cc == "frame"
        super().__init__(*args, word_cc=False if fm else word_cc, **kw)
        self.frame_mode, self.frame_rekey = fm, frame_rekey
        self.fc = FrameClasses(frame_m, frame_perm, kw.get("seed", args[2] if len(args) > 2 else 0)) if fm else None
        self._fv = {}                       # type -> facet value at the last update
        self._wrecs = {}                    # type -> its stored word records
        self._stale, self._heap = set(), []
        self.r22 = {"rekeyed": 0, "stale_marked": 0}

    def _cc_ids(self, e):
        if self.frame_mode and e.token is not None:
            v = self.fc.fval(e.token) if e.token in self.fc.parent else None
            if v is not None:
                return [v]
        return super()._cc_ids(e)

    def learn(self, tokens, *a, **k):
        if not self.frame_mode:
            return super().learn(tokens, *a, **k)
        self.fc.step(list(tokens))
        for w in self.fc.types:
            v = self.fc.fval(w)
            if v != self._fv.get(w):
                self._fv[w] = v
                for e in self._wrecs.get(w, ()):
                    if e.rid not in self._stale:
                        self._stale.add(e.rid)
                        heapq.heappush(self._heap, e.rid)
                        self.r22["stale_marked"] += 1
        n0 = len(self.records)
        out = super().learn(tokens, *a, **k)
        for e in list(self.records[n0:]):
            if e.token is not None and e.rid is not None:
                self._wrecs.setdefault(e.token, []).append(e)
        todo = 0
        while self._heap and todo < self.frame_rekey:
            rid = heapq.heappop(self._heap)
            self._stale.discard(rid)
            e = self.records[rid]
            if e.leaf is None or e.ctx is None:
                continue
            new = dict(e.ctx)
            self._facet(new, "cc", self._cc_ids(e))
            if new != e.ctx:
                self._move(e, "ctx", new)
                self.r22["rekeyed"] += 1
                todo += 1
        return out

    def frame_stats(self):
        """Final classes, stale share (word records whose stored facet differs from the current one), index bytes."""
        tot = stale = 0
        for recs in self._wrecs.values():
            for e in recs:
                if e.leaf is None or e.ctx is None:
                    continue
                new = dict(e.ctx)
                self._facet(new, "cc", self._cc_ids(e))
                tot += 1
                stale += new != e.ctx
        return {"partition": self.fc.partition(), "fval": {w: self.fc.fval(w) for w in self.fc.types}, "word_records": tot, "stale": stale,
                "stale_share": stale / tot if tot else 0.0, "index_bytes": self.fc.index_bytes(), "frames": len(self.fc.idx),
                "links": len(self.fc.link), **self.r22}

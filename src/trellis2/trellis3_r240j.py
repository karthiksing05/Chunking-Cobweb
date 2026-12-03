"""Round 240 R22b: removal control X-permPOS (registry: r240_concept_chunks.md "R22b registration").
Identical to X-perm (trellis3_r240i, frame_perm=True) except that the online uniform permutation (inside-out Fisher-Yates, seeded) is applied
SEPARATELY within each gold part-of-speech group of the types seen so far: a type's facet is the class of pi(w), pi(w) always has w's tag.
The partition, the class-size multiset at every step, the re-key and the attribute count are those of FC / X-perm.
Gold tags (``tag``: type -> part of speech) are passed in by the driver and shape ONLY this control's permutation; FC and BASE never see them."""
from __future__ import annotations

import random

from .trellis3_r240i import FrameClasses, Trellis3R240i


class FrameClassesPOS(FrameClasses):
    def __init__(self, m, tag, seed=0):
        super().__init__(m, perm=False, seed=seed)
        self.tag = tag
        self.grp, self.gimg, self.gix = {}, {}, {}     # tag -> types of the group; tag -> pi images; type -> index in its group
        self.rng = random.Random(f"r22b-permpos-{seed}")

    def add_type(self, w):
        if w in self.parent:
            return
        super().add_type(w)
        t = self.tag.get(w, "?")
        g, im = self.grp.setdefault(t, []), self.gimg.setdefault(t, [])
        k = len(g)
        self.gix[w] = k
        g.append(w)
        j = self.rng.randint(0, k)                      # inside-out Fisher-Yates within the group
        if j == k:
            im.append(w)
        else:
            im.append(im[j])
            im[j] = w

    def image(self, w):
        return self.gimg[self.tag.get(w, "?")][self.gix[w]]

    def fval(self, w):
        r = self.find(self.image(w))
        return "f:" + r if self.size[r] > 1 else None


class Trellis3R240j(Trellis3R240i):
    def __init__(self, *args, frame_tag=None, **kw):
        super().__init__(*args, **kw)
        if self.frame_mode:
            self.fc = FrameClassesPOS(self.fc.m, frame_tag, kw.get("seed", args[2] if len(args) > 2 else 0))

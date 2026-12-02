"""Round 240 R15 (registration: experiments/v3/results/story_gen/r240_concept_chunks.md "R15 registration"): the sentence-level Harris
test (opt-in subclass; trellis3.py and every earlier subclass are unchanged).

A span is a unit if swapping it for a shorter filler leaves the rest of the sentence coded as well by memory. For a span (i, j) of an
experience s (2 <= j - i < n) whose factor-alone span posterior is >= r15_floor:
  fillers: the span's frame (window slots alone) is sorted QUIETLY in the context tree; walking up from the deepest concept, the first
           concept whose committed fillers shorter than the span (FILL passive: ("w", token) | ("c", record id) read as the record's
           tokens) have mass >= r15_min_mass gives the fillers, aggregated by token string, the K heaviest tried (no back-off chain).
           None -> the span gets 0 (untestable). r15_fill="words": word fillers only.
  delta(filler) = sum over the outside words within the window of the span's edges of gain_s'(word) - gain_s(word), s' = s with the span
           replaced by the filler; gain = Trellis3._gain on the context tree of the word's parse-time description (quiet sorts, cached).
  term = max over fillers (r15_agg="max") or mass-weighted mean ("mean").
The term is added to the factor of every split of the span, and inside-outside is rerun (MBR commitment, storage, descriptions unchanged).
r15_mode="off": the factor is unchanged (learning reproduces Trellis3R233 exactly); r15_terms(tokens, i, j) is then available offline."""
from __future__ import annotations

from .trellis3 import FILL, Elem
from .trellis3_r233 import Trellis3R233


class Trellis3R240F(Trellis3R233):
    def __init__(self, *args, r15_mode: str = "on", r15_fill: str = "all", r15_agg: str = "max", r15_k: int = 3,
                 r15_min_mass: float = 3.0, r15_floor: float = 0.02, **kw):
        super().__init__(*args, **kw)
        assert r15_mode in ("on", "off") and r15_fill in ("all", "words") and r15_agg in ("max", "mean")
        self.r15_mode, self.r15_fill, self.r15_agg = r15_mode, r15_fill, r15_agg
        self.r15_k, self.r15_min_mass, self.r15_floor = int(r15_k), float(r15_min_mass), float(r15_floor)
        self._r15_tokens = None
        self._r15_rid = {}           # record id -> its tokens (stable)
        self._r15_new()
        self.r15_trees = []
        for k in ("r15 cnt bits", "r15 ctx bits", "r15 term bits", "r15 term abs", "r15 committed comps", "r15 tested spans",
                  "r15 untestable spans"):
            self.stats[k] = 0.0

    def _r15_new(self):
        self._r15_wg = {}            # word window -> gain (valid within one experience)
        self._r15_node = {}          # (node id, fill) -> [(tokens, mass)] (valid within one experience)

    # ---------------------------------------------------------------- pieces
    def _r15_quiet(self, f, *a):
        keep = self._quiet
        self._quiet = True
        try:
            return f(*a)
        finally:
            self._quiet = keep

    def _r15_toks(self, v):
        if v[0] == "w":
            return (v[1],)
        t = self._r15_rid.get(v[1])
        if t is None:
            t = self._r15_rid[v[1]] = tuple(self._ident(self.records[v[1]]))
        return t

    def _r15_fillers_at(self, node, fill):
        key = (node.id, fill)
        r = self._r15_node.get(key)
        if r is None:
            agg = {}
            for v, m in node.pav.get(FILL, {}).items():
                if fill == "words" and v[0] != "w":
                    continue
                t = self._r15_toks(v)
                agg[t] = agg.get(t, 0.0) + m
            r = self._r15_node[key] = sorted(agg.items(), key=lambda kv: (-kv[1], kv[0]))
        return r

    def r15_fillers(self, tokens, i, j, fill=None, path=None):
        """The K heaviest committed fillers shorter than the span at its filler concept ([] if none)."""
        fill = fill or self.r15_fill
        m = j - i
        if path is None:
            x = {a: v for a, v in self._surface(tokens, i, j).items() if a[0] in "lr" and a[1:].isdigit()}
            path = self._r15_quiet(self.ctx.categorize, x)
        for node in reversed(path):
            fs = [(t, w) for t, w in self._r15_fillers_at(node, fill) if len(t) < m]
            if sum(w for _, w in fs) >= self.r15_min_mass:
                return fs[:self.r15_k]
        return []

    def _r15_wgain(self, T, p):
        win = self._surface(T, p, p + 1)
        key = (T[p], tuple(sorted(win.items())))
        g = self._r15_wg.get(key)
        if g is None:
            e = Elem((p, p + 1), token=T[p])
            x = self._context(T, e, analysed=False)
            g = self._r15_wg[key] = self._r15_quiet(self._gain, self.ctx, x)
        return g

    def r15_delta(self, tokens, i, j, filler):
        n, W = len(tokens), self.window
        s2 = list(tokens[:i]) + list(filler) + list(tokens[j:])
        sh = len(filler) - (j - i)
        d = 0.0
        for p in list(range(max(0, i - W), i)) + list(range(j, min(n, j + W))):
            q = p if p < i else p + sh
            d += self._r15_wgain(s2, q) - self._r15_wgain(tokens, p)
        return d

    def r15_terms(self, tokens, i, j):
        """{"max", "mean", "words_max", "fillers"}: every setting's term for one span (memory unchanged)."""
        x = {a: v for a, v in self._surface(tokens, i, j).items() if a[0] in "lr" and a[1:].isdigit()}
        path = self._r15_quiet(self.ctx.categorize, x)
        out = {}
        fa = self.r15_fillers(tokens, i, j, "all", path)
        ds = [(self.r15_delta(tokens, i, j, t), w) for t, w in fa]
        out["max"] = max(d for d, _ in ds) if ds else 0.0
        out["mean"] = sum(d * w for d, w in ds) / sum(w for _, w in ds) if ds else 0.0
        fw = self.r15_fillers(tokens, i, j, "words", path)
        dw = [self.r15_delta(tokens, i, j, t) for t, _ in fw]
        out["words_max"] = max(dw) if dw else 0.0
        out["fillers"] = [(" ".join(t), round(w, 2), round(d, 2)) for (t, w), (d, _) in zip(fa, ds)]
        out["testable"] = bool(ds)
        return out

    def r15_term(self, tokens, i, j):
        fill = self.r15_fill
        fs = self.r15_fillers(tokens, i, j, "words" if fill == "words" else "all")
        if not fs:
            self.stats["r15 untestable spans"] += 1
            return 0.0
        self.stats["r15 tested spans"] += 1
        ds = [(self.r15_delta(tokens, i, j, t), w) for t, w in fs]
        if self.r15_agg == "mean":
            return sum(d * w for d, w in ds) / sum(w for _, w in ds)
        return max(d for d, _ in ds)

    # ---------------------------------------------------------------- the parser
    def _chart(self, tokens):
        self._r15_new()
        self._r15_tokens = list(tokens)
        return super()._chart(tokens)

    def _inside_outside(self, n, comps):
        post, logZ = super()._inside_outside(n, comps)
        toks, self._r15_tokens = self._r15_tokens, None
        if self.r15_mode == "off" or toks is None or len(toks) != n:
            return post, logZ
        sp = {}
        for (i, k, j), p in post.items():
            sp[(i, j)] = sp.get((i, j), 0.0) + p
        terms = {s: self.r15_term(toks, *s) for s, p in sp.items() if p >= self.r15_floor and s != (0, n)}
        for key, e in comps.items():
            t = terms.get((key[0], key[2]), 0.0)
            e.memo["r15"] = t
            e.gain += t
        return super()._inside_outside(n, comps)

    # ---------------------------------------------------------------- learning-time statistics
    def parse(self, tokens, *a, **k):
        r = super().parse(tokens, *a, **k)
        if self._r233_learning and r.get("chosen") is not None:
            n = len(list(tokens))
            for key in r["chosen"]:
                if (key[0], key[2]) == (0, n):
                    continue
                e = r["comps"][key]
                t = e.memo.get("r15", 0.0)
                gc = self._r15_quiet(self._gain, self.cnt, e.cnt)
                self.stats["r15 cnt bits"] += gc
                self.stats["r15 ctx bits"] += e.gain - t - gc
                self.stats["r15 term bits"] += t
                self.stats["r15 term abs"] += abs(t)
                self.stats["r15 committed comps"] += 1
            if len(self.r15_trees) < 400:
                self.r15_trees.append((list(tokens), sorted(r["chosen"])))
        return r

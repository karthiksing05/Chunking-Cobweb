"""r240: word-level edit distance to the nearest training sentence (exact up to 2 via deletion neighbourhoods, else 3 = ">= 3").
Copied from the reviewer's diagnostic (scratchpad r2d_review/diag.py: lev, dels), as a module."""
from collections import defaultdict
from itertools import combinations


def lev(a, b):
    m, n = len(a), len(b)
    d = list(range(n + 1))
    for i in range(1, m + 1):
        p, d[0] = d[0], i
        for j in range(1, n + 1):
            q = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, p + (a[i - 1] != b[j - 1]))
            p = q
    return d[n]


def dels(t, k):
    out = {t}
    for r in range(1, k + 1):
        for idx in combinations(range(len(t)), r):
            out.add(tuple(x for i, x in enumerate(t) if i not in idx))
    return out


def build_index(seen):
    idx = defaultdict(set)
    for t in seen:
        for v in dels(t, 2):
            idx[v].add(t)
    return idx


def nearest(t, idx):
    """edit distance to the nearest training sentence, capped at 3."""
    t = tuple(t)
    cand = set()
    for v in dels(t, 2):
        cand |= idx.get(v, set())
    return min(min((lev(t, x) for x in cand), default=3), 3)

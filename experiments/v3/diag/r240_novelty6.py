"""r240 R3: word-level Levenshtein distance to the nearest training sentence (logic of the reviewer's r2d diag.py: lev, dels).
Two training sentences within edit distance 2 (insert/delete/substitute) always share a variant obtained by <= 2 deletions
from each, so the deletion index finds every neighbour at distance <= 2 exactly; anything not found is reported as 3 (= '>= 3').
nearest_exact is the brute-force check. Distance 0 cannot occur (generated sentences are new)."""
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
    t = tuple(t)
    cand = set()
    for v in dels(t, 2):
        cand |= idx.get(v, set())
    return min(min((lev(t, x) for x in cand), default=3), 3)


def nearest_exact(t, seen):
    """brute force (checks the index version in the tests): min over all training sentences, capped at 3, pruned by length."""
    t = tuple(t)
    best = 3
    for x in seen:
        if abs(len(x) - len(t)) < best:
            best = min(best, lev(t, x))
    return best

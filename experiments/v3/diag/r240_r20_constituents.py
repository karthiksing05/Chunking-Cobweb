"""R20 failure diagnosis (registry: "R20 failure diagnosis", 2026-12-03).  Are the learner's rule units (K nodes in R20-content derivations)
constituents of grammar 2?  Analysis of existing dumps only.  Gold brackets only score: a generated syntactically consistent sentence takes the
gold bracketing shared by all corpus sentences with its POS pattern.
Output: experiments/v3/results/story_gen/r240/r20/constituents.txt / .json"""
import json
import random
import sys
from collections import Counter, defaultdict
from statistics import mean, stdev

sys.path.insert(0, "experiments/v3/diag")
import r234_grammar2 as G2  # noqa: E402

TAG = G2.G.TAG if hasattr(G2, "G") and hasattr(G2.G, "TAG") else None
import r240_recover as R  # noqa: E402

TAG = R.TAG["g2"]
OUT = "experiments/v3/results/story_gen/r240/r20/"
SEEDS = [433, 439, 443, 449, 457, 461]
ARM = "h:content:16:0"
PREP = {"with", "at"}


def parse_der(s):
    """'K1[3y](C2[2w]:the C3[3w]:dog)' -> nested ('K', [children]) / ('C', word)."""
    i = 0

    def node():
        nonlocal i
        j = i
        while s[i] not in "(:{":
            i += 1
        head = s[j:i]
        if s[i] == "{":  # a concept slot expanded into a chunk: C..{K..(..)} -> the chunk node
            i += 1
            inner = node()
            assert s[i] == "}", s[i:i + 20]
            i += 1
            return inner
        if s[i] == ":":
            i += 1
            k = i
            while i < len(s) and s[i] not in " )":
                i += 1
            return ("C", s[k:i])
        i += 1  # '('
        kids = []
        while True:
            while s[i] == " ":
                i += 1
            if s[i] == ")":
                i += 1
                return (head, kids)
            kids.append(node())

    return node()


def spans(tree):
    """K-node spans (start, end) and the word list."""
    out, words = [], []

    def go(t):
        if t[0] == "C":
            words.append(t[1])
            return
        a = len(words)
        for k in t[1]:
            go(k)
        out.append((a, len(words)))

    go(tree)
    return out, words


def keep(sp, n):
    return {(a, b) for a, b in sp if b - a >= 2 and not (a == 0 and b == n)}


def rand_tree(a, b, rng, out):
    if b - a < 2:
        return
    out.append((a, b))
    m = rng.randint(a + 1, b - 1)
    rand_tree(a, m, rng, out)
    rand_tree(m, b, rng, out)


def ctype(t, a, b):
    w0 = t[a]
    tg = TAG.get(w0, "?")
    if w0 in PREP or tg == "IN":
        return "PP"
    if w0 == "that":
        return "RC"
    if tg == "VB":
        return "VP"
    if tg in ("DT",):
        seg = t[a:b]
        if "that" in seg:
            return "NP+RC"
        if "with" in seg:
            return "NP+with"
        return "NP"
    return "other(%s)" % tg


def pr(pred, gold):
    tp = len(pred & gold)
    return tp, len(pred), len(gold)


res = {}
for s in SEEDS:
    corp = G2.load_corpus_full(s, 1000)
    train = [tuple(x) for x, _ in corp["train"][:1000]]
    tr_pat = {tuple(TAG.get(w, "?") for w in t) for t in train}
    # pattern -> gold bracketing (only if unique across all corpus sentences of that pattern)
    pg = defaultdict(set)
    for t in corp["all_sents"]:
        t = tuple(t)
        try:
            g = frozenset(G2.gold(t))
        except KeyError:
            continue
        pg[tuple(TAG.get(w, "?") for w in t)].add(g)
    pg = {p: next(iter(g)) for p, g in pg.items() if len(g) == 1}
    d = json.load(open(OUT + "r20_test_g2_s%d_n1000.json" % s, encoding="utf-8"))
    log = d["sent_log"][ARM]
    lab = dict((x, y) for x, y in d["conds"][ARM]["sentences"])
    rng = random.Random(s)
    agg = {k: [0, 0, 0] for k in ("K", "left", "right", "random")}
    by_type = defaultdict(lambda: [0, 0])
    k_type = Counter()
    n_used = 0
    non_new, non_old = Counter(), Counter()
    newstruct_syn = 0
    for sent, info in log.items():
        t = tuple(sent.split())
        pat = tuple(TAG.get(w, "?") for w in t)
        lb = lab.get(sent)
        if lb is None:
            continue
        if lb == "non":
            det = G2.judge(list(t))[1]
            (non_new if pat not in tr_pat else non_old)[det] += 1
            continue
        if pat not in tr_pat:
            newstruct_syn += 1
        if pat not in pg:
            continue
        gold = set(pg[pat])
        n = len(t)
        sp, words = spans(parse_der(info["der"]))
        assert tuple(words) == t, (words, t)
        K = keep(sp, n)
        left = keep([(0, b) for b in range(2, n + 1)], n)
        right = keep([(a, n) for a in range(0, n - 1)], n)
        rr = []
        rand_tree(0, n, rng, rr)
        rnd = keep(rr, n)
        for nm, P in (("K", K), ("left", left), ("right", right), ("random", rnd)):
            x = pr(P, gold)
            for i in range(3):
                agg[nm][i] += x[i]
        for (a, b) in gold:
            ty = ctype(t, a, b)
            by_type[ty][1] += 1
            if (a, b) in K:
                by_type[ty][0] += 1
        for (a, b) in K - gold:
            k_type["non-constituent K starting %s, ending %s" % (TAG.get(t[a], "?"), TAG.get(t[b - 1], "?"))] += 1
        n_used += 1
    res[s] = {"n_sentences": n_used,
              "prec": {k: v[0] / max(v[1], 1) for k, v in agg.items()},
              "rec": {k: v[0] / max(v[2], 1) for k, v in agg.items()},
              "type_realized": {k: v[0] / max(v[1], 1) for k, v in by_type.items()},
              "type_n": {k: v[1] for k, v in by_type.items()},
              "nonconst_K": k_type.most_common(8),
              "non_newstruct": dict(non_new), "non_knownstruct": dict(non_old), "newstruct_syn_consistent": newstruct_syn}


def ms(v):
    return "%.3f +-%.3f" % (mean(v), stdev(v) / len(v) ** 0.5 * 2.571) if len(v) > 1 else "%.3f" % v[0]


L = ["R20 failure diagnosis: K-node constituency (g2 n=1000, R20-content, test seeds %s); spans len>=2 excl. whole sentence; mean +- t(5) 95%% half-width" % SEEDS,
     "sentences used per seed (syntactically consistent, pattern with unique gold): %s" % [res[s]["n_sentences"] for s in SEEDS], ""]
for nm in ("K", "left", "right", "random"):
    L.append("%-7s precision %s  recall %s" % (nm, ms([res[s]["prec"][nm] for s in SEEDS]), ms([res[s]["rec"][nm] for s in SEEDS])))
L.append("")
types = sorted({k for s in SEEDS for k in res[s]["type_n"]})
for ty in types:
    v = [res[s]["type_realized"][ty] for s in SEEDS if ty in res[s]["type_realized"]]
    L.append("gold %-10s realized as one K node: %s  (gold count/seed %.0f)" % (ty, ms(v), mean(res[s]["type_n"].get(ty, 0) for s in SEEDS)))
L.append("")
L.append("most common non-constituent K spans (seed %d): %s" % (SEEDS[0], res[SEEDS[0]]["nonconst_K"]))
nn, no = Counter(), Counter()
for s in SEEDS:
    nn.update(res[s]["non_newstruct"])
    no.update(res[s]["non_knownstruct"])
L.append("judge detail, new-structure non (summed over seeds): %s" % nn.most_common())
L.append("judge detail, known-structure non (summed over seeds): %s" % no.most_common())
L.append("new-structure syntactically consistent sentences per seed: %s" % [res[s]["newstruct_syn_consistent"] for s in SEEDS])
open(OUT + "constituents.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
json.dump(res, open(OUT + "constituents.json", "w", encoding="utf-8"), indent=1, default=str)
print("\n".join(L))

"""R22b driver = r240_r22.py plus arm permpos (X-permPOS, trellis3_r240j).  Round 240 R4 driver = r230_story.py plus a configurable maximum sentence length for the causal word generator (env R240_MAXLEN, default 8):
the two hard-coded limits of t3_story.py gen() (`while not done and len(out) <= 8`, `3 <= len(out) <= 8`) are replaced, each asserted to match exactly once.
Original docstring: Round 230 driver: r223_story.py (Trellis3R223: emission / gate level, context level, reach) on the controlled grammar of r230_grammar.py.
Only the data block of t3_story.py (the TinyStories reading and the gold tags) is replaced, by r230_grammar.load_corpus; nltk.pos_tag is the lexicon's tag.
Usage: r230_story.py <the same arguments as r223_story.py / t3_story.py>.  The learner, the dials and the generator are r223's, unchanged.
Env R214_WORDTREE=<out.json> (no learning): the word tree's class names at each level (r214's dump)."""
import json
import os
import sys

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r214_story as R  # noqa: E402
import r223_story as R3  # noqa: E402
import r230_grammar as G  # noqa: E402
from trellis2.trellis3_r223 import Trellis3R223  # noqa: E402

if os.environ.get("R233_GRAMMAR") == "g2":     # r235: the second grammar (r234_grammar2: with / that / at); default (unset) = grammar 1
    import types as _types
    import r234_grammar2 as _G2  # noqa: E402
    G = _types.SimpleNamespace(load_corpus=_G2.load_corpus_full, install_nltk_stub=_G2.install_nltk_stub)
R.Trellis3R214 = Trellis3R223
# R22: the learner by arm (env R22_ARM base | fc | perm | id | cat; R22_M = frame_m for fc / perm, "inf" allowed)
from trellis2.trellis3_r233 import Trellis3R233
from trellis2.trellis3_r240i import Trellis3R240i
from trellis2.trellis3_r240j import Trellis3R240j
import r230_grammar as _GT1
import r234_grammar2 as _GT2
_TAG = _GT2.TAG if os.environ.get("R233_GRAMMAR") == "g2" else _GT1.TAG   # gold tags: shape ONLY the X-permPOS permutation
_KW = {"parse_min_bits": 0}
_ARM, _M = os.environ.get("R22_ARM", "base"), float(os.environ.get("R22_M", "1"))


class _R233(Trellis3R233):
    def __init__(self, *a, **k):
        k = dict(k)
        if _ARM == "id":
            k["word_cc"] = True
        elif _ARM == "cat":
            k["word_cc"] = "cat"
        super().__init__(*a, **{**_KW, **k})


class _R22(Trellis3R240i):
    def __init__(self, *a, **k):
        k = dict(k)
        k["word_cc"] = "frame"
        super().__init__(*a, **{**_KW, **k}, frame_m=_M, frame_perm=(_ARM == "perm"))


class _R22J(Trellis3R240j):
    def __init__(self, *a, **k):
        k = dict(k)
        k["word_cc"] = "frame"
        super().__init__(*a, **{**_KW, **k}, frame_m=_M, frame_tag=_TAG)


_LCLS = _R22J if _ARM == "permpos" else (_R22 if _ARM in ("fc", "perm") else _R233)
R.Trellis3R214 = _LCLS
Trellis3R223 = _LCLS
A0 = "# stories as lists of sentences (as read_sentences splits them)"
A1 = "uni, pair, n_sent = Counter(), Counter(), 0"
INJECT = ("_G230 = _r230.load_corpus(seed, n)\n"
          "all_sents, vocab, keep, train, seen, val, lm_held, pairs, held, corpus, gold, patterns, by_tag, CONTENT = (_G230[k_] for k_ in "
          "('all_sents', 'vocab', 'keep', 'train', 'seen', 'val', 'lm_held', 'pairs', 'held', 'corpus', 'gold', 'patterns', 'by_tag', 'CONTENT'))\n"
          "k = 0\n")

def _vmeasure(cl, lab):
    """V-measure (beta 1) of the clustering cl against labels lab (dicts word -> value over the same words)."""
    import math
    from collections import Counter
    ws = list(cl)
    n = len(ws)
    if n == 0:
        return None
    H = lambda c: -sum(v / n * math.log(v / n) for v in c.values() if v)
    hc, hk = H(Counter(lab[w] for w in ws)), H(Counter(cl[w] for w in ws))
    ck, kk = Counter(cl[w] for w in ws), Counter(lab[w] for w in ws)
    joint = Counter((lab[w], cl[w]) for w in ws)
    h_c_k = -sum(v / n * math.log(v / ck[k]) for (c, k), v in joint.items())
    h_k_c = -sum(v / n * math.log(v / kk[c]) for (c, k), v in joint.items())
    hom = 1.0 if hc == 0 else 1 - h_c_k / hc
    com = 1.0 if hk == 0 else 1 - h_k_c / hk
    return {"homogeneity": hom, "completeness": com, "v": 0.0 if hom + com == 0 else 2 * hom * com / (hom + com)}


def _r22_stats(L, EXP, train, seed, n, learn_s):
    """After learning, before generation: class statistics (FC / X-perm), mechanism (gold only scores), stale share, index bytes."""
    import r230_grammar as _G1
    import r234_grammar2 as _G2
    from collections import Counter
    from trellis2.trellis3 import FILL
    out_dir = os.environ.get("R22_STATS_DIR")
    if not out_dir:
        return
    os.makedirs(out_dir, exist_ok=True)
    g2 = os.environ.get("R233_GRAMMAR") == "g2"
    syncat = (lambda w: ("func", w) if w in _G2._FUNC else _G1.syncat(w)) if g2 else _G1.syncat
    def _sem1(w):
        try:
            return _G1.semtype(w)
        except KeyError:                # g2 function words (with / at / that) are not in the lexicon
            return None
    toks = Counter(w for s_, _ in train for w in s_)
    res = {"arm": _ARM, "m": _M, "seed": seed, "n": n, "learn_s": learn_s, "records": len(L.records), "types": len(toks)}
    if getattr(L, "frame_mode", False):
        fs = L.frame_stats()
        part, fval = fs.pop("partition"), fs.pop("fval")
        res.update(fs)
        res["fval"] = fval
        grp = {w: (fval[w] if fval[w] is not None else "single:" + w) for w in toks}   # the facet partition (singletons own cluster)
        typed = {w: grp[w] for w in toks if fval[w] is not None}
        sem = {w: _sem1(w) for w in toks if _sem1(w) is not None}
        res["coverage_tokens"] = sum(v for w, v in toks.items() if fval[w] is not None) / sum(toks.values())
        res["typed_types"], res["classes"] = len(typed), len(set(typed.values()))
        res["largest_class"] = max(Counter(typed.values()).values()) if typed else 0
        res["vm_sem_all"] = _vmeasure({w: grp[w] for w in sem}, sem)
        res["vm_syn_all"] = _vmeasure(grp, {w: syncat(w) for w in toks})
        res["vm_sem_typed"] = _vmeasure({w: typed[w] for w in typed if w in sem}, sem)
        res["vm_syn_typed"] = _vmeasure(typed, {w: syncat(w) for w in typed})
        res["partition"] = part
    # mechanism: same-semtype share of the fillers under the occurrence leaf's parent / grandparent (content words)
    mech = {1: [0.0, 0], 2: [0.0, 0]}
    pcache = {}
    for e in L.records:
        if e.token is None or e.leaf is None or e.span[1] - e.span[0] != 1:
            continue
        st = _sem1(e.token)
        if st is None:
            continue
        anc = L.ctx.ancestors(e.leaf)
        for d in (1, 2):
            if len(anc) <= d:
                continue
            node = anc[d]
            tab = pcache.get(node.id)
            if tab is None:
                tab = pcache[node.id] = {}
                for k, c in L.ctx.passive(node, FILL).items():
                    if isinstance(k, tuple) and k and k[0] == "w" and c > 0:
                        tab[k[1]] = tab.get(k[1], 0.0) + c
            tot = sum(tab.values())
            if tot <= 0:
                continue
            same = sum(c for w, c in tab.items() if _sem1(w) == st)
            mech[d][0] += same / tot
            mech[d][1] += 1
    res["mech_parent"] = mech[1][0] / mech[1][1] if mech[1][1] else None
    res["mech_grandparent"] = mech[2][0] / mech[2][1] if mech[2][1] else None
    res["mech_n"] = [mech[1][1], mech[2][1]]
    with open(os.path.join(out_dir, "r22_stats.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh)
    print(json.dumps({k: v for k, v in res.items() if k not in ("partition", "fval")}), flush=True)


if __name__ == "__main__":
    src = R.patch(open(R.SRC, encoding="utf-8").read())
    assert src.count(A0) == 1 and src.count(A1) == 1
    i0, i1 = src.index(A0), src.index(A1)
    src = src[:i0] + INJECT + src[i1:]
    B0 = "ret_c, _ = cross(P, ret)"
    assert src.count(B0) == 1
    src = src.replace(B0, B0 + "\nret_c = rand_c if ret_c is None else ret_c      # r230: sentences are independent, no stored next sentences")
    T0 = 'L.generate_tree(g_rng, index=ix, fill_name=FILL, **({"after": p} if cond else {}), **{"choose": "leaf", **arm})'
    if src.count(T0) == 1:    # r233: an arm may set fill_name (False = fill a part from its concept's counts alone); default unchanged
        src = src.replace(T0, 'L.generate_tree(g_rng, index=ix, fill_name=arm.get("fill_name", FILL), **({"after": p} if cond else {}), '
                              '**{"choose": "leaf", **{k_: v_ for k_, v_ in arm.items() if k_ != "fill_name"}})')
    # r237: arm {"slot": "lift" | "leaf" | "root"}: one part of a stored sentence's tree replaced by the same-side part of another composite (r237_slot.py)
    P0 = '    causal = arm.pop("causal", None)       # left to right from the context tree (see below)\n'
    P1 = "    elif chart is not None:\n"
    P2 = "\n    ok = [(p, g) for p, g in zip(PP, G) if g]\n"
    assert src.count(P0) == 1 and src.count(P1) == 1 and src.count(P2) == 1
    src = src.replace(P0, P0 + '    slot = arm.pop("slot", None)           # r237: slot replacement\n')
    src = src.replace(P1, "    elif slot is not None:\n        import r237_slot as _S237\n"
                          "        gen = _S237.make(L, seen, g_rng, slot, yield_of)\n        arm[\"slot\"] = slot\n" + P1)
    src = src.replace(P2, "\n    if slot is not None:\n        _S237.report(gen, tag, seed, n, slot)" + P2)
    H0 = 'if os.environ.get("STORY_R204_REPLAY"):'
    assert src.count(H0) == 1
    src = src.replace(H0, "_r22_stats(L, EXP, train, seed, n, learn_s)\n" + H0)
    MAXL = int(os.environ.get("R240_MAXLEN", "8"))
    for o_, n_ in (("                while not done and len(out) <= 8:\n", "                while not done and len(out) <= %d:\n" % MAXL),
                   ("                if done and 3 <= len(out) <= 8 and not (new_ and tuple(out) in seen):", "                if done and 3 <= len(out) <= %d and not (new_ and tuple(out) in seen):" % MAXL)):
        assert src.count(o_) == 1, ("length anchor", o_)
        src = src.replace(o_, n_)
    G.install_nltk_stub()
    sys.argv = [R.SRC] + sys.argv[1:]
    g = {"__name__": "__main__", "__file__": R.SRC, "_R214": Trellis3R223, "_r214_start": R3._start, "_r214_end": R3._end,
         "_r214_levels": R._r214_levels, "_r214_wordmap": R._r214_wordmap, "_r214_make": R._r214_make, "_r230": G, "_r22_stats": _r22_stats}
    exec(compile(src, R.SRC, "exec"), g)

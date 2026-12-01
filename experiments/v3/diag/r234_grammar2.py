"""Round 234: a second, harder controlled grammar for the parse study (gold trees known exactly).
Same lexicon, agreement and selectional restrictions as r230_grammar, plus three constructions that break "bracket the subject, then
branch right":
  NP  -> Det (Adj) N [ "with" Det (Adj) N ]             noun modifier; "with" always attaches to the noun phrase   (p = .2)
  NP_subj -> NP [ "that" VP_rc ]                          subject relative clause, verb agrees with the head noun      (p = .3)
  VP  -> V-frame as r230, then [ "at" Det (Adj) N_place ] verb adverbial; "at" always attaches to the verb phrase   (p = .25)
Each preposition attaches one way only, so the tree is a function of the string. Sentences of 3 to 14 words.
Gold constituents (multi-word, below the sentence): every NP (with its modifier and relative clause), every PP ("with"/"at"/"to"/"in"
phrase), the relative clause, every VP (main and relative). The flat Det (Adj) N has no internal bracket; a VP with an object and an
adverbial has no bracket between them (either binarisation is right), so neither is scored.
load_corpus(seed, n) and gold(s) mirror r230_grammar / r233_goldparse; selected by env R233_GRAMMAR=g2 in the r233 parse scripts."""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r230_grammar as G  # noqa: E402

TAG = dict(G.TAG, **{"with": "IN", "at": "IN", "that": "WDT"})
_GOLD = {}


def _np(types, rng, num=None, mod=True):
    """tokens, number, spans (relative to start) of a noun phrase; mod allows a 'with' modifier."""
    toks, num = G._np(types, rng, num)
    spans = []
    if mod and rng.random() < 0.2:
        pp, _ = G._np({"object", "animal", "food"}, rng)
        start = len(toks)
        if start >= 2:
            spans += [(0, start)]                      # the head NP inside NP -> NP PP
        toks = toks + ["with"] + pp
        spans += [(start, len(toks))]                  # PP
        if len(pp) >= 2:
            spans += [(start + 1, len(toks))]          # its NP
        spans += [(0, len(toks))]                      # the modified NP
    elif len(toks) >= 2:
        spans += [(0, len(toks))]
    return toks, num, spans


def _vp(v, num, rng, rc=False):
    """tokens, spans (relative) of a verb phrase headed by verb v with number num."""
    sg, fr, subj, obj, prep = G.VERBS[v]
    toks = [sg if num == "sg" else v]
    spans = []
    if fr == "vt":
        o, _, sp = _np(obj, rng, mod=not rc)
        spans += [(1 + a, 1 + b) for a, b in sp]
        toks += o
    elif fr == "vpp":
        o, _, sp = _np(obj, rng, mod=not rc)
        spans += [(2 + a, 2 + b) for a, b in sp]
        toks += [prep] + o
        spans += [(1, len(toks))]                      # PP
    if not rc and rng.random() < 0.25:
        p, _, sp = _np({"place"}, rng, mod=False)
        start = len(toks)
        toks += ["at"] + p
        spans += [(start + 1 + a, start + 1 + b) for a, b in sp] + [(start, len(toks))]
    if len(toks) >= 2:
        spans += [(0, len(toks))]                      # VP
    return toks, spans


def _verb(fr_w, subj_ok, rng):
    while True:
        fr = rng.choices(["vi", "vt", "vpp"], weights=fr_w)[0]
        cands = [k for k, x in G.VERBS.items() if x[1] == fr and subj_ok(x[2])]
        if cands:
            return G._zipf(cands, rng, 0.4)


def sample_sentence(rng):
    """(tokens, gold span set)."""
    while True:
        v = _verb([0.25, 0.5, 0.25], lambda s: True, rng)
        sg, fr, subj, obj, prep = G.VERBS[v]
        sub, num, ssp = _np(subj, rng)
        spans = list(ssp)
        if "with" not in sub and rng.random() < 0.3:
            # relative clause on the subject: its verb must accept the head noun's type
            head = G.LEX[sub[-1]] if sub[-1] in G.LEX else None
            hty = head[1] if head else None
            rv = _verb([0.3, 0.5, 0.2], lambda s: hty in s, rng)
            if rv != v:
                rtoks, rsp = _vp(rv, num, rng, rc=True)
                start = len(sub)
                sub = sub + ["that"] + rtoks
                spans += [(start + 1 + a, start + 1 + b) for a, b in rsp] + [(start, len(sub)), (0, len(sub))]
        vtoks, vsp = _vp(v, num, rng)
        off = len(sub)
        toks = sub + vtoks
        spans += [(off + a, off + b) for a, b in vsp]
        if 3 <= len(toks) <= 14:
            g = {(a, b) for a, b in spans if 2 <= b - a < len(toks)}
            return toks, g


def load_corpus(seed, n, n_max=4000):
    rng = random.Random(1000 + seed)
    stream = [sample_sentence(rng) for _ in range(max(n, n_max))]
    r2 = random.Random(2000 + seed)
    held = [sample_sentence(r2) for _ in range(1500)]
    for s, g in stream + held:
        prev = _GOLD.setdefault(tuple(s), g)
        assert prev == g, ("ambiguous gold", s)
    return {"train": [(s, False) for s, _ in stream[:n]], "held": [s for s, _ in held]}


def gold(s):
    return _GOLD[tuple(s)]


# ----------------------------------------------------------------------------------------------- r235: exact judge, head pairs, full corpus
_FUNC = {"with", "at", "that"}
_WITH_TYPES = {"object", "animal", "food"}          # types of the noun inside a "with" modifier (as sample_sentence)


def _base(w):
    return w[:-1] if G.LEX[w][2] == "pl" and w.endswith("s") else w


def _pnp(t, i, mod):
    """Noun phrase Det (Adj) N [with Det (Adj) N] at i.  -> (head word, adj, with (word, adj) or None, next i) or None."""
    r = G._parse_np(t, i)
    if r is None:
        return None
    n, adj, j = r
    head = (t[j - 1], adj)
    wth = None
    if mod and j < len(t) and t[j] == "with":
        r2 = G._parse_np(t, j + 1)
        if r2 is None:
            return None
        _, a2, j2 = r2
        wth = (t[j2 - 1], a2)
        j = j2
    return head, wth, j


def parse(toks):
    """('ok', structure) or ('non', reason).  Derivability under grammar 2 incl. agreement, verb frames and 3 <= length <= 14
    (the sampler's support; the sampler's rule that a relative-clause verb differs from the main verb is NOT required)."""
    t = list(toks)
    if not 3 <= len(t) <= 14:
        return "non", "length"
    if any(w not in G.LEX and w not in _FUNC for w in t):
        return "non", "unknown word"
    L = G.LEX
    r = _pnp(t, 0, True)
    if r is None:
        return "non", "subject NP"
    subj, swith, i = r
    num = L[subj[0]][2]
    st = {"subj": subj, "swith": swith, "rc": None, "obj": None, "owith": None, "at": None}
    if i < len(t) and t[i] == "that":
        if swith is not None:
            return "non", "relative clause after modified subject"
        i += 1
        if i >= len(t) or L.get(t[i], ("",))[0] != "v":
            return "non", "rc verb"
        rv = L[t[i]]
        if rv[2] != num:
            return "non", "rc agreement"
        _, fr, _, _, prep = G.VERBS[rv[1]]
        i += 1
        robj = None
        if fr != "vi":
            if fr == "vpp":
                if i >= len(t) or t[i] != prep:
                    return "non", "rc preposition"
                i += 1
            r = _pnp(t, i, False)
            if r is None:
                return "non", "rc object NP"
            robj, _, i = r
        st["rc"] = (rv[1], robj)
    if i >= len(t) or L.get(t[i], ("",))[0] != "v":
        return "non", "verb"
    ve = L[t[i]]
    if ve[2] != num:
        return "non", "agreement"
    _, fr, _, _, prep = G.VERBS[ve[1]]
    st["verb"] = ve[1]
    i += 1
    if fr != "vi":
        if fr == "vpp":
            if i >= len(t) or t[i] != prep:
                return "non", "preposition"
            i += 1
        r = _pnp(t, i, True)
        if r is None:
            return "non", "object NP"
        st["obj"], st["owith"], i = r
    if i < len(t) and t[i] == "at":
        r = _pnp(t, i + 1, False)
        if r is None:
            return "non", "at NP"
        st["at"], _, i = r
    if i != len(t):
        return "non", "trailing"
    return "ok", st


def judge(toks):
    """('sem' | 'syn' | 'non', detail): grammatical = parse() succeeds; meaningful = also every selectional restriction holds (main and
    relative-clause verb vs subject / object type, adjective vs noun type, with-noun in object/animal/food, at-noun a place)."""
    ok, st = parse(toks)
    if ok == "non":
        return "non", st
    L = G.LEX
    ty = lambda w: L[w][1]
    why = []
    v = G.VERBS[st["verb"]]
    if ty(st["subj"][0]) not in v[2]:
        why.append("subject")
    if st["obj"] is not None and ty(st["obj"][0]) not in v[3]:
        why.append("object")
    if st["rc"] is not None:
        rv = G.VERBS[st["rc"][0]]
        if ty(st["subj"][0]) not in rv[2]:
            why.append("rc-subject")
        if st["rc"][1] is not None and ty(st["rc"][1][0]) not in rv[3]:
            why.append("rc-object")
    if st["swith"] and ty(st["swith"][0]) not in _WITH_TYPES or st["owith"] and ty(st["owith"][0]) not in _WITH_TYPES:
        why.append("with")
    if st["at"] is not None and ty(st["at"][0]) != "place":
        why.append("at")
    for key in ("subj", "swith", "obj", "owith", "at"):
        np_ = st[key]
        if np_ is not None and np_[1] is not None and ty(np_[0]) not in G.ADJ[np_[1]]:
            why.append("adjective")
    if st["rc"] is not None and st["rc"][1] is not None and st["rc"][1][1] is not None and ty(st["rc"][1][0]) not in G.ADJ[st["rc"][1][1]]:
        why.append("adjective")
    return ("syn", "+".join(why)) if why else ("sem", "")


def heads(toks):
    """Head pairs of a sentence that parses (None otherwise); nouns by base form, verbs by lemma:
    ('sv', subject noun, verb), ('vo', verb, object noun), ('an', adjective, noun) for every adjective in the sentence, plus the same
    ('sv', head noun, rc verb) / ('vo', rc verb, rc object) for the relative clause (the head noun is the rc verb's subject), plus
    ('wn', head noun, with-noun) for every 'with' modifier and ('at', verb, place noun) for the adverbial."""
    ok, st = parse(toks)
    if ok == "non":
        return None
    out = set()
    sb = _base(st["subj"][0])
    out.add(("sv", sb, st["verb"]))
    if st["obj"] is not None:
        out.add(("vo", st["verb"], _base(st["obj"][0])))
    for key in ("subj", "swith", "obj", "owith", "at"):
        np_ = st[key]
        if np_ is not None and np_[1] is not None:
            out.add(("an", np_[1], _base(np_[0])))
    if st["rc"] is not None:
        out.add(("sv", sb, st["rc"][0]))
        if st["rc"][1] is not None:
            out.add(("vo", st["rc"][0], _base(st["rc"][1][0])))
            if st["rc"][1][1] is not None:
                out.add(("an", st["rc"][1][1], _base(st["rc"][1][0])))
    if st["swith"] is not None:
        out.add(("wn", sb, _base(st["swith"][0])))
    if st["owith"] is not None:
        out.add(("wn", _base(st["obj"][0]), _base(st["owith"][0])))
    if st["at"] is not None:
        out.add(("at", st["verb"], _base(st["at"][0])))
    return out


def load_corpus_full(seed, n, n_max=4000):
    """r230_grammar.load_corpus's dict (everything t3_story.py's data block defines) from grammar 2; same streams as load_corpus."""
    from collections import Counter, defaultdict
    C = load_corpus(seed, n, n_max)
    train = [(list(s), False) for s, _ in C["train"]]
    r2 = random.Random(2000 + seed)
    held = [sample_sentence(r2)[0] for _ in range(1500)]
    pairs = [(sample_sentence(r2)[0], sample_sentence(r2)[0]) for _ in range(400)]
    val = [(sample_sentence(r2)[0], sample_sentence(r2)[0]) for _ in range(200)]
    lm_held = [sample_sentence(r2)[0] for _ in range(500)]
    all_sents = [sample_sentence(r2)[0] for _ in range(5000)]
    gold_ct = defaultdict(Counter)
    patterns = set()
    for s in all_sents:
        patterns.add(tuple(TAG[w] for w in s))
        for w in s:
            gold_ct[w][TAG[w]] += 1
    gold_ = {w: c.most_common(1)[0][0] for w, c in gold_ct.items()}
    by_tag = defaultdict(Counter)
    for s in all_sents:
        for w in s:
            if gold_.get(w) in {"NN", "VB", "JJ"}:
                by_tag[gold_[w]][w] += 1
    return dict(all_sents=all_sents, vocab=set(G.LEX) | _FUNC, keep=lambda s: True, train=train, seen={tuple(s) for s, _ in train}, val=val,
                lm_held=lm_held, pairs=pairs, held=held, corpus=all_sents, gold=gold_, patterns=patterns, by_tag=by_tag,
                CONTENT={"NN", "VB", "JJ"})


def install_nltk_stub():
    import nltk
    nltk.pos_tag = lambda toks, *a, **k: [(w, TAG.get(w, "NN")) for w in toks]


if __name__ == "__main__":
    rng = random.Random(0)
    from collections import Counter
    L = Counter()
    for i in range(12):
        s, g = sample_sentence(rng)
        print(" ".join(s), sorted(g))
    for _ in range(4000):
        s, g = sample_sentence(rng)
        L[len(s)] += 1
    print(sorted(L.items()))
    C = load_corpus(13, 4000)
    print("ok", len(C["train"]), len(C["held"]))

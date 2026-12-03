"""S01: Saffran (2001), J. Memory & Language 44:493-515, Exps 1 (adults) and 2 (children), TRELLIS simulation.
Binding design and criteria: docs/S01_PROTOCOL.md (written before any run other than a 2-participant smoke).
Learner = psych_segment.Trellis3Seg with the psych_segment CFG, default read (same as psych_rna13b).
Usage: psych_s01.py --group adult|child --arm full|conceptsoff|control [--n N] [--out DIR] [--check]
One JSON per participant: DIR/{group}_{arm}_p{i}.json.
"""
import argparse
import json
import os
import random
import sys
import time
from collections import Counter

sys.path.insert(0, "src")
sys.path.insert(0, os.path.join("experiments", "v3"))
from psych_rna13 import tp_scores  # noqa: E402
from psych_segment import CFG, Trellis3Seg  # noqa: E402

OUT = os.path.join("experiments", "v3", "results", "psych_s01")
N_HUMAN = {("adult", "full"): 29, ("adult", "conceptsoff"): 29, ("adult", "control"): 16,
           ("child", "full"): 26, ("child", "conceptsoff"): 26, ("child", "control"): 21}
BASE = {"adult": 5000, "child": 6000}
CTRL_BASE = {"adult": 7000, "child": 8000}

# Table 1 (p. 498, read from the page image)
CAT = {"A": "biff hep mib rud", "C": "cav lum neb sig", "D": "klor pell", "E": "jux vot", "F": "dupp loke", "G": "tiz pilk"}
W2C = {w: c for c, ws in CAT.items() for w in ws.split()}

# Appendix 1 exposure sentences (pp. 511-512, read from the page images); 50 sentences, 14 types
EXPOSURE = """biff jux|hep vot|mib jux|rud vot
mib klor jux
hep sig dupp|mib neb loke
biff pell neb dupp|rud klor cav loke|biff klor lum loke|rud pell sig dupp|hep klor neb loke|hep pell sig dupp|mib pell cav loke
biff cav pilk dupp|rud neb pilk loke
hep klor lum tiz loke|rud pell sig pilk dupp|biff klor sig pilk loke|mib pell neb tiz dupp|hep pell cav pilk loke|mib klor neb pilk dupp
rud jux lum|biff vot sig|mib jux sig|hep vot lum
hep jux neb tiz|mib vot cav pilk|biff jux neb tiz
rud pell vot lum
mib pell vot neb tiz
hep sig loke neb|mib neb dupp lum|hep sig loke cav|hep sig dupp sig
biff sig dupp neb tiz|rud lum loke cav pilk|biff cav dupp neb pilk|rud sig loke cav tiz
biff pell lum dupp cav|hep klor sig loke neb|hep pell lum loke cav|mib klor cav dupp neb|rud pell cav loke lum|mib klor neb loke sig
mib neb tiz loke sig|rud cav pilk dupp lum|biff neb pilk dupp cav|hep lum tiz loke cav|rud neb tiz dupp lum"""
SENTS = [s.split() for line in EXPOSURE.split("\n") for s in line.split("|")]

# Rule Tests One / Two (p. 512): per rule, 4 pairs: (grammatical, ungrammatical)
_R = {
    (1, 1): [("mib sig dupp", "sig dupp"), ("biff lum loke sig tiz", "lum loke sig tiz"), ("hep jux lum", "jux lum"), ("rud lum tiz loke", "lum tiz loke")],
    (1, 2): [("hep cav loke", "cav loke"), ("biff lum dupp cav pilk", "lum dupp cav pilk"), ("mib vot neb", "vot neb"), ("rud sig tiz dupp", "sig tiz dupp")],
    (2, 1): [("rud sig dupp", "hep rud sig dupp"), ("mib pell jux cav", "mib biff pell jux cav"), ("biff vot", "biff rud vot"), ("hep cav dupp sig", "rud hep cav dupp sig")],
    (2, 2): [("rud neb loke", "hep rud neb loke"), ("mib klor vot cav", "mib biff klor vot cav"), ("hep jux", "hep rud jux"), ("biff lum loke sig", "rud biff lum loke sig")],
    (3, 1): [("hep jux", "hep cav tiz jux"), ("biff vot neb", "biff sig pilk vot neb"), ("rud klor jux", "rud klor lum jux"), ("mib pell vot sig", "mib pell neb vot sig")],
    (3, 2): [("rud jux", "rud cav pilk jux"), ("biff jux sig", "biff lum tiz jux sig"), ("hep pell vot", "hep pell lum vot"), ("mib klor vot cav", "mib klor neb vot cav")],
    (4, 1): [("hep klor jux cav", "klor jux cav"), ("biff pell lum loke", "pell lum loke"), ("rud pell neb dupp sig", "pell neb dupp sig"), ("mib klor vot neb", "klor vot neb")],
    (4, 2): [("mib klor vot cav", "klor vot cav"), ("biff pell neb loke", "pell neb loke"), ("hep klor sig dupp cav", "klor sig dupp cav"), ("rud pell jux neb", "pell jux neb")],
    (5, 1): [("mib pell sig loke", "mib pell loke"), ("rud pell lum loke cav", "rud pell loke cav"), ("biff neb dupp", "biff dupp"), ("hep cav dupp lum", "hep dupp lum")],
    (5, 2): [("hep cav pilk dupp", "hep pilk dupp"), ("biff sig tiz loke", "biff tiz loke"), ("rud jux neb tiz", "rud jux tiz"), ("mib neb pilk dupp lum", "mib pilk dupp lum")],
    (6, 1): [("biff cav tiz dupp", "biff tiz dupp"), ("hep sig pilk loke", "hep pilk loke"), ("mib vot cav tiz", "mib vot tiz"), ("rud neb pilk loke cav", "rud pilk loke cav")],
    (6, 2): [("rud pell cav loke", "rud pell loke"), ("mib klor lum dupp sig", "mib klor dupp sig"), ("biff lum loke", "biff loke"), ("hep cav loke neb", "hep loke neb")],
}
RULE_TESTS = {t: [(r, g.split(), b.split()) for r in range(1, 7) for g, b in _R[(r, t)]] for t in (1, 2)}

# Fragment Test (pp. 512-513): (phrase type, foil type, phrase fragment, boundary-spanning fragment)
_F = {
    ("A", "AC"): [("biff klor", "biff cav"), ("rud pell", "rud neb"), ("mib pell", "mib neb"), ("hep klor", "hep sig")],
    ("A", "DC"): [("hep klor", "klor sig"), ("hep pell", "pell lum"), ("rud klor", "klor cav"), ("biff pell", "pell neb")],
    ("B", "GFC"): [("sig pilk loke", "pilk loke neb"), ("lum tiz dupp", "tiz dupp cav"), ("cav pilk dupp", "pilk dupp lum"), ("lum tiz loke", "tiz loke neb")],
    ("B", "DCG"): [("neb tiz dupp", "klor neb tiz"), ("cav pilk loke", "pell cav pilk"), ("neb pilk dupp", "klor neb pilk"), ("lum tiz loke", "klor lum tiz")],
    ("C", "DC"): [("lum tiz", "klor lum"), ("neb tiz", "pell neb"), ("sig pilk", "klor sig"), ("neb pilk", "klor neb")],
    ("C", "FC"): [("sig tiz", "loke sig"), ("neb tiz", "dupp neb"), ("cav pilk", "loke cav"), ("sig pilk", "dupp sig")],
}
FRAG = [(p, f, g.split(), b.split()) for (p, f), L in _F.items() for g, b in L]


def accepts(t):
    """Acceptor for rewrite rules (1): S -> AP BP (CP); AP -> A (D); CP -> C (G); BP -> CP F | E."""
    c = "".join(W2C[w] for w in t)
    for ap in ("A", "AD"):
        for bp in ("E", "CF", "CGF"):
            for cp in ("", "C", "CG"):
                if c == ap + bp + cp:
                    return True
    return False


def design_checks():
    assert len(SENTS) == 50 and len({tuple(s) for s in SENTS}) == 50
    assert all(accepts(s) for s in SENTS), "exposure sentence not accepted by the grammar"
    types = {"".join(W2C[w] for w in s) for s in SENTS}
    assert len(types) == 14 and all(len(s) <= 5 for s in SENTS), types
    for t in (1, 2):
        assert len(RULE_TESTS[t]) == 24
        for r, g, b in RULE_TESTS[t]:
            assert accepts(g) and not accepts(b), (t, r, g, b)
    assert len(FRAG) == 24
    for p, f, g, b in FRAG:           # phrase fragment category pattern / foil pattern as printed
        assert "".join(W2C[w] for w in g) == {"A": "AD", "B": "CGF", "C": "CG"}[p], (p, g)
        assert "".join(W2C[w] for w in b) == f, (p, f, b)
    for t in (1, 2):
        for r in range(1, 7):
            assert sum(1 for rr, _, _ in RULE_TESTS[t] if rr == r) == 4


def frag_freq_diag():
    """Report-only: how often phrase / foil fragments occur in the 50-sentence set (word-sequence counts)."""
    def cnt(frag):
        n = len(frag)
        return sum(1 for s in SENTS for i in range(len(s) - n + 1) if s[i:i + n] == frag)
    out = {}
    for p in "ABC":
        gs = [cnt(g) for pp, f, g, b in FRAG if pp == p]
        bs = [cnt(b) for pp, f, g, b in FRAG if pp == p]
        out[p] = (sum(gs) / len(gs), sum(bs) / len(bs))
    # word-pair frequency (the paper equates word pairs): mean over the adjacent pairs of each fragment
    for p in "ABC":
        gp = [cnt(g[i:i + 2]) for pp, f, g, b in FRAG if pp == p for i in range(len(g) - 1)]
        bp = [cnt(b[i:i + 2]) for pp, f, g, b in FRAG if pp == p for i in range(len(b) - 1)]
        out[p + "_pairs"] = (sum(gp) / len(gp), sum(bp) / len(bp))
    return out


def tp_b(stream, t):
    """TP with sentence-boundary transitions: mean of P(first|#), within-item P(b|a), and (when the item is a whole
    sentence; else not) -- here boundaries are used on the left only (legality of the first word) and on the right (last word) always."""
    c1, c2 = Counter(), Counter()
    for s in stream:
        q = ["#"] + s + ["#"]
        for a, b in zip(q, q[1:]):
            c1[a] += 1
            c2[(a, b)] += 1
    q = ["#"] + t + ["#"]
    return sum(c2[(a, b)] / c1[a] if c1[a] else 0.0 for a, b in zip(q, q[1:])) / (len(q) - 1)


def score_items(L, toks):
    cache = {}
    for t in toks:
        k = tuple(t)
        if k not in cache:
            n = len(t)
            spans = [tuple(t[a:b]) for a in range(n) for b in range(a + 2, n + 1)]
            sw = sum(L.S(x) for x in spans) / len(spans)
            L._quiet = True
            try:
                r = L.parse(list(t))
            finally:
                L._quiet = False
            cache[k] = (r["logZ"] / n, r["logZ"], sw)
    return cache


def run_tests(L, stream, which):
    """which: list of tests among 'rt1','rt2','frag'. Returns list of pair records with scores of both members."""
    pairs = []
    for name in which:
        if name in ("rt1", "rt2"):
            P = [(name, f"rule{r}", g, b) for r, g, b in RULE_TESTS[int(name[2])]]
        else:
            P = [("frag", f"{p}:{f}", g, b) for p, f, g, b in FRAG]
        pairs += P
    toks = [t for _, _, g, b in pairs for t in (g, b)]
    n0 = len(L.records) if L is not None else 0
    cache = score_items(L, toks)
    if L is not None:
        assert len(L.records) == n0, "scoring changed the learner state"
    tp = tp_scores(stream, [("x", t) for t in toks])
    out = []
    for j, (test, key, g, b) in enumerate(pairs):
        cg, cb = cache[tuple(g)], cache[tuple(b)]
        out.append({"test": test, "key": key, "good": " ".join(g), "bad": " ".join(b),
                    "logZ_tok": [cg[0], cb[0]], "logZ": [cg[1], cb[1]], "span_w": [cg[2], cb[2]],
                    "tp": [tp[2 * j], tp[2 * j + 1]],
                    "tpb": [tp_b(stream, g) if test != "frag" else tp[2 * j], tp_b(stream, b) if test != "frag" else tp[2 * j + 1]]})
    return out


def run_one(group, arm, i, outdir):
    t0 = time.time()
    seed = (CTRL_BASE if arm == "control" else BASE)[group] + i
    plays = 4 if group == "adult" else (3 if i < 15 else 4)       # tape plays per session (children: 15 x 3 = 21 min, 11 x 4)
    rng = random.Random(f"s01-{seed}")
    o1, o2 = list(SENTS), list(SENTS)
    rng.shuffle(o1), rng.shuffle(o2)
    tape = o1 + o2                                                  # the 100-sentence recording: two random orders of the 50
    kw = {"concepts_off": True, "concepts_off_parse": True} if arm == "conceptsoff" else {}
    L = Trellis3Seg(seed=seed, **CFG, **kw)
    pairs, stream = [], []
    if arm == "control":
        pairs = run_tests(L, stream, ["rt1", "rt2", "frag"])
    else:
        for sess in (1, 2):
            for _ in range(plays):
                for s in tape:
                    L.learn_buf(list(s))
                    stream.append(list(s))
            pairs += run_tests(L, stream, ["rt1"] if sess == 1 else ["rt2", "frag"])
    res = {"group": group, "arm": arm, "participant": i, "seed": seed, "plays_per_session": plays, "n_exposures": len(stream),
           "cfg": CFG, "pairs": pairs, "n_records": len(L.records), "time_s": time.time() - t0}
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, f"{group}_{arm}_p{i}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f)
    acc = {}
    for p in pairs:
        a, b = p["logZ_tok"]
        acc.setdefault(p["test"], []).append(1.0 if a > b else 0.5 if a == b else 0.0)
    print(json.dumps({"group": group, "arm": arm, "p": i, "n_exp": len(stream),
                      "pc_logZ_tok": {k: round(24 * sum(v) / len(v), 2) for k, v in acc.items()},
                      "n_records": res["n_records"], "time_s": round(res["time_s"], 1)}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, choices=["adult", "child"])
    ap.add_argument("--arm", default="full", choices=["full", "conceptsoff", "control"])
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    design_checks()
    if a.check:
        print("design checks passed; fragment frequency diag (phrase mean, foil mean):", frag_freq_diag())
        sys.exit(0)
    for i in range(a.n or N_HUMAN[(a.group, a.arm)]):
        run_one(a.group, a.arm, i, a.out)

"""R24 unit tests (before any scored run) -> results/story_gen/r240/r24/tests.json.  g2 seed 13, small streams."""
import json
import os
import sys

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r234_grammar2 as G2  # noqa: E402
from trellis2.trellis3 import FILL  # noqa: E402
from trellis2.trellis3_r233 import Trellis3R233  # noqa: E402
from trellis2.trellis3_r240s import Trellis3R240S  # noqa: E402

CFG = json.load(open("experiments/v3/results/story_gen/r214p01/cfg_w5.json"))
OUT = "experiments/v3/results/story_gen/r240/r24/tests.json"
train = [s for s, _ in G2.load_corpus_full(13, 125)["train"]][:125]


def sig(e):
    return (e.span, e.token, round(e.weight, 9), tuple(sorted((k, str(v)) for k, v in (e.ctx or {}).items())), e.rid,
            tuple((a, b, str(c), round(d, 9)) for a, b, c, d in e.pas))


def comm(L, a0, a1):
    return sorted(e.span for e in L.records[a0:a1] if any(p[1] == FILL and p[2][0] == "c" for p in e.pas))


res = {}
# 1. J == B on the first experience (records and committed trees)
B, J = Trellis3R233(seed=13, parse_min_bits=0, **CFG), Trellis3R240S(seed=13, parse_min_bits=0, junctions="on", **CFG)
B.learn(train[0], follows=False)
J.learn(train[0], follows=False)
res["J_eq_B_first_experience"] = {"records_equal": [sig(e) for e in B.records] == [sig(e) for e in J.records],
                                  "committed_equal": comm(B, 0, len(B.records)) == comm(J, 0, len(J.records)),
                                  "n_records": len(B.records), "junctions_stored": len(J.junctions), "n_tokens": len(train[0])}
# 2./3. scrambled and junction counts over the stream (J, N process the same stream)
J, N = Trellis3R240S(seed=13, parse_min_bits=0, junctions="on", **CFG), Trellis3R240S(seed=13, parse_min_bits=0, junctions="scrambled", **CFG)
bad = {"left_halves": 0, "right_multiset": 0, "derangement": 0, "count": 0, "partner_right": 0, "records_not_grown": 0}
nsame_full = 0
for s in train:
    r0 = (len(J.records), len(N.records))
    j0 = len(J.junctions), len(N.junctions)
    J.learn(s, follows=False)
    N.learn(s, follows=False)
    n = len(s)
    bad["count"] += not (len(J.junctions) - j0[0] == n and len(N.junctions) - j0[1] == n)
    (xj, _), (xn, perm) = J.last_junctions, N.last_junctions
    lk = [k for k in xj[0] if k[0] == "l"]
    rk = [k for k in xj[0] if k[0] == "r" and k[1:].isdigit()]
    bad["left_halves"] += not all(tuple(xj[i][k] for k in lk) == tuple(xn[i][k] for k in lk) for i in range(n))
    bad["right_multiset"] += not (sorted(tuple(x[k] for k in rk) for x in xj) == sorted(tuple(x[k] for k in rk) for x in xn))
    bad["derangement"] += not (sorted(perm) == list(range(n)) and all(perm[i] != i for i in range(n)))
    bad["partner_right"] += not all(tuple(xn[i][k] for k in rk) == tuple(xj[perm[i]][k] for k in rk) for i in range(n))
    nsame_full += sum(xj[i] == xn[i] for i in range(n))
    # junction records are not in self.records: records grow only by words + composites
    bad["records_not_grown"] += any(e.token == "" for e in J.records) or any(e.token == "" for e in N.records)
res["scrambled_and_counts"] = {"sentences": len(train), "violations": bad, "junctions_identical_to_unscrambled": nsame_full,
                               "junction_total": len(J.junctions), "tokens_total": sum(len(s) for s in train),
                               "min_len": min(len(s) for s in train)}
# 4. None arm byte-identical to Trellis3R233 on a small run
B, Z = Trellis3R233(seed=13, parse_min_bits=0, **CFG), Trellis3R240S(seed=13, parse_min_bits=0, junctions=None, **CFG)
ok = True
for s in train:
    B.learn(s, follows=False)
    Z.learn(s, follows=False)
res["None_eq_R233"] = {"records_equal": [sig(e) for e in B.records] == [sig(e) for e in Z.records], "n_records": len(B.records),
                       "ctx_root_count_equal": B.ctx.root.count == Z.ctx.root.count, "stats_equal": B.stats == Z.stats}
res["ctx_root_count"] = {"B": B.ctx.root.count, "J": J.ctx.root.count, "N": N.ctx.root.count}
res["all_pass"] = (res["J_eq_B_first_experience"]["records_equal"] and res["J_eq_B_first_experience"]["committed_equal"]
                   and res["J_eq_B_first_experience"]["junctions_stored"] == res["J_eq_B_first_experience"]["n_tokens"]
                   and not any(bad.values()) and res["None_eq_R233"]["records_equal"] and res["None_eq_R233"]["ctx_root_count_equal"]
                   and res["None_eq_R233"]["stats_equal"] and res["scrambled_and_counts"]["junction_total"] == res["scrambled_and_counts"]["tokens_total"])
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(res, open(OUT, "w"), indent=1)
print(json.dumps(res, indent=1))

"""R33 mechanism (report only): retrain a subset of R33 psych participants with the R32 wrapper (same seed, same stimulus order, same code path as
psych_g02.run_one up to the end of learning), then read the stored 3-word chunks: for each record spanning 3 words, the part-name (the element's context-tree
path, learner._ctx_path, read now) of its leftmost primitive (first-position word) and rightmost primitive (last-position word).  Unsupervised read; the gold
a/d identity (pel/vot/dak, rud/jic/tood) is used only to group counts.
usage: r240_r33_mech.py <cell> <out.json> i1 i2 ...   (participant indices)"""
import json, os, random, sys
from collections import defaultdict
sys.path.insert(0, "src")
sys.path.insert(0, os.path.join("experiments", "v3"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import psych_g02 as P  # noqa: E402
import r240_r32_arms as ARMS  # noqa: E402

cell, out = sys.argv[1], sys.argv[2]
idx = [int(x) for x in sys.argv[3:]]
P.design_checks()
Cls = ARMS.make_cls(cell, P.Trellis3Seg)
A, D = set(P.A_), set(P.B_)


def leftmost(e):
    while e.token is None:
        e = e.left
    return e


def rightmost(e):
    while e.token is None:
        e = e.right
    return e


res = []
for i in idx:
    k, lang = P.cell(1, i)
    rng = random.Random(f"g02-1-{i}")
    stream = [list(s) for s in P.strings(1, lang, k) for _ in range(P.iterations(1, k))]
    rng.shuffle(stream)
    L = Cls(seed=P.BASE[1] + i, **P.CFG)
    for s in stream:
        L.learn_buf(list(s))
    first, last, firstd1, lastd1, n3, used3 = defaultdict(set), defaultdict(set), defaultdict(set), defaultdict(set), 0, 0
    for r in L.records:
        if r.span[1] - r.span[0] != 3:
            continue
        n3 += 1
        used3 += (r.used > 0)
        f, l = leftmost(r), rightmost(r)
        if f.token in A:
            first[f.token].add(tuple(L._ctx_ids(f)))
            firstd1[f.token].add(tuple(L._ctx_ids(f))[:1])
        if l.token in D:
            last[l.token].add(tuple(L._ctx_ids(l)))
            lastd1[l.token].add(tuple(L._ctx_ids(l))[:1])
    allf = set().union(*first.values()) if first else set()
    alll = set().union(*last.values()) if last else set()
    res.append({"participant": i, "set_size": k, "lang": lang, "n_records": len(L.records), "n3_records": n3, "n3_used": used3,
                "first_names_total": len(allf), "last_names_total": len(alll),
                "first_names_per_word": {w: len(v) for w, v in first.items()}, "last_names_per_word": {w: len(v) for w, v in last.items()},
                "first_names_total_d1": len(set().union(*firstd1.values())) if firstd1 else 0,
                "last_names_total_d1": len(set().union(*lastd1.values())) if lastd1 else 0})
    print(json.dumps(res[-1]), flush=True)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"cell": cell, "rows": res}, open(out, "w", encoding="utf-8"))

"""Round 237: slot generation. One part of a stored sentence's binary tree is replaced by the same-side part of another
composite stored under a content concept K (the site's own leaf, or its nearest ancestor with a usable pool, or the root).
Registered rule, modes "lift" | "leaf" | "root"; see make().  Set SLOT_DEBUG=<k> to print k example records per arm."""
import json
import os
from collections import Counter

from trellis2.trellis3 import SENT


def _spans(rec, off, out):
    """Append (composite, side, part, (i, j)) for both sides of every composite under rec; rec starts at word offset off."""
    if rec.token is not None:
        return 1
    nl = _spans(rec.left, off, out)
    nr = _spans(rec.right, off + nl, out)
    out.append((rec, "left", rec.left, (off, off + nl)))
    out.append((rec, "right", rec.right, (off + nl, off + nl + nr)))
    return nl + nr


def make(L, seen, g_rng, mode, yield_of):
    assert mode in ("lift", "leaf", "root")
    members = L._r233_members("used")                # content concept id -> [(composite record, used weight)], with ancestors
    frames = [(r, c) for r, c in L.cnt.passive(L.cnt.root, SENT).items() if c > 0]
    fr_ids, fr_w = [r for r, _ in frames], [c for _, c in frames]
    st = {"calls": 0, "ok": 0, "tries": 0, "depth": Counter(), "side": Counter(), "dbg": []}
    dbg = int(os.environ.get("SLOT_DEBUG", "0") or 0)
    sites = {}
    for rid in fr_ids:
        lst = []
        _spans(L.records[rid], 0, lst)
        sites[rid] = lst                            # each composite twice (left, right): uniform composite, then uniform side

    def pool_at(K, side, y0, slen, ij):
        pool = Counter()
        for r, w in members.get(K.id, ()):
            if w > 0:
                pool[tuple(yield_of(r.left if side == "left" else r.right))] += w
        pool.pop(y0, None)
        return {y: w for y, w in pool.items() if 3 <= slen - (ij[1] - ij[0]) + len(y) <= 8}

    def gen(p):
        st["calls"] += 1
        for _ in range(200):
            st["tries"] += 1
            rid = g_rng.choices(fr_ids, weights=fr_w)[0]
            lst = sites[rid]
            c, side, old, ij = lst[2 * g_rng.randrange(len(lst) // 2) + (1 if g_rng.random() < 0.5 else 0)]
            if c.cleaf is None:
                continue
            s = yield_of(L.records[rid])
            y0 = tuple(yield_of(old))
            pool, depth = {}, 0
            if mode == "root":
                pool = pool_at(L.cnt.root, side, y0, len(s), ij)
            else:
                K = c.cleaf
                while K is not None:
                    pool = pool_at(K, side, y0, len(s), ij)
                    if pool or mode == "leaf":
                        break
                    K, depth = K.parent, depth + 1
            if not pool:
                continue
            y = g_rng.choices(list(pool), weights=list(pool.values()))[0]
            out = s[:ij[0]] + list(y) + s[ij[1]:]
            if tuple(out) in seen:
                continue
            st["ok"] += 1
            st["depth"][depth] += 1
            st["side"][side] += 1
            if len(st["dbg"]) < dbg:
                st["dbg"].append({"frame": " ".join(s), "replaced": " ".join(y0), "span": list(ij), "side": side, "by": " ".join(y), "out": " ".join(out)})
            return out
        return None
    gen.st = st
    return gen


def report(gen, tag, seed, n, mode):
    st = gen.st
    ok = max(st["ok"], 1)
    print(json.dumps({"tag": tag, "seed": seed, "n": n, "slot": mode, "calls": st["calls"], "successes": st["ok"],
                      "tries per success": round(st["tries"] / ok, 3),
                      "depth share": {str(k): round(v / ok, 3) for k, v in sorted(st["depth"].items())} if mode == "lift" else None,
                      "side": dict(st["side"]), "left share": round(st["side"]["left"] / ok, 3)}), flush=True)
    for d in st["dbg"]:
        print(json.dumps({"slot example": mode, **d}), flush=True)

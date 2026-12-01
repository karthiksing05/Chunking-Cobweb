"""Round 235: shared scoring of a list of generated sentences (r233_newonly's metrics + counts per number of slots).
score(gens, slots, attempts, failed, seen, tri, hp, judge, heads, grams) -> dict."""
from collections import Counter


def score(gens, slots, attempts, failed, seen, tri, hp, judge, heads, grams):
    """gens: list of token lists (written draws)."""
    new = [g for g in gens if tuple(g) not in seen]
    c, done = Counter(), set()
    for g in new:
        j, why = judge(g)
        c[j] += 1
        c["obj"] += "object" in why
        h = heads(g)
        nh = bool(h - hp) if h is not None else False
        c["nh"] += nh
        first = tuple(g) not in done
        done.add(tuple(g))
        c["NC"] += j == "sem" and bool(grams(g, 3) - tri) and first
        c["NCh"] += j == "sem" and nh and first
    Nn = len(new)
    r = {"written": len(gens), "attempts": attempts, "failed": failed, "n_new": Nn, "new_share": Nn / max(len(gens), 1)}
    for k in ("sem", "syn", "non", "obj", "nh", "NC", "NCh"):
        r[k] = c[k] / Nn if Nn else None            # shares among new draws
    r["per_slots"] = slots
    r["cnt_new"] = Nn
    r["cnt_gram_new"] = c["sem"] + c["syn"]
    r["cnt_sem_new"] = c["sem"]
    r["cnt_nh_new"] = c["nh"]
    r["cnt_NC"] = c["NC"]
    r["cnt_NCh"] = c["NCh"]
    return r

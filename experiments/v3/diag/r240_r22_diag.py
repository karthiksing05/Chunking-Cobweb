"""R22 offline diagnostic: why does frame-class generation help on g1 but not on g2?  Pure JSON + judge; no learner, no cobweb_cu.
usage: python r240_r22_diag.py  -> writes results/story_gen/r240/r22/diag.txt.   Hypotheses H-a coverage, H-b distance, H-c class confusion, H-d location."""
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r230_grammar as G1  # noqa: E402
import r234_grammar2 as G2  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "story_gen", "r240", "r22")
SEEDS = [641, 643, 647, 653, 659, 661]
ARMS = ["base", "fc", "perm"]
L, V = G1.LEX, G1.VERBS
OUT = []


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    OUT.append(s)


def np_at(t, i):
    """(noun index, next index) of Det (Adj) N at i, or None."""
    r = G1._parse_np(t, i)
    return None if r is None else (r[2] - 1, r[2])


def pos(t):
    """Positional parse as G2.parse: dict of token indices (all None when it does not parse)."""
    ok, st = G2.parse(t)
    if ok == "non":
        return None
    d = {"subj": None, "rcv": None, "rco": None, "v": None, "o": None, "ow": None, "sw": None, "at": None}
    n, i = np_at(t, 0)
    d["subj"] = n
    if i < len(t) and t[i] == "with":
        m, i = np_at(t, i + 1)
        d["sw"] = m
    if i < len(t) and t[i] == "that":
        d["rcv"] = i + 1
        rv = L[t[i + 1]]
        fr = V[rv[1]][1]
        i += 2
        if fr != "vi":
            if fr == "vpp":
                i += 1
            m, i = np_at(t, i)
            d["rco"] = m
    d["v"] = i
    fr = V[L[t[i]][1]][1]
    i += 1
    if fr != "vi":
        if fr == "vpp":
            i += 1
        m, i = np_at(t, i)
        d["o"] = m
        if i < len(t) and t[i] == "with":
            m, i = np_at(t, i + 1)
            d["ow"] = m
    if i < len(t) and t[i] == "at":
        m, i = np_at(t, i + 1)
        d["at"] = m
    return d


def load(gr, seed, arm, n=1000):
    p = os.path.join(ROOT, "test", "%s_s%d_n%d" % (gr, seed, n), arm, "story_s%d_n%d_arm0.jsonl" % (seed, n))
    rows = [json.loads(x) for x in open(p, encoding="utf-8")]
    return [r for r in rows if "gen" in r]


def stats(gr, seed, arm):
    return json.load(open(os.path.join(ROOT, "test", "%s_s%d_n1000" % (gr, seed), arm, "r22_stats.json")))


def distinct_new(gr, seed, arm):
    seen, out = set(), []
    for r in load(gr, seed, arm):
        t = tuple(r["gen"].split())
        if r.get("novel") and t not in seen:
            seen.add(t)
            out.append((t, r))
    return out


typed_g = lambda d, i: None if d["fv"] is None else d["fv"].get(d["t"][i]) is not None
recs_global = None


def run():
    judge = {"g1": G1.judge, "g2": G2.judge}
    # --- per sentence records
    recs = defaultdict(list)           # (gr, arm) -> list of dicts
    for gr in ("g1", "g2"):
        for arm in ARMS:
            for sd in SEEDS:
                fv = stats(gr, sd, arm).get("fval") if arm != "base" else None
                for t, r in distinct_new(gr, sd, arm):
                    lab, det = judge[gr](list(t))
                    d = {"seed": sd, "t": t, "lab": lab, "det": det.split("+") if det else [], "pattern": r.get("pattern"), "fv": fv}
                    d["pos"] = pos(list(t)) if lab != "non" else None
                    recs[(gr, arm)].append(d)
    global recs_global
    recs_global = recs
    typed = lambda d, i: None if d["fv"] is None else d["fv"].get(d["t"][i]) is not None
    P("== BASE sizes: distinct new sentences pooled over 6 seeds")
    for gr in ("g1", "g2"):
        for arm in ARMS:
            R = recs[(gr, arm)]
            c = Counter(d["lab"] for d in R)
            P(gr, arm, "distinct new", len(R), dict(c))

    # --- H-d: where violations sit (per distinct new sentence, over all distinct new sentences)
    P("\n== H-d: violation rate per distinct new sentence, by location (count / distinct new); parsed sentences only in 'among parsed'")
    keys = ["object", "rc-object", "with", "at", "subject", "rc-subject", "adjective"]
    for gr in ("g1", "g2"):
        for arm in ARMS:
            R = recs[(gr, arm)]
            n, par = len(R), [d for d in R if d["lab"] != "non"]
            row = {k: sum(k in d["det"] for d in R) / n for k in keys}
            P(gr, arm, "n=%d parsed=%d sem share=%.3f" % (n, len(par), sum(d["lab"] == "sem" for d in par) / max(1, len(par))), "per-new:", {k: round(v, 3) for k, v in row.items()})
            # object violation given an object / rc object exists
            wo = [d for d in par if d["pos"]["o"] is not None]
            wr = [d for d in par if d["pos"]["rco"] is not None]
            ww = [d for d in par if d["pos"]["ow"] is not None or d["pos"]["sw"] is not None]
            wa = [d for d in par if d["pos"]["at"] is not None]
            P("   conditional: P(obj viol | main obj) %.3f (n=%d); P(rc-obj viol | rc obj) %.3f (n=%d); P(with viol | with) %.3f (n=%d); P(at viol | at) %.3f (n=%d)" % (
                sum("object" in d["det"] for d in wo) / max(1, len(wo)), len(wo), sum("rc-object" in d["det"] for d in wr) / max(1, len(wr)), len(wr),
                sum("with" in d["det"] for d in ww) / max(1, len(ww)), len(ww), sum("at" in d["det"] for d in wa) / max(1, len(wa)), len(wa)))
            for nm, flag in (("seen structure", True), ("new structure", False)):
                S = [d for d in R if d["pattern"] == flag]
                if S:
                    P("   %s: n=%d  obj viol/new %.3f  any-viol share of parsed %.3f" % (nm, len(S), sum("object" in d["det"] for d in S) / len(S),
                      sum(d["lab"] == "syn" for d in S) / max(1, sum(d["lab"] != "non" for d in S))))
    # --- H-b: distance
    P("\n== H-b: distance (tokens) governor -> dependent noun; window = last 5 emitted words (verb inside iff dist <= 5)")
    for gr in ("g1", "g2"):
        for arm in ARMS:
            R = [d for d in recs[(gr, arm)] if d["lab"] != "non"]
            for nm, gov, dep in (("main obj", "v", "o"), ("rc obj", "rcv", "rco"), ("with-noun", None, None), ("at-noun", "v", "at")):
                for vio in (True, False):
                    ds = []
                    for d in R:
                        p = d["pos"]
                        if nm == "with-noun":
                            if p["ow"] is not None:
                                ds.append(((p["ow"] - p["o"]), "with" in d["det"]))
                            continue
                        if p[dep] is None:
                            continue
                        key = {"main obj": "object", "rc obj": "rc-object", "at-noun": "at"}[nm]
                        ds.append((p[dep] - p[gov], key in d["det"]))
                    xs = [x for x, v in ds if v == vio]
                    if xs and (nm != "with-noun" or True):
                        c = Counter(xs)
                        P("  %s %s %-9s %-5s n=%4d mean %.2f max %d out-of-window %.3f  hist %s" % (gr, arm, nm, "viol" if vio else "ok", len(xs), sum(xs) / len(xs), max(xs),
                          sum(x > 5 for x in xs) / len(xs), dict(sorted(c.items()))))
    # --- H-a: coverage
    P("\n== H-a: typed share (word in a frame class of size >= 2).  violating object noun / verb vs non-violating (main objects of parsed sentences)")
    for gr in ("g1", "g2"):
        for arm in ("fc", "perm"):
            R = [d for d in recs[(gr, arm)] if d["lab"] != "non" and d["pos"]["o"] is not None]
            for vio in (True, False):
                S = [d for d in R if ("object" in d["det"]) == vio]
                if not S:
                    continue
                tn = sum(typed(d, d["pos"]["o"]) for d in S) / len(S)
                tv = sum(typed(d, d["pos"]["v"]) for d in S) / len(S)
                ts = sum(typed(d, d["pos"]["subj"]) for d in S) / len(S)
                P("  %s %s main-obj %-5s n=%4d  typed: object noun %.3f  verb %.3f  subject noun %.3f" % (gr, arm, "viol" if vio else "ok", len(S), tn, tv, ts))
    P("  vocabulary level (pooled over seeds): share of types typed, by role; token coverage; classes")
    for gr in ("g1", "g2"):
        tot = Counter()
        cov = []
        for sd in SEEDS:
            st = stats(gr, sd, "fc")
            cov.append(st["coverage_tokens"])
            for w, v in st["fval"].items():
                if w in L:
                    role = L.get(w, ("f",))[0]
                    tot[role, "n"] += 1
                    tot[role, "typed"] += v is not None
        P("  ", gr, "token coverage %.3f classes %.1f largest %.1f" % (sum(cov) / 6, sum(stats(gr, s, "fc")["classes"] for s in SEEDS) / 6, sum(stats(gr, s, "fc")["largest_class"] for s in SEEDS) / 6),
          {r: "%d/%d" % (tot[r, "typed"], tot[r, "n"]) for r in ("n", "v", "adj", "det", "prep") if tot[r, "n"]})
    # --- H-c: class confusion
    P("\n== H-c: class composition by semtype (nouns only), per grammar, pooled over seeds; and violating main objects under FC")
    for gr in ("g1", "g2"):
        comp, pure, tot_n = Counter(), 0, 0
        merged_pairs = Counter()
        for sd in SEEDS:
            part = stats(gr, sd, "fc")["partition"]
            fv = stats(gr, sd, "fc")["fval"]
            cl = defaultdict(list)
            for w, c in part.items():
                if w in L and L[w][0] == "n" and fv.get(w) is not None:
                    cl[c].append(w)
            for c, ws in cl.items():
                ty = Counter(L[w][1] for w in ws)
                tot_n += len(ws)
                pure += max(ty.values())
                if len(ty) > 1:
                    merged_pairs[tuple(sorted(ty))] += 1
                comp[tuple(sorted(ty.items()))] += 1
            if sd == 641:
                P("  %s seed 641 noun classes:" % gr, {c: sorted(Counter(L[w][1] for w in ws).items()) for c, ws in cl.items() if len(ws) > 1})
        P("  %s typed-noun purity (largest semtype share) %.3f; classes mixing semtypes (noun classes, pooled): %s" % (gr, pure / tot_n, dict(merged_pairs.most_common(8))))
    for gr in ("g1", "g2"):
        for arm in ("fc",):
            R = [d for d in recs[(gr, arm)] if d["lab"] != "non" and d["pos"]["o"] is not None and "object" in d["det"]]
            c = Counter()
            ex = Counter()
            for d in R:
                sd = d["seed"]
                st = stats(gr, sd, arm)
                part, fv = st["partition"], st["fval"]
                verb = V[L[d["t"][d["pos"]["v"]]][1]]
                allowed = verb[3]
                n = d["t"][d["pos"]["o"]]
                if fv.get(n) is None:
                    c["noun untyped"] += 1
                    continue
                c["noun typed"] += 1
                mates = [w for w, cc in part.items() if cc == part[n] and w != n and w in L and L[w][0] == "n"]
                mt = {L[w][1] for w in mates}
                if mt & set(allowed):
                    c["class has an allowed-type mate"] += 1
                    ex[(L[n][1], tuple(sorted(mt)))] += 1
                else:
                    c["class mates all disallowed type"] += 1
                if L[n][1] in {L[w][1] for w in mates}:
                    c["class has same-semtype mate"] += 1
            P("  %s %s violating main objects n=%d:" % (gr, arm, len(R)), dict(c))
            P("     top (violating noun type, mate types in its class):", ex.most_common(6))
    # --- extra: share of sentences with a main object whose verb is typed + object-typed (the classes act on the noun only)
    P("\n== other: verb classes (FC fval of verbs), and share of violating objects whose verb is the one the noun type is a stranger to")
    for gr in ("g1", "g2"):
        R = [d for d in recs[(gr, "fc")] if d["lab"] != "non" and d["pos"]["o"] is not None]
        vv = Counter()
        for d in R:
            vv[("viol" if "object" in d["det"] else "ok", V[L[d["t"][d["pos"]["v"]]][1]][1])] += 1
        P("  ", gr, "main-obj by verb frame (vt/vpp):", dict(vv))
    with open(os.path.join(ROOT, "diag.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(OUT) + "\n")



# ----------------------------------------------------------------------------------------------- extra: frame statistics and local-frame variant
def vmeasure(cl, lab):
    import math
    ws = list(cl)
    n = len(ws)
    H = lambda c: -sum(v / n * math.log(v / n) for v in c.values() if v)
    hc, hk = H(Counter(lab[w] for w in ws)), H(Counter(cl[w] for w in ws))
    ck, kk = Counter(cl[w] for w in ws), Counter(lab[w] for w in ws)
    joint = Counter((lab[w], cl[w]) for w in ws)
    hom = 1.0 if hc == 0 else 1 - (-sum(v / n * math.log(v / ck[k]) for (c, k), v in joint.items())) / hc
    com = 1.0 if hk == 0 else 1 - (-sum(v / n * math.log(v / kk[c]) for (c, k), v in joint.items())) / hk
    return hom, com, (0.0 if hom + com == 0 else 2 * hom * com / (hom + com))


def classes(train, k, m):
    """frame classes exactly as r240i.FrameClasses (union of types sharing >= m frames), frame = k words each side (None = whole sentence)."""
    parent, idx, link = {}, {}, Counter()

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for toks in train:
        for w in toks:
            parent.setdefault(w, w)
        for i, w in enumerate(toks):
            fr = (tuple(toks[:i]), tuple(toks[i + 1:])) if k is None else (tuple(toks[max(0, i - k):i]), tuple(toks[i + 1:i + 1 + k]), i < k, len(toks) - i - 1 < k)
            f = idx.setdefault(fr, set())
            if w in f:
                continue
            for u in f:
                key = (u, w) if u < w else (w, u)
                link[key] += 1
                if link[key] >= m:
                    a, b = find(u), find(w)
                    if a != b:
                        parent[b] = a
            f.add(w)
    return {w: find(w) for w in parent}


def extra():
    P("\n== frame statistics on the training stream (n=1000, 6 seeds, pooled): share of word occurrences whose whole-sentence frame is shared by >= 2 distinct filler types, mean sentence length")
    for gr, loader in (("g1", lambda sd: [s for s, _ in G1.load_corpus(sd, 1000)["train"]]), ("g2", lambda sd: [s for s, _ in G2.load_corpus(sd, 1000)["train"]])):
        tr = {sd: [list(s) for s in loader(sd)][:1000] for sd in SEEDS}
        sh, n = Counter(), Counter()
        for sd in SEEDS:
            idx = defaultdict(set)
            for toks in tr[sd]:
                for i, w in enumerate(toks):
                    idx[(tuple(toks[:i]), tuple(toks[i + 1:]))].add(w)
            for toks in tr[sd]:
                for i, w in enumerate(toks):
                    role = L.get(w, ("f",))[0]
                    n[role] += 1
                    sh[role] += len(idx[(tuple(toks[:i]), tuple(toks[i + 1:]))]) >= 2
        P("  ", gr, "mean len %.2f" % (sum(len(t) for sd in SEEDS for t in tr[sd]) / 6000), {r: "%.3f" % (sh[r] / n[r]) for r in ("n", "v", "adj")})
    P("\n== offline test of the local-frame alternative: classes from frames with k words each side (k=None whole sentence = R22 as run), link threshold m; 6 seeds mean")
    P("   columns: share of noun / verb TYPES typed; noun-class purity vs semtype (largest-semtype share); V-measure vs semtype over typed nouns+verbs (hom, com, v); noun classes mixing person+animal / food+object+place counted as mixed")
    for gr, loader in (("g1", lambda sd: G1.load_corpus(sd, 1000)["train"]), ("g2", lambda sd: G2.load_corpus(sd, 1000)["train"])):
        for k, m in ((None, 1), (2, 1), (2, 2), (2, 3), (1, 3), (1, 5), (3, 2)):
            agg = []
            for sd in SEEDS:
                train = [list(s) for s, _ in loader(sd)][:1000]
                part = classes(train, k, m)
                sz = Counter(part.values())
                typed = {w: c for w, c in part.items() if sz[c] > 1 and w in L}
                nouns = {w: c for w, c in typed.items() if L[w][0] == "n"}
                verbs = {w: c for w, c in typed.items() if L[w][0] == "v"}
                allw = [w for w in part if w in L]
                nn = [w for w in allw if L[w][0] == "n"]
                nv = [w for w in allw if L[w][0] == "v"]
                cl = defaultdict(list)
                for w, c in nouns.items():
                    cl[c].append(w)
                pure = sum(max(Counter(L[w][1] for w in ws).values()) for ws in cl.values()) / max(1, len(nouns))
                sem = {w: (L[w][1] if L[w][0] == "n" else G1.VERBS[L[w][1]][2:4].__repr__()) for w in list(nouns) + list(verbs)}
                hv = vmeasure({w: typed[w] for w in sem}, sem) if sem else (0, 0, 0)
                agg.append((len(nouns) / len(nn), len(verbs) / len(nv), pure, *hv))
            mean = [sum(x[i] for x in agg) / 6 for i in range(6)]
            P("  %s k=%s m=%d  nouns typed %.2f verbs typed %.2f noun purity %.2f  V-meas(hom %.2f com %.2f v %.2f)" % ((gr, k, m) + tuple(mean)))
    # does a typed verb help?  object-violation rate by verb typedness under FC
    P("\n== FC: P(main-object violation | main object) by whether the verb type / object noun type is in a class")
    for gr in ("g1", "g2"):
        for arm in ("fc", "perm"):
            c = Counter()
            for d in recs_global[(gr, arm)]:
                if d["lab"] == "non" or d["pos"]["o"] is None:
                    continue
                key = (bool(typed_g(d, d["pos"]["v"])), bool(typed_g(d, d["pos"]["o"])))
                c[key, "n"] += 1
                c[key, "v"] += "object" in d["det"]
            P("  ", gr, arm, {"verb typed=%s noun typed=%s" % k: "%.3f (n=%d)" % (c[k, "v"] / c[k, "n"], c[k, "n"]) for k in sorted({a for a, _ in c})})


if __name__ == "__main__":
    run()
    extra()
    with open(os.path.join(ROOT, "diag.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(OUT) + "\n")

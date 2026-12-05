"""R41 STAGE 0 (offline gate, no learner change).  Registration: results/story_gen/r240_concept_chunks.md "### R41 REGISTRATION".
usage: r240_r41_s0.py <g1|g2> <seed> [n=1000] [outdir=experiments/v3/results/story_gen/r240/r41/s0]  -> <outdir>/s0_<gr>_s<seed>.json
Trains today's learner (CU-N0, exactly as r240_r32_e1.py builds it: Trellis3R233(parse_min_bits=0, **cfg_w5), learn(follows=False), one pass).
A quiet wrapper records, per experience, the learn-time parse's posterior (i,k,j)->p and the MBR chosen keys; learning is untouched.
Admission (Trellis3R241's rule) is parse-independent and is computed exactly offline for m in 1..6:
  key = token string; Lset/Rset = distinct left/right neighbour tokens (<s> / </s> count) over every occurrence seen so far incl. the current
  experience (all of the experience's substrings are added first); admitted iff |Lset| >= m and |Rset| >= m.
Classes (gold only as judge): G gold span; PC non-gold i=0; SC non-gold j=n (i>0); DP non-gold inner j-i=2; O other non-gold inner; GI gold inner len>=3.
Measures: (a) stored composite mass by class base vs filtered (sentence span excluded); (b) AUC of s=min(|L|,|R|) (cap 8, ties .5) gold vs committed
PC / committed DP; (c) admitted share of GI occurrences in sentences 501-1000; (d) E1-C (g2 only); (e) the same (a)-(c) with the gold TAG string as key;
(f) admitted types, provisional table size, 20 most massive admitted non-gold types."""
import json
import os
import random
import sys
import time
from collections import defaultdict

GR, SEED = sys.argv[1], int(sys.argv[2])
N = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
OUT = sys.argv[4] if len(sys.argv) > 4 else "experiments/v3/results/story_gen/r240/r41/s0"
if GR == "g2":
    os.environ["R233_GRAMMAR"] = "g2"
else:
    os.environ.pop("R233_GRAMMAR", None)
sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r230_grammar as G1  # noqa: E402
import r234_grammar2 as G2  # noqa: E402
import r240_cgen3 as R3  # noqa: E402
import r240_r32_arms as ARMS  # noqa: E402
from trellis2.trellis3 import BOS, EOS  # noqa: E402
from trellis2.trellis3_r233 import Trellis3R233  # noqa: E402

CFG = "experiments/v3/results/story_gen/r214p01/cfg_w5.json"
MS = (1, 2, 3, 4, 5, 6)
CAP = 8
KS = (8, 32)
CLASSES = ("G", "PC", "SC", "DP", "O")


def cls(i, j, n, gold):
    if (i, j) in gold:
        return "G"
    if i == 0:
        return "PC"
    if j == n:
        return "SC"
    if j - i == 2:
        return "DP"
    return "O"


def is_gi(i, j, n, gold):
    return (i, j) in gold and 0 < i and j < n and j - i >= 3


def g1_role(toks, i, j):
    if i == 0:
        return "NPsubj"
    t = G1.TAG[toks[i]]
    return {"IN": "PP", "VB": "VP"}.get(t, "NPobj")


def analyse(EXPR, train, gold_of, keyfn, nbfn, minw, roles=False):
    """Offline admission accounting for one key / neighbour definition.  Returns (result dict, spanS per experience)."""
    Ls, Rs = defaultdict(set), defaultdict(set)
    spanS = []
    base = {c: 0.0 for c in CLASSES}
    basen = {c: 0 for c in CLASSES}
    filt = {m: {c: 0.0 for c in CLASSES} for m in MS}
    filtn = {m: {c: 0 for c in CLASSES} for m in MS}
    rbase = defaultdict(float)
    rfilt = {m: defaultdict(float) for m in MS}
    hist = {k: [0] * (CAP + 1) for k in ("G", "Gc", "PC", "DP")}
    gi_tot, gi_adm = 0, {m: 0 for m in MS}
    typemass = {m: defaultdict(lambda: [0.0, 0, ""]) for m in MS}
    keyof = {}
    for t, (toks, ex) in enumerate(zip(train, EXPR)):
        n = len(toks)
        ext = [BOS] + list(toks) + [EOS]
        gold = gold_of(toks)
        sp = {}
        for i in range(n):
            for j in range(i + 2, n + 1):
                if i == 0 and j == n:
                    continue
                key = keyfn(toks, i, j)
                a, b = Ls[key], Rs[key]
                if len(a) < CAP:
                    a.add(nbfn(ext[i]))
                if len(b) < CAP:
                    b.add(nbfn(ext[j + 1]))
        for i in range(n):
            for j in range(i + 2, n + 1):
                if i == 0 and j == n:
                    continue
                key = keyfn(toks, i, j)
                sp[(i, j)] = min(len(Ls[key]), len(Rs[key]))
        spanS.append(sp)
        # (a) stored composite mass
        for (i, k, j), p in ex["post"].items():
            if p < minw or (i, j) == (0, n):
                continue
            c = cls(i, j, n, gold)
            s = sp[(i, j)]
            base[c] += p
            basen[c] += 1
            if roles and c == "G":
                rbase[g1_role(toks, i, j)] += p
            for m in MS:
                if s >= m:
                    filt[m][c] += p
                    filtn[m][c] += 1
                    if roles and c == "G":
                        rfilt[m][g1_role(toks, i, j)] += p
                    if c != "G":
                        tm = typemass[m][keyfn(toks, i, j)]
                        tm[0] += p
                        tm[1] += 1
                        tm[2] = c
        # (b) statistic at each occurrence
        for (i, j) in gold:
            hist["G"][min(sp[(i, j)], CAP)] += 1
        for (i, k, j) in ex["chosen"]:
            if (i, j) == (0, n):
                continue
            c = cls(i, j, n, gold)
            s = min(sp[(i, j)], CAP)
            if c == "G":
                hist["Gc"][s] += 1
            elif c == "PC":
                hist["PC"][s] += 1
            elif c == "DP":
                hist["DP"][s] += 1
        # (c) GI occurrences in sentences 501-1000
        if t >= len(train) // 2:
            for (i, j) in gold:
                if is_gi(i, j, n, gold):
                    gi_tot += 1
                    for m in MS:
                        if sp[(i, j)] >= m:
                            gi_adm[m] += 1

    def auc(g, x):
        ng, nx = sum(g), sum(x)
        if ng == 0 or nx == 0:
            return None
        tot = 0.0
        for a in range(CAP + 1):
            for b in range(CAP + 1):
                tot += g[a] * x[b] * (1.0 if a > b else 0.5 if a == b else 0.0)
        return tot / (ng * nx)

    res = {"base_mass": base, "base_n": basen, "base_total": sum(base.values()),
           "AUC_G_PC": auc(hist["G"], hist["PC"]), "AUC_G_DP": auc(hist["G"], hist["DP"]),
           "AUC_Gc_PC": auc(hist["Gc"], hist["PC"]), "AUC_Gc_DP": auc(hist["Gc"], hist["DP"]),
           "hist": hist, "n_G_occ": sum(hist["G"]), "n_PC_comm": sum(hist["PC"]), "n_DP_comm": sum(hist["DP"]),
           "GI_occ_501_1000": gi_tot, "per_m": {}}
    if roles:
        res["base_role_mass"] = dict(rbase)
    # (f) admitted types at the end of the stream
    for m in MS:
        adm = sum(1 for k in Ls if len(Ls[k]) >= m and len(Rs[k]) >= m)
        top = sorted(typemass[m].items(), key=lambda kv: -kv[1][0])[:20]
        d = {"mass": filt[m], "n": filtn[m], "total": sum(filt[m].values()),
             "GI_admitted_share": (gi_adm[m] / gi_tot) if gi_tot else None, "GI_admitted": gi_adm[m],
             "admitted_types": adm, "provisional_table_size": len(Ls) - adm, "table_size": len(Ls),
             "top_nongold_admitted": [{"type": " ".join(k), "class": v[2], "mass": v[0], "occ": v[1]} for k, v in top]}
        if roles:
            d["role_mass"] = dict(rfilt[m])
        res["per_m"][str(m)] = d
    # identity: m = 1 admits every occurring span at its first occurrence -> base masses exactly
    assert all(filt[1][c] == base[c] and filtn[1][c] == basen[c] for c in CLASSES), "m=1 does not reproduce base masses"
    if roles:
        assert dict(rfilt[1]) == dict(rbase)
    return res, spanS


def main():
    t0 = time.time()
    cfg = json.load(open(CFG))
    if GR == "g2":
        C = G2.load_corpus_full(SEED, 4000)
        train = [list(s) for s, _ in C["train"]][:N]
        gold_of, TAG = G2.gold, G2.TAG
    else:
        import r233_goldparse as GP
        train = [list(s) for s, _ in G1.load_corpus(SEED, N)["train"]][:N]
        gold_of, TAG = GP.gold, G1.TAG
    assert len(train) == N
    L = ARMS.make_cls("CU-N0", Trellis3R233, {"parse_min_bits": 0})(seed=SEED, **cfg)
    assert L.store == "posterior", L.store
    minw = L.min_weight
    # quiet parse wrapper: capture the learn-time parse (the first non-quiet parse call inside learn) without changing it
    state = {"cap": None, "on": False}
    orig_parse = L.parse

    def parse(tokens, *a, **k):
        r = orig_parse(tokens, *a, **k)
        if state["on"] and state["cap"] is None and not L._quiet:
            state["cap"] = {"post": dict(r["post"]), "chosen": [tuple(x) for x in r["chosen"]]}
        return r
    L.parse = parse
    EXP, EXPR = [], []
    for s in train:
        a0 = len(L.records)
        state["cap"], state["on"] = None, True
        L.learn(s, follows=False)
        state["on"] = False
        assert state["cap"] is not None
        EXPR.append(state["cap"])
        EXP.append((list(s), a0, len(L.records)))
    snap = (len(L.records), L.ctx.root.count, L.cnt.root.count)
    print("trained", GR, SEED, snap, "%ds" % (time.time() - t0), flush=True)

    # units (as r32 e1)
    nunits = sum(1 for toks, a0, a1 in EXP for e in L.records[a0:a1] if R3.committed(e) is not None and e.leaf is not None)
    ident = {"units": nunits, "records": snap[0]}
    # records vs posterior-derived stored mass (per experience: composites stored with p >= min_weight, incl. sentence span)
    for (toks, a0, a1), ex in zip(EXP, EXPR):
        comp = [e for e in L.records[a0:a1] if e.token is None]
        exp_keys = [kk for kk, p in ex["post"].items() if p >= minw]
        assert len(comp) == len(exp_keys), (len(comp), len(exp_keys))
        assert abs(sum(e.weight for e in comp) - sum(ex["post"][kk] for kk in exp_keys)) < 1e-9
    ident["records_match_posterior"] = True
    if GR == "g2" and SEED == 13:
        ident["expected_units"], ident["expected_records"] = 14540, 48030
        ident["g2_s13_identity_ok"] = (nunits == 14540 and snap[0] == 48030)
    print("identity", ident, flush=True)

    res = {"grammar": GR, "seed": SEED, "n": N, "min_weight": minw, "identity": ident,
           "memory": {"records": snap[0], "ctx_root_count": snap[1], "cnt_root_count": snap[2]}}
    tokkey = lambda toks, i, j: tuple(toks[i:j])  # noqa: E731
    tagkey = lambda toks, i, j: tuple(TAG[w] for w in toks[i:j])  # noqa: E731
    roles = GR == "g1"
    res["token_key"], spanS = analyse(EXPR, train, gold_of, tokkey, lambda w: w, minw, roles)
    res["tag_key"], _ = analyse(EXPR, train, gold_of, tagkey, lambda w: TAG.get(w, w), minw, roles)
    res["tag_key_wordnb"], _ = analyse(EXPR, train, gold_of, tagkey, lambda w: w, minw, roles)
    print("admission done %ds" % (time.time() - t0), flush=True)

    if GR == "g2":
        ndraw = 2000
        trainset = {tuple(s) for s in train}
        root = L.ctx.root.id
        anc = {}

        def path(leaf):
            if leaf.id not in anc:
                p = L.ctx.ancestors(leaf)
                assert p[-1].id == root
                anc[leaf.id] = [nd.id for nd in p]
            return anc[leaf.id]
        rng = random.Random("r32-draw-%d" % SEED)
        draws = []
        for d in range(ndraw):
            si = rng.randrange(len(train))
            u = rng.random()
            draws.append((d, si, u, random.Random("r32-sub-%d-%d" % (SEED, d)).random()))
        jcache = {}

        def judge(toks):
            k = tuple(toks)
            if k not in jcache:
                jcache[k] = G2.judge(list(toks))[0]
            return jcache[k]
        # per-sentence committed units: (i, j, type, leaf, kind) kind in w / c (composite below sentence) / s (sentence span)
        U = []
        for t, (toks, a0, a1) in enumerate(EXP):
            n = len(toks)
            us = []
            for e in L.records[a0:a1]:
                if R3.committed(e) is None or e.leaf is None:
                    continue
                i, j = e.span
                kind = "w" if e.token is not None else ("s" if (i, j) == (0, n) else "c")
                us.append((i, j, " ".join(toks[i:j]), e.leaf, kind))
            U.append(us)

        def e1(m, composite_only, ks=KS):
            """m None: all committed units (r32's E1, composite_only False) or all composites (base E1-C).  m int: composites admitted at m."""
            members = defaultdict(set)
            keep = []
            for t, us in enumerate(U):
                kk = []
                for (i, j, ty, leaf, kind) in us:
                    if kind == "c" and m is not None and spanS[t][(i, j)] < m:
                        continue
                    kk.append((i, j, ty, leaf, kind))
                    for nd in path(leaf):
                        members[nd].add(ty)
                keep.append(kk)
            draw_units = [[x for x in kk if x[4] == "c"] for kk in keep] if composite_only else keep
            sorted_members, cc, out = {}, {}, {}
            for k in ks:
                def concept(leaf):
                    key = (leaf.id, k)
                    if key not in cc:
                        cc[key] = next((nd for nd in path(leaf) if len(members[nd]) >= k), root)
                    return cc[key]
                cnt = defaultdict(int)
                for d, si, u, v in draws:
                    us = draw_units[si]
                    if not us:
                        cnt["nounit"] += 1
                        continue
                    i, j, ty, leaf, kind = us[int(u * len(us))]
                    cid = concept(leaf)
                    if cid not in sorted_members:
                        sorted_members[cid] = sorted(members[cid])
                    cand = [x for x in sorted_members[cid] if x != ty]
                    if not cand:
                        cnt["none"] += 1
                        continue
                    sub = cand[int(v * len(cand))]
                    s = train[si]
                    toks = list(s[:i]) + sub.split() + list(s[j:])
                    cnt["syn"] += judge(toks) in ("syn", "sem")
                hits = ndraw - cnt["nounit"]
                out[str(k)] = {"syn": cnt["syn"], "hits": hits, "none": cnt["none"], "nounit": cnt["nounit"],
                               "syn_share_hits": (cnt["syn"] / hits) if hits else None, "syn_share_all_draws": cnt["syn"] / ndraw}
            out["sentences_with_composite_unit"] = sum(1 for x in draw_units if x) / len(draw_units)
            out["composite_units"] = sum(len(x) for x in draw_units)
            out["units_total"] = sum(len(x) for x in keep)
            out["members_root_types"] = len(members[root])
            return out
        res["E1_identity_full"] = e1(None, False)
        ref = "experiments/v3/results/story_gen/r240/r32/e1_CU-N0_s%d.json" % SEED
        if os.path.exists(ref):
            r32 = json.load(open(ref))
            res["E1_identity_vs_r32"] = {str(k): [res["E1_identity_full"][str(k)]["syn_share_all_draws"], r32["E1"][str(k)]["syn_share"]] for k in KS}
            res["E1_identity_ok"] = all(abs(a - b) < 1e-9 for a, b in res["E1_identity_vs_r32"].values())
            res["units_vs_r32"] = [nunits, r32["units"]]
            print("E1 identity vs r32", res["E1_identity_vs_r32"], res["E1_identity_ok"], flush=True)
        res["E1C_base"] = e1(None, True)
        res["E1C"] = {}
        for m in MS:
            res["E1C"][str(m)] = e1(m, True)
            print("E1-C m=%d" % m, {k: v for k, v in res["E1C"][str(m)].items() if k in ("8", "32")}, "%ds" % (time.time() - t0), flush=True)
        for k in KS:      # m = 1 admits everything: must equal the base E1-C exactly
            assert res["E1C"]["1"][str(k)] == res["E1C_base"][str(k)], ("E1-C m=1 != base", k)
    res["seconds"] = round(time.time() - t0)
    os.makedirs(OUT, exist_ok=True)
    with open("%s/s0_%s_s%d.json" % (OUT, GR, SEED), "w", encoding="utf-8") as fh:
        json.dump(res, fh)
    if GR == "g2" and SEED == 13:
        assert ident["g2_s13_identity_ok"], ident
    if "E1_identity_ok" in res:
        assert res["E1_identity_ok"], res["E1_identity_vs_r32"]
    print("done", "%ds" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()

"""r238: selectional fit (SELFIT) of TRELLIS generators vs same-category random swap (syncat). Dev seeds 13,17,19 only."""
import json, os, random, sys, math
from collections import Counter, defaultdict
from statistics import mean, stdev
sys.path.insert(0, "experiments/v3/diag")
import r233_analyse as A
import r235_score as S
G = A.G
SEEDS = [13, 17, 19]
N = 125  # set per run in main
R = "experiments/v3/results/story_gen/r237/dev"
NS, CAP = 1600, 200



def train_info(seed):
    tr = [list(s) for s, _ in G.load_corpus(seed, N)["train"]]
    seen = {tuple(s) for s in tr}
    tri = set().union(*(A.grams(s, 3) for s in tr))
    hp = set().union(*(A.heads(s) or set() for s in tr))
    return tr, seen, tri, hp


def full(gens, seen, tri, hp):
    r = S.score(gens, NS, NS, 0, seen, tri, hp, G.judge, A.heads, A.grams)
    new = [tuple(g) for g in gens if tuple(g) not in seen]
    semd = {g for g in new if G.judge(list(g))[0] == "sem"}
    r["sem_new_distinct"] = len(semd)
    typ = Counter()
    nch_sents = set()
    for g in semd:
        h = A.heads(list(g)) or set()
        nw = h - hp
        if nw:
            nch_sents.add(g)
            for t in {x[0] for x in nw}:
                typ[t] += 1
    r["NCh_types"] = dict(typ)
    r["written"] = len(gens)
    return r


def gold_parse(t):
    """spans of gold constituents: subjNP, V, objNP (with prep: PP), VP"""
    L = G.LEX
    i = 1 + (L[t[1]][0] == "adj")
    subj = (0, i + 1)
    v = i + 1
    out = [("NP", subj), ("V", (v, v + 1)), ("VP", (v, len(t)))]
    j = v + 1
    if j < len(t):
        if t[j] in G.PREPS:
            out.append(("PP", (j, len(t))))
            j += 1
        out.append(("NP", (j, len(t))))
    return out


def run_sub(tr, seen, rng, kind):
    """frame = uniform training sentence; one substitution; redraw until new and 3-8 words (CAP tries); 1600 slots."""
    ctx2 = defaultdict(Counter); ctxL = defaultdict(Counter); ctxR = defaultdict(Counter)
    span2 = defaultdict(Counter)
    for s in tr:
        t = ["<s>"] + s + ["</s>"]
        for k in range(1, len(t) - 1):
            ctx2[(t[k - 1], t[k + 1])][t[k]] += 1
            ctxL[t[k - 1]][t[k]] += 1
            ctxR[t[k + 1]][t[k]] += 1
        for a in range(1, len(t) - 1):
            for b in range(a + 1, min(a + 4, len(t))):
                span2[(t[a - 1], t[b])][tuple(t[a:b])] += 1
    bypos = defaultdict(Counter); bysyn = defaultdict(Counter)
    for s in tr:
        for w in s:
            bypos[G.LEX[w][0]][w] += 1
            bysyn[G.syncat(w)][w] += 1
    cons = defaultdict(Counter)
    for s in tr:
        for lab, (a, b) in gold_parse(s):
            cons[lab][tuple(s[a:b])] += 1
    gens, fail = [], 0
    for _ in range(NS):
        for _ in range(CAP):
            s = rng.choice(tr)
            t = ["<s>"] + s + ["</s>"]
            if kind == "goldcons":
                lab, (a, b) = rng.choice(gold_parse(s))
                pool = cons[lab]; old = tuple(s[a:b])
            elif kind == "span":
                a = rng.randrange(len(s)); b = rng.randrange(a + 1, min(a + 3, len(s)) + 1)
                pool = span2[(t[a], t[b + 1])]; old = tuple(s[a:b])
            else:
                a = rng.randrange(len(s)); b = a + 1; w = s[a]; old = (w,)
                if kind == "ctx2":
                    pool = ctx2[(t[a], t[a + 2])]
                elif kind == "ctx2lift":
                    pool = Counter({x: c for x, c in ctx2[(t[a], t[a + 2])].items() if x != w})
                    if not pool:
                        pool = ctxL[t[a]] + ctxR[t[a + 2]]
                elif kind == "pos":
                    pool = bypos[G.LEX[w][0]]
                elif kind == "syncat":
                    pool = bysyn[G.syncat(w)]
                pool = Counter({(x,): c for x, c in pool.items()})
            pool = {y: c for y, c in pool.items() if y != old and 3 <= len(s) - (b - a) + len(y) <= 8}
            if not pool:
                continue
            y = rng.choices(list(pool), weights=list(pool.values()))[0]
            out = s[:a] + list(y) + s[b:]
            if tuple(out) in seen:
                continue
            gens.append(out); break
        else:
            fail += 1
    return gens, fail


T2 = 4.303


def hw(xs):
    return T2 * stdev(xs) / math.sqrt(len(xs))


def pm(xs, d=0):
    return f"{mean(xs):.{d}f}+-{hw(xs):.{d}f}"


def metrics(gens, seen, tri, hp):
    new = {tuple(g) for g in gens if tuple(g) not in seen}
    sem, syn = set(), set()
    for g in new:
        j = G.judge(list(g))[0]
        if j == "sem": sem.add(g)
        elif j == "syn": syn.add(g)
    r = full(gens, seen, tri, hp)
    ng = len(sem) + len(syn)
    return {"N_new_d": len(new), "N_gram_d": ng, "N_sem_d": len(sem), "SELFIT": len(sem) / ng if ng else float("nan"),
            "NCh": r["cnt_NCh"], "sem": sem, "syn": syn}


def nearest(g, tr):
    best, bd = None, 99
    for s in tr:
        if len(s) != len(g): continue
        d = sum(a != b for a, b in zip(s, g))
        if d < bd: best, bd = s, d
    return best, bd


def nv_restrict(m, tr):
    """SELFIT among distinct outputs whose nearest same-length training sentence differs at a noun or verb position."""
    sem = syn = 0
    for typ, S_ in (("sem", m["sem"]), ("syn", m["syn"])):
        for g in S_:
            s, d = nearest(list(g), tr)
            if s is None or d == 0: continue
            if any(a != b and G.LEX[b][0] in ("n", "v") for a, b in zip(s, g)):
                if typ == "sem": sem += 1
                else: syn += 1
    return sem, syn, (sem / (sem + syn) if sem + syn else float("nan"))


import numpy as np
CLS = ("subj", "verb", "obj", "adj", "func", "multi")


def classify(g, s):
    ch = [i for i, (a, b) in enumerate(zip(s, g)) if a != b]
    if not ch or ch[-1] - ch[0] + 1 != len(ch):
        return None
    i = 1 + (G.LEX[g[1]][0] == "adj"); v = i + 1
    heads = []
    if i in ch: heads.append("subj")
    if v in ch: heads.append("verb")
    if v + 1 < len(g) and (len(g) - 1) in ch: heads.append("obj")
    if len(heads) > 1: return "multi"
    if heads: return heads[0]
    if any(G.LEX[g[k]][0] == "adj" or G.LEX[s[k]][0] == "adj" for k in ch): return "adj"
    return "func"


def hf(sem_n, syn_n):
    return sem_n / (sem_n + syn_n) if sem_n + syn_n else float("nan")


def tstat(xs):
    xs = [x for x in xs if x == x]
    if len(xs) < 2: return float("nan"), float("nan")
    return mean(xs), hw(xs)


def fmt(xs, d=3):
    m, h = tstat(xs)
    return f"{m:.{d}f}+-{h:.{d}f}" + ("" if all(x == x for x in xs) else f" (n={sum(x==x for x in xs)})")


def mainb(n):
    ARMS = ((0, "tree gen"), (1, "tree compose"), (2, "word gen"), (3, "slot lift"), (4, "slot leaf"), (5, "slot root"), (6, "t_swap"))
    gb = "experiments/v3/results/story_gen/r236/n125" if n == 125 else "experiments/v3/results/story_gen/r235"
    global N
    N = n
    out_rows = defaultdict(dict)   # gen -> seed -> dict
    for seed in SEEDS:
        tr, seen, tri, hp = train_info(seed)
        d = f"{R}/mb0_s{seed}_n{n}"
        gens = {}
        for k, nm in ARMS:
            L = [json.loads(x) for x in open(f"{d}/story_s{seed}_n{n}_arm{k}.jsonl", encoding="utf-8")][1:]
            gens[nm] = [x["gen"].split() for x in L if x.get("gen")]
        J = json.load(open(f"{gb}/genbase_g1_s{seed}.json", encoding="utf-8"))
        gens["LSTM-c"] = [x.split() for x in J["lstm"]["samples_constrained"]]
        gens["trigram-c"] = [x.split() for x in J["trigram"]["samples_constrained"]]
        for kind in ("syncat", "pos", "ctx2lift", "span", "goldcons"):
            gens[f"sub-{kind}"] = run_sub(tr, seen, random.Random(seed * 7 + 1), kind)[0]
        cache = {}
        for nm, gl in gens.items():
            m = metrics(gl, seen, tri, hp)
            cnt = {c: [0, 0] for c in CLS}; kept = 0
            for typ, S_ in (("sem", m["sem"]), ("syn", m["syn"])):
                for g in S_:
                    if g not in cache: cache[g] = nearest(list(g), tr)
                    s, dd = cache[g]
                    if s is None: continue
                    c = classify(list(g), s)
                    if c is None: continue
                    kept += 1; cnt[c][0 if typ == "sem" else 1] += 1
            ps = sum(cnt[c][0] for c in ("subj", "verb", "obj")); pn = sum(cnt[c][1] for c in ("subj", "verb", "obj"))
            out_rows[nm][seed] = {"gram": m["N_gram_d"], "kept": kept, "cnt": cnt, "pool": hf(ps, pn)}
        print("done", n, seed, flush=True)
    out = [f"n={n}, seeds {SEEDS}; HEADFIT = sem/(sem+syn) among distinct grammatical outputs differing from nearest same-length training sentence in ONE contiguous region; mean +- 95% t (t(2)=4.303)",
           "kept = count, share = kept/N_gram_d; pooled = subj+verb+obj; multi (region spans >1 head) counted in kept only",
           "| generator | kept | share | subj | verb | obj | pooled |", "|---|---|---|---|---|---|---|"]
    for nm, rows in out_rows.items():
        f = lambda c: [hf(*rows[s]["cnt"][c]) for s in SEEDS]
        out.append(f"| {nm} | {pm([rows[s]['kept'] for s in SEEDS])} | {pm([rows[s]['kept']/max(rows[s]['gram'],1) for s in SEEDS],3)} | {fmt(f('subj'))} | {fmt(f('verb'))} | {fmt(f('obj'))} | {fmt([rows[s]['pool'] for s in SEEDS])} |")
    out += ["", "Paired difference of pooled HEADFIT (A minus B), * = interval excludes 0"]
    for A_ in ("slot lift", "slot leaf"):
        for B_ in ("sub-ctx2lift", "sub-span", "trigram-c", "sub-syncat", "word gen", "t_swap"):
            x = [out_rows[A_][s]["pool"] - out_rows[B_][s]["pool"] for s in SEEDS]
            m, h = tstat(x)
            out.append(f"{A_} - {B_}: {m:+.3f}+-{h:.3f}" + (" *" if h == h and abs(m) > h else "") + ("" if all(v == v for v in x) else " (nan seed dropped)"))
    out += ["", "obj class raw counts pooled over seeds (sem, syn)"]
    for nm in ("slot lift", "sub-ctx2lift", "sub-span"):
        sm = sum(out_rows[nm][s]["cnt"]["obj"][0] for s in SEEDS); sy = sum(out_rows[nm][s]["cnt"]["obj"][1] for s in SEEDS)
        out.append(f"{nm}: sem={sm}, syn={sy}")
    open(f"experiments/v3/results/story_gen/r238/headfit_n{n}.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))


mainb(int(sys.argv[1]))

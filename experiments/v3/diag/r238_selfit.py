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


def main(n):
    ARMS = ((0, "tree gen"), (1, "tree compose"), (2, "word gen"), (3, "slot lift"), (4, "slot leaf"), (5, "slot root"), (6, "t_swap"))
    gb = "experiments/v3/results/story_gen/r236/n125" if n == 125 else "experiments/v3/results/story_gen/r235"
    res = defaultdict(dict); nvr = defaultdict(dict); examples = []
    global N
    N = n
    for seed in SEEDS:
        tr, seen, tri, hp = train_info(seed)
        d = f"{R}/mb0_s{seed}_n{n}"
        for k, nm in ARMS:
            L = [json.loads(x) for x in open(f"{d}/story_s{seed}_n{n}_arm{k}.jsonl", encoding="utf-8")][1:]
            m = metrics([x["gen"].split() for x in L if x.get("gen")], seen, tri, hp)
            res[nm][seed] = m
            if k in (3, 4): nvr[nm][seed] = nv_restrict(m, tr)
            if k == 3 and n == 1000: examples += [(seed, " ".join(g)) for g in sorted(m["syn"])]
        J = json.load(open(f"{gb}/genbase_g1_s{seed}.json", encoding="utf-8"))
        for nm, key in (("LSTM-c", "lstm"), ("trigram-c", "trigram")):
            res[nm][seed] = metrics([x.split() for x in J[key]["samples_constrained"]], seen, tri, hp)
        for kind in ("syncat", "pos", "ctx2lift", "span", "goldcons"):
            g, f = run_sub(tr, seen, random.Random(seed * 7 + 1), kind)
            res[f"sub-{kind}"][seed] = metrics(g, seen, tri, hp)
        print("done", n, seed, flush=True)
    out = [f"n={n}, seeds {SEEDS}; mean +- 95% t half-width (t(2)=4.303); distinct new sentences, judge = r230 exact",
           "| generator | N_new_d | N_gram_d | N_sem_d | SELFIT | NCh |", "|---|---|---|---|---|---|"]
    for nm, rows in res.items():
        f = lambda k: [rows[s][k] for s in SEEDS]
        out.append(f"| {nm} | {pm(f('N_new_d'))} | {pm(f('N_gram_d'))} | {pm(f('N_sem_d'))} | {pm(f('SELFIT'),3)} | {pm(f('NCh'))} |")
    out += ["", "Paired difference (arm minus sub-syncat, per seed), mean +- 95% t; * = interval excludes 0", "| arm | dSELFIT | dN_sem_d | dNCh |", "|---|---|---|---|"]
    ref = res["sub-syncat"]
    for nm, rows in res.items():
        if nm == "sub-syncat": continue
        cells = []
        for k, d in (("SELFIT", 3), ("N_sem_d", 0), ("NCh", 0)):
            x = [rows[s][k] - ref[s][k] for s in SEEDS]
            cells.append(pm(x, d) + (" *" if abs(mean(x)) > hw(x) else ""))
        out.append(f"| {nm} | " + " | ".join(cells) + " |")
    out += ["", "Slot arms: SELFIT among outputs whose nearest same-length training sentence (Hamming) differs at a noun/verb position (sem,syn,SELFIT per seed)"]
    for nm, rows in nvr.items():
        out.append(f"{nm}: " + "; ".join(f"s{s}: {rows[s][0]},{rows[s][1]},{rows[s][2]:.3f}" for s in SEEDS) + f" | mean SELFIT {pm([rows[s][2] for s in SEEDS],3)}")
    if examples:
        random.Random(0).shuffle(examples)
        out += ["", "8 distinct syn outputs, slot lift n=1000 (seed, sentence):"] + [f"  s{s}: {t}" for s, t in examples[:8]]
    os.makedirs("experiments/v3/results/story_gen/r238", exist_ok=True)
    open(f"experiments/v3/results/story_gen/r238/selfit_n{n}.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))


main(int(sys.argv[1]))

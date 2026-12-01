"""r238c: grammar 2, subject-verb selection across a gap (with-PP / subject RC). Dev seeds 13,17,19 only. usage: r238c_g2far.py <n>"""
import json, math, os, random, sys
from collections import Counter, defaultdict
from statistics import mean, stdev
sys.path.insert(0, "experiments/v3/diag")
import r230_grammar as G1
import r234_grammar2 as G2

LEX = G1.LEX
SEEDS = [13, 17, 19]
R = "experiments/v3/results/story_gen/r238/g2dev"
NS, CAP = 1600, 200
T2 = 4.303
CLS = ("subj-far", "verb-far", "subj-near", "verb-near", "obj", "other")


def syncat(w):
    return ("func", w) if w in G2._FUNC else G1.syncat(w)


def run_sub(tr, seen, rng, kind):
    ctx2 = defaultdict(Counter); ctxL = defaultdict(Counter); ctxR = defaultdict(Counter); span2 = defaultdict(Counter)
    for s in tr:
        t = ["<s>"] + s + ["</s>"]
        for k in range(1, len(t) - 1):
            ctx2[(t[k - 1], t[k + 1])][t[k]] += 1; ctxL[t[k - 1]][t[k]] += 1; ctxR[t[k + 1]][t[k]] += 1
        for a in range(1, len(t) - 1):
            for b in range(a + 1, min(a + 4, len(t))):
                span2[(t[a - 1], t[b])][tuple(t[a:b])] += 1
    bysyn = defaultdict(Counter)
    for s in tr:
        for w in s:
            bysyn[syncat(w)][w] += 1
    gens, fail = [], 0
    for _ in range(NS):
        for _ in range(CAP):
            s = rng.choice(tr); t = ["<s>"] + s + ["</s>"]
            if kind == "span":
                a = rng.randrange(len(s)); b = rng.randrange(a + 1, min(a + 3, len(s)) + 1)
                pool = span2[(t[a], t[b + 1])]; old = tuple(s[a:b])
            else:
                a = rng.randrange(len(s)); b = a + 1; w = s[a]; old = (w,)
                if kind == "ctx2lift":
                    pool = Counter({x: c for x, c in ctx2[(t[a], t[a + 2])].items() if x != w})
                    if not pool: pool = ctxL[t[a]] + ctxR[t[a + 2]]
                else:
                    pool = bysyn[syncat(w)]
                pool = Counter({(x,): c for x, c in pool.items()})
            pool = {y: c for y, c in pool.items() if y != old and 3 <= len(s) - (b - a) + len(y) <= 14}
            if not pool: continue
            y = rng.choices(list(pool), weights=list(pool.values()))[0]
            out = s[:a] + list(y) + s[b:]
            if tuple(out) in seen: continue
            gens.append(out); break
        else:
            fail += 1
    return gens, fail


def npend(t, i):
    """index after Det [Adj] N starting at i, and head index"""
    j = i + 1 + (LEX[t[i + 1]][0] == "adj")
    return j + 1, j


def positions(t):
    """(subj head idx, main verb idx, obj head idx or None, far) from the gold parse of grammatical t."""
    j, sn = npend(t, 0)
    far = False
    if j < len(t) and t[j] == "with":
        far = True; j, _ = npend(t, j + 1)
    elif j < len(t) and t[j] == "that":
        far = True; rv = t[j + 1]; fr = G1.VERBS[LEX[rv][1]][1]; j += 2
        if fr != "vi":
            if fr == "vpp": j += 1
            j, _ = npend(t, j)
    vi = j
    fr = G1.VERBS[LEX[t[vi]][1]][1]; on = None
    if fr != "vi":
        k = vi + 1 + (fr == "vpp"); _, on = npend(t, k)
    return sn, vi, on, far


def classify(g, s):
    ch = [i for i, (a, b) in enumerate(zip(s, g)) if a != b]
    if not ch or ch[-1] - ch[0] + 1 != len(ch): return None
    sn, vi, on, far = positions(g)
    hit = [h for h, p in (("subj", sn), ("verb", vi), ("obj", on)) if p is not None and p in ch]
    if len(hit) != 1: return "other"
    h = hit[0]
    if h == "obj": return "obj"
    return f"{h}-{'far' if far else 'near'}"


def nearest(g, tr):
    best, bd = None, 99
    for s in tr:
        if len(s) != len(g): continue
        d = sum(a != b for a, b in zip(s, g))
        if d < bd: best, bd = s, d
    return best, bd


def hw(xs): return T2 * stdev(xs) / math.sqrt(len(xs))


def tstat(xs):
    xs = [x for x in xs if x == x]
    return (mean(xs), hw(xs)) if len(xs) >= 2 else (float("nan"), float("nan"))


def fmt(xs, d=3):
    m, h = tstat(xs); k = sum(x == x for x in xs)
    return f"{m:.{d}f}+-{h:.{d}f}" + ("" if k == len(xs) else f" (n={k})")


def hf(a, b): return a / (a + b) if a + b else float("nan")


def main(n):
    ARMS = ((0, "tree gen"), (1, "tree compose"), (2, "word gen"), (3, "slot lift"), (4, "slot leaf"), (5, "slot root"), (6, "t_swap"))
    gb = f"{R}/n125" if n == 125 else "experiments/v3/results/story_gen/r235"
    res = defaultdict(dict); verif = []
    for seed in SEEDS:
        tr = [list(s) for s, _ in G2.load_corpus(seed, n)["train"]]
        seen = {tuple(s) for s in tr}
        gens = {}
        for k, nm in ARMS:
            L = [json.loads(x) for x in open(f"{R}/mb0_s{seed}_n{n}/story_s{seed}_n{n}_arm{k}.jsonl", encoding="utf-8")][1:]
            gens[nm] = [x["gen"].split() for x in L if x.get("gen")]
        J = json.load(open(f"{gb}/genbase_g2_s{seed}.json", encoding="utf-8"))
        gens["LSTM-c"] = [x.split() for x in J["lstm"]["samples_constrained"]]
        gens["trigram-c"] = [x.split() for x in J["trigram"]["samples_constrained"]]
        for kind in ("ctx2lift", "span", "syncat"):
            gens[f"sub-{kind}"] = run_sub(tr, seen, random.Random(seed * 7 + 1), kind)[0]
        cache = {}
        for nm, gl in gens.items():
            new = {tuple(g) for g in gl if tuple(g) not in seen}
            cnt = {c: [0, 0] for c in CLS}; kept = 0; ngram = 0; farsyn = Counter()
            for g in new:
                j, why = G2.judge(list(g))
                if j == "non": continue
                ngram += 1
                if g not in cache: cache[g] = nearest(list(g), tr)
                s, d = cache[g]
                if s is None: continue
                c = classify(list(g), s)
                if c is None: continue
                kept += 1; cnt[c][0 if j == "sem" else 1] += 1
                if j == "syn" and c.endswith("far"):
                    farsyn["subject" in why.split("+")] += 1
                    if nm == "slot lift" and len(verif) < 10 and seed == 13 and n == 1000 or (nm == "slot lift" and n == 125 and seed == 13 and len(verif) < 10):
                        verif.append(f"[{c}] {' '.join(g)} | nearest: {' '.join(s)} | judge: {why}")
            fs = sum(cnt[c][0] for c in ("subj-far", "verb-far")); fy = sum(cnt[c][1] for c in ("subj-far", "verb-far"))
            res[nm][seed] = dict(ngram=ngram, kept=kept, cnt=cnt, far=hf(fs, fy), farsyn=farsyn)
        print("done", n, seed, flush=True)
    out = [f"n={n}, grammar 2, seeds {SEEDS}; distinct new grammatical outputs, nearest same-length training sentence, single contiguous region; mean +- 95% t",
           "Table A: kept counts per class (subj-far / verb-far / subj-near / verb-near / obj / other), mean over seeds",
           "| generator | N_gram_d | kept | " + " | ".join(CLS) + " |", "|---|---|---|" + "---|" * len(CLS)]
    for nm, rows in res.items():
        out.append(f"| {nm} | {mean(rows[s]['ngram'] for s in SEEDS):.0f} | {mean(rows[s]['kept'] for s in SEEDS):.0f} | " +
                   " | ".join(f"{mean(sum(rows[s]['cnt'][c]) for s in SEEDS):.0f}" for c in CLS) + " |")
    out += ["", "Table B: HEADFIT = sem/(sem+syn) per class; FAR = subj-far + verb-far pooled", "| generator | " + " | ".join(CLS) + " | FAR |", "|---|" + "---|" * (len(CLS) + 1)]
    for nm, rows in res.items():
        out.append(f"| {nm} | " + " | ".join(fmt([hf(*rows[s]["cnt"][c]) for s in SEEDS]) for c in CLS) + f" | {fmt([rows[s]['far'] for s in SEEDS])} |")
    out += ["", "Paired difference of FAR HEADFIT (A minus B), * = interval excludes 0"]
    for A_ in ("slot lift", "slot leaf"):
        for B_ in ("sub-ctx2lift", "sub-span", "trigram-c", "LSTM-c", "word gen", "t_swap"):
            x = [res[A_][s]["far"] - res[B_][s]["far"] for s in SEEDS]
            m, h = tstat(x)
            out.append(f"{A_} - {B_}: {m:+.3f}+-{h:.3f}" + (" *" if h == h and abs(m) > h else "") + ("" if all(v == v for v in x) else f" (n={sum(v==v for v in x)})"))
    out += ["", "FAR raw counts pooled over seeds (sem, syn)"]
    for nm in ("slot lift", "sub-span", "sub-ctx2lift", "trigram-c"):
        sm = sum(res[nm][s]["cnt"][c][0] for s in SEEDS for c in ("subj-far", "verb-far")); sy = sum(res[nm][s]["cnt"][c][1] for s in SEEDS for c in ("subj-far", "verb-far"))
        out.append(f"{nm}: sem={sm}, syn={sy}")
    out += ["", "FAR syn outputs: judge reason includes main 'subject' violation (True) vs not (False), pooled over seeds, all generators:"]
    tot = Counter()
    for nm in res:
        for s in SEEDS: tot.update(res[nm][s]["farsyn"])
    out.append(str(dict(tot)))
    out += ["", "Verification examples (slot lift, FAR syn, seed 13):"] + verif
    os.makedirs("experiments/v3/results/story_gen/r238", exist_ok=True)
    open(f"experiments/v3/results/story_gen/r238/g2far_n{n}.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))


main(int(sys.argv[1]))

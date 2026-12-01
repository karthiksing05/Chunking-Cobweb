"""Reviewer check for r237: distinct counts, NCh composition, simple non-TRELLIS substitution baselines, better-tuned LSTM."""
import json, os, random, sys, math
from collections import Counter, defaultdict
from statistics import mean, stdev
sys.path.insert(0, "experiments/v3/diag")
import r233_analyse as A
import r235_score as S
G = A.G
SEEDS = [37, 41, 43, 47, 53, 59]
N = 125
R = "experiments/v3/results/story_gen/r237/val"
NS, CAP = 1600, 200
DO_LSTM = "--nolstm" not in sys.argv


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


def run_lstm(tr, seen, seed, hid, emb, drop, temp, bs, pat, use_all_epochs=None):
    import torch, torch.nn as nn
    torch.set_num_threads(1); torch.manual_seed(seed)
    BOS, EOS = "<s>", "</s>"
    V = [BOS, EOS] + sorted({w for s in tr for w in s}); ix = {w: i for i, w in enumerate(V)}
    rng = random.Random(seed); idx = list(range(len(tr))); rng.shuffle(idx)
    nv = max(len(idx) // 10, 1); va, tt = [tr[i] for i in idx[:nv]], [tr[i] for i in idx[nv:]]

    class LM(nn.Module):
        def __init__(s):
            super().__init__(); s.e = nn.Embedding(len(V), emb); s.d = nn.Dropout(drop); s.r = nn.LSTM(emb, hid, 1, batch_first=True); s.o = nn.Linear(hid, len(V))
        def forward(s, x, h=None):
            y, h = s.r(s.d(s.e(x)), h); return s.o(s.d(y)), h

    def batch(Sn):
        L = max(len(s) for s in Sn) + 1
        x = torch.zeros(len(Sn), L, dtype=torch.long); y = torch.full((len(Sn), L), -100, dtype=torch.long)
        for i, s in enumerate(Sn):
            ids = [ix[BOS]] + [ix[w] for w in s] + [ix[EOS]]
            x[i, :len(ids) - 1] = torch.tensor(ids[:-1]); y[i, :len(ids) - 1] = torch.tensor(ids[1:])
        return x, y
    lm = LM(); opt = torch.optim.Adam(lm.parameters(), lr=3e-3, weight_decay=0.0)
    lf = nn.CrossEntropyLoss(ignore_index=-100, reduction="sum")

    def vloss():
        lm.eval()
        with torch.no_grad():
            x, y = batch(va); return lf(lm(x)[0].reshape(-1, len(V)), y.reshape(-1)).item() / (y != -100).sum().item()
    best, bst, bad, ep = 1e9, None, 0, 0
    for ep in range(1, 400):
        lm.train(); o = list(range(len(tt))); rng.shuffle(o)
        for b in range(0, len(o), bs):
            x, y = batch([tt[i] for i in o[b:b + bs]]); opt.zero_grad()
            l = lf(lm(x)[0].reshape(-1, len(V)), y.reshape(-1)) / (y != -100).sum(); l.backward(); opt.step()
        v = vloss()
        if v < best - 1e-4:
            best, bad, bst = v, 0, {k: t.clone() for k, t in lm.state_dict().items()}
        else:
            bad += 1
            if bad >= pat:
                break
    lm.load_state_dict(bst); lm.eval()

    def draw(k):
        with torch.no_grad():
            x = torch.full((k, 1), ix[BOS], dtype=torch.long); h = None; out = [[] for _ in range(k)]; alive = [True] * k
            for _ in range(40):
                lg, h = lm(x, h); x = torch.multinomial(torch.softmax(lg[:, -1] / temp, -1), 1)
                for i in range(k):
                    if alive[i]:
                        w = V[x[i, 0].item()]
                        if w == EOS: alive[i] = False
                        else: out[i].append(w)
                if not any(alive): break
        return out
    cons, pend = [], NS
    for _ in range(CAP):
        if not pend: break
        got = [g for g in draw(pend) if tuple(g) not in seen]; cons += got; pend -= len(got)
    return cons, {"ep": ep, "val": round(best, 3)}


def ci(xs):
    return 2.571 * stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else float("nan")


res = defaultdict(dict)
for seed in SEEDS:
    tr, seen, tri, hp = train_info(seed)
    d = f"{R}/mb0_s{seed}_n{N}"
    for k, nm in ((3, "slot-lift"), (4, "slot-leaf"), (5, "slot-root"), (6, "t_swap"), (2, "wordgen")):
        L = [json.loads(x) for x in open(f"{d}/story_s{seed}_n{N}_arm{k}.jsonl", encoding="utf-8")][1:]
        res[nm][seed] = full([x["gen"].split() for x in L if x.get("gen")], seen, tri, hp)
    J = json.load(open(f"{R}/n125/genbase_g1_s{seed}.json", encoding="utf-8"))
    res["LSTM-c (paper)"][seed] = full([x.split() for x in J["lstm"]["samples_constrained"]], seen, tri, hp)
    for kind in ("ctx2", "ctx2lift", "span", "pos", "syncat", "goldcons"):
        g, f = run_sub(tr, seen, random.Random(seed * 7 + 1), kind)
        res[f"sub-{kind}"][seed] = full(g, seen, tri, hp); res[f"sub-{kind}"][seed]["failed"] = f
    if DO_LSTM:
        for nm, cfg in (("LSTM replica", (128, 64, 0.0, 1.0, 32, 6)), ("LSTM h64 drop.3 bs8 pat20", (64, 32, 0.3, 1.0, 8, 20)),
                        ("LSTM h64 drop.3 bs8 pat20 T.7", (64, 32, 0.3, 0.7, 8, 20)), ("LSTM h128 drop.5 bs8 pat20", (128, 64, 0.5, 1.0, 8, 20)),
                        ("LSTM h128 drop.5 bs8 pat20 T.7", (128, 64, 0.5, 0.7, 8, 20))):
            g, info = run_lstm(tr, seen, seed, *cfg)
            res[nm][seed] = full(g, seen, tri, hp); res[nm][seed]["info"] = info
    print("done seed", seed, flush=True)

ref = res["slot-lift"]
print("| arm | sem_new | sem_new distinct | NCh | sem share|new | NCh types (mean sv/vo/an) | NCh minus slot-lift | sem_distinct minus slot-lift | info |")
for nm, rows in res.items():
    f = lambda k: [rows[s][k] for s in SEEDS]
    semn = f("cnt_sem_new"); semd = f("sem_new_distinct"); nch = f("cnt_NCh"); sh = [x or 0 for x in f("sem")]
    ty = {t: round(mean(rows[s]["NCh_types"].get(t, 0) for s in SEEDS), 1) for t in ("sv", "vo", "an")}
    dn = [rows[s]["cnt_NCh"] - ref[s]["cnt_NCh"] for s in SEEDS]; dd = [rows[s]["sem_new_distinct"] - ref[s]["sem_new_distinct"] for s in SEEDS]
    info = [rows[s].get("info") or rows[s].get("failed") for s in SEEDS]
    print(f"| {nm} | {mean(semn):.0f}+-{ci(semn):.0f} | {mean(semd):.0f}+-{ci(semd):.0f} | {mean(nch):.0f}+-{ci(nch):.0f} | {mean(sh):.3f} | {ty} | {mean(dn):.0f}+-{ci(dn):.0f} | {mean(dd):.0f}+-{ci(dd):.0f} | {info} |", flush=True)

"""Round 235: baseline generators on the controlled grammars, scored exactly as the TRELLIS dialgen arms (r233_newonly's metrics).
usage: r235_genbase.py <g1|g2> <seed> [n=1000] [n_samples=1600] [out.json] [--quick]
Training sentences = the first n of load_corpus(seed, n) (as the TRELLIS runs).  Two samplers:
  trigram : interpolated Kneser-Ney (discount .75), sentence start <s> <s>, end </s>, sampled from the full interpolated distribution;
  lstm    : 1 layer, 128 hidden (embedding 64), trained with Adam on 90% of the n sentences, early stopping (patience 6) on the other 10%
            (held-out loss; best epoch restored), sampled at temperature 1.
Each is run (a) unconstrained: n_samples draws; (b) constrained to new sentences: for each of n_samples slots, redraw until the sentence is
not a training sentence (cap 200 redraws; a slot that hits the cap is dropped and counted in 'failed').  Scores per run: among the written
draws the shares new, and among the new draws sem / syn / non / obj / nh (has a head pair never in training) / NC / NCh as in
r233_newonly; plus counts per n_samples attempts (slots): new, gram_new (sem+syn), sem_new, nh_new, NC, NCh, and attempts used."""
import json
import math
import os
import random
import sys
import time
from collections import Counter

args = [a for a in sys.argv[1:] if not a.startswith("--")]
QUICK = "--quick" in sys.argv
GR, SEED = args[0], int(args[1])
N = int(args[2]) if len(args) > 2 else 1000
NS = int(args[3]) if len(args) > 3 else 1600
OUT = args[4] if len(args) > 4 else f"experiments/v3/results/story_gen/r235/genbase_{GR}_s{SEED}.json"
os.environ["R233_GRAMMAR"] = "g2" if GR == "g2" else "g1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r233_analyse as A  # noqa: E402
import r235_score as S  # noqa: E402

BOS, EOS = "<s>", "</s>"
CAP = 200


def score(gens, slots, attempts, failed, seen, bi, tri, hp):
    return S.score(gens, slots, attempts, failed, seen, tri, hp, A.G.judge, A.heads, A.grams)


# ----------------------------------------------------------------------------------------------- Kneser-Ney trigram
class KN3:
    def __init__(self, sents, D=0.75):
        self.D = D
        self.V = sorted({w for s in sents for w in s} | {EOS})
        c3 = Counter()
        for s in sents:
            t = [BOS, BOS] + list(s) + [EOS]
            for i in range(2, len(t)):
                c3[(t[i - 2], t[i - 1], t[i])] += 1
        # trigram counts; bigram continuation counts N1+(. v w); unigram continuation counts N1+(. w)
        self.c3 = c3
        self.ctx3 = Counter(); self.n1_3 = Counter()
        for (u, v, w), k in c3.items():
            self.ctx3[(u, v)] += k; self.n1_3[(u, v)] += 1
        c2 = Counter((v, w) for (u, v, w) in c3)         # continuation count of (v, w)
        self.c2 = c2
        self.ctx2 = Counter(); self.n1_2 = Counter()
        for (v, w), k in c2.items():
            self.ctx2[v] += k; self.n1_2[v] += 1
        c1 = Counter(w for (v, w) in c2)
        self.c1 = c1; self.tot1 = sum(c1.values())
        self.cache = {}

    def p1(self, w):
        return 0.5 * self.c1.get(w, 0) / self.tot1 + 0.5 / len(self.V)

    def p2(self, v, w):
        n = self.ctx2.get(v, 0)
        if not n:
            return self.p1(w)
        return max(self.c2.get((v, w), 0) - self.D, 0) / n + self.D * self.n1_2[v] / n * self.p1(w)

    def dist(self, u, v):
        key = (u, v)
        if key not in self.cache:
            n = self.ctx3.get(key, 0)
            if n:
                p = [max(self.c3.get((u, v, w), 0) - self.D, 0) / n + self.D * self.n1_3[key] / n * self.p2(v, w) for w in self.V]
            else:
                p = [self.p2(v, w) for w in self.V]
            z = sum(p)
            self.cache[key] = [x / z for x in p]
        return self.cache[key]

    def sample(self, rng, maxlen=40):
        t = [BOS, BOS]
        while len(t) - 2 < maxlen:
            w = rng.choices(self.V, weights=self.dist(t[-2], t[-1]))[0]
            if w == EOS:
                return t[2:]
            t.append(w)
        return t[2:]                                 # unfinished: judged as it stands (non)


def run_trigram(train, seen, rng, ns):
    m = KN3(train)
    free = [m.sample(rng) for _ in range(ns)]
    cons, att, fail = [], 0, 0
    for _ in range(ns):
        for k in range(CAP):
            att += 1
            g = m.sample(rng)
            if tuple(g) not in seen:
                cons.append(g); break
        else:
            fail += 1
    return free, cons, att, fail, {}


# ----------------------------------------------------------------------------------------------- LSTM LM
def run_lstm(train, seen, seed, ns, quick):
    import numpy as np
    import torch
    import torch.nn as nn
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    V = [BOS, EOS] + sorted({w for s in train for w in s})
    ix = {w: i for i, w in enumerate(V)}
    rng = random.Random(seed)
    idx = list(range(len(train))); rng.shuffle(idx)
    nv = max(len(idx) // 10, 1)
    va, tr = [train[i] for i in idx[:nv]], [train[i] for i in idx[nv:]]

    class LM(nn.Module):
        def __init__(self):
            super().__init__()
            self.e = nn.Embedding(len(V), 64); self.r = nn.LSTM(64, 128, 1, batch_first=True); self.o = nn.Linear(128, len(V))

        def forward(self, x, h=None):
            y, h = self.r(self.e(x), h)
            return self.o(y), h

    def batch(S):
        L = max(len(s) for s in S) + 1
        x = torch.zeros(len(S), L, dtype=torch.long); y = torch.full((len(S), L), -100, dtype=torch.long)
        for i, s in enumerate(S):
            ids = [ix[BOS]] + [ix[w] for w in s] + [ix[EOS]]
            x[i, :len(ids) - 1] = torch.tensor(ids[:-1]); y[i, :len(ids) - 1] = torch.tensor(ids[1:])
        return x, y

    lm = LM()
    opt = torch.optim.Adam(lm.parameters(), lr=3e-3)
    lossf = nn.CrossEntropyLoss(ignore_index=-100, reduction="sum")

    def vloss():
        lm.eval()
        with torch.no_grad():
            x, y = batch(va)
            return lossf(lm(x)[0].reshape(-1, len(V)), y.reshape(-1)).item() / (y != -100).sum().item()

    best, best_state, bad, ep = 1e9, None, 0, 0
    hist = []
    for ep in range(1, (3 if quick else 300) + 1):
        lm.train()
        order = list(range(len(tr))); rng.shuffle(order)
        for b in range(0, len(order), 32):
            x, y = batch([tr[i] for i in order[b:b + 32]])
            opt.zero_grad()
            loss = lossf(lm(x)[0].reshape(-1, len(V)), y.reshape(-1)) / (y != -100).sum()
            loss.backward(); opt.step()
        v = vloss(); hist.append(round(v, 4))
        if v < best - 1e-4:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in lm.state_dict().items()}
        else:
            bad += 1
            if bad >= 6:
                break
    lm.load_state_dict(best_state); lm.eval()
    info = {"epochs": ep, "best_val_nll": round(best, 4), "val_hist": hist[-10:], "n_train": len(tr), "n_val": len(va)}

    def draw(k, maxlen=40):
        with torch.no_grad():
            x = torch.full((k, 1), ix[BOS], dtype=torch.long); h = None
            out = [[] for _ in range(k)]; alive = torch.ones(k, dtype=torch.bool)
            for _ in range(maxlen):
                lg, h = lm(x, h)
                x = torch.multinomial(torch.softmax(lg[:, -1], -1), 1)
                for i in range(k):
                    if alive[i]:
                        w = V[x[i, 0].item()]
                        if w == EOS:
                            alive[i] = False
                        else:
                            out[i].append(w)
                if not alive.any():
                    break
        return out

    free = draw(ns)
    cons, att, fail, pending = [], 0, 0, ns
    for _ in range(CAP):
        if not pending:
            break
        att += pending
        got = [g for g in draw(pending) if tuple(g) not in seen]
        cons += got
        pending -= len(got)
    fail = pending
    return free, cons, att, fail, info


def main():
    t0 = time.time()
    C = A.G.load_corpus(SEED, N)
    train = [list(s) for s, _ in C["train"]]
    seen, bi, tri, hp = A.train_sets(SEED, N)
    rng = random.Random(SEED + 3535)
    res = {"grammar": GR, "seed": SEED, "n": N, "n_samples": NS}
    out = {}
    for name in ("trigram", "lstm"):
        if name == "trigram":
            free, cons, att, fail, info = run_trigram(train, seen, rng, NS)
        else:
            free, cons, att, fail, info = run_lstm(train, seen, SEED, NS, QUICK)
        out[name] = {"unconstrained": score(free, NS, NS, 0, seen, bi, tri, hp),
                     "constrained": score(cons, NS, att, fail, seen, bi, tri, hp), "info": info,
                     "samples_unconstrained": [" ".join(g) for g in free], "samples_constrained": [" ".join(g) for g in cons]}
        for k in ("unconstrained", "constrained"):
            r = out[name][k]
            print(name, k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in r.items()}, flush=True)
    res.update(out)
    res["seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(res, fh)
    print("wrote", OUT, res["seconds"], "s")


main()

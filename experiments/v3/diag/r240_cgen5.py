"""Round 240 R2e: R2d (r240_cgen4.py, unchanged) with the Dirichlet concentration beta as an argument (registration: "R2e registration").
usage: r240_cgen5.py <tag> <seed> <n> <betas comma list> <modes comma list of full,none,flat>; full/flat run at each beta, none once
P(x|node) = (n_node(x) + beta P(x|parent)) / (n_node + beta).
Names = own leaves (committed records, count 1). Every read from a leaf is the hierarchical Dirichlet back-off (beta = 1)
P(x|node) = (n_node(x) + P(x|parent)) / (n_node + 1) along the leaf->root path, root Laplace (L.alpha, support size + 1).
Modes: full (beta=1), none (beta=0 = R2c leaf naming), flat (leaf backs off straight to the root).
Sampling uses the exact mixture form of the recursion (level j with weight prod_{i<j} 1/(n_i+1) * n_j/(n_j+1), base with the remaining mass)."""
import bisect
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r230_grammar as G  # noqa: E402
import r240_cgen as R2  # noqa: E402
import r240_cgen2 as R2b  # noqa: E402
import r240_cgen3 as R3  # noqa: E402
import r240_novelty as NV  # noqa: E402
from trellis2.trellis3_r233 import Trellis3R233  # noqa: E402

OUT, LO, HI, TRIES = R2.OUT, R2.LO, R2.HI, R3.TRIES


class Table:
    """node id -> Counter of items; totals; cumulative draw cache."""
    def __init__(self):
        self.c = defaultdict(Counter)
        self.tot = Counter()
        self.cum = {}

    def add(self, path, item):
        for nd in path:
            self.c[nd.id][item] += 1
            self.tot[nd.id] += 1

    def n(self, nid):
        return self.tot.get(nid, 0)

    def draw(self, nid, rng):
        cm = self.cum.get(nid)
        if cm is None:
            items = list(self.c[nid].items())
            cs, t = [], 0
            for _, w in items:
                t += w
                cs.append(t)
            cm = self.cum[nid] = ([k for k, _ in items], cs)
        return cm[0][bisect.bisect_left(cm[1], rng.random() * cm[1][-1])]


def path_of(leaf):
    out, n = [], leaf
    while n is not None:
        out.append(n)
        n = n.parent
    return out                      # leaf ... root


class Gram4(R3.Gram3):
    def __init__(self, L, EXP):
        super().__init__(L, EXP, "leaf", True)
        self.alpha = L.alpha
        self.beta = 1.0
        self.W, self.J, self.Rn = Table(), Table(), Table()     # words / joint word-or-chunk (context tree), rules (content tree)
        for toks, a0, a1 in EXP:
            for e in L.records[a0:a1]:
                kind = R3.committed(e)
                if kind is None or e.leaf is None:
                    continue
                if kind == "w":
                    p = path_of(e.leaf)
                    self.W.add(p, e.token)
                    self.J.add(p, ("w", e.token))
                    continue
                if e.token is not None or e.cleaf is None:
                    continue
                pl, pr = self.part(e.left), self.part(e.right)
                if pl is None or pr is None:
                    continue
                self.J.add(path_of(e.leaf), ("K", self.kname(e)))
                self.Rn.add(path_of(e.cleaf), (pl, pr))
        self.frames = set()
        for toks, a0, a1 in EXP:
            pos = {}
            for e in L.records[a0:a1]:
                if e.token is not None and R3.committed(e) == "w" and e.leaf is not None:
                    pos.setdefault(e.span[0], e.leaf.id)
            if len(pos) == len(toks):
                self.frames.add(tuple(pos[i] for i in range(len(toks))))
        self.sizeW = len(self.W.c[L.ctx.root.id]) + 1
        self.sizeJ = len(self.J.c[L.ctx.root.id]) + 1
        self.sizeR = len(self.Rn.c[L.cnt.root.id]) + 1
        self.ctx_idx, self.cnt_idx = L.concept_index()
        self.croot, self.xroot = L.cnt.root, L.ctx.root

    def al(self, size):
        return self.alpha if self.alpha >= 0 else -self.alpha / size

    def lev(self, tab, leaf, mode):
        """-> (levels [(node id, n)], weights, base weight) for a draw from `leaf`'s read in table tab."""
        path = path_of(leaf)[:-1]
        if mode in ("none", "flat"):
            path = path[:1]
        ns = [tab.n(nd.id) for nd in path]
        ws, rem, b = [], 1.0, self.beta
        for n in ns:
            ws.append(rem * (n / (n + b) if mode != "none" else (1.0 if n > 0 else 0.0)))
            rem = rem * b / (n + b) if mode != "none" else 0.0
            if mode == "none":
                break
        return [(nd.id, n) for nd, n in zip(path, ns)][:len(ws)], ws, rem

    def draw(self, tab, size, root, leaf, mode, rng):
        """-> (item, backoff mass 1/(n_leaf+1) or 0, n_leaf) or None."""
        lv, ws, base = self.lev(tab, leaf, mode)
        tot = sum(ws) + base
        if tot <= 0:
            return None
        t = rng.random() * tot
        item = None
        level = len(lv)
        for j, ((nid, n), w) in enumerate(zip(lv, ws)):
            t -= w
            if t <= 0 and n > 0:
                item = tab.draw(nid, rng)
                level = j
                break
        if item is None:
            if base <= 0:
                return None
            N = tab.n(root.id)
            sup = list(tab.c[root.id])
            if N <= 0:
                return None
            if rng.random() < N / (N + self.al(size) * size):
                item = tab.draw(root.id, rng)
            else:
                item = sup[int(rng.random() * len(sup))]
        n0 = lv[0][1] if lv else 0
        self.last_level = level
        return item, (0.0 if mode == "none" else self.beta / (n0 + self.beta)), n0

    def pw(self, leaf, mode):
        """P_C(w | leaf) as a function (cached path of word counters)."""
        key = ("pw", leaf.id, mode, self.beta)
        f = self.memo.get(key)
        if f is None:
            path = path_of(leaf)[:-1]
            if mode in ("none", "flat"):
                path = path[:1]
            cs = [(self.W.c[nd.id], self.W.n(nd.id)) for nd in path]
            rc, N = self.W.c[self.xroot.id], self.W.n(self.xroot.id)
            al, sz, bt = self.al(self.sizeW), self.sizeW, self.beta

            def f(w, cs=cs, rc=rc, N=N, al=al, sz=sz, mode=mode, bt=bt):
                if mode == "none":
                    c, n = cs[0]
                    return c.get(w, 0) / n if n else 0.0
                p = (rc.get(w, 0) + al) / (N + al * sz)
                for c, n in reversed(cs):
                    p = (c.get(w, 0) + bt * p) / (n + bt)
                return p
            self.memo[key] = f
        return f


class Gated4(R3.Gated):
    def __init__(self, gram, rd, L, mode):
        super().__init__(gram, rd, L)
        self.mode, self.diag, self.info = mode, Counter(), {}

    def frame4(self, rng):
        g, mode, slots = self.g, self.mode, []
        self.cur = {"rule_above": [], "j_above": [], "slot_at_leaf": [], "slot_level": []}

        def expand(part, d):
            if d > R2.MAXD or len(slots) > 30:
                raise LookupError
            if part[0] == "K":
                node = g.cnt_idx[part[1]]
                r = g.draw(g.Rn, g.sizeR, g.croot, node, mode, rng)
                if r is None:
                    raise LookupError
                (l, rr), bm, _ = r
                self.cur["rule_above"].append(g.last_level > 0)
                self.diag["rule_bo"] += bm
                self.diag["rule_n"] += 1
                return (part, [expand(l, d + 1), expand(rr, d + 1)])
            node = g.ctx_idx[part[1]]
            r = g.draw(g.J, g.sizeJ, g.xroot, node, mode, rng)
            if r is None:
                raise LookupError
            item = r[0]
            self.cur["j_above"].append(g.last_level > 0)
            if item[0] == "w":
                cell = [part, None]
                slots.append(cell)
                return cell
            return (part, expand(item[1], d + 1))
        if not g.roots:
            return None
        try:
            der = expand(R2.draw(rng, g.roots), 0)
        except (LookupError, RecursionError, KeyError):
            return None
        return slots, der

    def try1(self, rng):
        self.stat["tries"] += 1
        f = self.frame4(rng)
        if f is None:
            self.stat["frame_fail"] += 1
            return None
        slots, der = f
        if not (LO <= len(slots) <= HI):
            self.stat["length"] += 1
            return None
        g, out = self.g, []
        for i, cell in enumerate(slots):
            c = cell[0]
            leaf = g.ctx_idx[c[1]]
            pw = g.pw(leaf, self.mode)
            M = self.rd.read(out, i == len(slots) - 1)
            l1 = out[-1] if out else R2b.BOS
            ws = {}
            for w, m in M.items():
                if not self.ok(l1, w):
                    continue
                p = pw(w)
                if p > 0:
                    ws[w] = p * m / (self.root[w] / self.rtot)
            Z = sum(ws.values())
            if Z <= 1:
                self.stat["z_abandon"] += 1
                return None
            t = rng.random() * Z
            for w, x in ws.items():
                t -= x
                if t <= 0:
                    break
            out.append(w)
            cell[1] = w
            n0 = g.W.n(leaf.id)
            self.cur["slot_at_leaf"].append(g.W.c[leaf.id].get(w, 0) > 0)
            lvl = next((j for j, nd in enumerate(path_of(leaf)[:-1]) if g.W.c[nd.id].get(w, 0) > 0), None)
            self.cur["slot_level"].append(-1 if lvl is None else lvl)
            self.diag["slot_bo"] += 0.0 if self.mode == "none" else g.beta / (n0 + g.beta)
            self.diag["slot_n"] += 1
            self.diag["word_unseen_at_leaf"] += g.W.c[leaf.id].get(w, 0) == 0
        self.cur["frame_stored"] = tuple(cell[0][1] for cell in slots) in self.g.frames
        return out, der

    def gen(self, rng, seen):
        for k in range(TRIES):
            r = self.try1(rng)
            if r is not None and tuple(r[0]) in seen:
                self.stat["seen_reject"] += 1
            if r is not None and tuple(r[0]) not in seen:
                self.info.setdefault(tuple(r[0]), {**self.cur, "der": R2b.show(r[1])})
                self.stat["ok"] += 1
                self.stat["tries_used"] += k + 1
                return r
        self.stat["failed_attempts"] += 1
        self.stat["tries_used"] += TRIES
        return None


def main():
    tag, seed, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    os.makedirs(OUT, exist_ok=True)
    cfg = json.load(open("experiments/v3/results/story_gen/r214p01/cfg_w5.json"))
    train = [s for s, _ in G.load_corpus(seed, n)["train"]][:n]
    seen = {tuple(s) for s in train}
    t0 = time.time()
    L = Trellis3R233(seed=seed, parse_min_bits=0, **cfg)
    EXP = []
    for s in train:
        a0 = len(L.records)
        L.learn(s, follows=False)
        EXP.append((list(s), a0, len(L.records)))
    print(json.dumps({"seed": seed, "n": n, "learn s": round(time.time() - t0), "records": len(L.records), "alpha": L.alpha}), flush=True)
    L.edge_exact = True
    rd = R2b.Reader(L)
    nvidx = NV.build_index(seen)
    gram = Gram4(L, EXP)
    res = {"seed": seed, "n": n, "conds": {}, "stats": {}, "grammar": {"K": len(gram.rules), "sizes": [gram.sizeW, gram.sizeJ, gram.sizeR]}}
    betas = [float(x) for x in sys.argv[4].split(",")]
    modes = sys.argv[5].split(",")
    for mode in modes:
        for beta in (betas if mode != "none" else [0.0]):
            gram.beta = max(beta, 1.0) if mode == "none" else beta
            key = mode if mode == "none" else "%s_b%g" % (mode, beta)
            g = Gated4(gram, rd, L, mode)
            t1 = time.time()
            res["conds"][key] = R3.run(key, lambda r, s_, g=g: g.gen(r, s_), seen, seed, n)
            st = dict(g.stat)
            st.update({k: float(v) for k, v in g.diag.items()})
            st["secs"] = round(time.time() - t1)
            res["stats"][key] = st
            c = res["conds"][key]
            c["detail"] = []
            for sent, lb in c["sentences"]:
                t = tuple(sent.split())
                inf = g.info.get(t, {})
                c["detail"].append({"s": sent, "label": lb, "dist": NV.nearest(t, nvidx), **inf})
            print(json.dumps({"cond": key, **{k: c[k] for k in ("written", "distinct_new", "syn", "sem", "non")}, "stat": st}), flush=True)
    json.dump(res, open("%s/r2e_%s_s%d_n%d.json" % (OUT, tag, seed, n), "w"), indent=1)


if __name__ == "__main__":
    main()

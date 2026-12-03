"""R22 adversarial review (read-only analysis of the R22 test dumps; no learner is built or run).
usage (compute node): python experiments/v3/diag/r240_r22_review.py  -> results/story_gen/r240/r22/review.json + stdout tables
Checks: re-judge (and an independent g1 judge), reason breakdown, copy / near-copy / within-class swap decomposition, n-gram overlap,
paired statistics under several unit definitions, X-cat == BASE byte identity, X-perm partition check, hgen novelty filter."""
import glob
import hashlib
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict

import scipy.stats as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r230_grammar as G1  # noqa: E402
import r234_grammar2 as G2  # noqa: E402

R22 = "experiments/v3/results/story_gen/r240/r22"
SEEDS = (641, 643, 647, 653, 659, 661)
HI = {"g1": 8, "g2": 14}
ARMS = ("base", "fc", "perm", "id", "cat")
OUT = {}


def train_of(gr, s, n):
    c = G2.load_corpus_full(s, n) if gr == "g2" else G1.load_corpus(s, n)
    return [tuple(x) for x, _ in c["train"][:n]]


def judge(gr):
    return G2.judge if gr == "g2" else G1.judge


# ------------------------------------------------------------------ independent g1 judge (written from the docstring, not the code)
def judge1_ind(t):
    L = G1.LEX
    if any(w not in L for w in t):
        return "non"
    k = [L[w][0] for w in t]

    def np_at(i):
        if i < len(t) and k[i] == "det":
            j = i + 1 + (1 if i + 1 < len(t) and k[i + 1] == "adj" else 0)
            if j < len(t) and k[j] == "n":
                dn, nn = L[t[i]][2], L[t[j]][2]
                if dn == "any" or dn == nn:
                    return j + 1, L[t[j]][1], (t[i + 1] if j == i + 2 else None), nn
        return None
    a = np_at(0)
    if not a:
        return "non"
    i, sty, sadj, snum = a
    if i >= len(t) or k[i] != "v" or L[t[i]][2] != snum:
        return "non"
    verb = L[t[i]][1]
    _, fr, subj, obj, prep = G1.VERBS[verb]
    i += 1
    ok = sty in subj and (sadj is None or sty in G1.ADJ[sadj])
    if fr == "vi":
        return ("sem" if ok else "syn") if i == len(t) else "non"
    if fr == "vpp":
        if i >= len(t) or t[i] != prep:
            return "non"
        i += 1
    b = np_at(i)
    if not b or b[0] != len(t):
        return "non"
    _, oty, oadj, _ = b
    ok = ok and oty in obj and (oadj is None or oty in G1.ADJ[oadj])
    return "sem" if ok else "syn"


def load(gr, s, n, arm):
    p = "%s/test/%s_s%d_n%d/%s/story_s%d_n%d_arm0.jsonl" % (R22, gr, s, n, arm, s, n)
    if not os.path.exists(p):
        return None, None
    raw = open(p, "rb").read()
    gens = []
    for x in raw.decode("utf-8").splitlines()[1:]:
        g = json.loads(x).get("gen")
        gens.append(g)
    return gens, hashlib.md5(raw).hexdigest()


def hgen(gr, s, n):
    fs = glob.glob("%s/hgen/r22hg_test_%s_s%d_n%d.json" % (R22, gr, s, n))
    if not fs:
        return None
    c = json.load(open(fs[0], encoding="utf-8"))["conds"]["h:content:16:0"]
    return c


def ci(d):
    d = [x for x in d if x is not None]
    m = sum(d) / len(d)
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1)) if len(d) > 1 else 0.0
    h = st.t.ppf(0.975, len(d) - 1) * sd / math.sqrt(len(d)) if len(d) > 1 else 0.0
    try:
        w = st.wilcoxon(d).pvalue
    except Exception:
        w = None
    return {"mean": round(m, 4), "ci": round(h, 4), "per_seed": [round(x, 4) for x in d], "pos": sum(x > 0 for x in d),
            "wilcoxon_p": None if w is None else round(w, 4)}


def neighbours(t, T, byhole):
    """training sentences at Hamming distance 1 (same length): list of (i, train word, new word)."""
    out = []
    for i in range(len(t)):
        for w in byhole.get((t[:i], t[i + 1:]), ()):
            if w != t[i]:
                out.append((i, w, t[i]))
    return out


def near1_other(t, T, del1):
    """one insertion or deletion from a training sentence."""
    if t in del1:
        return True
    return any(t[:i] + t[i + 1:] in T for i in range(len(t)))


def ngrams(t, k):
    p = ("<s>",) * (k - 1) + t + ("</s>",)
    return [p[i:i + k] for i in range(len(p) - k + 1)]


def main():
    res = {}
    for gr in ("g1", "g2"):
        J = judge(gr)
        for n in (1000, 125):
            cell = res.setdefault("%s_n%d" % (gr, n), {"seeds": {}})
            for s in SEEDS:
                T_list = train_of(gr, s, n)
                T = set(T_list)
                byhole = defaultdict(set)
                del1 = set()
                frames = defaultdict(set)
                for t in T_list:
                    for i in range(len(t)):
                        byhole[(t[:i], t[i + 1:])].add(t[i])
                        del1.add(t[:i] + t[i + 1:])
                for key, ws in byhole.items():
                    frames[key] = ws
                linked = set()
                for ws in frames.values():
                    ws = sorted(ws)
                    for a in range(len(ws)):
                        for b in range(a + 1, len(ws)):
                            linked.add((ws[a], ws[b]))
                tg = {k: set(g for t in T for g in ngrams(t, k)) for k in (3, 4)}
                fcs = json.load(open("%s/test/%s_s%d_n%d/fc/r22_stats.json" % (R22, gr, s, n), encoding="utf-8"))
                pms = json.load(open("%s/test/%s_s%d_n%d/perm/r22_stats.json" % (R22, gr, s, n), encoding="utf-8"))
                fval, pval = fcs["fval"], pms["fval"]
                sc = {}
                hashes = {}
                for arm in ARMS + ("hgen",):
                    if arm == "hgen":
                        c = hgen(gr, s, n)
                        if c is None:
                            continue
                        sents = [x for x, _ in c["sentences"]]
                        allg = None
                        written = c["written"]
                        in_train = sum(tuple(x.split()) in T for x in sents)
                        badlen = sum(not (3 <= len(x.split()) <= HI[gr]) for x in sents)
                    else:
                        allg, hashes[arm] = load(gr, s, n, arm)
                        if allg is None:
                            continue
                        written = sum(g is not None and g != "" for g in allg)
                        sents = sorted({g for g in allg if g and 3 <= len(g.split()) <= HI[gr] and tuple(g.split()) not in T})
                        in_train = sum(1 for g in allg if g and tuple(g.split()) in T)
                        badlen = 0
                    lab = {x: J(x.split()) for x in sents}
                    N = len(sents)
                    cnt = Counter(v[0] for v in lab.values())
                    ss = cnt["sem"] + cnt["syn"]
                    reasons = Counter()
                    for x, (l, d) in lab.items():
                        if l == "syn":
                            for r in str(d).split("+"):
                                reasons[r] += 1
                    # attempts-weighted (duplicates counted) sem rate
                    if allg is not None:
                        ok = [g for g in allg if g and 3 <= len(g.split()) <= HI[gr] and tuple(g.split()) not in T]
                        att_sem = sum(J(g.split())[0] == "sem" for g in ok) / 1600
                        att_synsem = sum(J(g.split())[0] != "non" for g in ok) / 1600
                    else:
                        att_sem = att_synsem = None
                    # copy decomposition
                    cats = Counter()
                    cats_sem = Counter()
                    novel3 = []
                    all4 = 0
                    for x in sents:
                        t = tuple(x.split())
                        nb = neighbours(t, T, byhole)
                        if nb:
                            if any(fval.get(a) is not None and fval.get(a) == fval.get(b) for _, a, b in nb):
                                c_ = "sub1_sameclass"
                            elif any(((a, b) if a < b else (b, a)) in linked for _, a, b in nb):
                                c_ = "sub1_linked_other"
                            else:
                                c_ = "sub1_other"
                        elif near1_other(t, T, del1):
                            c_ = "indel1"
                        else:
                            c_ = "ed2"
                        cats[c_] += 1
                        cats_sem[c_] += lab[x][0] == "sem"
                        novel3.append(sum(g not in tg[3] for g in ngrams(t, 3)))
                        all4 += all(g in tg[4] for g in ngrams(t, 4))
                    d = {"written": written, "distinct_new": N, "sem": cnt["sem"], "syn": cnt["syn"], "non": cnt["non"],
                         "syn_share": ss / N if N else None, "sem_share": cnt["sem"] / ss if ss else None,
                         "sem_per_new": cnt["sem"] / N if N else None, "att_sem": att_sem, "att_synsem": att_synsem,
                         "reasons": dict(reasons), "in_train_written": in_train, "badlen": badlen,
                         "cats": dict(cats), "cats_sem": dict(cats_sem),
                         "mean_novel_trigrams": sum(novel3) / N if N else None, "all4grams_seen_share": all4 / N if N else None}
                    if gr == "g1":
                        d["indep_judge_disagree"] = sum((judge1_ind(x.split()) != lab[x][0]) for x in sents)
                        # object restriction among syn+sem sentences with an object
                        o_tot = o_ok = 0
                        per_verb = defaultdict(lambda: [0, 0])
                        for x, (l, dd) in lab.items():
                            if l == "non":
                                continue
                            t = x.split()
                            v = next(w for w in t if G1.LEX[w][0] == "v")
                            vb = G1.LEX[v][1]
                            if G1.VERBS[vb][1] == "vi":
                                continue
                            o_tot += 1
                            good = "object" not in str(dd)
                            o_ok += good
                            per_verb[vb][0] += 1
                            per_verb[vb][1] += good
                        d["obj_sentences"], d["obj_ok"] = o_tot, o_ok
                        d["per_verb"] = {k: v for k, v in per_verb.items()}
                    sc[arm] = d
                # overlap FC vs BASE
                fcset = {g for g in load(gr, s, n, "fc")[0] if g}
                bset = {g for g in load(gr, s, n, "base")[0] if g}
                # perm check
                fsz = sorted(Counter(v for v in fval.values() if v).values())
                psz = sorted(Counter(v for v in pval.values() if v).values())
                same = sum(1 for w in fval if fval[w] and pval.get(w) == fval[w])
                fvt = sum(1 for w in fval if fval[w])
                pvt = sum(1 for w in pval if pval[w])
                func_typed_perm = sum(1 for w, v in pval.items() if v and (G1.TAG.get(w) if gr == "g1" else G2.TAG.get(w)) in ("DT", "IN", "WDT"))
                func_typed_fc = sum(1 for w, v in fval.items() if v and (G1.TAG.get(w) if gr == "g1" else G2.TAG.get(w)) in ("DT", "IN", "WDT"))
                cell["seeds"][s] = {"arms": sc, "md5": hashes, "cat_eq_base": hashes.get("cat") == hashes.get("base"),
                                    "fc_eq_base": hashes.get("fc") == hashes.get("base"),
                                    "fc_base_distinct_overlap": len(fcset & bset) / max(1, len(fcset | bset)),
                                    "perm_sizes_equal": fsz == psz, "perm_typed": pvt, "fc_typed": fvt, "perm_same_class_as_fc": same,
                                    "func_typed_perm": func_typed_perm, "func_typed_fc": func_typed_fc,
                                    "partition_equal": fcs["partition"] == pms["partition"], "fc_stale": fcs.get("stale_share"),
                                    "fc_rekeyed": fcs.get("rekeyed"), "fc_coverage": fcs.get("coverage_tokens")}
                if gr == "g1" and n == 1000 and s == 641:
                    cls = defaultdict(list)
                    for w, v in fval.items():
                        if v:
                            cls[v].append(w)
                    cell["classes_s641"] = {k: sorted(v) for k, v in sorted(cls.items(), key=lambda kv: -len(kv[1]))}
                print(gr, n, s, "done", flush=True)
            # paired statistics
            def per(arm, key):
                return [cell["seeds"][s]["arms"].get(arm, {}).get(key) for s in SEEDS]
            stats = {}
            for key in ("sem_share", "sem_per_new", "syn_share", "att_sem", "distinct_new", "sem"):
                for a, b in (("fc", "base"), ("fc", "perm"), ("fc", "id"), ("perm", "base"), ("id", "base"), ("hgen", "base"), ("hgen", "fc")):
                    x, y = per(a, key), per(b, key)
                    if None in x or None in y:
                        continue
                    stats["%s:%s-%s" % (key, a, b)] = ci([p - q for p, q in zip(x, y)])
            cell["paired"] = stats
            # copy decomposition, pooled means per seed
            dec = {}
            for arm in ARMS + ("hgen",):
                rows = [cell["seeds"][s]["arms"].get(arm) for s in SEEDS]
                if None in rows:
                    continue
                dd = {}
                for c_ in ("sub1_sameclass", "sub1_linked_other", "sub1_other", "indel1", "ed2"):
                    dd[c_] = {"share_of_new": sum(r["cats"].get(c_, 0) / r["distinct_new"] for r in rows) / len(rows),
                              "sem_per_new": sum(r["cats_sem"].get(c_, 0) / r["distinct_new"] for r in rows) / len(rows),
                              "sem_rate": (sum(r["cats_sem"].get(c_, 0) for r in rows) / max(1, sum(r["cats"].get(c_, 0) for r in rows)))}
                dec[arm] = dd
            cell["decomp"] = dec
            OUT.update(res)
    # hand-check samples (g1 n=1000)
    rng = random.Random(22)
    pool_fc, pool_b = [], []
    for s in SEEDS:
        T = set(train_of("g1", s, 1000))
        for arm, pool, want in (("fc", pool_fc, "sem"), ("base", pool_b, "syn")):
            gs = sorted({g for g in load("g1", s, 1000, arm)[0] if g and tuple(g.split()) not in T and 3 <= len(g.split()) <= 8})
            pool += [(s, g, G1.judge(g.split())) for g in gs if G1.judge(g.split())[0] == want]
    res["hand_fc_sem"] = rng.sample(pool_fc, 20)
    res["hand_base_syn"] = rng.sample(pool_b, 20)
    # timestamps
    res["mtime_dev_txt"] = os.path.getmtime(R22 + "/r22_dev.txt")
    json.dump(res, open(R22 + "/review.json", "w", encoding="utf-8"), indent=1, default=str)
    print("wrote", R22 + "/review.json")


if __name__ == "__main__":
    main()

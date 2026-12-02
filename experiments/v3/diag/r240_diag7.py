"""Round 240 R6 diagnosis (no new mechanism; nothing tuned): why chunk frames on grammar 2 write verb-less subject phrases and no
new consistent structures.  usage: r240_diag7.py <seed> <n> <tries per arm> [<reparse sentences>]
Builds the learner exactly as r240_cgen9.py (g2) and reports:
 A  committed analyses of training sentences: tree check, bracketings (RC / with / at), gold subject / predicate / RC / PP recall,
    top split = subject | predicate; Viterbi-child vs committed-child mismatch (rules read e.left / e.right = Viterbi children).
 B  where-it-stands mixing: committed sentence-initial composites WITH the main verb (clause prefixes) vs WITHOUT (subject
    prefixes): share of context classes (own leaf; R5 count name kc=2; R6 pair kc=2,kK=8) holding both; main-verb word slots:
    share of the slot class's committed words that are not verbs.
 C  generation trace (R6 full 2:2:8, R5 full 2:2, stored frame 2:2, leaf): raw tries (no new-filter); for every output the first
    place the main verb is lost along the derivation (rule drawn from composites without it / chunk substituted from composites
    without it / main-verb slot filled by a non-verb / none); tabulated for outputs judged non:'verb'.
 D  one-swap reachability: replace one committed composite of a training sentence by another committed composite of the same
    class (own context leaf; R5 name; R6 pair; gold oracle = subject <-> subject, predicate <-> predicate of the same number);
    distinct results, syn share, sem with a new structure.
 E  re-parse with final memory (L.parse, read-only): the same constituent metrics as A on the first <reparse> sentences.
Main verb = last verb of the sentence (grammar 2: relative-clause verbs precede it; objects / PPs hold no verbs).
Writes results/story_gen/r240/diag7_s<seed>_n<n>.json and .txt"""
import json
import os
import random
import sys
import time
import types
from collections import Counter, defaultdict

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r230_grammar as G1  # noqa: E402
import r234_grammar2 as G2  # noqa: E402
import r240_cgen as R2  # noqa: E402
import r240_cgen2 as R2b  # noqa: E402
import r240_cgen3 as R3  # noqa: E402
import r240_cgen6 as R6  # noqa: E402
import r240_cgen8 as R8  # noqa: E402
import r240_cgen9 as R9  # noqa: E402
from trellis2.trellis3_r233 import Trellis3R233  # noqa: E402

OUT = R2.OUT
INF = float("inf")
LEX = G1.LEX
TAG = G2.TAG


def is_verb(w):
    return w in LEX and LEX[w][0] == "v"


def mv_index(toks):
    vs = [i for i, w in enumerate(toks) if is_verb(w)]
    return vs[-1] if vs else None


def shape(toks):
    return tuple(TAG.get(w, "?") for w in toks)


def brackets(toks, spans):
    """bracket string of a binary tree given its composite spans."""
    spans = sorted(spans, key=lambda s: (s[0], -(s[1] - s[0])))
    opens, closes = Counter(), Counter()
    for a, b in spans:
        opens[a] += 1
        closes[b] += 1
    out = []
    for i, w in enumerate(toks):
        out.append("[" * opens[i] + w)
        out[-1] += "]" * closes[i + 1]
    return " ".join(out)


def gold_parts(toks):
    """dict of named gold spans: subj (0, mv), pred (mv, n), rc (that .. mv), with-PP / at-PP spans, construction flags."""
    n, m = len(toks), mv_index(toks)
    d = {"subj": (0, m), "pred": (m, n), "flags": []}
    if "that" in toks[:m]:
        d["rc"] = (toks.index("that"), m)
        d["flags"].append("rc")
    if "with" in toks[:m]:
        d["flags"].append("with_subj")
        d["withpp_subj"] = (toks.index("with"), m)
    if "with" in toks[m:]:
        d["flags"].append("with_obj")
    if "at" in toks[m:]:
        d["flags"].append("at")
        a = m + toks[m:].index("at")
        d["atpp"] = (a, n)
    if not d["flags"]:
        d["flags"].append("plain")
    return d


def tree_metrics(sents, spansets):
    """recall of gold subject / predicate / rc / PPs, top split, gold-constituent recall+precision (G2.gold), by construction."""
    acc = defaultdict(Counter)
    for toks, sp in zip(sents, spansets):
        n = len(toks)
        g = gold_parts(toks)
        gs = G2.gold(toks)
        top = [s for s in sp if s != (0, n)]
        # top split = k such that (0,k) and (k,n) are both children of the root: the one span (0,k) with (k,n) also present or unit
        kids = [b for a, b in sp if a == 0 and b < n]
        k = max(kids) if kids else 1
        for cls in g["flags"] + ["all"]:
            c = acc[cls]
            c["sents"] += 1
            c["subj"] += (g["subj"] in sp) or (g["subj"][1] - g["subj"][0] < 2)
            c["pred"] += (g["pred"] in sp) or (g["pred"][1] - g["pred"][0] < 2)
            c["topsplit_subj_pred"] += (k == g["subj"][1])
            if "rc" in g:
                c["rc_n"] += 1
                c["rc"] += g["rc"] in sp
            if "withpp_subj" in g:
                c["wpp_n"] += 1
                c["wpp"] += g["withpp_subj"] in sp
            if "atpp" in g:
                c["at_n"] += 1
                c["at"] += g["atpp"] in sp
            c["gold_n"] += len(gs)
            c["gold_hit"] += len(gs & set(top))
            c["pred_n"] += len([s for s in top if s[1] - s[0] >= 2])
            c["pred_hit"] += len(gs & set(top))
            c["prefix_from0"] += sum(1 for a, b in top if a == 0)
            c["comps"] += len(top)
    out = {}
    for cls, c in acc.items():
        s = max(c["sents"], 1)
        out[cls] = {"sents": c["sents"], "subj": c["subj"] / s, "pred": c["pred"] / s, "top=subj|pred": c["topsplit_subj_pred"] / s,
                    "rc": c["rc"] / c["rc_n"] if c["rc_n"] else None, "with_pp_subj": c["wpp"] / c["wpp_n"] if c["wpp_n"] else None,
                    "at_pp": c["at"] / c["at_n"] if c["at_n"] else None,
                    "gold_recall": c["gold_hit"] / max(c["gold_n"], 1), "precision": c["pred_hit"] / max(c["pred_n"], 1),
                    "share_of_composites_starting_at_0": c["prefix_from0"] / max(c["comps"], 1)}
    return out


def main():
    seed, n, T = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    NR = int(sys.argv[4]) if len(sys.argv) > 4 else 300
    cfg = json.load(open("experiments/v3/results/story_gen/r214p01/cfg_w5.json"))
    train = [s for s, _ in G2.load_corpus_full(seed, n)["train"]][:n]
    R6.LO, R6.HI, R2.MAXD = 3, 14, 20
    seen = {tuple(s) for s in train}
    tshapes = {shape(s) for s in train}
    t0 = time.time()
    L = Trellis3R233(seed=seed, parse_min_bits=0, **cfg)
    EXP = []
    for s in train:
        a0 = len(L.records)
        L.learn(s, follows=False)
        EXP.append((list(s), a0, len(L.records)))
    print(json.dumps({"learn s": round(time.time() - t0), "records": len(L.records)}), flush=True)
    L.edge_exact = True
    res = {"seed": seed, "n": n}
    txt = []

    def say(*a):
        s = " ".join(str(x) for x in a)
        txt.append(s)
        print(s, flush=True)

    # ------------------------------------------------------------------ A committed analyses
    comm = []                 # per sentence: list of committed composite records
    bad_tree, mism, vit_uncommitted, nchild = 0, 0, 0, 0
    for toks, a0, a1 in EXP:
        cs = [e for e in L.records[a0:a1] if e.token is None and R3.committed(e) == "c"]
        comm.append(cs)
        sp = {e.span for e in cs}
        if len(cs) != len(toks) - 1 or (0, len(toks)) not in sp or len(sp) != len(cs):
            bad_tree += 1
        bysp = {e.span: e for e in cs}
        for e in cs:
            for ch in (e.left, e.right):
                if ch.token is None:
                    nchild += 1
                    ce = bysp.get(ch.span)
                    if ce is None or ce.split != ch.split:
                        mism += 1
                    if R3.committed(ch) != "c":
                        vit_uncommitted += 1
    spansets = [{e.span for e in cs} for cs in comm]
    res["A_tree"] = {"sentences": len(EXP), "not_a_full_binary_tree": bad_tree, "composite_children": nchild,
                     "child_split_differs_from_committed_split": mism, "child_record_not_committed": vit_uncommitted}
    say("A tree check", json.dumps(res["A_tree"]))
    res["A_metrics"] = tree_metrics(train, spansets)
    say("A committed-tree metrics by construction:")
    for cls, m in sorted(res["A_metrics"].items()):
        say("  ", cls, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()}))
    # bracketing examples
    ex = {"rc": [], "with_subj": [], "with_obj": [], "at": [], "plain": []}
    for i, toks in enumerate(train):
        for f in gold_parts(toks)["flags"]:
            if f in ex and len(ex[f]) < 4:
                ex[f].append(i)
    res["A_examples"] = []
    say("A committed bracketings (gold subject | predicate marked by ||):")
    for f, ids in ex.items():
        for i in ids:
            toks = train[i]
            m = mv_index(toks)
            b = brackets(toks, spansets[i])
            res["A_examples"].append([f, " ".join(toks), b])
            say("  %-9s %s   ||gold: %s || %s" % (f, b, " ".join(toks[:m]), " ".join(toks[m:])))

    # ------------------------------------------------------------------ B where-it-stands mixing
    g5 = R8.Gram8(L, EXP, 2, 2, True)
    g6 = R9.Gram9(L, EXP, 2, 2, 8, True)
    gl = R8.Gram8(L, EXP, INF, INF, True)
    schemes = {"own_leaf": lambda e: ("C", e.leaf.id), "R5_C_kc2": lambda e: g5.cname(e), "R6_P_kc2_kK8": lambda e: g6.part(e)}
    res["B"] = {}
    for nm, f in schemes.items():
        cls = defaultdict(Counter)
        for (toks, a0, a1), cs in zip(EXP, comm):
            m = mv_index(toks)
            for e in cs:
                if e.span[0] != 0 or e.span[1] == len(toks) or e.leaf is None:
                    continue
                kind = "clause_prefix" if e.span[1] > m else "subject_prefix"
                cls[f(e)][kind] += 1
        both = [c for c in cls.values() if c["clause_prefix"] and c["subject_prefix"]]
        w_cp = sum(c["clause_prefix"] for c in cls.values())
        w_cp_mixed = sum(c["clause_prefix"] for c in both)
        res["B"][nm] = {"classes": len(cls), "classes_with_both": len(both), "clause_prefixes": w_cp,
                        "clause_prefixes_in_mixed_classes": w_cp_mixed,
                        "subject_prefixes": sum(c["subject_prefix"] for c in cls.values()),
                        "subject_prefixes_in_mixed_classes": sum(c["subject_prefix"] for c in both)}
        say("B sentence-initial composites by class (%s):" % nm, json.dumps(res["B"][nm]))
    # main-verb word slots
    for nm, gg in (("R5_C_kc2", g5), ("own_leaf", gl)):
        role = defaultdict(Counter)
        for (toks, a0, a1) in EXP:
            m = mv_index(toks)
            for e in L.records[a0:a1]:
                if e.token is None or e.leaf is None or R3.committed(e) != "w":
                    continue
                i = e.span[0]
                r = "MV" if i == m else ("verb" if is_verb(e.token) else e.token if e.token in ("that", "with", "at") else TAG[e.token])
                role[gg.cname(e)][r] += 1
        mvc = [c for c in role.values() if c["MV"]]
        tot = sum(sum(c.values()) for c in mvc)
        non = sum(sum(v for k, v in c.items() if k not in ("MV", "verb")) for c in mvc)
        nonmix = Counter()
        for c in mvc:
            for k, v in c.items():
                if k not in ("MV", "verb"):
                    nonmix[k] += v
        res["B"]["mv_slots_" + nm] = {"classes_holding_MV": len(mvc), "words_in_them": tot, "non_verbs": non, "non_verb_kinds": dict(nonmix)}
        say("B main-verb slot classes (%s):" % nm, json.dumps(res["B"]["mv_slots_" + nm]))

    # ------------------------------------------------------------------ C generation trace
    rd = R2b.Reader(L)
    res["C"] = {}
    arms = [("R6_full_2_2_8", g6, "full"), ("R5_full_2_2", g5, "full"), ("stored_2_2", R8.Gram8(L, EXP, 2, 2, True), "stored"), ("leaf", gl, "full")]
    for arm, gram, mode in arms:
        # provenance of the names this grammar uses
        rule_src, chunk_src = defaultdict(Counter), defaultdict(Counter)
        for (toks, a0, a1), cs in zip(EXP, comm):
            m = mv_index(toks)
            for e in cs:
                if e.cleaf is None or e.leaf is None:
                    continue
                pl, pr = gram.part(e.left), gram.part(e.right)
                if pl is None or pr is None:
                    continue
                K = gram.kname(e)
                side = "L" if e.span[0] <= m < e.left.span[1] else ("R" if e.right.span[0] <= m < e.span[1] else "none")
                rule_src[(K, pl, pr)][side] += 1
                if e.span == (0, len(toks)):
                    rule_src[(K, pl, pr)]["sent"] += 1
                has = e.span[0] <= m < e.span[1]
                chunk_src[(gram.cname(e), K)][has] += 1
                P = gram.part(e)
                if P is not None and P[0] == "P":
                    chunk_src[(P, K)][has] += 1
        last = {}
        if mode == "stored":
            def sf(self, rng, last=last):
                slots = []

                def sub(p):
                    if p.token is None:
                        if p.cleaf is None:
                            raise LookupError
                        return (self.kname(p), [sub(p.left), sub(p.right)])
                    if p.leaf is None:
                        raise LookupError
                    cell = [self.cname(p), None]
                    slots.append(cell)
                    return cell
                e = self.sents[int(rng.random() * len(self.sents))]
                last["e"] = e
                try:
                    der = sub(e)
                except (LookupError, AttributeError):
                    return None
                return slots, der
            gram.stored_frame = types.MethodType(sf, gram)
        g = R8.Gated8(gram, rd, L, mode)
        R2b.show = R9.make_show(gram)
        rng = random.Random("diag7-%d-%d-%s" % (seed, n, arm))
        outs = []
        t1 = time.time()
        for _ in range(T):
            r = g.try1(rng)
            if r is None:
                continue
            words, der = r
            ev = []
            if mode == "stored":
                e = last["e"]
                src = train[[i for i, (tk, a0, a1) in enumerate(EXP) if a0 <= e.rid < a1][0]]
                m = mv_index(src)
                ev.append(("stored_mv_slot", words[m], is_verb(words[m]), " ".join(src)))
            else:
                def tr(node, exp, root=False):
                    if isinstance(node, list):
                        if exp:
                            ev.append(("slot", node[1], is_verb(node[1])))
                        return
                    part, sub = node
                    if part[0] == "K":
                        l, r_ = sub
                        src = rule_src.get((part, l[0], r_[0]), Counter())
                        if root:
                            ev.append(("root_rule_sent_share", src["sent"] / max(src["L"] + src["R"] + src["none"], 1)))
                        if exp:
                            tot = src["L"] + src["R"] + src["none"]
                            side = max(("L", "R", "none"), key=lambda s: src[s]) if tot else "none"
                            if side == "none":
                                ev.append(("rule_without_mv", round(src["none"] / max(tot, 1), 2), "root" if root else "inner"))
                            tr(l, exp and side == "L")
                            tr(r_, exp and side == "R")
                        else:
                            tr(l, False)
                            tr(r_, False)
                        return
                    K2 = sub[0]
                    if exp:
                        cs_ = chunk_src.get((part, K2), Counter())
                        tot = cs_[True] + cs_[False]
                        if tot and cs_[True] / tot < 0.5:
                            ev.append(("substituted_chunk_without_mv", round(cs_[True] / tot, 2)))
                            tr(sub, False)
                            return
                    tr(sub, exp)
                tr(der, True, root=True)
            outs.append((tuple(words), ev, R2b.show(der) if mode != "stored" else None))
        secs = round(time.time() - t1)
        # tabulate
        lab = {}
        for w, _, _ in outs:
            if w not in lab:
                lab[w] = G2.judge(list(w))
        verbless = [(w, ev, d) for w, ev, d in outs if lab[w] == ("non", "verb")]
        cause = Counter()
        causes_all = Counter()
        for w, ev, d in outs:
            first = next((x[0] for x in ev if x[0] in ("rule_without_mv", "substituted_chunk_without_mv")), None)
            if first is None:
                sl = [x for x in ev if x[0] in ("slot", "stored_mv_slot")]
                first = ("mv_slot_filled_by_" + ("verb" if sl[0][2] else "nonverb")) if sl else "no_mv_slot_reached"
            elif first == "rule_without_mv":
                r0 = next(x for x in ev if x[0] == "rule_without_mv")
                first += "_" + r0[2]
            causes_all[first] += 1
            if lab[w] == ("non", "verb"):
                cause[first] += 1
        fillers = Counter()
        for w, ev, d in verbless:
            for x in ev:
                if x[0] == "slot" and not x[2] or x[0] == "stored_mv_slot" and not x[2]:
                    fillers[x[1]] += 1
        rootsent = [x[1] for _, ev, _ in outs for x in ev if x[0] == "root_rule_sent_share"]
        lens = Counter(len(w) for w, _, _ in outs)
        dist = set(w for w, _, _ in outs)
        newsem = [w for w in dist if lab[w][0] == "sem" and shape(w) not in tshapes]
        long_ok = sum(1 for w in dist if len(w) >= 10 and lab[w][0] != "non")
        rr = random.Random("ex-" + arm)
        vb_ex = [[" ".join(w), [list(map(str, x)) for x in ev], d] for w, ev, d in rr.sample(verbless, min(8, len(verbless)))]
        res["C"][arm] = {"tries": T, "outputs": len(outs), "distinct": len(dist), "secs": secs,
                         "label_counts_distinct": dict(Counter(lab[w][0] for w in dist)),
                         "nonverb_distinct": sum(1 for w in dist if lab[w] == ("non", "verb")),
                         "verbless_outputs": len(verbless), "verbless_first_loss": dict(cause), "all_outputs_first_loss": dict(causes_all),
                         "mv_slot_nonverb_fillers_in_verbless": dict(fillers.most_common(12)),
                         "root_rule_sentence_share_mean": sum(rootsent) / len(rootsent) if rootsent else None,
                         "root_rule_no_sentence_source": sum(1 for x in rootsent if x == 0) / len(rootsent) if rootsent else None,
                         "length_hist": dict(sorted(lens.items())), "distinct_len>=10_syn_consistent": long_ok,
                         "distinct_new_structure_sem": len(newsem), "new_structure_sem_examples": [" ".join(w) for w in newsem[:10]],
                         "verbless_examples": vb_ex}
        say("C", arm, json.dumps({k: v for k, v in res["C"][arm].items() if k not in ("verbless_examples", "new_structure_sem_examples")}))
        for x in vb_ex[:5]:
            say("    verbless:", x[0], "| events:", x[1], "|", x[2])

    # ------------------------------------------------------------------ D one-swap reachability
    mvs = [mv_index(t) for t in train]
    inst = []                # (sentence idx, record)
    for si, cs in enumerate(comm):
        for e in cs:
            if e.span != (0, len(train[si])) and e.leaf is not None:
                inst.append((si, e))
    res["D"] = {}
    schemes_d = dict(schemes)
    for nm, f in list(schemes_d.items()) + [("gold_oracle", None)]:
        groups = defaultdict(list)
        if f is None:
            for si, toks in enumerate(train):
                m = mvs[si]
                num = LEX[toks[m]][2]
                groups[("subj", num)].append((si, (0, m)))
                groups[("pred", num)].append((si, (m, len(toks))))
        else:
            for si, e in inst:
                groups[f(e)].append((si, e.span))
        rng = random.Random("swap-%s" % nm)
        made, swaps = {}, 0
        for key, mem in groups.items():
            if len(mem) < 2:
                continue
            for si, (a, b) in mem:
                for _ in range(10):
                    sj, (c, d) = mem[int(rng.random() * len(mem))]
                    if sj == si:
                        continue
                    new = tuple(train[si][:a]) + tuple(train[sj][c:d]) + tuple(train[si][b:])
                    swaps += 1
                    if new in seen or not 3 <= len(new) <= 14 or new in made:
                        continue
                    made[new] = G2.judge(list(new))
        c = Counter(v[0] for v in made.values())
        ns = [w for w, v in made.items() if v[0] == "sem" and shape(w) not in tshapes]
        nsn = Counter(v[1] for w, v in made.items() if v[0] == "non" and shape(w) not in tshapes)
        res["D"][nm] = {"classes": len(groups), "swaps": swaps, "distinct_new": len(made), "syn_share": (c["syn"] + c["sem"]) / max(len(made), 1),
                        "sem": c["sem"], "new_structure_sem": len(ns), "new_structure_non_detail": dict(nsn.most_common(6)),
                        "new_structure_sem_examples": [" ".join(w) for w in ns[:6]]}
        say("D one-swap", nm, json.dumps(res["D"][nm]))

    # ------------------------------------------------------------------ E re-parse with final memory
    t2 = time.time()
    rsp, rs = [], []
    for toks in train[:NR]:
        r = L.parse(toks)
        rsp.append({(i, j) for i, k, j in r["chosen"]})
        rs.append(toks)
    res["E_reparse_metrics"] = tree_metrics(rs, rsp)
    res["E_committed_same_sentences"] = tree_metrics(rs, spansets[:NR])
    res["E_secs"] = round(time.time() - t2)
    say("E re-parse with final memory (first %d sentences), vs committed on the same sentences:" % NR)
    for cls in sorted(res["E_reparse_metrics"]):
        a, b = res["E_reparse_metrics"][cls], res["E_committed_same_sentences"][cls]
        say("  ", cls, "reparse", json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in a.items()}))
        say("  ", cls, "commit ", json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in b.items()}))
    res["E_examples"] = []
    for f, ids in ex.items():
        for i in ids:
            if i < NR:
                res["E_examples"].append([f, brackets(train[i], rsp[i])])
                say("  reparse %-9s %s" % (f, brackets(train[i], rsp[i])))
    json.dump(res, open("%s/diag7_s%d_n%d.json" % (OUT, seed, n), "w"), indent=1)
    open("%s/diag7_s%d_n%d.txt" % (OUT, seed, n), "w", encoding="utf-8").write("\n".join(txt) + "\n")


if __name__ == "__main__":
    main()

"""R25 diagnosis (registry "R25 diagnosis registration"): where does a with-PP / RC unit enter R20's predicate slot on the gold-unit memory?
Analysis only; no learner or generator change.
usage: r240_r25.py cell <seed>   -> results/story_gen/r240/r25/cell_s<seed>.json   (needs the learner: run on a compute node)
       r240_r25.py agg           -> results/story_gen/r240/r25/diag.txt, diag.json
cell: rebuilds the Stage 0 memory (Trellis3R233(force="gold", force_gold=G2.gold), cfg_w5, parse_min_bits 0, one pass over the first 1000
g2 training sentences), builds Gram7 (content, k=2) and Gram8 (context, kc=2, k=2) exactly as r240_hgen, indexes the committed records by
gold type (r240_r24d.ctype), reads R20's derivations from the Stage 0 dumps, and (reproduction check) reruns R20 (B=16/lc=0 content,
B=4/lc=0 context) and compares sentences, labels and derivations with the dumps.
Measures per naming:
 L1  slot naming: concept naming the 2nd part of the top-level subject-predicate rules (committed whole-sentence records whose left part
     spans a gold subject NP): gold-type distribution of the committed units filed under it (gram.part(e) == concept); pooled over distinct
     concepts, and weighted by the top rules' counts.
 L2  rule choice: for sentences with judge detail 'verb' (and, for reference, syn/sem sentences): the predicate-slot rule R20 chose
     (K, left name, right name read off the derivation); its training instances (committed composites with that kname and part names);
     majority non-VP = more than half of the instances have gold type other than VP.
 L3  fill: rule VP-majority (not L2) but the first word of the predicate slot is not a verb (with / that / determiner / other).
 plus the L1 flag per sentence (the predicate concept holds non-VP units: share > 0, share >= .5).
Exclusive attribution of a verb-error sentence: L2 if the chosen rule is non-VP-majority; else L3 if the predicate starts with a non-verb;
else 'other' (predicate starts with a verb; the error is elsewhere).  A word-filled predicate slot (no rule) is L3w when the word is not a verb."""
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r234_grammar2 as G2  # noqa: E402
import r240_cgen as R2  # noqa: E402
import r240_cgen2 as R2b  # noqa: E402
import r240_cgen3 as R3  # noqa: E402
import r240_cgen6 as R6  # noqa: E402
import r240_cgen7 as R7  # noqa: E402
import r240_cgen8 as R8  # noqa: E402
import r240_hgen as H  # noqa: E402
from trellis2.trellis3_r233 import Trellis3R233  # noqa: E402

OUT = "experiments/v3/results/story_gen/r240/r25"
DUMP = "experiments/v3/results/story_gen/r240/r24/stage0/r20_s0_g2_s%d_n1000.json"
CFG = "experiments/v3/results/story_gen/r214p01/cfg_w5.json"
CONDS = {"content": "h:content:16:0", "context": "h:context:4:0"}
SEEDS = (13, 17, 19)
TAG = G2.TAG
N = 1000
CLS = ("VP", "with-PP", "RC", "NP", "other")


def ctype(t, a, b):          # r240_r24d.ctype (= r240_r20_constituents.ctype), verbatim
    w0 = t[a]
    tg = TAG.get(w0, "?")
    if w0 in {"with", "at"} or tg == "IN":
        return "PP"
    if w0 == "that":
        return "RC"
    if tg == "VB":
        return "VP"
    if tg in ("DT",):
        seg = t[a:b]
        if "that" in seg:
            return "NP+RC"
        if "with" in seg:
            return "NP+with"
        return "NP"
    return "other(%s)" % tg


def gclass(t, a, b):
    """5 summary classes + raw type of the gold type of span (a, b) of sentence t."""
    ty = ctype(t, a, b)
    if ty == "VP":
        return "VP", ty
    if ty == "PP":
        return ("with-PP" if t[a] == "with" else "other"), ("with-PP" if t[a] == "with" else "at-PP")
    if ty == "RC":
        return "RC", ty
    if ty.startswith("NP"):
        return "NP", ty
    return "other", ty


# ---------------------------------------------------------------------------------------------- derivation strings
def parse_der(s):
    pos = [0]
    rx = re.compile(r"([KC])(\d+)(?:\[\d+[yw]\])?")

    def node():
        m = rx.match(s, pos[0])
        kind, i = m.group(1), int(m.group(2))
        pos[0] = m.end()
        c = s[pos[0]]
        if c == "(":
            pos[0] += 1
            ch = []
            while s[pos[0]] != ")":
                if s[pos[0]] == " ":
                    pos[0] += 1
                    continue
                ch.append(node())
            pos[0] += 1
            return ("K", i, ch)
        if c == "{":
            pos[0] += 1
            sub = node()
            assert s[pos[0]] == "}"
            pos[0] += 1
            return ("CC", i, sub)
        assert c == ":"
        pos[0] += 1
        m2 = re.compile(r"[^ ){}]+").match(s, pos[0])
        pos[0] = m2.end()
        return ("W", i, m2.group(0))
    r = node()
    assert pos[0] == len(s), s
    return r


def words_of(d):
    if d[0] == "W":
        return [d[2]]
    if d[0] == "CC":
        return words_of(d[2])
    return [w for c in d[2] for w in words_of(c)]


def pname(d):
    """the part name of a derivation node as the grammar names parts: K node -> ('K', id); CC / W -> ('C', id)."""
    return ("K", d[1]) if d[0] == "K" else ("C", d[1])


def rulekey(d):          # d a K node
    return (("K", d[1]), pname(d[2][0]), pname(d[2][1]))


# ---------------------------------------------------------------------------------------------- memory + indexes
def build(seed):
    cfg = json.load(open(CFG))
    train = [s for s, _ in G2.load_corpus_full(seed, N)["train"]][:N]
    R6.LO, R6.HI, R2.MAXD = 3, 14, 20
    L = Trellis3R233(seed=seed, parse_min_bits=0, force="gold", force_gold=G2.gold, **cfg)
    EXP = []
    for s in train:
        a0 = len(L.records)
        L.learn(s, follows=False)
        EXP.append((list(s), a0, len(L.records)))
    L.edge_exact = True
    return L, EXP, train


def index(L, EXP, gram):
    """filed[part name] -> Counter of gold classes of the committed units named so; inst[rule key] -> Counter of classes of the rule's
    instances; top[(rule key)] -> (count, classes of the predicate span...) for whole-sentence records whose left part spans a gold NP."""
    filed, inst = defaultdict(Counter), defaultdict(Counter)
    filed_raw = defaultdict(Counter)
    top = Counter()
    nongold = Counter()
    for toks, a0, a1 in EXP:
        t = list(toks)
        n = len(t)
        gs = set(G2.gold(t))
        for e in L.records[a0:a1]:
            kind = R3.committed(e)
            if kind is None or e.leaf is None:
                continue
            a, b = e.span
            ng = e.token is None and (a, b) not in gs and b - a > 1
            if e.token is not None:
                nm = gram.cname(e)
            else:
                if e.cleaf is None:
                    continue
                nm = gram.part(e)
                pl, pr = gram.part(e.left), gram.part(e.right)
                if pl is None or pr is None:
                    continue
            c, raw = gclass(t, a, b)
            if e.token is None and ng:
                nongold["composite_not_gold_span"] += 1
            if nm is not None:
                filed[nm][c] += 1
                filed_raw[nm][raw] += 1
            if e.token is None:
                rk = (gram.kname(e), pl, pr)
                inst[rk][c] += 1
                if (a, b) == (0, n):
                    la, lb = e.left.span
                    if la == 0 and lb < n and ctype(t, 0, lb).startswith("NP"):
                        top[rk] += 1
    return filed, filed_raw, inst, top, dict(nongold)


def dist(cnt):
    tot = sum(cnt.values())
    return {c: (cnt.get(c, 0) / tot if tot else None) for c in CLS}, tot


def nonvp(cnt):
    tot = sum(cnt.values())
    return (tot - cnt.get("VP", 0)) / tot if tot else None


def verb_pos(t):
    """index and token class where G2.parse looks for the main verb (judge detail 'verb')."""
    L = G2.G.LEX
    r = G2._pnp(t, 0, True)
    i = r[2]
    if i < len(t) and t[i] == "that":
        i += 1
        rv = L[t[i]]
        _, fr, _, _, prep = G2.G.VERBS[rv[1]]
        i += 1
        if fr != "vi":
            if fr == "vpp":
                i += 1
            r = G2._pnp(t, i, False)
            i = r[2]
    if i >= len(t):
        return i, "end"
    w = t[i]
    return i, (w if w in ("with", "that", "at") else TAG.get(w, "?"))


def analyse(sentence, label, detail, der_s, filed, inst):
    t = sentence.split()
    d = parse_der(der_s)
    rec = {"s": sentence, "label": label, "detail": detail, "der": der_s}
    if d[0] != "K" or len(d[2]) != 2:
        rec["pred"] = "no_root_rule"
        return rec
    left, right = d[2]
    sl = len(words_of(left))
    rec["subj_len"] = sl
    sub, concept = None, None
    if right[0] == "K":
        sub, concept = right, ("K", right[1])
    elif right[0] == "CC":
        concept = ("C", right[1])
        sub = right[2] if right[2][0] == "K" else None
    else:
        concept = ("C", right[1])
    rec["pred_concept"] = list(concept)
    rec["pred_first"] = t[sl] if sl < len(t) else None
    rec["pred_first_tag"] = TAG.get(rec["pred_first"], "?")
    fc = filed.get(concept)
    rec["l1_nonvp"] = nonvp(fc) if fc else None
    rec["pred_kind"] = "rule" if sub is not None else "word"
    if sub is not None:
        rk = rulekey(sub)
        ic = inst.get(rk)
        rec["rule"] = [list(x) for x in rk]
        rec["rule_n"] = sum(ic.values()) if ic else 0
        rec["rule_nonvp"] = nonvp(ic) if ic else None
        rec["rule_classes"] = dict(ic) if ic else {}
    if detail == "verb":
        rec["verb_pos"] = list(verb_pos(t))
    return rec


def attribute(rec):
    """exclusive locus of a sentence: L2 / L3 / L3w / other (see module docstring)."""
    if rec.get("pred") == "no_root_rule":
        return "no_root_rule"
    vb = rec["pred_first_tag"] == "VB"
    if rec["pred_kind"] == "rule":
        if rec["rule_nonvp"] is not None and rec["rule_nonvp"] > 0.5:
            return "L2"
        return "other" if vb else "L3"
    return "other" if vb else "L3w"


def summarise(recs):
    n = len(recs)
    if not n:
        return {"n": 0}
    ex = Counter(attribute(r) for r in recs)
    l1 = [r["l1_nonvp"] for r in recs if r.get("l1_nonvp") is not None]
    rl = [r for r in recs if r.get("pred_kind") == "rule"]
    out = {"n": n, "exclusive": {k: ex[k] for k in ("L2", "L3", "L3w", "other", "no_root_rule")},
           "exclusive_share": {k: ex[k] / n for k in ("L2", "L3", "L3w", "other", "no_root_rule")},
           "L1_concept_nonvp_gt0": sum(1 for x in l1 if x > 0) / n, "L1_concept_nonvp_ge_half": sum(1 for x in l1 if x >= 0.5) / n,
           "L1_concept_nonvp_mean": sum(l1) / len(l1) if l1 else None,
           "pred_is_rule": len(rl) / n,
           "L2_rule_nonvp_majority": sum(1 for r in rl if (r["rule_nonvp"] or 0) > 0.5) / n,
           "L3_rule_vpmaj_first_not_verb": sum(1 for r in rl if (r["rule_nonvp"] or 0) <= 0.5 and r["pred_first_tag"] != "VB") / n,
           "pred_first_token_not_verb": sum(1 for r in recs if r.get("pred_first_tag") not in (None, "VB")) / n,
           "pred_first_token": dict(Counter(r.get("pred_first") if r.get("pred_first_tag") != "VB" else "<verb>" for r in recs).most_common(8)),
           "L3_first_word_in_with_that_det": sum(1 for r in rl if (r["rule_nonvp"] or 0) <= 0.5 and (r["pred_first"] in ("with", "that") or r["pred_first_tag"] == "DT")) / n}
    vp = [r["verb_pos"][1] for r in recs if "verb_pos" in r]
    if vp:
        out["judge_verb_position_token"] = dict(Counter(vp).most_common())
        out["judge_verb_position_equals_pred_start"] = sum(1 for r in recs if "verb_pos" in r and r["verb_pos"][0] == r.get("subj_len")) / n
    return out


def cell(seed):
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    dump = json.load(open(DUMP % seed))
    L, EXP, train = build(seed)
    print(json.dumps({"seed": seed, "records": len(L.records), "learn_s": round(time.time() - t0)}), flush=True)
    rd = R2b.Reader(L)
    seen = {tuple(s) for s in train}
    res = {"seed": seed, "records": len(L.records), "namings": {}, "repro": {}}
    for naming, cd in CONDS.items():
        gram = R7.Gram7(L, EXP, 2) if naming == "content" else R8.Gram8(L, EXP, 2, 2, True)
        filed, filed_raw, inst, top, nongold = index(L, EXP, gram)
        c0 = dump["conds"][cd]
        log = dump["sent_log"][cd]
        # ---- id check: every rule / concept of every dumped derivation exists in the rebuilt grammar
        bad = Counter()
        recs_all = []
        for s, lab in c0["sentences"]:
            der_s = log[s]["der"]
            detail = None
            if lab == "non":
                detail = G2.judge(s.split())[1]
            rec = analyse(s, lab, detail, der_s, filed, inst)
            recs_all.append(rec)

            def chk(d):
                if d[0] == "K":
                    if (pname(d[2][0]), pname(d[2][1])) not in gram.rules.get(("K", d[1]), {}):
                        bad["rule_missing"] += 1
                    for c in d[2]:
                        chk(c)
                elif d[0] == "CC":
                    chk(d[2])
                else:
                    if d[2] not in gram.words.get(("C", d[1]), {}):
                        bad["word_missing"] += 1
            chk(parse_der(der_s))
        # ---- L1 over training units
        concepts = {}
        for rk, c in top.items():
            concepts.setdefault(rk[2], 0)
            concepts[rk[2]] += c
        pooled = Counter()
        for cn in concepts:
            pooled.update(filed[cn])
        raw_pooled = Counter()
        for cn in concepts:
            raw_pooled.update(filed_raw[cn])
        wsum = defaultdict(float)
        tot_w = sum(concepts.values())
        for cn, w in concepts.items():
            tt = sum(filed[cn].values())
            for c in CLS:
                wsum[c] += w * filed[cn].get(c, 0) / tt if tt else 0
        per_concept = sorted(({"concept": list(cn), "top_rule_count": w, "units": sum(filed[cn].values()),
                               "dist": {c: filed[cn].get(c, 0) for c in CLS}, "raw": dict(filed_raw[cn])} for cn, w in concepts.items()),
                             key=lambda x: -x["top_rule_count"])
        l1 = {"top_rules": len(top), "top_rule_mass": tot_w, "predicate_concepts": len(concepts),
              "pooled_units": sum(pooled.values()), "pooled_dist": dist(pooled)[0], "pooled_raw": dict(raw_pooled),
              "top_rule_mass_weighted_dist": {c: wsum[c] / tot_w if tot_w else None for c in CLS},
              "mass_concepts_nonvp_majority": sum(w for cn, w in concepts.items() if (nonvp(filed[cn]) or 0) > 0.5) / tot_w if tot_w else None,
              "mass_concepts_nonvp_any": sum(w for cn, w in concepts.items() if (nonvp(filed[cn]) or 0) > 0) / tot_w if tot_w else None,
              "per_concept_top10": per_concept[:10], "nongold_composites": nongold}
        verr = [r for r in recs_all if r["detail"] == "verb"]
        cons = [r for r in recs_all if r["label"] in ("syn", "sem")]
        examples = {}
        rng = random.Random("r25-%d-%s" % (seed, naming))
        for loc in ("L2", "L3", "L3w", "other"):
            pool = [r for r in verr if attribute(r) == loc]
            examples[loc] = rng.sample(pool, min(10, len(pool)))
        examples["reference_syn_consistent"] = rng.sample(cons, min(10, len(cons)))
        res["namings"][naming] = {"cond": cd, "L1": l1, "verb_errors": summarise(verr), "consistent": summarise(cons),
                                  "all_non": summarise([r for r in recs_all if r["label"] == "non"]), "id_check": dict(bad),
                                  "n_sentences": len(recs_all), "examples": examples}
        print(json.dumps({"seed": seed, "naming": naming, "n_verr": len(verr), "id_bad": dict(bad), "t": round(time.time() - t0)}), flush=True)
    # ---- reproduction: rerun R20 for both namings
    cfgs = {"content": ("content", 16, 0), "context": ("context", 4, 0)}
    for naming, cd in CONDS.items():
        _, nm, B, lc = cd.split(":")
        gram = R7.Gram7(L, EXP, 2) if nm == "content" else R8.Gram8(L, EXP, 2, 2, True)
        g = H.HGen(gram, rd, L, int(B), int(lc), 20, 14)
        R2b.show = g.show
        c0 = R7.run(cd, lambda r, s_, g=g: g.gen(r, s_), seen, seed, N, G2.judge)
        d0 = dump["conds"][cd]
        a = {s: l for s, l in c0["sentences"]}
        b = {s: l for s, l in d0["sentences"]}
        keep = set(a)
        ders = {" ".join(t): v["der"] for t, v in g.logs.items() if " ".join(t) in keep}
        dd = dump["sent_log"][cd]
        res["repro"][naming] = {"same_sentence_set": set(a) == set(b), "n_rerun": len(a), "n_dump": len(b), "only_rerun": len(set(a) - set(b)),
                                "only_dump": len(set(b) - set(a)), "same_labels": sum(1 for s in a if s in b and a[s] == b[s]),
                                "same_derivations": sum(1 for s in a if s in dd and ders.get(s) == dd[s]["der"]),
                                "counts_rerun": {k: c0[k] for k in ("written", "distinct_new", "non", "syn", "sem")},
                                "counts_dump": {k: d0[k] for k in ("written", "distinct_new", "non", "syn", "sem")},
                                "non_detail_equal": c0["non_detail"] == d0["non_detail"]}
        print(json.dumps({"repro": naming, **res["repro"][naming]}), flush=True)
    json.dump(res, open("%s/cell_s%d.json" % (OUT, seed), "w"), indent=1)
    print("wrote", seed, round(time.time() - t0), flush=True)


# ---------------------------------------------------------------------------------------------- aggregate
def pct(x):
    return "  n/a" if x is None else "%5.1f%%" % (100 * x)


def agg():
    cells = {s: json.load(open("%s/cell_s%d.json" % (OUT, s))) for s in SEEDS}
    lines = ["R25 diagnosis (analysis only): where does a non-VP unit enter R20's predicate slot on gold-unit memory (Stage 0), g2 n=1000, dev seeds 13/17/19",
             "Shares are of the set named in the row (verb-error sentences unless stated). Exclusive loci: L2 = chosen predicate rule majority non-VP; "
             "L3 = rule VP-majority but predicate starts with a non-verb word; L3w = predicate slot filled by a word that is not a verb; other = predicate starts with a verb."]
    for naming in ("content", "context"):
        lines += ["", "=" * 100, "NAMING: " + naming + "  (" + cells[13]["namings"][naming]["cond"] + ")", "=" * 100, "",
                  "REPRODUCTION (rerun R20 on rebuilt memory vs Stage 0 dump):"]
        for s in SEEDS:
            r = cells[s]["repro"][naming]
            lines.append("  seed %d: same sentence set %s (rerun %d / dump %d; only-rerun %d, only-dump %d); same labels %d, same derivations %d of %d; counts rerun %s vs dump %s; non_detail equal %s; id check %s"
                         % (s, r["same_sentence_set"], r["n_rerun"], r["n_dump"], r["only_rerun"], r["only_dump"], r["same_labels"], r["same_derivations"], r["n_rerun"],
                            r["counts_rerun"], r["counts_dump"], r["non_detail_equal"], cells[s]["namings"][naming]["id_check"]))
        lines += ["", "L1 (training units filed under the concept that names the 2nd part of top-level subject-predicate rules):"]
        for s in SEEDS:
            l = cells[s]["namings"][naming]["L1"]
            lines.append("  seed %d: top rules %d (mass %d), predicate concepts %d, pooled units %d" % (s, l["top_rules"], l["top_rule_mass"], l["predicate_concepts"], l["pooled_units"]))
            lines.append("     pooled gold type  : " + "  ".join("%s %s" % (c, pct(l["pooled_dist"][c])) for c in CLS))
            lines.append("     top-rule-mass wtd : " + "  ".join("%s %s" % (c, pct(l["top_rule_mass_weighted_dist"][c])) for c in CLS))
            lines.append("     rule mass whose predicate concept is non-VP majority %s; holds any non-VP %s; raw types %s" % (pct(l["mass_concepts_nonvp_majority"]), pct(l["mass_concepts_nonvp_any"]), l["pooled_raw"]))
        for key, title in (("verb_errors", "VERB-ERROR sentences (judge detail 'verb')"), ("consistent", "REFERENCE: syntactically consistent sentences (syn + sem)")):
            lines += ["", title + ":"]
            for s in SEEDS:
                v = cells[s]["namings"][naming][key]
                ex = v["exclusive_share"]
                lines.append("  seed %d: n=%d | exclusive L2 %s  L3 %s  L3w %s  other %s  no-root-rule %s" % (s, v["n"], pct(ex["L2"]), pct(ex["L3"]), pct(ex["L3w"]), pct(ex["other"]), pct(ex["no_root_rule"])))
                lines.append("           flags: L1 concept non-VP>0 %s, >=.5 %s (mean share %s) | pred is a rule %s | L2 rule non-VP majority %s | L3 rule VP-maj & first word not verb %s (with/that/det: %s) | predicate first token not a verb %s"
                             % (pct(v["L1_concept_nonvp_gt0"]), pct(v["L1_concept_nonvp_ge_half"]), "n/a" if v["L1_concept_nonvp_mean"] is None else "%.2f" % v["L1_concept_nonvp_mean"],
                                pct(v["pred_is_rule"]), pct(v["L2_rule_nonvp_majority"]), pct(v["L3_rule_vpmaj_first_not_verb"]), pct(v["L3_first_word_in_with_that_det"]), pct(v["pred_first_token_not_verb"])))
                lines.append("           predicate first token (non-verb): %s | judge verb-position token: %s | judge verb position == predicate start: %s"
                             % (v["pred_first_token"], v.get("judge_verb_position_token"), pct(v.get("judge_verb_position_equals_pred_start"))))
        lines += ["", "EXAMPLES (seed 13; 10 per locus, derivation as dumped; pred = predicate concept, rule non-VP share = share of the chosen rule's training instances not gold VP):"]
        for loc, lst in cells[13]["namings"][naming]["examples"].items():
            lines.append("  -- %s" % loc)
            for r in lst:
                lines.append("   [%s%s] %s | pred first '%s' | concept nonVP %s | rule nonVP %s (n=%s, %s)" % (r["label"], "/" + str(r["detail"]) if r["detail"] else "", r["s"], r.get("pred_first"),
                             None if r.get("l1_nonvp") is None else round(r["l1_nonvp"], 2), None if r.get("rule_nonvp") is None else round(r["rule_nonvp"], 2), r.get("rule_n"), r.get("rule_classes")))
                lines.append("        " + r["der"])
    open(OUT + "/diag.txt", "w").write("\n".join(lines) + "\n")
    json.dump(cells, open(OUT + "/diag.json", "w"), indent=1)
    print("\n".join(l for l in lines if not l.startswith("        ") and not l.startswith("   [")))


# ---------------------------------------------------------------------------------------------- L3 follow-up: the word-slot concept
FUNC = ("with", "at", "that")


def first_word_node(d):
    while d[0] != "W":
        d = d[2][0] if d[0] == "K" else d[2]
    return d


def word_follow(seed):
    """Addendum to L3 (added after the first diag showed L3 dominates): for sentences whose predicate slot starts with a non-verb word,
    the composition of the WORD-SLOT concept that supplied that first word (tokens of the committed words filed under it by tag class)."""
    t0 = time.time()
    dump = json.load(open(DUMP % seed))
    L, EXP, train = build(seed)
    out = {"seed": seed, "namings": {}}
    for naming, cd in CONDS.items():
        gram = R7.Gram7(L, EXP, 2) if naming == "content" else R8.Gram8(L, EXP, 2, 2, True)

        def comp(c):
            wc = gram.words.get(c, {})
            tot = sum(wc.values())
            vb = sum(v for w, v in wc.items() if TAG.get(w) == "VB")
            fn = sum(v for w, v in wc.items() if w in FUNC)
            return {"tokens": tot, "types": len(wc), "vb": vb / tot if tot else None, "func": fn / tot if tot else None,
                    "mixed": bool(vb and fn), "words": dict(Counter(wc).most_common(14))}
        mixed_concepts = [c for c in gram.words if comp(c)["mixed"]]
        tokw = sum(sum(v.values()) for v in gram.words.values())
        # concepts that name the first part of a VP-type rule instance (gold VP, composite): do they hold a function word?
        sets = {"verb_errors_L3": [], "verb_errors_all": [], "consistent": []}
        for s, lab in dump["conds"][cd]["sentences"]:
            detail = G2.judge(s.split())[1] if lab == "non" else None
            t = s.split()
            d = parse_der(dump["sent_log"][cd][s]["der"])
            if d[0] != "K" or len(d[2]) != 2:
                continue
            sl = len(words_of(d[2][0]))
            if sl >= len(t):
                continue
            w1 = first_word_node(d[2][1])
            rec = {"s": s, "w": w1[2], "c": ("C", w1[1])}
            if lab in ("syn", "sem"):
                sets["consistent"].append(rec)
            elif detail == "verb":
                sets["verb_errors_all"].append(rec)
                if TAG.get(w1[2]) != "VB":
                    sets["verb_errors_L3"].append(rec)
        res = {}
        for k, lst in sets.items():
            cc = [comp(r["c"]) for r in lst]
            n = len(lst)
            res[k] = {"n": n, "first_word_concept_mixed": sum(1 for c in cc if c["mixed"]) / n if n else None,
                      "first_word_concept_has_func": sum(1 for c in cc if c["func"]) / n if n else None,
                      "mean_func_share_of_concept": sum(c["func"] for c in cc) / n if n else None,
                      "mean_vb_share_of_concept": sum(c["vb"] for c in cc) / n if n else None,
                      "first_word_is_func": sum(1 for r in lst if r["w"] in FUNC) / n if n else None,
                      "first_word_counts": dict(Counter(r["w"] for r in lst).most_common(6))}
        top = Counter(r["c"] for r in sets["verb_errors_L3"]).most_common(5)
        res["top_concepts_in_L3"] = [{"concept": list(c), "n": k, **comp(c)} for c, k in top]
        res["grammar"] = {"word_concepts": len(gram.words), "mixed_vb_func_concepts": len(mixed_concepts),
                          "token_share_in_mixed_concepts": sum(sum(gram.words[c].values()) for c in mixed_concepts) / tokw}
        out["namings"][naming] = res
        print(json.dumps({"seed": seed, "naming": naming, **{k: v for k, v in res.items() if k != "top_concepts_in_L3"}}), flush=True)
    json.dump(out, open("%s/word_s%d.json" % (OUT, seed), "w"), indent=1)
    print("wrote word", seed, round(time.time() - t0), flush=True)


def agg_word():
    ws = {s: json.load(open("%s/word_s%d.json" % (OUT, s))) for s in SEEDS}
    lines = ["", "=" * 100, "L3 FOLLOW-UP (added after the first pass; analysis only): the word-slot concept that supplies the predicate's first word", "=" * 100,
             "comp(concept) = tag composition of the committed word tokens filed under that slot concept (VB = verb, func = with/at/that). mixed = holds both."]
    for naming in ("content", "context"):
        lines += ["", "NAMING " + naming]
        for s in SEEDS:
            r = ws[s]["namings"][naming]
            lines.append("  seed %d grammar: word concepts %d, holding both a verb and with/at/that: %d (%.1f%% of word tokens)" % (s, r["grammar"]["word_concepts"], r["grammar"]["mixed_vb_func_concepts"], 100 * r["grammar"]["token_share_in_mixed_concepts"]))
            for k in ("verb_errors_L3", "verb_errors_all", "consistent"):
                v = r[k]
                lines.append("     %-16s n=%d | first-word concept mixed verb+func %s | holds any func word %s | mean func share of concept %s | mean verb share %s | first word is with/at/that %s | %s"
                             % (k, v["n"], pct(v["first_word_concept_mixed"]), pct(v["first_word_concept_has_func"]), pct(v["mean_func_share_of_concept"]), pct(v["mean_vb_share_of_concept"]), pct(v["first_word_is_func"]), v["first_word_counts"]))
            for c in r["top_concepts_in_L3"][:3]:
                lines.append("        most frequent slot concept in L3 sentences: C%d used %dx: %d tokens, %d types, verb share %s, func share %s, words %s" % (c["concept"][1], c["n"], c["tokens"], c["types"], pct(c["vb"]), pct(c["func"]), c["words"]))
    txt = open(OUT + "/diag.txt").read().split("\n" + "=" * 100 + "\nL3 FOLLOW-UP")[0].rstrip("\n")
    open(OUT + "/diag.txt", "w").write(txt + "\n" + "\n".join(lines) + "\n")
    d = json.load(open(OUT + "/diag.json"))
    d["l3_word_follow"] = ws
    json.dump(d, open(OUT + "/diag.json", "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1] == "cell":
        cell(int(sys.argv[2]))
    elif sys.argv[1] == "word":
        word_follow(int(sys.argv[2]))
    elif sys.argv[1] == "aggword":
        agg_word()
    else:
        agg()

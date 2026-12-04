"""Read-only mechanism diagnostic of TRELLIS on the Gomez (2002) simulation (Exp 1, arm full; participants i=0 (set 2, L1) and the set-24 L1 one).
Nothing is tuned; learner and stream are built exactly as psych_g02.run_one. Writes results/psych_g02/mechanism.{json,txt}.
(A) X words in the context tree, (B) first / last words + their context descriptions, (C) stored composites, (D) parse of two test pairs.
Run from the repo root."""
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, "src")
sys.path.insert(0, os.path.join("experiments", "v3"))
import psych_g02 as G  # noqa: E402
from psych_segment import CFG, Trellis3Seg  # noqa: E402
from trellis2.trellis3 import LN2, log_prob  # noqa: E402

OUT = os.path.join("experiments", "v3", "results", "psych_g02")
FIRST, LAST = G.A_, G.B_
TXT = []


def P(*a):
    TXT.append(" ".join(str(x) for x in a))


def role(t):
    return "A" if t in FIRST else "D" if t in LAST else "X"


def build(i):
    exp, arm = 1, "full"
    k, lang = G.cell(exp, i)
    rng = random.Random(f"g02-{exp}-{i}")
    stream = [list(s) for s in G.strings(exp, lang, k) for _ in range(G.iterations(exp, k))]
    rng.shuffle(stream)
    L = Trellis3Seg(seed=G.BASE[exp] + i, **CFG)
    for s in stream:
        L.learn_buf(list(s))
    return L, k, lang, stream


def ident(e):
    return Trellis3Seg._ident(e)


# ---------------------------------------------------------------- tree helpers
def path_of(tree, leaf):
    return tree.ancestors(leaf)[::-1]          # root -> leaf


class Ctx:
    """per-token leaf masses, node membership of the context tree (words and composites)"""

    def __init__(self, L):
        self.L, self.tree = L, L.ctx
        self.root = self.tree.root
        self.leafpath = {}
        self.tokleaf = defaultdict(Counter)    # token -> leaf node id -> weight (word records)
        self.members = defaultdict(Counter)    # node id -> item -> weight (all records)
        self.nodes = {}
        for e in L.records:
            if e.leaf is None:
                continue
            p = self.leafpath.get(id(e.leaf))
            if p is None:
                p = self.leafpath[id(e.leaf)] = path_of(self.tree, e.leaf)
                for n in p:
                    self.nodes[n.id] = n
            item = e.token if e.token is not None else "_".join(ident(e))
            for n in p:
                self.members[n.id][item] += e.weight
            if e.token is not None:
                self.tokleaf[e.token][id(e.leaf)] += e.weight
        self.depth = {}
        for p in self.leafpath.values():
            for d, n in enumerate(p):
                self.depth[n.id] = d

    def node_mass(self, tok):
        m = Counter()
        for lid, w in self.tokleaf[tok].items():
            for n in self.leafpath[lid]:
                m[n.id] += w
        return m

    def label(self, nid, k=3):
        return "/".join(f"{t}:{w:.0f}" for t, w in self.members[nid].most_common(k))

    def lca_mean(self, t1, t2):
        num = den = 0.0
        for l1, w1 in self.tokleaf[t1].items():
            p1 = self.leafpath[l1]
            for l2, w2 in self.tokleaf[t2].items():
                p2 = self.leafpath[l2]
                c = 0
                for a, b in zip(p1, p2):
                    if a is not b:
                        break
                    c += 1
                num += w1 * w2 * (c - 1)
                den += w1 * w2
        return num / den if den else float("nan")


def tok_path_info(C, tok):
    """leaves of a token: per leaf weight and root->leaf path (id:count)"""
    out = []
    for lid, w in C.tokleaf[tok].most_common():
        p = C.leafpath[lid]
        out.append({"weight": w, "depth": len(p) - 1, "path": [[n.id, round(n.count, 1)] for n in p]})
    return out


def analyze_group(C, name, words):
    words = [w for w in words if C.tokleaf[w]]
    R = C.root.count
    res = {"group": name, "words": words, "root_count": R}
    res["per_word"] = {w: {"n_leaves": len(C.tokleaf[w]), "weight": sum(C.tokleaf[w].values()),
                           "mean_leaf_depth": sum(wt * (len(C.leafpath[l]) - 1) for l, wt in C.tokleaf[w].items()) / sum(C.tokleaf[w].values()),
                           "top_leaf_path": tok_path_info(C, w)[0]} for w in words}
    masses = {w: C.node_mass(w) for w in words}
    tot = {w: sum(C.tokleaf[w].values()) for w in words}
    shared = set.intersection(*[set(masses[w]) for w in words]) if words else set()
    major = {n for n in shared if all(masses[w][n] >= 0.5 * tot[w] for w in words)}

    def describe(nid):
        node = C.nodes[nid]
        wm = Counter()
        for t, w in C.members[nid].items():
            wm[t] += w
        wordmass = {t: w for t, w in wm.items() if t in C.tokleaf}      # tokens that are words
        tw = sum(wordmass.values())
        roles = Counter()
        for t, w in wordmass.items():
            roles[role(t)] += w
        grp = sum(wordmass.get(w, 0) for w in words)
        kids = [{"id": c.id, "count": round(c.count, 1), "group_word_mass": {w: round(C.node_mass(w).get(c.id, 0.0), 1) for w in words}} for c in node.children]
        return {"id": nid, "depth": C.depth[nid], "count": round(node.count, 1), "share_of_root": node.count / R, "n_children": len(node.children),
                "word_mass_total": tw, "word_mass_by_role": dict(roles), "group_word_share_of_word_mass": grp / tw if tw else 0.0,
                "word_mass_by_token_top": dict(Counter(wordmass).most_common(10)), "children": kids,
                "composite_mass": sum(w for t, w in C.members[nid].items() if t not in C.tokleaf)}
    for key, S in (("deepest_node_all_words_have_mass", shared), ("deepest_node_each_word_ge_50pct", major)):
        if S:
            best = max(S, key=lambda n: (C.depth[n], min(masses[w][n] / tot[w] for w in words)))
            res[key] = describe(best)
        else:
            res[key] = None
    pairs = {}
    for a in range(len(words)):
        for b in range(a + 1, len(words)):
            pairs[f"{words[a]}|{words[b]}"] = C.lca_mean(words[a], words[b])
    res["pair_lca_depth"] = pairs
    res["pair_lca_depth_mean"] = sum(pairs.values()) / len(pairs) if pairs else None
    res["within_word_lca_depth_mean"] = sum(C.lca_mean(w, w) for w in words) / len(words)
    return res


def fmt_group(r):
    P(f"  group {r['group']}: words={len(r['words'])}, root count={r['root_count']:.1f}")
    for w, d in list(r["per_word"].items())[:6]:
        P(f"    {w}: leaves={d['n_leaves']} weight={d['weight']:.0f} mean leaf depth={d['mean_leaf_depth']:.2f}; top leaf path (id:count) "
          + " > ".join(f"{a}:{b}" for a, b in d["top_leaf_path"]["path"]))
    for key in ("deepest_node_all_words_have_mass", "deepest_node_each_word_ge_50pct"):
        d = r[key]
        if d is None:
            P(f"    {key}: none")
            continue
        P(f"    {key}: node {d['id']} depth {d['depth']} count {d['count']} share of root {d['share_of_root']:.3f}; children {d['n_children']}; "
          f"word mass {d['word_mass_total']:.0f} by role {{{', '.join(f'{k}:{v:.0f}' for k, v in d['word_mass_by_role'].items())}}}; "
          f"group words = {d['group_word_share_of_word_mass']:.3f} of its word mass; composite mass {d['composite_mass']:.1f}")
        P("      top word mass: " + ", ".join(f"{t}:{w:.0f}" for t, w in d["word_mass_by_token_top"].items()))
        for c in d["children"][:8]:
            P(f"      child {c['id']} count {c['count']}: group word mass " + ", ".join(f"{w}:{m}" for w, m in list(c["group_word_mass"].items())[:6]))
    P(f"    mean pairwise LCA depth = {r['pair_lca_depth_mean']}; within-word LCA depth (=mean leaf depth, same word) = {r['within_word_lca_depth_mean']:.3f}")
    if len(r["pair_lca_depth"]) <= 6:
        P("    pairs: " + ", ".join(f"{k}={v:.2f}" for k, v in r["pair_lca_depth"].items()))


def role_matrix(C, xs):
    out = {}
    grp = {"A": FIRST, "X": xs, "D": LAST}
    for g1 in "AXD":
        for g2 in "AXD":
            vals = [C.lca_mean(a, b) for a in grp[g1] for b in grp[g2] if a != b and C.tokleaf[a] and C.tokleaf[b]]
            out[g1 + g2] = sum(vals) / len(vals) if vals else None
    return out


# ---------------------------------------------------------------- (B) context descriptions
def ctx_desc(L, tokens_set, lang):
    """one stored record's context description per token; and the share of word records with the partner at r2/l2"""
    out = {}
    partner = dict(G.deps(1, lang))
    inv = {d: a for a, d in G.deps(1, lang)}
    for tok in tokens_set:
        recs = [e for e in L.records if e.token == tok]
        if not recs:
            continue
        ex = recs[len(recs) // 2]
        info = {"n_records": len(recs), "example_ctx": {a: (v if not isinstance(v, dict) else dict(v)) for a, v in ex.ctx.items()}}
        if tok in partner:
            info["share_r2_is_language_partner"] = sum(1 for e in recs if e.ctx.get("r2") == partner[tok]) / len(recs)
            info["r2_values"] = dict(Counter(e.ctx.get("r2") for e in recs))
        if tok in inv:
            info["share_l2_is_language_partner"] = sum(1 for e in recs if e.ctx.get("l2") == inv[tok]) / len(recs)
            info["l2_values"] = dict(Counter(e.ctx.get("l2") for e in recs))
        out[tok] = info
    return out


# ---------------------------------------------------------------- (C) composites
def clabel(C, v):
    if isinstance(v, dict):
        return {k: clabel(C, k) + f"({round(p, 2)})" for k, p in v.items()}
    if isinstance(v, str) and v.startswith("c") and v[1:].isdigit():
        nid = int(v[1:])
        return f"{v}[{C.label(nid)}]" if nid in C.nodes else v
    return v


def composites(L, C, xs):
    comps = [e for e in L.records if e.token is None]
    byyield = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    types = defaultdict(float)
    for e in comps:
        y = ident(e)
        k = e.split - e.span[0]
        pat = " ".join(role(t) for t in y)
        if len(y) == 3:
            name = ("[A X] D" if k == 2 else "A [X D]") if pat == "A X D" else f"other 3-word {pat} split {k}"
        else:
            name = {"A X": "2w: A X", "X D": "2w: X D"}.get(pat, f"2w other {pat}") if len(y) == 2 else f"len{len(y)} {pat}"
        types[name] += e.weight
        byyield[y][(k, len(y))][0] += e.weight
        byyield[y][(k, len(y))][1] += 1
    res = {"n_composite_records": len(comps), "total_weight": sum(e.weight for e in comps), "weight_by_type": dict(types), "by_yield_split": []}
    for y, d in byyield.items():
        for (k, n), (w, c) in d.items():
            res["by_yield_split"].append({"yield": " ".join(y), "split_k": k, "len": n, "weight": w, "n_records": c})
    res["by_yield_split"].sort(key=lambda r: -r["weight"])
    # top 3-word records (one representative = heaviest record per (yield, split))
    rep = {}
    for e in comps:
        y = ident(e)
        if len(y) != 3:
            continue
        key = (y, e.split - e.span[0])
        if key not in rep or e.weight > rep[key].weight:
            rep[key] = e
    wsum = {key: sum(e.weight for e in comps if (ident(e), e.split - e.span[0]) == key) for key in rep}
    top = sorted(rep, key=lambda key: -wsum[key])[:6]
    res["top3"] = []
    for key in top:
        e = rep[key]
        cp = path_of(L.cnt, e.cleaf) if e.cleaf is not None else []
        res["top3"].append({"yield": " ".join(key[0]), "split_k": key[1], "total_weight": wsum[key], "rep_weight": e.weight,
                            "content_desc": {a: clabel(C, v) for a, v in e.cnt.items()},
                            "content_leaf_path": [[n.id, round(n.count, 1)] for n in cp],
                            "content_leaf_label": "/".join(f"{t}:{w:.0f}" for t, w in Counter({"_".join(ident(r)) + f"@{r.split - r.span[0]}": r.weight for r in comps if r.cleaf is e.cleaf}).most_common(3)) if e.cleaf is not None else None})
    # name-level distinctions among the full-chunk records with split A [X D] / [A X] D for the language's 3 pairs
    desc = defaultdict(set)
    for e in comps:
        y = ident(e)
        if len(y) == 3:
            desc[(y[0], y[2], e.split - e.span[0])].add(json.dumps({a: v for a, v in e.cnt.items()}, sort_keys=True, default=str))
    res["distinct_content_descs_per_(a,d,split)"] = {f"{a}..{d}@{k}": len(v) for (a, d, k), v in sorted(desc.items())}
    return res


# ---------------------------------------------------------------- (D) parse
def gain_trace(L, tree, x):
    root = tree.root
    base = log_prob(root, x, root, L.alpha)
    best, bn, rows = 0.0, None, []
    for d, node in enumerate(tree.categorize(x)[1:], 1):
        if node.count <= 0:
            continue
        g = (math.log(node.count / root.count) + log_prob(node, x, root, L.alpha) - base) / LN2
        rows.append((d, node.id, round(node.count, 1), round(g, 3)))
        if g > best:
            best, bn = g, (d, node.id, round(node.count, 1))
    return {"gain": best, "best_node(depth,id,count)": bn, "path(depth,id,count,g)": rows}


def parse_one(L, C, toks):
    n = len(toks)
    before = (len(L.records), L.ctx.root.count, L.cnt.root.count, L.ctx.root.sstot, L.cnt.root.sstot)
    spanw_before = dict(L.span_w)
    L._quiet = True
    try:
        r = L.parse(list(toks))
    finally:
        L._quiet = False
    after = (len(L.records), L.ctx.root.count, L.cnt.root.count, L.ctx.root.sstot, L.cnt.root.sstot)
    assert before == after, (before, after)
    assert spanw_before == dict(L.span_w)
    comps, post = r["comps"], r["post"]
    out = {"tokens": list(toks), "logZ": r["logZ"], "logZ_per_token": r["logZ"] / n, "tau": L.tau, "chosen_MBR": [list(c) for c in r["chosen"]],
           "chosen_MBR_text": [" ".join(f"{'[' if False else ''}{t}" for t in toks[i:j]) + f" (split after {toks[k - 1]})" for i, k, j in r["chosen"]], "cand": {}}
    for key in sorted(comps, key=lambda t: (t[2] - t[0], t)):
        e = comps[key]
        i, k, j = key
        gc = L._gain(L.cnt, e.cnt)
        gx = L._gain(L.ctx, e.ctx)
        out["cand"][str(key)] = {"span_text": " ".join(toks[i:j]), "split_text": " ".join(toks[i:k]) + " | " + " ".join(toks[k:j]),
                                 "factor": e.gain, "gain_cnt": gc, "gain_ctx": gx, "factor_check": gc + gx, "log_factor_nats": e.gain * LN2 / L.tau,
                                 "posterior": post[key], "cnt_desc": {a: clabel(C, v) for a, v in e.cnt.items()}, "cnt_desc_raw": {a: v for a, v in e.cnt.items()},
                                 "ctx_desc_raw": {a: v for a, v in e.ctx.items()}, "ctx_trace": gain_trace(L, L.ctx, e.ctx),
                                 "cnt_trace": gain_trace(L, L.cnt, e.cnt)}
        assert abs(gc + gx - e.gain) < 1e-9
    spans = [tuple(toks[a:b]) for a in range(n) for b in range(a + 2, n + 1)]
    out["span_w"] = {"mean": sum(L.S(s) for s in spans) / len(spans), "parts": {" ".join(s): L.S(s) for s in spans}}
    out["words_ctx_names"] = {str(w.span): {"tok": w.token, "name": clabel(C, L._ctx_name(w, part=True)) if not isinstance(L._ctx_name(w, part=True), dict) else L._ctx_name(w, part=True),
                                          "ctx_r1_r2": [w.ctx.get("r1"), w.ctx.get("r2"), w.ctx.get("l1"), w.ctx.get("l2")]} for w in r["words"]}
    out["mem_check"] = {"records": before[0], "ctx_root_count": before[1], "cnt_root_count": before[2], "identical_after": True}
    return out


def diff_pair(a, b):
    rows = []
    for k in a["cand"]:
        ca, cb = a["cand"][k], b["cand"][k]
        rows.append({"cand": k, "A_split": ca["split_text"], "B_split": cb["split_text"], "factor_A": ca["factor"], "factor_B": cb["factor"], "d_factor": ca["factor"] - cb["factor"],
                     "d_gain_cnt": ca["gain_cnt"] - cb["gain_cnt"], "d_gain_ctx": ca["gain_ctx"] - cb["gain_ctx"],
                     "post_A": ca["posterior"], "post_B": cb["posterior"], "cnt_desc_identical": ca["cnt_desc_raw"] == cb["cnt_desc_raw"],
                     "ctx_desc_identical": ca["ctx_desc_raw"] == cb["ctx_desc_raw"],
                     "ctx_desc_differing_attrs": [x for x in set(ca["ctx_desc_raw"]) | set(cb["ctx_desc_raw"]) if ca["ctx_desc_raw"].get(x) != cb["ctx_desc_raw"].get(x)]})
    return rows


def fmt_parse(p):
    P(f"   '{' '.join(p['tokens'])}': logZ={p['logZ']:.4f} (per token {p['logZ_per_token']:.4f}), tau={p['tau']}, MBR chosen={p['chosen_MBR']}  span_w mean={p['span_w']['mean']:.3f} parts={ {k: round(v, 3) for k, v in p['span_w']['parts'].items()} }")
    for k, c in p["cand"].items():
        P(f"     {k} [{c['split_text']}] factor={c['factor']:.4f} (cnt {c['gain_cnt']:.4f} + ctx {c['gain_ctx']:.4f}) post={c['posterior']:.4f}")
        P(f"        cnt best node (depth,id,count)={c['cnt_trace']['best_node(depth,id,count)']}; ctx best node={c['ctx_trace']['best_node(depth,id,count)']}")
        P(f"        cnt desc: {c['cnt_desc']}")
        P(f"        ctx desc: {c['ctx_desc_raw']}")
    P("   word part names (as the chunk facets see them): " + json.dumps(p["words_ctx_names"], default=str))


def run(i):
    L, k, lang, stream = build(i)
    C = Ctx(L)
    R = {"participant": i, "set_size": k, "lang": lang, "n_train": len(stream), "n_records": len(L.records),
         "cfg_effective": {a: getattr(L, a, None) for a in ("depth", "alpha", "window", "tau", "bags", "naming", "band_bits", "factor", "hierarchy", "donate_ctx", "donate_cnt", "donate_own",
                                                           "part_names", "name_level", "name_mix_k", "heights", "children", "spine", "support", "store", "min_weight", "word_cc", "type_names", "word_content", "cc_naming", "ctx_attrs")},
         "tree": {"ctx_root_count": L.ctx.root.count, "cnt_root_count": L.cnt.root.count, "ctx_nodes": len(C.nodes), "ctx_max_depth": max(C.depth.values()),
                  "word_records": sum(1 for e in L.records if e.token is not None), "comp_records": sum(1 for e in L.records if e.token is None)}}
    xs = G.XPOOL[:k]
    P(f"==== participant {i}: set size {k}, language {lang}, n_train {len(stream)}, records {len(L.records)}, tree {R['tree']}")
    P("effective cfg:", json.dumps(R["cfg_effective"], default=str))
    P("-- (A) X words")
    R["A"] = analyze_group(C, "X", xs)
    fmt_group(R["A"])
    P("-- (B) first words and last words")
    R["B_first"] = analyze_group(C, "first {pel,vot,dak}", FIRST)
    fmt_group(R["B_first"])
    R["B_last"] = analyze_group(C, "last {rud,jic,tood}", LAST)
    fmt_group(R["B_last"])
    R["role_lca_matrix"] = role_matrix(C, xs)
    P("  mean LCA depth between roles (A=first, X, D=last; excluding identical word):", R["role_lca_matrix"])
    R["B_ctx_desc"] = ctx_desc(L, FIRST + LAST, lang)
    for t, d in R["B_ctx_desc"].items():
        P(f"  ctx description of one stored '{t}' record ({d['n_records']} records): {d['example_ctx']}")
        for kk in ("share_r2_is_language_partner", "r2_values", "share_l2_is_language_partner", "l2_values"):
            if kk in d:
                P(f"      {kk}: {d[kk]}")
    P("-- (C) stored composites")
    R["C"] = composites(L, C, xs)
    P(f"  composite records {R['C']['n_composite_records']}, total weight {R['C']['total_weight']:.2f}")
    P("  weight by analysis type:", {a: round(b, 3) for a, b in sorted(R["C"]["weight_by_type"].items())})
    P("  top (yield, split) by weight:")
    for r in R["C"]["by_yield_split"][:12]:
        P(f"    {r['yield']} (split k={r['split_k']}, len {r['len']}) weight={r['weight']:.3f} records={r['n_records']}")
    P("  top 3-word chunks, representative record's content description:")
    for r in R["C"]["top3"]:
        P(f"    {r['yield']} k={r['split_k']} total weight {r['total_weight']:.3f}: cnt desc {r['content_desc']}")
        P(f"        content leaf path (id:count) " + " > ".join(f"{a}:{b}" for a, b in r["content_leaf_path"]) + f"; leaf label {r['content_leaf_label']}")
    P("  distinct content descriptions per (first,last,split) among 3-word records:", R["C"]["distinct_content_descs_per_(a,d,split)"])
    P("-- (D) parse")
    R["D"] = {}
    for tr, un in (("pel wadim rud", "pel wadim jic"), ("dak kicey tood", "dak kicey rud")):
        if lang != 1:
            continue
        pa, pb = parse_one(L, C, tr.split()), parse_one(L, C, un.split())
        dp = diff_pair(pa, pb)
        R["D"][f"{tr} vs {un}"] = {"trained": pa, "untrained": pb, "diff": dp, "dlogZ": pa["logZ"] - pb["logZ"],
                                   "d_span_w": pa["span_w"]["mean"] - pb["span_w"]["mean"]}
        P(f"  pair TRAINED '{tr}' vs UNTRAINED '{un}': dlogZ(tr-un)={pa['logZ'] - pb['logZ']:.5f}, d span_w mean={pa['span_w']['mean'] - pb['span_w']['mean']:.4f}")
        fmt_parse(pa)
        fmt_parse(pb)
        P("   candidate factor differences (trained - untrained):")
        for r in dp:
            P(f"     {r['cand']} [{r['A_split']}] d_factor={r['d_factor']:+.4f} (cnt {r['d_gain_cnt']:+.4f}, ctx {r['d_gain_ctx']:+.4f}) post {r['post_A']:.4f} vs {r['post_B']:.4f} "
              f"cnt desc identical={r['cnt_desc_identical']} ctx desc identical={r['ctx_desc_identical']} (ctx attrs differing: {r['ctx_desc_differing_attrs']})")
    return R


if __name__ == "__main__":
    G.design_checks()
    sizes = {k: i for i in range(48) for k in [G.cell(1, i)] if k[1] == 1}
    i24 = sizes[(24, 1)]
    assert G.cell(1, 0) == (2, 1)
    res = {}
    for i in (0, i24):
        res[f"p{i}"] = run(i)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "mechanism.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=str)
    with open(os.path.join(OUT, "mechanism.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(TXT) + "\n")
    print("wrote", OUT, "participants", [0, i24])

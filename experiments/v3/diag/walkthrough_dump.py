"""Walkthrough dump: ONE held-out grammar-1 sentence through the TRELLIS learner (real values, nothing learned from the test sentence).
usage (compute node): python experiments/v3/diag/walkthrough_dump.py
Learner: Trellis3R233(seed=13, parse_min_bits=0, **cfg_w5), 1000 grammar-1 training sentences, learn(follows=False) (as r240_rep9 base cell).
The test sentence is only parsed with L._quiet = True (no sort marks records, nothing is stored). Memory is checked identical before / after.
Output: experiments/v3/results/walkthrough/g1_s13_n1000.json and .txt"""
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r230_grammar as G1  # noqa: E402
from trellis2.trellis3_r233 import Trellis3R233  # noqa: E402

CFG = "experiments/v3/results/story_gen/r214p01/cfg_w5.json"
OUT = "experiments/v3/results/walkthrough"
SEED, N = 13, 1000


def path_of(leaf):
    """leaf -> root"""
    out, n = [], leaf
    while n is not None:
        out.append(n)
        n = n.parent
    return out


def main():
    cfg = json.load(open(CFG))
    L = Trellis3R233(seed=SEED, parse_min_bits=0, **cfg)
    C = G1.load_corpus(SEED, N)
    train = [s for s, _ in C["train"]][:N]
    trainset = {tuple(s) for s in train}
    span_w = defaultdict(float)                         # == psych_segment.Trellis3Seg.span_w (composites, by token yield)
    ymap = {}                                           # id(record) -> yield tuple (composites)
    for s in train:
        a0 = len(L.records)
        L.learn(s, follows=False)
        for e in L.records[a0:]:
            if e.token is None:
                y = tuple(s[e.span[0]:e.span[1]])
                span_w[y] += e.weight
                ymap[id(e)] = y
    print("trained", len(L.records), "records", flush=True)

    # ---- membership: node id -> Counter of words / chunk yields (weight = record weight), for both trees
    ctx_w, ctx_c, cnt_c = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    for e in L.records:
        if e.leaf is not None:
            for nd in path_of(e.leaf):
                if e.token is not None:
                    ctx_w[nd.id][e.token] += e.weight
                else:
                    ctx_c[nd.id][" ".join(ymap[id(e)])] += e.weight
        if e.token is None and e.cleaf is not None:
            for nd in path_of(e.cleaf):
                cnt_c[nd.id][" ".join(ymap[id(e)])] += e.weight
    # exact yields of stored chunks, with the record's own content description, at each content leaf (section 4)
    cnt_recs = defaultdict(list)
    for e in L.records:
        if e.token is None and e.cleaf is not None:
            cnt_recs[e.cleaf.id].append(e)

    def r3(x):
        return round(float(x), 3)

    def node_info(nd, kind, top=8):
        """kind: 'ctx' (words and chunks) or 'cnt' (chunks)"""
        root = L.ctx.root if kind == "ctx" else L.cnt.root
        d = {"id": nd.id, "count": r3(nd.count), "share_of_root": round(nd.count / root.count, 5), "n_children": len(nd.children)}
        if kind == "ctx":
            d["top_words"] = [[w, r3(c)] for w, c in ctx_w[nd.id].most_common(top)]
            d["top_chunks"] = [[w, r3(c)] for w, c in ctx_c[nd.id].most_common(top)]
            lab = [w for w, _ in ctx_w[nd.id].most_common(3)] or [w for w, _ in ctx_c[nd.id].most_common(3)]
        else:
            d["top_chunks"] = [[w, r3(c)] for w, c in cnt_c[nd.id].most_common(top)]
            lab = [w for w, _ in cnt_c[nd.id].most_common(3)]
        d["label"] = "{" + ", ".join(lab) + "}"
        d["n_distinct_words"] = len(ctx_w[nd.id]) if kind == "ctx" else None
        d["n_distinct_chunks"] = len(ctx_c[nd.id]) if kind == "ctx" else len(cnt_c[nd.id])
        return d

    def path_info(path, kind):
        return [dict(depth=i, **node_info(nd, kind)) for i, nd in enumerate(path)]

    def quiet(f, *a):
        L._quiet = True
        try:
            return f(*a)
        finally:
            L._quiet = False

    def parse_q(toks):
        L._quiet = True
        try:
            return L.parse(list(toks))
        finally:
            L._quiet = False

    # ---- choose sentence (held-out split "held"; not in train)
    held = [s for s in C["held"] if tuple(s) not in trainset and 5 <= len(s) <= 7]
    chosen_s, why = None, None
    tried = 0
    for s in held:
        if len(set(s)) != len(s):
            continue
        tried += 1
        r = parse_q(s)
        n = len(s)
        inner = [k for k in r["chosen"] if (k[0], k[2]) != (0, n) and k[2] - k[0] >= 3]
        if inner:
            chosen_s, why, R = list(s), "held[%d tried]; non-root chunk of length>=3 in MBR tree: %s" % (tried, inner), r
            break
        if tried > 60:
            break
    assert chosen_s, "no candidate"
    toks = chosen_s
    n = len(toks)
    twin = list(toks)
    rng = random.Random(0)
    while twin == toks:
        rng.shuffle(twin)
    print("sentence:", " ".join(toks), "| twin:", " ".join(twin), flush=True)

    snap = (len(L.records), L.ctx.root.count, L.cnt.root.count, len(L.stats), dict(L.stats))
    r = parse_q(toks)
    words, comps, post, chosen = r["words"], r["comps"], r["post"], list(r["chosen"])
    J = {"learner": {"cfg": cfg, "seed": SEED, "n_train": N, "records": len(L.records), "ctx_root_count": r3(L.ctx.root.count),
                     "cnt_root_count": r3(L.cnt.root.count), "ctx_nodes": sum(1 for _ in L.ctx.nodes()), "cnt_nodes": sum(1 for _ in L.cnt.nodes())},
         "sentence": toks, "twin": twin, "selection": why, "in_train": tuple(toks) in trainset,
         "gold_tag_annotation_only": {w: G1.TAG[w] for w in toks}}

    # ---- 1 words
    sec1 = []
    for i, e in enumerate(words):
        x = L._full(e.ctx, L.ctx_attrs)
        path = quiet(L.ctx.categorize, x)
        sec1.append({"pos": i, "word": toks[i], "gold_tag_annotation_only": G1.TAG[toks[i]],
                     "context_description": {a: (v if not isinstance(v, dict) else {k: r3(w) for k, w in v.items()}) for a, v in x.items()},
                     "path_root_to_leaf": path_info(path, "ctx"),
                     "band_names_used_in_content_facets": quiet(L._ctx_name, e, True)})
    J["s1_words"] = sec1

    # ---- 2 parse and content
    span_post = defaultdict(float)
    for (i, k, j), p in post.items():
        span_post[(i, j)] += p
    ranked = sorted(post.items(), key=lambda kv: -kv[1])[:15]
    J["s2_parse"] = {"logZ": r3(r["logZ"]), "logZ_per_token": r3(r["logZ"] / n), "chosen": [list(k) for k in chosen],
                     "chosen_bracketed": None,
                     "top15_posterior": [{"ikj": list(k), "span": [k[0], k[2]], "words": " ".join(toks[k[0]:k[2]]), "left": " ".join(toks[k[0]:k[1]]),
                                          "right": " ".join(toks[k[1]:k[2]]), "post": round(p, 5), "span_post_all_splits": round(span_post[(k[0], k[2])], 5),
                                          "in_chosen": k in chosen} for k, p in ranked]}

    def bracket(i, j):
        if j - i == 1:
            return toks[i]
        k = next(c[1] for c in chosen if (c[0], c[2]) == (i, j))
        return "[" + bracket(i, k) + " " + bracket(k, j) + "]"
    J["s2_parse"]["chosen_bracketed"] = bracket(0, n)

    def named(part):
        return {"part_words": " ".join(toks[part.span[0]:part.span[1]]), "is_word": part.token is not None, "context_concept_ids": quiet(L._ctx_name, part, True)}

    secs = {"s2": [], "s3": [], "s4": []}
    for key in sorted(chosen, key=lambda k: (k[2] - k[0], k)):
        e = comps[key]
        i, k, j = key
        yld = " ".join(toks[i:j])
        cx = quiet(L.cnt.categorize, e.cnt)
        d2 = {"ikj": list(key), "yield": yld, "weight_if_learned_post": round(post[key], 5),
              "content_description": {a: (v if not isinstance(v, dict) else {kk: r3(w) for kk, w in v.items()}) for a, v in e.cnt.items()},
              "left_part": named(e.left), "right_part": named(e.right),
              "content_path_root_to_leaf": path_info(cx, "cnt")}
        leaf, par = cx[-1], (cx[-2] if len(cx) > 1 else None)
        d2["examples_under_content_leaf"] = [[w, r3(c)] for w, c in cnt_c[leaf.id].most_common(8)]
        d2["examples_under_content_parent"] = [[w, r3(c)] for w, c in cnt_c[par.id].most_common(8)] if par else []
        d2["n_stored_chunks_at_content_leaf_itself"] = len(cnt_recs.get(leaf.id, []))
        secs["s2"].append(d2)
        # 3: context of the composite
        xc = L._full(e.ctx, L.ctx_attrs)
        px = quiet(L.ctx.categorize, xc)
        lf, pp = px[-1], (px[-2] if len(px) > 1 else None)

        def members(nd):
            c = Counter()
            for w, v in ctx_w[nd.id].items():
                c[w + "  (word)"] += v
            for w, v in ctx_c[nd.id].items():
                c[w + "  (chunk)"] += v
            return [[w, r3(v)] for w, v in c.most_common(8)]
        secs["s3"].append({"ikj": list(key), "yield": yld,
                           "context_description": {a: (v if not isinstance(v, dict) else {kk: r3(w) for kk, w in v.items()}) for a, v in xc.items()},
                           "context_path_root_to_leaf": path_info(px, "ctx"),
                           "members_under_context_leaf": members(lf), "members_under_context_parent": members(pp) if pp else []})
        # 4: composite whose part is a chunk
        chunk_parts = [(nm, p) for nm, p in (("L", e.left), ("R", e.right)) if p.token is None]
        if chunk_parts:
            same = []
            for rec in cnt_recs.get(leaf.id, [])[:50]:
                same.append({"yield": " ".join(ymap[id(rec)]), "weight": r3(rec.weight),
                             "its_content_description_part_facets": {a: ({kk: r3(w) for kk, w in v.items()} if isinstance(v, dict) else v)
                                                                     for a, v in rec.cnt.items() if a in ("L", "R")}})
            secs["s4"].append({"ikj": list(key), "yield": yld,
                               "chunk_parts": [{"side": nm, **named(p)} for nm, p in chunk_parts],
                               "content_description": d2["content_description"],
                               "content_leaf_id": leaf.id, "stored_chunks_at_that_content_leaf": same[:8],
                               "n_stored_chunks_at_that_content_leaf": len(cnt_recs.get(leaf.id, [])),
                               "under_leaf_examples": d2["examples_under_content_leaf"]})
    J["s2_chunks"], J["s3_chunks"], J["s4_composite_of_composite"] = secs["s2"], secs["s3"], secs["s4"]

    # ---- 5 learning (not performed)
    J["s5_learning_not_performed"] = {
        "min_weight": L.min_weight, "store": L.store,
        "candidates_top15": [{"ikj": list(k), "words": " ".join(toks[k[0]:k[2]]), "weight_into_both_trees": round(p, 5) if p >= L.min_weight else 0.0}
                             for k, p in ranked],
        "n_candidates_total": len(comps), "n_with_weight_ge_min_weight": sum(1 for p in post.values() if p >= L.min_weight),
        "sum_weights": r3(sum(p for p in post.values() if p >= L.min_weight)),
        "words_weight": 1.0}

    # ---- 6 readouts
    def span_score(t):
        t = list(t)
        spans = [tuple(t[a:b]) for a in range(len(t)) for b in range(a + 2, len(t) + 1)]
        vals = [(" ".join(s), span_w.get(s, 0.0)) for s in spans]
        return sum(v for _, v in vals) / len(spans), vals
    ro = {}
    for name, t in (("sentence", toks), ("scrambled_twin", twin)):
        sw, vals = span_score(t)
        rr = parse_q(t)
        ro[name] = {"tokens": t, "span_w": r3(sw), "n_subspans": len(vals), "n_subspans_stored": sum(1 for _, v in vals if v > 0),
                    "subspans_stored": [[s, r3(v)] for s, v in vals if v > 0][:40],
                    "logZ": r3(rr["logZ"]), "logZ_per_token": r3(rr["logZ"] / len(t)),
                    "chosen_bracketed": None}
        ch = list(rr["chosen"])

        def br(i, j, t=t, ch=ch):
            if j - i == 1:
                return t[i]
            k = next(c[1] for c in ch if (c[0], c[2]) == (i, j))
            return "[" + br(i, k) + " " + br(k, j) + "]"
        ro[name]["chosen_bracketed"] = br(0, len(t))
    J["s6_readouts"] = ro
    snap2 = (len(L.records), L.ctx.root.count, L.cnt.root.count, len(L.stats), dict(L.stats))
    J["memory_unchanged_by_dump"] = snap == snap2
    J["snap"] = {"before": [snap[0], snap[1], snap[2]], "after": [snap2[0], snap2[1], snap2[2]]}
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "g1_s13_n1000")
    with open(p + ".json", "w", encoding="utf-8") as f:
        json.dump(J, f, indent=1)
    with open(p + ".txt", "w", encoding="utf-8") as f:
        f.write(render(J))
    print("memory unchanged:", J["memory_unchanged_by_dump"], "wrote", p, flush=True)


def fmt_path(path):
    out = []
    for nd in path:
        out.append("    d%d node %s %s count %s (%.2f%% of root), %d children" % (nd["depth"], nd["id"], nd["label"], nd["count"], 100 * nd["share_of_root"], nd["n_children"]))
        if "top_words" in nd:
            out.append("        top words : " + ", ".join("%s %s" % (w, c) for w, c in nd["top_words"]))
            out.append("        top chunks: " + ", ".join("%s %s" % (w, c) for w, c in nd["top_chunks"][:5]))
        else:
            out.append("        top chunks: " + ", ".join("%s %s" % (w, c) for w, c in nd["top_chunks"]))
    return out


def render(J):
    o = []
    A = o.append
    A("TRELLIS walkthrough dump, grammar 1, seed %d, n_train %d" % (J["learner"]["seed"], J["learner"]["n_train"]))
    A("sentence: %s   (in train: %s; selection: %s)" % (" ".join(J["sentence"]), J["in_train"], J["selection"]))
    A("twin    : %s" % " ".join(J["twin"]))
    A("gold tags (annotation only, learner never sees them): " + " ".join("%s/%s" % (w, t) for w, t in zip(J["sentence"], [J["gold_tag_annotation_only"][w] for w in J["sentence"]])))
    A("learner: %s" % json.dumps(J["learner"]))
    A("memory unchanged by the dump: %s  %s" % (J["memory_unchanged_by_dump"], J["snap"]))
    A("")
    A("=== 1. ABSTRACTION OF WORDS (context tree) ===")
    for w in J["s1_words"]:
        A("-- word %d '%s'  [gold tag, annotation only: %s]" % (w["pos"], w["word"], w["gold_tag_annotation_only"]))
        A("  context description: " + json.dumps(w["context_description"]))
        A("  band names this word gets as a chunk part: " + json.dumps(w["band_names_used_in_content_facets"]))
        A("  sort path root->leaf:")
        o += fmt_path(w["path_root_to_leaf"])
    A("")
    A("=== 2. COMPOSITION (parse + content tree) ===")
    p = J["s2_parse"]
    A("MBR tree: %s   chosen (i,k,j): %s" % (p["chosen_bracketed"], p["chosen"]))
    A("logZ %s  logZ/token %s" % (p["logZ"], p["logZ_per_token"]))
    A("top 15 (i,k,j) by posterior:")
    for t in p["top15_posterior"]:
        A("  %-10s %.5f  [%s | %s]  span-post(all splits) %.5f %s" % (tuple(t["ikj"]), t["post"], t["left"], t["right"], t["span_post_all_splits"], "CHOSEN" if t["in_chosen"] else ""))
    for c in J["s2_chunks"]:
        A("-- chosen chunk %s '%s'" % (tuple(c["ikj"]), c["yield"]))
        A("  content description: " + json.dumps(c["content_description"]))
        A("  parts: L=%s R=%s" % (json.dumps(c["left_part"]), json.dumps(c["right_part"])))
        A("  content path:")
        o += fmt_path(c["content_path_root_to_leaf"])
        A("  stored chunks under content leaf  : " + "; ".join("%s %s" % (w, v) for w, v in c["examples_under_content_leaf"]))
        A("  stored chunks under content parent: " + "; ".join("%s %s" % (w, v) for w, v in c["examples_under_content_parent"]))
    A("")
    A("=== 3. ABSTRACTION OF THE COMPOSITE (context tree) ===")
    for c in J["s3_chunks"]:
        A("-- chosen chunk %s '%s'" % (tuple(c["ikj"]), c["yield"]))
        A("  context description: " + json.dumps(c["context_description"]))
        A("  context path:")
        o += fmt_path(c["context_path_root_to_leaf"])
        A("  members under context leaf  : " + "; ".join("%s %s" % (w, v) for w, v in c["members_under_context_leaf"]))
        A("  members under context parent: " + "; ".join("%s %s" % (w, v) for w, v in c["members_under_context_parent"]))
    A("")
    A("=== 4. COMPOSITION OF A COMPOSITE ===")
    for c in J["s4_composite_of_composite"]:
        A("-- chunk %s '%s' with chunk part(s) %s" % (tuple(c["ikj"]), c["yield"], json.dumps(c["chunk_parts"])))
        A("  content description: " + json.dumps(c["content_description"]))
        A("  content leaf node %s holds %d stored chunk record(s); first ones:" % (c["content_leaf_id"], c["n_stored_chunks_at_that_content_leaf"]))
        for s in c["stored_chunks_at_that_content_leaf"]:
            A("    %s  w=%s  part facets %s" % (s["yield"], s["weight"], json.dumps(s["its_content_description_part_facets"])))
    A("")
    A("=== 5. LEARNING (NOT performed) ===")
    s5 = J["s5_learning_not_performed"]
    A("code (src/trellis2/trellis3.py): learn() runs parse (1396); store='posterior' -> weight of each (i,k,j) candidate = its posterior (1427-1428); "
      "each word is inserted into the CONTEXT tree at weight 1.0 (1437-1439); each composite with weight >= min_weight (1458-1460) is inserted into the CONTENT tree "
      "(cnt.ifit(e.cnt, w), 1471) and into the CONTEXT tree (ctx.ifit(e.ctx, w), 1477) at weight w; words and the chosen composites then also get FILL / LPART / RPART / SENT "
      "counts at weight 1 (1490-1503). Context of every composite is described with analysed=(key in chosen) (1474).")
    A("store=%s min_weight=%s; candidates with weight >= min_weight: %d of %d, sum of weights %s" % (
        s5["store"], s5["min_weight"], s5["n_with_weight_ge_min_weight"], s5["n_candidates_total"], s5["sum_weights"]))
    for t in s5["candidates_top15"]:
        A("  %-10s %-40s weight %s" % (tuple(t["ikj"]), t["words"], t["weight_into_both_trees"]))
    A("")
    A("=== 6. READOUTS ===")
    for k, v in J["s6_readouts"].items():
        A("%s: %s" % (k, " ".join(v["tokens"])))
        A("  span_w %s over %d sub-spans (%d stored); logZ %s; logZ/token %s; MBR %s" % (v["span_w"], v["n_subspans"], v["n_subspans_stored"], v["logZ"], v["logZ_per_token"], v["chosen_bracketed"]))
        A("  stored sub-spans: " + "; ".join("%s=%s" % (s, w) for s, w in v["subspans_stored"]))
    return "\n".join(o) + "\n"


if __name__ == "__main__":
    main()

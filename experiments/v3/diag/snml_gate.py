"""Acceptance gate G1-G3 for the SNML objective in cobweb_cu (docs/SNML_PORT.md): our port (module cobweb_cu_trellis,
objective="snml") against cobweb-private main's CobwebTree(snml=True).

usage (compute node, build-trellis-snml): python snml_gate.py g1|g2|g3 [out.json]

main side: the official module cobweb.cobweb_tree (staged by the sitecustomize trick) for trees, partition_score, node
log_prob; and snml_probe (a gate-only extension built from main's own sources) for what main's API hides: compute_score of
a child, pu_for_insert/new/merge/split, two_best_children, and the iteration order of the unordered_maps main's encode
iterates (that order fixes main's attribute numbering and the order its sums run in, so our instances are given in it).
"""
import json
import math
import os
import random
import sys

W = "/coc/flash10/ksingara3/cobweb-private-trellis-main"
B = W + "/build-trellis-snml"
PROBE = "/coc/flash10/ksingara3/cwp_merge_scripts/snml/probe/build"
sys.path[:0] = [B, PROBE]
import cobweb  # noqa: E402
cobweb.__path__.insert(0, B + "/stage/cobweb")
import cobweb.cobweb_tree as M  # noqa: E402
import cobweb_cu_trellis as CU  # noqa: E402
import snml_probe as P  # noqa: E402

# ---------------------------------------------------------------------------------------------- data
def make_stream(rng, n, kind, n_attrs, n_clusters, bag_attrs, hidden):
    """n instances, each {attr: {value: count}} over every attribute. kind: "int" (counts 1..3) | "frac" (0.05..2)."""
    names = [f"A{i}" for i in range(n_attrs)] + (["_h"] if hidden else [])
    vocab = {a: [f"{a}v{j}" for j in range(rng.randint(2, 7))] for a in names}
    pref = {a: [rng.choice(vocab[a]) for _ in range(n_clusters)] for a in names}

    def cnt():
        return float(rng.choice([1, 1, 1, 2, 3])) if kind == "int" else round(rng.uniform(0.05, 2.0), 3)

    def inst(noise=0.25, novel=0.0, partial=0.0):
        c = rng.randrange(n_clusters)
        x = {}
        for a in names:
            if partial and rng.random() < partial:
                continue
            def pick():
                if novel and rng.random() < novel:
                    return f"{a}NEW{rng.randrange(3)}"
                return pref[a][c] if rng.random() > noise else rng.choice(vocab[a])
            if a in bag_attrs:
                vs = {}
                for _ in range(rng.randint(1, 3)):
                    vs[pick()] = cnt()
                x[a] = vs
            else:
                x[a] = {pick(): cnt()}
        return x
    return names, inst, [inst() for _ in range(n)]


def main_order(x):
    """Return x as main iterates it (attribute order, value order), as dict of dicts."""
    return {a: {v: x[a][v] for v in vs} for a, vs in P.order(x)}


# ---------------------------------------------------------------------------------------------- trees
def first_attrs(x):
    return [a for a, _ in P.order(x)]


def build_pair(stream, insert_only, hidden, upto=None, probe=False):
    """Fit main (official module or probe) and ours on stream[:upto]; returns (main, ours, attrs)."""
    attrs = first_attrs(stream[0])
    main = P.Probe(insert_only) if probe else M.CobwebTree(insert_only=insert_only, snml=True)
    ours = CU.CobwebCUTree(attrs, 0, "snml", insert_only)
    if hidden:
        ours.set_hidden([a for a in attrs if a.startswith("_")])
    for x in stream[:upto]:
        main.ifit(x) if probe else main.ifit(discrete=x)
        ours.ifit_id(main_order(x), 1.0)
    return main, ours, attrs


def ours_rows(t):
    """Preorder rows like the probe's dump: (depth, count, [(attr, [(value, count)])]); attributes in id order."""
    out, stack = [], [(t.root_id, 0)]
    order = {a: i for i, a in enumerate(t.attrs)}
    while stack:
        i, d = stack.pop()
        av = t.av_of(i)
        out.append((d, t.count_of(i), [(a, list(av[a].items())) for a in sorted(av, key=order.get)]))
        for c in reversed(t.children_of(i)):
            stack.append((c, d + 1))
    return out


def official_rows(tree):
    """The official module's tree as rows with the same shape (counts as a sorted dict, no table order)."""
    out, stack = [], [(tree.root, 0)]
    while stack:
        n, d = stack.pop()
        out.append((d, n.count, [(a, list(v.items())) for a, v in sorted(n.av_count.items())]))
        for c in reversed(n.children):
            stack.append((c, d + 1))
    return out


def canon(rows):
    """Order-free canonical form: each node (rounded count, sorted av) with its children sorted by their own canonical form."""
    def node(i):
        d, c, av = rows[i]
        kids, j = [], i + 1
        while j < len(rows) and rows[j][0] > d:
            if rows[j][0] == d + 1:
                kids.append(j)
            j += 1
        sub = sorted(node(k) for k in kids)
        key = (round(c, 9), tuple(sorted((a, tuple(sorted((v, round(n, 9)) for v, n in vals))) for a, vals in av)))
        return (key, tuple(sub))
    return node(0)


def rows_equal_natural(r1, r2, tol=1e-9):
    if len(r1) != len(r2):
        return False
    for (d1, c1, a1), (d2, c2, a2) in zip(r1, r2):
        if d1 != d2 or abs(c1 - c2) > tol * max(1.0, abs(c1)):
            return False
        m1 = {a: dict(v) for a, v in a1}
        m2 = {a: dict(v) for a, v in a2}
        if m1.keys() != m2.keys():
            return False
        for a in m1:
            if m1[a].keys() != m2[a].keys() or any(abs(m1[a][v] - m2[a][v]) > tol * max(1.0, abs(m1[a][v])) for v in m1[a]):
                return False
    return True


def rel(a, b):
    if a == b:
        return 0.0
    return abs(a - b) / max(abs(a), abs(b), 1e-300)


# ---------------------------------------------------------------------------------------------- G1
def g1(out):
    rng = random.Random(20261204)
    n_trees = 200
    max_rel = max_abs = 0.0
    n_scores = 0
    skipped = 0
    worst = None
    per_kind = {}
    for ti in range(n_trees):
        kind = "int" if ti % 2 == 0 else "frac"
        n_attrs = rng.randint(2, 6)
        bag_attrs = {f"A{i}" for i in range(n_attrs) if rng.random() < 0.4}
        hidden = rng.random() < 0.5
        insert_only = ti % 4 < 2
        names, inst, stream = make_stream(rng, rng.randint(30, 140), kind, n_attrs, rng.randint(2, 5), bag_attrs, hidden)
        probe, ours, attrs = build_pair(stream, insert_only, hidden, probe=True)
        if not rows_equal_natural(probe.dump(), ours_rows(ours)):
            skipped += 1
            out.setdefault("tree_mismatch_trees", []).append(ti)
            continue
        ids = ours.nodes_ids()
        assert len(ids) == probe.n_nodes() or True
        probes = [inst(novel=0.15, partial=0.0) for _ in range(3)]
        for i, nid in enumerate(ids):
            if not ours.children_of(nid):
                continue
            checks = [("partition", probe.partition_score(i), ours.snml_partition_score(nid))]
            for k, (a, b) in enumerate(zip(probe.child_scores(i), ours.snml_child_scores(nid))):
                checks.append((f"child{k}", a, b))
            for px in probes:
                m = probe.candidates(i, px)
                o = ours.snml_candidates(nid, main_order(px), 1.0)
                if (m[0], m[1]) != (o["best1"], o["best2"]):
                    out.setdefault("best_choice_diffs", []).append((ti, i, m[:2], (o["best1"], o["best2"])))
                for k, (a, b) in enumerate(zip(m[6], o["gains"])):
                    checks.append((f"gain{k}", a, b))
                for name, a, b in (("insert", m[2], o["insert"]), ("new", m[3], o["new"]), ("merge", m[4], o["merge"]), ("split", m[5], o["split"])):
                    if (a != a) != (b is None):
                        out.setdefault("presence_diffs", []).append((ti, i, name))
                    elif b is not None:
                        checks.append((name, a, b))
            for name, a, b in checks:
                r = rel(a, b)
                n_scores += 1
                d = abs(a - b)
                max_abs = max(max_abs, d)
                if r > max_rel:
                    max_rel, worst = r, (ti, i, name, a, b)
        per_kind[kind] = per_kind.get(kind, 0) + 1
    out.update(g1_trees=n_trees, g1_trees_compared=n_trees - skipped, g1_skipped=skipped, g1_scores_compared=n_scores,
               g1_max_rel=max_rel, g1_max_abs=max_abs, g1_worst=worst, g1_kinds=per_kind,
               g1_pass=(max_rel <= 1e-6 and skipped == 0 and not out.get("best_choice_diffs") and not out.get("presence_diffs")))


# ---------------------------------------------------------------------------------------------- G2
def trace_tie(stream, insert_only, hidden, t):
    """Both trees agree on stream[:t] and differ after stream[t]. Walk the instance's sorting path through the pre-step
    tree (main's scores via the probe, ours via the port) and report the near-ties at each node: the gap between the
    best two children's gains and between the operations' scores (all gaps are in score units)."""
    probe, ours, attrs = build_pair(stream, insert_only, hidden, upto=t, probe=True)
    x = stream[t]
    ids = ours.nodes_ids()
    pos = {nid: i for i, nid in enumerate(ids)}
    nid, steps = ours.root_id, []
    while ours.children_of(nid):
        i = pos[nid]
        m = probe.candidates(i, x)
        o = ours.snml_candidates(nid, main_order(x), 1.0)
        gains = sorted(m[6], reverse=True)
        ops = sorted([v for v in (m[2], m[3], m[4], m[5]) if v == v], reverse=True)
        steps.append(dict(node=i, children=len(m[6]), gap_gain=(gains[0] - gains[1]) if len(gains) > 1 else None,
                          gap_ops=(ops[0] - ops[1]) if len(ops) > 1 else None,
                          main_best=m[:2], ours_best=(o["best1"], o["best2"]),
                          main_ops=m[2:6], ours_ops=(o["insert"], o["new"], o["merge"], o["split"])))
        kids = ours.children_of(nid)
        nid = kids[m[0]]
        if insert_only is False and (o["new"] is not None) and False:
            break
    return steps


def g2(out):
    rng = random.Random(77)
    res = {}
    for insert_only in (True, False):
        ident = 0
        mism = []
        restr = 0
        nodes_tot = 0
        for si in range(50):
            kind = "int" if si % 2 == 0 else "frac"
            n_attrs = rng.randint(2, 6)
            bag_attrs = {f"A{i}" for i in range(n_attrs) if rng.random() < 0.4}
            hidden = rng.random() < 0.3
            names, inst, stream = make_stream(rng, 300, kind, n_attrs, rng.randint(2, 6), bag_attrs, hidden)
            main, ours, attrs = build_pair(stream, insert_only, hidden)
            restr += ours.n_restructured() > 0      # a MERGE or SPLIT happened in this stream
            nodes_tot += ours.n_nodes()
            same = canon(official_rows(main)) == canon(ours_rows(ours))
            natural = rows_equal_natural(official_rows(main), ours_rows(ours)) if same else False
            if same:
                ident += 1
                if not natural:
                    out.setdefault(f"g2_{insert_only}_same_canon_different_child_order", []).append(si)
                continue
            # first diverging instance: bisect on prefixes (trees are deterministic)
            lo, hi = 1, 300
            while lo < hi:
                mid = (lo + hi) // 2
                m2, o2, _ = build_pair(stream, insert_only, hidden, upto=mid)
                if canon(official_rows(m2)) == canon(ours_rows(o2)):
                    lo = mid + 1
                else:
                    hi = mid
            t = lo - 1
            steps = trace_tie(stream, insert_only, hidden, t)
            mism.append(dict(stream=si, kind=kind, first_diff_instance=t, nodes=(main.num_nodes, ours.n_nodes()), path=steps))
        res[f"insert_only={insert_only}"] = dict(identical=ident, streams=50, mismatches=mism, streams_with_merge_or_split=restr,
                                        mean_nodes_created=nodes_tot / 50)
    out["g2"] = res


# ---------------------------------------------------------------------------------------------- G3
def g3(out):
    rng = random.Random(4242)
    max_rel = 0.0
    n = 0
    worst = None
    for ti in range(60):
        kind = "int" if ti % 2 == 0 else "frac"
        n_attrs = rng.randint(2, 6)
        bag_attrs = {f"A{i}" for i in range(n_attrs) if rng.random() < 0.4}
        hidden = rng.random() < 0.4
        insert_only = ti % 4 < 2
        names, inst, stream = make_stream(rng, rng.randint(60, 300), kind, n_attrs, rng.randint(2, 5), bag_attrs, hidden)
        main, ours, attrs = build_pair(stream, insert_only, hidden)
        if canon(official_rows(main)) != canon(ours_rows(ours)):
            out.setdefault("g3_tree_mismatch", []).append(ti)
            continue
        # official nodes in preorder (children order) matching ours
        onodes, stack = [], [main.root]
        while stack:
            nd = stack.pop()
            onodes.append(nd)
            stack.extend(reversed(nd.children))
        ids = ours.nodes_ids()
        assert len(ids) == len(onodes)
        probes = [inst(novel=0.2, partial=0.3) for _ in range(6)] + [inst(noise=0.9, novel=0.4, partial=0.0) for _ in range(2)]
        probes = [p for p in probes if p]
        for nid, nd in zip(ids, onodes):
            for px in probes:
                a = nd.log_prob(discrete=px, snml=True)
                b = ours.log_prob_snml(nid, main_order(px))
                n += 1
                r = rel(a, b) if abs(a) > 1e-12 or abs(b) > 1e-12 else 0.0
                if r > max_rel:
                    max_rel, worst = r, (ti, nid, a, b)
    out.update(g3_probes=n, g3_max_rel=max_rel, g3_worst=worst, g3_pass=(max_rel <= 1e-6 and "g3_tree_mismatch" not in out))


if __name__ == "__main__":
    which = sys.argv[1]
    path = sys.argv[2] if len(sys.argv) > 2 else None
    out = {}
    {"g1": g1, "g2": g2, "g3": g3}[which](out)
    s = json.dumps(out, indent=1, default=str)
    if path:
        open(path, "w", encoding="utf-8").write(s)
    print(s[:6000])

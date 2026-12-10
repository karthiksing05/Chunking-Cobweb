"""Reproducible G1 and embedded G2 evaluation for Zero-Weight Two-Tree SNML TRELLIS
(src/trellis2/trellis_snml.py).

Seed splits (strict blind-split separation):
  - fresh12: [2003, 2011, 2017, 2027, 2029, 2039, 2053, 2063, 2069, 2081, 2083, 2087]
             12 brand-new never-before-run prime seeds (registered after freezing trellis_snml.py)
  - prior18: [641..661, 701..739, 809..829]
             all 18 previously evaluated seeds pooled as prior/development reference
  - dev:     [13, 17, 19]

Measures:
  - Held-out parsing: recall, precision, F1, prefix-chain FP, right-branching F1,
    verbatim train/held-out overlap share, unseen-only parse F1, and G2 closure-inversion check.
  - Zero-shot unseen semantic-pair comprehension 2AFC on G1 (frequency-matched foils!):
      (a) surface-unseen pairs,
      (b) strictly lemma-unseen pairs (neither word-form pair nor any inflectional variant seen),
      (c) 50% lemma-level hold-out (holding out 50% of legal (lemma_v, lemma_n) & (adj, lemma_n) pairs).
    Compares Full score() (T_ctx + T_cnt), No-T_cnt score(use_tcnt=False), T_cnt-only,
    flat cosine-pooling control over the exact same partner profiles (zero tuned params),
    and raw co-observed pair lookup (0.500 by construction).
  - Top-down production comparing Full (T_cnt), flat nearest-head control (flat_nn),
    raw co-observed controls (raw_anchor, raw_global), and T_ctx-only:
    distinct new strings, syntactic consistency, Sem|Syn, unseen-pair validity (U-Sem),
    structural novelty (unseen POS tag patterns), and exact paired differences with 95% t-CIs.

Writes full per-seed results and 95% t-CIs to:
  experiments/v3/results/snml_v2/heldout_g1g2.json
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.environ.setdefault(
    "TRELLIS_CWP_BUILD",
    "/coc/flash10/ksingara3/cobweb-private-trellis-main/build-trellis-snml",
)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "v3", "diag"))

import r230_grammar as G1
import r234_grammar2 as G2
from trellis2.trellis_snml import TrellisSNML

SPLITS = {
    "fresh12": [2003, 2011, 2017, 2027, 2029, 2039, 2053, 2063, 2069, 2081, 2083, 2087],
    "prior18": [
        641, 643, 647, 653, 659, 661,
        701, 709, 719, 727, 733, 739,
        809, 811, 821, 823, 827, 829,
    ],
    "dev": [13, 17, 19],
}


def mean_ci(xs):
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return m, 0.0
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
    t_crit = float(stats.t.ppf(0.975, len(xs) - 1))
    return m, t_crit * sd / math.sqrt(len(xs))


def _lemma(w: str) -> str:
    e = G1.LEX.get(w)
    if not e:
        return w
    if e[0] == "n":
        return w[:-1] if e[2] == "pl" else w
    return e[1]


def g1_gold(s):
    n = len(s)
    spans = set()
    _, _, i = G1._parse_np(s, 0)
    if i >= 2:
        spans.add((0, i))
    if n - i >= 2:
        spans.add((i, n))
    if i + 1 < n:
        nxt = i + 1
        if s[nxt] in ("to", "in"):
            if n - nxt >= 2:
                spans.add((nxt, n))
            if n - (nxt + 1) >= 2:
                spans.add((nxt + 1, n))
        elif n - nxt >= 2:
            spans.add((nxt, n))
    return {(a, b) for a, b in spans if 2 <= b - a < n}


def rb_spans(n):
    return {(i, n) for i in range(1, n - 1)}


def _cosine_counters(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    dot = sum(v * b.get(k, 0.0) for k, v in a.items())
    if dot <= 0.0:
        return 0.0
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / max(na * nb, 1e-12)


def _build_flat_controls(L: TrellisSNML):
    """Parameter-free flat similarity controls over the exact same cnt_rh_counts partner profiles:
      - flat_pool_dist[lh]: cosine-weighted average of OTHER heads' normalized Rh profiles
      - flat_nn_partners[lh]: ( {lh, nn}, set(Rh(lh)) | set(Rh(nn)) ) for nearest cosine other head."""
    profs = {h: c for h, c in L.cnt_rh_counts.items() if sum(c.values()) > 0.0}
    norms = {}
    for h, c in profs.items():
        tot = sum(c.values())
        norms[h] = {k: v / tot for k, v in c.items()}

    flat_pool_dist = {}
    flat_nn_partners = {}
    heads = list(profs.keys())
    for h in heads:
        ch = profs[h]
        best_sim = 0.0
        best_other = None
        acc = Counter()
        w_sum = 0.0
        for o in heads:
            if o == h:
                continue
            sim = _cosine_counters(ch, profs[o])
            if sim > 0.0:
                w_sum += sim
                for k, p in norms[o].items():
                    acc[k] += sim * p
                if sim > best_sim:
                    best_sim = sim
                    best_other = o
        if w_sum > 0.0:
            flat_pool_dist[h] = {k: v / w_sum for k, v in acc.items()}
        else:
            flat_pool_dist[h] = {}
        if best_other is not None:
            flat_nn_partners[h] = ({h, best_other}, set(profs[h].keys()) | set(profs[best_other].keys()))
        else:
            flat_nn_partners[h] = ({h}, set(profs[h].keys()))
    return flat_pool_dist, flat_nn_partners


def eval_arm(L: TrellisSNML, train_set, train_tags, tag_map, judge_fn, seed: int,
             use_cnt: bool = True, obs_pairs=None, custom_partner_fn=None):
    grng = random.Random(9000 + seed)
    orig_fn = L._cnt_concept_partners
    if custom_partner_fn is not None:
        L._cnt_concept_partners = custom_partner_fn
    elif not use_cnt:
        L._cnt_concept_partners = lambda *a, **k: (set(), set())
    try:
        seen_new = set()
        seen_unseen_tags = set()
        syn_ok = 0
        sem_ok = 0
        unseen_tag_syn = 0
        unseen_pair_syn = 0
        unseen_pair_sem = 0
        samples = []
        for _ in range(1600):
            s = L.generate(grng)
            if not s:
                continue
            ts = tuple(s)
            tg = tuple(tag_map[w] for w in s)
            if tg not in train_tags and tg not in seen_unseen_tags:
                seen_unseen_tags.add(tg)
                cls_t, _ = judge_fn(s)
                if cls_t in ("syn", "sem"):
                    unseen_tag_syn += 1
            if ts in train_set or ts in seen_new:
                continue
            seen_new.add(ts)
            cls, _ = judge_fn(s)
            if cls in ("syn", "sem"):
                syn_ok += 1
                if cls == "sem":
                    sem_ok += 1
                    if len(samples) < 5:
                        samples.append(" ".join(s))
                if obs_pairs is not None:
                    has_unseen_pair = False
                    for i, w in enumerate(s):
                        e = G1.LEX.get(w)
                        if not e:
                            continue
                        if e[0] == "adj" and i + 1 < len(s) and G1.LEX.get(s[i + 1], ("",))[0] == "n":
                            if (w, s[i + 1]) not in obs_pairs:
                                has_unseen_pair = True
                        if e[0] == "v" and G1.VERBS[e[1]][1] == "vt":
                            for j in range(i + 1, min(i + 4, len(s))):
                                if G1.LEX.get(s[j], ("",))[0] == "n":
                                    if (w, s[j]) not in obs_pairs:
                                        has_unseen_pair = True
                                    break
                    if has_unseen_pair:
                        unseen_pair_syn += 1
                        if cls == "sem":
                            unseen_pair_sem += 1
    finally:
        L._cnt_concept_partners = orig_fn
    dn = len(seen_new)
    nut = len(seen_unseen_tags)
    return {
        "distinct_new": dn,
        "syn_share": syn_ok / max(dn, 1),
        "sem_given_syn": sem_ok / max(syn_ok, 1),
        "unseen_tag_pats": nut,
        "valid_unseen_tag_pats": unseen_tag_syn,
        "valid_unseen_tag_share": unseen_tag_syn / max(nut, 1),
        "unseen_pair_syn": unseen_pair_syn,
        "valid_unseen_head_pairs": unseen_pair_sem,
        "unseen_pair_sem_given_syn": unseen_pair_sem / max(unseen_pair_syn, 1),
        "samples": samples,
    }


def _eval_unseen_semantic_2afc(L: TrellisSNML, obs_vn: set, obs_vn_lemma: set,
                               word_freq: Counter, seed: int, lemma_new_only: bool = False):
    """Frequency-matched zero-shot semantic-pair 2AFC on strictly unseen (Vt, N) pairs.
    Matches each invalid foil's training frequency as closely as possible to the valid noun
    so the frequency confound is removed (no-T_cnt sits near 0.500 chance)."""
    all_vt = [w for w, e in G1.LEX.items() if e[0] == "v" and G1.VERBS[e[1]][1] == "vt"]
    all_n = [w for w, e in G1.LEX.items() if e[0] == "n"]
    flat_pool, _ = _build_flat_controls(L)
    rng = random.Random(20000 + seed + (1000 if lemma_new_only else 0))

    w_full = w_notcnt = w_tcnt_only = w_flat = tot = 0.0
    for v in all_vt:
        if v not in L.cnt_role_leaf:
            continue
        subj = "boy" if G1.LEX[v][2] == "sg" else "boys"
        ot = G1.VERBS[G1.LEX[v][1]][3]
        lv = _lemma(v)
        valids = [
            nw for nw in all_n
            if G1.LEX[nw][1] in ot and G1.LEX[nw][2] == "sg"
            and (v, nw) not in obs_vn
            and (not lemma_new_only or (lv, _lemma(nw)) not in obs_vn_lemma)
        ]
        invalids = [
            nw for nw in all_n
            if G1.LEX[nw][1] not in ot and G1.LEX[nw][2] == "sg"
            and (v, nw) not in obs_vn
        ]
        if not valids or not invalids:
            continue
        fp = flat_pool.get(v, {})
        for nv in valids:
            fnv = word_freq.get(nv, 0)
            # Frequency-match foil: closest training frequency (random tie-break)
            min_d = min(abs(word_freq.get(ni, 0) - fnv) for ni in invalids)
            cands = [ni for ni in invalids if abs(word_freq.get(ni, 0) - fnv) == min_d]
            ni = rng.choice(cands)
            sg, sb = ["the", subj, v, "a", nv], ["the", subj, v, "a", ni]

            a, b = L.score(sg, use_tcnt=True), L.score(sb, use_tcnt=True)
            w_full += 1.0 if a > b else (0.5 if a == b else 0.0)
            a, b = L.score(sg, use_tcnt=False), L.score(sb, use_tcnt=False)
            w_notcnt += 1.0 if a > b else (0.5 if a == b else 0.0)
            a, b = L.tcnt_pair_logodds(v, nv), L.tcnt_pair_logodds(v, ni)
            w_tcnt_only += 1.0 if a > b else (0.5 if a == b else 0.0)
            a, b = fp.get(nv, 0.0), fp.get(ni, 0.0)
            w_flat += 1.0 if a > b else (0.5 if a == b else 0.0)
            tot += 1.0
    return {
        "n_pairs": int(tot),
        "full_acc": round(w_full / max(tot, 1.0), 4),
        "no_tcnt_acc": round(w_notcnt / max(tot, 1.0), 4),
        "tcnt_only_acc": round(w_tcnt_only / max(tot, 1.0), 4),
        "flat_pool_acc": round(w_flat / max(tot, 1.0), 4),
        "raw_pair_acc": 0.5,
    }


def _eval_lemma_heldout50_2afc(corp_train, seed: int):
    """Hold out 50% of legal (lemma_v, lemma_n) and (adj, lemma_n) pairs from training,
    then evaluate strictly lemma-new (Vt, N) 2AFC with frequency-matched foils."""
    vt_lemmas = sorted({G1.LEX[w][1] for w, e in G1.LEX.items() if e[0] == "v" and G1.VERBS[e[1]][1] == "vt"})
    adj_lemmas = sorted([w for w, e in G1.LEX.items() if e[0] == "adj" and len(G1.ADJ[w]) < len(G1.ALL)])
    n_lemmas = {t: list(ws) for t, ws in G1.NOUNS.items()}
    rng = random.Random(10000 + seed)

    held_lemma_pairs = set()
    for vl in vt_lemmas:
        ot = G1.VERBS[vl][3]
        ns = [nl for t in sorted(ot) for nl in n_lemmas[t]]
        rng.shuffle(ns)
        for nl in ns[: len(ns) // 2]:
            held_lemma_pairs.add((vl, nl))
    for al in adj_lemmas:
        nt = G1.ADJ[al]
        ns = [nl for t in sorted(nt) for nl in n_lemmas[t]]
        rng.shuffle(ns)
        for nl in ns[: len(ns) // 2]:
            held_lemma_pairs.add((al, nl))

    L = TrellisSNML(seed=seed)
    obs_vn, obs_vn_lemma = set(), set()
    word_freq = Counter()
    for s, _ in corp_train:
        skip = False
        for i, w in enumerate(s):
            e = G1.LEX[w]
            if e[0] == "v" and G1.VERBS[e[1]][1] == "vt" and (e[1], _lemma(s[-1])) in held_lemma_pairs:
                skip = True
            if e[0] == "adj" and i + 1 < len(s) and (e[1], _lemma(s[i + 1])) in held_lemma_pairs:
                skip = True
        if skip:
            continue
        L.learn(s)
        for w in s:
            word_freq[w] += 1
            e = G1.LEX[w]
            if e[0] == "v" and G1.VERBS[e[1]][1] == "vt":
                obs_vn.add((w, s[-1]))
                obs_vn_lemma.add((e[1], _lemma(s[-1])))
    return _eval_unseen_semantic_2afc(L, obs_vn, obs_vn_lemma, word_freq, seed, lemma_new_only=True)


def _extract_tcnt_concepts(L: TrellisSNML, max_k: int = 12):
    """Return unedited top fine T_cnt concepts sorted by count (both clean and mixed)."""
    seen = set()
    out = []
    for lh in sorted(L.cnt_role_leaf, key=lambda w: -L.cnt_role_last_w.get(w, 0.0)):
        nd = L.cnt_fine_node(lh)
        if nd is None or nd.id in seen:
            continue
        seen.add(nd.id)
        lhs = sorted(L._cnt_subtree_lhs(nd))
        rhs = [k for k, _ in Counter(nd.av.get("Rh") or {}).most_common(10)]
        if 2 <= len(lhs) <= 10:
            out.append({"count": round(nd.count, 1), "Lh": lhs, "Rh_top10": rhs})
    out.sort(key=lambda d: -d["count"])
    return out[:max_k]


def _run_seed(args):
    name, split, seed = args
    mod = G1 if name == "G1" else G2
    gfn = g1_gold if name == "G1" else G2.gold
    corp = mod.load_corpus(seed, 1000)
    train_set = {tuple(s) for s, _ in corp["train"]}
    train_tags = {tuple(mod.TAG[w] for w in s) for s, _ in corp["train"]}
    obs_pairs = set()
    obs_vn, obs_vn_lemma = set(), set()
    word_freq = Counter()
    for s, _ in corp["train"]:
        for i in range(len(s)):
            word_freq[s[i]] += 1
            for j in range(i + 1, len(s)):
                obs_pairs.add((s[i], s[j]))
        if name == "G1":
            for w in s:
                e = G1.LEX[w]
                if e[0] == "v" and G1.VERBS[e[1]][1] == "vt":
                    obs_vn.add((w, s[-1]))
                    obs_vn_lemma.add((e[1], _lemma(s[-1])))

    L = TrellisSNML(seed=seed)
    for s, _ in corp["train"]:
        L.learn(s)

    tp = fp = fn = pfp = totp = 0
    utp = ufp = ufn = n_overlap = 0
    rbtp = rbfp = rbfn = 0
    held_500 = corp["held"][:500]
    for s in held_500:
        pred = L.parse(s)
        g = gfn(s)
        tp += len(pred & g); fp += len(pred - g); fn += len(g - pred); totp += len(pred)
        if tuple(s) in train_set:
            n_overlap += 1
        else:
            utp += len(pred & g); ufp += len(pred - g); ufn += len(g - pred)
        for a, b in (pred - g):
            if a == 0 and s[b - 1] in ("that", "with", "at", "to", "in"):
                pfp += 1
        rbp = rb_spans(len(s))
        rbtp += len(rbp & g); rbfp += len(rbp - g); rbfn += len(g - rbp)

    rec = tp / max(tp + fn, 1)
    prec = tp / max(tp + fp, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    urec = utp / max(utp + ufn, 1)
    uprec = utp / max(utp + ufp, 1)
    uf1 = 2 * uprec * urec / max(uprec + urec, 1e-9)
    rbr = rbtp / max(rbtp + rbfn, 1)
    rbp_ = rbtp / max(rbtp + rbfp, 1)
    rb_f1 = 2 * rbp_ * rbr / max(rbp_ + rbr, 1e-9)

    # Build raw controls and flat nearest-head control on the exact same trained learner L
    by_anchor_l, by_anchor_r = defaultdict(set), defaultdict(set)
    by_global_l, by_global_r = defaultdict(set), defaultdict(set)
    for (al, ar, lh, rh, kind), _ in L.cnt_counts.items():
        by_anchor_l[(al, ar, kind, rh)].add(lh)
        by_anchor_r[(al, ar, kind, lh)].add(rh)
        by_global_l[rh].add(lh)
        by_global_r[lh].add(rh)
    _, flat_nn_partners = _build_flat_controls(L)

    full_gen = eval_arm(L, train_set, train_tags, mod.TAG, mod.judge, seed, use_cnt=True, obs_pairs=obs_pairs)
    flat_nn = eval_arm(
        L, train_set, train_tags, mod.TAG, mod.judge, seed, obs_pairs=obs_pairs,
        custom_partner_fn=lambda ck, lh, rh, kind="adj": flat_nn_partners.get(lh, (set(), set())) if kind == "adj" else (set(), set()),
    )
    raw_anchor = eval_arm(
        L, train_set, train_tags, mod.TAG, mod.judge, seed, obs_pairs=obs_pairs,
        custom_partner_fn=lambda ck, lh, rh, kind="adj": (
            by_anchor_l.get((ck[1], ck[2], kind, rh), {lh}),
            by_anchor_r.get((ck[1], ck[2], kind, lh), {rh}),
        ),
    )
    raw_global = eval_arm(
        L, train_set, train_tags, mod.TAG, mod.judge, seed, obs_pairs=obs_pairs,
        custom_partner_fn=lambda ck, lh, rh, kind="adj": (
            by_global_l.get(rh, {lh}),
            by_global_r.get(lh, {rh}),
        ),
    )
    ctx_only = eval_arm(L, train_set, train_tags, mod.TAG, mod.judge, seed, use_cnt=False, obs_pairs=obs_pairs)

    row = {
        "seed": seed,
        "parse_rec": rec,
        "parse_prec": prec,
        "parse_f1": f1,
        "held_overlap_share": n_overlap / len(held_500),
        "unseen_parse_f1": uf1,
        "unseen_f1_diff": uf1 - f1,
        "rb_f1": rb_f1,
        "pref_fp": pfp / max(totp, 1),
        "full": full_gen,
        "flat_nn": flat_nn,
        "raw_anchor": raw_anchor,
        "raw_global": raw_global,
        "ctx_only": ctx_only,
        "tcnt_sample_concepts": _extract_tcnt_concepts(L),
    }
    if name == "G2":
        nw = L.coarse_node(("w", "with"))
        nb = L.coarse_node(("w", "boy"))
        ns = L.coarse_node(("w", "sleeps"))
        cl_w = round(L._closure(nw), 3) if nw is not None else 0.0
        cl_b = round(L._closure(nb), 3) if nb is not None else 0.0
        row["g2_diag"] = {
            "sleeps_with_merged": bool(ns is not None and nw is not None and ns.id == nw.id),
            "closure_with": cl_w,
            "closure_boy": cl_b,
            "closure_inverted": bool(cl_w > cl_b),
        }
    if name == "G1":
        row["unseen_2afc_surface"] = _eval_unseen_semantic_2afc(L, obs_vn, obs_vn_lemma, word_freq, seed, lemma_new_only=False)
        row["unseen_2afc_lemma_new"] = _eval_unseen_semantic_2afc(L, obs_vn, obs_vn_lemma, word_freq, seed, lemma_new_only=True)
        row["unseen_2afc_lemma_heldout50"] = _eval_lemma_heldout50_2afc(corp["train"], seed)
    return name, split, row


def _summarize(rows):
    summary = {}
    for k in ("parse_rec", "parse_prec", "parse_f1", "held_overlap_share", "unseen_parse_f1", "rb_f1", "pref_fp"):
        m, ci = mean_ci([r[k] for r in rows])
        summary[k] = [round(m, 4), round(ci, 4)]
    summary["max_abs_unseen_f1_diff"] = round(max(abs(r["unseen_f1_diff"]) for r in rows), 4)
    summary["parse_f1_sorted"] = [round(r["parse_f1"], 3) for r in sorted(rows, key=lambda x: x["parse_f1"])]

    arms = ("full", "flat_nn", "raw_anchor", "raw_global", "ctx_only")
    for arm in arms:
        summary[arm] = {}
        for k in ("distinct_new", "syn_share", "sem_given_syn",
                  "unseen_tag_pats", "valid_unseen_tag_pats", "valid_unseen_tag_share",
                  "valid_unseen_head_pairs", "unseen_pair_sem_given_syn"):
            m, ci = mean_ci([r[arm][k] for r in rows])
            summary[arm][k] = [round(m, 4), round(ci, 4)]

    # Exact paired differences (Full minus each control/ablation) with 95% t-CIs
    summary["paired_full_minus"] = {}
    for ctrl in ("flat_nn", "raw_anchor", "raw_global", "ctx_only"):
        summary["paired_full_minus"][ctrl] = {}
        for k in ("distinct_new", "syn_share", "sem_given_syn", "valid_unseen_head_pairs", "unseen_pair_sem_given_syn"):
            diffs = [r["full"][k] - r[ctrl][k] for r in rows]
            dm, dci = mean_ci(diffs)
            wins = sum(1 for d in diffs if d > 0)
            summary["paired_full_minus"][ctrl][k] = [round(dm, 4), round(dci, 4), f"{wins}/{len(diffs)}"]

    if "unseen_2afc_surface" in rows[0]:
        for tk in ("unseen_2afc_surface", "unseen_2afc_lemma_new", "unseen_2afc_lemma_heldout50"):
            summary[tk] = {}
            for mk in ("n_pairs", "full_acc", "no_tcnt_acc", "tcnt_only_acc", "flat_pool_acc"):
                m, ci = mean_ci([r[tk][mk] for r in rows])
                summary[tk][mk] = [round(m, 4), round(ci, 4)]
            dm1, dci1 = mean_ci([r[tk]["full_acc"] - r[tk]["no_tcnt_acc"] for r in rows])
            dm2, dci2 = mean_ci([r[tk]["tcnt_only_acc"] - r[tk]["flat_pool_acc"] for r in rows])
            summary[tk]["paired_full_minus_notcnt"] = [round(dm1, 4), round(dci1, 4)]
            summary[tk]["paired_tcnt_minus_flat"] = [round(dm2, 4), round(dci2, 4)]
            summary[tk]["raw_pair_acc"] = 0.5
    if "g2_diag" in rows[0]:
        inv_f1s = [r["parse_f1"] for r in rows if r["g2_diag"]["closure_inverted"]]
        ok_f1s = [r["parse_f1"] for r in rows if not r["g2_diag"]["closure_inverted"]]
        mrg_f1s = [r["parse_f1"] for r in rows if r["g2_diag"]["sleeps_with_merged"]]
        sep_f1s = [r["parse_f1"] for r in rows if not r["g2_diag"]["sleeps_with_merged"]]
        summary["g2_diag_summary"] = {
            "n_closure_inverted": len(inv_f1s),
            "inv_mean_f1": round(sum(inv_f1s) / len(inv_f1s), 3) if inv_f1s else None,
            "ok_mean_f1": round(sum(ok_f1s) / len(ok_f1s), 3) if ok_f1s else None,
            "n_sleeps_with_merged": len(mrg_f1s),
            "merged_mean_f1": round(sum(mrg_f1s) / len(mrg_f1s), 3) if mrg_f1s else None,
            "sep_mean_f1": round(sum(sep_f1s) / len(sep_f1s), 3) if sep_f1s else None,
        }
    return summary


def main():
    t0 = time.time()
    jobs = [(name, split, seed) for name in ("G1", "G2") for split, seeds in SPLITS.items() for seed in seeds]
    bucket = {name: {sp: [] for sp in SPLITS} for name in ("G1", "G2")}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for name, split, row in ex.map(_run_seed, jobs):
            bucket[name][split].append(row)
            extra = ""
            if name == "G1":
                u = row["unseen_2afc_surface"]
                ul = row["unseen_2afc_lemma_new"]
                extra = f" | 2AFC surf={u['full_acc']:.3f}(no={u['no_tcnt_acc']:.3f},fl={u['flat_pool_acc']:.3f}) lem={ul['full_acc']:.3f}"
            else:
                gd = row["g2_diag"]
                extra = f" | inv={gd['closure_inverted']} mrg={gd['sleeps_with_merged']}"
            print(
                f"  {name}/{split:7s} s{row['seed']}: F1={row['parse_f1']:.3f} | "
                f"Full New={row['full']['distinct_new']:4d} Syn={row['full']['syn_share']:.3f} "
                f"Sem={row['full']['sem_given_syn']:.3f} USem={row['full']['unseen_pair_sem_given_syn']:.3f} | "
                f"Flat Sem={row['flat_nn']['sem_given_syn']:.3f}{extra}",
                flush=True,
            )

    out = {}
    for name in ("G1", "G2"):
        out[name] = {}
        for split in SPLITS:
            rows = sorted(bucket[name][split], key=lambda r: r["seed"])
            out[name][split] = {"rows": rows, "summary": _summarize(rows)}
            print(f"\nSUMMARY {name}/{split}: {json.dumps(out[name][split]['summary'])}", flush=True)

    out_dir = os.path.join(ROOT, "experiments", "v3", "results", "snml_v2")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "heldout_g1g2.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

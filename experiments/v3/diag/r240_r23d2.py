"""R23 D2 (registry r240_concept_chunks.md "R23 D2 registration"): corpus-only check of CLASS-LEVEL frames.  No learner, no cobweb_cu.
usage: python r240_r23d2.py   -> results/story_gen/r240/r23/d2.txt, d2.json
Learner side sees raw tokens only (online union-find).  Gold semtype / syncat / verb selection are used ONLY in score()."""
import json, os, sys
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))
import r230_grammar as G1  # noqa: E402
import r234_grammar2 as G2  # noqa: E402

OUT = os.path.join(HERE, "..", "results", "story_gen", "r240", "r23")
MS, NS, DEV, GRS = (1, 2), (125, 1000), (13, 17, 19), ("g1", "g2")

DEFS = """DEFINITIONS (written before any score was computed; most literal readings)
- Learner (online, one pass, sentence order): UF over word types. Per sentence: c(w)=UF root of w read ONCE at the start of the sentence
  (the word itself if unclassed) for variant 'class'; c(w)=w for variant 'raw'. For each hole i, frame=(tuple(c[:i]),tuple(c[i+1:])).
  Frame index key -> set of filler word types. If filler w is new for that frame, link[w,u]+=1 for every earlier filler u; link>=m unions
  (as r240_r21d1.word_classes / r240i.FrameClasses). Frame keys already stored are NOT rewritten when classes later merge (stale keys kept;
  the registration only says c(.) is read before this sentence's links).
- Typed share: share of word TYPES (seen in training, of that part of speech by G.LEX: 'n' nouns, 'v' verbs) whose class has >= 2 word types
  (any members, any part of speech).
- Noun semtype purity: over typed nouns, group by class, largest share of one G.LEX noun type (person/animal/food/place/object);
  sum of per-class max counts / typed nouns (r240_r22_diag.classes convention).
- Verb selection kind = the grammar's (subject types, object types) pair for the verb lemma, i.e. G1.semtype(w) = ('v', sorted subj, sorted obj
  or None) (no frame/prep, singular/plural forms share a kind; g2 uses the same VERBS). Verb purity: over typed verbs, per class largest share
  of one selection kind, pooled the same way.
- Syncat purity: G1.syncat(w) (noun+number, verb+frame+prep+number, det+number, adj, prep); g2 function words with/at/that get ('f',w). Over ALL
  words in classes of size >= 2, per class largest share of one syncat, pooled by word types. Also reported: POS purity (G.TAG-level).
- Largest class = max word types in a class; 'classes' = number of classes with >= 2 types (and total incl. singletons in the json).
- Cells: seed means over dev seeds 13/17/19. Best m (class variant, g2 n=1000) = the m passing most gates; tie -> smaller m (stated here before scoring).
- g1 guard: class-level noun purity at g1 n=1000 (same best m) >= raw m=1 (R22's chosen m) noun purity - .05; raw same-m also printed.
"""


class UF:
    def __init__(s): s.p = {}
    def f(s, x):
        s.p.setdefault(x, x)
        while s.p[x] != x:
            s.p[x] = s.p[s.p[x]]; x = s.p[x]
        return x
    def u(s, a, b):
        a, b = s.f(a), s.f(b)
        if a != b: s.p[b] = a


def learn(train, m, level):
    uf, idx, link = UF(), {}, Counter()
    for s in train:
        for w in s: uf.f(w)
        c = [uf.f(w) for w in s] if level == "class" else list(s)
        for i, w in enumerate(s):
            f = idx.setdefault((tuple(c[:i]), tuple(c[i + 1:])), set())
            if w in f: continue
            for u in f:
                k = (u, w) if u < w else (w, u)
                link[k] += 1
                if link[k] >= m: uf.u(u, w)
            f.add(w)
    return {w: uf.f(w) for w in uf.p}


def load(gr, seed, n):
    G = G2 if gr == "g2" else G1
    return [list(s) for s, _ in G.load_corpus(seed, n)["train"]][:n]


def syncat(w):
    return G1.syncat(w) if w in G1.LEX else ("f", w)


def pur(groups, key):
    """groups: class -> words; pooled largest-share purity over all words."""
    tot = sum(len(ws) for ws in groups.values())
    return sum(max(Counter(key(w) for w in ws).values()) for ws in groups.values() if ws) / max(tot, 1)


def score(cls):
    mem = defaultdict(list)
    for w, c in cls.items(): mem[c].append(w)
    sz = {c: len(v) for c, v in mem.items()}
    typed = {w for w, c in cls.items() if sz[c] >= 2}
    nouns = [w for w in cls if w in G1.LEX and G1.LEX[w][0] == "n"]; verbs = [w for w in cls if w in G1.LEX and G1.LEX[w][0] == "v"]
    tn = [w for w in nouns if w in typed]; tv = [w for w in verbs if w in typed]
    gn, gv = defaultdict(list), defaultdict(list)
    for w in tn: gn[cls[w]].append(w)
    for w in tv: gv[cls[w]].append(w)
    big = {c: v for c, v in mem.items() if len(v) >= 2}
    return {"verb_typed": len(tv) / max(len(verbs), 1), "noun_typed": len(tn) / max(len(nouns), 1),
            "noun_pur": pur(gn, lambda w: G1.LEX[w][1]), "verb_pur": pur(gv, lambda w: G1.semtype(w)),
            "syncat_pur": pur(big, syncat), "pos_pur": pur(big, lambda w: G1.TAG.get(w) or G2.TAG[w]),
            "largest": max(sz.values()), "n_classes": len(big), "n_classes_all": len(mem), "n_types": len(cls)}


def comp(cls, train, k=10):
    mem = defaultdict(list)
    for w, c in cls.items(): mem[c].append(w)
    cnt = Counter(w for s in train for w in s)
    out = []
    for c, ws in sorted(mem.items(), key=lambda kv: -len(kv[1]))[:k]:
        pos, sem = Counter(), Counter()
        for w in ws:
            pos[G2.TAG[w]] += 1
            st = (G1.semtype(w) if w in G1.LEX else None)
            sem[(st[1] if st[0] == "n" else ("v:" + "/".join(st[1]) + ">" + ("/".join(st[2]) if st[2] else "-")) if st[0] == "v" else str(st[0])) if st else "func"] += 1
        out.append({"size": len(ws), "pos": dict(pos.most_common()), "semtype": dict(sem.most_common()),
                    "sample": sorted(ws, key=lambda w: -cnt[w])[:10]})
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    R = {}
    for gr in GRS:
        for sd in DEV:
            for n in NS:
                tr = load(gr, sd, n)
                for lv in ("raw", "class"):
                    for m in MS:
                        cls = learn(tr, m, lv)
                        r = score(cls)
                        if gr == "g2" and n == 1000 and sd == 13: r["top10"] = comp(cls, tr)
                        R[(gr, n, lv, m, sd)] = r
                        print(gr, sd, n, lv, m, {k: v for k, v in r.items() if k != "top10"}, flush=True)
    K = ["verb_typed", "noun_typed", "noun_pur", "verb_pur", "syncat_pur", "pos_pur", "largest", "n_classes"]
    mean = lambda gr, n, lv, m, k: sum(R[(gr, n, lv, m, s)][k] for s in DEV) / 3
    L = [DEFS, "TABLE (mean over dev seeds 13/17/19)",
         "| grammar | n | variant | m | verb typed | noun typed | noun semtype purity | verb selection purity | syncat purity | POS purity | largest class | classes (>=2) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for gr in GRS:
        for n in NS:
            for lv in ("raw", "class"):
                for m in MS:
                    L.append("| %s | %d | %s | %d | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.1f | %.1f |" % ((gr, n, lv, m) + tuple(mean(gr, n, lv, m, k) for k in K)))
    gates = {}
    for m in MS:
        g = lambda k: mean("g2", 1000, "class", m, k)
        gates[m] = {"verb typed >= .50": g("verb_typed") >= .50, "verb selection purity >= .70": g("verb_pur") >= .70,
                    "noun semtype purity >= .70": g("noun_pur") >= .70, "syncat purity >= .95": g("syncat_pur") >= .95}
    best = max(MS, key=lambda m: (sum(gates[m].values()), -m))
    gref = mean("g1", 1000, "raw", 1, "noun_pur"); gcls = mean("g1", 1000, "class", best, "noun_pur")
    gates[best]["g1 noun purity >= raw m=1 - .05"] = gcls >= gref - .05
    L += ["", "GATES at g2 n=1000, class-level (mean of 3 seeds), per m:"]
    for m in MS:
        L.append("  m=%d: %s" % (m, " | ".join("%s: %s" % (k, "PASS" if v else "FAIL") for k, v in gates[m].items())))
    L.append("Best m = %d (most gates passed, ties -> smaller m)." % best)
    L.append("g1 n=1000 guard: class-level m=%d noun purity %.3f vs raw m=1 %.3f (raw same-m %.3f; margin allowed .05) -> %s" % (
        best, gcls, gref, mean("g1", 1000, "raw", best, "noun_pur"), "PASS" if gates[best]["g1 noun purity >= raw m=1 - .05"] else "FAIL"))
    ok = all(gates[best].values())
    L.append("VERDICT: %s (class-level, m=%d)" % ("ALL GATES PASS" if ok else "FAIL", best))
    L += ["", "Top 10 classes, g2 n=1000 seed 13, class-level m=%d (size; POS = word types; semtype = noun type / verb subj>obj kind):" % best]
    for e in R[("g2", 1000, "class", best, 13)]["top10"]:
        L.append("  size %d POS %s semtype %s e.g. %s" % (e["size"], e["pos"], e["semtype"], " ".join(e["sample"])))
    L += ["", "Top 10 classes, g2 n=1000 seed 13, raw m=%d (reference):" % best]
    for e in R[("g2", 1000, "raw", best, 13)]["top10"]:
        L.append("  size %d POS %s semtype %s e.g. %s" % (e["size"], e["pos"], e["semtype"], " ".join(e["sample"])))
    open(OUT + "/d2.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump({"|".join(map(str, k)): v for k, v in R.items()}, open(OUT + "/d2.json", "w", encoding="utf-8"), indent=1)
    print("\n".join(L[len(DEFS.splitlines()) + 1:]))


if __name__ == "__main__":
    main()

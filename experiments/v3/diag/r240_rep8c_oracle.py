"""R8c diagnostic: is the verb / with confound in the window information or in the CU tree?
Type vectors (summed windows, per-slot shares, w in 1,2,5) clustered by average-linkage cosine (scipy); report the
token-weighted non-verb share of clusters holding main verbs at 8 / 32 types (cluster = cut of the dendrogram into
#types/8 and #types/32 clusters) and which non-verbs land with verbs. Training sentences only; gold TAG only to score."""
import sys, os, collections, json
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r234_grammar2 as G2
out = {}
for seed in (13, 17, 19):
    tr = [s for s, _ in G2.load_corpus_full(seed, 1000)["train"]]
    cnt = collections.Counter(w for s in tr for w in s)
    types = sorted(cnt)
    for w, ora in ((2, False), (5, False), (2, True), (5, True)):
        feats = collections.defaultdict(collections.Counter)
        for s in tr:
            p = ["<s>"] * w + list(s) + ["</s>"] * w
            if ora:   # ORACLE (diagnostic only): token after / before the smallest multi-word gold span the word starts
                G = G2.gold(s)
                for i, t in enumerate(s):
                    sp = [b for a, b in G if a == i and b - a >= 2]
                    if sp:
                        b = min(sp)
                        feats[t]["after=%s" % (s[b] if b < len(s) else "</s>")] += 1
            for i, t in enumerate(s):
                j = i + w
                for k in range(1, w + 1):
                    feats[t]["l%d=%s" % (k, p[j - k])] += 1
                    feats[t]["r%d=%s" % (k, p[j + k])] += 1
        keys = sorted({f for t in types for f in feats[t]})
        ix = {f: i for i, f in enumerate(keys)}
        X = np.zeros((len(types), len(keys)))
        for a, t in enumerate(types):
            for f, c in feats[t].items():
                X[a, ix[f]] = c / cnt[t]
        Z = linkage(X, "average", metric="cosine")
        res = {}
        for per in (8, 32):
            lab = fcluster(Z, max(2, len(types) // per), "maxclust")
            cl = collections.defaultdict(list)
            for t, l in zip(types, lab):
                cl[l].append(t)
            isv = lambda t: G2.TAG.get(t, "").startswith("VB")
            mv = [l for l, ts in cl.items() if any(isv(t) for t in ts)]
            tot = sum(cnt[t] for l in mv for t in cl[l]); nv = sum(cnt[t] for l in mv for t in cl[l] if not isv(t))
            res[per] = {"confound": round(nv / tot, 3), "n_clusters": len(cl),
                        "nonverbs_with_verbs": sorted({t for l in mv for t in cl[l] if not isv(t)}, key=lambda t: -cnt[t])[:15]}
        out["s%d_w%d%s" % (seed, w, "_oracle" if ora else "")] = res
        print(seed, w, ora, json.dumps(res))
json.dump(out, open(os.path.join(os.path.dirname(__file__), "../results/story_gen/r240/rep8c_oracle.json"), "w"), indent=1)

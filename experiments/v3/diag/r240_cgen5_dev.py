"""r240 R2e dev grid: beta in {1,2,4,8}, seeds 13/17/19; chooses beta per the registration -> r2e_dev.txt / r2e_dev.json"""
import json
import sys

sys.path.insert(0, "src")
sys.path.insert(0, "experiments/v3/diag")
import r233_analyse as A  # noqa: E402
G = A.G
OUT = "experiments/v3/results/story_gen/r240"
DEV, SIZES, BETAS = (13, 17, 19), (125, 1000), (1, 2, 4, 8)
agg = {}


def stats(sl, hp):
    c = [lb for _, lb in sl]
    syn = c.count("syn") + c.count("sem")
    return {"d": len(c), "syn": syn, "sem": c.count("sem"), "nch": sum(1 for s, lb in sl if lb == "sem" and (A.heads(s.split()) or set()) - hp)}


for n in SIZES:
    for s in DEV:
        tr = [list(x) for x, _ in G.load_corpus(s, n)["train"][:n]]
        seen = {tuple(x) for x in tr}
        hp = set().union(*(A.heads(x) or set() for x in tr))
        r = json.load(open("%s/r2e_dev_s%d_n%d.json" % (OUT, s, n)))
        for b in BETAS:
            agg.setdefault((b, n), []).append(stats(r["conds"]["full_b%g" % b]["sentences"], hp))
        u = {}
        for x in list(open("%s/wg/mb0_s%d_n%d/story_s%d_n%d_arm0.jsonl" % (OUT, s, n, s, n), encoding="utf-8"))[1:]:
            g = json.loads(x).get("gen")
            if g and 3 <= len(g.split()) <= 8 and tuple(g.split()) not in seen:
                u[g] = G.judge(g.split())[0]
        agg.setdefault(("wg", n), []).append(stats(list(u.items()), hp))
m = lambda lst, k: sum(x[k] for x in lst) / len(lst)
L = ["R2e dev grid (seeds 13/17/19, per 1,600): distinct new | syn+sem | syn share | sem share (of syn+sem) | NCh | ratio syn+sem / word generator"]
for n in SIZES:
    w = agg[("wg", n)]
    L.append("n=%d word generator: %.0f | %.1f | %.3f | %.3f | %.1f" % (n, m(w, "d"), m(w, "syn"), m(w, "syn") / m(w, "d"), m(w, "sem") / m(w, "syn"), m(w, "nch")))
score, ok = {}, {}
for b in BETAS:
    row, ratios, shares = "beta=%g" % b, [], []
    for n in SIZES:
        a, w = agg[(b, n)], agg[("wg", n)]
        sh = m(a, "syn") / m(a, "d")
        ratios.append(m(a, "syn") / m(w, "syn"))
        shares.append(sh)
        row += " | n=%d: %.0f | %.1f | %.3f | %.3f | %.1f | %.3f" % (n, m(a, "d"), m(a, "syn"), sh, m(a, "sem") / m(a, "syn"), m(a, "nch"), ratios[-1])
    score[b], ok[b] = min(ratios), all(x >= .90 for x in shares)
    L.append(row + " | min ratio %.3f | syn share >= .90 at both: %s" % (score[b], ok[b]))
cand = [b for b in BETAS if ok[b]] or list(BETAS)
best = max(cand, key=lambda b: score[b])
L.append("CHOSEN beta = %g%s" % (best, "" if any(ok.values()) else " (no beta met the .90 syn share rule; max min-ratio over all)"))
L.append("novelty at dev (pooled over 3 seeds): beta | n | slot words not at leaf | rule draws above leaf | frame = stored sentence's | dist1 | dist2 | dist3+ | seen-rejected share")
for b in BETAS:
    for n in SIZES:
        det, rej, ok_ = [], 0, 0
        for s in DEV:
            r = json.load(open("%s/r2e_dev_s%d_n%d.json" % (OUT, s, n)))
            det += r["conds"]["full_b%g" % b]["detail"]
            rej += r["stats"]["full_b%g" % b].get("seen_reject", 0)
            ok_ += r["stats"]["full_b%g" % b].get("ok", 0)
        sl = [x for d in det for x in d.get("slot_at_leaf", [])]
        ru = [x for d in det for x in d.get("rule_above", [])]
        L.append("beta=%g n=%d | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f" % (b, n, 1 - sum(sl) / max(len(sl), 1), sum(ru) / max(len(ru), 1), sum(1 for d in det if d.get("frame_stored")) / max(len(det), 1),
              *[sum(1 for d in det if (d["dist"] if k < 3 else min(d["dist"], 3)) == k) / max(len(det), 1) for k in (1, 2, 3)], rej / max(rej + ok_, 1)))
open(OUT + "/r2e_dev.txt", "w").write("\n".join(L) + "\n")
json.dump({"best": best, "score": {str(k): v for k, v in score.items()}}, open(OUT + "/r2e_dev.json", "w"))
print("\n".join(L))

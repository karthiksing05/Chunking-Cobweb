"""R31 aggregate (registration in results/story_gen/r240_concept_chunks.md).  OWN memory, seeds 13/17/19.
Syn share at realised type-weighted mean concept sizes 64 and 256 by linear interpolation in log size over the k grid ("n/e" if not spanned).
NON-INFERIOR: mean(X - W) >= -.01 at both sizes.  BETTER: mean(X - W) >= +.03 at both sizes and > 0 on every seed.  X in {W_ip, W_ty, W_tf}.
Decision: highest-mean scheme at least NON-INFERIOR is proposed (not run) for a stage-2 learner change; none -> register option 2.
usage: r240_r31_agg.py -> results/story_gen/r240/r31/summary.txt"""
import json
import math

D = "experiments/v3/results/story_gen/r240/r31"
SEEDS = (13, 17, 19)
ARMS = ("W", "W_f", "W_ip", "W_ty", "W_tf")
SCHEMES = ("W_ip", "W_ty", "W_tf")
TARGETS = (64, 256)
KS = (2, 4, 8, 16, 32, 64, 128)


def interp(arm, target):
    pts = sorted((arm[str(k)]["concept_size_mean_type_weighted"], arm[str(k)]["syn_share"]) for k in KS)
    lo = min(p[0] for p in pts)
    hi = max(p[0] for p in pts)
    if target < lo or target > hi:
        return None
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= target <= x1:
            if x1 == x0:
                return y1
            return y0 + (y1 - y0) * (math.log(target) - math.log(x0)) / (math.log(x1) - math.log(x0))
    return None


def main():
    R = {s: json.load(open("%s/r31_own_s%d.json" % (D, s))) for s in SEEDS}
    o = ["== R31 OWN memory, seeds %s ==" % (SEEDS,), "asserts (full run) per seed: %s" % {s: R[s]["asserts_full_run"] for s in SEEDS}, ""]
    I = {s: {a: {t: interp(R[s]["arms"][a], t) for t in TARGETS} for a in ARMS} for s in SEEDS}
    o.append("Interpolated syn share at realised size (n/e = not evaluable)")
    for t in TARGETS:
        for s in SEEDS:
            o.append("  size %3d seed %d: " % (t, s) + "  ".join("%s %s" % (a, "n/e" if I[s][a][t] is None else "%.3f" % I[s][a][t]) for a in ARMS))
    o.append("")
    o.append("Full curves per seed [k: realised size (type-weighted mean) / syn share / new share / syn new-struct / new-struct]")
    for s in SEEDS:
        for a in ARMS:
            o.append("  seed %d %-5s " % (s, a) + " ".join("k%d:%.1f/%.3f/%.3f/%d/%d" % (
                k, R[s]["arms"][a][str(k)]["concept_size_mean_type_weighted"], R[s]["arms"][a][str(k)]["syn_share"], R[s]["arms"][a][str(k)]["new_share"],
                R[s]["arms"][a][str(k)]["syn_new_structure_count"], R[s]["arms"][a][str(k)]["new_structure_count"]) for k in KS))
    o.append("")
    o.append("Type-name diagnostic (training occurrences): " + "; ".join("seed %d: freq-weighted mean distinct names %.2f, modal-name share %.3f (types %d)" % (
        s, R[s]["type_name_diagnostic"]["mean_distinct_names_freq_weighted"], R[s]["type_name_diagnostic"]["modal_name_share_of_occurrences"],
        R[s]["type_name_diagnostic"]["word_types"]) for s in SEEDS))
    o.append("")
    verdict = {}
    for X in SCHEMES + ("W_f",):
        row, ok_ni, ok_b, means = [], True, True, []
        for t in TARGETS:
            d = [None if I[s][X][t] is None or I[s]["W"][t] is None else I[s][X][t] - I[s]["W"][t] for s in SEEDS]
            if any(x is None for x in d):
                o.append("%s vs W size %d: per-seed diff %s -> not evaluable" % (X, t, ["n/e" if x is None else "%+.3f" % x for x in d]))
                ok_ni = ok_b = False
                means.append(None)
                continue
            m = sum(d) / 3
            means.append(m)
            ni, b = m >= -0.01, (m >= 0.03 and all(x > 0 for x in d))
            ok_ni, ok_b = ok_ni and ni, ok_b and b
            o.append("%s vs W size %d: per-seed diff %s, mean %+.4f -> NI %s, BETTER %s" % (X, t, " ".join("%+.3f" % x for x in d), m, "ok" if ni else "no", "ok" if b else "no"))
        verdict[X] = (ok_ni, ok_b, None if None in means else sum(means) / 2)
        o.append("  => %s: NON-INFERIOR %s, BETTER %s%s" % (X, ok_ni, ok_b, " (report only)" if X == "W_f" else ""))
    o.append("")
    cand = [(verdict[X][2], X) for X in SCHEMES if verdict[X][0]]
    if cand:
        best = max(cand)[1]
        o.append("DECISION: %s is the highest-mean NON-INFERIOR scheme (BETTER=%s) -> propose (not run) for a registered stage-2 learner change; pending Opus adversarial review and user OK." % (best, verdict[best][1]))
    else:
        o.append("DECISION: no scheme is NON-INFERIOR -> register option 2 (tree-chosen cuts) separately.")
    open(D + "/summary.txt", "w", encoding="utf-8").write("\n".join(o) + "\n")
    print("\n".join(o))


if __name__ == "__main__":
    main()

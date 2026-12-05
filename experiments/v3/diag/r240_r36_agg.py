"""R36 aggregate (registration: results/story_gen/r240_concept_chunks.md "### R36 REGISTRATION").  Memories cu, sn; seeds 13/17/19.
Syn share at realised type-weighted mean concept sizes 256 and 512 by interpolation linear in log size over the k grid ("n/e" if not spanned).
Per scheme X in {W_bl, W_blT} vs W per memory: NON-INFERIOR mean(X-W) >= -.01 at both sizes; BETTER mean >= +.03 at both sizes and > 0 on every seed.
W_ty reported as reference only.   usage: r240_r36_agg.py -> results/story_gen/r240/r36/summary.txt, summary.json"""
import json
import math

D = "experiments/v3/results/story_gen/r240/r36"
SEEDS = (13, 17, 19)
MEMS = ("cu", "sn")
ARMS = ("W", "W_ty", "W_bl", "W_blT")
SCHEMES = ("W_bl", "W_blT")
TARGETS = (256, 512)
KS = (2, 4, 8, 16, 32, 64, 128)


def interp(arm, target):
    pts = sorted((arm[str(k)]["concept_size_mean_type_weighted"], arm[str(k)]["syn_share"]) for k in KS)
    if target < pts[0][0] or target > pts[-1][0]:
        return None
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= target <= x1:
            if x1 == x0:
                return y1
            return y0 + (y1 - y0) * (math.log(target) - math.log(x0)) / (math.log(x1) - math.log(x0))
    return None


def main():
    o, S = [], {}
    for mem in MEMS:
        R = {s: json.load(open("%s/r36_%s_s%d.json" % (D, mem, s))) for s in SEEDS}
        o += ["== R36 memory %s, seeds %s ==" % (mem, SEEDS), "asserts (full run) per seed: %s" % {s: R[s]["asserts_full_run"] for s in SEEDS},
              "units per seed: %s" % {s: R[s]["units"] for s in SEEDS}, ""]
        I = {s: {a: {t: interp(R[s]["arms"][a], t) for t in TARGETS} for a in ARMS} for s in SEEDS}
        o.append("Interpolated syn share at realised size (n/e = not evaluable)")
        for t in TARGETS:
            for s in SEEDS:
                o.append("  [%s] size %3d seed %d: " % (mem, t, s) + "  ".join("%s %s" % (a, "n/e" if I[s][a][t] is None else "%.3f" % I[s][a][t]) for a in ARMS))
        o.append("")
        o.append("Same-k grid, syn share per k (k: realised size / syn share / new share / syn new-struct / new-struct)")
        for s in SEEDS:
            for a in ARMS:
                o.append("  [%s] seed %d %-5s " % (mem, s, a) + " ".join("k%d:%.1f/%.3f/%.3f/%d/%d" % (
                    k, R[s]["arms"][a][str(k)]["concept_size_mean_type_weighted"], R[s]["arms"][a][str(k)]["syn_share"], R[s]["arms"][a][str(k)]["new_share"],
                    R[s]["arms"][a][str(k)]["syn_new_structure_count"], R[s]["arms"][a][str(k)]["new_structure_count"]) for k in KS))
        o.append("  same-k mean over seeds, syn share: " + " | ".join("k%d: " % k + " ".join("%s %.3f" % (a, sum(R[s]["arms"][a][str(k)]["syn_share"] for s in SEEDS) / 3) for a in ARMS) for k in KS))
        o.append("")
        o.append("Diagnostics per seed")
        for s in SEEDS:
            d = R[s]["type_name_diagnostic"]
            b = d["W_bl"]
            o.append("  [%s] seed %d: types %d, occurrences %d | W_f band names (R31): freq-wtd distinct %.2f, unwtd %.2f, modal share %.3f" % (
                mem, s, d["word_types"], d["occurrences"], d["mean_distinct_names_freq_weighted"], d["mean_distinct_names_per_type"], d["modal_name_share_of_occurrences"]))
            o.append("      W_bl: distinct names per type freq-weighted %.2f, unweighted %.2f, modal-name share %.3f, distinct W_blT symbols %d" % (
                b["mean_distinct_names_freq_weighted"], b["mean_distinct_names_per_type"], b["modal_name_share_of_occurrences"], b["distinct_blT_symbols"]))
            o.append("      basic-level depth from root (depth:count): %s" % b["depth_from_root"])
            o.append("      depth from path end/leaf (0 = leaf): %s ; kinds %s" % (b["depth_from_leaf"], b["kind_counts"]))
        o.append("")
        for X in SCHEMES + ("W_ty",):
            ok_ni = ok_b = True
            for t in TARGETS:
                d = [None if I[s][X][t] is None or I[s]["W"][t] is None else I[s][X][t] - I[s]["W"][t] for s in SEEDS]
                if any(x is None for x in d):
                    o.append("[%s] %s - W size %d: per-seed %s -> not evaluable" % (mem, X, t, ["n/e" if x is None else "%+.3f" % x for x in d]))
                    ok_ni = ok_b = False
                    continue
                m = sum(d) / 3
                ni, b = m >= -0.01, (m >= 0.03 and all(x > 0 for x in d))
                ok_ni, ok_b = ok_ni and ni, ok_b and b
                o.append("[%s] %s - W size %d: per-seed %s, mean %+.4f -> NI %s, BETTER %s" % (mem, X, t, " ".join("%+.3f" % x for x in d), m, "ok" if ni else "no", "ok" if b else "no"))
            o.append("  => [%s] %s: NON-INFERIOR %s, BETTER %s%s" % (mem, X, ok_ni, ok_b, " (reference only)" if X == "W_ty" else ""))
            S["%s:%s" % (mem, X)] = {"non_inferior": ok_ni, "better": ok_b}
        o.append("")
    prop = [k for k, v in S.items() if v["non_inferior"] and not k.endswith("W_ty")]
    o.append("DECISION: " + ("%s NON-INFERIOR/BETTER -> propose (not run) for a registered stage-2 learner change, pending Opus review and user OK." % prop if prop
                            else "no scheme is NON-INFERIOR on any memory -> report and close option 2."))
    open(D + "/summary.txt", "w", encoding="utf-8").write("\n".join(o) + "\n")
    json.dump(S, open(D + "/summary.json", "w"))
    print("\n".join(o))


if __name__ == "__main__":
    main()

"""R41 Stage 0 aggregation.  usage: r240_r41_s0_agg.py [dir=experiments/v3/results/story_gen/r240/r41/s0]
Reads s0_g{1,2}_s{13,17,19}.json, evaluates the registered clauses S0-1..S0-5 per seed and m (token key; the TAG-key ceiling is report only),
writes summary.txt + summary.json.  A clause passes for an m iff it holds on every dev seed; an m passes Stage 0 iff all five pass."""
import json
import os
import sys

D = sys.argv[1] if len(sys.argv) > 1 else "experiments/v3/results/story_gen/r240/r41/s0"
SEEDS = (13, 17, 19)
MS = (1, 2, 3, 4, 5, 6)
J = {(g, s): json.load(open("%s/s0_%s_s%d.json" % (D, g, s))) for g in ("g1", "g2") for s in SEEDS}


def share(mass, c):
    t = sum(mass.values())
    return mass[c] / t if t else 0.0


def clauses(key):
    """key: token_key | tag_key | tag_key_wordnb.  Returns {m: {seed: {clause: (value-dict, pass)}}}; S0-4 only for token_key."""
    out = {}
    for m in MS:
        out[m] = {}
        for s in SEEDS:
            r2 = J[("g2", s)][key]
            r1 = J[("g1", s)][key]
            pm = r2["per_m"][str(m)]
            c = {}
            v = pm["mass"]["PC"] / r2["base_mass"]["PC"] if r2["base_mass"]["PC"] else 0.0
            c["S0-1"] = ({"filtered_PC": pm["mass"]["PC"], "base_PC": r2["base_mass"]["PC"], "ratio": v}, v <= 0.25)
            auc = r2["AUC_G_DP"]
            dps, dpb = share(pm["mass"], "DP"), share(r2["base_mass"], "DP")
            c["S0-2"] = ({"AUC_G_DP": auc, "filtered_DP_share": dps, "base_DP_share": dpb}, auc is not None and auc >= 0.60 and dps <= dpb)
            gi = pm["GI_admitted_share"]
            c["S0-3"] = ({"GI_admitted_share": gi, "GI_admitted": pm["GI_admitted"], "GI_occ": r2["GI_occ_501_1000"]}, gi is not None and gi >= 0.30)
            if key == "token_key":
                e = J[("g2", s)]["E1C"][str(m)]
                b = J[("g2", s)]["E1C_base"]
                d = {k: (e[k]["syn_share_hits"] - b[k]["syn_share_hits"]) for k in ("8", "32")}
                c["S0-4"] = ({"E1C_filtered": {k: e[k]["syn_share_hits"] for k in ("8", "32")}, "E1C_base": {k: b[k]["syn_share_hits"] for k in ("8", "32")},
                              "delta": d, "coverage_filtered": e["sentences_with_composite_unit"], "coverage_base": b["sentences_with_composite_unit"]},
                             all(x > 0 for x in d.values()))
            g1m = r1["per_m"][str(m)]
            gm, gb = g1m["mass"]["G"], r1["base_mass"]["G"]
            c["S0-5"] = ({"filtered_gold": gm, "base_gold": gb, "ratio": gm / gb if gb else 0.0,
                          "role_ratio": {k: (g1m["role_mass"].get(k, 0.0) / v if v else None) for k, v in r1["base_role_mass"].items()},
                          "role_share_filtered": {k: g1m["role_mass"].get(k, 0.0) / gm if gm else 0.0 for k in r1["base_role_mass"]},
                          "role_share_base": {k: v / gb for k, v in r1["base_role_mass"].items()}}, gm >= 0.70 * gb)
            out[m][s] = c
    return out


def fmt(x):
    if isinstance(x, dict):
        return "{" + ", ".join("%s %s" % (k, fmt(v)) for k, v in x.items()) + "}"
    if isinstance(x, float):
        return "%.4f" % x
    return str(x)


def main():
    L, summ = [], {}
    L.append("R41 STAGE 0 summary (dev seeds 13/17/19, n = 1000).  Clauses exactly as registered; token key = registered rule.")
    L.append("Identity asserts:")
    for g in ("g1", "g2"):
        for s in SEEDS:
            r = J[(g, s)]
            L.append("  %s s%d: units %d records %d records_match_posterior %s%s%s%s" % (
                g, s, r["identity"]["units"], r["identity"]["records"], r["identity"]["records_match_posterior"],
                (" | g2 s13 expected 14540/48030 OK=%s" % r["identity"]["g2_s13_identity_ok"]) if "g2_s13_identity_ok" in r["identity"] else "",
                (" | E1 full vs r32 json %s OK=%s" % (fmt(r["E1_identity_vs_r32"]), r["E1_identity_ok"])) if "E1_identity_ok" in r else "",
                " | m=1 filtered masses == base masses (asserted in job)"))
    summ["identity"] = {"%s_s%d" % (g, s): J[(g, s)]["identity"] for g in ("g1", "g2") for s in SEEDS}
    for key in ("token_key", "tag_key", "tag_key_wordnb"):
        title = {"token_key": "REGISTERED RULE (token-string key)", "tag_key": "(e) TAG-STRING KEY CEILING, report only (neighbours = tags, markers kept)",
                 "tag_key_wordnb": "(e) variant: TAG-STRING KEY with word neighbours, report only"}[key]
        L.append("")
        L.append("=" * 100)
        L.append(title)
        C = clauses(key)
        summ[key] = {}
        names = ["S0-1", "S0-2", "S0-3"] + (["S0-4"] if key == "token_key" else []) + ["S0-5"]
        for m in MS:
            L.append("-- m = %d%s" % (m, "  (registered arm)" if m in (2, 3) else "  (identity control)" if m == 1 else "  (extra, not registered)"))
            summ[key][str(m)] = {}
            for s in SEEDS:
                for nm in names:
                    val, ok = C[m][s][nm]
                    L.append("   s%d %s %-4s %s" % (s, nm, "PASS" if ok else "FAIL", fmt(val)))
                    summ[key][str(m)].setdefault(nm, {})[str(s)] = {"value": val, "pass": ok}
            allpass = {nm: all(C[m][s][nm][1] for s in SEEDS) for nm in names}
            summ[key][str(m)]["clause_pass_all_seeds"] = allpass
            summ[key][str(m)]["STAGE0_PASS"] = all(allpass.values())
            L.append("   => every-seed pass per clause: %s ; Stage 0 verdict m=%d: %s" % (
                ", ".join("%s %s" % (k, "PASS" if v else "FAIL") for k, v in allpass.items()), m, "PASS" if all(allpass.values()) else "FAIL"))
    L.append("")
    L.append("=" * 100)
    L.append("OTHER REPORTED MEASURES (token key)")
    summ["other"] = {}
    for s in SEEDS:
        for g in ("g2", "g1"):
            r = J[(g, s)]["token_key"]
            L.append("%s s%d: AUC(G>PC) %s | AUC(G>DP) %s | (gold-committed variant) AUC(Gc>PC) %s AUC(Gc>DP) %s | n_G_occ %d n_PC_committed %d n_DP_committed %d" % (
                g, s, fmt(r["AUC_G_PC"]), fmt(r["AUC_G_DP"]), fmt(r["AUC_Gc_PC"]), fmt(r["AUC_Gc_DP"]), r["n_G_occ"], r["n_PC_comm"], r["n_DP_comm"]))
            L.append("   base composite mass by class %s (total %.2f)" % (fmt(r["base_mass"]), r["base_total"]))
            if g == "g1":
                L.append("   base gold role mass %s" % fmt(r["base_role_mass"]))
            for m in MS:
                p = r["per_m"][str(m)]
                L.append("   m=%d filtered mass %s total %.2f | GI share %s | admitted types %d provisional %d (table %d)" % (
                    m, fmt(p["mass"]), p["total"], fmt(p["GI_admitted_share"]), p["admitted_types"], p["provisional_table_size"], p["table_size"]))
            summ["other"]["%s_s%d" % (g, s)] = {"AUC_G_PC": r["AUC_G_PC"], "AUC_G_DP": r["AUC_G_DP"], "AUC_Gc_PC": r["AUC_Gc_PC"], "AUC_Gc_DP": r["AUC_Gc_DP"]}
    L.append("")
    L.append("TAG-KEY CEILING (e): AUC(G>PC)/AUC(G>DP) per grammar/seed, and per-m clause values are in the TAG-KEY blocks above.")
    for s in SEEDS:
        for g in ("g2", "g1"):
            r = J[(g, s)]["tag_key"]
            L.append("%s s%d tag-key: AUC(G>PC) %s AUC(G>DP) %s" % (g, s, fmt(r["AUC_G_PC"]), fmt(r["AUC_G_DP"])))
    L.append("")
    L.append("E1-C (g2, token key; syn share among draws hitting a composite unit; coverage = sentences with a composite unit):")
    for s in SEEDS:
        b = J[("g2", s)]["E1C_base"]
        L.append("  s%d base: k8 %s k32 %s coverage %.3f composite units %d" % (s, fmt(b["8"]["syn_share_hits"]), fmt(b["32"]["syn_share_hits"]), b["sentences_with_composite_unit"], b["composite_units"]))
        for m in MS:
            e = J[("g2", s)]["E1C"][str(m)]
            L.append("  s%d m=%d: k8 %s (hits %d) k32 %s (hits %d) coverage %.3f composite units %d" % (
                s, m, fmt(e["8"]["syn_share_hits"]), e["8"]["hits"], fmt(e["32"]["syn_share_hits"]), e["32"]["hits"], e["sentences_with_composite_unit"], e["composite_units"]))
    L.append("")
    L.append("(f) 20 most massive admitted NON-GOLD types (g2, token key; type [class] filtered mass / occurrences), m = 2 and 3 shown per seed; all m in the JSONs:")
    for s in SEEDS:
        for m in (2, 3):
            top = J[("g2", s)]["token_key"]["per_m"][str(m)]["top_nongold_admitted"]
            L.append("  g2 s%d m=%d: " % (s, m) + "; ".join("[%s] (%s) %.1f/%d" % (t["type"], t["class"], t["mass"], t["occ"]) for t in top))
    stage = {str(m): summ["token_key"][str(m)]["STAGE0_PASS"] for m in MS}
    summ["stage0_verdict_by_m"] = stage
    L.append("")
    L.append("STAGE 0 VERDICT (registered rule: every clause on every dev seed; m=1 is the identity control, never a candidate): " +
             ", ".join("m=%s %s" % (m, "PASS" if v else "FAIL") for m, v in stage.items()))
    passed = [m for m in ("2", "3", "4", "5", "6") if stage[m]]
    L.append("Registered arms passing: %s ; %s" % ([m for m in ("2", "3") if stage[m]] or "none",
             "-> Stage 1 only for passing m" if any(stage[m] for m in ("2", "3")) else "-> neither registered arm passes: R41 stops (no learner run)"))
    with open(os.path.join(D, "summary.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    with open(os.path.join(D, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summ, fh, indent=1)
    print("\n".join(L[:3]), "written", flush=True)


if __name__ == "__main__":
    main()

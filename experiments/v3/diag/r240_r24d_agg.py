"""R24 Stage D aggregator -> results/story_gen/r240/r24/stageD.txt + stageD.json; applies GATE D exactly as registered (seed means, dev seeds 13/17/19, g2 n=1000)."""
import json
import os

R = "experiments/v3/results/story_gen/r240/r24"
DEV = (13, 17, 19)
CELLS = [("g2", 1000), ("g1", 1000), ("g2", 125)]
CL = {"D1": "NP+with", "D1b": "withPP", "D1b_subj": "withPP_subj", "D1b_obj": "withPP_obj", "D2": "RC", "D4": "VP", "NP": "NP", "NP+RC": "NP+RC"}


def ld(arm, gr, n, s):
    p = "%s/D/%s_%s_s%d_n%d.json" % (R, arm, gr, s, n)
    return json.load(open(p)) if os.path.exists(p) else None


def share(x, c, key="online"):
    v = x[key]["cnt"].get(c)
    return v[1] / v[0] if v and v[0] else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


D, L, out, miss = {}, [], {}, []
for arm in "JBN":
    for gr, n in CELLS:
        for s in DEV:
            x = ld(arm, gr, n, s)
            if x is None:
                miss.append((arm, gr, n, s))
            D[(arm, gr, n, s)] = x
L.append("R24 Stage D (dev seeds 13/17/19; online committed analyses of all training sentences). missing cells: %s" % (miss or "none"))
S = {}     # S[(arm, measure)] = per-seed list, g2 n=1000
for arm in "JBN":
    for m, c in CL.items():
        S[(arm, m)] = [share(D[(arm, "g2", 1000, s)], c) if D[(arm, "g2", 1000, s)] else None for s in DEV]
    S[(arm, "g1recall")] = [D[(arm, "g1", 1000, s)]["Rc"]["gold_recall"] if D[(arm, "g1", 1000, s)] else None for s in DEV]
fmt = lambda xs: " / ".join("%.3f" % x if x is not None else "NA" for x in xs)
L += ["", "g2 n=1000 realised shares of gold spans (per seed 13/17/19 | mean):"]
for m in list(CL) + ["g1recall"]:
    L.append("  %-9s " % m + " ; ".join("%s %s | %.3f" % (a, fmt(S[(a, m)]), mean(S[(a, m)])) for a in "JBN"))
G = {}
for m in ("D1", "D1b", "D2"):
    J, B, N = mean(S[("J", m)]), mean(S[("B", m)]), mean(S[("N", m)])
    thr = max(.50, B + min(.15, (1 - B) / 2))
    G[m] = {"J": J, "B": B, "N": N, "threshold": thr, "J>=thr": J >= thr, "J>B all seeds": all(a is not None and b is not None and a > b for a, b in zip(S[("J", m)], S[("B", m)])),
            "J-N>=.10": J - N >= .10}
    G[m]["pass"] = all(G[m][k] for k in ("J>=thr", "J>B all seeds", "J-N>=.10"))
G["D1b_pos"] = {"subj J/B": (mean(S[("J", "D1b_subj")]), mean(S[("B", "D1b_subj")])), "obj J/B": (mean(S[("J", "D1b_obj")]), mean(S[("B", "D1b_obj")]))}
G["D1b_pos"]["pass"] = G["D1b_pos"]["subj J/B"][0] > G["D1b_pos"]["subj J/B"][1] and G["D1b_pos"]["obj J/B"][0] > G["D1b_pos"]["obj J/B"][1]
G["D4"] = {"J": mean(S[("J", "D4")]), "B": mean(S[("B", "D4")])}
G["D4"]["pass"] = G["D4"]["J"] >= G["D4"]["B"] - .03
G["g1recall"] = {"J": S[("J", "g1recall")], "B": S[("B", "g1recall")]}
G["g1recall"]["pass"] = all(a is not None and b is not None and a >= b - .03 for a, b in zip(S[("J", "g1recall")], S[("B", "g1recall")]))
L += ["", "GATE D:"]
for m in ("D1", "D1b", "D2"):
    g = G[m]
    L.append("  %-4s J %.3f  B %.3f  N %.3f | J >= max(.50, B+min(.15,(1-B)/2)) = %.3f: %s | J > B on every seed: %s | J-N = %+.3f >= .10: %s -> %s" % (
        m, g["J"], g["B"], g["N"], g["threshold"], g["J>=thr"], g["J>B all seeds"], g["J"] - g["N"], g["J-N>=.10"], "PASS" if g["pass"] else "FAIL"))
p = G["D1b_pos"]
L.append("  D1b by position: subject J %.3f vs B %.3f; object J %.3f vs B %.3f -> %s" % (p["subj J/B"][0], p["subj J/B"][1], p["obj J/B"][0], p["obj J/B"][1], "PASS" if p["pass"] else "FAIL"))
L.append("  D4   J %.3f vs B %.3f (J >= B - .03) -> %s" % (G["D4"]["J"], G["D4"]["B"], "PASS" if G["D4"]["pass"] else "FAIL"))
L.append("  g1 recall (n=1000) J %s vs B %s (J >= B - .03 on every seed) -> %s" % (fmt(G["g1recall"]["J"]), fmt(G["g1recall"]["B"]), "PASS" if G["g1recall"]["pass"] else "FAIL"))
allpass = (not miss) and all(G[k]["pass"] for k in ("D1", "D1b", "D2", "D1b_pos", "D4", "g1recall"))
G["GATE_D"] = "PASS" if allpass else "FAIL"
L.append("GATE D: %s" % G["GATE_D"])
# report-only
L += ["", "Report only (means over dev seeds):"]
for gr, n in CELLS:
    for a in "JBN":
        xs = [D[(a, gr, n, s)] for s in DEV if D[(a, gr, n, s)]]
        if not xs:
            continue
        L.append("  %s n=%d %s: recall %.3f precision %.3f top split %.3f prefix share %.3f records %.0f junctions %.0f learn_s %.0f | re-parse train recall %.3f top %.3f%s" % (
            gr, n, a, mean([x["Rc"]["gold_recall"] for x in xs]), mean([x["Rc"]["precision"] for x in xs]), mean([x["Rc"]["top_split"] for x in xs]),
            mean([x["prefix_share"] for x in xs]), mean([x["records"] for x in xs]), mean([x["junction_records"] for x in xs]), mean([x["learn_s"] for x in xs]),
            mean([x["reparse_train"]["Rc"]["gold_recall"] for x in xs]), mean([x["reparse_train"]["Rc"]["top_split"] for x in xs]),
            (" | held recall %.3f top %.3f" % (mean([x["reparse_held"]["Rc"]["gold_recall"] for x in xs]), mean([x["reparse_held"]["Rc"]["top_split"] for x in xs]))) if all("reparse_held" in x for x in xs) else ""))
for gr, n in (("g2", 125), ("g2", 1000)):
    for a in "JBN":
        xs = [D[(a, gr, n, s)] for s in DEV if D[(a, gr, n, s)]]
        if not xs:
            continue
        L.append("  %s n=%d %s realised shares: %s" % (gr, n, a, ", ".join("%s %.3f" % (m, mean([share(x, c) for x in xs])) for m, c in CL.items())))
        L.append("      attachment (realised with-PP / RC whose committed parent is NP+mod or N-bar+mod): withPP %.3f (n=%.0f) RC %.3f (n=%.0f)" % tuple(
            v for k in ("withPP", "RC") for v in (mean([x["online"]["attach"][k][1] / max(x["online"]["attach"][k][0], 1) for x in xs]), mean([x["online"]["attach"][k][0] for x in xs]))))
        L.append("      quiet re-parse (300 train): D1 %.3f D1b %.3f D2 %.3f D4 %.3f | (300 held-out): D1 %.3f D1b %.3f D2 %.3f D4 %.3f" % tuple(
            [mean([share(x, c, "reparse_train") if False else (x["reparse_train"]["types"]["cnt"].get(c, [0, 0])[1] / max(x["reparse_train"]["types"]["cnt"].get(c, [0, 1])[0], 1)) for x in xs]) for c in ("NP+with", "withPP", "RC", "VP")] +
            [mean([(x["reparse_held"]["types"]["cnt"].get(c, [0, 0])[1] / max(x["reparse_held"]["types"]["cnt"].get(c, [0, 1])[0], 1)) for x in xs]) for c in ("NP+with", "withPP", "RC", "VP")]))
L += ["", "Mechanism read-out (final memory, g2 n=1000, 300 training sentences, quiet; window = surface-only description, cc/pv blank): mean junction share of the deepest concept (count >= 3) where the gold span sorts"]
for a in "JN":
    xs = [D[(a, "g2", 1000, s)] for s in DEV if D[(a, "g2", 1000, s)] and "junction_share" in D[(a, "g2", 1000, s)]]
    if xs:
        L.append("  %s: " % a + ", ".join("%s %.3f (n %.0f)" % (k, mean([x["junction_share"][k]["mean_share"] for x in xs]), mean([x["junction_share"][k]["n"] for x in xs])) for k in ("withPP", "RC", "NPwith", "VPmain")))
L.append("  not done: context-gain read-out of gold spans vs competitors; the R8 'with'/'that' main-verb-slot share (partial mechanism read-outs, as allowed)")
# identity check
ib = D[("B", "g2", 1000, 13)]
if ib:
    rb = json.load(open("experiments/v3/results/story_gen/r240/rep8/base_g2_s13_n1000.json"))
    G["identity"] = {"B": {"recall": ib["Rc"]["gold_recall"], "top_split": ib["Rc"]["top_split"], "records": ib["records"]},
                     "rep8": {"recall": rb["Rc"]["gold_recall"], "top_split": rb["Rc"]["top_split"], "records": rb["records"]},
                     "equal": abs(ib["Rc"]["gold_recall"] - rb["Rc"]["gold_recall"]) < 1e-12 and abs(ib["Rc"]["top_split"] - rb["Rc"]["top_split"]) < 1e-12 and ib["records"] == rb["records"]}
    L += ["", "IDENTITY (B, g2 s13 n=1000 vs rep8 base cell): %s" % json.dumps(G["identity"])]
json.dump(G, open(R + "/stageD.json", "w"), indent=1)
open(R + "/stageD.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))

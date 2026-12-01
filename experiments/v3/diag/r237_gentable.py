"""Round 237 (copy of r235_gentable.py with arms 3-6 labelled; same scoring). Round 235: TRELLIS generators vs smoothed trigram vs LSTM, per grammar, over seeds, scored by the same exact judge.
usage: r235_gentable.py [--seeds 13,17,19,23,29,31] [--grammars g1,g2] [--ref arm0] [--trellis-dir g1=<root>,g2=<root>] [--variants mb0,nochunk] [--n 1000] [--base <dir of genbase_*.json>]
Reads TRELLIS dumps  <root>/<variant>_s<seed>_n1000/story_s<seed>_n1000_arm<k>.jsonl  (root: story_gen/r233/dialgen for g1, dialgen_g2 for g2;
arm0 = tree generator (leaf emission), arm1 = tree generator (compose), arm2 = word generator (new-only)), and the baselines
experiments/v3/results/story_gen/r235/genbase_<g>_s<seed>.json (r235_genbase.py).  Counts are per 1,600 generation attempts (slots):
  gram_new = new sentences that are grammatical (sem or syn), sem_new = new and meaningful, nh_new = new draws with a head pair never in
  training, NCh = distinct meaningful sentences with an unseen head pair.  Shares: new / all draws; sem, nh among new draws.
Cells are mean over seeds +- the 95% t interval (t(n-1) * sd / sqrt(n); t(5) = 2.571 for six seeds); the 'diff vs ref' table gives the paired
mean difference (row minus the reference row, by seed) with its 95% t interval."""
import glob
import json
import math
import os
import re
import sys
from statistics import mean, stdev

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r233_analyse as A1  # noqa: E402  (grammar 1 unless R233_GRAMMAR=g2 was exported; that case is refused below)
import r234_grammar2 as G2  # noqa: E402
import r235_score as S  # noqa: E402

assert not A1.G2, "run r237_gentable.py without R233_GRAMMAR set"
T = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365}
opt = {}
a = sys.argv[1:]
for k, v in zip(a[::2], a[1::2]):
    opt[k.lstrip("-")] = v
SEEDS = [int(x) for x in opt.get("seeds", "13,17,19,23,29,31").split(",")]
GRS = opt.get("grammars", "g1,g2").split(",")
REF = opt.get("ref", "arm0")
VARIANTS = opt.get("variants", "mb0,nochunk").split(",")
R233 = "experiments/v3/results/story_gen/r233"
R237 = "experiments/v3/results/story_gen/r237/dev"
ROOT = {"g1": opt.get("dump", R237), "g2": f"{R233}/dialgen_g2"}
for kv in opt.get("trellis-dir", "").split(","):
    if "=" in kv:
        ROOT[kv.split("=")[0]] = kv.split("=")[1]
BASE = opt.get("base", "experiments/v3/results/story_gen/r235")
N = int(opt.get("n", 1000))
ARMNAME = {0: "TRELLIS tree (leaf)", 1: "TRELLIS tree (compose)", 2: "TRELLIS word gen", 3: "slot (lift)", 4: "slot (leaf)", 5: "slot (root)", 6: "t_swap (context concept)"}


def tools(g):
    if g == "g1":
        C = A1.G.load_corpus
        return A1.G.judge, A1.heads, A1.grams, C
    return G2.judge, G2.heads, A1.grams, G2.load_corpus


def train_info(g, seed):
    judge, heads, grams, C = tools(g)
    tr = [list(s) for s, _ in C(seed, N)["train"]]
    seen = {tuple(s) for s in tr}
    tri = set().union(*(grams(s, 3) for s in tr))
    hp = set().union(*(heads(s) or set() for s in tr))
    return seen, tri, hp


def trellis_rows(g, variant, seed):
    d = os.path.join(ROOT[g], f"{variant}_s{seed}_n{N}")
    seen, tri, hp = train_info(g, seed)
    judge, heads, grams, _ = tools(g)
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "story_s*_arm*.jsonl"))):
        k = int(re.search(r"arm(\d+)", f).group(1))
        L = [json.loads(x) for x in open(f, encoding="utf-8")]
        gens = [x["gen"].split() for x in L[1:] if x.get("gen")]
        out[k] = S.score(gens, 1600, 1600, 0, seen, tri, hp, judge, heads, grams)
    return out


def collect(g):
    """label -> {seed: score dict}"""
    R = {}
    for variant in VARIANTS:
        for seed in SEEDS:
            rows = trellis_rows(g, variant, seed) if os.path.isdir(os.path.join(ROOT[g], f"{variant}_s{seed}_n{N}")) else {}
            for k, r in rows.items():
                lab = ARMNAME.get(k, f"arm{k}") + ("" if variant == "mb0" else f" [{variant}]")
                R.setdefault((lab, f"arm{k}" if variant == "mb0" else f"arm{k}-{variant}"), {})[seed] = r
    for seed in SEEDS:
        f = os.path.join(BASE, f"genbase_{g}_s{seed}.json")
        if not os.path.exists(f):
            continue
        J = json.load(open(f, encoding="utf-8"))
        for m, mn in (("trigram", "trigram (KN)"), ("lstm", "LSTM")):
            for c in ("unconstrained", "constrained"):
                R.setdefault((f"{mn}, {c}", f"{m}-{c[:5]}"), {})[seed] = J[m][c]
    return R


METRICS = [("gram_new /1600", "cnt_gram_new"), ("sem_new /1600", "cnt_sem_new"), ("nh_new /1600", "cnt_nh_new"), ("NCh /1600", "cnt_NCh"),
           ("new share", "new_share"), ("sem | new", "sem"), ("nh | new", "nh")]


def ci(xs):
    n = len(xs)
    if n < 2:
        return float("nan")
    return T.get(n, 1.96) * stdev(xs) / math.sqrt(n)


def cell(xs, d):
    return f"{mean(xs):.{d}f} +-{ci(xs):.{d}f}" if len(xs) > 1 else (f"{mean(xs):.{d}f}" if xs else "-")


for g in GRS:
    R = collect(g)
    if not R:
        print(f"\n## {g}: no data")
        continue
    keys = list(R)
    refk = next((k for k in keys if k[1] == REF), None)
    print(f"\n## grammar {g}: mean over seeds +- 95% t interval (seeds with data in brackets); counts per 1,600 attempts (slots)")
    print("| generator | seeds | " + " | ".join(m for m, _ in METRICS) + " |")
    print("|---|---|" + "---|" * len(METRICS))
    for k in keys:
        rows = R[k]
        cells = []
        for m, f in METRICS:
            xs = [rows[s][f] for s in SEEDS if s in rows and rows[s][f] is not None]
            cells.append(cell(xs, 1 if f.startswith("cnt") else 3))
        print(f"| {k[0]} | {len(rows)} | " + " | ".join(cells) + " |")
    if refk:
        print(f"\n### {g}: paired difference (row minus {refk[0]}) per 1,600 attempts, mean +- 95% t interval over common seeds")
        print("| generator | seeds | " + " | ".join(m for m, f in METRICS if f.startswith("cnt")) + " |")
        print("|---|---|" + "---|" * 4)
        for k in keys:
            if k == refk:
                continue
            common = [s for s in SEEDS if s in R[k] and s in R[refk]]
            cells = [cell([R[k][s][f] - R[refk][s][f] for s in common], 1) for m, f in METRICS if f.startswith("cnt")]
            print(f"| {k[0]} | {len(common)} | " + " | ".join(cells) + " |")

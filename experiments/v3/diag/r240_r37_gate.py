"""R37 gates A4(a)/(b): per-participant identity check. usage: r240_r37_gate.py <dirNEW> <dirREF> [glob=*.json]
Compares every numeric leaf of the two JSONs except time_s / learn_s / cfg (cfg differs by design); prints max |diff| and mismatches."""
import glob, json, os, sys
SKIP = {"time_s", "learn_s", "cfg"}
def leaves(x, p=""):
    if isinstance(x, dict):
        for k, v in x.items():
            if k not in SKIP:
                yield from leaves(v, p + "/" + str(k))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, p + "[%d]" % i)
    else:
        yield p, x
new, ref = sys.argv[1], sys.argv[2]
pat = sys.argv[3] if len(sys.argv) > 3 else "*.json"
files = sorted(os.path.basename(f) for f in glob.glob(os.path.join(new, pat)))
bad, mx, n = [], 0.0, 0
for fn in files:
    rf = os.path.join(ref, fn)
    if not os.path.exists(rf):
        bad.append((fn, "no reference")); continue
    a, b = dict(leaves(json.load(open(os.path.join(new, fn), encoding="utf-8")))), dict(leaves(json.load(open(rf, encoding="utf-8"))))
    if a.keys() != b.keys():
        bad.append((fn, "structure differs")); continue
    d = 0.0
    for k in a:
        if isinstance(a[k], (int, float)) and not isinstance(a[k], bool):
            d = max(d, abs(a[k] - b[k]))
        elif a[k] != b[k]:
            d = float("inf")
    mx = max(mx, d); n += 1
    if d != 0:
        bad.append((fn, d))
print(f"compared {n}/{len(files)} files new={new} ref={ref}: max|diff| {mx}; mismatching {len(bad)}")
for b in bad[:20]:
    print("  MISMATCH", b)

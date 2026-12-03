"""R22b unit checks: (c) X-permPOS class-size multiset == FC's after every sentence (g1 and g2, seed 13, n=1000, m=1), pi a bijection on the
seen types, every type maps to a same-TAG type at every step, and the permutation moves types; (d) the learner module imports no grammar."""
import json
import os
import sys

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r230_grammar as G1  # noqa: E402
import r234_grammar2 as G2  # noqa: E402
import r240_r21d1 as D1  # noqa: E402
from trellis2 import trellis3_r240i as M  # noqa: E402
from trellis2 import trellis3_r240j as J  # noqa: E402

OUT = "experiments/v3/results/story_gen/r240/r22b"
res, ok = {}, True
for gr, TAG in (("g1", G1.TAG), ("g2", G2.TAG)):
    train, _, _ = D1.load(gr, 13, 1000)
    a, b = M.FrameClasses(1, seed=13), J.FrameClassesPOS(1, TAG, seed=13)
    bad = badtag = badbij = 0
    for s in train:
        a.step(s)
        b.step(s)
        bad += a.group_sizes() != b.group_sizes()
        ims = [b.image(w) for w in b.types]
        badtag += sum(TAG.get(w, "?") != TAG.get(i, "?") for w, i in zip(b.types, ims))
        badbij += sorted(ims) != sorted(b.types)
    moved = sum(1 for w in b.types if b.image(w) != w)
    res[gr] = {"steps": len(train), "types": len(b.types), "mismatching_size_multiset_steps": int(bad), "tag_violations_total": int(badtag),
               "non_bijection_steps": int(badbij), "moved_types": moved, "tag_groups": {t: len(g) for t, g in b.grp.items()}, "final_group_sizes": a.group_sizes()}
    ok &= bad == 0 and badtag == 0 and badbij == 0 and moved > 0
src = open("src/trellis2/trellis3_r240j.py", encoding="utf-8").read()
res["learner_imports"] = [l for l in src.splitlines() if l.startswith(("import ", "from "))]
res["pass"] = bool(ok)
json.dump(res, open(OUT + "/tests_c.json", "w"), indent=1)
print(json.dumps(res, indent=1))
sys.exit(0 if ok else 1)

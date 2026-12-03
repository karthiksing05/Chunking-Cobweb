"""R22 pre-dev tests (b), (c), (d) (the registry's "Tests before dev"); (a) is run by logs/r240_r22_pretest.sh (driver arms, cmp of dumps).
(b) the online partition of FrameClasses equals r240_r21d1.word_classes(train, m, raw_frame) (dev seed 13, g2 n=1000, m=1 and 2; also g1, m=1);
(c) X-perm's class-size multiset equals FC's after every sentence (g2 seed 13 n=1000, m=1 and 2);
(d) import audit: the learner module imports no grammar / gold / judge, and its source mentions none of TAG, gold, judge, semtype, syncat, r230, r234.
Exit status 1 if any fails.  Writes results/story_gen/r240/r22/pretest/tests_bcd.json"""
import ast
import json
import os
import re
import sys

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r240_r21d1 as D1  # noqa: E402
from trellis2 import trellis3_r240i as M  # noqa: E402

OUT = "experiments/v3/results/story_gen/r240/r22/pretest"


def main():
    os.makedirs(OUT, exist_ok=True)
    res = {"b": {}, "c": {}, "d": {}}
    ok = True
    for gr, m in (("g2", 1), ("g2", 2), ("g1", 1)):
        train, _, _ = D1.load(gr, 13, 1000)
        fc = M.FrameClasses(m)
        for s in train:
            fc.step(s)
        ref = D1.word_classes(train, m, D1.raw_frame)
        got = fc.partition()
        canon = lambda c: sorted(sorted(w for w in c if c[w] == r) for r in set(c.values()))
        same = canon(ref) == canon(got)
        res["b"]["%s_m%d" % (gr, m)] = {"equal": same, "classes": len(set(got.values())), "types": len(got),
                                       "linked_classes": sum(1 for r in set(got.values()) if fc.size[r] > 1)}
        ok &= same
    for m in (1, 2):
        train, _, _ = D1.load("g2", 13, 1000)
        a, b = M.FrameClasses(m, seed=13), M.FrameClasses(m, perm=True, seed=13)
        bad = 0
        for i, s in enumerate(train):
            a.step(s)
            b.step(s)
            if a.group_sizes() != b.group_sizes():
                bad += 1
        # the permutation is a bijection on the seen types and not the identity
        moved = sum(1 for w in b.types if b.img[b.tix[w]] != w)
        res["c"]["m%d" % m] = {"steps": len(train), "mismatching_steps": bad, "types": len(b.types), "pi_moved_types": moved,
                               "final_group_sizes": a.group_sizes()}
        ok &= bad == 0 and sorted(b.img) == sorted(b.types)
    path = os.path.join("src", "trellis2", "trellis3_r240i.py")
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    imps = []
    for nd in ast.walk(tree):
        if isinstance(nd, ast.Import):
            imps += [a.name for a in nd.names]
        elif isinstance(nd, ast.ImportFrom):
            imps.append("%s%s" % ("." * nd.level, nd.module))
    code = re.sub(r'""".*?"""', "", src, flags=re.S)
    code = "\n".join(l.split("#")[0] for l in code.splitlines())
    hits = [w for w in ("TAG", "gold", "judge", "semtype", "syncat", "r230", "r234", "grammar") if re.search(w, code, re.I if w == "grammar" else 0)]
    allowed = {"__future__", "heapq", "random", "sys", "collections", ".trellis3_r233"}
    bad_imp = [i for i in imps if i not in allowed]
    res["d"] = {"imports": imps, "disallowed_imports": bad_imp, "forbidden_words_in_code": hits}
    ok &= not bad_imp and not hits
    res["pass"] = bool(ok)
    json.dump(res, open(OUT + "/tests_bcd.json", "w", encoding="utf-8"), indent=1)
    print(json.dumps(res, indent=1))
    sys.exit(0 if ok else 1)


main()

"""Round 235: validate the grammar-2 judge. usage: r235_judgetest.py [n=2000]
(1) every sampled sentence judges sem (and grammar 1's judge is untouched); (2) hand-made corruptions are rejected as expected;
(3) random mutations of samples: counts of the judge's verdicts."""
import os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r230_grammar as G1
import r234_grammar2 as G2

n = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
rng = random.Random(7)
bad, nh = 0, 0
for _ in range(n):
    s, _g = G2.sample_sentence(rng)
    j, why = G2.judge(s)
    if j != "sem" or G2.heads(s) is None:
        bad += 1
        print("BAD", " ".join(s), j, why)
    nh += len(G2.heads(s) or ())
print(f"g2 samples judged sem: {n - bad}/{n}; mean head pairs/sentence {nh / n:.2f}")
r1 = random.Random(7)
b1 = sum(G1.judge(G1.sample_sentence(r1))[0] != "sem" for _ in range(n))
print(f"g1 samples not sem (should be 0): {b1}/{n}")
cases = [
    ("a boy sleeps", "sem"), ("a boy with a ball sleeps", "sem"), ("a boy eats a pie with a ball", "sem"),
    ("the dog that chases a cat sleeps", "sem"), ("the boys that chase a cat run", "sem"), ("the dogs that chase a cat run", "sem"),
    ("a girl eats the apple at the house", "sem"), ("a girl eats the apple at the school", "sem"),
    ("a man walks to the park at the school", "sem"), ("the boys run at the park", "sem"),
    ("a boy sleeps at the park", "sem"),
    ("a boys sleeps", "non"), ("the boy sleep", "non"), ("the boys sleeps", "non"), ("the boy that chase a dog sleeps", "non"),
    ("the boy eats", "non"), ("the boy sleeps the apple", "non"), ("the boy goes the park", "non"), ("the boy goes to", "non"),
    ("the boy sleeps to the park", "non"),
    ("the apple sleeps", "syn"), ("the boy eats the boy", "syn"), ("the boy cooks the dog", "syn"), ("the boy that spoils chases a dog", "syn"),
    ("the farmer that eats the dog sleeps", "syn"), ("a hungry apple spoils", "syn"), ("a boy with a house sleeps", "syn"),
    ("the boy visits the park at the apple", "syn"), ("a boy sleeps at a dog", "syn"),
    ("sleeps the boy", "non"), ("the sleeps boy", "non"), ("boy the sleeps", "non"), ("that the boy sleeps", "non"),
    ("a boy with a ball that runs sleeps", "non"), ("a boy sleeps with a ball at at", "non"), ("a boy sleeps at the park with a ball", "non"),
    ("a boy that sleeps that runs sleeps", "non"), ("", "non"), ("a boy sleeps . the", "non"),
]
err = 0
for sent, want in cases:
    j, why = G2.judge(sent.split())
    flag = "" if j == want else "  <-- MISMATCH"
    err += bool(flag)
    print(f"{j:3s} ({why}) want {want}: {sent!r}{flag}")
print("case mismatches:", err)
from collections import Counter
c = Counter()
for _ in range(n):
    s, _g = G2.sample_sentence(rng)
    s = list(s)
    k = rng.randrange(4)
    if k == 0 and len(s) > 1:
        i = rng.randrange(len(s) - 1); s[i], s[i + 1] = s[i + 1], s[i]
    elif k == 1:
        s.pop(rng.randrange(len(s)))
    elif k == 2:
        s[rng.randrange(len(s))] = rng.choice(sorted(G2.G.LEX))
    else:
        rng.shuffle(s)
    c[(("swap", "drop", "subst", "shuffle")[k], G2.judge(s)[0])] += 1
print(sorted(c.items()))

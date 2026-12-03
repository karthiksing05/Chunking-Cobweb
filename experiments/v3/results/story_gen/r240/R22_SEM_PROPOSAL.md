# R22 proposal: semantic consistency from frame word classes (Opus design, 2026-12-02)

Design only. Nothing has been run, edited or committed. The fixed copy is the registry section "R22 registration".

## 0. Why the word generator writes semantically inconsistent sentences

The word generator (wg20, `t3_story.py` causal branch) draws each word w from `L._gap_fills(q)`, with q = the frozen left window l1..l5. w's mass sums, over w's committed occurrences, the product of P(l_k = q_k | occurrence's context leaf), each factor backed off along the leaf's path.

The filler is a PASSIVE attribute of the context tree (`add_passive`). So context concepts group occurrences by where they stand, never by what stood there. Leaves are small, so ancestors carry most of each factor, and those ancestors pool the contexts of every noun after "Det (Adj)".

That is why wg20 writes "the girl chases a ripe carrot" and "the tall mans carry the big cat". Both errors sit inside the window; "ripe" is even adjacent to its noun.

Abstracting the query does not help: R223 read query slots at word-tree class level and lowered R-sem (.60 to .42-.60). The class belongs on the stored side.

## 1. The change: a frame-class facet in a word occurrence's context description

**What exists.** Every context instance already carries a `cc` facet: the element's own content, donated into its context (`donate_ctx`, on by default). For chunks it is the content concept. For words, `word_cc` decides: off (current recipe, no identity), True (the token, the old recipe) or "cat" (graded window category).

**New mode, `word_cc="frame"`.** A word occurrence's cc is its type's frame class `f:<root>`. A type with no attested substitute keeps exactly the current recipe's value. The class now enters category utility, so a concept can be "contexts where food-class words stand", and the back-off for "carrot" stays among food contexts until high in the tree.

**Unchanged.** Query, read, pair gate, window, cfg and generator. No generator metadata; the representation is what changes.

**Online classes** (one pass, raw tokens; D1's statistic). For each training sentence s, before `learn(s)`:
1. For each position i, key = (s[:i], s[i+1:]); index: key → set of filler types.
2. If w = s[i] is already in the set, skip it. Otherwise, for each u in the set, link[w,u] += 1 (one per distinct shared frame). At link ≥ m, the classes of w and u are joined (union-find by size). Then w is added.
3. s's occurrences are described with the classes current at that moment; nothing looks ahead.

Link counts are order-free, so the partition after n sentences equals D1's `word_classes(train, m, raw_frame)` (a unit test).

**Stale ids.** A join leaves old records holding the absorbed root. After each `learn(s)`, the r = 8 oldest stale records are re-described via the existing `Trellis3._move(e, "ctx", new)`. This is bounded per-experience revision, not a batch pass; r follows R19/R21 and is not tuned.

**Why it should work.** Training sentences satisfy every selectional restriction. Two words that fill one identical whole-sentence frame are therefore interchangeable under that frame's verbs, adjectives and prepositions. D1 (dev, g2 n=1000, m=1) found TAG-pure classes that split as the judge does: animate, objects, food, and intransitive verbs by number. Function words stay singletons.

**Prior art.** Harris (1951); Clark & Eyraud (2007), who assume substitutability, which g1/g2 lack semantically ("carry" takes food and objects); Mintz (2003); Redington, Chater & Finch (1998); Pereira, Tishby & Lee (1993) and Rooth et al. (1999) for selectional classes; closest CogSci precedent Elman (1990), whose SRN clustered human/animal/food nouns from a similar toy grammar. New is only the incremental realisation inside a Cobweb context tree, where the class shapes grouping and back-off, judged by a generator's semantic consistency against the same learner without it.

## 2. Arms

All arms share seed, 1,600 attempts, "new" and length rules, and judge. One job per (grammar, seed, n) runs all arms, so they share a node.

| arm | learner | generator | role |
|---|---|---|---|
| FC | cfg_w5 + word_cc="frame", m from dev, r=8 | wg20 arm, unchanged | new |
| BASE | cfg_w5 | wg20 arm | baseline (re-run) |
| X-perm | as FC; a word's facet = class of π(w) | wg20 arm | removal control |
| X-id | cfg_w5 + word_cc=True | wg20 arm | report: identity, not class |
| X-cat | cfg_w5 + word_cc="cat" | wg20 arm | report: graded vs attested classes; dropped, and said so, if the mode fails unmodified |
| R20-FC | FC learner | R20 content B=16 lc=0 | report |
| 5-gram | Kneser-Ney, same n sentences | left to right, same rules | report; τ ∈ {.5,.7,1} matched on dev to BASE's g2 n=1000 syn share |

π is an online uniform permutation of the types seen so far (inside-out Fisher-Yates, seeded). The partition, class sizes, typed-word count, re-key and attribute count match FC; only which words share a class is scrambled.

## 3. Seeds and dev choice

- **Dev.** Seeds 13/17/19 (D1's). Exactly 3 settings: m ∈ {1, 2, 3}.
- **Choice.** Among settings meeting the C2 and C3 guards in all four dev cells (3-seed means), take the largest mean of the g1 and g2 n=1000 sem-share gains over BASE. Ties within .005 go to the smaller m. If none qualifies, take the largest minimum guard margin, recorded.
- **Stop.** If no setting has a positive mean gain at BOTH g1 and g2 n=1000, stop; the test seeds stay unused.
- **Test.** Seeds 641/643/647/653/659/661. A search of story_gen md/txt/json, r240 directory names and logs/*.sh found them only as decimals. They avoid 433-461 (R20) and 601-631 (reserved by R21).

## 4. Criteria

Test seeds; paired t(5) 95% CI over 6 seeds; unit = distinct new sentences. syn share = (syn+sem)/distinct new. sem share = sem/(syn+sem), as in r20_summary.txt.

| | criterion | BASE ref (wg20, R20 seeds) |
|---|---|---|
| C1 | sem share FC − BASE > 0, CI excludes 0, at g2 n=1000 AND g1 n=1000 | .777 ±.013 / .740 ±.031 |
| C1s | Structure-standardised sem share (per TAG structure, BASE weights, structures present in both arms): mean diff > 0 at both n=1000 cells. Guards against a shift to structures with fewer restrictions. | — |
| C2 | syn share FC ≥ BASE − .03 in all four cells | g2 n=1000 .743 |
| C3 | distinct new ≥ 0.8 × BASE in every cell, AND the share of sem sentences at word edit distance ≥ 2 from training ≥ BASE's − .05 at both n=1000 cells. The edit-distance clause stops a near-copy from passing. | 1,426 / 1,336 |
| C4 | sem share FC − X-perm > 0, CI excludes 0, at g2 n=1000 AND g1 n=1000 | — |

PASS = C1, C1s, C2, C3, C4, then an Opus adversarial review. Given BASE's half-widths, gains under about +.03 will not be detected.

## 5. Report only (C5)

- g2 new-structure sem share (BASE ~10 per seed); the n=125 cells; sem / distinct new.
- Judge violation-reason histogram (prediction: object and adjective fall most).
- Grammar recovery: `r240_recover.py` metrics via a copy pointed at the r22 dumps.
- Category recovery: V-measure of final classes vs `semtype` and vs `syncat`, plus coverage.
- Mechanism: same-semtype filler share at the leaf's parent and grandparent, FC vs BASE (gold only scores).
- Stale share, frame-index bytes; arms X-id, X-cat, R20-FC, 5-gram.

## 6. Implementation (Sonnet; new files only)

- `src/trellis2/trellis3_r240i.py`: Trellis3R240i(Trellis3R233). It adds word_cc="frame", frame_m, frame_rekey and frame_perm; the index and union-find are updated before the parent's `learn`, and `_cc_ids` returns f:<root>.
- `diag/r240_r22.py` (a copy of r240_story_len.py with the class swapped), `logs/r240_r22_job.sh`, `diag/r240_r22_agg.py`, and a 5-gram sampler.

Tests:
- (a) m=∞ gives generation byte-identical to BASE;
- (b) the online partition equals D1's (dev seed 13, g2 n=1000, m=1/2);
- (c) X-perm's class-size multiset equals FC's at every step;
- (d) an import audit finds no TAG, gold or judge in the learner.

## 7. Cost

CPU only (overcap, explicit -p/-A, --exclude=sky1, 32G): 1 test job; 12 dev jobs (4 arms × 12 cells, ≈22 CPU-h); 24 test jobs (≈65 CPU-h); 2 aggregation jobs. Total ≈ 39 jobs, ≈ 90 CPU-h; wall ≈ 4 h dev + 6 h test (g2 n=1000 wg20 generation ≈ 40 min per arm).

## 8. Risks

1. **Over-merge at m=1.** Union-find chains through words with wide restrictions (carry, buy, big/small). In D1, g1 m=1 merged food, place and object (32 types), and g2 m=1 merged person with animal, so "the dog cooks" stays reachable. m = 2 or 3 is the dev answer, at the cost of coverage; chaining grows with n.
2. **Sparsity at n=125.** Coverage is .21 at m=1 and 0 at m=2. A classless word is described as in BASE, so FC ≈ BASE there. That is why C1 is registered at n=1000 only.
3. **Copying.** Class-pure back-off narrows generation; C3 and X-id keep this visible.
4. **Structure shift.** C1s guards against it.
5. **A weak facet.** One attribute among ~12 may not reshape the tree. The mechanism report detects this; a null is reported as a null, and there is no weight to tune.
6. **Staleness.** If merges outpace r=8, the facet blurs; the stale share is reported.
7. **Novelty.** A pass shows that attested frame substitution, put into an incremental concept learner's word description, makes its generation semantically consistent. The classes themselves are Harris, Clark and Elman, and the paper must say so.

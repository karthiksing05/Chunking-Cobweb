# R22 adversarial review (Opus, 2026-12-03)

Code: experiments/v3/diag/r240_r22_review.py. It ran on a compute node (bmo, srun overcap) and wrote r22/review.json. It reads only the R22 test dumps and stats files. No learner was built or run, and no existing file was edited.

Claim under review: "On g1, word classes learned online from shared whole-sentence frames make TRELLIS's generated sentences more semantically consistent: +.083 (±.022, 6 held-out seeds) over the same learner without them, +.069 over scrambled classes, with no loss in syntactic consistency or novelty. The hierarchical generator on the same learner reaches .826 semantically consistent sentences per distinct new sentence vs .696 for the baseline."

**Verdict: the claim stands with caveats.** The numbers reproduce from the raw dumps. Five parts of the wording need narrowing (listed at the end).

## 1. Judge
- I wrote an independent g1 judge from the grammar's specification. It disagreed with r230_grammar.judge on **0** sentences, across every distinct new sentence of every arm, seed and n.
- I hand-checked 20 random FC 'sem' sentences and 20 random BASE 'syn' sentences (g1, n=1000; listed in review.json, `hand_fc_sem` and `hand_base_syn`). All 40 labels are correct. All 20 'syn' sentences are verb-object violations, e.g. "the boy feeds the shop" and "a girl bakes a cat".
- **Narrow contrast.** On g1, every 'syn' sentence of every arm fails on the object restriction, and only on it. There are zero subject violations and zero adjective violations: the subject noun is adjacent to its verb and the adjective to its noun, so the local window never breaks those restrictions. The object rate after "to"/"in" verbs is .99-1.00 in both arms.
- The gain is therefore the selection of the object of the 12 transitive verbs. Object-OK rates, BASE -> FC:
  - feed .41 -> .57
  - help .37 -> .57
  - chase .48 -> .71
  - hug .49 -> .74
  - visit .35 -> .46
  - bake .56 -> .67
  - eat .72 -> .79
- So the gain is broad across those verbs, but it is one restriction type. "More semantically consistent" on g1 means "fewer verb-object selection violations".

## 2. Copying and near-copying (g1 n=1000; mean over seeds; values are share of distinct new / sem per distinct new / sem rate)
| category | BASE | FC | X-perm |
|---|---|---|---|
| one substitution of a training sentence, swapped pair in the same FC class | .519 / .478 / .92 | .595 / .548 / .92 | .534 / .501 / .94 |
| one substitution, other pair | .226 / .063 / .28 | .137 / .057 / .41 | .227 / .070 / .31 |
| one insertion or deletion | .014 / .014 | .012 / .012 | .014 / .014 |
| edit distance >= 2 | .241 / .140 / .58 | .256 / .165 / .64 | .225 / .134 / .60 |

- **Where the gain comes from.** FC gains +.085 sem per distinct new over BASE. Of that, +.070 comes from one-word, within-class substitutions of training sentences, and +.025 from sentences at edit distance >= 2.
- A counterfactual splits it about evenly: FC's within-category rates applied to BASE's category mix give .740 against BASE's .696. That makes about +.044 better within categories and about +.041 from a shift toward within-class swaps.
- **Swaps are not a separate category.** At m=1, every pair that shares a frame is in the same class, so the "linked but in another class" category is empty by construction. The classes license swaps that the training data attests elsewhere. No generated sentence is a training sentence (0 in every arm, hgen included).
- **N-gram overlap does not change.**
  - Novel trigrams per sentence: .875 for BASE vs .881 for FC.
  - Share of sentences whose every 4-gram occurs in training: .159 vs .150.
- **Caveat.** About 75% of both arms' new g1 sentences are one word away from a training sentence. "No loss in novelty" holds, but novelty is low in absolute terms.

## 3. Leakage
- **Learner.** trellis3_r240i, r233, r223 and r214 import nothing from the grammar or the judge.
- **Harness.** The harness exposes gold tags (`gold`, `patterns`, `by_tag`, and the nltk stub). In the generation path, `nltk.pos_tag` and `patterns` are used only after generation, for the "pattern" field (t3_story.py:543).
- **Novelty filter.** The generator's filter uses `seen`, which is the training set.
- **_r22_stats.** It reads gold after learning, and it runs identically for all arms. X-cat is byte-identical to BASE, so the call cannot change generation.
- No leak found.

## 4. Fairness
- **Same node.** Every cell ran all its arms sequentially in one job on one node: g1 on bmo and asimo, g2 on asimo and kipp. No requeue or split appears in the logs.
- **Same settings.** All arms used the same arm JSON, the same cfg_w5 and 1,600 attempts. FC differs from BASE only in R22_ARM.
- **Seeds.** Dev seeds were 13/17/19 and test seeds 641-661, so they do not overlap.
- **Timing.** r22_dev.txt was written at 21:47:03 and the first test job started at 21:47:58.
- **R20-FC learner.** The learner R20-FC uses has the same record count as the story FC learner (s643: 26,299 = 26,299).

## 5. X-cat equals BASE: a silent no-op, not a crossed wire
- **Cause.** cfg_w5 sets `type_names: false`, so `type_res` stays empty.
  - `_res_bag` then returns None (src/trellis2/trellis3.py:562-564).
  - `_cc_ids` with `word_cc="cat"` therefore returns [BLANK] (trellis3.py:777-781).
  - BASE writes the same value: with word_cc off, a token's cc is [BLANK] (trellis3.py:726-727).
- **Result.** The X-cat dumps are byte-identical (md5) to BASE in all 24 cells. Under the registration, X-cat should have been dropped and stated. Do not cite it.
- **FC is wired as intended.** Four checks:
  1. frame_stats compares each stored ctx with a freshly written cc facet and finds stale share 0 (one seed .03). With coverage at .85, the stored records must therefore carry the f:<class> values.
  2. Re-keying happened: 1,302-1,897 records per seed.
  3. FC's dumps never equal BASE's, except g2 s647 n=125, where no class formed (coverage 0).
  4. The FC and BASE sets of distinct new sentences overlap only 8-11% (Jaccard).
- **X-perm is a true permutation.** It has the same partition and the same class-size multiset as FC in all 24 cells. Only 10-24 of about 110 typed types keep FC's class.
- **What X-perm does not control.** It scrambles across parts of speech, so FC minus X-perm shows that class membership matters. It does not separate semantic content from part-of-speech content. A within-POS scrambled control is missing.
- **The mechanism statistic does not track the gain.** Same-semtype share at the parent on g1:
  - X-perm .736 vs FC .734;
  - X-id .778, the highest, with no sem gain.

  The "+.077 mechanism" must not be offered as the mechanism.

## 6. Statistics (g1 n=1000, FC - BASE; mean ± 95% t(5); per-seed signs; Wilcoxon p = .031, the minimum for n = 6)
| unit | FC - BASE | FC - X-perm |
|---|---|---|
| sem share (registered) | +.083 ±.022 (6/6) | +.069 ±.026 (6/6) |
| sem per distinct new | +.085 ±.020 (6/6) | +.061 ±.018 (6/6) |
| sem per attempt (duplicates counted) | +.086 ±.026 (6/6) | +.059 ±.025 (6/6) |
| sem count | +107 ±28 (6/6) | +116 ±19 (6/6) |
| syn share | +.007 ±.010 (5/6) | -.007 ±.019 |

- The g1 result is robust to the choice of unit.
- **X-perm also beats BASE.** X-perm - BASE is +.014 ±.010 in sem share and +.024 ±.013 in sem per distinct new, so a facet with any class identity helps a little.
- **Other cells:**
  - g1 n=125: +.017 ±.045 (3/6 seeds positive), no effect.
  - g2 n=1000: sem share +.006 ±.013, syn share -.023 ±.010 (6/6 negative), sem per distinct new -.014 ±.008 (6/6 negative). FC is slightly worse on g2.
- The registered test FAILED (C1 g2). The g1 cell is half of the registered primary criterion, not a separate confirmatory test.

## 7. R20-FC .826
- **Not paired.** It compares a new learner plus a new generator with the BASE learner plus the word generator. The R20 generator was not run on the BASE learner on these seeds. On R20's own seeds it gave about .752 per distinct new against the word generator's .714 (unpaired).
- **On the same learner, it adds no semantically consistent sentences.**
  - R20-FC minus FC word generator, sem count: +8 ±20 (n.s.).
  - Distinct new: -63 ±24.
  - So the move from .781 to .826 is a smaller denominator.
- **Against BASE:** sem +115 ±26 and distinct new -74 ±20.
- **In R20-FC's favour:**
  - its sem sentences are more novel (edit-distance >= 2 share .301 vs .202);
  - no generated sentence is a training sentence;
  - length is in range.

## 8. Other reviewer objections
- The registered test failed. Reporting g1 alone needs the g2 failure stated next to it.
- The classes are coarse:
  - seed 641 g1 includes classes of animal+person (32 types) and food+object (15);
  - V(sem) is .765.

  Call them "frame classes", not semantic categories.
- The 5-gram reaches .960 sem share with 315 distinct new. Present semantic consistency together with novelty.

## Wording allowed
"On grammar g1, with 1,000 training sentences, word classes learned online from shared whole-sentence frames raised the semantically consistent share of TRELLIS's new syntactically consistent sentences from .722 to .805 (+.083, 95% CI ±.022; positive on all 6 held-out seeds) and by +.069 ±.026 over the same classes with scrambled membership. The syntactically consistent share (+.007 ±.010) and the number of distinct new sentences did not fall. On g1 every semantic error the generator makes is a verb-object selection error, so the gain is fewer such errors (.268 to .190 per distinct new sentence); about half of it comes from more one-word, within-class substitutions of training sentences. The effect is absent with 125 training sentences and on the longer grammar g2 (+.006 ±.013, with the syntactically consistent share down .023), so the registered test failed. The hierarchical generator on the same learner reached .826 semantically consistent sentences per distinct new sentence (baseline learner with the word generator: .696), producing as many semantically consistent sentences as the word generator on that learner but 63 fewer distinct new ones."

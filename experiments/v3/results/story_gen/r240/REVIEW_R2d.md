# Adversarial review of r240 R2d (2026-12-01)

Claim under review (r240_concept_chunks.md, "R2d registration" / "R2d result"): a TRELLIS generator whose chunks are made of
concepts (frames from committed chunks named by their content leaves; every read backs off along the concept path, Dirichlet
beta = 1; slots filled by product of experts with the context read, Z rule, pair gate) does strong generation: n = 1000 syn
share .989, sem share .774 vs word generator .735 (+.039 +- .004); beta = 0 and flat back-off controls far worse.

Scope: read-only code review plus one new diagnostic. The diagnostic read the existing outputs (r2d_test_s*_n*.json,
wg/mb0_s*_n*/story_*_arm0.jsonl) and the training sets from r230_grammar.load_corpus, on a compute node (srun, overcap). It
wrote nothing into the repo. For each distinct new sentence it computed: the exact word-level Levenshtein distance to the
nearest training sentence (exact up to 2 via deletion neighbourhoods, else ">= 3"); the longest substring stored in training;
edge n-gram coverage; the verb frame; and the sem share standardised over strata of (distance, length, frame). The
distinct-new sets match the aggregator's definitions exactly: R2d uses the json "sentences"; the word generator uses the dump
deduplicated, filtered to 3-8 words and to unseen sentences.

## Verdict

Even setting T3 aside, R2d does not support "chunks made of concepts are used for strong generation". It supports a narrower
statement. At n = 1000, recombining stored chunk instances and filling the slots with a back-off read along each slot's
context path raises semantic precision by about 4 points over the word generator, at the same semantic yield:

- The gain is real. All 6 seeds are positive (+.032 to +.043), and it survives standardisation by distance to training,
  length and frame.
- R2d writes no more semantically consistent sentences than the word generator: 953 vs 954 at n = 1000, and 194 vs 260 at
  n = 125.
- At n = 125 there is no sem gain.
- The derivations mostly reproduce stored strings. 59-63% (n = 1000) and 76-86% (n = 125) of completed derivations are
  exact training sentences, which the "new" filter throws away.
- No control separates chunks from a word-level slot prior on stored frames.

## Critical

### C1. In practice the derivation copies stored strings; it does not compose concepts. This contradicts the goal's operational reading ("never by copying stored strings")
Evidence:
- Raw copy rate. Each try either fails (frame_fail, length, z_abandon) or returns a sentence. If that sentence is a training
  sentence, `gen` silently retries (r240_cgen4.py:236-245; the `seen` test is at l.239). So
  stored-sentence rejects = tries - frame_fail - length - z_abandon - ok, from the `stats` blocks of r2d_test_s*_n*.json.
  - full, n = 1000: 2346/3946, 2751/4351, 2554/4154, 2623/4223, 2251/3851, 2643/4243 completed derivations were training
    sentences. That is .59-.63, mean ~.61.
  - full, n = 125: .76-.86, mean ~.80.
  - beta = 0: ~.74 (n = 1000) and ~.93 (n = 125).

  Most of the time, the generator's own distribution is the training set.
- Instance-level parts. The rules are (left leaf name, right leaf name) of single committed instances (r240_cgen3.py:97-100,
  r240_cgen4.py:76-82, count 1 each). The logged mean back-off mass 1/(n_leaf+1) is .43-.49 (r2d_summary.txt), so the typical
  leaf holds about one item: a "name" is in effect an instance id. A back-off draw from an ancestor returns another stored
  instance's exact rule (Table.draw, l.41-50), and the ancestor's counts include the leaf's own item (Table.add, l.33-36).
  So "a chunk is its path of concepts" in practice means "a chunk is a stored instance, occasionally swapped for a stored
  neighbour".
- Realised generality is much smaller than the reported generality.
  - "~.45 of each draw's mass comes from above the leaf" is the expected mass 1/(n_leaf+1) (l.131, l.174, l.231). It is not
    the share of draws whose item differs from the leaf's stored item.
  - The realised word-level figure: 74% of slot words are the word stored at that slot's leaf ("words unseen at leaf .257").
- Closeness to training (new diagnostic, n = 1000, mean +- 95% t over 6 seeds):

  | metric | R2d full | word generator | paired diff |
  |---|---|---|---|
  | share at Levenshtein 1 from a training sentence | .785 +- .009 | .767 +- .018 | +.018 +- .025 |
  | share at distance >= 3 | .010 +- .004 | .026 +- .004 | -.016 +- .006 |
  | longest stored substring >= length - 1 | .511 +- .016 | .366 +- .016 | n/a |
  | mean longest-stored-substring fraction | .706 | .684 | +.023 +- .003 |

  At n = 125 the pattern is the same: d1 .721 vs .668, longest >= len-1 .495 vs .377. R2d's outputs are therefore a stored
  sentence plus about one changed word, and they keep longer stored substrings than the word generator.
- The derivation samples in r2d_summary.txt show it directly: consecutive leaf ids inside a constituent (C79714 a, C79717 boy,
  C79719 carries) are one stored sentence's parts. Splices of two stored sentences also appear (C66202/C66203 + C51850-52).

Caveat: the word generator is just as local (d1 .767), so the relative comparison is not unfair on this axis. The point is that
R2d does not realise the registered mechanism (abstract chunk = concept A + concept B), and on this corpus neither generator
does "strong" generation in the sense of sentences far from training.

Follow-up diagnostic (needs a rerun; the json keeps only 5 derivations per run, r240_cgen3.py:194):

1. In r240_cgen4.py, log for every output:
   - the full derivation;
   - for every rule / J draw, the level it was drawn from and whether the item is stored at the leaf itself;
   - whether the slot-leaf sequence equals the committed leaf sequence of a single stored sentence ("frame = one stored
     sentence");
   - for every K node, whether its yield equals the yield of the stored instance at that content leaf;
   - the number of slot words that differ from the frame's stored words.
2. Report the share of outputs whose every chunk yield was stored, and the share whose frame is one stored sentence.
3. Report the realised back-off share: draws whose item is not stored at the leaf.

## Major

### M1. T4 ("chunks needed") cannot attribute the sem gain to chunks
R2d differs from the word generator in three ways at once:
- frames (number of slots, slot leaves);
- the slot prior P_C(w)/P_root(w) together with the Z <= 1 abstention, which rejects 39-43% of tries at n = 1000 (z_abandon
  2629-3347 of 6736-7661);
- end handling: the end read only at the frame's last slot, where the word generator draws word and end jointly
  (t3_story.py:1087-1100 vs r240_cgen4.py:210).

The gain is concentrated where a single slot word is substituted into a stored frame. At n = 1000 the sem share among
Levenshtein-1 outputs is .805 vs .756 (+.049 +- .004). At distance 2 it is .648 vs .663 (-.016 +- .021). That is what a
word-level prior from the stored slot's context concept (the right semantic type for that slot) would produce, with no chunk
structure involved.

Follow-up controls, same seeds and loop:
- (a) Stored frame. Draw a committed whole-sentence record. Its words' context leaves are the slots: no rules, no K or J
  back-off. Fill with the same beta = 1 P_C x M / P_root, Z rule and gate.
- (b) Rules at beta = 0 with slots at beta = 1, and rules at beta = 1 with slots at beta = 0.
- (c) Word generator plus slot prior. The word generator's left-to-right draw with weights multiplied by P_C(w | the context
  leaf of the word it replaces) is not definable without frames, so use instead the word generator plus the same Z-style
  abstention at the root (R2b frame-off + gate + 50 tries).

If (a) matches R2d on sem share and distinct count, the chunks add nothing beyond a slot-concept prior on stored sentences.

### M2. The gain is a precision gain at equal yield; "strong generation" is not shown
- At n = 1000, R2d has 953 +- 37 sem sentences and the word generator 954 +- 22. Syn+sem is 1232 vs 1299. The higher sem share
  comes entirely from writing about 66 fewer syn-only and 37 fewer non sentences, not from more consistent sentences.
- At n = 125, sem is 194 vs 260 and the sem share diff is +.002 +- .055: no gain.
- NCh (sem sentences with an unseen head pair) is 10.8 vs 8.3 at n = 1000 (about 1% of sem sentences) and 27.2 vs 34.3 at
  n = 125.
- Only 18% of R2d's distinct sentences at n = 1000 also occur in the word generator's output, so R2d explores a different,
  copy-near region rather than a larger one.

Follow-up: none needed to state this. The claim text should say "higher semantic precision at equal semantic yield (n = 1000
only)".

### M3. The control results (T5, T6) do not test "concepts" or "hierarchy" as named
- T6, flat back-off. Flat is implemented as registered (lev, l.95-96: leaf, then the Laplace root). But with n_leaf ~ 1 it
  sends about half of every rule and J draw to a uniform-by-count root draw over all rules and chunks in memory. Frames
  collapse: n = 1000 frame_fail ~25k, length ~18k of ~68k tries, and the no-output rate is .73. T6 therefore tests "a similar
  stored rule vs a random stored rule from anywhere", which any locality would win. Among what flat does write, quality is
  the best of all conditions: syn .996, sem .824.
- T5, beta = 0. Beta = 0 is not "copy only": it recombines through shared leaves, giving 694 distinct sentences, .876 of them
  at d1. But it can never substitute a word, so 74% of its derivations are training sentences. T5 shows that smoothing adds
  variety, which any smoothing would.

Follow-up controls:
- (a) Flat back-off on slots only, with frames as in full.
- (b) One-level back-off (leaf -> parent -> Laplace root).
- (c) Hierarchy-shuffle control: the same back-off along a random tree with the same depth profile (permute leaves across the
  content and context trees, or build the paths from a random binary tree over the same leaves).
- (d) Flat with its concentration chosen on dev by the R2e rule.

"Hierarchy needed" is supported only if (c) and (d) lose.

## Minor

### m1. Learner identity not verified
The two learners are code-equivalent:
- same corpus, from r230_grammar.load_corpus(seed, n)["train"] = stream[:n] (r230_grammar.py:208), injected into t3_story by
  r230_story.py:35-44;
- follows = False;
- same cfg (cfg_w5.json; the wtree keys are absent);
- same class: Trellis3R233 with parse_min_bits = 0 (r240_wg_job.sh:11, r230_story.py:20-32);
- same reads: edge_exact honoured by the R233 -> R223 -> R214 -> R208 -> R207 -> R204 lineage; read_reach 5 = window 5;
- same pair gate: identical median-of-stored-pairs gate (t3_story.py:1056-1059, 1082-1085 vs r240_cgen3.py:116-125).

But the two ran on different nodes. R2d ran on asimo and eva; the word generator on bmo (s113) and asimo. Same-seed results
can differ across nodes (cross-node noise), and the word generator's log prints no record count, so identity is unchecked.
Every seed has the same sign, so this adds noise, not bias.

Follow-up: run the word generator arm in-process on the same L inside r240_cgen4.py, or log len(L.records) and a hash of the
committed parses in both jobs.

### m2. Word generator copy rate not logged
gen() in t3_story.py:1171-1189 silently retries stored sentences, so its raw copy rate is unknown, and C1's raw-copy figure has
no word generator counterpart. Follow-up: count the `tuple(out) in seen` rejections.

### m3. T4 multiplicity
T4 passes if any of 4 tests passes (2 sizes x 2 metrics, r240_cgen4_agg.py:94-101), with no correction. "No significant loss"
on 6 seeds is weak evidence: at n = 125, NCh is -7.2 +- 9.0. This is immaterial here, because the n = 1000 sem result is
6/6 seeds positive:

| seed | 113 | 127 | 131 | 137 | 139 | 149 |
|---|---|---|---|---|---|---|
| R2d sem share | .772 | .767 | .766 | .779 | .792 | .767 |
| word generator sem share | .730 | .729 | .734 | .739 | .749 | .726 |

### m4. Statistics check: correct
mci (agg l.18-22) uses the per-seed paired differences, the sample stdev and t(5) = 2.571. The "+-" is the 95% half-width.
I reproduced +.039 +- .004 independently.

### m5. Length and frame distributions differ, but this does not explain the gain
R2d writes 2.5x more intransitive sentences (vi .120 vs .047) and shorter ones (5.58 vs 5.95 words). Sem-share diff at
n = 1000 after standardising the word generator to R2d's strata:

| strata | diff |
|---|---|
| distance | +.037 +- .005 |
| distance x length | +.060 +- .016 |
| distance x length x frame | +.044 +- .017 |
| length x frame | +.037 +- .014 |

Standardising the other way gives the same picture. At n = 125 every standardised diff includes 0.

### m6. Naming in the summary
"Back-off mass" and "share of mass from above the leaf" should be labelled as expected mass. The realised share also needs
logging (C1 follow-up).

## Checks that passed (no issue found)

- Leakage. The generators use no gold. G is imported only for load_corpus (train) and for judge, which is applied after
  generation (r240_cgen3.py:183). There is no TAG, LEX or held-out use in r240_cgen*.py. Trellis3R233 force / force_gold
  defaults to None, and R233_FORCE is unset in the word generator job.
- The "new" filter is against the exact training set the learner saw: seen = {train[:n]} in both, and the dump is re-filtered
  against the same set in the aggregator (l.52-56).
- Comparison mechanics are identical:
  - 1,600 attempts each: ATT; for the word generator, 400 prompts x DRAWS 4, and the prompt is ignored by causal gen;
  - up to 50 tries per attempt;
  - 3-8 word filter;
  - distinct counting: dedup by token tuple / string after the filter;
  - same judge.

  No word generator outputs are dropped: 1,600 (s137 n=125: 1,598; s139 n=125: 1,599) successes are in the dumps. R2d is
  judged on its own distinct-new set, like the word generator.
- The back-off sampler (lev / draw, l.92-131) matches the registered recursion. Level j has weight prod_{i<j} 1/(n_i+1) *
  n_j/(n_j+1), and the base is Laplace with alpha = 1 and support size + 1. The point evaluation pw (l.133-154) is the same
  recursion. Flat = leaf then root, as registered.

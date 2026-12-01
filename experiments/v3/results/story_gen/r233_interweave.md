# r233: does interweaving chunks and concepts give correct NEW combinations? (controlled grammar, exact judge)

Plan: docs/PLAN_INTERWEAVE.md. Grammar and judge: r230 (147 words; agreement, frames, selectional restrictions). n = 1000, seeds 13/17,
1600 draws per arm. Code: experiments/v3/diag/r233_{p1.sh,analyse.py,newonly.py,fact.py,purity.py,leafprobe.py,score.py,chunkctx.py,goldparse.py};
src/trellis2/trellis3.py additions (all opt-in, default behaviour unchanged): `_generate_tree(choose="bits", bits=..)`,
`word_bits=` (word parts filled from the WordTree class of the stored word), `compose()` (content-taxonomy composer, via
generate_tree(compose={...})), word fillers in sibling mode stand for a stored occurrence (bug fix: bare Elem had no ctx).
Driver r230_story.py: an arm may set fill_name (default unchanged).

Metric NCh = distinct, R-sem draws containing a head pair (subject-verb, verb-object, adjective-noun) never in training = correct new
combinations. Fresh grammar samples: NCh .137 over all draws (.157 among new). P = among draws with an unseen head pair (adjectives
that accept every noun excluded), share R-sem; a random same-category swap is legal ~.34.

## Results
1. Paper generator W (window 5, exact emission, stored-pair gate): sem .72-.73, fair count .29-.30, NCh .004 (both seeds). A
   stored-adjacent-pair generator cannot form an unseen adjacent head pair by construction.
2. Tree generator (v1-style expansion, SENT -> LPART/RPART -> FILL) at the context leaf: new share .47-.48; among new draws sem .61-.66,
   fair count .29-.31, NCh .034-.036 (9x W). Every read above the leaf (hops 1-6, bits 4-14, best, match, backoff, kind, sibling 1-4,
   sibling pair, ctx_fill) gives 40-100% nonsense. Content-taxonomy composer: the same (leaf fine, nonsense above ~12 bits).
3. Purity (r233_purity, r233_leafprobe): token context leaves hold distributionally interchangeable occurrences ("the ___ </s>" = all
   nouns), but the window never carries the verb, so concepts above the leaf mix semantic types; content concepts mix category
   signatures above ~12 bits. Window 1-3 does not fix it.
4. WordTree classes in the tree generator (word_bits): nonsense .2-.65, NCh <= .029.
5. Parse score as a critic of W (offline, r233_score): AUC sem vs object violation .73 full, .76 chunks off, trigram .85; best of 4:
   .894 / .892 / .957 (random .728). Composition is no better a critic than a trigram.
6. Factorial on "all" WordTree classes (r233_fact; emission exact/b7/b6 x gate none/word pairs/class pairs): best NCh .038-.044
   (class emission + class gate), P <= .135 in every arm, i.e. below a random same-category swap. No clean interaction.
7. Chunk context for word concepts (r233_chunkctx): learned trees bracket the object NP in 100% of training sentences (both seeds).
   Semantic purity of type classes at b=7: chunk context .679/.692 vs windows .58-.64, right-branching .60-.62, random trees .59-.67.

## Verdict
NO-GO for a generation showcase of interweaving on this grammar with the current representations: TRELLIS's own concepts do not
carry selectional structure above the leaf, so no read-out that generalizes through them is both new and correct, and the best
class-based arms make new combinations less accurately than random same-category substitution.
Kept: the learned parser recovers the object NP exactly (gold-parse curves in r233_goldparse, pending); the tree generator at the
leaf makes 9x more correct new head pairs than the window generator at equal fair count.

## Gold-parse results, FIRST PASS (SUPERSEDED: held set overlapped training; see "Review" below)
Gold constituents of the grammar: subject NP, VP, PP, object NP (flat NPs, so [Adj N] is not gold and costs nothing in recall; it
counts as a non-crossing extra bracket). Recall / exact at n = 125 ... 4000, seeds 13/17/19/23 (29/31 running):

| arm | n=125 recall | n=1000 recall | n=4000 recall | n=4000 exact |
|---|---|---|---|---|
| TRELLIS (full) | .77/.79/.92/.84 | .92/.93/.97/.85 | .96/.93/.97/.92 | .85/.72/.90/.70 |
| chunks off (store none) | .34/.67/.34/.70 | .61/.74/.61/.64 | .59/.85/.60/.65 | .20/.73/.27/.50 |
| concepts >= 3 bits only | .54/.60/.48/.35 | .75/.78/.79/.55 | .84/.85/.85/.83 | .56/.62/.69/.64 |
| concepts >= 6 bits only | .32/.33/-/.31 | .38/.37/-/.36 | .62/.65/-/.58 | .28/.38/-/.30 |
| concepts >= 9 bits only | .33/.33/-/- | .33/.33/-/- | .33/.36/-/- | 0 |
| concepts off (leaf only) | .30-.33 | .30-.33 | .30-.33 | 0 (constant tie-break tree) |
| right-branching | | | .52-.57 | 0 |
| left-branching | | | .43-.48 | .18-.25 |
| random binary | | | .40-.42 | .13-.17 |

Readings.
- Composition recovers the grammar's constituents without supervision: 92-97% of gold constituents, 70-90% of held-out sentences
  exactly right at n = 4000; right-branching gets none exactly right.
- Stored chunks matter: storing nothing costs .08-.37 recall and .00-.63 exact at n = 4000 (s17 is the near-tie).
- General concepts matter, and they matter as data efficiency: with all concepts TRELLIS is at .77-.92 after 125 sentences; with only
  concepts at >= 6 bits it stays at the tie-break floor until n = 1000 and reaches .58-.65 at 4000; >= 9 bits never leaves the floor.
  Each step of generality removed costs roughly an order of magnitude of data. Concepts off is the limit: no candidate ever repeats
  exactly, every score ties, and the parser returns a constant shape.
- Learned trees bracket the object NP in 100% of training sentences (r233_chunkctx).

## Review (Opus, 2026-11-26) and fixes
Three confirmed problems with the first pass:
1. The held-out set overlapped training: r230_grammar.load_corpus computes `seen` but never filters on it. 22% (s13) / 17% (s17)
   of held sentences occur in the 4,000-sentence stream, 95-98% of three-word ones. TRELLIS at n=500 s13: seen sentences exact .976,
   unseen .366. Fix: r233_goldparse.held_unseen (first 500 held sentences absent from the whole 4,000 stream); every r233 parse
   score is now on that set, outputs in results/story_gen/r233/unseen/. Pooled bracket precision and F1 added.
2. The CCM baseline was initialised uniformly over bracketings (all ratios 1), not with Klein & Manning's split-uniform prior,
   and fell into an anti-gold optimum ([V Det], [V Prep]). Fixed in r233_ccm.split_stats. Fixed CCM on words reaches recall
   .90-.92 at n=4000 (review run, s13/17), so it is a strong baseline, not a weak one. The uniform init's MAP objective is higher
   than the split init's on words (-224573 vs -224859 at n=1000), so the initialisation is reported.
3. noconcept, neither and minbits >= 9 return one constant tree: every candidate gain is exactly 0 (the leaf's share term costs
   ~11 bits and the gain is clamped at 0), so the posterior is uniform and MBR returns a fixed shape that never brackets the subject.
   These arms measure a parser with no signal; minbits:6 is constant up to n=1000. They show that the parse signal is carried by
   general concepts (only they save more bits than they cost to name), but they are not a fair "memory without concepts".
   Added a non-degenerate chunks-without-concepts baseline: r233_exactchunk.py (CKY over exact word-sequence counts, or PMI).
Smoke run, s13, unseen set: exact-chunk count recall .59/.53/.52 at n=125/1000/4000 (falls with data), PMI .21/.18/.15; fixed CCM
.75 at 125, .89 at 1000; TRELLIS full .77 at 125.

## Gold-parse results on unseen sentences (FINAL; results/story_gen/r233/unseen; 6 seeds 13/17/19/23/29/31; 500 held sentences each,
none in the 4,000-sentence stream). Range over seeds (mean). R = recall of gold constituents, X = exact sentences, F1 = pooled bracket F1.

| parser | n=125 R / X / F1 | n=1000 R / X / F1 | n=4000 R / X / F1 |
|---|---|---|---|
| TRELLIS | .73-.90 (.78) / .42 / .70 | .83-.97 (.91) / .68 / .81 | .90-.97 (.93) / .63-.89 (.75) / .79-.88 (.83) |
| TRELLIS, chunks off | (.67) / .30 / .63 | (.71) / .40 / .67 | .51-.84 (.72) / .45 / .68 |
| TRELLIS, concepts >= 3 bits | (.59) / .22 / .57 | (.74) / .38 / .71 | .80-.87 (.83) / .57 / .78 |
| TRELLIS, concepts >= 6 bits | (.36) / 0 / .34 | (.42) / .02 / .40 | .68-.75 (.72) / .38 / .69 |
| TRELLIS, concepts >= 9 bits | (.37) / 0 / .34 | (.37) / 0 / .34 | (.39) / 0 / .37 |
| TRELLIS, concepts off | (.37) / 0 / .34 constant tree | same | same |
| exact-chunk memory (count CKY) | (.58) / .21 / .54 | (.53) / .15 / .49 | .50-.54 (.52) / .10 / .48 |
| exact-chunk memory (PMI CKY) | (.20) / .01 / .18 | (.17) / 0 / .16 | (.16) / .01 / .14 |
| CCM, words (split init, Viterbi) | .78-.84 (.80) / .51 / .75 | .88-.90 (.89) / .64 / .79 | .89-.91 (.90) / .63-.67 (.65) / .79-.81 (.80) |
| CCM, words, MBR | (.80) / .51 / .74 | (.89) / .64 / .79 | (.90) / .65 / .80 |
| CCM, gold POS tags | (.92) / .69 / .82 | (.92) / .69 / .82 | (.92) / .69 / .82 |
| right-branching | | | .62-.65 (.64) / 0 / .62 |
| left-branching | | | (.36) / .08 / .29 |
| random binary | | | (.39) / .10 / .35 |

Paired per seed (F1, TRELLIS minus CCM on words): n=125 -.10..+.04 (CCM ahead 5/6); n=500 -.05..+.02; n=1000 -.04..+.08 (TRELLIS
ahead 5/6); n=2000 5/6; n=4000 +.005..+.081 (6/6). Exact: n=4000 -.03..+.23 (5/6). TRELLIS at 4,000 on words matches CCM on gold tags.
Chunks (full minus chunks off, F1 at 4000): +.026..+.384, 6/6 seeds.

Readings.
- One online pass of TRELLIS recovers the constituents of sentences it has never seen: .93 recall, 75% exactly right, F1 .83 at
  4,000 sentences, ahead of CCM (20 EM passes) from 1,000 sentences on, and level with CCM given gold tags. CCM learns faster early.
- Chunks without concepts do not parse: an exact-sequence memory scores below right-branching and gets worse as data grow (.58 ->
  .52), because new sentences rarely repeat their constituents exactly while frequent cross-constituent pairs (V Det) do recur.
- Concepts without chunks parse, but worse: removing the stored chunks costs .22 recall and .15 F1 (6/6 seeds).
- Inside TRELLIS the signal comes from general concepts: restricting the parse to concepts at >= 3 bits costs .10 recall, >= 6 bits
  leaves the parser at the zero-signal floor until 1,000 sentences, >= 9 bits never leaves it. The zero-signal floor (every gain 0,
  constant tree) is what a code-saving score gives when no concept is both cheap to name and predictive.

## CCM controls and generation (second Opus review, 2026-11-26)
CCM (exact yields + exact contexts, no concepts), 6 seeds, unseen set, F1 at 125/1000/4000: initial split counts only (one read of the
data) .28/.40/.47 (below RB at every size; TRELLIS - it0 +.37 [.33,.41] at 4000); one EM pass .65/.71/.74 (TRELLIS +.10 [.06,.13]);
20 passes .75/.79/.80; transductive 20 passes .75/.78/.79 (no better). Files: unseen/ccm_it0_*, ccm_it1_*, ccm_trans_*, ccm2_drawcount.txt.
Generation dial (6 seeds, n=1000, 1,600 attempts): tree generator writes 1564/1474/842/807 at m=0/3/6/12 (fails ~half at m>=6);
meaningful among new .64/.57/.40/.37 (m0-m3 +.07 [.02,.12]; m0-m6 +.24 [.19,.29]); syntax-only .25/.28/.49/.49; ungrammatical
.11-.15 throughout; word generator .71/.70/.70/.70 (m0-m6 +.006 [-.013,+.024]). Review corrections applied in the paper: "syntax
errors" -> syntax-only; "distinct new" -> written/new; chunks-off is level in F1 by the paper's rule (recall-only claim); concepts-off
floor is by construction; the m dial confounds specificity with naming cost.

## r234 (2026-11-26): second grammar + forced-parse generation control

Answers the stop-hook points "single simple grammar" and "6-bit generation compares good chunks with nearly arbitrary ones".

### Forced-parse generation (grammar 1, n=1000, six seeds; R233_FORCE=gold|rb in Trellis3R233, off by default)
Learning stores ONE forced tree per sentence at weight 1 (gold completed right-branching inside flat NPs and at the top; or RB).
Repro check: same recipe without force reproduces mb0_s13 exactly (1570 written, novel .483).

| parse during learning | written | new | meaningful | syntax-only | NCh | W meaningful |
|---|---|---|---|---|---|---|
| TRELLIS all concepts (posterior) | 1564 | .49 | .64 | .25 | .031 | .71 |
| forced gold | 1437 | .56 | .575 | .284 | .028 | .697 |
| forced RB (F1 .62 parser) | 977 | .48 | .436 | .434 | .017 | .697 |

gold - rb meaningful +.138 [.073, .203]; W gold - rb +.000 [-.010, .011]; mb0 - gold +.066 [.017, .114] (storage confound).
Files: dialgen/force{gold,rb}_s*_n1000 (untracked dumps), dialgen/newonly_force.txt, drawcount_force.txt.

### Grammar 2 (r234_grammar2.py: with-modifier p=.2, subject RC p=.3, at-adverbial p=.25; 3-14 words; C14)
Table: `python3 experiments/v3/diag/r233_table.py g2`. F1 at 4000: TRELLIS .49, chunks off .45, m3 .47, m6 .45, RB .43,
CCM it0 .31, CCM 1 pass .58, CCM 20 .75, exact-chunk .47. TRELLIS-CCM20 -.254 [-.267,-.240]; TRELLIS-RB +.068 [.043,.092];
TRELLIS-nochunk +.043 [.025,.061]; CCM it0 - RB -.114 [-.125,-.103]; exact-chunk - RB +.038 [.023,.053].
Construction split (r234_diag.py / r234_ccmdiag.py / r234_split.py, n=4000, six seeds): recall simple (173 sents) TRELLIS .84,
nochunk .79, CCM20 .84, RB .58 (TRELLIS-CCM +.006 [-.065,.077]); complex (327) .49 / .44 / .82 / .42 (TRELLIS-CCM -.331
[-.351,-.311]; TRELLIS-nochunk +.056 [.022,.089]). RC .02 vs CCM .21; VP inside RC .00 vs .62; with-PP .33 vs .94.
Seed-13 trees: long subjects bracketed as a left-growing prefix chain, then right-branching.
Verdict: the interweaving result holds for constituents TRELLIS's concepts describe; nested constructions are not learned in one pass.

## r236 (registered 2026-12-01, before any run): does composition buy sample efficiency in generation?
Context (r235, n=1,000, 6 seeds, grammar 1): a 1-layer LSTM (constrained to new) beats the TRELLIS tree generator on meaningful new
sentences (991 vs 486 per 1,600) AND on meaningful sentences with an unseen head pair (NCh 70 vs 24); TRELLIS's word generator beats the
LSTM on meaningful count/share (1,136, .71 vs .62) but makes few unseen head pairs (7). Own-tree storage control (force=mbr): tree-gen
sem share .54 vs forced gold .58 vs forced RB .44 vs posterior storage .64 -> the .64 > .58 gap is storage, not parse quality.
Prediction: with less data the LSTM degrades faster than the chunk/concept generators. Registered test: same recipe (mb0, posterior
storage, all concepts), grammar 1, seeds 13 17 19 23 29 31, n = 125, 250, 4,000; LSTM + KN trigram at the same n; r235_gentable.
Success criterion (fixed now): TRELLIS tree generator's NCh and sem_new above the constrained LSTM's at n=125 with the paired 95%
interval excluding 0. Failure: interval includes 0 or favors the LSTM -> report the novelty edge as absent at every size tested.

## r235 results (2026-12-01; tables in story_gen/r235/table_*.txt, force=mbr in r233/dialgen/newonly_forcembr.txt)
Own-tree control (g1, n=1,000, tree generator arm0, sem share among new / sem_new per 1,600): posterior .64/486; forced gold .58/459;
own MBR tree at weight 1 .54/487; forced RB .44/208. Own tree ~ gold on counts; posterior storage adds share, not the parse.
Generation vs baselines (sem_new | NCh per 1,600; constrained = redraw until new):
  g1: tree 486|24, word gen 1,136|7, LSTM-c 991|70, LSTM-u 839|57, KN3-c 348|7.  g2: tree 297|31, word gen 976|37, LSTM-c 716|129, KN3-c 178|15.
  g2 chunks off: tree generator emits nothing; word generator unchanged (976|39) -> the word generator does not use chunks.
Parse consistency (n=4,000; C1 same tree per POS pattern, C2 same span bracketing, C3 cross-seed F1 on shared set, C4 1k->4k stability;
RB = 1 on C1/C3/C4 by construction):
  g1: TRELLIS .97/.89/.95/.96; CCM-20 .96/.98/.99/.97; chunks off .86/.71/.72/.88; exact-chunk .50/.70/.76/.80.
  g2: TRELLIS .82/.52/.80/.88; CCM-20 .69/.94/.90/.82; chunks off .67/.51/.75/.79; RB C2 .57.
  TRELLIS leads only on C1 on g2 (+.13 vs CCM, interval excludes 0); CCM leads on C2 (+.42) and C3 (+.10).

## r236 verdict (2026-12-01 13:15; tables story_gen/r236/table_gen_g1_n{125,250}.txt; n=4,000 still running)
FAIL by the registered criterion. At n=125, LSTM-c minus tree generator: sem_new +80 (-17 to +177), NCh +66 (36 to 96).
Per 1,600 attempts, n = 125 / 250 / 1,000 (sem_new | NCh | meaningful share among new):
  tree gen   110|9|.45   234|25|.65   486|24|.64
  word gen  1056|37|.66 1063|34|.67  1136|7|.71
  LSTM-c     190|75|.12  366|123|.23  991|70|.62
  KN3-c       97|22|.06  151|19|.09   348|7|.22
Exploratory (not registered): TRELLIS's word generator holds a .66 meaningful share from 125 sentences, where the LSTM is at .12
(5.6x the meaningful new sentences). But the word generator does not use chunks (r235: unchanged with chunks off on g2, flat across
forced parses on g1), so this is a concepts result, not a composition result. The tree generator, the one that uses chunks, never
beats the LSTM on new head pairs at any size tested. Claim for the paper per the registration: dependence only.

## r237 REGISTERED 2026-12-01 (before any code): the slot generator (composition binds, concepts generalize)
User asked for a new generator after r236 failed. Design, fixed now:
  frame   : draw a stored sentence record from the content root's SENT counts (as the tree generator v1).
  site    : choose uniformly one composite c in the frame's stored tree and one side (LPART or RPART) of c.
  concept : K = the lowest ancestor of c.cleaf (content tree) whose stored parts on that side have at least one yield other than the
            current one. No level dial: the first concept that offers an alternative.
  fill    : draw a stored part of that side from K (weight = used weight of the composites under K, via _r233_members), excluding
            parts with the current yield; splice its word yield in place of the old part's yield.
  novelty : redraw (new frame) until the sentence is not a training sentence and has 3-8 words; up to 200 tries (the LSTM's budget).
Why it is the interweave: the content concept of a chunk groups chunks by BOTH parts, so the alternatives it offers for one side were
seen with heads like the other side (composition binds the selectional pair); lifting above the leaf lets them combine with heads
they never met (generalization). Pilot above-leaf reads lifted the CONTEXT concept of one slot, which does not see the sibling.
Controls (same code, one change each): slot-leaf (K = c.cleaf only: no generalization), slot-root (K = content root: no concept
conditioning), on the same learners.
Development: seeds 13,17,19 at n=125 and 1,000, bug fixes only, no change to the rule above.
VALIDATION (fresh seeds 37,41,43,47,53,59; grammar 1; TRELLIS mb0 recipe; LSTM + KN3 at the same n, same constraint):
  PASS iff at n=125 slot minus LSTM-constrained is > 0 with the paired 95% t interval excluding 0 on BOTH sem_new and NCh.
  Reported regardless: n=1,000; slot vs slot-root on meaningful share (concepts matter); slot vs slot-leaf on NCh (lifting matters).
  FAIL -> the paper claims the dependence only, and reports this generator as a negative.
r237 addendum (same day, before code): an extra reported control, the existing t_swap arm ({"tswap": "unit", "up": 1, "by": "concept"}:
one stored unit replaced by another member of its CONTEXT concept one level up = the failed pilot's read). Arms 0-2 stay as in r233
(tree v1, compose, word generator) so earlier tables reproduce; slot arms are appended as arm3 lift, arm4 leaf, arm5 root, arm6 tswap.
The 3-8 word length filter is applied when the pool of alternatives is built (as t_swap does).
r237 DEV (seeds 13,17,19; rule unchanged; code experiments/v3/diag/r237_slot.py, r230_story.py inserts, arms 0-2 byte-identical):
  n=125 sem_new|NCh|share: slot-lift 582|105|.36, slot-leaf 686|8|.43, slot-root 152|42|.10, t_swap 554|88|.40, LSTM-c 153|57|.10,
  word gen 1056|38|.66, tree 131|11|.55.  n=1,000: slot-lift 824|39|.52, leaf 1071|38|.67, root 141|7|.09, t_swap 665|23|.59,
  word gen 1143|5|.71, tree 482|28|.64 (LSTM-c 991|70|.62 on all six r235 seeds).
  Dev caveats to watch on validation: slot-lift's meaningful share is below the word generator's; t_swap (context concept, no chunk
  binding) is close to slot-lift at n=125; at n=1,000 lifting adds no NCh over the leaf. Validation launched: seeds 37-59, n=125/1,000.

## r237 VALIDATION verdict (2026-12-01 14:20; fresh seeds 37,41,43,47,53,59; tables story_gen/r237/table_val_*.txt): PASS
n=125, slot-lift minus LSTM-constrained (paired 95% t): sem_new +474 (432 to 515), NCh +56 (35 to 78). Both exclude 0 -> PASS.
  Per 1,600: slot-lift 645|120|share .40; LSTM-c 171|64|.11; word gen 1,093|40|.68; tree 127|12|.52; KN3-c 84|16|.05.
  Controls (row minus slot-lift, n=125): slot-root sem -501 (-526 to -476), NCh -78 -> concept conditioning carries it;
  slot-leaf NCh -111 (-126 to -96), sem -133+-214 (not separable) -> lifting carries the new head pairs;
  t_swap (context concept, no chunk binding) sem -104 (-131 to -76), NCh -41 (-58 to -24). Caveat: t_swap does not enforce novelty
  (new share .88) and its meaningful share among new is .38 vs .40, so its sem deficit is mostly its copies; the NCh deficit is not
  (scaled to all-new ~89 vs 120, unpaired estimate).
  Word generator vs slot-lift: more meaningful (+448) but fewer unseen head pairs (-81, -96 to -65).
n=1,000 (reported): LSTM-c ahead of slot-lift: sem +120 (6 to 234), NCh +39 (30 to 47); slot-leaf beats slot-lift there (NCh +8, 1 to 15).
n=4,000 (r236 sweep, old seeds): NCh ~0 for every generator (head pairs saturated); LSTM-c meaningful share .84 vs word gen .74, tree .74.
Reading: binding by the chunk's content concept + lifting = sample-efficient novel generation; the advantage is a small-data effect
(125 sentences), gone by 1,000. Spot check (seed 41): good novel ("a baker cooks a cookie"), selectional ("the dog eats the cat"),
agreement ("a horses laughs") and frame errors ("the woman walks cooks some old markets").

## r237 independent Opus review (2026-12-01 14:30; script experiments/v3/diag/r237_review.py): the PASS does not support the claim
1. cnt_sem_new counts repeated draws (r235_score.py: only NC/NCh dedupe). Distinct meaningful new: slot-lift 330 vs LSTM-c 148
   (+183, 153 to 213), not +474; slot-leaf 778 draws -> 27 distinct. Affects every sem_new count in r235-r237 tables.
2. LSTM untuned at n=125 (113 train / 12 val sentences, patience 6, ~70 Adam steps, T=1, no dropout). 64-unit, dropout .3, batch 8,
   patience 20, T=0.7: NCh 170 vs slot 120 (+50, 26 to 74), distinct meaningful tied (+17 +-32). Five configs tried, T not validated.
3. Random same-gold-syntactic-category word swap: meaningful share .397 vs slot .403 -> the content concept supplies syntactic class,
   not selectional binding; NCh 292.
4. Unsupervised bigram-context word swap with one-neighbour backoff: distinct meaningful +67 (+-30) over slot, NCh -30 (+-11).
5. t_swap differs from slot in frame choice (prompt retrieval), novelty, tries (50) and lift rule -> not a one-change control.
6. Registration text was committed with results (b6fba569); file times show code 13:21 < dev table 13:29 < val dumps 13:41.
   Third generator tried against the same baseline; n=125 chosen knowing the LSTM collapses there.
Supportable: TRELLIS concepts give usable substitution classes for frame-based generation at very small n, slightly ahead of a
bigram-context swap on NCh. NOT supported: value of interweaving composition and generation; selectional binding by chunks.

## r238 selectional-fit diagnostic (dev seeds 13,17,19; experiments/v3/diag/r238_selfit.py; tables story_gen/r238/selfit_n*.txt)
SELFIT = distinct sem / distinct grammatical new. n=125: slot-lift .675, word gen .665, tree .737, t_swap .661, LSTM-c .398,
trigram-c .666, syncat (random same-gold-category swap) .392, ctx2lift .618, span .620. n=1000: slot-lift .717, leaf .733, word .729,
t_swap .770, LSTM-c .739, ctx2lift .769, span .745, syncat .389. -> Review finding 3 overstated: TRELLIS selects well above a random
category swap (+.28, .21 to .36 at n=125), but no better than local-context swaps. Head-changed SELFIT (Hamming approx) slot-lift .564
(n=125) / .646 (1000). Next: head-changed SELFIT for ALL generators by one method (local swaps cannot see the verb when swapping objects).
r238b head-changed fit (experiments/v3/diag/r238b_headfit.py; story_gen/r238/headfit_n*.txt; one Hamming method for every generator):
  obj class HEADFIT n=125: slot-lift .47, span .47, trigram-c .57, word gen .50, t_swap .46, ctx2lift .33, LSTM-c .27, syncat .17.
  pooled (subj+verb+obj) slot-lift minus: ctx2lift +.108 (.07 to .14)*, span +.008, trigram-c -.12, t_swap +.03, word gen -.03 (n.s.).
  n=1000: nothing separates slot from local baselines; LSTM-c pooled .78 highest.
  -> Grammar 1: chunk binding adds no selection beyond local context (span swap keeps the verb as left neighbour). Every selecting pair
  is within two words. Remaining theory-predicted regime: long-distance selection on grammar 2 (subject head separated from its verb
  by a with-PP or RC). Diagnostic next (dev seeds), then registration only if it separates.
r238c grammar-2 long-distance (FAR = subject head and main verb separated by a with-PP or RC; experiments/v3/diag/r238c_g2far.py;
story_gen/r238/g2far_n*.txt; dev seeds 13,17,19): FAR HEADFIT n=125 / 1000: slot-lift .63 / .72, span .68 / .62, ctx2lift .61 / .60,
word gen .79 / .74, tree .75 / .79, t_swap .71 / .76, LSTM-c .58 (2 seeds) / .84, syncat .37 / .38. No slot-minus-local-baseline interval
excludes 0; LSTM-c beats slot-lift at 1000 (-.118 +- .065). Thin (slot-lift ~16 / ~44 FAR outputs per seed). Judge check: main-subject
violation in 430/568 and 552/767 far-syn outputs; classifier mislabels some object-verb changes as verb-far.
CONCLUSION r236-r238: on both controlled grammars, no TRELLIS generator shows selection or novelty beyond local-context swaps or a
small LSTM once counts are distinct and baselines fair. The value of interweaving composition and generation is not shown.

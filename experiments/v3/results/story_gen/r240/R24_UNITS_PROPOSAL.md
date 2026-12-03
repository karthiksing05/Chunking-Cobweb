# R24 proposal: junction records, so memory knows where nothing stood (design only; nothing built or run)

Written 2026-12-03 by an Opus design agent, before any R24 code or run. Only the code was read: src/trellis2/trellis3.py
(learn, _chart, _surface, _context, _full, _gain, _inside_outside, _mbr, _repair, _move), trellis3_r233.py, diag/r240_cgen3/6/7.py
(R4 naming), r240_cgen2.Reader, r240_hgen.py, r240_r20_constituents.py and r234_grammar2.py. Registry sections read: R13-R19,
R20 (registration, amendment, result), "R20 failure diagnosis: result", plus R21-R23 for format.

## 1. Problem, restated in code terms

- Units come only from the parse. Trellis3.learn calls parse(), then inside-outside (_inside_outside) and MBR (_mbr). The
  committed composites get FILL / LPART / RPART, and R20's tables (Gram3: rules[K][(pl, pr)], chunks[C][K], words[C]) read
  only those committed records. A unit the parse never commits cannot appear in an R20 derivation.
- R13 M2: the parse factor is the context gain alone (Trellis3._gain on the context tree). The content gain is exactly 0, and
  cc adds only -4 to +2 bits. So in practice the factor is the 10-slot raw-token window (l5..l1, r1..r5, with BOS/EOS repeated
  past an edge).
- A unit inside the sentence has 10 real words and no marker in its window. On RC sentences it loses to prefix chains by about
  20 bits (M1). The diagnosis on R20 outputs fits this: plain NP .74 and VP/PP about .9 on 4 of 6 seeds, but NP+with .27 and
  RC .35.
- The R20 failures are mostly verb errors (663 of 904). Examples from r20_test_g2_s433_n1000.json:
  - "a big boy with a fresh apple" (non, verb)
  - "a baker that eats a coat at the small park" (non, verb)
  In both, the generator put a modifier into the predicate slot. "with NP" / "that VP" and "V NP" stand in the same windows
  (the R8 confound), so the units R20 recombines do not keep a modifier and a predicate apart.

## 2. The mechanism

**Principle (one sentence).** Memory also records where nothing stood: the surroundings of every junction between consecutive
elements. A span whose surroundings match a familiar junction is then recognised, by the parser's existing context evidence,
as an insertable unit, and it attaches wherever that junction occurs.

**What changes (one addition, in a new subclass).** New file src/trellis2/trellis3_r240s.py, class Trellis3R240S(Trellis3R233),
with one argument `junctions in {None, "on", "scrambled"}`. None is identical to Trellis3R233.

1. learn() override. Call super().learn(tokens, ...) unchanged. Then, for the experience just parsed and stored, add one
   junction record for every boundary that follows a token: b = 1..n. b = n is the junction between the last token and the end
   of the experience. The start, b = 0, is not a junction because nothing precedes it.
2. A junction record is described exactly like a word record, with nothing in it:
   x_b = self._full({**self._surface(tokens, b, b), "cc": BLANK, "pv": BLANK}, self.ctx_attrs).
   - _surface with i = j = b gives l_k = tokens[b-k] and r_k = tokens[b+k-1], with markers past the edges as now.
   - Words already carry cc = BLANK under cfg_w5 (word_cc false, so _cc_ids -> [BLANK]), and pv is blank (follows=False).
3. Storage: self.ctx.ifit(x_b, 1.0), weight 1, the same as a word.
   - The record is a minimal object (span (b, b), token None, ctx, leaf, weight 1, pas []). It goes in self._at["ctx"] so the
     existing repair (repair_use) can move it like any record.
   - It is NOT appended to self.records. Record ids, committed(), R20's tables, the FILL-based reader (_gap_fills iterates
     self.records) and every diagnostic that walks records are unchanged.
   - It never enters the content tree and carries no FILL, LPART, RPART or SENT count.
   - A list self.junctions keeps the records for diagnostics only. The learner never reads it.
4. Nothing else changes: the parse, the factor (_gain), inside-outside, MBR, posterior storage, the content tree, naming
   (bands), cfg_w5, R20 and the word generator. Raw tokens only; one pass; no revision.

**Why "with NP" and "that VP" become units.** The factor of a span is the gain of its window at the best concept on its
sorting path. Junction records are now part of those concepts.
- A subject modifier: "the boys [with the lemons] chase the pigs". Its window (l: boys the BOS BOS BOS; r: chase the pigs EOS
  EOS) is exactly the junction b = 2 of "the boys chase the pigs". The junction between subject NP and verb occurs in every
  sentence whose subject is unmodified, so the junction concept is large and fits the window well. The existing gain therefore
  vouches for the modifier, where today it earns about 2 bits (R13 M2: [with a ripe cookie] 1.9 vs [a man with a] 12.9).
- An RC: "the girl [that buys some hats] helps the girls" has the frame of junction b = 2 in "the girl helps the girls".
- An object modifier: "the boys chase the pigs [with the lemons]" has the frame of the end junction b = n in "the boys chase
  the pigs".
- The modifier phrase therefore sorts to a concept of NP-final junctions in every position. That is what "attaches to any NP"
  means distributionally, and R20's context names (chunks[C][K]) and parts inherit it.

**Why predicates do not benefit (the modifier/predicate split).**
- [chases the rabbit] in "a baker chases the rabbit" has the frame "a baker | EOS". No sentence ends after its subject, so no
  junction matches.
- Optional material (with-PP, RC, at-PP, the object of a verb that also occurs without one) is supported. Obligatory material
  (main verb, VP) is not.
- So the context tree gains the one raw-token difference between "with NP" and "V NP": the first one's surroundings also occur
  empty. R8c showed this difference is absent from any single word window.

**Why prefixes do not benefit.**
- Every junction with b >= 1 has a real token at l1. A span starting at word 0 (window l = BOS x5) never matches one. So the
  marker-driven prefix chains of R13 M2 ([a man with a], [the girl that]) get no new support.
- Deletable prefixes ([the boys with] -> "the lemons chase ...") would match a start junction. That is why b = 0 is excluded,
  for a principled reason: a junction lies after an element.

**g1 expectation.**
- g1's optional material is adjectives (single words), objects of verbs that also occur intransitively (partial support), and
  sentence-final PPs (end junction). All are gold units.
- Its distituents ([V DT], [N V], [N V DT]) match no junction: "boy | cat", "the | the" and "the | EOS" never occur.
- Prediction: g1 parses unchanged or slightly better.

**Domain-general form.** For any experience, store the surroundings of every place between adjacent elements where nothing
stands. On a board this is an empty square described by its neighbourhood (ChessDomain already has empties). In characters it
is the gap between strokes. Nothing refers to words, "with" or "that".

**What it is not.**
- Not R13/R13b/R18/R19: no change to the estimator, the storage rule or the factor.
- Not R14/R15. Those added a substitution term, with fillers of width >= 1 drawn from frame concepts (R15's wrong-kind
  fillers). Here no term is added and the only substitute is the empty one, read as ordinary records by the unchanged gain.
  R14 never included width 0.
- Not R8-R12 (word roles) and not R21-R23 (word or frame classes).
- No gold anywhere in the method.

## 3. Registration (staged; each stage's rule is fixed here)

**Arms (all cfg_w5, Trellis3R240S(seed, parse_min_bits=0, **cfg_w5, junctions=...), one pass, learn(follows=False)):**
- **J (R24):** junctions "on".
- **B (removal):** junctions None. This is the current learner.
- **N (null, scrambled junctions):** the same number of records, at the same weight and the same moment. Each junction keeps
  its left half (l1..l5). Its right half (r1..r5) is taken from another junction of the same experience, by a random
  derangement seeded per experience.
  - N keeps the marginal distribution of left halves and right halves, and the added marker-free mass, exactly. It breaks only
    the fact that the two halves were adjacent, which is the claimed mechanism.
  - Experiences have n >= 3, so a derangement always exists.

**Identity checks (before any scored cell):**
- B must reproduce the rep8 base cell exactly: g2 s13 n=1000 committed recall .5117, top split .396, 48,030 records.
- J must equal B in records and committed trees on its first experience. Junctions are stored after the parse, so the first
  parse cannot see them.

### Stage 0: unit ceiling for R20 (runs in parallel with Stage D; gold used only to build a diagnostic memory, as in M3 / R11a / R17)

- **Why:** R11a found that the frame generators still wrote about 0 new g2 structures even with gold analyses. R20 was never
  run on gold-unit memory. If better units cannot raise R20's count, Stage G cannot pass whatever D shows.
- **Run:** R20 exactly as registered (both namings: content B=16 lc=0, context B=4 lc=0) on Trellis3R233(force="gold",
  force_gold=r234_grammar2.gold) memory. Dev seeds 13/17/19, g2 n=1000.
- **Reference:** R20 dev on the current learner (r20_dev2.json): content 1.0, context 0.0 new-structure syntactically
  consistent sentences.
- **Rule:** if the better naming's ceiling count (seed mean) is below the current learner's count for that naming + 3.0, then
  units are not R20's bottleneck. Stage G is not run even if D passes, and both results are reported to the user.

### Stage D: corpus gate (no generation)

- **Cells:** arms J, B and N; dev seeds 13/17/19; g2 n=1000 (gate), g1 n=1000 (health), and g2 n=125 (report only). 27 learner
  passes.
- **Parses scored:** the online committed analyses of ALL training sentences, i.e. `chosen` at learn time. These are exactly the
  composites R20's tables read. A final-memory quiet re-parse of 300 training and 300 held-out sentences is reported only.
- **Gold types:** gold spans from r234_grammar2.gold, typed with r240_r20_constituents.ctype; "with-PP" = a PP whose first word
  is "with". A gold span is "realised" if it is the span of a committed composite.

**Measures (seed means):**
- **D1:** NP+with (the whole modified NP), share realised.
- **D1b:** with-PP (the modifier phrase), share realised, split into subject and object positions.
- **D2:** RC ("that VP"), share realised.
- **D4:** VP (ctype VP), share realised.
- **g1 recall:** g1 n=1000 committed gold-span recall.

**GATE D (all must hold):**
- For each X in {D1, D1b, D2}:
  - J >= max(.50, B + min(.15, (1 - B)/2));
  - J > B on each of the 3 dev seeds;
  - J - N >= .10.
- D1b rises over B in both the subject and the object position (seed means). This is the "any NP" claim.
- D4: J >= B - .03.
- g1 recall: J >= B - .03 on every dev seed.
- If D fails, report and stop.

**Reported, no rule:**
- Attachment: for realised with-PPs and RCs, the share whose committed parent spans the modified nominal plus the modifier
  (either the NP+modifier span or the N-bar span from the first post-determiner word). The gold convention has no N-bar, so
  this is not gated.
- Span precision, recall, top split and prefix share.
- Mechanism read-outs (final memory, 300 training sentences, quiet):
  - context gain of gold with-PP and RC spans vs their competitors ([N with DT], [DT N with], [N that V DT]);
  - the junction share of the deepest concept (count >= 3) where each sorts, and where main predicates [V ...] sort;
  - the R8 measure: share of "with" / "that" in the main-verb slot class at R20's k=2 count name.

### Stage G: generation (only if D passes and Stage 0 does not stop it)

**G-dev (naming; no setting grid):**
- R20 at its registered settings, both namings, on J memory. Dev seeds 13/17/19, g1/g2, n=125/1000.
- Choose the naming by R20's amended rule:
  - maximise the g2 n=1000 new-structure syntactically consistent count;
  - subject to syn share >= word generator's - .03 in every cell (the wg7 dumps);
  - if no naming qualifies, take the largest minimum margin;
  - break ties by the larger syn+sem total.
- Write the choice in the registry before any test job.

**G-test:**
- NEW seeds 673/677/683/691/701/709 (none used anywhere in r240), g1/g2, n=125/1000.
- The chosen naming runs on J, B and N memory. All three runs use the same settings and the same RNG streams as r240_hgen.py.
- The word generator runs on B memory: new wg dumps as in logs/r240_wg20_job.sh. A word generator on J memory is report only.

**Statistics:** paired over the 6 seeds; mean +- t(5) = 2.571 x sd / sqrt(6).

**Hypotheses:**
- **H1a (primary, amended R20 H1 on the new learner):** g2 n=1000 new-structure syntactically consistent count (judge syn or
  sem; TAG pattern not among the training patterns), R20 on J > R20 on B. CI excludes 0.
- **H1b (the goal criterion, R20's amended H1):** R20 on J > the word generator. CI excludes 0. Reported with H1a. The goal
  "strong generation" counts as met only if H1b passes.
- **H2:** syn share of R20 on J - word generator's >= -.03 in every (grammar, size) cell.
- **H3 (mechanism):** H1a's count, J > N. CI excludes 0.
- **H4 (g1 non-regression):** g1 syn share of R20 on J >= R20 on B - .03, at n=125 and n=1000. The word generator on J vs on
  B is reported against the same -.03.
- **H5 (units on test seeds):** D1, D1b and D2, J > B. CI excludes 0 for each.
- **H6:** R20's parse-consistency measure, reported.
- **H7 (R20's amended H7):** >= 50% of J's new-structure syntactically consistent sentences at word edit distance >= 2 from
  training. Zero such sentences counts as FAIL.

**Outcome:**
- The ROUND PASSES only if H1a, H2, H3, H4, H5 and H7 all pass, followed by an Opus adversarial review before the pass is
  counted.
- Any failure: report and stop, with no re-tuning and no second setting.
- A pass is not adopted into the paper or the psych suite until a psych non-regression run (P1-P4 + psych2 under the one fixed
  config) is registered and passes.

## 4. Compute (CPU only, sbatch on overcap with explicit -p/-A, --exclude as logs/r240_hgen_job.sh, -c 1, 24G, TL 10 h)

- **Stage D:** 27 learner passes. g2 n=1000 takes about 15-25 min. Junctions add about 9k ctx records (19% more records than
  48k words + composites, but about 60% more ctx mass than the 14.5k posterior-weighted mass), so sorting is a little slower. g1 n=1000 takes about 10-15 min; n=125 about 2 min. Then the
  metrics and aggregation. About 10 CPU-h; wall clock about 1 h as one array.
- **Stage 0:** 3 jobs (learner + R20, both namings) of about 45-60 min each. About 3 CPU-h, run in parallel with D.
- **Stage G:**
  - dev: 12 jobs, about 7 CPU-h;
  - test: 3 arms x 6 seeds x 4 cells = 72 jobs, about 45 min per g2 n=1000 arm (the R20 figure), about 32 CPU-h;
  - word generator on B: 24 jobs, about 6 CPU-h.
  - In total about 45 CPU-h; wall clock about 3-4 h if the array runs wide.
- **Total:** about 58 CPU-h. No GPU.
- **Code:** trellis3_r240s.py; diag/r240_r24.py (Stage D: learn, dump committed spans, metrics, aggregation); diag/r240_hgen24.py
  (a wrapper that imports r240_hgen unchanged and swaps only the learner factory). Its identity check: with B it must
  reproduce the R20 smoke cell (g2 s13 n=125) numbers exactly. Plus logs/r240_r24_job.sh. No existing file is edited.

## 5. Risks, and what would falsify the principle

**Risks:**
1. **Ties with deletable distituents.** Deleting [N with DT] also leaves a familiar junction: "the [boys with the] lemons ..." ->
   "the lemons ..." matches a DT|NN junction. The same holds for [N that V DT] with a transitive RC verb (with an agreement
   mismatch the 5-slot window does not see). In subject position these tie with the modifier on junction support, and in
   object position [pigs with the] matches the object's DT|NN junction. The tie is then broken by the rest of the analysis:
   the modifier's inside is a real NP, while the distituent needs a [boys with] / [with the] pair. R14's failure mode (a finite
   window admits spans whose ends match) has this narrower form here. D1b by position will show it.
2. **Too weak.** The gain is bounded by the share of the junction concept (about 1,000 NP|VP junctions in a ctx root mass
   of about 23.5k at g2 n=1000). The added bits may not close the about-20-bit RC/with gap (M1). D fails cleanly in that case.
3. **Tree reorganisation.** Junctions are as many as the words and about 38% of the ctx mass. Word context concepts (the R20 slot
   classes) and the fill reader's path probabilities (_gap_fills back-off through the same nodes) shift. Adjectives in
   particular move toward DT|NN junctions. The null arm N shares this side effect, so H3 isolates adjacency. The g1 checks
   guard against harm.
4. **The word-level confound remains.** Even with good units, R20-content names a word part by its k=2 context count name. If
   C(with) is still C(verb), a content-named rule can still put "with" in a verb slot. The context naming is the arm that should
   profit most, which is why G-dev re-chooses the naming.
5. **Units may not be R20's bottleneck at all.** This is what R11a found for the frame generators. Stage 0 tests it first.

**Falsification:**
- **The principle is false for this learner** if any of these holds:
  - D1b and D2 do not rise under J;
  - or they rise equally under N (J - N < .10), which would mean extra marker-free mass, not "nothing stood here", is what helps;
  - or the junction share at the concepts where gold modifiers sort is not above the share where predicates sort.
- **The link from units to generation is false** (strong generation is not blocked by modifier units) if D passes and Stage 0's
  ceiling is high, but H1a fails.
- **Units are not R20's bottleneck** if the Stage 0 ceiling is low, whatever D shows.

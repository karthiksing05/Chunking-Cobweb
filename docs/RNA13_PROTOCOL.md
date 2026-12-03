# Reeder, Newport & Aslin (2013), "Distributional learning of linguistic categories": human design, simulation protocol, pre-registered criteria

Written 2026-12-02, BEFORE any run other than a 2-participant pipeline smoke test (which is not used to choose anything).
Human numbers come only from docs/PSYCH2_CANDIDATES.md section 1 (RNA13, Cognitive Psychology 66:30-54), items not marked NOT VERIFIED.
Code: experiments/v3/psych_rna13.py, experiments/v3/psych_rna13_summary.py. Results: experiments/v3/results/psych_rna13/.
Learner and config: identical to psych_segment.py / psych_agl.py (Trellis3Seg, CFG = C3, no per-experiment tuning).

## 1. Human study design

Language (p.35): sentences (Q)AXB(R). 13 nonsense words: 3 A, 3 X, 3 B, 2 Q, 2 R. X is the target category; A_B are the context frames; optional Q and R remove fixed-position cues. Two word-to-category assignments (languages 1 and 2) counterbalanced. Participants: naive monolingual English undergraduates, one experiment each. Exposure: sentences heard in a fixed set repeated, 1.5 s between sentences. Test (p.36-37): 27 three-word strings rated 1-5 ("came from the language"): 9 familiar, 9 grammatical novel (withheld), 9 ungrammatical (AXA or BXB, no repeated token). No feedback.

| Exp | Input | Sentences x repeats | N analysed | Familiar / novel / ungrammatical (mean rating) |
|---|---|---|---|---|
| 1 | dense, full overlap: 18 of 27 AXB types shown, 9 withheld; each A_B frame 8x per pass | 72 x 4 = 288 | 17 (8 + 9 across languages) | 3.78 (SE .11) / 3.69 (.10) / 2.58 (.10); novel = familiar F(1,15)=1.85 p=.19; both > ungrammatical F(1,15)=51.99 |
| 2 | sparse, full overlap: 9 AXB types, every X with every A and every B | 36 x 4 = 144 | 16 | 3.54 / 3.47 / 2.74; novel = familiar F(1,12)=0.81 |
| 3 | sparse, partial overlap: each X with only 2 of 3 A and 2 of 3 B | 36 x 4 = 144 | 24 | 3.79 / 3.48 / 2.85; novel < familiar F(1,22)=18.98 p<.001 |
| 4 | Exp 3 corpus, 3x the exposure | 36 x 12 = 432 | 16 | 4.01 / 3.458 / 2.014; novel < familiar F(1,14)=19.40, novel > ungrammatical F(1,14)=31.75 |

Signature effects: (i) novel = familiar > ungrammatical with overlapping contexts, even with half the input (Exp 1, 2); (ii) novel rated below familiar but still above ungrammatical when overlap is partial (Exp 3), with the familiar-novel gap growing with exposure to the same gaps (Exp 4: .31 -> .54 rating points).

**Exp 5 is not run.** The doc gives only the X4 means for 5A and 5D (5A 3.28 / 3.59 / 2.61 novel/familiar/ungrammatical; 5D 3.44 / 4.06 / 2.37), but not the number of X4 test items, the contexts of X1-X3, or the 5B/5C numbers, and the exposure of 5D is only "more". Building it would need invented design details, so it is left for a later pass once the paper's Table is read.

## 2. Simulation procedure (1:1 with the human procedure; deviations in section 6)

- One simulated participant per human participant: N = 17 / 16 / 24 / 16 for Exps 1-4. The two word-to-category assignments are counterbalanced (Exp 1: 8 + 9; others half and half) by assigning the 13 pool words to roles with one of two fixed permutations. The learner sees arbitrary word tokens, so this is exact counterbalancing of word identity.
- Materials (Table 1/2 as described in the doc; the exact withheld set is not printed in the doc, so a Latin-square design with the stated properties is used, section 6). Index A, X, B in {0,1,2}.
  - Exp 1: shown types = (a+x+b) mod 3 in {1,2} (18); withheld = (a+x+b) mod 3 = 0 (9). Every A_B frame has 2 shown types x 4 Q/R variants = 8 sentences per pass (32 over 4 passes, as in the paper).
  - Exp 2: shown types = (a+x+b) mod 3 = 0 (9): every X with every A and every B, every frame once.
  - Exp 3, 4: X_i is shown in (A_i,B_i), (A_{i+1},B_{i+1}), (A_i,B_{i+1}) (indices mod 3): 9 types, each X with exactly 2 A and 2 B, frames (j,j+2) never.
  - Each type appears in 4 Q/R variants: none, Q, R, Q+R (Q in {Q1,Q2}, R in {R1,R2} alternated across types): 72 sentences (Exp 1), 36 (Exp 2-4).
- Exposure: each simulated participant sees the sentence set 4 times (12 times in Exp 4); the order is reshuffled independently within each pass. One learn_buf() call per sentence (a sentence is at most 5 tokens, so no buffer cuts), true boundaries at both ends. Continuous incremental learning; one learner per participant, seed = participant seed.
- Test: learning frozen (L._quiet = True), 27 three-word strings, no Q/R, scored once each. Familiar items: 9 shown types. Novel: Exp 1 the 9 withheld types; Exp 2 9 of the 18 types never shown ((a+x+b) mod 3 = 1); Exp 3-4 for each X_i the three unseen types (A_{i+1},B_i) [both words seen with X, combination unseen], (A_{i+2},B_i) [A never with X], (A_i,B_{i+2}) [B never with X]. Ungrammatical: 9 AXA / BXB strings with two different words of the same class (per X_i: A_iXA_{i+1}, B_iXB_{i+1}, and A_{i+1}XA_i for even i or B_{i+1}XB_i for odd i).

## 3. Test score and mapping to ratings

Fixed learner arms (the same CFG as psych_segment / psych_agl): full; conceptsoff (concepts_off + concepts_off_parse, as there).

**Primary familiarity score: parse log-score per token, logZ / 3 of the 3-word string, parsed with learning off** (the "logZ" score of psych_agl). Justification: psych_agl.py used stored-span weight (span_w) as primary and found that it can only register token strings that were stored, so by construction it is 0 for any novel string and cannot express generalization; the logZ readout parses the string with the frozen learner, including concept reads, and is the only available score that can assign credit to an unseen string. This choice is made here a priori from that structure, not from RNA13 results. Secondary (reported, not used for criteria): span_w (mean stored weight of sub-spans of length >= 2), regen bits (-bits/token), as in psych_agl.

**Chunk-free baseline (statistical comparison): word-bigram forward TP**, mean of P(X|A) and P(B|X) = c(ab)/c(a.) with # boundaries, counts from the same exposure (as psych_agl tp). It has no concepts and no chunks.

**Mapping to ratings.** Per participant, the 27 scores are min-max scaled to 1-5 ("scaled rating"; affine, preserves ordering and ratios of differences). Contrasts are reported in scaled-rating points and as the gap ratio R = (familiar - novel) / (familiar - ungrammatical) of group means (human: Exp 1 .08, Exp 2 .09, Exp 3 .33, Exp 4 .27). Absolute levels are not compared because the min-max scale is participant-relative. Secondary: Spearman rho over the 27 item means (model score per item, averaged over participants, against the human type mean of the item's type, average ranks for ties).

## 4. Removal control and comparison

- Concepts off (conceptsoff arm), same stimuli, same seeds, same logZ score. The concept mechanism predicts: gap (familiar - novel) larger with concepts off than with concepts on in Exps 1-2, where overlap is complete.
- Word-bigram TP baseline (section 3), reported on every criterion as a descriptive comparison. If the baseline meets a criterion the criterion is not evidence for chunks or concepts and is flagged.

## 5. Pre-registered criteria (tests: one-sided paired t over participants, p < .05; between-group: one-sided Welch t, p < .05; N = human N)

- **E1 PASS** iff all of: (a) novel > ungrammatical, paired, by >= 0.5 scaled points; (b) familiar > ungrammatical, paired, by >= 0.5 points; (c) |R| < 0.25 (novel = familiar).
- **E2 PASS** iff the same (a), (b), (c) on Exp 2.
- **E3 PASS** iff all of: familiar > novel (paired p < .05); novel > ungrammatical (paired p < .05); the familiar-novel gap (scaled points, per participant) in Exp 3 > Exp 2 (Welch p < .05).
- **E4 PASS** iff all of: familiar > novel (paired); novel > ungrammatical (paired); familiar-novel gap Exp 4 > Exp 3 (Welch p < .05).
- **M1 (concepts needed, Exp 1) PASS** iff gap(conceptsoff) > gap(full) in Exp 1 (Welch, p < .05). **M2** same in Exp 2.
- E5 not run (section 1).
- A criterion that fails is reported as FAIL; the criteria and scores are not revised after seeing results. Any post-hoc analysis is labelled as such.

## 6. Deviations and assumptions

1. The exact Table 2 withheld set, Table 1 words and the Exp 3 gap pattern are not in the doc; the Latin-square sets above satisfy every stated property (counts, overlap, each X with 2 of 3 A and B, 8 sentences per frame per pass). Which unseen items serve as novel in Exp 2-4, and which 9 ungrammatical strings are used, are my choices, fixed before running. Real stimuli may differ in detail.
2. Auditory presentation, 1.5 s gaps and 20-30 min durations are not modelled; exposure is counted in passes. Participants rate on a 1-5 scale; the model has a real-valued score, mapped per participant by min-max scaling.
3. Ordering within each pass is reshuffled per participant (the paper's presentation order is not specified in the doc).
4. N for Exp 1 is the 17 analysed (the F test df implies 16, the doc says 17; the doc number is used).
5. No human item-level data are available, so the Spearman is against type means only.

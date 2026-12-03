# Gómez (2002), "Variability and detection of invariant structure": human design, simulation protocol, pre-registered criteria

Written 2026-12-03 BEFORE any code or run. Source: logs/psych2_papers/g02.pdf / g02.txt (Psychological Science 13(5):431-436; PDF supplied
by the user 2026-12-03; text extracted with pypdf, read in full). Page cites are journal pages.
Code (to be written after this file): experiments/v3/psych_g02.py, psych_g02_summary.py. Results: experiments/v3/results/psych_g02/.
Learner and config: identical to psych_gg99.py (Trellis3Seg, CFG = C3, DEFAULT read; no per-experiment tuning).
Readout: span_w primary from the start (docs/PSYCH2_READOUT.md, user decision 2026-12-02), logZ/token secondary. Both are chosen here,
before any G02 number exists.

## 1. Why this study

The paper pits two accounts against each other (p.432). In the first, learners chunk adjacent dependencies and embed them in higher-order
ones; that account predicts BETTER nonadjacent learning for SMALL middle-element sets (higher adjacent TPs). The observed result is the
opposite. Learning is poor and flat for set sizes 2-12, and it rises abruptly at 24 (adults and 18-month-olds). The first account is
close to TRELLIS's own mechanism (chunks of adjacent elements), so this is a direct, adversarial test of the chunk account. A failure is
informative and is reported as such.

## 2. Human design and results (all numbers read from the text)

Languages (p.432, Fig. 1): a, b, c = pel, vot, dak; d, e, f = rud, jic, tood. Exp 1: L1 = aXd, bXe, cXf; L2 = aXe, bXf, cXd. X pool (24,
in order): wadim kicey puser fengle coomo loga gople taspu hiftam deecha vamey skiger benez gensim feenam laeljeen chila roosa plizet
balip malsig suleb nilbo wiffle. Set size k = the first k words. Both languages share every first word, last word and adjacent
transition, so they differ only in the a_d dependencies. Pauses: 250 ms between words, 750 ms between strings.

### Exp 1, adults (p.432-433)
- N = 48: 6 per cell of language (L1/L2) x set size (2, 6, 12, 24).
- Training: 432 strings in every condition. That is 6 iterations of each of the 72 strings at set size 24 (12 at size 12, 24 at size 6,
  72 at size 2); about 18 min.
- Test: 12 strings, the same in all conditions (Table 1). These are 6 L1 and 6 L2 strings, using X in {wadim, kicey}:
  - L1: pel wadim rud / vot wadim jic / dak wadim tood / pel kicey rud / vot kicey jic / dak kicey tood.
  - L2: pel wadim jic / vot wadim tood / dak wadim rud / pel kicey jic / vot kicey tood / dak kicey rud.
  - Trained = own language (heard in training), untrained = the other language. All discriminations are old vs new strings (p.433).
- Response: Y/N "follows the rules" per string.
- Result (Table 2, % endorsements; trained / untrained / difference, SEM in parentheses):
  - 2: 88 (6) / 68 (10) / 20 (11)
  - 6: 87 (6) / 54 (11) / 33 (12)
  - 12: 77 (7) / 47 (10) / 30 (14)
  - 24: 100 (0) / 20 (11) / 80 (11)
- Statistics: grammaticality F(1,40) = 45.30; Grammaticality x Set Size F(3,40) = 4.757, p < .01; 12 vs 24 t(22) = 2.82, p = .009; 2 vs 6
  and 6 vs 12 ns (ts <= 0.77). Within-condition trained vs untrained: 2 t(11) = 1.84 (p = .092), 6 t(11) = 2.82 (p = .016), 12 t(11) = 2.19
  (p = .051), 24 t(11) = 7.31 (p <= .001).
- Perfect discriminators: 2/12, 2/12, 3/12, 8/12. Accuracy 60.5, 66.5, 65.5, 90%.

### Exp 2, 18-month-olds (p.433-434)
- N = 48: 16 per set size (3, 12, 24), split L1/L2. Two dependencies (Fig. 1b; from Table 3): L1 = pel X rud, vot X jic; L2 = pel X jic,
  vot X rud.
- Training: 48 strings at set size 24 (each once), 24 strings x 2 at 12, 6 strings x 8 at 3; about 3 min.
- Test: Table 3, the same 6 strings per language in all conditions (X in {wadim, kicey, puser}). 8 test trials, each a 17-s set of the 6
  strings of one language; head-turn preference.
- Result (Table 4, listening s; trained / untrained / difference):
  - 3: 6.74 / 6.79 / -0.04 (0.57)
  - 12: 7.46 / 7.12 / 0.35 (0.83)
  - 24: 5.23 / 7.30 / -2.07 (0.40)
- Statistics: Grammaticality x Set Size F(2,42) = 4.026, p <= .05. At 24, 15/16 show a novelty effect, t(15) = 5.11, p = .0001. At 3 and 12:
  no discrimination (ts <= 0.42), 8/16 each. 24 vs 12 t(30) = 2.62, p = .014; 12 vs 3 t(30) = 0.39 ns.

### Follow-up, adults (p.435, Table 5)
- Exposure per string held constant: 6 iterations of each string at set sizes 2, 6, 12. That is 36, 108 and 216 strings. Set size 24 is
  taken from Exp 1.
- Result (trained / untrained / difference):
  - 2: 81 / 78 / 3 (8)
  - 6: 80 / 69 / 11 (5)
  - 12: 80 / 44 / 36 (14)
  - 24: 100 / 20 / 80 (11)
- 12 is better than chance; 2 and 6 are marginal at best; no adjacent difference among 2, 6, 12; the abrupt increase from 12 to 24 remains.
  N is NOT given in the paper.

## 3. Simulation procedure

- One simulated participant per human participant.
  - Exp 1: 48 (6 per language x set size). Seeds 5000 + i.
  - Exp 2: 48 (8 per language x set size). Seeds 6000 + i.
  - Follow-up: N not reported; assumed 12 per set size, 6 per language (matching Exp 1's per-set-size N). Seeds 7000 + i.
- One fresh learner per participant; continuous incremental learning; tokens are the words.
- Exposure: each string is one utterance, as in psych_gg99.py (one learn_buf call, true boundaries at both ends, matching the 750-ms
  inter-string pause).
  - Order: the training multiset (each string x its iteration count) is shuffled per participant, then presented in that order.
  - Totals: Exp 1 432 strings; Exp 2 48 strings; follow-up 36, 108, 216.
- Test: learning frozen (L._quiet = True). Each of the 12 (Exp 1 / follow-up) or 12 (Exp 2: 6 + 6) test strings is scored once.
- Design checks (asserted in code):
  - Every test string of the participant's own language occurs in its training set.
  - No test string of the other language occurs in it.
  - Both languages have identical sets of adjacent bigrams, first words and last words at every set size.

## 4. Scores and mapping

**Primary score: span_w**, exactly as docs/PSYCH2_READOUT.md section 2: the mean stored posterior weight over all sub-spans of length >= 2;
unseen sub-spans count 0. Secondary: logZ / n_tokens. Higher = more familiar.

**Adults (Exp 1, follow-up): endorsement.**
- Per participant, the 12 test scores are compared with their median: endorse iff score > median; a score equal to the median counts
  0.5. This mirrors the half-grammatical test the participants were told about.
- D = % endorsed trained - % endorsed untrained (human column "Difference").
- Perfect discrimination = D = 100.

**Infants (Exp 2): discrimination.**
- Per infant, diff = mean span_w(6 trained test strings) - mean span_w(6 untrained). Discrimination is a nonzero diff.
- The human effect is a novelty preference, and familiarity-to-looking direction is not modelled. So infant criteria test |effect| by
  two-sided tests and report the sign.

**Baselines** (score-independent, same mappings):
- (B1) Word-bigram TP: mean count(xy)/count(x) over the string's transitions, counted over the participant's exposure. It is identical
  for trained and untrained strings by construction, so D = 0 at every set size; the design check verifies this.
- (B2) Exemplar memory: the count of the exact string in the exposure. Untrained strings have count 0, so D = 100 at every set size.
- Each criterion is also evaluated on both baselines.

## 5. Removal control

Arm conceptsoff (concepts_off + concepts_off_parse), same stimuli, seeds and exposure, scored with span_w and logZ.

## 6. Pre-registered criteria (span_w; alpha .05)

- **G1 (Exp 1, abrupt rise) PASS** iff mean D(24) > mean D(12), Welch one-sided p < .05 (12 vs 12), AND D(24) > 0 one-sample one-sided
  p < .05.
- **G2 (Exp 1, no small-set advantage) PASS** iff mean D(24) >= mean D(2) AND the one-sided Welch test D(2) > D(24) is not significant.
  This is the paper's argument against the embedding (chunking) account; a FAIL means the model shows the pattern the paper rules out.
- **G3 (Exp 2) PASS** iff at set size 24 the paired two-sided t on diff gives p < .05, AND at 3 and at 12 p >= .05, AND |mean diff(24)| >
  |mean diff(12)| with Welch two-sided p < .05 on |diff|.
- **G4 (follow-up) PASS** iff mean D(24) (Exp 1 model participants) > mean D(12) (follow-up model participants), Welch one-sided
  p < .05.
- **C1 (concepts needed), descriptive per criterion:**
  - "concepts needed" = full passes, conceptsoff fails;
  - "chunks suffice" = both pass;
  - "neither" = otherwise.
- **Baseline flag:** a criterion also passed by B1 or B2 is flagged as not evidence for chunks or concepts beyond that baseline.
- **Reported, not criteria:**
  - D or diff per set size, with SEM;
  - perfect-discriminator counts;
  - the trained and untrained endorsement %;
  - logZ verdicts;
  - Spearman rho of D with set size.
- Criteria and scores are not revised after seeing results; post-hoc analyses are labelled.

## 7. Deviations and assumptions

1. Audio, timing and pauses are not modelled. Strings are utterances with true boundaries, so the 250-ms within-string pauses are not
   boundaries.
2. The Y/N endorsement threshold (median split) is my mapping; the paper gives only group endorsement %.
3. Infant looking time and the novelty/familiarity direction are not modelled; |effect| is tested.
4. The follow-up N is not reported; assumed 12 per set size.
5. The training order is not reported; per-participant shuffle.
6. Exp 2's test is 8 trials of 6-string sets; here each test string is scored once.
7. Human data are group means and tests only. The comparison is directional (which set sizes discriminate, rise vs flat), not on absolute
   scale.

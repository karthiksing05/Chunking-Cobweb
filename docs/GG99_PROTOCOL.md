# Gomez & Gerken (1999), "Artificial grammar learning by 1-year-olds leads to specific and abstract knowledge": human design, simulation protocol, pre-registered criteria

Written 2026-12-02, BEFORE any run other than a 2-infant pipeline smoke test (not used to choose anything).
Source: logs/psych2_papers/gg99.pdf / gg99.txt (Cognition 70:109-135), read in full for Exps 1-4; page renders in logs/gg99_pages/ (p04 = journal p.112 with Fig. 1; p06 = p.114 Table 1; p08 = p.116 Table 3; p13 = p.121 Table 4; p17 = p.125 Table 5). Page cites below are journal pages.
Code: experiments/v3/psych_gg99.py, psych_gg99_summary.py. Results: experiments/v3/results/psych_gg99/.
Learner and config: identical to psych_segment.py / psych_rna13b.py (Trellis3Seg, CFG = C3, DEFAULT read; no per-experiment tuning).

## 1. Grammar 1 (Fig. 1, p.112; read from the page render)

Five states, five words (VOT, PEL, JIC, RUD, TAM). Transcription (S0 start, S1 = upper middle, S2 = lower middle, S3 = upper right, S4 = lower right; exits marked by an outgoing arrow at S3 and S4):

| from | word | to |
|---|---|---|
| S0 | VOT | S1 |
| S0 | PEL | S2 |
| S1 | PEL | S1 (loop) |
| S1 | JIC | S3 |
| S3 | RUD | S2 |
| S2 | TAM | S1 (vertical arrow, arrowhead at S1) |
| S2 | TAM | S4 |
| S4 | RUD | S4 (loop) |

Accepting states: S3, S4. Text (p.114): loops optional; limit of two repetitions on loops; strings of 3 to 6 words; "Grammar 1 generates 23 strings under these constraints". Check: enumerating the transcribed machine gives 25 strings of length 3-6; removing the two with three repetitions of a loop word (PEL TAM RUD RUD RUD RUD, VOT PEL PEL PEL PEL JIC; "two repetitions" = the looped word repeated at most twice beyond its first occurrence) gives exactly 23, which corroborates the transcription (verified again in `design_checks()`). Example string p.112: VOT PEL JIC RUD TAM RUD.

Grammar 2 (Fig. 2, p.123) is NOT transcribed: Exp 3 uses its strings only as listed in Table 5 (p.125); the learner never needs the diagram.

## 2. Human design and results (all numbers read from the text; none NOT VERIFIED except where marked)

Common: head-turn preference, about 11-12-month-old American infants, 16 per experiment (p.113, p.123, p.124). Acquisition: 12 trials (two cycles of six acquisition samples; each sample = one random order of a 5-string set, about 18.5 s, strings separated by 0.5 s pauses; p.115, p.117), ended early if infant loses interest; each infant hears at least 6 of the 12; infant-controlled exposure (a sample stops when the infant looks away for > 2 s). 5-minute break. Test: an 8-trial test phase, 4 grammatical + 4 ungrammatical samples (each sample = 5 test strings, recorded twice back-to-back, about 37 s), looking time measured, log-transformed, averaged by trial type (p.117-118). Preference = longer looking to the grammatical (familiar-structure) strings.

Exposure (the model's exposure is matched to this): about 37 s are needed to hear the 10 acquisition strings once in Exp 1 (50 words; 1.36 words/s including pauses, p.116), 35 s in Exp 2, 34 s in Exp 3 (fn. 7, 8, p.122, 126). Mean acquisition time = mean looking time during acquisition: Exp 1 66 s (range 41-114) = 1.78 hearings of each string (p.119, fn 5); Exp 2 76 s (40-117) = 2.17 (p.122, fn 7); Exp 3 77 s (50-127) = 2.26 (p.126, fn 8). Words per second of the test material: Exp 1 1.36, Exp 2 1.43, Exp 3 1.48 (p.116, p.121, p.124).

### Exp 1 (p.113-119): grammatical new strings vs endpoint violations
- N = 16 analysed (13 excluded). Acquisition (Table 1, p.114), 10 strings in two sets of 5:
  - Set A: VOT PEL JIC / PEL TAM PEL JIC / PEL TAM JIC RUD TAM RUD / PEL TAM JIC RUD TAM JIC / VOT PEL PEL JIC RUD TAM.
  - Set B: PEL TAM RUD RUD / VOT JIC RUD TAM JIC / VOT JIC RUD TAM RUD / VOT PEL JIC RUD TAM / PEL TAM PEL PEL PEL JIC.
- Test (Table 3, p.116): 10 new grammatical strings, 10 ungrammatical = grammatical string with first and last word interchanged (same length and word frequencies).
  - Grammatical: VOT JIC RUD TAM / VOT PEL PEL JIC / PEL TAM JIC RUD TAM / VOT PEL JIC RUD TAM JIC / PEL TAM PEL JIC RUD TAM / PEL TAM RUD / PEL TAM PEL PEL JIC / VOT PEL PEL PEL JIC / VOT JIC RUD TAM RUD RUD / VOT PEL JIC RUD TAM RUD (the last row is blank in the printed Table 3 column; it is supplied by Table 4's grammatical column, p.121, and by the swap in the last ungrammatical row RUD PEL JIC RUD TAM VOT; Exp 2 states the grammatical strings are the same as Exp 1).
  - Ungrammatical: TAM JIC RUD VOT / JIC PEL PEL VOT / TAM TAM JIC RUD PEL / JIC PEL JIC RUD TAM VOT / TAM TAM PEL JIC RUD PEL / RUD TAM PEL / JIC TAM PEL PEL PEL / JIC PEL PEL PEL VOT / RUD JIC RUD TAM RUD VOT / RUD PEL JIC RUD TAM VOT.
- Mean transitional probability (token-count definition, fn 1, p.111: count(xy)/count(x), averaged over the string's transitions): training .42, grammatical test .42, ungrammatical .24 (Table 2, p.115).
- Result (p.119): looking time grammatical 6.71 s (SD 1.51) vs ungrammatical 4.61 s (SD 1.36); main effect of grammaticality F(1,15) = 9.09, p = .009; 10 of 16 infants longer to grammatical; block effect F(1,15) = 12.68 (6.66 s first four trials, 4.65 s second four), no interaction; correlation of acquisition time with the difference r(14) = .20 ns.

### Exp 2 (p.120-123): grammatical new strings vs internal pairwise violations
- N = 16 (7 excluded). Same 10 acquisition strings (each sample played twice, 12 trials). Same 10 grammatical test strings.
- Ungrammatical (Table 4, p.121; begin and end with a legal word, internal transitions illegal; asterisks removed): VOT TAM PEL RUD JIC / VOT RUD PEL JIC / PEL RUD JIC PEL TAM / VOT TAM PEL JIC PEL RUD / PEL RUD JIC JIC TAM TAM / PEL VOT TAM / PEL RUD JIC PEL TAM / VOT RUD TAM TAM / PEL VOT RUD PEL JIC JIC / VOT RUD PEL TAM PEL JIC. Mean TP .01 (Table 2).
- Result (p.122): 8.00 s (SD 1.57) vs 5.99 s (SD 1.34), F(1,15) = 5.56, p = .032; 12 of 16 infants; no block effect or interaction; r(14) = .10 ns. (Adult control with low-pass filtered speech, 8 adults: .52 correct, chance; p.123. Not simulated.)

### Exp 3 (p.123-127): grammar-specific generalization, same vocabulary (PRIMARY)
- N = 16 (9 excluded). 20 strings from G1 and 20 from G2 (Table 5, p.125), four sets of five per grammar. Infants are trained on 2 sets (10 strings) of one grammar (six orders of each set exist; 12 acquisition samples) and tested on the two other sets of that grammar (new strings, same vocabulary) against two sets of the other grammar. Counterbalancing (Table 6, p.126): groups 1-4 of four infants each: G1 sets AB -> test G1 CD vs G2 CD; G1 CD -> G1 AB vs G2 AB; G2 AB -> G2 CD vs G1 CD; G2 CD -> G2 AB vs G1 AB. G1 and G2 begin and end with the same words but share no internal transition; TP of the ungrammatical strings relative to training = 0 (Table 7, p.127).
- G1 strings (Table 5, p.125, read from the page render):
  - Set A: VOT PEL JIC / VOT PEL PEL PEL JIC / PEL TAM JIC RUD TAM JIC / VOT PEL JIC RUD TAM RUD / PEL TAM PEL JIC RUD TAM.
  - Set B: VOT JIC RUD TAM / PEL TAM RUD RUD / PEL TAM PEL PEL JIC / VOT PEL JIC RUD TAM / PEL TAM JIC RUD TAM RUD.
  - Set C: PEL TAM RUD / PEL TAM JIC RUD TAM / VOT PEL PEL JIC RUD TAM / VOT PEL JIC RUD TAM JIC / VOT JIC RUD TAM RUD RUD.
  - Set D: VOT PEL PEL JIC / PEL TAM PEL JIC / PEL TAM RUD RUD RUD / VOT JIC RUD TAM JIC / PEL TAM PEL PEL PEL JIC.
- G2 strings (Table 5):
  - Set A: PEL RUD JIC / VOT RUD JIC VOT TAM / PEL RUD JIC VOT RUD JIC / PEL RUD JIC PEL VOT TAM / VOT RUD JIC TAM VOT RUD.
  - Set B: VOT RUD JIC TAM / PEL RUD JIC PEL RUD / PEL RUD JIC VOT RUD / VOT RUD JIC VOT RUD JIC / VOT RUD JIC PEL VOT RUD.
  - Set C: VOT RUD JIC / VOT RUD JIC VOT RUD / VOT RUD JIC PEL VOT TAM / PEL RUD JIC PEL VOT RUD / VOT RUD JIC PEL RUD JIC.
  - Set D: PEL RUD JIC TAM / PEL RUD JIC VOT TAM / VOT RUD JIC PEL RUD / PEL RUD JIC PEL RUD JIC / PEL RUD JIC TAM VOT RUD.
- Mean TP of training/grammatical test: G1 AB .44/.40, G1 CD .38/.39, G2 AB .61/.60, G2 CD .61/.60 (Table 7).
- Result (p.126): looking time to new strings of the training grammar 8.82 s (SD 1.45) vs the other grammar 6.45 s (SD 1.35); F(1,12) = 13.51, p = .003; no effect of grammar, set, block or interactions; 13 of 16 infants; r(14) = .03 ns.

### Exp 4 (p.128-129): NOT BUILT (limitation note only)
Same as Exp 3 but acquisition in new words (JED, FIM, TUP, DAK, SOG mapped one-to-one onto VOT, PEL, JIC, RUD, TAM) and test in the old vocabulary; N = 16, 6.67 s (SD 1.42) vs 5.18 s (SD 1.32), F(1,12) = 5.16, p = .042, 12 of 16, acquisition 72 s (p.129). Training and test share no token, so no word-level transition, chunk or distributional context carries over; passing it needs abstraction over token identity (the same-word-repeats / position pattern of the structure), which TRELLIS's token-based concepts and chunks do not provide and which would be added machinery, not representation. It is stated as a limitation and not simulated.

## 3. Simulation procedure (1:1 with the human procedure; deviations in section 7)

- One simulated infant per human infant: N = 16 per experiment (Exp 3: 4 per counterbalancing group 1-4). Infant i uses seed BASE[exp] + i (BASE 1000, 2000, 3000 for Exps 1-3). Tokens are the 5 words; one learner per infant; continuous incremental learning.
- Exposure (acquisition). Each string is one utterance: one learn_buf call, true boundaries at both ends (strings are at most 6 words, no buffer cuts). The infant hears the six acquisition samples in the cyclic order A1 B1 A2 B2 A3 B3 (Exps 1-2; Exp 3 the two sets of the infant's group), repeated for a second cycle, each sample a fresh random order of its five strings (the same six samples are reused in cycle 2, as in the paper), until the infant's acquisition time T runs out. A string lasts n_words / rate seconds (rate 1.36 / 1.43 / 1.48 words/s for Exps 1 / 2 / 3, which includes the 0.5 s pause); string i is heard iff its end falls within T. T is drawn per infant from a normal distribution with the human mean and SD = range / 4, truncated to the human range (Exp 1: 66, 41-114; Exp 2: 76, 40-117; Exp 3: 77, 50-127). Infants hear at least 6 samples in the paper; a T below 6 sample-lengths is allowed because T counts looking time (the paper's own minimum 41 s is shorter than 6 samples).
- Test: learning frozen (L._quiet = True), the 10 grammatical and 10 ungrammatical test strings of the experiment (for Exp 3 the group's strings) are each parsed once; every test string is asserted to be absent from the infant's acquisition set (all are new strings).
- Per infant, the two item means: F_G (mean familiarity of the 10 grammatical strings) and F_U (the 10 ungrammatical strings).

## 4. Familiarity score and mapping to looking time

**Primary familiarity score: logZ / n_tokens of the string (parse log-score per token, learning off)**, the same as RNA13b; chosen a priori for the same reason (span_w can only register stored token strings, but a stored-span readout is also reported). Secondary (reported, not used for the primary criteria): span_w (mean stored weight of sub-spans of length >= 2) and regen (-bits/token).

**Mapping (as the SAN96 infant arms).** Looking time to a grammatical vs ungrammatical sample is read as a familiarity comparison: a simulated infant "prefers grammatical" iff F_G > F_U (words-more-familiar convention of psych_segment, here: grammatical more familiar), counted as k/16 (human: 10/16, 12/16, 13/16). In addition the paired difference F_G - F_U over the 16 infants (one-sided paired t) and d_z. Human looking-time means are reported next to the model; no absolute scale is compared (log-score per token vs seconds). The human log-transformed looking-time ANOVA is replaced by the paired comparison over infants.

**Chunk-free baseline: the paper's own transitional-probability statistic** (fn 1 and 2, p.111, p.114: mean over the string's transitions of count(xy) / count(x), counted over the same exposure the infant heard, x counted as a token wherever it occurs; no boundary symbols). It has no chunks and no concepts. Because this is the very statistic the authors computed to characterize the test sets (Tables 2 and 7: .42 vs .24, .42 vs .01, .40 vs 0), the baseline is expected to discriminate in all three experiments; it is reported on every criterion for comparison.

## 5. Removal control

Arm conceptsoff (concepts_off + concepts_off_parse), same stimuli, seeds, exposure. The primary logZ score is known (RNA13 summary note, observed before this protocol was written) to be the same constant for every string with concepts off, so it cannot discriminate in that arm. The conceptsoff arm is therefore reported with both logZ and span_w; the classification of whether concepts are needed uses span_w on both arms (registered below) and is acknowledged as a readout-confounded, weak control.

## 6. Pre-registered criteria (one-sided paired t over infants p < .05; N = 16)

- **GG1 PASS** iff on Exp 1, full arm, primary logZ score: F_G > F_U with paired p < .05 AND k >= 9/16 infants prefer grammatical.
- **GG2 PASS** iff the same on Exp 2.
- **GG3 PASS** iff the same on Exp 3 AND the mean F_G - F_U is positive in both training-grammar halves (G1-trained infants, G2-trained infants; 8 each), mirroring the paper's "no effect of grammar".
- **C1 (concepts needed), per experiment, descriptive classification**: "concepts needed" iff the full arm span_w comparison passes (p < .05 and k >= 9) and the conceptsoff arm span_w comparison does not; "chunks suffice" iff both pass; "neither" otherwise.
- **TP**: the word-bigram TP baseline is evaluated with the same rule as GG1-GG3; where it passes, the criterion is flagged as not evidence for chunks or concepts beyond TP.
- Not criteria, reported descriptively: Pearson r (acquisition time T, F_G - F_U) (human .20, .10, .03, all ns); Exp 3 per-group means; secondary scores.
- Criteria and scores are not revised after seeing results; post-hoc analyses are labelled as such.

## 7. Deviations and assumptions

1. Looking time, the 8-trial test phase, block structure, the 5-minute break, warm-up trials and the within-test decline in looking time are not modelled; the learner is frozen at test and each test string is scored once. The test strings of each type are scored as 10 single strings, not as 5-string samples repeated twice.
2. Exposure is the infant's accumulated looking time, so T is sampled: the paper reports only mean and range, so the normal with SD = range/4 truncated to the range is my assumption. A string whose end falls past T is not heard (the paper's samples end mid-string); partial strings are not modelled.
3. The order of the six acquisition samples within a cycle (A B A B A B) and which random orders were used are not given; my choice. Sample orders are fresh per infant.
4. The 10th Exp 1 grammatical test string is not printed in Table 3 (see section 2); supplied from Table 4.
5. Exp 1 and 2 used 7+9 and 6+10 infants at two lab locations; not modelled. Grammar 2 (Fig. 2) not transcribed; G2 test strings come from Table 5.
6. Exp 3 acquisition for G2 infants uses the same exposure parameters as G1 infants (T and rate from Exp 3 overall).
7. Exp 4 is not simulated (section 2).
8. The human data are per-infant looking times that are not available; only group means, k/16 and F tests, so the comparison is directional (sign, k/16) and qualitative on effect size.

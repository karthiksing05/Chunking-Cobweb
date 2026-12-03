# Thompson & Newport (2007), "Statistical learning of syntax: the role of transitional probability": human design, simulation protocol, pre-registered criteria

Written 2026-12-02, BEFORE any run other than a 2-participant pipeline smoke test (Day 1 only; not used to choose anything) and a model-free design check (`psych_tn07.py --check`, which builds materials only).
Source: logs/psych2_papers/tn07.pdf (copy: logs/tn07_paper/tn07.pdf; Language Learning and Development 3:1-42; printed page = PDF page). Candidate summary: docs/PSYCH2_CANDIDATES.md section 2.
Code: experiments/v3/psych_tn07.py, psych_tn07_summary.py, logs/psych_tn07_job.sh. Results: experiments/v3/results/psych_tn07/.
Learner and config: identical to psych_segment / psych_agl / psych_rna13b / psych_s01 (Trellis3Seg, psych_segment CFG, DEFAULT read; the back-off read is a registered negative and is not used). No per-experiment tuning.

## 1. Human study design (Exps 1-4 simulated; every number below is from the paper unless marked)

Participants: monolingual English undergraduates (Rochester), paid; between subjects (p.8, 16, 25, 30). N: Exp 1 32 (p.8; t(30) so 16 per group, p.13); Exp 2 98 (p.16; F(1,92) so six cells, group sizes NOT VERIFIED); Exp 3 24 (p.25; t(22), 12 + 12); Exp 4 20 (p.30; t(18), 10 + 10). There are no counterbalanced language versions in this paper (one word-to-class assignment, Table 1). Note p.35 says "all 18 participants" for the optional group on Phrase Test item 1; this conflicts with 16 per group and is treated as a paper inconsistency (the group size 16 follows the df).

Baseline language (p.8-9): one sentence type ABCDEF, 18 CVC words, 3 per class (Table 1, p.9): A KOF DAZ MER; B HOX NEB LEV; C JES REL TID; D SOT ZOR LUM; E FAL TAF RUD; F KER NAV SIB. Phrases AB, CD, EF have no cue except order statistics (fn 3, p.8).
Class size variation (Table 3, p.19, read from the page image): A KOF DAZ MER HOX; B NEB LEV; C JES REL TID SOT; D ZOR LUM; E FAL TAF RUD KER; F NAV SIB (512 sentences; word-level TPs .50 / .25 / .50 / .25 / .50, Table 4 p.20; the control is the baseline language, TP .33).

| Exp | Condition (experimental / matched control) | Presentation set (p.) | Class-level TP A->B..E->F (Table 2, p.10) |
|---|---|---|---|
| 1 | optional phrases S -> (P1)(P2)(P3), >= 2 phrases / optional control: any adjacent pair AB, BC, CD, DE, EF or AF optional | 96 sentences: 48 ABCDEF + 16 each ABCD, CDEF, ABEF / 48 identical ABCDEF + 48 four-word sentences, 8 per type CDEF, ABEF, ABCD (taken from the experimental set) and ADEF, ABCF, BCDE (new) (p.11) | 1, .8, 1, .8, 1 / .9 flat |
| 2 | repeated phrases: ABCDEF + AB, CD or EF repeated (different words, no word repeated) / repeated control: pairs AB, BC, CD, DE, EF, AF appended | 68: 34 canonical + 34 repeated (as equal as possible among the three types) / 34 canonical + 17 shared + 17 non-phrase pairs (p.17-18) | 1, .86, 1, .86, 1 / .92, .94, .92, .94, .93 |
| 2 | moved phrases: ABCDEF + five permutations of AB, CD, EF / moved control adds BCAFDE, AFDEBC, DEAFBC, DEBCAF | 80: 40 canonical + 8 per moved type / 40 identical canonical + 22 moved (from experimental) + 18 new (p.18-19) | 1, .6, 1, .6, 1 / .78 flat |
| 2 | class size variation: single sentence ABCDEF with Table 3 classes / baseline | 80 random sentences (p.19-20) | 1 flat (class level); word level Table 4 |
| 3 | all-combined: Table 3 classes, 2-4 phrases, each phrase at most twice, no word repeated; 86 sentence types, 233,536 sentences (Table 5, p.28) / all-combined control: phrasal and non-phrasal pairs optional/repeated/moved orthogonally | 74: 37 canonical + 37 other / the same 37 canonical + 37 altered (p.26-27) | 1, .56, 1, .52, 1 / .80, .83, .74, .77, .74 |
| 4 | all-combined 5% / its control | 39: only 2 canonical + the same 37 (p.30-31) | 1, .33, 1, .22, 1 / .67, .71, .58, .59, .47 |

Exposure (p.11-12, 20, 26, 31): the presentation set (sentences in one fixed random order, ISI 1.4-1.8 s) was looped 4 times = about 20 min per day on 5 consecutive days, so 20 passes in total. Tests on Day 1 (after 4 passes) and Day 5 (after 20 passes), after exposure that day. No pauses or prosodic cues.
Tests (p.12-13):
- **Sentence Test**: 30 forced-choice pairs. One member a novel canonical ABCDEF sentence (not in either presentation set); the other the same sentence with one word replaced by a word from another class (6 removed classes x 5 replacement classes = 30 wrong types). Same test for all conditions (Exp 2 fn 9, p.20: only the 15 words with identical class in all languages are used).
- **Phrase Test**: 18 forced-choice pairs of word pairs, 6 per phrase type (AB, CD, EF): the phrase (e.g. AB) vs a legal pair spanning a boundary (e.g. BC), instruction "more like a group or unit from the language". Item 1 is FAL SIB (right) vs SOT FAL (wrong) (p.35). The test was slightly altered for the class size and all-combined languages (fn 9, p.20); the exact items are in no available text (NOT VERIFIED).

### Human results (percent correct)

Verified in the text: Exp 1 Sentence Test opt > control, Day 1 t(30) = -1.69, p = .05, Day 5 t(30) = -1.99, p = .028 (p.13); Phrase Test Day 1 t(30) = -2.83, p = .004, Day 5 t(30) = -3.16, p = .0018 (p.14). Exp 2 Sentence Test: treatment F(1,92) = 5.85 (Day 1), 3.96 (Day 5), no treatment x condition interaction (p.20-21); Phrase Test: treatment F(1,92) = 9.58 (Day 1), 29.47 (Day 5); treatment x condition F(2,92) = 3.17, p = .047 (Day 1), 11.65 (Day 5); repeated and moved beat controls (Day 1 F = 10.10, 4.66; Day 5 F = 28.21, 20.08), class size did not (Day 1 F = .02, p = .89; Day 5 F = .50, p = .48); class size conditions showed no improvement Day 1 to Day 5 (p.23-24). Exp 3 Sentence Test no difference (Day 1 t(22) = .57, Day 5 t = .00; 81% correct on Day 5 in both, p.28); Phrase Test t(22) = 6.48 (Day 1), 7.35 (Day 5) (p.29). Exp 4 Sentence Test Day 1 t(18) = .16, Day 5 t(18) = 2.29, p = .035 (p.31); Phrase Test t(18) = 5.28, 8.41; the 5% control "did not score above chance" (p.32); controls above chance in all earlier experiments (p.24). Phrase Test frequency correlations: none significantly positive (Table 6, p.36).

**Bar heights: read from Figures 1-8** (rendered PDF pages at 130 dpi, logs/tn07_paper/png/; reading precision about +-1.5 percentage points; error bars not read). Figure 3/4 "Opt/Ctrl" bars repeat Exp 1.

| Test, day | Opt / ctrl | Rep / ctrl | Move / ctrl | Size / ctrl | Fig |
|---|---|---|---|---|---|
| Sentence D1 | 68.5 / 61.5 | 64 / 64.5 | 64 / 55.5 | 70.5 / 60 | 1, 3 |
| Sentence D5 | 86.5 / 78.5 | 76.5 / 74.5 | 77.5 / 69 | 82.5 / 76 | 1, 3 |
| Phrase D1 | 72.5 / 61 | 73.5 / 57.5 | 71.5 / 60.5 | 67.5 / 68 | 2, 4 |
| Phrase D5 | 89 / 78.5 | 87.5 / 62 | 87.5 / 66 | 69 / 72 | 2, 4 |

| Test, day | All-combined / control (Exp 3) | All-comb 5% / control (Exp 4) | Fig |
|---|---|---|---|
| Sentence D1 | 66 / 63 | 58.5 / 58 | 5, 7 |
| Sentence D5 | 81 / 81 (text: 81%) | 77 / 66.5 | 5, 7 |
| Phrase D1 | 86 / 55 | 78.5 / 52 | 6, 8 |
| Phrase D5 | 91 / 65.5 | 89.5 / 53 | 6, 8 |

Signature effects: (i) Phrase Test advantage of the experimental language over its flat-TP control wherever class-level TP peaks within and dips between phrases (optional, repeated, moved, all-combined, all-combined 5%); (ii) **no advantage for class size variation, where the dips exist only between words and not between classes**, and no Day 1 to Day 5 improvement there; (iii) the combined languages give the largest phrase effect, and with only 5% canonical sentences the Sentence Test advantage appears (Day 5) because word order has to be learned through phrases, with the 5% control at chance on the Phrase Test; (iv) a smaller Sentence Test advantage in Exp 1-2, none in Exp 3.

## 2. Simulation procedure (1:1 with the human procedure; deviations in section 6)

- One simulated participant per human participant: N per cell = 16 (Exp 1, 2 cells), Exp 2 cells 16, 16, 16, 16, 17, 17 (rep, repc, mov, movc, cls, clsc; sums to 98), 12 + 12 (Exp 3), 10 + 10 (Exp 4). Total 174 participants per arm.
- Materials (psych_tn07.py `build_sets`): presentation sets built exactly as the paper describes (sentence counts, type counts, overlap between experimental and control sets, no word repeated in a sentence, words random within class). The paper's own random sentence draws are not available, so one fixed random draw (design seed per experiment) replaces them; as in the human study every participant of a condition hears the same sentences in the same order, looped. For the all-combined languages the 37 non-canonical class structures (experimental and control separately) are chosen by hill climbing so that the class-level TPs of the 37 + 37 and 2 + 37 sentence sets reproduce Table 2's four printed rows to within about .02 (a materials constraint, no model involved; the design check prints the achieved values).
- Exposure: sentences one learn_buf() call each (at most 8 tokens, no buffer cuts, true boundaries both ends); Days 1-5 = 4 passes of the fixed order per day; **the same learner is tested after pass 4 (Day 1) and after pass 20 (Day 5)** (tests are frozen: scoring asserts that the record count is unchanged). Continuous incremental learning; one learner per participant; seed = 20000 + 100 x condition index + participant index (identical seeds for the full and concepts-off arms).
- Tests (psych_tn07.py `build_tests`): same 30-pair Sentence Test for all conditions (15 common words, wrong sentence has a word of another class at the removed position, correct sentence not in any presentation set); Phrase Test of 18 pairs, 6 per phrase type, wrong pair shares one word with the phrase (AB vs BC; CD vs BC for 3 items and vs DE for 3; EF vs DE), every pair attested at least once in every presentation set of its family. Family 1 (18 words) for Exp 1 and Exp 2 except class size, including the printed Item 1; family 2 (15 common words, valid in both assignments) for class size, class size control and Exps 3-4 (this replaces the unavailable altered test). Items fixed across participants (design seed 1999). Pairs in a 2-pair item: first member the right answer in the data, so accuracy is symmetric (the model has no response bias).

## 3. Test score and mapping to percent correct

**Primary familiarity score: parse log-score per token, logZ / n tokens, of the test string parsed alone with learning off** (same readout as psych_agl/rna13b/s01). Sentence Test: logZ/6 of the correct vs the altered 6-word sentence (same length). Phrase Test: logZ/2 of the 2-word phrase vs the 2-word spanning pair (the same readout psych_s01 uses for its Fragment Test, which is the same forced choice of a phrasal vs a boundary-spanning fragment). Justification, written a priori: a 2-token string is parsed with true boundaries both sides, so a stored phrase chunk or a concept read that makes the pair predictable raises logZ per token, while a spanning pair has no such chunk; the readout needs no extra assumption. Forced choice: the member with the higher score is chosen; a tie counts 0.5. **Accuracy per participant = proportion of items chosen correctly** (Phrase Test: phrasal pair; Sentence Test: the correct sentence). Absolute accuracies are compared with the human bars descriptively (model has no binary-grouping bias; humans exceed chance in controls); criteria use experimental-minus-control differences, as the paper does.

Secondary (reported, never used for criteria): span_w (mean stored weight of sub-spans of length >= 2).

**Chunk-free baselines (descriptive, with zero concept or chunk machinery; deterministic given the sentences):**
- word-bigram forward TP: for a string, the mean of c(ab)/c(a.) over its internal bigrams, counted over the same exposure (sentence edges count as `#`);
- oracle class-level forward TP: the same with words replaced by their classes (uses the true class labels; it is the paper's hypothesis that learners compute these).
Both are applied to the same pairs, same criteria. The class-level TP is by construction flat for class size variation; the word-level TP is not.

## 4. Removal control and comparison

- **Concepts off** (concepts_off + concepts_off_parse, as in psych_segment / rna13b), same stimuli, same seeds, same logZ score. The concept mechanism predicts that class-level statistics need concepts: with concepts off the learner sees only word-level statistics, where the class size language has a dip (word-level TP .50 -> .25) that the paper's humans do not use.
- Word-bigram and class-level TP baselines (section 3) are reported on every criterion. A criterion also met by a baseline is flagged (not evidence for concepts or chunks).

## 5. Pre-registered criteria

Statistics: group = N simulated participants; experimental vs control: one-sided Welch t on per-participant accuracy; "present" = p < .05 AND difference >= 0.04 (4 percentage points; the smallest human significant difference in the verified table of effects is about 8 points); paired tests over participants for Day 1 vs Day 5; "difference of differences" by bootstrap over participants (10,000 resamples, one-sided). Deterministic baselines (zero variance) use the convention p = 0 if the difference is positive, else 1.

- **E1-P** PASS iff Exp 1 Phrase Test opt > optc present on Day 1 and on Day 5. **E1-S** PASS iff Sentence Test opt > optc present on Day 5 (Day 1 is marginal in the paper, p = .05, reported only). **E1-D** PASS iff Exp 1 opt Phrase Test Day 5 > Day 1 (paired p < .05).
- **E2-P-rep, E2-P-mov** PASS iff the Phrase Test effect is present on Day 1 and Day 5 for repeated / moved.
- **E2-P-size** (class-level signature) PASS iff the class size effect is NOT present on Day 1 and NOT present on Day 5, AND the Day 5 class size difference is < 0.5 x the mean of the Day 5 repeated and moved differences. (A negative difference counts as not present.)
- **E2-S** PASS iff the pooled Day 5 Sentence Test advantage over the three Exp 2 pairs (mean of experimental minus mean of control accuracy, Welch over the 49 vs 49 participants) is positive with p < .05 (human p = .049, weak). **E2-D** PASS iff neither class size group improves Day 1 to Day 5 (paired one-sided p >= .05 for both).
- **E3-P** PASS iff Exp 3 Phrase Test effect present on Days 1 and 5. **E3-S** PASS iff the Sentence Test shows no advantage (one-sided p >= .05, or difference < .04) on Day 1 and Day 5. **E3-X** PASS iff the Day 1 Phrase effect of Exp 3 > Exp 1 (bootstrap difference of differences p < .05; human 31 vs 11.5 points).
- **E4-P** PASS iff Exp 4 Phrase Test effect present on Days 1 and 5. **E4-S** PASS iff the Sentence Test effect is not present on Day 1 and present on Day 5. **E4-C** PASS iff the 5% control's Phrase Test accuracy is not above chance (one-sided one-sample t vs .5, p >= .05) on Day 1 and Day 5. **E4-X** PASS iff the Day 5 Sentence effect of Exp 4 > Exp 3 (bootstrap p < .05; human 10.5 vs 0 points).
- **M1 (concepts needed for the class-level signature)** PASS iff, with concepts off, the class size Phrase effect (Day 5) is present AND exceeds the full-model class size effect (bootstrap difference of differences, p < .05). **Amendment written before the full run (after the pipeline smoke, which showed that the concepts-off arm returns a constant logZ, i.e. all ties, exactly as already documented for psych_rna13):** M1 is scored with the secondary span_w score for BOTH arms (span_w is the only readout the concepts-off arm has); the logZ version of M1 is also printed and fails by construction. The primary criteria E1-E4 are scored on logZ for the full arm only. span_w choice rule: higher stored mean sub-span weight is chosen; ties 0.5. **M2** (descriptive, not a pass/fail claim): E1-P, E2-P-rep, E2-P-mov, E3-P, E4-P and E2-P-size evaluated for the concepts-off arm, and for each baseline.
- A criterion that fails is reported as FAIL; criteria and scores are not revised after seeing results; post hoc analyses are labelled as such. Exp 5 does not exist; no other paper experiments are run.

## 6. Deviations and assumptions

1. The paper's actual random sentence draws, the Phrase Test items, the exact Sentence Test items and the altered Phrase Test (class size / all-combined) are not in the available text; they are regenerated by the stated rules with fixed design seeds. One draw per condition, as the humans had one presentation set per condition; results therefore carry the idiosyncrasy of one draw (not varied here; a different draw would be a post hoc robustness check).
2. Phrase Test construction rule (wrong pair shares one word with the right pair, attested in every set of its family, AB/BC, CD/BC or DE, EF/DE) is inferred from Item 1 (p.35) and the text (p.12); the real balance of spanning pairs is NOT VERIFIED.
3. Exp 2 per-cell N (98 over six cells) and all-combined Table 5's 86 sentence types (my enumeration of 2-4 phrases with each phrase at most twice gives 86 non-canonical + 1 canonical = 87) are NOT VERIFIED.
4. Auditory presentation, ISI, 20-min sessions, Day 2-4 listening-only sessions are modelled only as passes (4 per day). Human memory loss between days is not modelled.
5. The model has no response bias or binary-grouping bias (paper p.24: control groups above chance): absolute accuracy in controls is not comparable, the criteria use differences.
6. Frequency of right vs wrong Phrase Test pairs differs by condition as in the paper (frequency covaries with TP; p.34-36). The design check prints the mean counts; the word-bigram TP baseline captures any pure frequency/TP explanation.
7. Human bar values are read from figures (+-1.5 points) and are used only descriptively; criteria use directions and the verified significance tests.

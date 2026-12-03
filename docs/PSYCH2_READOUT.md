# PSYCH2 readout re-registration: paper-1 stored-chunk score (span_w) becomes primary

Written 2026-12-02 (file mtime is the timestamp), BEFORE any span_w-primary summary of the four new studies was computed, and before this agent opened any per-participant span_w value. Scripts: experiments/v3/psych2_readout_summary.py (written after this file). Output: experiments/v3/results/psych2_readout/summary.txt.

## 1. Decision and reason

User decision, 2026-12-02: "Re-register on paper-1 score". The four new psych simulations (Reeder, Newport & Aslin 2013 corrected materials = psych_rna13b; Gomez & Gerken 1999 = psych_gg99; Saffran 2001 = psych_s01; Thompson & Newport 2007 = psych_tn07) registered parse logZ/token as the PRIMARY familiarity readout. Paper 1's suite (experiments/v3/psych_segment.py: S(x) = stored span weight; experiments/v3/psych_agl.py: primary "span_w") used the stored-chunk score. The reason for the change is consistency with paper 1's registered readout. This inconsistency was discovered after the logZ results were seen: the logZ primaries were chosen a priori (see each protocol), but the switch to span_w is made post hoc, with the logZ outcomes known. Readers must weigh the span_w verdicts accordingly. The logZ results stay reported as the originally registered primary (in every protocol and in each study's summary.txt, unchanged), and the new summary prints both verdicts side by side.

Numbers already seen post hoc (not new): each study's existing summary.txt (psych_rna13b, psych_gg99, psych_s01, psych_tn07) already prints span_w rows as a secondary score for the full and conceptsoff arms; the GG99 summary additionally states post hoc that span_w passes in all three experiments in both arms with identical outcome; TN07 M1 was registered (amendment before the full run, docs/TN07_PROTOCOL.md section 5) on span_w for both arms, and its result is printed in that summary. These existing printouts are "already seen post hoc". This agent has not read their span_w values; no span_w verdict below was known to it when this file was written.

## 2. Score definition (copied from psych_agl.py docstring and code, line 15 and ~147)

For a test string with tokens t_1..t_n (n >= 2 in every study): the sub-span set is all contiguous token tuples t[i:j] with 0 <= i, i+2 <= j <= n (every sub-span of length >= 2, including the whole string). span_w(string) = (1 / |sub-spans|) * sum over sub-spans x of L.S(x), where L.S(x) = psych_segment.Trellis3Seg.S = the stored posterior weight span_w[tuple(x)], summed over the composite records (length >= 2, words excluded) of every learn_buf() call, and 0.0 for any sub-span never stored (unseen sub-spans count as 0). The score is read from the learner frozen at test time; higher = more familiar.

Forced choice (S01 Rule/Fragment tests, TN07 Sentence/Phrase tests): choose the member with the higher span_w; exact tie = 0.5 correct. GG99: infant "prefers grammatical" iff F_G > F_U (mean span_w over the 10 grammatical vs 10 ungrammatical strings), as registered k counts only strict F_G > F_U (ties are not counted as preferences; ties are reported). RNA13b rating mapping: per participant the 54 span_w scores are min-max scaled to 1-5 exactly as for logZ (affine; a constant-score participant maps to 3.0). The word-bigram TP baselines are score-independent and unchanged.

## 3. Criteria reused unchanged except the score

Every criterion of docs/RNA13_PROTOCOL.md section 5 (E1-E4, M1, M2), docs/GG99_PROTOCOL.md section 6 (GG1-GG3, C1, TP flag), docs/S01_PROTOCOL.md section 3 (S1-S5, M1, M2) and docs/TN07_PROTOCOL.md section 5 (E1-P ... E4-X, M1, M2) is applied with the same thresholds, tests (paired / Welch / bootstrap with Random(7), 10,000 resamples), N, seeds, effect-size minimums (0.5 scaled points; 4 points) and conventions for zero-variance groups. Only the primary score changes from logZ to span_w. Criteria and scores are not revised after seeing results; post hoc analyses are labelled.

## 4. Removal controls

- Concepts-off arm (concepts_off + concepts_off_parse) scored with span_w, same stimuli and seeds. Concepts-off span_w is identical in construction to full-arm span_w (same score code, same sub-span set, same learn_buf stream); only the learner differs. Where a protocol already scored its removal criterion on span_w for both arms (GG99 C1; TN07 M1 amendment) the removal verdict is therefore numerically unchanged. RNA13b M1/M2 (gap(conceptsoff) > gap(full)) and S01 M1/M2 (RT2/RT1 full > conceptsoff) are newly evaluated on span_w; under logZ the concepts-off arm returned a constant score, so those controls had no readout.
- Caveat registered now: span_w is 0 for any string whose sub-spans were never stored, so it cannot express generalization to unstored token strings; a PASS on a novel-string criterion under span_w can only come from shared stored sub-spans.
- TP baselines (word-bigram; oracle class-level for TN07) are evaluated with the same criteria; a criterion also met by a baseline is flagged as not evidence for chunks or concepts.

## 5. What is reported

experiments/v3/results/psych2_readout/summary.txt: per study, the criteria table with span_w PASS/FAIL next to the originally registered logZ PASS/FAIL, human and model numbers, and the removal-control reading; plus one overview table across the four studies and paper 1's P2 (segmentation) and P4 (AGL) verdicts read from their existing summaries (not re-run). Whether the stored per-participant JSONs already hold span_w computed exactly as defined here is checked in docs-free form by reading each script (Step 2) and reported in the summary header.

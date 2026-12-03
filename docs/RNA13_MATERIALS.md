# RNA13 materials as printed in the paper (Reeder, Newport & Aslin 2013, Cognitive Psychology 66:30-54)

Written 2026-12-02. Source: logs/rna13_paper/q3.pdf (copy; gitignored). Table 1 (journal p. 35, PDF page index 6) and Table 2 (journal p. 36,
PDF index 7) were read off rendered page images (logs/rna13_paper/png/), because the text layer scrambles the columns.
Used by experiments/v3/psych_rna13b.py. Supersedes the "Latin-square" materials of psych_rna13.py (RNA13_PROTOCOL section 6, item 1).

## Table 1 (p. 35): word-to-category assignment (order = order printed in each cell)

| | Q | A | X | B | R |
|---|---|---|---|---|---|
| Language 1 | spad, klidum | flairb, daffin, glim | tomber, zub, lapal | fluggit, mawg, bleggin | gentif, frag |
| Language 2 | frag, daffin | gentif, mawg, klidum | spad, fluggit, bleggin | zub, tomber, glim | lapal, flairb |

13 words; same words in both languages (p. 35).

## Table 2 (p. 36): AXB strings; star = shown in Exp 1 (18), cross = Exp 2 (9), circle = Exp 3 and 4 (9)

| X1 | | X2 | | X3 | |
|---|---|---|---|---|---|
| A1X1B1 | star | A1X2B1 | - | A1X3B1 | star, cross, circle |
| A1X1B2 | - | A1X2B2 | star, cross | A1X3B2 | star, circle |
| A1X1B3 | star, cross, circle | A1X2B3 | star | A1X3B3 | - |
| A2X1B1 | - | A2X2B1 | star, cross, circle | A2X3B1 | star |
| A2X1B2 | star, cross, circle | A2X2B2 | star | A2X3B2 | - |
| A2X1B3 | star, circle | A2X2B3 | - | A2X3B3 | star, cross |
| A3X1B1 | star, cross | A3X2B1 | star, circle | A3X3B1 | - |
| A3X1B2 | star | A3X2B2 | - | A3X3B2 | star, cross, circle |
| A3X1B3 | - | A3X2B3 | star, cross, circle | A3X3B3 | star |

Checks: 18 stars (6 per X; each A_B frame in exactly 2 stars: "heard each of the nine frames 32 times" = 2 types x 4 forms x 4 passes, p. 36).
The 9 crosses form a Latin square (every X with every A and every B, each frame once, "16 times", p. 39). The 9 circles contain each of the nine
A_B frames exactly once ("16 times", p. 40) and each X with two A and two B: X1 A{1,2} B{2,3}; X2 A{2,3} B{1,3}; X3 A{1,3} B{1,2}.
Cross and circle sets are subsets of the star set. The 9 unmarked cells of the star set are the Exp 1 withheld strings.

## Ambiguities and choices

1. **Text vs table for the Exp 3 B-sets (p. 40).** The prose says X1 B1,B2; X2 B2,B3; X3 B1,B3. Table 2's circles give X1 B2,B3; X2 B1,B3; X3 B1,B2.
   The A-sets agree. I follow Table 2 (the registered source). The structure (each X lacks one A and one B; frames all distinct) is the same.
2. Index order within a category (A1 = first word listed, etc.) is assumed to be the printed order; the paper does not say.
3. **Exp 1 familiar test strings:** 9 of the 18 shown strings; which 9 is in the Supplementary (unavailable). Choice: the 9 Exp 2 (cross) strings.
4. **Exp 2 novel subsets (p. 39):** "18 grammatical novel test strings ... half of the participants in each language tested on one subset of nine".
   The partition is not given. Choice: subset 0 = the 9 unseen strings with (a+x+b) mod 3 = 0, subset 1 = those with mod 3 = 1 (0-indexed); the
   second equals the Exp 1 withheld set. Participants alternate subsets within each language (4 per language x subset).
5. **Exp 3/4 novel test strings (9 of the unseen 18, p. 40-41):** the prose names "heard 2 bigram" and "heard 1 bigram" types (means 3.62, 3.41) but not which strings.
   Choice, per X: the one unseen string whose A and B were both heard with X (2-bigram), plus one string with the unheard A and a heard B (the smaller-index
   heard B), plus one with a heard A (the larger-index) and the unheard B (1-bigram each). Strings with both A and B unheard are not used.
6. **Ungrammatical items (p. 37):** 9 AXA/BXB strings per test half, different between halves, no repeated tokens; the items are in the Supplementary
   (unavailable). Choice (18 strings): for each X_x and j = 0..2, A_j X_x A_{j+1} and B_j X_x B_{j+1} (mod 3); first half: AXA(j=x), BXB(j=x), AXA(j=x+1);
   second half: BXB(j=x+1), AXA(j=x+2), BXB(j=x+2), over x. Footnote 2 (p. 37): AAB/ABB items were piloted and rated no differently; not used.
7. **Q/R flankers (p. 36):** each X is seen with all Q and R words, and Q-A / B-R bigrams are "controlled". Exact allocation not printed. Choice: within each A the
   types alternate between the two Q words, and within each B between the two R words (flank_assign in psych_rna13b.py); asserted: every X with both Q and R,
   every A with both Q, every B with both R, each frame equally often. Exact Q-A / B-R bigram frequencies are not matched to the Supplementary.
8. Test: 9 familiar + 9 novel strings presented in both halves (each twice) + 9 + 9 different ungrammatical strings (p. 37) = 54 trials. The frozen learner scores a
   repeated string identically, so the second presentation reuses the first score (duplicates are kept in the JSON so means weight as in the paper).
9. Exposure: 4 passes (12 in Exp 4), pseudo-random order, per-participant reshuffle (unchanged from psych_rna13). Language assignment: Exp 1 8 + 9, others alternate (unchanged).

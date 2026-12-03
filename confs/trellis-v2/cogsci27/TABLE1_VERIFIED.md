# Table 1 verification (CogSci 2027 outline, section 4)

Checked 2026-12-03, read-only. Sources: docs/*_PROTOCOL.md, docs/PSYCH2_CANDIDATES.md, experiments/v3/results/psych2_readout/summary.txt (PS2),
experiments/v3/results/psych_segment/SUMMARY.txt (SEG), psych_agl/SUMMARY.txt (AGL), psych_digits/P3g-held_SUMMARY.md (P3G),
psych_tn07/summary.txt (TN), chess_cs1973_exact/*.json (CHESS, recomputed from the JSON with python -I), confs/trellis-v2/paper/main.tex (M) and supplement.tex (S).
Status labels: VERIFIED = printed in a source text/table (or arithmetic on printed values); FIGURE-READ = read or digitised from a figure; NOT VERIFIED = no source found;
MISMATCH = outline value differs from the source.

## (a) Corrected Table 1

Model column = span_w (primary readout) unless stated. "k/16" = simulated infants preferring the grammatical string.

| Study | Signature | Human | TRELLIS (span_w) | Concepts off | TP | Verdict |
|---|---|---|---|---|---|---|
| Chase & Simon 1973 chess recall (P1) | first-trial recall rises with skill/experience; random boards show no skill gain | middle game B/A/M about 4/8/16, end game about 4/7/8 pieces (text, "about"); random boards est. 3.0/2.5/2.0, falling with skill (estimated from graph) | K=7 slots: middle 16.7, end 9.1 at 16,000 positions (2 seeds; 12.9 and 7.4 at 4,000, 3 seeds). Random boards are not flat: 4.2, 5.5, 6.0 at B/A/M experience, about 6.2-6.5 at 16,000 | recall 0.0 (by construction); chunks off 7.0 / 6.9 (4,000) | n/a (no baseline run) | ordering with experience replicates; values reach the master only at 4x the pre-set master experience; random-board trend has the wrong sign (paper 1: "ordering yes, values partly") |
| Saffran, Aslin & Newport 1996 infants; Frank et al. 2010 adults (P2) | Frank: accuracy falls with sentence length, rises with exposure, falls with vocabulary size; infants: words differ from foils | Frank betas 2.31 to .45 (Exp 1), .08 to 1.33 (Exp 2), 2.12 to .39 (Exp 3); infants 12 of 16 listen longer to the novel foil (SAN96b), proportion better .06 | Pearson r with human condition means .93 (Exp 1), .90 (Exp 2), -.96 (Exp 3, wrong sign); words more familiar in 16/16 simulated infants in both infant experiments | r .77 / .63 / -.99 | r .76 / .75 / -.94 | two of three Frank experiments; Exp 3 wrong sign for every arm including TP (paper 1: "two of three") |
| Chase & Ericsson / Richman, Staszewski & Simon digit span (P3) | span grows from 7-9 digits with practice | DD: 7-9 digits at the start, about 80 by session ~500, 104 at session 865 | 16.6 at session 865 (3 held-out seeds, EPAM IV storage rule); first span >= 80 never reached | 16.0 at 865 (random-label control, no concepts-off arm); prior off 15.4 | n/a | partial: 4-digit groups err more and prior helps early; span far below DD |
| Knowlton & Squire 1996 AGL (P4) | endorsement rises with grammaticality and with chunk strength | grammatical minus nongrammatical +22.0 points; high minus low chunk strength +14.4 | G-NG +1.4; H-L +32.6 | G-NG 0.0 | G-NG +50.0 | negative: no grammaticality effect beyond chunk strength |
| Gomez & Gerken 1999 Exps 1-3 | 12-month-olds look longer to grammatical strings | grammatical vs ungrammatical looking time 6.71 vs 4.61 s, 8.00 vs 5.99 s, 8.82 vs 6.45 s; 10, 12, 13 of 16 infants longer to grammatical | 16/16 in each experiment (diff +1.08, +1.56, +2.94) | 16/16 in each (+0.85, +1.52, +2.52) | 16/16 in each (+0.18, +0.32, +0.50) | replicates direction; word-pair statistics and concepts off suffice |
| Saffran 2001 Exps 1-2 | adults learn class-level rules and phrase fragments above chance; children show the pattern more weakly | adults above control on all three tests (RT1 16.06, RT2 17.03, Fragment 14.35 of 24; chance 12); children above chance (14.0 / 14.7 / 13.6, figure-read) | 1/4 adult criteria (above chance and control on all tests); RT1 15.00, RT2 12.76, Fragment 15.97; child criterion passes | 2/4 adult criteria (S1, S3) | 2/4 (S1, S4) | mostly fails: class-level rules (S2), phrase fragments over boundary fragments (S3), and rule tests easier than fragment test (S4) fail |
| Thompson & Newport 2007 Exps 1-4 | phrase test favors languages with TP dips between phrases; class-size variation gives no phrase advantage | bar heights read from figures (+-1.5): class-size phrase effect -0.5 (Day 1), -3.0 (Day 5); optional +11.5, repeated +16.0 (Day 1) | 11/15 criteria; class-size phrase effect +0.0 (Day 1 and 5) | 10/15; class-size effect -1.3 | word TP 8/15 and predicts a +61.1 class-size effect; oracle class TP 10/15 | replicates most; class-size null reproduced, which word TP does not |
| Reeder, Newport & Aslin 2013 Exps 1-4 | novel = familiar with full overlap; gap opens with partial overlap and grows with exposure | R = (familiar-novel)/(familiar-ungrammatical): .07, .09, .33, .28 (means VERIFIED; R derived; protocol prints .08 / .09 / .33 / .27) | R .34, .53, .81, .80; fails E1, E2, E4, passes E3 (logZ: R about 0 everywhere) | R .39, .56, .81, .81; passes no criterion | R 0.00, 0.00, .71, .71; passes E1-E3, fails E4 | fails; model gap too large with full overlap and does not track exposure |

## (b) Per-number provenance

Format: item | outline value | correct value | source | status.

### P1 chess
1. Human master middle game | 16 | about 16 | docs/CS1973_PROTOCOL.md:217, p.59-61 (text; figures not read) | VERIFIED (approximate)
2. Human master end game | 8 | about 8 | CS1973_PROTOCOL.md:218 | VERIFIED (approximate)
3. Human beginner/class A middle | not in outline | about 4 / about 8 | CS1973_PROTOCOL.md:217 | VERIFIED (approximate)
4. Human random boards | "random flat" | est. 3.0/2.5/2.0 across B/A/M, falls with skill; text says "no relation" with skill; numbers from GS96a Table 1 p.20 "estimated from graph" | CS1973_PROTOCOL.md:221 | FIGURE-READ (estimated)
5. Model middle at 16k, K=7 | 16.7 | 16.73 (seeds 13/17: 17.2, 16.26) | CHESS cs73L_s13/s17 points[16000].memory["K=7"].middle["trial 1 correct"]; S supplement.tex:657; M main.tex:842 | VERIFIED (2 seeds, not 3)
6. Model end at 16k, K=7 | 9.1 | 9.07 (9.1, 9.04) | CHESS same, `end` | VERIFIED
7. "at 16k positions" | 16k | 16,000 positions, which is 4x the 4,000 fixed for the master | M main.tex:842 | VERIFIED; disclose
8. Model random | "random flat" | NOT flat: K=7 4.2 / 5.5 / 6.0 over three experience levels (M main.tex:848); at 16k random middle 6.2, random end 6.45 (CHESS) | MISMATCH (outline "random flat"; correct: low but rising, humans fall)
9. Model 4,000 middle / end (3 seeds) | not in outline | 12.91 / 7.38 (S tab:chess-abl 12.9 / 7.4) | CHESS cs73x_s13/17/19 | VERIFIED
10. Concepts off recall | blank | 0.0 on all four cells, "by construction" (r228-csleaf); chunks off 6.98 / 6.89 (r228-csoff) | supplement.tex:636-645 tab:chess-abl | VERIFIED
11. TP | blank | none run | PLAN_PSYCH.md:36 lists no TP baseline for P1 | n/a (missing)

### P2 segmentation
12. Frank human betas Exp 1 (8 conditions) | "Frank r targets" | 2.31, 1.56, 1.64, 1.39, 1.32, 1.31, .86, .45 | docs/SAN96_PROTOCOL.md:267 (FGGT10 p.4) | VERIFIED
13. Frank betas Exp 2 | | .082, .39, .75, .76, 1.03, 1.33 (order of last four presumed) | SAN96_PROTOCOL.md:154-155, 268 | VERIFIED (order presumed)
14. Frank betas Exp 3 | | 2.12, 1.77, 1.17, .84, .39 | SAN96_PROTOCOL.md:269 (FGGT10 pp.5-6) | VERIFIED
15. Frank condition means (% correct) used for r | | Exp 1 87.2 ... 60.3; Exp 2 57.2 ... 80.0; Exp 3 87.4 ... 65.0 | SAN96_PROTOCOL.md:287-301 "digitised, approximate" (line 3 and 272-273 say Figure 1 has no printed numbers) | FIGURE-READ
16. Human published model r (TP .84/.43/-.99; lexical .94/.89/-.98) | "Frank r targets" is not a number | as listed | SAN96_PROTOCOL.md:180-186 (FGGT10 p.10; Exp 3 confirmed FAM11 p.625) | VERIFIED; outline cell MISMATCH (vague). Note our TP r (.76/.75/-.94) differs from published TP r
17. Infants 12 of 16 listen longer to novel foil | | 12/16, t(15)=2.8 | SAN96_PROTOCOL.md:82 (SAN96b p.378-379, secondary precursor; Science paper not obtained) | VERIFIED (secondary source)
18. Infant "proportion better" .06 | | .06 = 0.83/(6.77+7.60) | SAN96_PROTOCOL.md:68 (FAM11 p.622 fn 5) | VERIFIED (secondary, arithmetic)
19. Model r Exp 1 / 2 / 3 | .93 / .90 / wrong sign | .93 / .90 / -.96 (Pearson) | SEG; PS2 summary.txt last section; M main.tex:~1080 | VERIFIED
20. TP r | .76 / .75 | .76 / .75 / -.94 | SEG correlation block | VERIFIED
21. Concepts-off r | blank | .77 / .63 / -.99 | SEG | VERIFIED
22. Infants 16/16 | not in outline | 16 of 16 words more familiar, both infant experiments | SEG | VERIFIED

### P3 digit span
23. Human final span | "80+" | 104 at ~865 sessions (about 80 by ~500, start 7-9) | docs/CE1981_PROTOCOL.md:33, 59-60 (RSS95 pp.306, 316, 318; ESC93 p.972) | VERIFIED text; outline MISMATCH ("80+" understates; paper 1 states 80 and 104)
24. Model 16.6 at session 865, held-out seeds | 16.6 | 16.6 [15.1-19.3], 3 seeds | P3G table; PLAN_PSYCH.md P3g-held | VERIFIED
25. Max block span / first span >= 80 | | 20.0; never | P3G | VERIFIED
26. Concepts off | blank | no conceptsoff arm in P3g-held; random-label control 16.0 [15.5-16.3]; prior off 15.4; main.tex:~1150 says "16.0" | P3G | VERIFIED (control, not removal)
27. TP | blank | none | | n/a (missing)
28. Superseded: P3f 99.1 at 865 | | withdrawn after Opus review (storage 3x EPAM; no held-out seeds) | PLAN_PSYCH.md "Adversarial review of P3f" | do NOT cite

### P4 AGL
29. Human G-NG | +22 | +22.0 (63.5 vs 41.5) | docs/AGL_PROTOCOL.md:106-122 (KS96 Table 3 p.173) | VERIFIED
30. Human H-L | not in outline | 14.4 (arithmetic of cells 64.6, 62.5, 54.9, 28.1) | AGL_PROTOCOL.md:112-115 | VERIFIED
31. Model G-NG | +1.4 | +1.4 (H -10.4, L +13.2); H-L 32.6 | AGL | VERIFIED
32. Concepts off | blank | 0.0 | AGL [conceptsoff] | VERIFIED
33. TP | blank | +50.0 (r with human cells .803) | AGL [tp] | VERIFIED

### GG99
34. Human 10, 12, 13 of 16 | 10, 12, 13 | 10/16, 12/16, 13/16 | docs/GG99_PROTOCOL.md:41, 46, 61 (journal p.119, 122, 126) | VERIFIED
35. Human looking times | not in outline | 6.71/4.61, 8.00/5.99, 8.82/6.45 s | GG99_PROTOCOL.md:41, 46, 61 | VERIFIED
36. Model 16/16 each | 16/16 | k=16/16 in Exps 1-3 (diff +1.083, +1.559, +2.935) | PS2 GG99 block | VERIFIED
37. Concepts off | blank | 16/16 each (+0.855, +1.522, +2.516) | PS2 | VERIFIED
38. TP | blank | 16/16 each (+0.181, +0.321, +0.501) | PS2 | VERIFIED
39. Readout caveat | | logZ (originally registered) fails Exp 1 (k=0/16) and Exp 3; switch to span_w is post hoc | PS2 header | disclose

### S01
40. Human adult means RT1 / RT2 / Fragment | "above chance" | 16.06 / 17.03 / 14.35 of 24 (sums of Tables 4-5) | docs/S01_PROTOCOL.md:18 (p.500-502) | VERIFIED
41. Adult above control | | t(43)=3.33, 5.79, 2.96 | S01_PROTOCOL.md:17 (p.500) | VERIFIED
42. Adult control means 13.1 / 12.0 / 11.8 | | as listed | S01_PROTOCOL.md:18 (Figure 1) | FIGURE-READ
43. Children above chance | | t(25)=4.03, 4.91, 2.49 | S01_PROTOCOL.md:22 (p.505-506) | VERIFIED
44. Child means 14.0 / 14.7 / 13.6 | | as listed | S01_PROTOCOL.md:22 (Figure 2) | FIGURE-READ
45. Model 1/4 adult criteria | 1/4 | S1 PASS, S2, S3, S4 FAIL; S5 (children) PASS | PS2 S01 | VERIFIED
46. Model scores | | RT1 15.00, RT2 12.76, Fragment 15.97 | PS2 | VERIFIED
47. Concepts off | blank | S1, S3 pass (2/4); RT1 17.00, RT2 15.00, Fragment 16.52 | PS2 | VERIFIED
48. TP | blank | S1, S4 pass (2/4) | PS2 | VERIFIED
49. Caveat | | span_w control arm is an untrained learner that scores all ties; logZ_tok passes S2 and S4 (2/4) | PS2 | disclose

### TN07
50. Human figure values | "figure reads" | all bar heights +-1.5 points (Figures 1-8) | docs/TN07_PROTOCOL.md:33-45, 95 | FIGURE-READ
51. Human class-size phrase effect | blank | 67.5 vs 68 (D1, -0.5), 69 vs 72 (D5, -3.0) | TN07_PROTOCOL.md:39-40 | FIGURE-READ
52. Human optional / repeated phrase effect D1 | | +11.5 / +16.0 | TN07_PROTOCOL.md:39 | FIGURE-READ
53. Human significance tests (class size null F(1,92)=0.xx; optional t(30) = -2.83, -3.16) | | as in PSYCH2_CANDIDATES.md:57 (text, truncated in my read) | docs/PSYCH2_CANDIDATES.md:57 | VERIFIED (text), not rechecked against paper
54. Per-cell N Exp 2, Phrase Test item construction | | group sizes not known | TN07_PROTOCOL.md:10, 90-91 | NOT VERIFIED (not used in table)
55. Model 11/15 | 11/15 | 1/3 + 4/5 + 6/7 = 11/15 | PS2 OVERVIEW | VERIFIED
56. Class-size model effect | 0.0 | +0.0 (D1, D5), p=0.5 | PS2 TN07 cls | VERIFIED
57. Word TP class-size effect | +61 | +61.1 (D1 and D5) | TN summary.txt:129-130 (word-bigram TP block) | VERIFIED
58. Concepts off 10/15 and class-size -1.3 | blank | 10/15; M1 FAIL (diff -1.3, p=.627): the null does not need concepts | PS2 | VERIFIED
59. Word TP 8/15; oracle class TP 10/15 | blank | TP list in PS2 has 8; class TP 10 counted from the criteria lines | PS2 | VERIFIED (class TP counted by me)

### RNA13
60. Human means Exp 1-4 (familiar / novel / ungrammatical) | not in outline | 3.78/3.69/2.58; 3.54/3.47/2.74; 3.79/3.48/2.85; 4.01/3.458/2.014 | docs/RNA13_PROTOCOL.md:14-17; PSYCH2_CANDIDATES.md:34 (journal p.38-42) | VERIFIED
61. Human R Exp 1-4 | .07 / .09 then .33 / .28 | PS2: .07/.09/.33/.28; RNA13_PROTOCOL.md:42 prints .08/.09/.33/.27 | derived from means | MISMATCH (rounding, +-.01); pick one and state "computed from group means"
62. Model R full | .34 / .53 then .81 / .80 | .34/.53/.81/.80 | PS2 RNA13b | VERIFIED
63. logZ R about 0 | ~0 | -.01, .00, -.01, -.03 | PS2 | VERIFIED
64. Fails E1, E2, E4 | | E1, E2, E4 FAIL; E3 PASS (span_w) | PS2 criteria | VERIFIED
65. Concepts off R | blank | .39/.56/.81/.81; all criteria FAIL | PS2 | VERIFIED
66. TP R | blank | 0.00/0.00/.71/.71; passes E1, E2, E3; fails E4 | PS2 | VERIFIED
67. M1/M2 | | concepts reduce gap (1.12 vs 1.54; 1.84 vs 2.23) PASS under span_w, FAIL under logZ | PS2 | VERIFIED

### Verdict wording
68. P1 "replicates (paper 1)" | | paper 1 Table: "Ordering yes, values partly" (main.tex:~1008) | MISMATCH (verdict stronger than paper 1)
69. P2 "replicates (paper 1)" | | paper 1 Table: "Two of three"; project verdict "replicates" in PS2 | MISMATCH (state two of three)
70. P3 "partial", P4 "negative" | | P3 "Partly", P4 "No" | VERIFIED

## (c) LaTeX version

```latex
% requires \usepackage{booktabs,tabularx}
\begin{table*}[t]
\centering
\footnotesize
\caption{Replications. Human values are from the original papers; italic values are read from figures. TRELLIS values use the stored-chunk score (span\_w). ``Off'' removes the concept hierarchy; TP is a transitional-probability baseline. Criteria counts are passes out of the registered criteria per study. Model outputs are judged syntactically consistent only where a generator was run (none here).}
\label{tab:replications}
\setlength{\tabcolsep}{3pt}
\begin{tabularx}{\textwidth}{@{}p{2.3cm}p{2.5cm}XXp{1.5cm}p{1.5cm}p{2.0cm}@{}}
\toprule
Study & Signature & Human & TRELLIS & Concepts off & TP & Verdict \\
\midrule
Chase \& Simon 1973 chess (P1) & recall rises with skill; random boards show no gain &
middle B/A/M about 4/8/16, end about 4/7/8; random \textit{3.0/2.5/2.0} &
16.7 middle, 9.1 end at 16k positions (K=7); random rises 4.2--6.0 &
0.0 (chunks off 7.0) & n/a & ordering yes, values partly \\
\addlinespace
Saffran et al.\ 1996; Frank et al.\ 2010 (P2) & familiarity of words over part-words; falls with sentence length and vocabulary &
Frank condition means \textit{(Fig.\ 1)}; 12/16 infants prefer novel foil &
$r$ = .93, .90, $-$.96 (Exps 1--3); 16/16 infants &
.77, .63, $-$.99 & .76, .75, $-$.94 & two of three; Exp.\ 3 wrong sign \\
\addlinespace
Richman et al.\ 1995 digit span (P3) & span grows with practice &
7--9 to about 80 (session 500) to 104 (session 865) &
16.6 at session 865 (held-out seeds) &
16.0 (random labels) & n/a & partial \\
\addlinespace
Knowlton \& Squire 1996 (P4) & grammaticality beyond chunk strength &
+22.0 points (chunk strength +14.4) & +1.4 (chunk strength +32.6) & 0.0 & +50.0 & negative \\
\addlinespace
Gomez \& Gerken 1999, Exps 1--3 & infants prefer syntactically consistent strings &
10, 12, 13 of 16 infants & 16/16 in each & 16/16 in each & 16/16 in each & replicates; TP and concepts off suffice \\
\addlinespace
Saffran 2001 & rule tests and phrase fragments above chance &
adults 16.1/17.0/14.4 of 24; children \textit{14.0/14.7/13.6} &
1/4 adult criteria; child test passes & 2/4 & 2/4 & mostly fails \\
\addlinespace
Thompson \& Newport 2007 & phrase tests follow TP dips; class size irrelevant &
class-size phrase effect \textit{$-$0.5, $-$3.0} (Days 1, 5) &
11/15 criteria; class-size effect 0.0 &
10/15 & word TP 8/15; predicts +61.1 class-size effect & replicates most \\
\addlinespace
Reeder et al.\ 2013 & novel = familiar at full overlap; gap grows with gaps and exposure &
$R$ = .07, .09, .33, .28 &
$R$ = .34, .53, .81, .80; fails E1, E2, E4 & .39, .56, .81, .81 & 0, 0, .71, .71 & fails \\
\bottomrule
\end{tabularx}
\end{table*}
```

Notes for the paper: (1) 16.7 at 16,000 positions is 4x the experience fixed for the master (4,000, 12.9); say so. (2) The GG99, S01 and TN07 span_w readout replaced the registered logZ readout after the logZ outcomes were known (post hoc, disclosed in PS2 header). (3) Human TN07 values are figure reads, +-1.5 points. (4) The syntactically-consistent wording in the signature column applies to GG99 only; none of the Table 1 studies generates sentences. (5) P3 numbers must come from P3g-held, not P3f (withdrawn).

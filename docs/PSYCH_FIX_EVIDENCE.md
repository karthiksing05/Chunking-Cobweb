# One principled fix for the psych suite: an evidence-weighted concept read (registration)

Written 2026-12-02, before any implementation or run. Status: proposed; nothing below has been run. The current numbers stay on record
(psych_segment/SUMMARY.txt, psych_agl/SUMMARY*.txt, psych_rna13/summary.txt) and are not overwritten. Every new run writes to new directories.

## 1. Diagnosis (checked against src/trellis2/trellis3.py and trellis3_r225.py)

- **What logZ sums over.** `_inside_outside` (l. 1253) sums over binary bracketings, of which a 3-word string has two. Inside each
  composite the concept read is a **maximum over the sorting path, not a mixture**. `_gain` (l. 1047) returns
  max(0, max over C on the path of log2[share(C) P(x|C) / P(x|root)]), where P(x|C) is `log_prob`: a Laplace (alpha = 1) product over
  attributes, which treats the attributes as independent within C. The factor is gain(cnt) + gain(ctx) (`_factor`, l. 1161).
- **Why novel = familiar.** (i) Under within-concept independence, a concept whose marginals include each of a novel string's values
  gives it the same P(x|C) as a seen combination. (ii) The max always reaches that covering concept, which therefore sets a floor for
  the novel string. (iii) With uniform marginals, share(C) times P(x|C) comes out equal for a type-specific leaf and for the general
  concept. For example, 1/9 x 1 = 1 x 1/9, so even a familiar string gains nothing from its own instance.
- **Why 3x exposure changes nothing.** The value at the floor is a ratio of relative frequencies. Repeating the corpus scales every
  count, so the ratio stays put; the fixed alpha only becomes slightly less important. Count-sensitive penalties for absent
  combinations can exist only at specific concepts, and the max skips over those. This matches the failure Qian, Reeder, Aslin,
  Tenenbaum & Newport (2012, p. 885) report for their category-bigram mixture: "repeated exposure ... only strengthens the category
  bigram dependencies". In their word-bigram model the restriction came from Dirichlet smoothing with beta = 1 (p. 883). Their paper
  contains no size-principle model. RNA13 (pp. 41, 50) cites Xu & Tenenbaum (2007) and Tenenbaum & Griffiths (2001) for the general
  argument that evidence should be weighed by corpus size; I have not re-checked those two papers.
- **Concepts off.** The leaf read has share n_leaf/N, so after the floor at 0 every factor is 0 and logZ = log 2 for every string.
  That is why the removal control is a constant.
- **span_w** is memory of exact token strings. RNA13 (p. 51) rules this out for people: storing whole sentences or trigrams "would
  have discriminated sharply in every experiment".

## 2. The change, and why this one

**Change.** In the parser's concept read, the maximum over the path with Laplace estimates is replaced by the **posterior predictive
with hierarchical Dirichlet back-off** that TRELLIS's generator already uses (`_gap_fills`, l. 2949; also `_cohesion`). The read is
taken at v1's recognition node (`_climb`'s rule). The new read is used everywhere the parser reads concepts: during learning (the
parse decides what is stored) and at test. Nothing else changes: same CFG, tau, windows, storage, trees, support = 3.

**Exact definition.** For tree T in {cnt, ctx} and instance x, let path = T.categorize(x) = (C_0 = root, ..., C_m), and let A be the
deepest C_k (k >= 1) with count >= support, or the root if there is none.
- P_0(a=u) = (n_root(a=u) + 1) / (n_root + S_a), where S_a = |values of a at the root| + 1. This is the generator's Laplace root.
- P_k(a=u) = (n_{C_k}(a=u) + beta P_{k-1}(a=u)) / (n_{C_k} + beta), with **beta = 1**. A bag is read as the expected log over its
  members, as in `log_prob`.
- g_T(x) = sum over a of [ln P_A(x_a) - ln P_0(x_a)] / ln 2. There is no max over the path, no share term, and no floor at 0;
  g = 0 when A is the root.
- The factor is g_cnt(e.cnt) + g_ctx(e.ctx). Inside-outside, logZ and all test scores are computed as before.
- **Concepts off** uses the semantics trellis3_r225 already gives the generator: the leaf backs off straight to P_0 (P_leaf =
  (n_leaf(u) + P_0(u)) / (n_leaf + 1)), skipping every concept between them. This makes the control a well-defined instance memory
  instead of a constant.

**Why this one.** It brings in no new parameter. beta = 1 is one pseudo-observation, the value the generator already uses and the
"non-biased prior" of Qian et al. (2012, p. 883). An unseen value at a concept that has n observations gets about
P_parent / (n + 1). The penalty therefore grows with the evidence that the gap is systematic: tripling n adds about log2 3 = 1.6 bits
per unseen value. The read stays graded, because the value backs off to the parent concept, which has seen it from other members.
This is RNA13's own account (p. 50: learners "compute the likelihood of certain types of gaps occurring by chance, depending on the
size ... of the corpus"). It also follows the TRELLIS rule "reuse generation's machinery everywhere": parse and generate read
concepts the same way.

**Rejected candidates.**
- *Basic-level / best concept:* TRELLIS already does this (the max), and category utility depends only on probabilities, so it is
  blind to exposure.
- *Size principle:* counted over tokens (n = 48 or more per X), it collapses to the minimal consistent set, so novel = ungrammatical
  (span_w's error). Counted over types, Exps 3 and 4 are identical (the same 9 types). It needs a fitted effective n, which is
  "too hacky".

## 3. Predictions

| Experiment | Prediction under the change | Breaking = |
|---|---|---|
| RNA13 E3, E4 | familiar > novel > ungrammatical; gap E4 > E3 (more back-off penalty at X-level concepts as counts triple); in Exp 3, novel items that contain both seen bigrams score above those with one seen bigram (people 3.62 > 3.41, p. 41; descriptive) | n/a (now FAIL) |
| RNA13 E1, E2 | novel close to familiar: each X-level concept has seen every A and B, so the values a novel string backs off to are well supported. **Main risk:** composite contents name parts by context concepts whose fine bands encode the opposite neighbour (a frame, i.e. trigram information), so leaf-level mismatches may give \|R\| >= .25 | E1 or E2 fails |
| RNA13 M1, M2 | concepts off (leaf to root) acts as instance memory, so gap(off) > gap(full): PASS, now informative | — |
| Frank Exps 1-2 | primary span_w is affected only through storage, which concentrates more on recurrent composites; Luce stays at or above the old values, with some risk from compression near the ceiling | r Exp1 < .78 or r Exp2 < .75 |
| Frank Exp 3 | wrong sign persists (no capacity limit); reported, not a criterion | — |
| SAN96 infants | words more familiar for 16 of 16 | < 12 of 16 in either experiment |
| AGL KS96 / MVdL | chunk strength stays human-like; no grammaticality beyond chunk strength; verdict stays negative | interaction <= 12, or KS96 r < .49, or MVdL 2a r < .78 |

## 4. Run list (same seeds and N as the originals)

Step 0, cheap RNA13 fixes made first, with the **current** read (the fix's removal control on the corrected materials):
1. Exps 3/4: use the paper's Table 2 "s" set (p. 36). The simulation's Latin square shows frames (j,j) twice and frames (j,j+2)
   never, but the paper hears **every A_B frame 16 times** (p. 40). This is a real deviation. Read Table 2 off the page image,
   because the text layer scrambles the marker columns. In the extracted reading the A-sets match the prose (X1: A1,A2; X2: A2,A3;
   X3: A1,A3) but the B-sets do not.
2. Use Table 2 "H" and "z" sets for Exps 1 and 2. Counterbalance Exp 2's two subsets of 9 novel items across participants (p. 39).
   Use the Table 1 words (p. 35).
3. Test as in the paper: 9 familiar and 9 novel items, each twice, plus 18 different ungrammatical items (p. 37). The Supplementary
   items are not available; record that choice.
- Full text: scratchpad pdf/q3.txt. The scratchpad is node-local, so copy the file to logs/ (gitignored). The X4 design for Exp 5
  is also there.
- **Gate:** if the current read passes E1-E4 on the corrected materials, stop. No fix is needed.

Step 1, new read (new arms `full-ev` and `conceptsoff-ev`):
- RNA13 E1-E4: N = 17/16/24/16, seeds BASE+i.
- Frank f1 (8 conditions), f2 (6), f3 (5): seeds 1-12, two arms, 456 runs.
- SAN96 i1, i2: conditions A/B, seeds 1-8, two arms, 64 runs.
- KS96: seeds 13-30. MVdL 2a/2b: seeds 13-32. Two arms each.
- TP and ACS baselines do not depend on the learner and are reused. P4c's rejected scores are not re-run.

## 5. Pre-registered criteria

- **Reeder:** E1-E4 and M1/M2 exactly as in RNA13_PROTOCOL section 5. Primary score: logZ per token, min-max scaled to 1-5.
- **Removal control for the fix:** the change is credited only if, on the corrected materials, the current read fails E3 or E4,
  the new read passes them, and gap(new) > gap(current) in Exp 4 (Welch one-sided, p < .05).
- **Keep criteria** (the old verdicts, with tolerances):
  - Frank r(Exp 1) >= .78 (old .93), r(Exp 2) >= .75 (old .90).
  - Exp 2 r(full) - r(conceptsoff) >= .15 (old .27).
  - Infants: words more familiar in >= 12/16 (one-sided sign test p < .05) in each experiment.
  - KS96 interaction >= 12 (old 23.6) and r >= .49 (old .64). MVdL 2a r >= .78 (old .93).
  - P4/P4b verdicts recomputed by their own rules. A flip to "supported" is reported as arising after a Reeder-motivated fix.
- **Decision:** adopt the change iff E1-E4 all pass and every keep criterion holds. Otherwise report it as a registered negative
  and keep the current configuration. No second variant without the user.

## 6. Cost and scope

- Code: a new subclass file (about 60 lines, `read="backoff"`) plus a default-off `--read` flag in the three scripts. One smoke test
  with 2 participants, not used for any choice.
- Compute, on overcap CPU only: about 10-12 CPU-hours, mostly segmentation (old runs 3.7 CPU-h, with 1.5-3x slower reads assumed);
  under 1 hour wall-clock as an array. RNA13 and AGL take minutes.
- Scope: P1 (chess) and P3 (digit span) are not re-run. If the change is adopted, "one configuration" for the paper means
  re-running them, or stating that the psych suite uses this read. That is the user's call.

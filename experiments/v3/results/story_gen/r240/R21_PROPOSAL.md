# R21 proposal: categories from attested whole-sentence substitution (Opus design review, 2026-12-02)

This is a proposal only. Nothing has been run, no existing file has been edited, and nothing is registered until the orchestrator or user copies it into r240_concept_chunks.md.

## 1. Diagnosis

**Defect.** The learner never represents a span's category by where the whole span can stand in a sentence. A context concept groups occurrences by a 10-token surface window, using graded slot overlap. A content concept groups spans by what they are made of. Neither one is a substitution class, so the nonterminals the hierarchical generator expands are not the grammar's categories.

Evidence:
- **"with" and "that" look like verbs.** In every surface window "with"/"that" fall in main-verb classes, at instance level and type level, in Cobweb and in standard clustering. R-a k8 is .617/.701 on the base learner, and "with" sits in main-verb classes .98 occ under S5 (R8, R8c, R9 table). What separates them is clause structure (R8c). Only ancestry up to roughly the whole sentence removes the confound (R9: R1 .48 occ, R2 .25, A3/R3 0).
- **Content naming inherits the confound.** Under content naming, [with NP] is close to [V NP], so NP+PP is close to S. The R20 spot-check failures (recover_stage1.txt) are exactly category errors:
  - an NP written as a sentence ("the boy with the ripe apples", DT NN IN DT JJ NN);
  - a subject NP with a relative clause written as a sentence ("a girl that walks to the schools");
  - a sentence used as a subject ("the bakers eat the apples sleeps").
- **The units are prefix chains** (R13 M1-M2: recall .52, top split .39). Rules read off left-branching chains behave as sentence templates. Recombining them at chain edges usually fails: 18,300 of 23,499 R20 tries end exhausted. R20 therefore covers about 55 of 193 g2 structures against the word generator's about 133. Its new-structure precision is .007 (content) and .000 (context).
- **Why the word generator does better.** It never commits to categories. Its 5-word Markov reader re-licenses known structures locally, giving mass recall .935. But it is no better at new structures: new-structure precision .058, 11.3 of 194 per seed. So the target is new-structure precision, not just matching the word generator.

**Diagnostics before building anything.** Gold is used only to score.
- **D1. Whole-frame substitution graph** (training corpora only, no learner; one CPU job, about 15 min).
  - Setup: dev seeds 13/17/19, g2 n=125/1000/4000, and g1. For every single-token hole, link two word types when they filled the identical whole-sentence frame (s[:i], s[i+1:]). Take connected components with support m ∈ {1, 2} shared frames. Then do one bootstrapping step: rewrite frames into those classes and link multiword spans that share a class-level frame.
  - Report:
    - R-a k8-equivalent: the non-verb share of classes that hold main verbs;
    - the share of "with"/"that" in main-verb classes;
    - token coverage (the share of word tokens whose type has a link);
    - multiword link purity (both fillers have the same gold category, where distituents are typed by their TAG string);
    - AUC (gold constituent > committed prefix) for "has an attested substitute", using the R14 definition.
  - The same statistics are computed with 5-token-window frames under exact identity, and the rep8c graded clustering is the reference.
  - **Pass needed to build:** at n=1000, R-a ≤ .31 (R8's half-baseline gate), word token coverage ≥ .90, multiword purity ≥ .90, AUC ≥ .60 on all three seeds. If D1 fails, stop and report.
- **D2. Where the fragments come from** (one R20 learner per dev seed, g2 n=1000, deterministic re-run; the generator is unchanged apart from logging).
  - (a) For every new-structure output, find the ROOT→K concept and the share of K's committed records that are whole-sentence spans (0, n). This is learner-internal and needs no gold.
  - (b) For a part→K step, find whether K holds whole sentences.
  - (c) Run the same R20 generator on the forced-gold-tree memory (the r13diag oracle).
  - **Prediction, if the diagnosis is right:**
    - (a) and (b) account for at least 70% of fragments;
    - (c) still writes fragments, at new-structure precision ≤ .10, because content names still pool PP with VP.
  - If (c) writes consistent new structures, the defect is units, not categories, and R21 should be redesigned.

## 2. The change: category = attested substitution in whole-sentence frames

**Change F.** A span occurrence's context is its whole-sentence frame (s[:i], s[j:]), anchored by `<s>` and `</s>`. It replaces the 10-token window. Two fillers belong to the same context concept only through attested substitution, meaning both filled the same frame. Graded slot overlap is no longer used.

How the frames and concepts are built:
- **Matching.** Frames are compared exactly after the frame's words are rewritten into the learner's current word classes. Level 0 is raw tokens. The class cut is the context concept at count-name k_c.
- **Words first.** Words are classed first: a one-token hole needs no analysis.
- **Multiword spans.** A multiword span is a unit when its class-level frame is attested with another filler, which is Harris's test using a real whole context.
- **Sentences.** Sentences are the fillers of the frame (`<s>`, `</s>`), so ROOT is that frame's concept and no end rule is needed.

What is unchanged:
- The content tree.
- MBR commitment.
- The form of the parse factor: its context term reads the frame concept in place of the window concept, clamped at 0 as now.
- The R20 generator. Only the names change, and the left-to-right lazy expansion stays.

**Incremental, no night.** Each new sentence is handled as follows:
- Each of its spans (at most 105) is looked up in a frame index, keyed by token frame and by class frame under the current classes.
- Each hit adds a substitution link.
- The filler is incorporated into its partner's concept: a Cobweb sort of the filler type, described by its attested-frame set. Settings set the support m.

Class merges make old class keys stale. These are handled by a bounded re-key of r ≤ 8 stored sentences per experience, the R19 pattern. Nothing is rebuilt in batch.

**Why it escapes the kinds ↔ units circle (R8-R19):**
1. A one-token hole in a whole sentence needs neither units nor kinds. The frame is raw tokens, and it contains the clause structure that R8c says separates "with" from verbs. "the girl carries the ball _ a hat" is never filled by a verb in the data. The whole frame is the analysis-free equivalent of R9's three ancestor levels.
2. Units come from frames written in classes. Information flows from kinds to units and never from the parser's posterior back into unit statistics. That feedback is the self-confirming loop of R13 M3, R13b, R18 and R19.
3. Substitutes are attested in an identical frame, so they are the right kind by construction. R15 failed because it drew fillers from a frame concept.
4. Generation no longer depends on gold-like units. For a substitutable language, any binary decomposition into congruent parts stays inside the language (Clark & Eyraud). This fits the user's request to move away from gold parses.

**Prior art, stated honestly.** The principle is not new. It is Harris (1951); Clark & Eyraud 2007 (substitutable CFLs, SGL); Yoshinaka 2008 (k,l-substitutability); Clark 2010 (the syntactic concept lattice, which keeps context sets and so handles agreement); ADIOS (bootstrapped equivalence classes); and ABL (alignment on shared context). What is new is narrow: a one-pass, incremental realisation inside the two-hierarchy Cobweb learner, judged by hierarchical generation and grammar recovery.

## 3. Registered test (to copy into the registry before any run)

**Dev and test seeds.**
- Dev seeds 13/17/19.
- Test seeds 601/607/613/617/619/631. A search of story_gen *.md/*.txt found none of them; re-check before registering.
- Each cell is one job, so every arm runs on one node (cross-node noise).

**Grammars, sizes, budget.** g1 and g2 at n=125 and 1000, 1,600 attempts per arm.

**Arms:**
- **F:** the new learner with the R20 generator.
- **WG:** the left-to-right word generator, run on F's learner and on the base learner.
- **R20:** content 16:0, as is, re-run on the test seeds.
- **F-graded (removal control):** the same whole-sentence frames, but categories come from Cobweb graded slot similarity, with no attested-substitution criterion.
- **F-w5:** exact substitution on 5-token windows. Report-only; it isolates "whole".
- **F-leaf:** leaf names, the concepts-needed control. Report-only.

**Dev settings** (at most 4): m ∈ {1, 2} × k_c ∈ {2, 8}. The setting is chosen by the g2 n=1000 new-structure count of syntactically consistent sentences, subject to T3.

**Criteria** (test seeds; the primary cell is g2 n=1000; paired t(5) 95% CI):

| | Criterion | Dev reference |
|---|---|---|
| T1 | New-structure syntactically consistent count, F > WG (CI excl. 0) | WG 11.3 |
| T2 | New-structure precision of F ≥ .25 | WG .058, R20 .007 |
| T3 | Precision (all distinct new) ≥ WG − .03 in every grammar × n cell | — |
| T4 | Mass recall ≥ .88 and structures covered ≥ 110 | WG .935 / ~133; R20 .781 / ~55 |
| T5 | New-structure mass recall, F > WG (CI excl. 0) | WG .201 |
| T6 | Removal: F > F-graded on T1 and T5 (CI excl. 0) | — |
| T7 | Parse consistency (R20 H6): generated − training ≥ 0 at both g2 sizes | — |
| T8 | Mechanism: R-a k8 ≤ .31 at both g2 sizes | base .701 / .617 |
| T9 | ≥ 50% of new-structure consistent sentences at edit distance ≥ 2 | — |

PASS means all of T1-T9, followed by an Opus adversarial review.

**Report-only measures:**
- Every metric at g2 n=125 (sparsity is expected to hurt there).
- The histogram of parse() "non" reasons.
- Storage in bytes against the base learner.
- **Category recovery:** V-measure of the word classes at the frame cut, against TAG and against subcategories (TAG × number × verb frame × noun type).
  - It is report-only by choice: the right granularity is finer than TAG (agreement and verb frames are needed for syntactic consistency), so a TAG threshold would penalise correct splits.
  - T8 gates the measured weakness directly.

## 4. Light paper-3 probe (report-only, registered separately)

**One arm, F-lex.** It is F with frame keys at the token level for content words: substitution evidence must share the same verbs and nouns in the frame, and only determiners and adjectives are class-abstracted.

**What it constrains.** The training data satisfy selectional restrictions. Noun classes then split by the verbs whose frames they fill (the "cook" subject class is a person class). The generator inherits that split.

**Expected outcome.** The sem share among syntactically consistent outputs rises over F and WG (judge reasons "subject"/"object"/"with"/"at" fall). Coverage falls (T4 metrics) because frames get sparser.

**Cost.** One extra arm per cell, about +25% compute.

## 5. Compute and risks

**Compute** (CPU only, sbatch on overcap/tail-lab with explicit -p/-A):

| Stage | Jobs | Size | CPU-h |
|---|---|---|---|
| D1 | 1 | 15 min | <1 |
| D2 | 3 | about 30 min each | 1.5 |
| Dev | 24 cells | about 0.5 h | about 12 |
| Test | 24 cells | about 1.2 h (F, F-graded, F-w5, F-leaf, F-lex, R20, 2×WG in one job) | about 30 |

Total: about 52 jobs and 45 CPU-h. Wall-clock is about 4-6 h with parallelism.

**Risks and ways this could fool us:**
1. **g2 is not substitutable.** RCs appear only on subjects, "with" never co-occurs with an RC, and number agreement depends on position. A single shared frame merges "the girl" (subject and object) with "the girl that …" (subject only), which over-generates "rc object NP" and "trailing" errors. The mitigations are m=2 and lattice-style naming (the deepest concept whose members attest the slot's frame class). This is measured by the non-reason histogram, not assumed away.
2. **Sparsity.** Exact frames rarely repeat at n=125; D1 measures this first.
3. **Memorisation dressed as concepts.** The frame index is a lookup table; F-leaf, F-graded and the storage report keep that visible.
4. **Precision by narrowing.** T4, T9 and the distinct-new count guard against buying precision with fewer kinds of sentence.
5. **Gold leakage.** An import audit must show no TAG/gold in the learner.
6. **Small counts.** New-structure counts are small (WG about 11 per seed), so CIs over 6 seeds are wide.
7. **Novelty.** A pass is a replication of distributional CFG learning inside TRELLIS, and the paper should say so.

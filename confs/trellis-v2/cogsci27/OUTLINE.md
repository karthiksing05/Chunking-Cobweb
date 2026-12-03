# CogSci 2027 paper: outline (draft 1, 2026-12-02)

Venue: CogSci 2027, Bilbao. Submission due Feb 1 2027 (midnight UTC-11). Limit: 6 pages plus unlimited references.
Template: the user's CogSci 2026 paper (MacLellan, Singaravadivelan, Lian, Wang, Langley, arXiv 2603.29895). Each experiment follows
the same structure: Human Study Design, Simulation Methodology, Results and Discussion.
Scope (user, 2026-12-02): semantic consistency from a constrained representation, plus psychological benchmarks. Syntactic
consistency, grammar recovery and the neural diffusion+splitter model go to NeurIPS 2027.
Terms: say "syntactically consistent" and "semantically consistent", never "grammatical" or "meaningful", for model output. The
papers' own item labels ("grammatical strings") may be quoted.

## Working title (pick one)
1. Chunks Carry Familiarity, Categories Carry Meaning: One Learner Tested on Eight Studies of Sequence Learning
2. Learning Chunks and Categories from Raw Sequences: Replications and Limits of an Incremental Account
3. What Chunks Explain and What They Leave to Categories in Artificial Language Learning

Title 1 assumes R22 passes; titles 2 and 3 work either way.

## One-paragraph story
People who hear an artificial language come to find its familiar fragments familiar. They also generalize to strings they never
heard and keep word combinations sensible. TRELLIS learns chunks (stored multiword units) and concepts (Cobweb categories over the
contexts where units occur) incrementally from raw sequences, with one fixed configuration. Across chess recall, word segmentation,
digit span and five grammar-learning studies, the stored-chunk familiarity of TRELLIS reproduces most human signatures. A
transitional-probability (TP) baseline reproduces many of them too, and removing concepts rarely hurts, so chunks, not categories,
carry familiarity. Categories matter when the learner must produce. Word classes learned online from shared sentence frames make
generated sentences more semantically consistent [R22, pending]. The account fails in one informative place: people become
conservative when gaps in the input are systematic (Reeder et al., 2013), and TRELLIS does not. No readout we tried changes with
exposure the way people do.

## Claims, and the evidence each needs
| # | Claim | Evidence (file) | Status |
|---|---|---|---|
| C1 | One fixed configuration reproduces chunking signatures across studies | P1-P2 (paper 1); GG99, TN07 (experiments/v3/results/psych2_readout/summary.txt) | holds; a TP baseline passes many too |
| C2 | Familiarity effects come from chunks, not categories | concepts-off span_w passes most of the same criteria (psych2_readout) | holds; this is the honest reading |
| C3 | Frame-based word categories make generation semantically consistent | R22 test (story_gen/r240/r22/, registry "R22 registration") | PENDING (dev: g1 +.071, g2 +.006) |
| C4 | Category generalization does not track exposure (failure analysis) | Reeder E3/E4 under both readouts plus the registered back-off read (psych_rna13b, psych_fix) | holds as a negative |
| C5 | Categories help generalization in the right direction but too little | Reeder M1/M2 pass on span_w: the familiar-novel gap is smaller with concepts (1.12) than without (1.54) | holds, small |

## Page budget (6 pp)
| Section | Pages |
|---|---|
| 1 Introduction | 0.6 |
| 2 TRELLIS in brief (Figure 1 schematic) | 0.7 |
| 3 Simulation approach (shared methods, readout, controls) | 0.35 |
| 4 Replications (Table 1 summary; 4.1-4.3 short subsections; Figure 2) | 2.6 |
| 5 Semantic consistency from frame categories (Table 2 or Figure 3) | 0.8 |
| 6 General discussion and limitations | 0.7 |
| Abstract and headers | 0.25 |

## 1 Introduction (0.6 pp)
- Puzzle: learners of artificial languages show (a) familiarity for fragments, (b) generalization to unheard strings, (c)
  conservatism when gaps are systematic. Chunking models (PARSER, TRACX, CHREST/EPAM) explain (a). Distributional category accounts
  (Redington et al. 1998; Mintz 2003; Reeder et al. 2013; Qian et al. 2012) target (b) and (c).
- Gap: few models learn both units and categories incrementally from raw input and are tested across many studies with ONE configuration.
- Contribution list (maps to C1-C5): one learner and one configuration over eight studies, each with simulated N = human N; removal
  controls that say which mechanism carries each effect; a semantic-consistency result for generation; a sharp failure.

## 2 TRELLIS in brief (0.7 pp)
- Two Cobweb hierarchies: context (where a unit stands) and content (what a composite is made of). Incremental inside-outside parse.
  Chunks are stored composites with posterior weight. No batch or offline pass.
- Familiarity readout (registered for paper 1): span_w, the mean stored posterior weight over all sub-spans of length >= 2. Say plainly
  that unstored spans score 0.
- Generation: the left-to-right word generator reads the context hierarchy.
- The R22 change in one sentence: each word's context description carries its frame class. Words that have filled the same
  whole-sentence frame share a class, learned online by union-find.
- Figure 1: schematic of the hierarchies, a parse, a stored chunk, and a frame class (new figure).

## 3 Simulation approach (0.35 pp)
- Per study: mirror the procedure 1:1. Simulated N = human N, the paper's materials (read from tables and page images),
  counterbalancing, and exposure as passes.
- One fixed configuration (paper 1's psych configuration); nothing tuned per study.
- Each signature effect gets a criterion written before running (protocol files docs/*_PROTOCOL.md).
- Two comparisons per study: concepts off (removal) and a word-bigram TP baseline.
- Readout disclosure (one sentence plus a footnote): the four new studies were first registered with parse logZ. Paper 1's suite used
  span_w, and we re-registered on span_w for consistency after seeing the logZ results (docs/PSYCH2_READOUT.md). Both are reported in
  the supplement.

## 4 Replications (2.6 pp)
Table 1 (the core of the paper): one row per study, with columns signature effect | human | TRELLIS | concepts off | TP | verdict.

| Study | Signature | Human | TRELLIS (span_w) | Verdict |
|---|---|---|---|---|
| Chase & Simon 1973 chess (P1) | recall rises with skill; random positions do not help | master middle 16, end 8; random 3.0/2.5/2.0 (figure-read) | K=7 middle 12.9 at 4k positions (master point), 16.7 at 16k (2 seeds); random RISES 4.2/5.5/6.0 | ordering yes, values partly |
| Saffran, Aslin & Newport 1996 / Frank et al. (P2) | familiarity of words over part-words | Frank condition means (figure-read); published TP r .84/.43/-.99, lexical .94/.89/-.98 | r .93 / .90 / wrong sign on Exp 3 (our TP .76 / .75 / -.94) | two of three |
| Chase & Ericsson digit span (P3) | span grows with practice | DD 7-9 -> ~80 by session 500 -> 104 at 865 | 16.6 at session 865 (held-out seeds, EPAM storage; P3f withdrawn); random-label control 16.0 | partial |
| Knowlton & Squire 1996 AGL (P4) | grammaticality beyond chunk strength | +22 | +1.4 | negative (paper 1) |
| Gomez & Gerken 1999 Exps 1-3 | infants prefer grammatical strings | 10, 12, 13 of 16 | 16/16 in each | replicates; TP and concepts off too |
| Saffran 2001 | rule tests and phrase fragments above chance | adults and children above chance | 1/4 adult criteria; child test passes | mostly fails |
| Thompson & Newport 2007 | phrase tests by TP dips; class size does not matter | figure reads | 11/15 criteria; class-size null reproduced (word TP predicts +61) | replicates most |
| Reeder, Newport & Aslin 2013 | novel = familiar with full overlap; gap opens with systematic gaps and grows with exposure | R .07/.09 then .33/.28 | R .34/.53 then .81/.80 (logZ: ~0 everywhere) | fails E1, E2, E4; failure analysis |

Checked 2026-12-03 (70 numbers): see TABLE1_VERIFIED.md for the corrected table, per-number provenance and LaTeX. The rows above
are corrected for its 6 mismatches. Figure-read human numbers (chess random, Frank means, S01 control and child means, all TN07
bars) must be labelled in the paper.

- 4.1 Chunking in memory and segmentation (P1-P3, about 0.5 pp). These are first reported here, condensed from the dropped long v2
  draft (confs/trellis-v2/paper section 9, docs/CS1973_PROTOCOL.md, docs/SAN96_PROTOCOL.md, docs/PLAN_PSYCH_DS.md).
- 4.2 Learning phrase structure (GG99, TN07, S01; about 1.1 pp). The TN07 class-size null is the strongest positive, because chunks
  match humans where word-level TP does not. GG99 is clean but TP-explainable. S01 is reported honestly as failing.
- 4.3 Categories and conservatism (Reeder; about 0.7 pp). Concepts reduce the familiar-novel gap (M1/M2) but not enough. Neither
  readout tracks exposure. The registered back-off read made E3 pass but broke E1, E2 and E4 and three paper-1 keep criteria.
  Qian et al. (2012) report the same over-generalization for a category model.
- Figure 2: model vs human for TN07 phrase effects (incl. class size), GG99, and the Reeder R ratio by experiment (two or three panels).

## 5 Semantic consistency from frame categories (0.8 pp)
- Motivation: in TRELLIS (paper 1, "meaning before grammar"), abstraction loses semantic consistency before syntactic consistency.
  Question: does constraining word categories by shared sentence frames restore it?
- Grammars g1 and g2 have exact judges for syntactic and semantic consistency (selectional restrictions, e.g. "cook" needs a person).
- Learned frame classes are pure by part of speech and split by meaning: animate {boy, dog, man, cat}, objects, food, intransitive
  verbs (R21 D1; V-measure from R22 stats).
- R22 registered test: frame classes vs the current learner vs scrambled classes. Six new seeds, 1,600 attempts per arm. Criteria:
  semantically consistent share up, syntactically consistent share no worse (-.03), no copying, beats scrambled classes.
- Table 2: semantically and syntactically consistent shares per grammar and size, with CIs. Plus 3-4 example sentences.
- RESULT (R22, 2026-12-03; r240/r22_summary.txt; registered verdict FAIL because C1 fails at g2):
  - g1: sem share +.083 +-.022 over the current learner (BASE .722). Object violations fall .268 -> .190. Frame classes beat
    scrambled classes by +.069.
  - g2: +.006 +-.013. Whole-sentence frames rarely recur on g2's longer sentences (8 vs 5 words), so 80% of verbs get no class
    (r240/r22/diag.txt).
  - Two registered follow-ups failed their corpus gates: class-level frames with hard linking over-merge (R23 D2), and graded Cobweb
    clustering of frame evidence gives either coarse part-of-speech-level classes or pairs (R23 D3).
  - Paper framing (needs user OK): a positive on the simpler grammar, an honest limit on the harder one, and the diagnosis as the
    explanation (frame sparsity grows with sentence length).
  - Opus adversarial review (r240/r22/REVIEW.md): the claim stands with caveats. Allowed wording:
    "On grammar g1, with 1,000 training sentences, word classes learned online from shared whole-sentence frames raised the semantically
    consistent share of TRELLIS's new syntactically consistent sentences from .722 to .805 (+.083, 95% CI +-.022, positive on all 6
    held-out seeds), and by +.069+-.026 over the same classes with scrambled membership. Syntactic consistency (+.007+-.010) and the
    number of distinct new sentences did not fall. On g1 every semantic error is a verb-object selection error; the gain is fewer such
    errors (.268 -> .190 per distinct new sentence), about half of it from more one-word, within-class substitutions of training
    sentences. There is no effect with 125 training sentences or on the longer grammar g2 (+.006+-.013, syntactic consistency -.023),
    so the registered test failed. The hierarchical generator on the same learner reached .826 semantically consistent sentences per
    distinct new sentence (baseline learner with the word generator: .696). It produced as many semantically consistent sentences as
    the word generator on that learner, but 63 fewer distinct new ones."
  - Call them "frame classes", not semantic categories, because they merge animal+person and food+object. Do not cite X-cat (a no-op)
    or the mechanism share.
  - R22b, within-part-of-speech scrambled control (registered C4b): PASS on g1. Add to the paragraph: "Scrambling class membership
    only among words of the same part of speech removes most of the gain: frame classes beat that control by +.062 (95% CI +-.021,
    positive on all 6 seeds), so frame-specific membership, not part-of-speech separation alone, carries it. Part-of-speech
    separation by itself adds +.021+-.009 over the baseline." (r240/r22b_summary.txt; orchestrator recount of 2 seeds matched.)
    g2 (report-only): FC .787 vs BASE .781; both scrambled controls are slightly below BASE (.766, .769), so g2 stays "no effect".

## 6 General discussion (0.7 pp)
- What chunks explain: familiarity in segmentation, infant grammar learning and phrase structure. Many of these effects are also TP
  effects, and TRELLIS adds the class-size null and storage limits (chess, digits).
- What categories add: production constraints (C3) and a push toward generalization (C5). They are not needed for familiarity (C2).
- The failure: people weigh systematic gaps by exposure (a size-principle or suspicious-coincidence account); TRELLIS's readouts do
  not. Name this as the missing mechanism.
- Limitations: artificial grammars only; familiarity proxies, not looking times or ratings; the readout switch was post hoc and is
  disclosed; Gomez 2002 run (G02): a clear failure, see open item 2; figure-read human numbers.

## Figures and tables to make
- Figure 1: TRELLIS schematic (new).
- Table 1: cross-study summary (from psych2_readout/summary.txt plus paper-1 summaries).
- Figure 2: DRAFTED 2026-12-03 (fig2.py, fig2_wide/fig2_2x2, FIG2_NOTES.md): TN07, GG99, Reeder R, G02; (a)(b) normalized by own max, (c)(d) raw.
- Table 2: R22 results: DRAFTED and verified 2026-12-03 (TABLE2_VERIFIED.md, generated by experiments/v3/diag/r240_table2.py).
- Supplement: per-study criteria tables under both readouts, materials, deviations, configuration.

## Open items and decisions
1. R22 test results (running; 24 jobs). They set section 5 and the title.
2. Gomez 2002 (DONE 2026-12-03, docs/G02_PROTOCOL.md, results/psych_g02): G1 G3 G4 FAIL, G2 passes only at ceiling. TRELLIS discriminates trained from untrained strings perfectly at EVERY set size (D = 100 vs human 20/33/30/80), in both arms, like an exemplar-memory baseline; logZ is at chance. It shows no set-size effect, so it misses the variability-driven switch to nonadjacent dependencies. Use it in the discussion as the second named failure, next to the exposure-weighting failure (no mechanism that discounts stable whole-string memory when the middle varies).
3. Psych study count vs 6 pages: keep all of Table 1, with text for about 4 studies; the rest goes to the table and supplement.
4. RESOLVED (user, 2026-12-02): the long TRELLIS v2 paper is dropped. This CogSci paper is the cognitive framing of TRELLIS v2, so
   P1-P4 are reported here as results. A final long paper will cover TRELLIS v3. Material from confs/trellis-v2/paper (section 9
   psych text, chess figures, "meaning before grammar") may be reused directly.
5. Check the CogSci 2027 CFP for anonymization and the template (cogsci.sty), and the AI-use policy.
6. Bib: verify every reference. Paper 1 marked 7 entries NOT RE-CHECKED.
7. The human numbers marked NOT VERIFIED or "read from figure" in docs/*_PROTOCOL.md must be resolved or labelled in the paper.

## Timeline
- By Dec 9: R22 result and the section-5 decision; Figure 1 and Table 1 drafted.
- By Jan 10: results frozen; Figure 2 and Table 2 final.
- Jan 10-28: write. The NeurIPS diffusion+splitter build runs in parallel (user decision).
- Jan 28 - Feb 1: internal review (an Opus adversarial pass), format and submit.

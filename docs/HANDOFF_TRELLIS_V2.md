# TRELLIS v2: handoff (development paused 2026-12-05)

TRELLIS v2 development is paused by the user's decision of 2026-12-05. This document is the entry point for whoever resumes it:
what the system is, where everything lives, what works, what has been ruled out, and what is still open.
The full round-by-round record is the append-only registry
`experiments/v3/results/story_gen/r240_concept_chunks.md` (about 3,500 lines, rounds R1 to R41). Read this file first, then
the registry sections it points to.

State at pause: branch `inside-outside`, last commit `357e1182` (pushed). No jobs are running.

## 1. What TRELLIS v2 is

TRELLIS learns incrementally from raw token sequences with two Cobweb hierarchies:

- **Context tree:** where a unit stands. Each word or composite occurrence is described by its window, its chunk context and
  (optionally) the previous experience.
- **Content tree:** what a composite is made of. Its parts (L / R / LC / RC) are named by context-tree concept names ("bands").

Each experience is parsed by inside-outside over every binary analysis. A composite's factor is `_gain(content) + _gain(context)`:
how much better its descriptions are coded by the concepts they sort to than by the roots. Learning then stores every word, and
every composite weighted by its posterior (`store="posterior"`). There is no offline phase; learning is continuous and incremental.

- Learner: `src/trellis2/trellis3.py` (`Trellis3`; `learn()` at l.1422, `log_prob` l.54, `_path_ids` naming l.761, `_gain` l.1076).
  Experiment subclasses: `Trellis3R233` (the current harness base) and `trellis3_r240*.py`.
- Design docs: `docs/V2_DESIGN.md`, `docs/FRAMEWORK.md`, `docs/FAILURE_MODES.md`.
- Current recipe: `experiments/v3/results/story_gen/r214p01/cfg_w5.json` (window 7, bands naming, alpha 1, posterior storage,
  `exact_alone="content"`, `word_cc` off, `type_names` off since the 2026-11-06 simplified recipe). The psych experiments use the
  same learner with the psych CFG in each `experiments/v3/psych_*.py`.
- Build: the C++ Cobweb backend comes from cobweb-private. Experiments since R32 set
  `TRELLIS_CWP_BUILD=/coc/flash10/ksingara3/cobweb-private-trellis-main/build-trellis-snml`. With the SNML options off it is
  bit-identical to the earlier build (gate G0, `docs/SNML_PORT.md`).

## 2. Evaluation harnesses (reuse these; every recent round did)

| Harness | What it measures | Code |
|---|---|---|
| Grammar 1 (g1) | controlled CFG with agreement and selectional restrictions; exact judge (R-non / R-syn / R-sem) | `experiments/v3/diag/r230_grammar.py` |
| Grammar 2 (g2) | g1 plus "with" noun modifiers, subject relative clauses, "at" adverbials; 3 to 14 words | `experiments/v3/diag/r234_grammar2.py` |
| R32 harness | E1 g2 intrinsic consistency (substitution within the learner's own context concepts, k = 8 / 32); E2 g2 generation; E3 g1 parse recall and generation; E5 parse consistency | `experiments/v3/diag/r240_r32_{e1,gen,parse,agg}.py`, `logs/r32_job.sh` |
| Arm injection | wrapper subclass that overrides constructor options and asserts them in every log | `r240_r32_arms.make_cls`; extended in `r240_r39_arms.py`, `r240_r40_arms.py` |
| Psych set 2 | GG99, S01, TN07, RNA13b, G02 on the span_w and logZ readouts | `experiments/v3/psych_*.py`, `psych2_readout_summary.py`; protocols in `docs/*_PROTOCOL.md` |
| Psych set 1 | chess (Chase & Simon 1973), segmentation (SAN96), digit span, AGL | protocols in `docs/CS1973_PROTOCOL.md`, `SAN96_PROTOCOL.md`, `CE1981_PROTOCOL.md`, `AGL_PROTOCOL.md` |

Reference values (today's recipe, dev seeds 13/17/19, n = 1000), from `r240/r32/summary_dev.txt`:

| Measure | Value |
|---|---|
| E1 k=8 / k=32 | .448 / .320 |
| E2 g2 syn share, distinct new | .746, 1407 |
| E3 g1 parse recall / F1 | .929 / .830 |
| g1 generation: sem share / syn share | .729 / .968 |
| E5 C1 / C2 / C3 | .732 / .492 / .826 |

Held-out confirmation seeds: 641/643/647/653/659/661.

## 3. What works

- **Grammar 1.**
  - Syntactically consistent generation: about .97 syn share.
  - Parse recall about .93.
  - Frame word classes (R22/R22b) raise semantic consistency by +.06 to +.08 over a within-part-of-speech scrambled control. This is
    the CogSci semantic result. Caveats are in `r240/r22/REVIEW.md` and outline section 5.
- **Psychology replications.** Chess recall, word segmentation, and the familiarity signatures across psych set 2 pass on the
  span_w readout (`experiments/v3/results/psych2_readout/summary.txt`: 18 of 31 counted criteria).
- **TRELLIS v1 results** (acs-26, gold-tree-fed): `confs/acs-26/RESULTS.md`.

## 4. What has been ruled out (do not repeat without a new idea)

Every round was registered before running, spot-checked, and reviewed by Opus where a claim was made. Registry headings are
`### R<n> ...` or `## R<n> ...`.

| Line | Rounds | Outcome |
|---|---|---|
| Concept chunks and frame-fill generators on g2 | R1 to R7, R20 | ~0 new syntactically consistent structures on g2. Verb slot filled by "with"/"that". R7's prefix-state generator was stopped by the user ("fix the representation, not machinery"). |
| Word roles / representation fixes | R8 to R12 | "with" is distributionally a transitive verb in g2. Roles work with gold analyses only; learned analyses are the bottleneck. |
| Parse objective, storage, back-off | R13, R13b | The objective prefers prefix chains by 10 to 20 bits per sentence. Under gold memory it prefers phrases (recall .82). |
| Substitution / Harris evidence, curriculum, gold kinds, CCM, re-estimation | R14 to R19 | All fail. CCM's optimum on these grammars is anti-gold. |
| Slot naming and levels for generation | R21 to R31 | Novelty comes only from slots broad enough to admit wrong fillers. Band names are nearly unique per occurrence (R31). |
| SNML objective from cobweb-private (CLOSED by the user 2026-12-05) | R32 to R39 | Not better on g2 consistency, not better on psych set 2 (R37: span_w WORSE, logZ TRADE-OFF). Its only gain, graded Gómez sensitivity on logZ, comes from any light smoothing (R35) and does not reproduce the human step. |
| Vocabulary-independent smoothing (alpha -1) on g2 | R40 | Content term becomes audible (share 0 -> .22 to .34) but E1 is unchanged and parse consistency drops. |
| Admission to memory by two-sided recurrence | R41 Stage 0 | Prefix chains kept out, but distituent pairs flood in (AUC gold > pair ~.19) and every g1 VP/PP is starved (sentence-final). Even a gold-tag key cannot fix the edge asymmetry. |

## 5. The open problem (why development paused)

On grammar 2 the learner's own early analyses (prefix chains such as [[the girl] that], distituent pairs such as [helps the])
entrench, because memory is built from its own commits. Three facts bound the problem:

1. With gold-unit memory, the same objective prefers real phrases (R13 M3). The objective is not the issue; how memory gets its
   first units is.
2. With gold word classes as the key, distituent pairs stop being favoured (R41 ceiling). Word kinds would help with pairs.
3. Prefix chains and sentence-final phrases have mirror-image contexts. Any rule based on neighbouring strings treats them alike
   (R41).

Conclusion so far: evidence from plain word sequences has not been able to decide where grammar 2's phrases are. Two directions
were discussed but not started:

- **Report g2 as a characterised limit** in the papers (the recommendation at pause).
- **A setting outside text-only learning**, for example pairing each sentence with a simple scene or meaning. This changes the
  setting, and whether it fits the "keep everything unsupervised" rule is the user's call.

The user's g2 criterion: intrinsic consistency of TRELLIS's own grammar plus syntactically consistent generation, not agreement
with gold brackets (gold only inside judges and scorers).

## 6. Papers and outputs

| Item | Status | Location |
|---|---|---|
| CogSci 2027 (due 2027-02-01, 6 pp) | outline draft 1; Fig 2 and Tables 1-2 verified | `confs/trellis-v2/cogsci27/OUTLINE.md`, `TABLE1_VERIFIED.md`, `TABLE2_VERIFIED.md`, `fig2*.{py,pdf,png}` |
| CogSci scope | semantic consistency on g1 + psych benchmarks; interleaved abstract-compose cycle as the spine; g2 syntax as a limit | outline "Narrative spine" and "Claim discipline" |
| NeurIPS 2027 (provisional) | syntax / grammar recovery, possibly a neural diffusion + splitter model; not started | memory note only |
| paper2 (32 pp v2 paper) | DROPPED as a submission (user 2026-12-02); draft kept, uncommitted | `confs/trellis-v2/paper2/` |
| TRELLIS v1 paper (acs-26) | published results | `confs/acs-26/` |
| Site artifact and slide deck | last synced 2026-12-04 (before R32). R32 to R41 are NOT on them. The user switched accounts and asked not to update them. | site 3UT8FEFJAw32TDfzZFD4sx; deck 161jduQT... |

Reporting terms: say "syntactically consistent" and "semantically consistent" for model output, never "grammatical" or
"meaningful". Never invent human numbers; use only the protocol docs.

## 7. Repository and infrastructure state

- **Chunking-Cobweb:** branch `inside-outside`, everything from R32 to R41 committed and pushed (gh_key in repo config).
  - Uncommitted: about 3,500 older result files under `experiments/v3/results` and `experiments/v2/results`, plus
    `docs/talk/build`, `docs/site/*.png`, `confs/trellis-v2/paper2/` and `confs/trellis-v2/build/`.
  - One tracked file is modified: `experiments/v3/results/chess_cs1973_exact/cs73L_s13.json` (not from this work; inspect before
    committing).
- **cobweb-private:**
  - Do not touch `/coc/flash10/ksingara3/cobweb-private` or `cobweb-private-ct`.
  - The SNML work lives in the worktree `/coc/flash10/ksingara3/cobweb-private-trellis-main`: branch `trellis-main` (lab main
    merged), branch `trellis-snml` (28bbeb2; the cobweb_cu SNML port), build `build-trellis-snml`. All are local only and never
    pushed.
  - The merge into `karthik-experimental` is on HOLD.
- **Compute:** sbatch only.
  - Flags: `-A overcap -p overcap --requeue --parsable --exclude=sky1,hal,tars,t1000,vicki,johnny5,c3po,olivaw,ripl-s1,walle,jill,gideon,chomps`;
    2 CPUs, 16G per learner job.
  - The login node is for editing, git, and reading logs only. `import scipy` hangs there, so aggregate in compute jobs.
  - Example job and submit scripts: `logs/r40_job.sh`, `logs/r40_submit.sh`. `logs/` is gitignored: add job scripts with `git add -f`.

## 8. Process rules that governed this work (keep them when resuming)

- Register every round in the registry (append-only, `cat >>`) before any code or run, with pass criteria fixed in advance. No gate
  exceptions, and no tuning after results.
- Spot-check agent-reported numbers against the raw JSON, and get an adversarial review before counting a pass or making a claim.
  Reviewers must not train or score on the login node.
- Fully unsupervised: the mechanisms see raw tokens only; gold is used only inside judges and scorers.
- Fix the representation, not generator machinery. Continuous incremental learning only (no offline re-estimation "night").
- A recipe change needs held-out confirmation and the user's decision. R37 showed a g2 or g1 gain can cost psych criteria.
- Never edit a job script while jobs that use it are running.

## 9. If you resume

1. Read sections 4 and 5, then the registry's R13 diagnosis, the R16 write-up and the R41 Stage 0 result.
2. For CogSci: the outline is the plan. Results freeze ~2027-01-10, writing 01-10 to 01-28.
3. For any new g2 idea: run a cheap offline gate first (the R41 Stage 0 pattern) against today's learner's own parses, and only then
   change the learner.

# R26 proposal: kinds, so a rule part is named by what can stand there (Opus design agent, 2026-12-03)

Status: PROPOSAL ONLY. Nothing implemented, nothing run. The user approves or rejects it before anything is registered in
r240_concept_chunks.md. Gold (TAG, gold spans, judge) appears only in scoring and in the Stage 0 oracle. The Stage 0 oracle is a
diagnostic ceiling and is never part of the method.

Read for this proposal: the registry sections R4-R6 (registration, result, diagnosis), R20 (registration, implementation readings,
AMENDMENT, result, failure diagnosis), R24 (registration, Stage 0, verification), R25 / R25b / R25c (registration, result, reading),
and the R14 / R15 registrations. Code read: experiments/v3/diag/r240_hgen.py, r240_cgen3.py (Gram3), r240_cgen6.py (Gram6),
r240_cgen7.py (Gram7), r240_cgen8.py (Gram8), r240_r25c.py, r240_r24d.py (ctype), r234_grammar2.py (header, gold);
src/trellis2/trellis3.py (descriptions: `_surface`, `_context`, `_content`, `_own_ctx`, `_cc_ids`, `ctx_attrs` / `cnt_attrs` at
l.370-382) and src/trellis2/trellis3_r233.py; cfg_w5.json.

---

## 1. What a rule part is today, in code

The R20 tables are built once from committed records (`R3.committed(e)`) by `Gram3.__init__` (r240_cgen3.py l.34-67):
- `rules[K][(pl, pr)]`: K = `kname(e)`, the content concept of composite e. Its parts are named by `part(p)`.
- `roots[K]`: the same for whole-sentence composites.
- `words[C][w]`: C = `cname(e)` of a word record.
- `chunks[C][K]`: a composite e with context name C = `cname(e)` and content name K.

R20 (`HGen`, r240_hgen.py) expands a part whose name starts with "K" through `rules[K]` and a part whose name starts with "C"
through `words[C]` (a word slot) or `chunks[C]` (a chunk). The two namings differ only in `part()`:

- **content naming** (`Gram7`, k=2, arm `h:content:16:0`). A composite part is named `kname(part)`: the first content-tree node on
  the part's leaf-to-root path that holds at least 2 distinct word yields. The content description (`_content`, trellis3.py l.826)
  is L / R (the parts' context-concept bags) plus LC / RC (the parts' content concepts). So a content concept groups units by
  their makeup. An NP+with unit `[[the boy] [with a dog]]` has LC = an NP concept and RC = a PP concept. A plain NP `[the boy]` has
  word parts. They never share a node at k=2, and at the coarse levels R6 tried (k_K up to 512) a part class still holds 1.1-1.2
  tag shapes. A content-named part therefore expands only into units of the same makeup as its filler. Swapping in a
  different-shaped unit is impossible by construction (the R4 diagnosis).
- **context naming** (`Gram8`, kc=2, arm `h:context:4:0`). Every part is named `cname(part)`: the first context-tree node with at
  least 2 distinct fillers. The part expands through `chunks[C]`. A context record's description (`_context`, l.849; cfg_w5:
  window 5, donate on, story_facet on) is l5..l1, r1..r5 as raw tokens, plus `cc` (the unit's own content concept) and `pv` (blank
  here). So a context concept at kc=2 is a place defined by about ten surrounding tokens. Those tokens span the siblings and the
  parent: the object slot of "the boy that runs chases _" and of "the boy chases _" differ at l2-l5. A context-named part takes
  only fillers seen in nearly the same lexical surroundings, which also fixes the rest of the sentence's structure. R5 (42% chunk
  expansions) and R25c (0 new TAG patterns with a perfect word oracle) show the result: it reshuffles training structures.
  Coarser kc mixes categories (R5 dev kc=32: syn share .558). Coarse context nodes merge complete with incomplete prefixes (R5
  diagnosis) and VPs with object-PPs, because an object-PP occurrence and a VP occurrence share l1 and r1..r5 (R24 / R25).

Neither hierarchy has a concept for **what kind of thing a unit is, judged by where its type stands**. The content tree categorises
by makeup and the context tree categorises single occurrences by their lexical surroundings. A CFG nonterminal (NP) is neither of
these. It is the class of fillers that substitute for each other, and the same class is shared by the subject rule, the object
rule and the recursion NP -> NP PP. That sharing is what lets a CFG put NP+with in an object position where only plain NPs were
seen, and it is the thing R20's names lack.

## 2. The mechanism (one principle)

**Principle.** A rule part is named by the KIND of its filler. Two units are of one kind when their types have stood in a common
place. A place is the unit's outside, its frame, and never its makeup. This is Harris's substitution relation in the form of
Clark & Eyraud (2007, substitutable languages): one shared context makes two strings congruent, and congruence is closed
transitively. Here "context" is the context tree's own notion of place, so the definition is graded and not exact-string.

**In code** (a new table builder; learner, storage, parser and R20 all unchanged):

```
class Gram26(R7.Gram7)            # experiments/v3/diag/r240_r26.py (proposed)
  types:  T(e)  = self.kname(e)                       # the Gram7 content name (k=2) of a committed composite e
  place:  P(e)  = node at band b_f on L.ctx.categorize(frame(e))
          frame(e) = {a: v for a, v in e.ctx.items() if a[0] in "lr" and a[1:].isdigit()}
                     # the window only, as Trellis3._own_ctx (l.818) builds it: no cc, no pv
          b_f in {leaf, 12, 8} bits (dev-chosen, Stage 1/2); a sort is read-only (no marks, no repair)
          the whole-experience span (0, n) has no place (its outside is empty: BOS..EOS only), so it links nothing
  kinds:  union-find over the bipartite graph {T(e) -- P(e)} for every committed composite e (any committed mass links)
          kind(T) = the connected class of T
  part(p): composite p -> T(p) if kind(T(p)) holds one type          (identical to Gram7)
                          ("C", "q%d" % kind(T(p))) otherwise         (a kind name: no word fillers)
           word p      -> Gram7's cname(p)                            (unchanged)
  chunks[("C","q%d" % q)][K] += 1 for every committed composite e with T(e) = K in kind q
  rules / roots / words: Gram7's, unchanged (rules stay owned by content concepts K)
```

R20 is untouched. A kind name starts with "C", so `HGen` expands it through `chunks[q]` (words[q] is empty) exactly as it expands a
context part. The only side effect is `minlen` (r240_hgen.py l.47), which gives a "C" part a minimum yield of 1 where a "K" part
gets 2. That number feeds the feasibility check only, and it is stated here.

**Why a part can now take material never seen in its position.** Take a training set with "the boy with a dog runs" (NP+with,
subject only), "the cat runs" and "the girl chases the cat". The subject frames of the first two are the same ("BOS.. _ runs EOS.."),
so T(the boy with a dog) and T(the cat) share a place and become one kind q. The object part of the "chases the cat" rule has
filler type T(the cat), so it is named q, and `chunks[q]` contains T(the boy with a dog). R20 can then write "the girl chases the boy
with a dog". The same rule lets a subject part take NP+RC types and makes the NP -> NP PP recursion available wherever an NP stood.

Each part's choice is also independent of the structure around it. A kind is a class of types, not a lexical surrounding, so
subject variants and object variants recombine freely. That independence is what new TAG patterns on g2 need: they are rare
combinations of subject (with / RC), object (with) and adverbial (at) options.

**Why type level and not occurrence level (what R5 / R6 lacked).** A single object-PP occurrence and a single VP occurrence share
l1 = noun and r1..r5 = EOS, which is the R24 / R25 confound. A place at b_f = leaf is about ten tokens. A VP's place has BOS within
l3-l4 ("BOS the boy _ EOS"). An object PP's place has a verb there ("the girl chases the boy _ EOS"). "BOS the boy [with a dog] EOS"
never occurs, so the two never share a fine place. Noun modifiers (with-PP, RC) do share fine places ("BOS the boy _ runs EOS") and
merge, and that merge is grammatical. The relation is strict per link (fine places) and general through closure (transitivity over
types). Coarse occurrence concepts (R5 kc=32) were neither.

**Constraints.**
- Representation, not generator: the change is what a part IS (a kind instead of a makeup class or an occurrence place). R20's
  procedure, settings, fill and backtracking are unchanged.
- Raw tokens only: places are window sorts in the learner's own context tree, and types are its own content names.
- Incremental: kinds are read from current memory, as every R4-R20 name is. An online version is a per-experience union-find update
  for the new committed composites, plus bounded re-sorting of drifted frames (repair_use style). It is not needed for the test.
- Domain-general: substitution by shared outside is the standard constituent-class criterion for characters (morphs after a common
  stem) and for chess (piece configurations in a common board context). Nothing in it refers to language.
- Two hierarchies only: no third tree and no word-type trees (unlike the substitution learner deleted on 2026-11-10).

**Honest caveat on "concept".** A kind is an equivalence class read off the two trees. It is not a Cobweb node. If the user requires
every name to be a tree node, the Cobweb-native variant is `donate_own=True` (an existing option: the content description gains `oc`,
its own frame concept), with parts named at a coarse content band. I expect that variant to fail as R6 did, because the content tree
splits on its four makeup facets before its one `oc` facet. That is why it is not the proposal.

**How R26 differs from earlier lines.** R4 equals R26 with singleton kinds, which is the removal control. R5 / R6 named parts by
occurrence places, whereas R26 names them by type classes linked through places. R8-R12 and R21-R23 changed word classes, and R26
leaves word slots untouched. R13-R19 and R14 / R15 changed the parse factor or storage, and R26 changes neither. R24 added stored
junction records, and R26 stores nothing.

## 3. Staged plan

Dev seeds 13/17/19. Test seeds **719/727/733/739/743/751**: absent from every earlier list and with no existing dumps under r240/
(checked by filename). Re-verify before registration. Paired t(5) 95% CIs, t = 2.571, mean +- half-width over 6 test seeds. The
count throughout is R20's amended H1 count: distinct g2 n=1000 sentences with a TAG pattern absent from training, judged syn or sem.

### Stage 0: ceilings first (diagnostic only; gold in naming; ~12 CPU-h)
Driver r240_r26s0.py, patterned on r240_r25c.py (monkeypatch `R7.Gram7`; `r240_hgen.py` unchanged). R20 content B=16 lc=0, g2
n=1000, dev seeds.

| arm | memory | part naming | purpose |
|---|---|---|---|
| A0 | gold units (Trellis3R233 force="gold") | Gram7 unchanged | identity: must reproduce R24 Stage 0 (0/0/0) exactly |
| A1 | gold units | composite part = its **gold slot label**; `chunks[label][K]` | does R20 generate new structures given category licences? |
| A2 | gold units | A1 + R25c prefix word oracle | separates word-choice errors from structure proposals |
| A3 | gold units | **R26 kinds**, b_f = leaf | the mechanism's ceiling with perfect units (no gold in naming) |
| A1-L, A3-L | current learner (cfg_w5) | as A1 / A3 (A1-L: gold label only where the learner's composite is a gold constituent, else Gram7 K) | report-only: are the learner's units a second blocker? |

Gold slot label of a committed composite (a, b) that is a gold span, using `r240_r24d.ctype`:
- NP-type (NP / NP+with / NP+RC) spanning the whole subject (0, subj_end): "NPs".
- NP-type directly after "with": "NPb", the bare NP the grammar puts inside a with-PP.
- Other NP-types: "NP".
- PP by first word: "with" -> "PPw", "at" -> "PPa", other -> "PPc".
- "RC" and "VP".

Non-gold composites keep their Gram7 K name. This is the grammar's own nonterminal inventory, so A1 is a PCFG sampler over gold
nonterminals with the learner-style K bundles inside.

**Reading rules (fixed now).**
- R0a: if A1 < 3.33 per seed (mean) AND A2 writes fewer than 10 distinct new TAG patterns per seed (any judge), then R20's procedure
  cannot produce new structures even with category-level names. **The generator is the blocker.** R26 stops and section 5 applies.
  If A2 proposes many new patterns that the judge rejects, the limit is R20's fill and its commitment order, which is still a
  generator-level conclusion.
- R0b: if A1 (or A2) >= 3.33, category licences are sufficient. Continue only if A3 >= max(3.33, 0.5 x A1). Otherwise kinds do not
  recover enough of the categories even from perfect units, and R26 stops.
- A1-L and A3-L are reported only. If A1-L is far below A1, the learner's units (prefix-shaped on some seeds, per the R20 diagnosis)
  are a second blocker that R26 does not address. Say so before Stage 2.

### Stage 1: no-generation gate (learner memory, cfg_w5; dev seeds; g2 n=1000 gate, g1 n=1000 health; ~4 CPU-h)
Build `Gram26` for b_f in {leaf, 12, 8}, plus two controls:
- **removal**: singleton kinds, i.e. Gram7.
- **null**: a size-matched random partition of the types. Same number of kinds and same size distribution, with membership
  permuted at random within strata of modal yield length (raw tokens), seeded.

Gold scores only:
- **L1 cross-position licence**: over rule parts whose filler is a gold object NP ("NP"), the share whose name licenses at least one
  type K with a committed NP+with instance never filed under that part's own type at that rule. Likewise for subject parts ("NPs")
  and NP+RC types. Report the mean of the two.
- **L2 licence precision**: chunk-mass-weighted share of (part, licensed K) pairs over gold-constituent parts where K's majority gold
  label is admissible at the part's label. Admissible: NPs <- {NPs, NP, NPb}; NP <- {NP, NPb}; every other label <- itself. A
  non-constituent K counts as inadmissible.
- **Percolation**: the largest kind's share of committed composite mass.

Gate for each b_f (only passing values go to Stage 2):
- L1 >= max(.35, removal + .30), with R26 > removal on 3/3 seeds.
- L2 >= removal - .05, and L2 - null >= .15.
- Largest kind <= .25 of the mass.
- g1 health: g1 L2 >= removal - .05.

If no b_f passes: report and stop. No re-tuning.

### Stage 2: generation (only if Stage 0 allows and Stage 1 passes)
**Dev** (~20 CPU-h): b_f in {passing} x lc in {0, 1}, B = 16, dev seeds, g1 / g2 x n = 125 / 1000. Choice uses R20's amended
rule: maximise the g2 n=1000 new-structure syn-consistent mean, subject to syn share >= word generator - .03 in every cell. If no
setting qualifies, fall back to the largest minimum margin. Ties go to the larger syn+sem total. The choice is written to the
registry before any test job.

**Test** (~27 CPU-h). Test seeds, g1 / g2 x n = 125 / 1000. Arms:
- R26 at the chosen setting.
- Removal: the current learner's R20-content at B16 lc0, i.e. the registered R20 arm.
- Null: kinds at R26's setting.
- New word-generator dumps on the same seeds.

PASS needs all of:
- **H1a**: count(R26) > count(removal), CI excluding 0.
- **H1b (goal)**: count(R26) > count(word generator), CI excluding 0. The word generator was 13.3 on R20's seeds.
- **H2**: syn share >= word generator - .03 in every (grammar, size) cell.
- **H3**: count(R26) > count(null), CI excluding 0.
- **H4 (g1 non-regression)**: g1 syn share >= removal - .03 and g1 distinct new syn-consistent >= .9 x removal, at both sizes.
- **H5 (novelty from kinds)**: >= 80% of R26's new-structure syn-consistent sentences have a derivation in which a kind part expands
  to a type never filed under its filler's type at that rule (logged as in R5's W7).
- **H6**: parse consistency as in R20's H6.
- **H7**: >= 50% of them at word edit distance >= 2.

If H1a, H3 and H5 pass but H1b fails, the result is reported as "mechanism supported, goal not met". It is not a PASS. An Opus
adversarial review follows any PASS before it counts.

**Psych non-regression.** The learner, its storage and its parse are unchanged, so every psych result is identical by construction.
Verify with one identity check: records and stats equal to the R25c current-learner rebuild on g2 s13 n=1000. g1 non-regression is
H4.

**Compute.** Stage 0 ~12 CPU-h, Stage 1 ~4, Stage 2 dev ~20, test ~27: ~63 CPU-h in total, CPU only, about 4-6 h wall as arrays.
Stage 0 alone decides whether anything else is worth running.

## 4. Risks and what falsifies R26

1. **R20 itself.** A0-A2 settle this before any learner work (R0a).
2. **Percolation on learner units (the most likely failure).** The R5 diagnosis found complete and incomplete prefixes ("a boy
   cooks" / "a boy that cooks") standing in the same place. One shared fine place merges their kinds, and the closure spreads the
   merge. The R24 / R25 verbless outputs would then come back through kinds. Stage 1 L2, the null margin and the percolation cap
   catch this. A3 >> A3-L is the signature.
3. **Too sparse.** At b_f = leaf, kinds may stay near-singleton (L1 fails). At coarser b_f, precision may fall. If no b_f satisfies
   both, the relation is too all-or-nothing on 1,000 sentences.
4. **Agreement.** Kinds merge singular and plural NPs (they share object places). Only the fill's left-context reader (5 words)
   restores agreement, and it cannot see past a long RC. Expect more 'agreement' errors, against H2.
5. **g1 overgeneration** (H4).
6. **Not Cobweb-native** (section 2 caveat). It is a user decision, not a technical risk.

**Falsified if:**
- Stage 0 A3 < max(3.33, .5 x A1) with A1 high: shared places do not recover categories even from gold units.
- Stage 1 fails L1 or L2 or the null margin: kinds are not substitution classes on the learner's units.
- Stage 1 passes but H1a or H3 fails: kinds that score well offline still do not let R20 write consistent new structures.
- H3 fails alone: bigger classes, not shared distribution, produced the novelty.

## 5. Honest assessment: can R20 do strong generation at all?

My reading is that **R20 is not incapable in principle.** With lc = 0 it is a PCFG sampler: a stack of parts, each expanded
independently by counts. A PCFG sampler writes new structures exactly when its nonterminals are shared across rule positions.
Every R4-R25 naming lacked that sharing: content names are makeup and context names are lexical surroundings. R25c shows that
nothing about word choice rescues this, and it does not show that the procedure is the cause. A1 tests the procedure directly and
cheaply.

I would not bet much past Stage 0, though:
- P(A1 passes): about .7.
- P(A3 passes): about .5.
- P(full test PASS including H1b > word generator): about .1-.15.

The reasons for the low end are risk 2 and risk 4. Kinds inherit every defect of the learner's units (R5, R20 diagnosis). Left-to-right
commitment with a 5-word reader cannot enforce agreement across the very constructions (RC subjects) that make g2 structures new.
The word generator wins on exactly these sentences without any rules.

**If A1 fails (R0a), R20's top-down expansion is the blocker in principle.** With gold nonterminals it would still write no
consistent new structures. Commit-once, left-to-right expansion with local backtracking cannot coordinate distant choices, so it
can only realise structures whose every choice is locally licensed by seen material. The user's NeurIPS route (memory
project_trellis_v2_cogsci27: diffusion proposes the chunk / concept sequence and a token splitter refines coarse to fine) is then
the better bet, for three reasons:
- It gets substitutability as graded similarity in learned embeddings, from parameter sharing, rather than as discrete classes
  that percolate or stay singleton.
- Denoising revisits every position, so agreement and long-range consistency are repaired globally, not by local backtracking.
- The splitter keeps the hierarchical, concept-steered order the user wants.

That route gives up Cobweb-node interpretability, and per the user's plan it starts after the CogSci write-up. A lighter
intermediate step is a generator that scores whole candidates (sample many R20 or kind-based derivations and keep the best under
the learner's parse). That changes R20's procedure, so it would need the user's explicit permission.

**Recommendation.** Register and run **Stage 0 only** (~12 CPU-h, a few hours of wall time). Its reading rules decide between
R26 Stage 1 and closing the R20 / g2 line in favour of the NeurIPS model. g2 syntax is not in the CogSci paper (semantics + psych),
so none of this should displace CogSci work before the Jan 10 freeze.

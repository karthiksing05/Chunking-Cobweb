# R23 D3 proposal: graded frame clustering of word types with Cobweb (design only; nothing built or run)

## Problem
R22 used raw whole-sentence frames. They rarely recur on g2, so 80% of verb types get no class. D2 rewrote the frames into
classes, which raised coverage. But hard union-find takes the transitive closure: one shared frame joins two classes, and on g2
one class grew to 52 nouns. With m=2, purity comes back but coverage is lost. The trade-off comes from the hard link, not from
the evidence. The fix keeps the evidence and lets Cobweb's category utility (CU) decide merges, so similarity is graded.

## Mechanism (representation only; raw tokens only; one pass)
- **Tree.** Each word TYPE is one instance (weight 1) in a separate *type tree*: Python `IncrementalCobwebTree`, Fisher CU,
  merge/split on, `exact_alone=True` (the setting the tree documents for bag instances).
- **Attributes.** Six positional attributes, L1 L2 L3 R1 R2 R3, for offsets -3..-1 and +1..+3; past the edge the value is
  `<s>` or `</s>`. Each value is a normalised bag: the type's distribution over what occurred at that offset so far. No
  whole-sentence frame is used. R22 diag found main objects at most 4 tokens from their verb.
- **Memory.** Per type and offset, a Counter of RAW neighbour tokens. It is never rewritten; descriptions are rendered from it.
- **Class-level values.** Neighbour u is written as c(u), its current class node id (u itself if unclassed). One shared context
  moves CU only a little, so no single frame chains two classes together.
- **Read-out of w's class.** On the path root..leaf(w):
  - *basic* cut: the node maximising Corter & Gluck's category utility P(C)·[EC(C) − EC(root)], with EC the tree's own `ec()`;
    the root is excluded and ties go to the shallower node.
  - *deep* cut: the deepest node holding at least 2 types.
  - A chosen node with 1 type means w is unclassed.
- **Per sentence s.**
  1. Read c(·) once from the current tree; it stays frozen for s (as in D2).
  2. Add s's raw neighbours to memory.
  3. Re-describe each distinct type of s: `unfit` the old description, then `ifit` the new one (as Trellis3._move does).
  4. Re-describe at most r=8 more types, round-robin, least recently described first. This bounded revision repairs class ids
     made stale by merges and splits; there is no batch pass and no fixed point.
- **Final classes** are read from the tree after the last sentence.
- **Circularity.** Ids are never fed back within a sentence. A stale id simply acts as a distinct value until it is refreshed.
  The raw memory keeps the evidence stable, so only its rendering lags.
- **In the learner (only if D3 passes).** The node id becomes the cc facet `f:<node>` where `Trellis3R240i._cc_ids` now puts
  the union-find root. R22's re-key (r=8) and X-perm control carry over.

## Settings (exactly 3)
- **S1 raw+basic:** raw neighbour values. This is the Redington-style reference and removes bootstrapping.
- **S2 class+basic:** the proposal.
- **S3 class+deep:** removes the basic-level read-out.

D2's hard union-find numbers (in d2.txt, copied, not re-run) are the removal control for graded clustering.

## Prior art (honest)
- S1 is Redington, Chater & Finch (1998), building on Finch & Chater (1992) and Schütze (1993): positional context
  distributions clustered hierarchically. Here Cobweb replaces average linkage and runs online.
- S2's bootstrapping, where contexts are redefined over the current clusters, is close to Clark (2000, 2003) and Brown et al.
  (1992) class contexts; both run offline and iterate. Mintz (2003) frequent frames are the hard k=1 case.
- Incremental class induction exists too: Kiss (1973), Cartwright & Brent (1997).
- Cobweb (Fisher 1987), basic-level CU (Gluck & Corter 1985; Corter & Gluck 1992) and Cobweb over word-context windows
  (MacLellan lab) are prior art.
- New is only the combination: online, bounded-refresh, class-bootstrapped Cobweb clustering of types, whose class becomes a
  concept facet inside TRELLIS's chunk learner.

## Risks (stated before running)
1. **The basic cut may land on part of speech.** L1 and R1 (determiner/adjective, agreement) dominate EC, so the class can be
   "all singular nouns": full coverage, noun purity near .3.
2. **The deep cut may give pairs**, with trivially high purity. Class-size statistics are reported next to every purity.
3. **Order effects.** Early types are described from few occurrences, and round-robin only partly repairs this.
4. **The semtype signal sits in low-share attributes.** It is at L2/L3 (the object's verb) and R1/R2 (the subject's verb). If CU
   never splits on these, no setting passes. That is a real negative for local distributional evidence, not tuning.

## Compute
- 3 settings × 2 grammars × 3 dev seeds × 2 n = 36 runs.
- Per sentence: about 16 unfit+ifit calls on at most about 250 leaves, at about 5–20 ms each in Python. That is at most about
  6 min per n=1000 run, or about 2–3 CPU-h in total.
- One CPU array job on overcap (explicit -p/-A, --exclude=sky1, 8G), then aggregation on a compute node. No GPU.
- A later learner test would cost about what R22 did (about 39 CPU jobs, about 90 CPU-h).

# SNML objective in cobweb_cu (route A): specification and acceptance gate

Written 2026-12-04, before any code. User: "Let's go for A, ensuring that we have strong consistency throughout and ensuring mathematical
consistency with the lab's version."

## Goal

TRELLIS runs on `cobweb_cu` (Fisher category utility; branch trellis-discrete, now also trellis-main). The lab's library (cobweb-private
origin/main, merged into trellis-main at b0ddd8b) learns discrete concepts under a hyperparameter-free closed-vocabulary SNML-1 objective
(commit 8e48195). Route A ports THAT objective into `cobweb_cu` as an opt-in mode, so a TRELLIS comparison isolates the objective: every
other TRELLIS extension (passive counts, hidden values, unfit, relabel, sampled restructure) is unchanged.

## What must match the lab's version exactly (source of truth: origin/main src/cobweb_tree.cpp, src/cobweb_node.cpp, include/helper.h)

1. Per-attribute code length (learning): snml=true, `A log(sum_u g(n_u)) - sum_v n_v log g(n_v)`, g(n) = (n+1)^(n+1)/n^n with 0^0 = 1,
   evaluated with main's `snml_terms` (same table for small integers, same closed form otherwise, real-valued n allowed); hidden
   attributes and attributes absent from the concept cost 0.
2. Node cross-entropy and `compute_score(child, parent) = P(child|parent) * (CE(parent) - CE(child))`, P = N_child / N_parent;
   `partition_score = mean over the K children`; no branching-entropy term. Copy main's definitions of `cross_entropy` and the
   ConceptStats combination (node + merged sibling + candidate instance) exactly.
3. Operators: main's insert_only=True (default; internal nodes take BEST, split only at leaves) and insert_only=False (BEST / NEW /
   MERGE / SPLIT as `pu_for_insert/new/merge/split`), including main's choice rule and tie-breaking order where deterministic.
4. Inference probabilities (for TRELLIS's parser, second switch): open-alphabet escape SNML-1 as main's `log_prob(snml=True)`
   (`denom = sum_snml + 1`, unseen mass 1 / denom split as main does).

TRELLIS-specific score changes are OFF in SNML mode (`exact_alone` is a CU-specific rule; it raises an error if combined with SNML).
Fractional counts (posterior weights, normalised bags) go through the same formulas; main's code accepts real n.

## New options (all default off; defaults must reproduce today's trees bit for bit)

- `cobweb_cu`: `objective = "cu" | "snml"`, `insert_only = False | True` (only meaningful with snml; CU keeps its own operators).
- `src/trellis2/cu_cobweb.py` and the learner config: `tree_objective`, `tree_insert_only`; the parser's `log_prob`: `prob = "alpha" | "snml"`.
- Built on a new branch `trellis-snml` (from trellis-main) into `build-trellis-snml`; trellis-discrete and existing builds untouched.

## Acceptance gate (all must pass before any TRELLIS experiment uses the port)

- **G0 default identity:** with options off, `experiments/v3/diag/cwp_regress.py` output is identical to build-trellis-alone.
- **G1 score identity:** on 200 random discrete trees built by main's `CobwebTree(snml=True)` (integer and fractional weights, bag-valued
  attributes, hidden attributes), our port's `partition_score` and per-child `compute_score` for every internal node, and for candidate
  partitions (insert / new / merge / split of a probe instance), equal main's to relative 1e-6 (main stores some counts as float).
- **G2 tree identity:** the same instance streams (discrete; 50 streams x 300 instances; integer and fractional weights) fitted by main's
  `CobwebTree(snml=True, insert_only=True)` and by our port (`objective="snml", insert_only=True`) give identical trees (structure and
  counts) in at least 49/50 streams, and every mismatch is traced to a tie (equal scores within 1e-9) and documented. Repeat with
  insert_only=False.
- **G3 inference identity:** our SNML `log_prob` of probe instances at every node equals main's `CobwebNode.log_prob(snml=True)` to
  relative 1e-6.
- **G4 TRELLIS smoke:** the 300-sentence g2 learner of cwp_regress.py runs with `tree_objective="snml"` (both trees) and parses 20
  held-out sentences; no NaN/inf; report node counts and depths.
- Opus adversarial review of the port's math against main's source, before G1-G4 are counted.

## After the gate (registered separately, before running)

A factorial on TRELLIS: objective (CU vs SNML) x word naming (current vs type-level), scored by intrinsic consistency on g2, the G02
diagnostic (does the parse score discriminate; set-size dependence), and g1 non-regression. Unsupervised; gold only in the judges.

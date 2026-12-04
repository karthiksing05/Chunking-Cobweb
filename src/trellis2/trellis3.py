"""TRELLIS v3: v1's two hierarchies with chunk context, representations donated
between them, and inside-outside parsing.

Iterates directly on TRELLIS v1 (ACS paper): every element has a context
description (how it sits in the experience) and, if composite, a content
description (what it is made of); each kind is organised by its own Cobweb
hierarchy. v3 strengthens what each description holds and lets each hierarchy
name things in the other's terms:

* context instance: the surface window (two tokens either side, over the
  element's outermost positions); chunk context — the context concepts of its
  two children and, when the element is in the experience's analysis, of its
  parent and sibling; and its own content concept (donated from the content
  hierarchy);
* content instance: each part's context concept (as in v1), each part's content
  concept (donated back), and each part's height (v1's complexity tag).

Concepts are named at depths 1..D of their hierarchy, so a description can
match coarsely or finely. A composite's parts are the best sub-analyses of
their spans, found bottom-up.

Parsing is inside-outside over every analysis: each composite (span and split)
carries a factor 2^(gain / tau), its gain being how much better its content and
context descriptions are coded by the concepts they sort to than by the roots;
the posterior of every composite follows, and the reported analysis maximises
the expected number of correct composites. Descriptions that need an analysis
(parent, sibling) are left out while parsing: Cobweb sorts partial instances.

Learning stores, per experience, every word and (``store``) every composite
weighted by its posterior, every composite equally, or the best analysis only.
Stored descriptions are refreshed as the concepts they name move (bounded per
experience).
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

from .data import Tree
from .incremental_cobweb import CobwebNode, IncrementalCobwebTree

BOS, EOS, BLANK = "<s>", "</s>", "-"
LN2 = math.log(2.0)
CONST = "const"      # passive: constituent (posterior) mass of the stored elements
WORD = "word"        # passive: the word a context concept's word elements are (v1's content reference)
# generation statistics, held by the concepts themselves (passive: never sorted on)
FILL = "fill"        # at a context concept: the committed instances that stood there (("w", token) | ("c", content leaf id))
LPART, RPART = "lpart", "rpart"   # at a content concept: where its parts stood ((context leaf id, is primitive))
SENT = "sent"        # at a content concept: committed whole experiences below it (content leaf id)
NEXT = "next"        # at a content concept: the whole experiences that followed those below it (record id)


def log_prob(node: CobwebNode, x: dict, root: CobwebNode, alpha: float) -> float:
    """ln P(x | node), Laplace-smoothed, attributes independent; x may be partial.
    alpha < 0: a total pseudo-count |alpha| spread over the attribute's values
    (|alpha| / size each), so smoothing does not swamp small concepts when an
    attribute has many values."""
    total = 0.0
    for a, v in x.items():
        d = node.av.get(a, {})
        size = len(root.av.get(a, {})) + 1
        al = alpha if alpha >= 0 else -alpha / size
        if isinstance(v, dict):        # a bag: the expected log probability of its members
            total += sum(p * math.log((d.get(u, 0.0) + al) / (node.count + al * size)) for u, p in v.items())
        else:
            total += math.log((d.get(v, 0.0) + al) / (node.count + al * size))
    return total


def log_prob_snml(node, x: dict, root=None) -> float:
    """ln P(x | node) under open-alphabet escape SNML-1 (cobweb-private main's CobwebNode.log_prob(snml=True),
    computed by the compiled tree, which must use the SNML objective); x may be partial, a bag's members are
    weighted by their shares. ``root`` is unused (the tree keeps each attribute's vocabulary)."""
    return node.t.log_prob_snml(node, x)


def _bag(v) -> Dict[str, float]:
    if isinstance(v, dict):
        t = sum(v.values()) or 1.0
        return {u: p / t for u, p in v.items()}
    return {v: 1.0}


def _drift(old: dict, new: dict) -> float:
    """Mean total-variation distance between two descriptions, over attributes."""
    keys = set(old) | set(new)
    tot = 0.0
    for k in keys:
        a, b = _bag(old.get(k, {})), _bag(new.get(k, {}))
        tot += 0.5 * sum(abs(a.get(u, 0.0) - b.get(u, 0.0)) for u in set(a) | set(b))
    return tot / max(len(keys), 1)


def logsumexp(xs: List[float]) -> float:
    m = max(xs)
    if m == -math.inf:
        return -math.inf
    return m + math.log(sum(math.exp(x - m) for x in xs))


class Elem:
    __slots__ = ("span", "split", "token", "left", "right", "ctx", "cnt", "leaf", "cleaf", "weight",
                 "height", "gain", "par", "sib", "memo", "const", "used", "rid", "pas", "nbt", "win", "placed", "nbe", "chk")

    def __init__(self, span, split=None, token=None, left=None, right=None):
        self.span, self.split, self.token, self.left, self.right = span, split, token, left, right
        self.ctx = self.cnt = None
        self.leaf = self.cleaf = None
        self.weight = 0.0
        self.height = 0 if token is not None else 1 + max(left.height, right.height)
        self.gain = 0.0
        self.par = self.sib = None          # context concept ids of parent / sibling in the analysis
        self.memo = {}                      # concept ids found by sorting (valid while unstored)
        self.const = 0.0                    # its posterior of being a constituent (store "ccm")
        self.used = 0.0                     # 1 if it is in the analysis memory chose for its experience
        self.rid = None                     # its index in memory (stable; statistics refer to it)
        self.pas = []                       # the passive counts it contributed: (tree, attr, value, w)
        self.nbt = None                     # the words just outside it (neighbour_types), for refresh
        self.win = None                     # its raw surface window (window_names), for refresh
        self.placed = None                  # descriptions it was last placed or verified by (verify-drift)
        self.nbe = None                     # its same-width neighbours (neighbour_chunks), for refresh
        self.chk = -1                       # experience at which it was last re-described and verified (repair_use)


class _UseList(list):
    """The record list; while ``marking`` (generation), reading a record marks it used."""

    def __init__(self, owner):
        super().__init__()
        self.owner, self.marking = owner, False

    def __getitem__(self, i):
        e = super().__getitem__(i)
        if self.marking and isinstance(i, int):
            self.owner._used[id(e)] = e
        return e


class Trellis3:
    def __init__(self, depth: int = 3, alpha: float = 1.0, seed: int = 0, window: int = 2,
                 store: str = "posterior", tau: float = 1.0, chunk_context: bool = True,
                 donate: bool = True, refresh_budget: Optional[int] = 3000, min_weight: float = 1e-3,
                 bags: bool = True, children: Optional[bool] = None, spine: Optional[bool] = None,
                 neighbour_concepts: bool = False, neighbour_chunks: bool = False, donate_ctx: Optional[bool] = None,
                 donate_cnt: Optional[bool] = None, factor: str = "gain", support: float = 3.0,
                 naming: str = "depth", heights: bool = True, donate_own: bool = False,
                 refresh: str = "refit", readout: str = "mbr", cc_naming: Optional[str] = None,
                 word_cc: bool = False, boundary: str = "marker", type_names: bool = False, neighbour_types: bool = False,
                 type_top: int = 40, type_k: int = 8, type_key: str = "tokens",
                 word_content: Optional[str] = None, word_cnt: bool = False, restructure: str = "always", drift_tau: float = 0.25, word_name_bits: Optional[float] = None, tree: str = "python", tree_alpha: float = 1e-4, tree_fast: bool = True, band_bits: Sequence[float] = (1, 2, 4, 6, 8, 12), relational: Optional[str] = None,
                 rel_alpha: float = 0.5, rel_rounds: int = 2, nb_bits: Optional[float] = None,
                 nb_rare: Optional[int] = None, window_names: Optional[str] = None,
                 name_level: Optional[str] = None, name_mix_k: Optional[float] = None,
                 part_names: Optional[str] = None, verify_weight: str = "one",
                 ref_names: bool = False, repair_reached: int = 0, repair_use: int = 0,
                 repair_path: bool = False, repair_draws: int = 1, repair_now: bool = False,
                 story_facet: bool = False, exact_alone: bool = False,
                 search: str = "chart", beam: int = 8, hierarchy: str = "two",
                 gain_alpha: Optional[float] = None, gain_alpha_on: str = "content", conj: bool = False,
                 consist: Optional[str] = None, edge_once: bool = False,
                 tree_objective: str = "cu", tree_insert_only: bool = False, prob: str = "alpha"):
        # tree_objective ("cu" default | "snml") and tree_insert_only (False default; snml only): the compiled trees'
        # objective (cobweb-private main's closed-vocabulary SNML-1, with its operators), forwarded to both trees.
        # prob ("alpha" default | "snml"): the parser's node probabilities (log_prob in _gain and the readouts):
        # Laplace-smoothed with alpha, or open-alphabet escape SNML-1 (needs tree_objective="snml").
        if prob not in ("alpha", "snml"):
            raise ValueError("prob must be 'alpha' or 'snml'")
        if tree_objective not in ("cu", "snml"):
            raise ValueError("tree_objective must be 'cu' or 'snml'")
        if (tree_objective != "cu" or tree_insert_only or prob != "alpha") and tree != "cu":
            raise ValueError("tree_objective / tree_insert_only / prob run on the compiled tree (tree='cu')")
        if prob == "snml" and tree_objective != "snml":
            raise ValueError("prob='snml' needs tree_objective='snml'")
        if tree_objective == "snml" and exact_alone:
            raise ValueError("exact_alone is a category-utility rule and cannot be combined with tree_objective='snml'")
        self.tree_objective, self.tree_insert_only, self.prob = tree_objective, tree_insert_only, prob
        self._log_prob = log_prob if prob == "alpha" else self._log_prob_snml
        # gain_alpha: None = _gain as before; else a fixed TOTAL pseudo-count |gain_alpha| spread over each
        # attribute's values in _gain, for the content tree ("content") or both trees ("both")
        self.gain_alpha, self.gain_alpha_on = gain_alpha, gain_alpha_on
        # conj (r194): the context also carries the joined histories l2.l1, l3.l2.l1, .. and r1.r2, .. (up to the
        # window) as single attributes, so sorting and the fill read condition on the conjunction, backing off
        # along the path from conjunctive matches to single-word ones. Default off (no extra attributes).
        self.conj = conj
        # consist (r196, parse consistency): "parts" -- a word part's content facet (LC/RC) is the word itself, so
        # the content tree knows what a chunk is made of independently of where it stood; "cohesion" -- also adds
        # to each composite's factor the content tree's gain on the partial instance {LC, RC} (how strongly memory
        # binds the two parts, the window marginalised out), each concept's value probabilities backed off to its
        # parent's with one pseudo-count (the root's to uniform). Default None: unchanged.
        self.consist = consist
        # consist="cohesion_count" (r196b): the cohesion read from the stored content records themselves -- the
        # posterior-weighted co-occurrence of the two parts' identities (a word part: its token; a composite part:
        # its token string) over every composite stored in the content tree -- PMI shrunk to independence by one
        # pseudo-count, floored at 0: deterministic given the data, not given the tree's sort paths.
        self._coh = {"pair": {}, "l": {}, "r": {}, "n": 0.0}
        # edge_once (r196b): the window counts a sentence boundary once: the first slot past the edge reads the
        # marker, further slots are absent (not the marker again), in parsing and in storage. Default off.
        self.edge_once = edge_once
        self.depth, self.alpha, self.window, self.tau = depth, alpha, window, tau
        self.store, self.chunk_context, self.donate = store, chunk_context, donate
        self.refresh_budget, self.min_weight = refresh_budget, min_weight
        # bags: each facet that names a concept (a part, a child, the parent, the
        # sibling, the own content) is ONE attribute whose value is the bag of its
        # concept ids at depths 1..D, so every facet counts once in category
        # utility however many levels it names (else one attribute per depth).
        self.bags = bags
        # chunk context in two facets: the children's context concepts (fixed by
        # the chunk itself) and the spine, parent and sibling (from the analysis)
        self.children = chunk_context if children is None else children
        self.spine = chunk_context if spine is None else spine
        # the window at the level of categories: the context concepts of the
        # tokens just left and right of the span (known while parsing)
        self.neighbour_concepts = neighbour_concepts
        # donation's two directions: the element's own content concept into its
        # context; the parts' content concepts into the content
        self.donate_ctx = donate if donate_ctx is None else donate_ctx
        # neighbour_chunks: a context also names the units beside the element at its
        # own level: the adjacent span of the same width (cut at the experience's
        # edge), by the content concept of memory's best analysis of it (a word's
        # neighbour is a word). Same level, content only: nothing from above.
        self.neighbour_chunks = neighbour_chunks
        self.donate_cnt = donate if donate_cnt is None else donate_cnt
        self._word_ids: Dict[Tuple[tuple, int], List[str]] = {}
        # a chunk's factor in inside-outside: "gain" (against the roots) or
        # "code": log2 of the chunk's probability under memory, max over its
        # sorting path of share(C) P(x|C), in both hierarchies. Every full binary
        # analysis has n - 1 chunks, so a tree's weight is then the joint
        # probability of its chunks' descriptions, with no per-chunk baseline.
        self.factor = factor
        # "ccm" (Klein & Manning's constituent-context contrast, over Cobweb's
        # concepts): log2 [(constituent share of C) / (non-constituent share of
        # C)] at the deepest concept on the description's path holding at least
        # ``support`` elements, in both hierarchies; words count as constituents
        self.support = support
        # how a facet names a concept: "depth" (its concepts at depths 1..D) or
        # "path" (every concept on its path below the root, the own leaf left
        # out): shared ancestry at every granularity, no fixed depth; or "leaf":
        # the D concepts just above its own leaf (the substitutable granularity)
        self.naming = naming
        # the donated own-content facet in the context may be named differently
        # from the parts (it keeps fine detail; parts take one clean name)
        self.cc_naming = cc_naming or naming
        # a word's own content is the word itself: with word_cc its identity is
        # donated into its context description as the cc facet, as a chunk's
        # content concept is (otherwise a word's cc is blank)
        self.word_cc = word_cc
        # with word_cnt a word part's content facet (LC/RC) is the word itself, so
        # its identity lives on the content side (what a chunk is made of) and the
        # context tree can describe a word only by where it stands (word_cc off)
        self.word_cnt = word_cnt
        # naming="bands": a path is named by the first concept reaching each of these
        # information levels (-log2 of its share of the tree), so a name holds a
        # few concepts at matched resolution, not every concept on the path
        self.band_bits = tuple(band_bits)
        # the sentence boundary in a window: "marker" (<s> / </s>, a value many
        # instances share) or "missing" (the slot is simply not observed)
        self.boundary = boundary
        # type-level names (distributional, as in word2vec): a part is named by
        # the aggregate of the context paths of every stored instance of its
        # type (its token sequence; a word is the one-token case), not by the
        # one context it occurred in. Substitutable types then share names
        # wherever they occurred. The aggregate keeps its ``type_top`` heaviest
        # concepts.
        self.type_names, self.type_top = type_names, type_top
        # type_names="sample": a type keeps a weighted reservoir of ``type_k`` of
        # its stored instances; its name is the bag of the concepts on their
        # context leaves' current paths (records, so a moved record is followed;
        # never stale). type_key="concept": a composite's type is its content
        # concept (chunk type) and not its exact token string.
        self.type_k, self.type_key = type_k, type_key
        self.type_res: Dict[tuple, List[Tuple[float, "Elem"]]] = {}
        self._type_rng = random.Random(seed + 7)
        self.neighbour_types = neighbour_types
        # a neighbour's learned name keeps only the bands up to nb_bits (its
        # category; None: every band, which nearly identifies the word)
        self.nb_bits = nb_bits
        # nb_rare=n (brief T6): the neighbour facet only for elements whose own type has
        # been seen fewer than n times; a frequent type is described by its own window
        # (its evidence), a rare one borrows its neighbours' learned names
        self.nb_rare = nb_rare
        # window_names: the surface window at the level of learned categories. Each
        # neighbouring word is written as its learned name (bands up to nb_bits)
        # instead of its token; "near": the adjacent slots only, "all": every slot,
        # "far": every slot but the adjacent ones (those stay tokens).
        # A word with no name yet stays its token; the sentence markers stay markers.
        self.window_names = window_names
        # name_level="parent": a type's sampled name is the distribution of the parent
        # concepts of its sampled context leaves (the finest category the tree forms
        # around each instance, read from the current tree) instead of their band names
        self.name_level = name_level
        # name_mix_k=k (interdependence at readout): a word's name is its own sampled
        # name with weight n / (n + k) (n: how often it has been seen) plus, with the
        # rest, the names of the words that stood next to it, tagged by side. What is
        # stored in the trees is unchanged; rare words lean on their neighbours.
        self.name_mix_k = name_mix_k
        # story_facet: an experience that follows another (learn(follows=True)) gives
        # every element a context facet "pv", the bag of the previous experience's
        # words (a same-level chunk context one level up: the neighbouring sentence);
        # otherwise it is blank. Context concepts then also sort by what came before.
        self.story_facet = story_facet
        self._pv = None
        # part_names="bands": a chunk names its parts by their band names even when the
        # word's own representation (name_level / name_mix_k) is finer, so the content
        # tree generalises over parts while words are identified by the finer name;
        # part_names="own": a part is named by its own learned name (name_level) without
        # the neighbours' names mixed in (name_mix_k)
        self.part_names = part_names
        self.type_seen: Dict[tuple, float] = {}
        self.type_bag: Dict[tuple, Dict[str, float]] = {}
        # a word's content name: what it builds. Each word keeps a weighted
        # reservoir of ``type_k`` content leaves of the composites it is a direct
        # part of, tagged by side; its name is the bag of side-tagged concepts on
        # those leaves' current paths. "parts": a word part's LC/RC carry it;
        # "cc": the word's own content in its context is it; "cc+token": half
        # the token, half the bag.
        self.word_content = word_content
        self.word_res: Dict[str, List[Tuple[float, str, "Elem"]]] = {}
        # relational names (docs/RELATIONAL.md): a word's anchor v (where it
        # stands) and context role c (how it works as a neighbour) at the fixed
        # point v = a P + (1-a) A c, c = a P + (1-a) A^T v, read from the trees:
        # P from the word's sampled context leaves, A from those leaves' window
        # counts, A^T from a reservoir of the words that stood next to it.
        # "names": a word part's L/R is v; "window": a context also gets lc/rc,
        # the context roles of its outside neighbours; "both".
        self.relational, self.rel_alpha, self.rel_rounds = relational, rel_alpha, rel_rounds
        self.nb_res: Dict[str, List[Tuple[float, str, str]]] = {}
        # the parts' heights in the content (v1's complexity tag); without them a
        # part that recurses (an N' where an N stands) is named only by its concepts
        self.heights = heights
        # donation of the element's OWN context concept into its content (the
        # mirror of ``cc``): the context concept of its surface window, so a
        # content concept groups chunks by makeup and by where they occur
        self.donate_own = donate_own
        # how a stored instance whose named concepts moved is re-described:
        # "refit" (taken out and re-inserted) or "relabel" (its counts updated
        # in place on its own path; it stays where it was stored)
        self.refresh = refresh
        # refresh="drift" (lazy repair): a stored record whose description drifted by
        # more than drift_tau (mean total variation over attributes) is reassigned
        # (moved to where it now sorts); smaller drift is relabelled in place
        self.drift_tau = drift_tau
        # verify_weight="own": a reassignment check sorts the record at its own
        # (posterior) weight, the weight ifit placed it with; "one": at weight 1
        self.verify_weight = verify_weight
        # ref_names (update on read, docs/UPDATE_ON_READ.md): a stored record's
        # name-copying fields (parts' names L/R, parts' content LC/RC, a chunk's own
        # content cc) hold references into a shared name table that TRELLIS updates
        # after each experience; the trees apply name changes to a concept's counts
        # when a sort reaches it, so stored descriptions never go stale and no
        # refresh re-describes them (refresh_budget then only checks placement)
        self.ref_names = ref_names
        # repair_reached=k (repair where there is activity): after an experience,
        # the records stored at the leaves beside where its records were sorted (the
        # concepts its sorts just changed) are checked and moved if misplaced, at
        # most k per hierarchy
        self.repair_reached = repair_reached
        self._at: Dict[str, Dict[int, List[Elem]]] = {"ctx": {}, "cnt": {}}
        # repair_use=k (repair on use): every sort through a tree (learning, parsing,
        # prediction) marks the records stored under the concept it ends at, and
        # generation marks every record it draws; after each experience up to k of the
        # marked records (least recently checked first, each at most once per
        # experience) are re-described and moved if misplaced. Records nothing reaches
        # are left as they are. Use with refresh="verify", refresh_budget=0.
        self.repair_use = repair_use
        self._used: Dict[int, Elem] = {}
        # repair_path: a sort also uses every concept on its path (scoring reads
        # them all), so each concept a sort passed in the experience contributes one
        # record drawn from beneath it (a walk down by counts): repair in proportion
        # to how much each part of memory is used
        self.repair_path = repair_path
        self.repair_draws = repair_draws    # records drawn beneath each concept passed
        # repair_now: a stale record is repaired the moment a sort finds it: the records
        # at the leaf a sort ends at are re-described and re-sorted first (each at most
        # once per experience, up to repair_use per experience), and the sort is then
        # redone, so what it returns reflects current memory
        self.repair_now = repair_now
        self._now_count = 0
        self._passed: Dict[Tuple[str, int], object] = {}
        self._quiet = False                 # sorts made while repairing mark nothing
        # word_cc="name": a word's own-content facet keeps only the bands up to
        # word_name_bits (its category-level representation; None: all bands)
        self.word_name_bits = word_name_bits
        # the analysis read out of an experience: "mbr" (most expected correct
        # composites) or "regen" (the analysis whose chunks memory regenerates
        # most probably: the sum over its composites of log2 P(parts | content
        # concept), so unpacking the chunks gives back the experience)
        self.readout = readout
        # search: how an experience is analysed. "chart": every (span, split) scored and
        # inside-outside over all binary analyses; "beam": the ``beam`` best analyses
        # grown bottom-up, each join's chunk context its neighbours on that analysis'
        # frontier (_beam). beam=1 is the greedy parse.
        self.search, self.beam = search, beam
        d = [""] if bags else [str(k) for k in range(1, depth + 1)]
        surface = self._surface_names(window) + (self._join_names(window) if conj else ())
        chunk = (tuple(f"{p}{k}" for p in ("cl", "cr") for k in d) if self.children else ()) + \
            (tuple(f"{p}{k}" for p in ("par", "sib") for k in d) if self.spine else ())
        own = tuple(f"cc{k}" for k in d) if self.donate_ctx else ()
        neigh = self._neigh_names(d) \
            if (neighbour_concepts or neighbour_types or neighbour_chunks or relational in ("window", "both")) else ()
        self.ctx_attrs = surface + neigh + chunk + own + (("le", "re") if boundary == "edge" else ()) + \
            (("pv",) if story_facet else ())
        parts = tuple(f"{p}{k}" for p in ("L", "R") for k in d)
        given = tuple(f"{p}{k}" for p in ("LC", "RC") for k in d) if self.donate_cnt else ()
        self.cnt_attrs = parts + given + (("LH", "RH") if heights else ()) + \
            (tuple(f"oc{k}" for k in d) if donate_own else ()) + self._extra_cnt_names()
        if tree == "discrete":
            # cobweb-private's CobwebDiscreteTree (entropy category utility, alpha
            # pseudo-counts per value) in place of the pure-Python Fisher Cobweb
            from .discrete_cobweb import DiscreteCobwebTree
            self.ctx = DiscreteCobwebTree(self.ctx_attrs, seed=seed, alpha=tree_alpha)
            self.cnt = DiscreteCobwebTree(self.cnt_attrs, seed=seed + 1, alpha=tree_alpha)
        elif tree == "cu":
            # cobweb_cu (compiled Fisher Cobweb): the same trees as the Python one;
            # tree_fast=False gives its reference arithmetic (bit-identical to the
            # Python tree with tree_fast=False), True its fast path (same scores
            # up to rounding)
            from .cu_cobweb import CUCobwebTree
            self.ctx = CUCobwebTree(self.ctx_attrs, seed=seed, fast=tree_fast, objective=tree_objective, insert_only=tree_insert_only)
            self.cnt = CUCobwebTree(self.cnt_attrs, seed=seed + 1, fast=tree_fast, objective=tree_objective, insert_only=tree_insert_only)
        elif ref_names:
            from .ref_cobweb import NameTable, RefCobwebTree
            self.names = NameTable()
            self.ref_keys: set = set()
            self.ctx = RefCobwebTree(self.ctx_attrs, seed=seed, table=self.names)
            self.cnt = RefCobwebTree(self.cnt_attrs, seed=seed + 1, table=self.names)
            if not tree_fast:
                self.ctx.fast_ec = self.cnt.fast_ec = False
        else:
            self.ctx = IncrementalCobwebTree(self.ctx_attrs, seed=seed)
            self.cnt = IncrementalCobwebTree(self.cnt_attrs, seed=seed + 1)
            if not tree_fast:
                self.ctx.fast_ec = self.cnt.fast_ec = False
        # hierarchy (ablation): "two", the two trees; "shared", one tree that receives
        # a composite's content and context instances as two records; "joint", one tree
        # and one record per element holding both descriptions (a word's content
        # attributes are blank), with no own-content facet, since the instance holds
        # its own content. Both read every name from the one tree.
        self.hierarchy = hierarchy
        if hierarchy != "two":
            if tree != "cu":
                raise ValueError("hierarchy ablations run on the compiled tree")
            from .cu_cobweb import BlankFilledTree
            self.ctx = self.cnt = BlankFilledTree(self.ctx_attrs + self.cnt_attrs, seed=seed, fast=tree_fast, blank=BLANK,
                                          objective=tree_objective, insert_only=tree_insert_only)
        self.ctx.partial = self.cnt.partial = (boundary in ("missing", "edge"))
        # restructure="sample": a span stored with posterior weight w merges or
        # splits concepts with probability w (see IncrementalCobwebTree)
        self.ctx.sample_restructure = self.cnt.sample_restructure = (restructure == "sample")
        # exact_alone: a new concept is scored by what it holds (sum of squared bag
        # shares), so bag-valued descriptions are not filed as new leaves by default
        # True for both trees, or "content" / "context" for one of them.
        if exact_alone in (True, "context"):    # opt-in (older compiled trees lack the flag)
            self.ctx.exact_alone = True
        if exact_alone in (True, "content"):
            self.cnt.exact_alone = True
        self.rng = random.Random(seed)
        self.records: List[Elem] = _UseList(self) if repair_use else []
        self._rr = 0
        if repair_use:
            for which in ("ctx", "cnt"):
                self._hook(getattr(self, which), which)
        self.stats = {"experiences": 0, "words stored": 0, "composites stored": 0, "refreshed": 0}

    # ------------------------------------------------------------------ #
    # Descriptions
    # ------------------------------------------------------------------ #
    # attribute names (a relational domain names its own; trellis_graph.py)
    @staticmethod
    def _surface_names(window: int) -> tuple:
        return tuple(f"l{k}" for k in range(window, 0, -1)) + tuple(f"r{k}" for k in range(1, window + 1))

    @staticmethod
    def _join_names(window: int) -> tuple:
        return tuple(f"lj{k}" for k in range(2, window + 1)) + tuple(f"rj{k}" for k in range(2, window + 1))

    def _joins(self, x: dict) -> dict:
        """r194 (conj): add the joined histories to a description holding l1..lk / r1..rk: lj{k} = l_k.....l1,
        rj{k} = r1.....r_k, for every k up to the window whose parts are all present."""
        if not self.__dict__.get("conj"):
            return x
        out = dict(x)
        for side, pre in (("l", "lj"), ("r", "rj")):
            for k in range(2, self.window + 1):
                parts = [x.get(f"{side}{i}") for i in range(1, k + 1)]
                if all(p is not None for p in parts):
                    out[f"{pre}{k}"] = "\x1f".join(parts if side == "r" else parts[::-1])
        return out

    @staticmethod
    def _neigh_names(d) -> tuple:
        return tuple(f"{p}{k}" for p in ("lc", "rc") for k in d)

    @staticmethod
    def _extra_cnt_names() -> tuple:
        return ()

    def _surface(self, tokens, i, j) -> dict:
        x = {}
        for k in range(1, self.window + 1):
            if i - k >= 0:
                x[f"l{k}"] = tokens[i - k]
            elif self.boundary == "marker" and (i - k == -1 or not self.__dict__.get("edge_once")):
                x[f"l{k}"] = BOS
            if j + k - 1 < len(tokens):
                x[f"r{k}"] = tokens[j + k - 1]
            elif self.boundary == "marker" and (j + k - 1 == len(tokens) or not self.__dict__.get("edge_once")):
                x[f"r{k}"] = EOS
        if self.boundary == "edge":
            # whether a neighbour exists on each side, once per side; the
            # neighbour slots past an edge stay unobserved
            x["le"] = "edge" if i == 0 else "in"
            x["re"] = "edge" if j == len(tokens) else "in"
        return self._joins(x) if self.__dict__.get("conj") else x

    def is_sentence(self, e: Elem) -> bool:
        """A sentence-level element: nothing on either side."""
        if self.boundary == "edge":
            return e.ctx.get("le") == "edge" and e.ctx.get("re") == "edge"
        if self.boundary == "missing":
            return "l1" not in e.ctx and "r1" not in e.ctx
        return e.ctx.get("l1") == BOS and e.ctx.get("r1") == EOS

    def _ids(self, path: List[CobwebNode]) -> List[str]:
        ids = [f"c{n.id}" for n in path[1:self.depth + 1]]
        return ids + [BLANK] * (self.depth - len(ids))

    def _ctx_ids(self, e: Elem) -> List[str]:
        """An element's context concept, now: from its stored leaf, or by sorting."""
        if e.leaf is not None:
            return self._ids(self.ctx.ancestors(e.leaf)[::-1])
        if "ctx" not in e.memo:
            e.memo["ctx"] = self._ids(self.ctx.categorize(e.ctx))
        return e.memo["ctx"]

    def _cnt_ids(self, e: Elem) -> List[str]:
        if e.token is not None:
            return [BLANK] * self.depth
        if e.cleaf is not None:
            return self._ids(self.cnt.ancestors(e.cleaf)[::-1])
        if "cnt" not in e.memo:
            e.memo["cnt"] = self._ids(self.cnt.categorize(self._cq(e)))
        return e.memo["cnt"]

    def _ctx_name(self, e: Elem, part: bool = False) -> List[str]:
        """The ids a facet names an element's context concept by (``part``: as a
        chunk's part, which ``part_names`` may name more coarsely)."""
        if part and self.part_names == "bands" and (self.name_level or self.name_mix_k):
            keep = (self.name_level, self.name_mix_k)
            self.name_level = self.name_mix_k = None
            try:
                return self._ctx_name(e)
            finally:
                self.name_level, self.name_mix_k = keep
        if part and self.part_names == "own" and self.name_mix_k:
            keep = self.name_mix_k
            self.name_mix_k = None
            try:
                return self._ctx_name(e)
            finally:
                self.name_mix_k = keep
        if self.naming == "depth":
            return self._ctx_ids(e)
        if e.token is not None and self.relational in ("names", "both"):
            bag = self._rel_v(e.token, self.rel_rounds)
            if bag:
                return bag
        if self.type_names == "sample":
            bag = self._mixed_name(e.token) if (e.token is not None and self.name_mix_k) else self._res_bag(self._sample_key(e))
            if bag:
                return bag
        elif self.type_names:
            bag = self.type_bag.get(self._type_key(e))
            if bag:
                return dict(sorted(bag.items(), key=lambda kv: -kv[1])[:self.type_top])
        if e.leaf is not None:
            path = self.ctx.ancestors(e.leaf)[::-1]
        else:
            if "ctxp" not in e.memo:
                e.memo["ctxp"] = self.ctx.categorize(e.ctx)
            path = e.memo["ctxp"]
        return self._path_ids(path)

    def _res_bag(self, key, max_bits: Optional[float] = None) -> Optional[Dict[str, float]]:
        """P: the bag of concepts on a type's sampled context leaves' current paths
        (with ``max_bits``, under naming="bands", only the bands up to that level)."""
        res = self.type_res.get(key)
        if not res:
            return None
        bag: Dict[str, float] = {}
        keep = self.band_bits
        if max_bits is not None:
            self.band_bits = tuple(b for b in keep if b <= max_bits)
        for _, rec in res:
            leaf = rec.leaf                                 # where the record is now (reassignment moves it)
            if self.name_level == "parent":
                par = leaf.parent if not leaf.children else leaf
                ids = [f"c{par.id}"] if par is not None else [BLANK]
            else:
                ids = self._path_ids(self.ctx.ancestors(leaf)[::-1])
            for v in ids:
                bag[v] = bag.get(v, 0.0) + 1.0 / (len(ids) * len(res))
        self.band_bits = keep
        return dict(sorted(bag.items(), key=lambda kv: -kv[1])[:self.type_top])

    def _rel_mix(self, own: Optional[Dict[str, float]], nbrs: Dict[Tuple[str, str], float], role, k: int) -> Dict[str, float]:
        """a * own + (1 - a) * sum of the neighbours' bags (side-tagged, last hop only)."""
        a = self.rel_alpha if own else 0.0
        out: Dict[str, float] = {}
        for v, w in (own or {}).items():
            out[v] = out.get(v, 0.0) + a * w
        tot = sum(nbrs.values())
        for (side, u), w in nbrs.items():
            for v, x in role(u, k).items():
                key = side + ">" + v.split(">")[-1]
                out[key] = out.get(key, 0.0) + (1 - a) * x * w / tot
        s = sum(out.values())
        top = sorted(out.items(), key=lambda kv: -kv[1])[:self.type_top]
        return {v: w / s for v, w in top} if s > 0 else {}

    def _rel_v(self, w: str, k: int) -> Dict[str, float]:
        """Anchor name of word w after k rounds: where it stands, plus its neighbours' context roles."""
        cache = self.__dict__.setdefault("_rel_cache", {})
        if ("v", w, k) in cache:
            return cache[("v", w, k)]
        own = self._res_bag((w,)) or {}
        nbrs: Dict[Tuple[str, str], float] = {}
        if k > 0:
            res = self.type_res.get((w,), [])
            for leaf in (rec.leaf for _, rec in res):      # A: w's neighbours, from its leaves' window counts
                for a, side in (("l1", "L"), ("r1", "R")):
                    d = leaf.av.get(a)
                    if not isinstance(d, dict):
                        continue
                    for u, c in d.items():
                        if u not in (BOS, EOS) and isinstance(u, str):
                            nbrs[(side, u)] = nbrs.get((side, u), 0.0) + c / max(leaf.count, 1e-9) / len(res)
        out = self._rel_mix(own, nbrs, self._rel_c, k - 1) if nbrs else own
        cache[("v", w, k)] = out
        return out

    def _rel_c(self, u: str, k: int) -> Dict[str, float]:
        """Context role of word u after k rounds: its own placement plus the anchors of words next to it."""
        cache = self.__dict__.setdefault("_rel_cache", {})
        if ("c", u, k) in cache:
            return cache[("c", u, k)]
        own = self._res_bag((u,)) or {}
        nbrs: Dict[Tuple[str, str], float] = {}
        if k > 0:
            for _, side, w in self.nb_res.get(u, []):      # A^T: the words that stood next to u
                nbrs[(side, w)] = nbrs.get((side, w), 0.0) + 1.0
        out = self._rel_mix(own, nbrs, self._rel_v, k - 1) if nbrs else own
        cache[("c", u, k)] = out
        return out

    def _add_neighbour(self, u: str, side: str, w: str) -> None:
        """Word w stood on ``side`` of word u: a reservoir of type_k (side, w) per u."""
        res = self.nb_res.setdefault(u, [])
        key = self._type_rng.random()
        if len(res) < self.type_k:
            res.append((key, side, w))
        else:
            i = min(range(len(res)), key=lambda t: res[t][0])
            if key > res[i][0]:
                res[i] = (key, side, w)

    @staticmethod
    def _type_key(e: Elem) -> tuple:
        out, stack = [], [e]
        while stack:
            x = stack.pop()
            if x.token is not None:
                out.append(x.token)
            else:
                stack += [x.right, x.left]
        return tuple(out)

    def _sample_key(self, e: Elem) -> tuple:
        """A primitive's type is its token; a composite's is its token string, or
        with type_key="concept" its content concept (where it is or would be stored)."""
        if e.token is not None or self.type_key != "concept":
            return self._type_key(e)
        if e.cleaf is not None:
            return ("c", e.cleaf.id)
        if "cntp" not in e.memo:
            e.memo["cntp"] = self.cnt.categorize(self._cq(e))
        return ("c", e.memo["cntp"][-1].id)

    def _add_type(self, e: Elem) -> None:
        """Add a stored instance's context to its type: with type_names="sample"
        into a weighted reservoir of ``type_k`` stored records, read at their
        current context leaves (A-Res: key u ** (1 / weight), keep the largest),
        else into the full aggregate."""
        if self.type_names == "sample":
            if e.weight <= 0:
                return
            k = self._sample_key(e)
            self.type_seen[k] = self.type_seen.get(k, 0.0) + e.weight
            res = self.type_res.setdefault(self._sample_key(e), [])
            key = self._type_rng.random() ** (1.0 / e.weight)
            if len(res) < self.type_k:
                res.append((key, e))                       # the record: its name reads its current leaf
            else:
                i = min(range(len(res)), key=lambda t: res[t][0])
                if key > res[i][0]:
                    res[i] = (key, e)
            return
        bag = self.type_bag.setdefault(self._type_key(e), {})
        ids = self._path_ids(self.ctx.ancestors(e.leaf)[::-1])
        for v in ids:
            bag[v] = bag.get(v, 0.0) + e.weight / max(len(ids), 1)

    def _add_word_content(self, e: Elem) -> None:
        """A stored composite adds itself (read at its current content leaf) to the reservoirs of its word parts."""
        if e.weight <= 0 or e.cleaf is None:
            return
        for side, part in (("L", e.left), ("R", e.right)):
            if part.token is None:
                continue
            res = self.word_res.setdefault(part.token, [])
            key = self._type_rng.random() ** (1.0 / e.weight)
            if len(res) < self.type_k:
                res.append((key, side, e))
            else:
                i = min(range(len(res)), key=lambda t: res[t][0])
                if key > res[i][0]:
                    res[i] = (key, side, e)

    def _word_content_bag(self, token: str) -> Optional[Dict[str, float]]:
        """The bag of side-tagged content concepts a word's sampled composites sit under."""
        cache = getattr(self, "_wc_cache", None)
        if cache is not None and token in cache:
            return cache[token]
        res = self.word_res.get(token)
        if not res:
            return None
        bag: Dict[str, float] = {}
        for _, side, rec in res:
            ids = self._path_ids(self.cnt.ancestors(rec.cleaf)[::-1])
            for v in ids:
                bag[side + v] = bag.get(side + v, 0.0) + 1.0 / (len(ids) * len(res))
        out = dict(sorted(bag.items(), key=lambda kv: -kv[1])[:self.type_top])
        if cache is not None:
            cache[token] = out
        return out

    def _cnt_name(self, e: Elem, naming: Optional[str] = None) -> List[str]:
        naming = naming or self.naming
        if naming == "depth":
            return self._cnt_ids(e)
        if e.token is not None:
            return [f"w:{e.token}"] if self.word_cnt else [BLANK]
        if e.cleaf is not None:
            path = self.cnt.ancestors(e.cleaf)[::-1]
        else:
            if "cntp" not in e.memo:
                e.memo["cntp"] = self.cnt.categorize(self._cq(e))
            path = e.memo["cntp"]
        return self._path_ids(path, naming)

    def _path_ids(self, path, naming: Optional[str] = None) -> List[str]:
        naming = naming or self.naming
        inner = path[1:-1] if len(path) > 1 and not path[-1].children else path[1:]
        if naming == "leaf":
            # the D concepts nearest the element's own leaf (finest first)
            inner = inner[::-1][:self.depth]
        if naming == "basic" and inner:
            # the basic level (Corter & Gluck 1992): the concept on the path
            # maximising P(c) [sum P(v|c)^2 - sum P(v|root)^2], one categorical name
            root = path[0]
            base = root.sstot / max(root.count, 1e-9) ** 2

            def cu(n):
                return (n.count / max(root.count, 1e-9)) * (n.sstot / max(n.count, 1e-9) ** 2 - base)
            return [f"c{max(inner, key=cu).id}"]
        if naming == "bands" and inner:
            total, out, k = max(path[0].count, 1e-9), [], 0
            for n in inner:
                b = -math.log2(max(n.count, 1e-9) / total)
                while k < len(self.band_bits) and b >= self.band_bits[k]:
                    out.append(f"c{n.id}")
                    k += 1
            return out or [BLANK]
        if naming == "ipath" and inner:
            # each concept weighted by its information, -log2 of its share of
            # the tree in whole bits: shared coarse ancestry counts little
            total = max(path[0].count, 1e-9)
            return [f"c{n.id}" for n in inner
                    for _ in range(max(1, round(-math.log2(max(n.count, 1e-9) / total))))]
        return [f"c{n.id}" for n in inner] or [BLANK]

    def _cc_ids(self, e: Elem):
        if e.token is not None and self.word_content in ("cc", "cc+token"):
            bag = self._word_content_bag(e.token)
            if bag:
                if self.word_content == "cc":
                    return bag
                tot = sum(bag.values())
                out = {v: 0.5 * w / tot for v, w in bag.items()}
                out[f"w:{e.token}"] = 0.5
                return out
        if e.token is not None and self.word_cc == "cat":
            # a word identified by its learned category: one stable value, its most
            # common coarse concept (bands up to nb_bits), never its token
            bag = self._window_name(e.token)
            return [max(bag.items(), key=lambda kv: kv[1])[0]] if bag else [BLANK]
        if e.token is not None and self.word_cc == "name":
            # a word identified by its learned representation: its type name (where
            # its type has stood, read through the current context tree), not its token
            bag = self._res_bag(self._sample_key(e), self.word_name_bits)
            return bag if bag else [BLANK]
        if e.token is not None and self.word_cc:
            return [f"w:{e.token}"]
        if self.cc_naming == "tokens":
            # what a chunk is made of, in the same vocabulary as a word's own
            # content: the bag of its tokens (a word is the one-token case)
            out, stack = [], [e]
            while stack:
                x = stack.pop()
                if x.token is not None:
                    out.append(f"w:{x.token}")
                else:
                    stack += [x.right, x.left]
            return out
        return self._cnt_name(e, self.cc_naming)

    def _facet(self, x: dict, name: str, ids: List[str]) -> None:
        """Write a facet's concept ids: one bag attribute, or one attribute per depth."""
        if self.bags and isinstance(ids, dict):            # a weighted aggregate (type names)
            tot = sum(ids.values())
            x[name] = {v: w / tot for v, w in ids.items()} if tot > 0 else BLANK
        elif self.bags:
            real = [v for v in ids if v != BLANK]
            bag: Dict[str, float] = {}
            for v in real:
                bag[v] = bag.get(v, 0.0) + 1.0 / len(real)
            x[name] = bag if real else BLANK
        else:
            ids = (list(ids) + [BLANK] * self.depth)[:self.depth]
            for k, v in enumerate(ids, 1):
                x[f"{name}{k}"] = v

    def _own_ctx(self, e: Elem, tokens=None) -> List[str]:
        """The context concept of the element's surface window (no donated facet)."""
        if "own" not in e.memo:
            x = {a: v for a, v in e.ctx.items() if a[0] in "lr" and a[1:].isdigit()}
            path = self.ctx.categorize(x)
            e.memo["own"] = self._path_ids(path) if self.naming in ("path", "ipath", "bands", "leaf", "basic") else self._ids(path)
        return e.memo["own"]

    def _content(self, e: Elem, sides: str = "LR") -> dict:
        """The content description (``sides="L"``: only the left part's facets, the
        partial instance of a composite whose left part is known)."""
        x = {}
        if self.donate_own and sides == "LR":
            self._facet(x, "oc", self._own_ctx(e))
        for p, part in (("L", e.left), ("R", e.right)):
            if p not in sides:
                continue
            self._facet(x, p, self._ctx_name(part, part=True))
            if self.donate_cnt:
                bag = self._word_content_bag(part.token) if (part.token is not None and self.word_content in ("parts", "cc", "cc+token")) else None
                self._facet(x, f"{p}C", bag if bag else self._cnt_name(part))
                if part.token is not None and self.__dict__.get("consist"):
                    self._facet(x, f"{p}C", [f"w:{part.token}"])
            if self.heights:
                x[f"{p}H"] = str(min(part.height, 4))
        return x

    def _context(self, tokens, e: Elem, analysed: bool) -> dict:
        """The context description; with ``analysed`` False the parts that need an
        analysis (parent, sibling) are left out (a partial instance)."""
        x = self._surface(tokens, *e.span)
        if self.window_names:
            e.win = {a: v for a, v in x.items() if a[0] in "lr" and a[1:].isdigit()}
            x.update(self._named_window(e.win))
        if self.neighbour_types:
            # the window at the level of types: each neighbouring word named by
            # the aggregate of where its type has occurred
            i, j = e.span
            e.nbt = tuple(tokens[pos] if 0 <= pos < len(tokens) else None for pos in (i - 1, j))
            self._nb_facets(x, e)
        elif self.relational in ("window", "both"):
            # the window at the level of roles: each outside neighbour named by its
            # context role (how it works as a neighbour), a same-level element
            i, j = e.span
            for p, pos in (("lc", i - 1), ("rc", j)):
                bag = self._rel_c(tokens[pos], self.rel_rounds) if 0 <= pos < len(tokens) else None
                self._facet(x, p, bag if bag else [BLANK])
        elif self.neighbour_chunks:
            for p, nb in zip(("lc", "rc"), e.nbe or (None, None)):
                self._facet(x, p, self._cc_ids(nb) if nb is not None else [BLANK])
        elif self.neighbour_concepts:
            i, j = e.span
            for p, pos in (("lc", i - 1), ("rc", j)):
                self._facet(x, p, self._word_concept(tokens, pos))
        if self.children:
            for p, part in (("cl", e.left), ("cr", e.right)):
                self._facet(x, p, self._ctx_ids(part) if part is not None else [BLANK] * self.depth)
        if self.spine:
            if analysed:
                for p, ids in (("par", e.par), ("sib", e.sib)):
                    self._facet(x, p, ids or [BLANK] * self.depth)
        if self.donate_ctx and (self.hierarchy != "joint" or e.token is not None):
            self._facet(x, "cc", self._cc_ids(e))
        if self.story_facet:
            self._facet(x, "pv", self._pv or [BLANK])
        return x

    def _window_name(self, token: str) -> Optional[Dict[str, float]]:
        """A window slot's learned name: a category, so the band names up to nb_bits
        even when words are represented by finer names (name_level / name_mix_k)."""
        cache = self.__dict__.setdefault("_nb_cache", {})
        if ("win", token) not in cache:
            keep = self.name_level
            self.name_level = None
            try:
                cache[("win", token)] = self._res_bag((token,), self.nb_bits)
            finally:
                self.name_level = keep
        return cache[("win", token)]

    def _named_window(self, win: dict) -> dict:
        out = {}
        for a, v in win.items():
            if v in (BOS, EOS) or (self.window_names == "near" and a[1:] != "1") or \
                    (self.window_names == "far" and a[1:] == "1"):
                out[a] = v
                continue
            bag = self._window_name(v)
            # one categorical value: the neighbour's most common coarse concept (a bag
            # re-sampled at every reading would make every stored context unique)
            out[a] = max(bag.items(), key=lambda kv: kv[1])[0] if bag else v
        return out

    def _mixed_name(self, token: str) -> Optional[Dict[str, float]]:
        cache = self.__dict__.setdefault("_nb_cache", {})
        if ("mix", token) in cache:
            return cache[("mix", token)]
        own = self._res_bag((token,)) or {}
        nbrs = self.nb_res.get(token, [])
        borrowed: Dict[str, float] = {}
        for _, side, w in nbrs:
            for v, x in (self._res_bag((w,)) or {}).items():
                key = side + ">" + v
                borrowed[key] = borrowed.get(key, 0.0) + x / len(nbrs)
        n = self.type_seen.get((token,), 0.0)
        a = n / (n + self.name_mix_k) if own else 0.0
        out: Dict[str, float] = {}
        for v, x in own.items():
            out[v] = out.get(v, 0.0) + a * x / (sum(own.values()) or 1.0)
        tb = sum(borrowed.values())
        for v, x in borrowed.items():
            out[v] = out.get(v, 0.0) + (1 - a) * x / tb
        out = out or None
        cache[("mix", token)] = out
        return out

    def _rare(self, e: Elem) -> bool:
        return self.nb_rare is None or self.type_seen.get(self._sample_key(e), 0.0) < self.nb_rare

    def _nb_facets(self, x: dict, e: Elem) -> None:
        if not self._rare(e):
            for p in ("lc", "rc"):
                self._facet(x, p, [BLANK])
            return
        for p, tok in zip(("lc", "rc"), e.nbt):
            bag = self._nb_name(tok) if tok is not None else None
            self._facet(x, p, bag if bag else [BLANK])

    def _nb_name(self, token: str) -> Optional[Dict[str, float]]:
        """A neighbouring word's learned name: with type_names="sample" the bag of
        concepts on its sampled context leaves' current paths (read once per
        experience), else the aggregate of where its type has occurred."""
        if self.type_names == "sample":
            cache = self.__dict__.setdefault("_nb_cache", {})
            if token not in cache:
                cache[token] = self._res_bag((token,), self.nb_bits)
            return cache[token]
        bag = self.type_bag.get((token,))
        return dict(sorted(bag.items(), key=lambda kv: -kv[1])[:self.type_top]) if bag else None

    def _word_concept(self, tokens, pos: int) -> List[str]:
        """The context concept of the token at ``pos`` (sorting its surface window);
        blank outside the experience."""
        if pos < 0 or pos >= len(tokens):
            return [BLANK] * self.depth
        x = self._surface(tokens, pos, pos + 1)
        return self._ids(self.ctx.categorize(x))

    def _full(self, x: dict, attrs) -> dict:
        """Complete an instance for storage (missing attributes blank; with
        boundary="missing" the surface slots beyond the experience stay out)."""
        if self.boundary in ("missing", "edge"):
            return {a: x.get(a, BLANK) for a in attrs if a in x or not (a[0] in "lr" and (a[1:].isdigit() or a[1:2] == "j"))}
        if self.__dict__.get("edge_once") and self.boundary == "marker":
            # edge_once counts the boundary once in SCORING (partial instances); the compiled tree stores complete
            # instances, so a stored record keeps the markers in the further slots, as without the flag
            x = dict(x)
            for a in attrs:
                if a not in x and a[0] in "lr" and a[1:].isdigit():
                    x[a] = BOS if a[0] == "l" else EOS
        return {a: x.get(a, BLANK) for a in attrs}

    # ------------------------------------------------------------------ #
    # Scoring and inside-outside
    # ------------------------------------------------------------------ #
    def _code(self, tree: IncrementalCobwebTree, x: dict) -> float:
        """max over x's sorting path (root included) of log2 [share(C) P(x|C)]."""
        root = tree.root
        if root.count <= 0:
            return 0.0
        best = -math.inf
        for node in tree.categorize(x):
            if node.count <= 0:
                continue
            best = max(best, (math.log(node.count / root.count) + self._log_prob(node, x, root, self.alpha)) / LN2)
        return best

    def _contrast(self, tree: IncrementalCobwebTree, x: dict) -> float:
        root = tree.root
        if root.count <= 0:
            return 0.0
        node = root
        for n in tree.categorize(x)[1:]:
            if n.count >= self.support:
                node = n
        c = lambda n: sum(n.pav.get(CONST, {}).values())
        cC, cR = c(node), c(root)
        dC, dR = max(node.count - cC, 0.0), max(root.count - cR, 0.0)
        eps = 0.5
        return math.log2(((cC + eps) / (cR + eps)) / ((dC + eps) / (dR + eps)))

    @staticmethod
    def _log_prob_snml(node, x, root, alpha) -> float:
        return log_prob_snml(node, x, root)

    def _climb(self, tree: IncrementalCobwebTree, x: dict) -> float:
        """v1's recognition at the climbing ancestor: log2 P(x|A) / P(x|root),
        A the deepest concept on x's sorting path holding at least ``support``
        instances (the root when none does: an unrecognised chunk scores 0)."""
        root = tree.root
        if root.count <= 0:
            return 0.0
        node = root
        for n in tree.categorize(x)[1:]:
            if n.count >= self.support:
                node = n
        if node is root:
            return 0.0
        return (self._log_prob(node, x, root, self.alpha) - self._log_prob(root, x, root, self.alpha)) / LN2

    def _gain_fixed(self, tree: IncrementalCobwebTree, x: dict) -> float:
        """_gain with a fixed TOTAL pseudo-count |gain_alpha| spread over each attribute's values:
        P(v|C) = (d + |a|/size) / (count + |a|), for the node and the root term."""
        root, A = tree.root, abs(self.gain_alpha)

        def lp(node):
            tot = 0.0
            for a, v in x.items():
                d = node.av.get(a, {})
                al = A / (len(root.av.get(a, {})) + 1)
                if isinstance(v, dict):
                    tot += sum(p * math.log((d.get(u, 0.0) + al) / (node.count + A)) for u, p in v.items())
                else:
                    tot += math.log((d.get(v, 0.0) + al) / (node.count + A))
            return tot
        base = lp(root)
        best = 0.0
        for node in tree.categorize(x)[1:]:
            if node.count <= 0:
                continue
            best = max(best, (math.log(node.count / root.count) + lp(node) - base) / LN2)
        return best

    def _gain(self, tree: IncrementalCobwebTree, x: dict) -> float:
        """Best over x's sorting path of log2 [share(C) P(x|C) / P(x|root)]; 0 at the root."""
        root = tree.root
        if root.count <= 0:
            return 0.0
        if self.gain_alpha is not None and (self.gain_alpha_on == "both" or tree is self.cnt):
            return self._gain_fixed(tree, x)
        base = self._log_prob(root, x, root, self.alpha)
        best = 0.0
        for node in tree.categorize(x)[1:]:
            if node.count <= 0:
                continue
            g = (math.log(node.count / root.count) + self._log_prob(node, x, root, self.alpha) - base) / LN2
            best = max(best, g)
        return best

    def _chart(self, tokens: List[str]):
        """All elements of an experience, bottom-up: words, then every composite
        (span, split) with its parts the best (Viterbi) sub-analyses; each
        composite's gain from both hierarchies."""
        n = len(tokens)
        words = []
        for i, w in enumerate(tokens):
            e = Elem((i, i + 1), token=w)
            e.ctx = self._context(tokens, e, analysed=False)
            words.append(e)
        best: Dict[Tuple[int, int], Tuple[float, Elem]] = {(i, i + 1): (0.0, words[i]) for i in range(n)}
        comps: Dict[Tuple[int, int, int], Elem] = {}
        for length in range(2, n + 1):
            for i in range(0, n - length + 1):
                j = i + length
                for k in range(i + 1, j):
                    a, b = best[(i, k)][1], best[(k, j)][1]
                    e = Elem((i, j), split=k, left=a, right=b)
                    e.ctx = self._surface(tokens, i, j)
                    e.cnt = self._content(e)
                    e.ctx = self._context(tokens, e, analysed=False)
                    e.gain = self._factor(e)
                    comps[(i, k, j)] = e
                    v = best[(i, k)][0] + best[(k, j)][0] + e.gain
                    if (i, j) not in best or v > best[(i, j)][0]:
                        best[(i, j)] = (v, e)
        if self.neighbour_chunks:
            # second pass: every element named with its same-width neighbours, read
            # from the first pass's best analyses (whose contexts lack them)
            def nbs(i, j):
                m = j - i
                return (best[(max(0, i - m), i)][1] if i > 0 else None,
                        best[(j, min(n, j + m))][1] if j < n else None)
            for e in words:
                e.nbe = nbs(*e.span)
                e.ctx = self._context(tokens, e, analysed=False)
            for (i, k, j), e in comps.items():
                e.nbe = nbs(i, j)
                e.ctx = self._context(tokens, e, analysed=False)
                e.memo.pop("ctx", None)
                e.gain = self._factor(e)
        self._best = best
        return words, comps

    def _beam(self, tokens: List[str]):
        """search="beam": analyses grown bottom-up in place of the chart. An analysis is
        a frontier of units; a step joins two adjacent units into a composite scored by
        its factor, named with its neighbours on that frontier (same level or below) as
        its chunk context. The ``beam`` best analyses survive each step; a composite's
        posterior is its share of the complete analyses (each 2^(score/tau)) holding it,
        so beam=1 is the greedy parse and a wide beam approaches inside-outside over the
        analyses it reached. Returns words, composites, posteriors, log Z and the best
        analysis' composites."""
        n = len(tokens)
        words = [Elem((i, i + 1), token=w) for i, w in enumerate(tokens)]
        for i, e in enumerate(words):
            if self.neighbour_chunks:
                e.nbe = (words[i - 1] if i > 0 else None, words[i + 1] if i + 1 < n else None)
            e.ctx = self._context(tokens, e, analysed=False)
        comps: Dict[Tuple[int, int, int], Elem] = {}

        def join(units, x):
            a, b = units[x], units[x + 1]
            key = (a.span[0], b.span[0], b.span[1])
            if key not in comps:                # first reached: parts and neighbours from that frontier
                e = Elem((key[0], key[2]), split=key[1], left=a, right=b)
                e.ctx = self._surface(tokens, key[0], key[2])
                e.cnt = self._content(e)
                if self.neighbour_chunks:
                    e.nbe = (units[x - 1] if x > 0 else None, units[x + 2] if x + 2 < len(units) else None)
                e.ctx = self._context(tokens, e, analysed=False)
                e.gain = self._factor(e)
                comps[key] = e
            return key, comps[key]

        beam = [(0.0, tuple(words), frozenset())]
        for _ in range(n - 1):
            cand = {}
            for score, units, keys in beam:
                for x in range(len(units) - 1):
                    key, e = join(units, x)
                    ks = keys | {key}           # the same composites make the same frontier
                    if ks not in cand:
                        cand[ks] = (score + e.gain, units[:x] + (e,) + units[x + 2:], ks)
            beam = sorted(cand.values(), key=lambda t: -t[0])[:self.beam]
        f = [s * LN2 / self.tau for s, _, _ in beam]
        logZ = logsumexp(f)
        post: Dict[Tuple[int, int, int], float] = {}
        for fi, (_, _, keys) in zip(f, beam):
            for key in keys:
                post[key] = post.get(key, 0.0) + math.exp(fi - logZ)
        best: Dict[Tuple[int, int], Tuple[float, Elem]] = {(i, i + 1): (0.0, words[i]) for i in range(n)}
        for (i, k, j), e in comps.items():
            if (i, j) not in best or e.gain > best[(i, j)][0]:
                best[(i, j)] = (e.gain, e)
        self._best = best
        return words, comps, post, logZ, sorted(beam[0][2], key=lambda t: (t[2] - t[0], t))

    def _factor(self, e: Elem) -> float:
        """A composite's factor in inside-outside, from both hierarchies."""
        if self.factor == "ccm":
            return self._contrast(self.cnt, e.cnt) + self._contrast(self.ctx, e.ctx)
        if self.factor == "regen":
            # content scored by how probably memory unpacks it
            return self._regen_bits(e) + self._gain(self.ctx, e.ctx)
        if self.factor == "deriv":
            return self._deriv_bits(e)
        if self.factor == "regen2":
            return self._regen_bits(e) + self._regen_tree(self.ctx, e.ctx)
        if self.factor == "climb":
            return self._climb(self.cnt, e.cnt) + self._climb(self.ctx, e.ctx)
        if self.factor == "code":
            return self._code(self.cnt, e.cnt) + self._code(self.ctx, e.ctx)
        if self.hierarchy == "joint":
            return self._gain(self.ctx, self._jx(e))
        if self.__dict__.get("consist") in ("cohesion", "cohesion_count"):
            return self._gain(self.cnt, e.cnt) + self._gain(self.ctx, e.ctx) + self._cohesion(e)
        return self._gain(self.cnt, e.cnt) + self._gain(self.ctx, e.ctx)

    @staticmethod
    def _ident(e: Elem) -> tuple:
        """What an element is made of: its tokens, left to right."""
        out, stack = [], [e]
        while stack:
            x = stack.pop()
            if x.token is not None:
                out.append(x.token)
            else:
                stack += [x.right, x.left]
        return tuple(out)

    def _coh_add(self, e: Elem, w: float) -> None:
        """r196b: count a stored composite's two parts' identities (weight = its storage weight)."""
        c = self._coh
        a, b = self._ident(e.left), self._ident(e.right)
        c["pair"][(a, b)] = c["pair"].get((a, b), 0.0) + w
        c["l"][a] = c["l"].get(a, 0.0) + w
        c["r"][b] = c["r"].get(b, 0.0) + w
        c["n"] += w

    def _coh_count(self, e: Elem) -> float:
        """r196b: log2 P(a, b) / P(a) P(b) over the stored composites' part pairs, P(a) = (count + 1/size) /
        (N + 1) per side, P(a, b) = (count + P(a) P(b)) / (N + 1); floored at 0."""
        c = self._coh
        N = c["n"]
        if N <= 0:
            return 0.0
        a, b = self._ident(e.left), self._ident(e.right)
        pa = (c["l"].get(a, 0.0) + 1.0 / (len(c["l"]) + 1)) / (N + 1.0)
        pb = (c["r"].get(b, 0.0) + 1.0 / (len(c["r"]) + 1)) / (N + 1.0)
        pab = (c["pair"].get((a, b), 0.0) + pa * pb) / (N + 1.0)
        return max(0.0, math.log2(pab / (pa * pb)))

    def _cohesion(self, e: Elem) -> float:
        """r196 (consist="cohesion"): best over the sorting path of the partial content instance {LC, RC} of
        log2 [share(C) P(LC, RC | C) / P(LC, RC | root)], P(v|C) = (count of v at C + P(v|parent)) / (count C + 1)
        (the root: (count + 1/size) / (count root + 1)); 0 at the root and for an element without both facets."""
        if e.token is not None or not e.cnt:
            return 0.0
        if self.__dict__.get("consist") == "cohesion_count":
            return self._coh_count(e)
        x = {a: e.cnt[a] for a in ("LC", "RC") if e.cnt.get(a, BLANK) != BLANK}
        if len(x) < 2:
            return 0.0
        path = self.cnt.categorize(x)
        root = path[0]
        N = root.count
        if N <= 0:
            return 0.0
        bags = {a: (v if isinstance(v, dict) else {v: 1.0}) for a, v in x.items()}
        prev = {}
        for a, bag in bags.items():
            d = root.av.get(a, {})
            S = len(d) + 1
            prev[a] = {u: (d.get(u, 0.0) + 1.0 / S) / (N + 1.0) for u in bag}
        proot = {a: dict(p) for a, p in prev.items()}
        best = 0.0
        for node in path[1:]:
            c = node.count
            if c <= 0:
                break
            cur, lr = {}, 0.0
            for a, bag in bags.items():
                d = node.av.get(a, {})
                cur[a] = {u: (d.get(u, 0.0) + prev[a][u]) / (c + 1.0) for u in bag}
                lr += sum(p * math.log(cur[a][u] / proot[a][u]) for u, p in bag.items())
            prev = cur
            best = max(best, (math.log(c / N) + lr) / LN2)
        return best

    def _inside_outside(self, n: int, comps):
        """Log inside/outside over binary analyses with factors 2^(gain/tau);
        returns the posterior of every composite and log Z."""
        f = {key: e.gain * LN2 / self.tau for key, e in comps.items()}
        ins = {(i, i + 1): 0.0 for i in range(n)}
        for length in range(2, n + 1):
            for i in range(0, n - length + 1):
                j = i + length
                ins[(i, j)] = logsumexp([f[(i, k, j)] + ins[(i, k)] + ins[(k, j)] for k in range(i + 1, j)])
        out = {(0, n): 0.0}
        for length in range(n, 1, -1):
            for i in range(0, n - length + 1):
                j = i + length
                o = out.get((i, j), -math.inf)
                for k in range(i + 1, j):
                    t = o + f[(i, k, j)]
                    for span, other in (((i, k), ins[(k, j)]), ((k, j), ins[(i, k)])):
                        out[span] = logsumexp([out.get(span, -math.inf), t + other])
        logZ = ins[(0, n)]
        post = {key: math.exp(f[key] + ins[(key[0], key[1])] + ins[(key[1], key[2])] + out.get((key[0], key[2]), -math.inf) - logZ)
                for key in comps}
        return post, logZ

    def _regen_bits(self, e: Elem) -> float:
        """log2 P(e's content | its content concept): how probably memory
        unpacks this chunk into these parts (the deepest concept on its sorting
        path holding at least ``support`` instances; the root when none does)."""
        if "regen" not in e.memo:
            root = self.cnt.root
            if root.count <= 0:
                e.memo["regen"] = 0.0
            else:
                node = root
                for c in self.cnt.categorize(self._cq(e))[1:]:
                    if c.count >= self.support:
                        node = c
                e.memo["regen"] = self._log_prob(node, e.cnt, root, self.alpha) / LN2
        return e.memo["regen"]

    def _deriv_bits(self, e: Elem) -> float:
        """One node of a derivation through both trees: log2 P(parts | content
        concept) plus log2 P(own content concept | context concept), the second
        read through the donated cc facet (the context concept sorted from the
        rest of the context instance, at the deepest supported level)."""
        if "deriv" not in e.memo:
            bits = self._regen_bits(e)
            cc = {a: v for a, v in e.ctx.items() if a.startswith("cc")}
            root = self.ctx.root
            if cc and root.count > 0:
                rest = {a: v for a, v in e.ctx.items() if not a.startswith("cc")}
                node = root
                for c in self.ctx.categorize(rest)[1:]:
                    if c.count >= self.support:
                        node = c
                bits += self._log_prob(node, cc, root, self.alpha) / LN2
            e.memo["deriv"] = bits
        return e.memo["deriv"]

    def _regen_tree(self, tree: IncrementalCobwebTree, x: dict) -> float:
        """log2 P(x | the deepest concept on x's path with at least ``support`` instances)."""
        root = tree.root
        if root.count <= 0:
            return 0.0
        node = root
        for c in tree.categorize(x)[1:]:
            if c.count >= self.support:
                node = c
        return self._log_prob(node, x, root, self.alpha) / LN2

    def _regen(self, n: int, comps, score=None) -> Tuple[Tree, List[Tuple[int, int, int]]]:
        """The analysis maximising the summed regeneration log probability of its chunks."""
        score = score or self._regen_bits
        best = {(i, i + 1): (0.0, None) for i in range(n)}
        for length in range(2, n + 1):
            for i in range(0, n - length + 1):
                j = i + length
                k = max(range(i + 1, j), key=lambda k: best[(i, k)][0] + best[(k, j)][0] + score(comps[(i, k, j)]))
                best[(i, j)] = (best[(i, k)][0] + best[(k, j)][0] + score(comps[(i, k, j)]), k)
        split, chosen = {}, []

        def walk(i, j):
            if j - i < 2:
                return
            k = best[(i, j)][1]
            split[(i, j)] = k
            chosen.append((i, k, j))
            walk(i, k)
            walk(k, j)
        walk(0, n)
        return Tree(n, split, {}, [(0, n)]), chosen

    def _mbr(self, n: int, post) -> Tuple[Tree, List[Tuple[int, int, int]]]:
        """The analysis maximising the expected number of correct composites."""
        span_post: Dict[Tuple[int, int], float] = {}
        for (i, k, j), p in post.items():
            span_post[(i, j)] = span_post.get((i, j), 0.0) + p
        best = {(i, i + 1): (0.0, None) for i in range(n)}
        for length in range(2, n + 1):
            for i in range(0, n - length + 1):
                j = i + length
                k = max(range(i + 1, j), key=lambda k: best[(i, k)][0] + best[(k, j)][0] + post[(i, k, j)])
                best[(i, j)] = (best[(i, k)][0] + best[(k, j)][0] + span_post[(i, j)], k)
        split, chosen = {}, []

        def walk(i, j):
            if j - i < 2:
                return
            k = best[(i, j)][1]
            split[(i, j)] = k
            chosen.append((i, k, j))
            walk(i, k)
            walk(k, j)
        walk(0, n)
        return Tree(n, split, {}, [(0, n)]), chosen

    def parse(self, tokens: Sequence[str], search: Optional[str] = None) -> dict:
        tokens = list(tokens)
        n = len(tokens)
        self._wc_cache = {}                 # word content names, read once per experience
        self._rel_cache = {}                # relational names likewise
        self._nb_cache = {}                 # neighbours' learned names likewise
        if (search or self.search) == "beam" and n >= 2:
            words, comps, post, logZ, chosen = self._beam(tokens)
            split = {(i, j): k for i, k, j in chosen}
            return {"tree": Tree(n, split, {}, [(0, n)]), "words": words, "comps": comps,
                    "post": post, "chosen": chosen, "logZ": logZ}
        words, comps = self._chart(tokens)
        if n < 2:
            return {"tree": Tree(n, {}, {}, [(0, n)] if n else []), "words": words, "comps": comps,
                    "post": {}, "chosen": []}
        post, logZ = self._inside_outside(n, comps)
        if self.readout in ("regen", "deriv"):
            tree, chosen = self._regen(n, comps, self._deriv_bits if self.readout == "deriv" else self._regen_bits)
        else:
            tree, chosen = self._mbr(n, post)
        return {"tree": tree, "words": words, "comps": comps, "post": post, "chosen": chosen, "logZ": logZ}

    # ------------------------------------------------------------------ #
    # Learning
    # ------------------------------------------------------------------ #
    def learn(self, tokens: Sequence[str], follows: bool = False) -> Tree:
        """One experience. ``follows``: it came right after the previous experience
        (the next sentence of a story); the previous whole experience then records
        this one as what followed it (NEXT, a same-level chunk context)."""
        tokens = list(tokens)
        if self.story_facet:
            prev = self.__dict__.get("_last_tokens")
            self._pv = list(prev) if follows and prev else None
            self._last_tokens = tokens
        r = self.parse(tokens)
        words, comps, post, chosen = r["words"], r["comps"], r["post"], set(r["chosen"])
        # chunk context from the analysis: parent and sibling of its elements
        node_of = {(e.span[0], e.span[0] + 1): e for e in words}
        for key in chosen:
            node_of[(key[0], key[2])] = comps[key]
            comps[key].used = 1.0
        for w in words:
            w.used = 1.0
        for (i, k, j) in chosen:
            parent = comps[(i, k, j)]
            for child, sib in ((node_of[(i, k)], node_of[(k, j)]), (node_of[(k, j)], node_of[(i, k)])):
                child.par, child.sib = self._ctx_ids(parent), self._ctx_ids(sib)
        if self.store == "ccm":
            # each span is one observation (as in the constituent-context model):
            # weight 1 shared among its splits by P(split | span), of which the
            # constituent share is the span's posterior
            span_post: Dict[Tuple[int, int], float] = {}
            for (i, k, j), p in post.items():
                span_post[(i, j)] = span_post.get((i, j), 0.0) + p
            weights = {}
            for (i, k, j), e in comps.items():
                sp = span_post.get((i, j), 0.0)
                weights[(i, k, j)] = post[(i, k, j)] / sp if sp > 1e-12 else 1.0 / (j - i - 1)
                e.const = post.get((i, k, j), 0.0)
        elif self.store == "posterior":
            weights = {key: p for key, p in post.items()}
        elif self.store == "all":
            weights = {key: 1.0 for key in comps}
        elif self.store == "none":                  # context tree only: no chunk is stored (ablation of the content hierarchy)
            weights = {}
        else:
            weights = {key: 1.0 for key in chosen}
        # words first, then composites bottom-up: content (so a context can name it), then context
        for e in words:
            e.weight = 1.0
            e.ctx = self._full(self._context(tokens, e, analysed=True), self.ctx_attrs)
            e.leaf = self.ctx.ifit(self._jx(e) if self.hierarchy == "joint" else e.ctx, 1.0)
            e.rid = len(self.records)
            self._at_add(e, "ctx")
            self._pas(e, "ctx", WORD, e.token, 1.0)
            if self.store == "ccm":
                e.const = 1.0
                self._pas(e, "ctx", CONST, "c", 1.0)
            if self.type_names or self.neighbour_types:
                self._add_type(e)
            if self.relational or self.name_mix_k:
                i = e.span[0]
                if i > 0:
                    self._add_neighbour(tokens[i - 1], "R", e.token)
                if i + 1 < len(tokens):
                    self._add_neighbour(tokens[i + 1], "L", e.token)
            self.records.append(e)
            self.stats["words stored"] += 1
        first = len(self.records)
        for key in sorted(comps, key=lambda t: (t[2] - t[0], t)):
            w = weights.get(key, 0.0)
            if w < self.min_weight:
                continue
            e = comps[key]
            e.weight = w
            e.rid = len(self.records)
            e.cnt = self._content(e)
            if self.ref_names:
                e.cnt = self._ref_content(e, e.cnt)
            if self.hierarchy == "joint":
                e.ctx = self._full(self._context(tokens, e, analysed=key in chosen), self.ctx_attrs)
                e.leaf = e.cleaf = self.ctx.ifit(self._jx(e), w)
            else:
                e.cleaf = self.cnt.ifit(e.cnt, w)
                if self.__dict__.get("consist") == "cohesion_count":
                    self._coh_add(e, w)
                e.ctx = self._full(self._context(tokens, e, analysed=key in chosen), self.ctx_attrs)
                if self.ref_names and self.donate_ctx and self.bags:
                    e.ctx["cc"] = self._ref(("cc", e.rid), e.ctx["cc"])
                e.leaf = self.ctx.ifit(e.ctx, w)
            self._at_add(e, "ctx")
            self._at_add(e, "cnt")
            if e.const > 0:
                self._pas(e, "cnt", CONST, "c", e.const)
                self._pas(e, "ctx", CONST, "c", e.const)
            if self.type_names or self.neighbour_types:
                self._add_type(e)
            if self.word_content:
                self._add_word_content(e)
            self.records.append(e)
            self.stats["composites stored"] += 1
        # what generation reads: the committed analysis as statistics of concepts
        for e in words:
            self._pas(e, "ctx", FILL, ("w", e.token), 1.0)
        whole = None
        for key in chosen:
            e = comps[key]
            if e.cleaf is None or e.leaf is None:
                continue
            # statistics name records (stable), not leaves (which reassignment moves)
            self._pas(e, "ctx", FILL, ("c", e.rid), 1.0)
            for a, part in ((LPART, e.left), (RPART, e.right)):
                if part.leaf is not None:
                    self._pas(e, "cnt", a, (part.rid, part.token is not None), 1.0)
            if e.span == (0, len(tokens)):
                self._pas(e, "cnt", SENT, e.rid, 1.0)
                whole = e
        prev = self.__dict__.get("_last_whole")
        if follows and prev is not None and whole is not None and prev.cleaf is not None:
            self._pas(prev, "cnt", NEXT, whole.rid, 1.0)
        self._last_whole = whole
        self.stats["experiences"] += 1
        pairs = self.__dict__.setdefault("_pair_counts", {})        # what stood next to what
        for ab in zip(tokens, tokens[1:]):
            pairs[ab] = pairs.get(ab, 0) + 1
        if self.repair_reached:
            self._repair(words + [comps[k] for k in comps if comps[k].rid is not None])
        self._refresh(first, tokens)
        return r["tree"]

    def _refresh(self, first: int, tokens) -> None:
        """Re-describe stored instances whose named concepts moved: the newest
        and a round-robin slice of the rest (``refresh_budget``)."""
        recs = self.records
        self._wc_cache = {}                 # re-read word content names after this experience
        self._rel_cache = {}
        self._nb_cache = {}
        if self.ref_names:
            self._update_names()
        b = self.refresh_budget
        if b is None or first <= b:
            todo = recs[first:] if b is not None and first > b else recs
        else:
            old = recs[:first]
            s = self._rr % len(old)
            todo = recs[first:] + (old[s:] + old[:s])[:b]
            self._rr = (s + b) % len(old)
        if self.repair_use:
            exp = self.stats["experiences"]
            for (which, _), top in self._passed.items():
                for _ in range(self.repair_draws):
                    nd = top
                    while nd.children:
                        ws = [max(c.count, 1e-9) for c in nd.children]
                        nd = self.rng.choices(nd.children, weights=ws)[0]
                    for e in self._at[which].get(id(nd), ()):
                        self._used[id(e)] = e
            self._passed = {}
            self._now_count = 0
            new = {id(e) for e in recs[first:]}
            pool = [e for e in self._used.values() if id(e) not in new and e.chk < exp]
            pool.sort(key=lambda e: e.chk)
            todo = list(todo) + pool[:self.repair_use]
            self.stats["use repaired"] = self.stats.get("use repaired", 0) + min(len(pool), self.repair_use)
            self._used = {}
            for e in todo:
                e.chk = exp
            self._quiet = True
        try:
            self._refresh_todo(todo, b, recs, first)
        finally:
            self._quiet = False

    def _refresh_todo(self, todo, b, recs, first) -> None:
        lazy = self.refresh in ("relabel", "verify", "verify-changed", "verify-events", "verify-drift")
        if self.refresh == "verify-events":
            # event-driven repair: besides the records whose description changed,
            # check those stored under a concept a merge or split just changed
            # (at most refresh_budget of them, the rest wait for a later event)
            hit = []
            for which, tree in (("cnt", self.cnt), ("ctx", self.ctx)):
                dirty = getattr(tree, "restructured", None)
                if not dirty:
                    continue
                leaves = set()
                for d in dirty:
                    stack = [d]
                    while stack:
                        n = stack.pop()
                        if n.children:
                            stack.extend(n.children)
                        else:
                            leaves.add(id(n))
                dirty.clear()
                for e in recs[:first]:
                    if id(e.cleaf if which == "cnt" else e.leaf) in leaves:
                        hit.append((which, e))
            if b is not None and len(hit) > b:
                hit = random.Random(len(recs)).sample(hit, b)
            for which, e in hit:
                if which == "cnt" and e.token is None and e.cleaf is not None and self._misplaced(self.cnt, e.cleaf, e.cnt, e.weight):
                    self._move(e, "cnt", e.cnt)
                    self.stats["reassigned"] = self.stats.get("reassigned", 0) + 1
                elif which == "ctx" and e.leaf is not None and self._misplaced(self.ctx, e.leaf, e.ctx, e.weight):
                    self._move(e, "ctx", e.ctx)
                    self.stats["reassigned"] = self.stats.get("reassigned", 0) + 1
        for e in todo:
            moved_c = moved_x = False
            if self.refresh == "verify-drift" and e.placed is None:
                e.placed = {"cnt": e.cnt, "ctx": e.ctx}
            if self.ref_names:
                pass                        # descriptions are references: nothing to re-describe
            elif e.token is None:
                e.memo.pop("own", None)
                new = self._content(e)
                moved_c = new != e.cnt
                if new != e.cnt and (lazy or
                                     (self.refresh == "drift" and _drift(e.cnt, new) <= self.drift_tau)):
                    self.cnt.relabel(e.cleaf, e.cnt, new, e.weight)
                    e.cnt = new
                    self.stats["refreshed"] += 1
                elif new != e.cnt:
                    self._move(e, "cnt", new)
                    self.stats["refreshed"] += 1
            # the context's named concepts (children, own content) follow too
            new = dict(e.ctx)
            if self.ref_names:
                new = e.ctx
            if self.children and e.token is None:
                for p, part in (("cl", e.left), ("cr", e.right)):
                    self._facet(new, p, self._ctx_ids(part))
            if self.donate_ctx and not self.ref_names and (self.hierarchy != "joint" or e.token is not None):
                self._facet(new, "cc", self._cc_ids(e))
            if self.neighbour_types and e.nbt is not None:
                self._nb_facets(new, e)
            if self.neighbour_chunks and e.nbe is not None:
                for p, nb in zip(("lc", "rc"), e.nbe):
                    if nb is not None and nb.cleaf is None:
                        nb.memo.pop("cntp", None)
                        nb.memo.pop("cnt", None)
                    self._facet(new, p, self._cc_ids(nb) if nb is not None else [BLANK])
            if self.window_names and e.win is not None:
                new.update(self._named_window(e.win))
            moved_x = new != e.ctx
            if new != e.ctx and (lazy or
                                 (self.refresh == "drift" and _drift(e.ctx, new) <= self.drift_tau)):
                self.ctx.relabel(e.leaf, e.ctx, new, e.weight)
                e.ctx = new
                self.stats["refreshed"] += 1
            elif new != e.ctx:
                self._move(e, "ctx", new)
                self.stats["refreshed"] += 1
            if self.refresh in ("verify", "verify-changed", "verify-events"):
                # lazy repair by placement: move a record only when the concepts at its
                # information bands are no longer those its current description sorts to
                # ("verify-changed": checked only when its description just changed)
                chk = self.refresh == "verify"     # "verify-events": changed descriptions here
                if self.hierarchy == "joint":
                    if (chk or moved_c or moved_x) and e.leaf is not None and self._misplaced(self.ctx, e.leaf, self._jx(e), e.weight):
                        self._move_joint(e)
                        self.stats["reassigned"] = self.stats.get("reassigned", 0) + 1
                    continue
                if (chk or moved_c) and e.token is None and e.cleaf is not None and self._misplaced(self.cnt, e.cleaf, e.cnt, e.weight):
                    self._move(e, "cnt", e.cnt)
                    self.stats["reassigned"] = self.stats.get("reassigned", 0) + 1
                if (chk or moved_x) and e.leaf is not None and self._misplaced(self.ctx, e.leaf, e.ctx, e.weight):
                    self._move(e, "ctx", e.ctx)
                    self.stats["reassigned"] = self.stats.get("reassigned", 0) + 1
            elif self.refresh == "verify-drift":
                # descriptions follow every visit (cheap); placement is checked only once
                # a description has drifted by more than drift_tau since it was last placed
                # or checked, so small shifts in name weights cost no sort
                for which, tree, leaf in (("cnt", self.cnt, e.cleaf), ("ctx", self.ctx, e.leaf)):
                    cur = e.cnt if which == "cnt" else e.ctx
                    if leaf is None or (which == "cnt" and e.token is not None):
                        continue
                    if _drift(e.placed[which], cur) <= self.drift_tau:
                        continue
                    self.stats["checked"] = self.stats.get("checked", 0) + 1
                    if self._misplaced(tree, leaf, cur, e.weight):
                        self._move(e, which, cur)
                        self.stats["reassigned"] = self.stats.get("reassigned", 0) + 1
                    e.placed[which] = cur

    # ------------------------------------------------------------------ #
    # Reference names (ref_names)
    # ------------------------------------------------------------------ #
    def _fv(self, ids):
        x = {}
        self._facet(x, "t", ids)
        return x["t"]

    def _ref(self, key, value):
        """A reference to ``key`` whose current value is ``value`` (entered in the table)."""
        self.names.set(key, value)
        self.ref_keys.add(key)
        from .ref_cobweb import Ref
        return Ref(key)

    def _part_key(self, part: Elem, kind: str):
        if part.token is not None:
            return (kind, "w", part.token) if kind == "P" else None
        return (kind, part.rid) if part.rid is not None and part.cleaf is not None else None

    def _ref_content(self, e: Elem, x: dict) -> dict:
        """The content description with each part's name (and a chunk part's content) as references."""
        if not self.bags:
            return x
        x = dict(x)
        for p, part in (("L", e.left), ("R", e.right)):
            k = self._part_key(part, "P")
            if k is not None:
                x[p] = self._ref(k, x[p])
            if self.donate_cnt:
                k = self._part_key(part, "C")
                if k is not None:
                    x[f"{p}C"] = self._ref(k, x[f"{p}C"])
        return x

    def _key_value(self, key):
        kind = key[0]
        if kind == "P" and key[1] == "w":
            return self._fv(self._ctx_name(Elem((0, 1), token=key[2]), part=True))
        e = self.records[key[1]]
        if kind == "P":
            return self._fv(self._ctx_name(e, part=True))
        if kind == "C":
            return self._fv(self._cnt_name(e))
        return self._fv(self._cc_ids(e))                        # "cc"

    def _update_names(self) -> None:
        """Enter every referenced name's current value (after an experience)."""
        n0 = self.names.version
        for key in self.ref_keys:
            self.names.set(key, self._key_value(key))
        self.stats["name changes"] = self.stats.get("name changes", 0) + self.names.version - n0

    def _hook(self, tree, which: str) -> None:
        """Make every sort through ``tree`` mark the records under where it ends."""
        orig = tree.categorize

        def categorize(x, w=1.0):
            path = orig(x, w)
            if path and not self._quiet:
                if self.repair_now and self._now_count < self.repair_use:
                    nxt = self.stats["experiences"] + 1
                    node = path[-1]
                    found = [e for c in ([node] if not node.children else node.children) if not c.children
                             for e in self._at[which].get(id(c), ()) if e.chk < nxt]
                    if found:
                        found = found[:self.repair_use - self._now_count]
                        self._now_count += len(found)
                        self.stats["repaired now"] = self.stats.get("repaired now", 0) + len(found)
                        for e in found:
                            e.chk = nxt
                        self._quiet = True
                        try:
                            self._refresh_todo(found, None, self.records, len(self.records))
                        finally:
                            self._quiet = False
                        path = orig(x, w)
                self._reach(which, path[-1])
                if self.repair_path:
                    for nd in path[1:-1]:
                        self._passed[(which, id(nd))] = nd
            return path
        tree.categorize = categorize

    def _reach(self, which: str, node) -> None:
        """The records a sort ending at ``node`` reaches: those at it if it is a leaf,
        else those at its leaf children."""
        at = self._at[which]
        for c in ([node] if not node.children else node.children):
            if not c.children:
                for e in at.get(id(c), ()):
                    self._used[id(e)] = e

    def _at_add(self, e: Elem, which: str) -> None:
        if self.repair_reached or self.repair_use:
            leaf = e.leaf if which == "ctx" else e.cleaf
            self._at[which].setdefault(id(leaf), []).append(e)

    def _at_remove(self, e: Elem, which: str) -> None:
        if self.repair_reached or self.repair_use:
            leaf = e.leaf if which == "ctx" else e.cleaf
            lst = self._at[which].get(id(leaf), [])
            if e in lst:
                lst.remove(e)
            if not lst:
                self._at[which].pop(id(leaf), None)

    def _repair(self, new: List[Elem]) -> None:
        """Check the records stored beside the experience's records (the leaves under
        the concepts its sorts reached) and move the misplaced ones."""
        for which, tree in (("cnt", self.cnt), ("ctx", self.ctx)):
            mine = {id(e) for e in new}
            todo, seen = [], set()
            for e in new:
                leaf = e.leaf if which == "ctx" else e.cleaf
                if leaf is None or leaf.parent is None:
                    continue
                for c in leaf.parent.children:
                    if c.children or id(c) in seen:
                        continue
                    seen.add(id(c))
                    todo.extend(r for r in self._at[which].get(id(c), []) if id(r) not in mine)
            if len(todo) > self.repair_reached:
                todo = self.rng.sample(todo, self.repair_reached)
            for r in todo:
                leaf = r.leaf if which == "ctx" else r.cleaf
                x = r.ctx if which == "ctx" else r.cnt
                if leaf is None or (which == "cnt" and r.token is not None):
                    continue
                self.stats["repair checked"] = self.stats.get("repair checked", 0) + 1
                if self._misplaced(tree, leaf, x, r.weight):
                    self._move(r, which, x)
                    self.stats["repaired"] = self.stats.get("repaired", 0) + 1

    def _misplaced(self, tree, leaf, x: dict, w: float = 1.0) -> bool:
        """Do the band-level concepts above a stored leaf differ from those its
        description sorts to now? (verify_weight="own": sorted at the record's own
        weight, as ifit placed it; else at weight 1)"""
        stored = tree.ancestors(leaf)[::-1][:-1]
        now = tree.categorize(x, w if self.verify_weight == "own" else 1.0)[:-1]
        return self._path_ids(stored + [leaf], "bands") != self._path_ids(now + [leaf], "bands")

    def _pas(self, e: Elem, which: str, attr: str, value, w: float) -> None:
        """Add a passive count at the record's leaf in one hierarchy and remember
        it, so that reassigning the record carries its statistics along."""
        tree, leaf = (self.ctx, e.leaf) if which == "ctx" else (self.cnt, e.cleaf)
        tree.add_passive(leaf, attr, value, w)
        e.pas.append((which, attr, value, w))

    def _jx(self, e: Elem) -> dict:
        """hierarchy="joint": an element's one instance, both descriptions together."""
        x = {a: BLANK for a in self.ctx_attrs + self.cnt_attrs}
        x.update(e.cnt or {})
        x.update(e.ctx or {})
        return x

    def _cq(self, e: Elem) -> dict:
        """What sorts an unstored composite when its content is wanted."""
        return self._jx(e) if self.hierarchy == "joint" else e.cnt

    def _move_joint(self, e: Elem) -> None:
        """hierarchy="joint": _move for the one record."""
        comp = e.token is None
        self._at_remove(e, "ctx")
        if comp:
            self._at_remove(e, "cnt")
        for _, a, v, w in e.pas:
            self.ctx.add_passive(e.leaf, a, v, -w)
        x = self._jx(e)
        self.ctx.unfit(e.leaf, x, e.weight)
        e.leaf = self.ctx.ifit(x, e.weight)
        if comp:
            e.cleaf = e.leaf
        for _, a, v, w in e.pas:
            self.ctx.add_passive(e.leaf, a, v, w)
        self._at_add(e, "ctx")
        if comp:
            self._at_add(e, "cnt")

    def _move(self, e: Elem, which: str, new: dict) -> None:
        """Reassignment: take the record out of one hierarchy and insert it again
        with its current description, its passive counts moving with it."""
        mine = [(a, v, w) for t, a, v, w in e.pas if t == which]
        self._at_remove(e, which)
        if which == "ctx":
            for a, v, w in mine:
                self.ctx.add_passive(e.leaf, a, v, -w)
            self.ctx.unfit(e.leaf, e.ctx, e.weight)
            e.ctx, e.leaf = new, self.ctx.ifit(new, e.weight)
            for a, v, w in mine:
                self.ctx.add_passive(e.leaf, a, v, w)
        else:
            for a, v, w in mine:
                self.cnt.add_passive(e.cleaf, a, v, -w)
            self.cnt.unfit(e.cleaf, e.cnt, e.weight)
            e.cnt, e.cleaf = new, self.cnt.ifit(new, e.weight)
            for a, v, w in mine:
                self.cnt.add_passive(e.cleaf, a, v, w)
        self._at_add(e, which)

    # ------------------------------------------------------------------ #
    # Generation: top-down through the two hierarchies (no word-to-word step)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _index(tree):
        idx, stack = {}, [(tree.root, 0)]
        while stack:
            n, d = stack.pop()
            idx[f"c{n.id}"] = (n, d)
            stack.extend((c, d + 1) for c in n.children)
        return idx

    def _pick(self, rng, counts: Dict, idx=None, skip=()):
        """Sample a value by its count; concept ids only at their deepest named depth."""
        items = [(v, m) for v, m in counts.items() if m > 0 and v not in skip]
        if idx is not None:
            items = [(v, m) for v, m in items if v in idx]
            if items:
                deep = max(idx[v][1] for v, _ in items)
                items = [(v, m) for v, m in items if idx[v][1] == deep]
        if not items:
            return None
        r = rng.random() * sum(m for _, m in items)
        for v, m in items:
            r -= m
            if r <= 0:
                return v
        return items[-1][0]

    def generate(self, rng: Optional[random.Random] = None, max_depth: int = 12) -> Optional[List[str]]:
        """A sentence from memory, top-down: the sentence context (BOS ... EOS)
        names, through its donated own-content facet, the content concepts that
        fill it; a content concept names its parts' context concepts, content
        concepts and heights; a part of height 0 is a word drawn from its
        context concept's word counts, a taller part expands its content concept."""
        rng = rng or self.rng
        if not self.donate_ctx or not self.donate_cnt:
            raise ValueError("generation reads the donated facets (donate_ctx and donate_cnt)")
        cidx, nidx = self._index(self.ctx), self._index(self.cnt)
        x = {f"l{k}": BOS for k in range(1, self.window + 1)}
        x.update({f"r{k}": EOS for k in range(1, self.window + 1)})
        path = self.ctx.categorize(x)
        node = next((n for n in reversed(path) if self._pick(rng, n.av.get("cc", {}), nidx, (BLANK,))), None)
        if node is None:
            return None
        top = self._pick(rng, node.av.get("cc", {}), nidx, (BLANK,))
        out: List[str] = []

        def word(ctx_id):
            w = self._pick(rng, self.ctx.passive(cidx[ctx_id][0], WORD)) if ctx_id in cidx else None
            if w is None:
                raise LookupError
            out.append(w)

        def expand(cnt_id, d):
            c = nidx[cnt_id][0]
            for p in ("L", "R"):
                h = self._pick(rng, c.av.get(f"{p}H", {}))
                sub = self._pick(rng, c.av.get(f"{p}C", {}), nidx, (BLANK,))
                if h == "0" or sub is None or d >= max_depth:
                    word(self._pick(rng, c.av.get(p, {}), cidx, (BLANK,)))
                else:
                    expand(sub, d + 1)
        try:
            expand(top, 0)
        except LookupError:
            return None
        return out

    def _members(self, tree: IncrementalCobwebTree, which: str):
        """concept id -> (stored records under it, their weights), for one hierarchy."""
        at: Dict[int, List[Elem]] = {}
        for e in self.records:
            leaf = e.leaf if which == "ctx" else e.cleaf
            if leaf is not None:
                at.setdefault(id(leaf), []).append(e)
        out: Dict[str, List[Elem]] = {}
        # post-order without recursion (trees can be deeper than Python's stack)
        stack, order = [tree.root], []
        while stack:
            n = stack.pop()
            order.append(n)
            stack.extend(n.children)
        for n in reversed(order):
            out[f"c{n.id}"] = (list(at.get(id(n), [])) if not n.children
                               else [r for c in n.children for r in out[f"c{c.id}"]])
        return out

    def generate_sub(self, rng: Optional[random.Random] = None, depth: Optional[int] = None,
                     via: str = "ctx", max_depth: int = 12, members=None,
                     up: Optional[int] = None) -> Optional[List[str]]:
        """A sentence by substitution (v1's substitutability): a stored sentence-
        spanning element is expanded part by part, each part replaced by a stored
        element drawn (by weight) from the part's concept at ``depth``: its
        context concept (``via='ctx'``), or for a composite part its content
        concept (``via='cnt'``); drawn words are emitted, drawn composites expand.
        With ``up`` the concept is ``up`` levels above the part's own leaf
        (leaf-relative granularity) instead of at a fixed depth."""
        rng = rng or self.rng
        d = depth or self.depth
        if members is None:
            members = (self._members(self.ctx, "ctx"), self._members(self.cnt, "cnt"))
        mctx, mcnt = members
        roots = [e for e in self.records if e.token is None and self.is_sentence(e)]
        if not roots:
            return None

        def draw(pool):
            pool = [r for r in pool if r.weight > 0]
            if not pool:
                return None
            t = rng.random() * sum(r.weight for r in pool)
            for r in pool:
                t -= r.weight
                if t <= 0:
                    return r
            return pool[-1]
        out: List[str] = []

        def concept(tree, leaf, x):
            path = tree.ancestors(leaf)[::-1] if leaf is not None else tree.categorize(x)
            if up is not None:
                return f"c{path[max(len(path) - 1 - up, 1 if len(path) > 1 else 0)].id}"
            return f"c{path[min(d, len(path) - 1)].id}"

        def expand(e, k):
            for part in (e.left, e.right):
                if via == "cnt" and part.token is None:
                    pool = mcnt.get(concept(self.cnt, part.cleaf, part.cnt), [])
                else:
                    pool = mctx.get(concept(self.ctx, part.leaf, part.ctx), [])
                r = draw(pool) if k < max_depth else None
                if r is None:
                    r = part
                if r.token is not None:
                    out.append(r.token)
                elif r.left is None:
                    raise LookupError
                else:
                    expand(r, k + 1)
        try:
            expand(draw(roots), 0)
        except (LookupError, RecursionError):
            return None
        return out

    def generate_expand(self, rng: Optional[random.Random] = None, members=None, up: int = 0,
                        max_depth: int = 12, kind: bool = True, by: str = "weight",
                        right_hint: bool = False, min_members: Optional[int] = None) -> Optional[List[str]]:
        """Expansive generation. Sample a sentence-level chunk from memory as the
        root, then expand top-down, left to right. Each slot carries metadata
        (its context concept, ``up`` levels above the stored part's leaf, and
        whether the part was a word or a chunk) and chunk context (the tokens
        already generated to its left; the sentence end when the slot is last).
        Every stored member of the slot's concept is weighted by its stored
        weight times the probability its concept gives those surroundings, and
        one is drawn in proportion (probability matching), then expanded the
        same way: a word is emitted, a chunk's parts become new slots. With
        by="used" a member counts only if it is in an analysis memory chose
        (the chunks it committed to encode its experiences)."""
        rng = rng or self.rng
        if members is None:
            members = self._members(self.ctx, "ctx")
        wt = (lambda m: m.used) if by == "used" else (lambda m: m.weight)
        roots = [e for e in self.records if e.token is None and wt(e) > 0 and self.is_sentence(e)]
        if not roots:
            return None
        sizes = {a: max(len(self.ctx.root.av.get(a, {})), 1) for a in self.ctx_attrs}
        out: List[str] = []

        def surround(m, at_end, hint=None):
            node = m.leaf.parent if m.leaf is not None and m.leaf.parent is not None else m.leaf
            if node is None:
                return 1.0
            p = 1.0
            if hint is not None and not at_end:
                # the right neighbour the chunk being expanded leads us to expect
                d = node.av.get("r1", {})
                p *= (d.get(hint, 0.0) + self.alpha) / (node.count + self.alpha * sizes["r1"])
            if self.boundary == "edge":
                known = [(f"l{k}", out[-k]) for k in range(1, min(self.window, len(out)) + 1)]
                known += [("le", "edge" if not out else "in"), ("re", "edge" if at_end else "in")]
            elif self.boundary == "missing":
                known = [(f"l{k}", out[-k]) for k in range(1, min(self.window, len(out)) + 1)]
                # a slot past an edge is unobserved: weight by how often the
                # member's concept leaves that slot unobserved
                edge = [f"l{k}" for k in range(len(out) + 1, self.window + 1)] + \
                       ([f"r{k}" for k in range(1, self.window + 1)] if at_end else [])
                for a in edge:
                    seen_a = sum(node.av.get(a, {}).values())
                    p *= (max(node.count - seen_a, 0.0) + self.alpha) / (node.count + 2 * self.alpha)
            else:
                known = ([(f"l{k}", out[-k] if k <= len(out) else BOS) for k in range(1, self.window + 1)] +
                         ([(f"r{k}", EOS) for k in range(1, self.window + 1)] if at_end else []))
            for a, v in known:
                d = node.av.get(a, {})
                p *= (d.get(v, 0.0) + self.alpha) / (node.count + self.alpha * sizes[a])
            return p

        def draw(pool, at_end, hint=None):
            scored = [(m, wt(m) * surround(m, at_end, hint)) for m in pool if wt(m) > 0]
            tot = sum(w for _, w in scored)
            if tot <= 0:
                return None
            t = rng.random() * tot
            for m, w in scored:
                t -= w
                if t <= 0:
                    return m
            return scored[-1][0]

        def concept(part):
            path = self.ctx.ancestors(part.leaf)[::-1] if part.leaf is not None else self.ctx.categorize(part.ctx)
            return f"c{path[max(len(path) - 1 - up, 1 if len(path) > 1 else 0)].id}"

        def first(x):
            while x.token is None and x.left is not None:
                x = x.left
            return x.token

        def expand(e, d, at_end, right=None):
            for side, part in (("L", e.left), ("R", e.right)):
                last = at_end and side == "R"
                # metadata of the chunk being expanded: a left part was followed by
                # the first word of its stored sibling; a right part by what follows
                # its parent
                hint = None
                if right_hint:
                    hint = first(e.right) if side == "L" else right
                word = part.token is not None or d >= max_depth
                if min_members:
                    # the deepest concept on the part's path whose committed
                    # members of the part's kind hold ``min_members`` distinct
                    # types: fine where evidence is dense, broader where sparse
                    path = self.ctx.ancestors(part.leaf)[::-1] if part.leaf is not None \
                        else self.ctx.categorize(part.ctx)
                    for node in reversed(path[1:] if len(path) > 1 else path):
                        pool = [m for m in members.get(f"c{node.id}", [])
                                if wt(m) > 0 and (not kind or (m.token is not None) == word)]
                        if len({self._type_key(m) for m in pool}) >= min_members:
                            break
                else:
                    pool = members.get(concept(part), [])
                    if kind:
                        pool = [m for m in pool if (m.token is not None) == word]
                m = draw(pool, last, hint) or part
                if m.token is not None:
                    out.append(m.token)
                elif m.left is None or d >= max_depth:
                    raise LookupError
                else:
                    expand(m, d + 1, last, hint)
        try:
            expand(draw(roots, True), 0, True)
        except (LookupError, RecursionError):
            return None
        return out

    def _part_owner(self) -> Dict[int, Elem]:
        """left-part record id -> the committed composite it is the left part of (cached
        until the next experience)."""
        stamp = (self.stats["experiences"], len(self.records))
        got = self.__dict__.get("_owner")
        if got is None or got[0] != stamp:
            own = {}
            for e in self.records:
                if e.token is None:
                    for which, attr, value, _ in e.pas:
                        if attr == LPART:
                            own[value[0]] = e
            got = self._owner = (stamp, own)
        return got[1]

    def concept_index(self) -> Tuple[Dict[int, CobwebNode], Dict[int, CobwebNode]]:
        """node id -> node, for each hierarchy (generation addresses concepts by id)."""
        out = []
        for tree in (self.ctx, self.cnt):
            idx, stack = {}, [tree.root]
            while stack:
                n = stack.pop()
                idx[n.id] = n
                stack.extend(n.children)
            out.append(idx)
        return out[0], out[1]

    def _r233_members(self, weight: str = "used"):
        """Content concept id -> [(composite record, weight)] for every committed composite below it (r233)."""
        stamp = (len(self.records), weight)
        memo = self.__dict__.get("_r233_mem")
        if memo is not None and memo[0] == stamp:
            return memo[1]
        mem: Dict[int, List[Tuple["Elem", float]]] = {}
        for e in self.records:
            if e.token is not None or e.cleaf is None:
                continue
            w = e.used if weight == "used" else e.weight
            if w <= 0:
                continue
            n = e.cleaf
            while n is not None:
                mem.setdefault(n.id, []).append((e, w))
                n = n.parent
        self.__dict__["_r233_mem"] = (stamp, mem)
        return mem

    def compose(self, rng: Optional[random.Random] = None, cbits: Optional[float] = None, pair: str = "indep",
                weight: str = "used", max_depth: int = 12, root_bits: Optional[float] = "same") -> Optional[List[str]]:
        """r233: generation by composing stored chunks through the content taxonomy. A whole experience is drawn
        from the content root (SENT). A composite is expanded through the content concept that holds it, read at
        level ``cbits`` (-log2 of its share of the content root; None = its own leaf): the left part comes from
        one committed member of that concept and the right part from another (``pair="indep"``) or the same
        (``pair="same"``) member, each drawn in proportion to its count. A word part is emitted. The concept
        keeps what its members share (how their parts are named); drawing the two parts from different members
        makes new combinations of them. At the top, members are whole experiences only. ``root_bits``: the level
        for the whole experience ("same" = cbits)."""
        rng = rng or self.rng
        mem = self._r233_members(weight)
        root_c = max(self.cnt.root.count, 1e-9)
        sents = {r for r, c in self.cnt.passive(self.cnt.root, SENT).items() if c > 0}

        def lift(node, b):
            if b is None:
                return node
            while node.parent is not None and -math.log2(max(node.count, 1e-9) / root_c) > b:
                node = node.parent
            return node

        def draw(items):
            tot = sum(w for _, w in items)
            if tot <= 0:
                return None
            t = rng.random() * tot
            for e, w in items:
                t -= w
                if t <= 0:
                    return e
            return items[-1][0]

        def expand(e, d, top=False):
            if e.token is not None:
                return [e.token]
            if d > max_depth or e.cleaf is None:
                return expand(e.left, d + 1) + expand(e.right, d + 1) if e.left is not None else None
            b = (cbits if root_bits == "same" else root_bits) if top else cbits
            node = lift(e.cleaf, b)
            ms = mem.get(node.id, [])
            if top:
                ms = [(m, w) for m, w in ms if m.rid in sents]
            if not ms:
                ms = [(e, 1.0)]
            m1 = draw(ms)
            m2 = m1 if pair == "same" else draw(ms)
            a, c = expand(m1.left, d + 1), expand(m2.right, d + 1)
            return a + c if a is not None and c is not None else None

        pool = [(self.records[r], c) for r, c in self.cnt.passive(self.cnt.root, SENT).items() if c > 0]
        if not pool:
            return None
        return expand(draw(pool), 0, top=True)

    def generate_tree(self, *args, **kwargs):
        """Generation (``_generate_tree``); with repair_use the records it draws are marked as used.
        r233: ``compose=dict(...)`` generates by ``compose`` instead (content-taxonomy composition)."""
        if "compose" in kwargs:
            ck = dict(kwargs["compose"])
            return self.compose(args[0] if args else kwargs.get("rng"), **ck)
        if not self.repair_use:
            return self._generate_tree(*args, **kwargs)
        self.records.marking = True
        try:
            return self._generate_tree(*args, **kwargs)
        finally:
            self.records.marking = False

    def _generate_tree(self, rng: Optional[random.Random] = None, index=None, level: int = 0,
                      choose: str = "leaf", beta: float = 1.0, kind: Optional[int] = None,
                      primitive_leaf: bool = False, max_depth: int = 12,
                      trace: Optional[list] = None, fill_name=False, fill_peer: bool = False,
                      pattern: Optional[Sequence[str]] = None, ctx_fill: bool = False,
                      budget: int = 4000, gap: Optional[Tuple[Sequence[str], Sequence[str]]] = None,
                      gap_beta: float = 1.0, gap_mode: str = "window",
                      sibling: Optional[int] = None, sibling_beta: float = 1.0,
                      sibling_mode: str = "lift", sibling_facets: Sequence[str] = ("L",),
                      sibling_window: int = 0, after: Optional[Sequence[str]] = None,
                      after_level: int = 0, after_mode: str = "next",
                      story_beta: float = 1.0, story_fill: Optional[float] = None,
                      story_window: bool = False, join_check: bool = False,
                      bits: Optional[float] = None, word_bits: Optional[float] = None) -> Optional[List[str]]:
        """Expansive generation from the two hierarchies alone. Every step reads
        statistics held by concepts: a whole experience is drawn from the content
        root (SENT); a content concept gives where its parts stood (LPART, RPART:
        a context concept, and whether the part was primitive); a context concept
        gives the committed instances that stood there (FILL: a primitive, or a
        content concept to expand). Each draw is in proportion to the counts
        (probability matching).

        Which context concept on a part's path supplies the instances:
        ``choose="leaf"`` the part's own leaf, ``level`` concepts above it;
        ``"best"`` the concept that best describes where the part stands, the
        maximum over the path of log2 share(C) + log2 P(surroundings | C) (the
        quantity learning weighs chunks by; it peaks at the largest concept whose
        members share these surroundings); ``"match"`` a concept drawn in
        proportion to 2 ** that score.

        Prompting: ``pattern`` constrains the output to a template of words and
        wildcards ("*": one or more words, "?": one word), e.g. a prefix
        ["tom", "and", "*"] or an infill ["the", "*", "was", "happy"]. Candidate
        fillers of a slot are drawn without replacement and the derivation
        backtracks when the words so far cannot complete the template (at most
        ``budget`` candidate tries). ``ctx_fill``: a slot's fillers come from the
        context concept its actual surroundings sort to (the words generated on its
        left, the stored slot's right neighbours) instead of the stored slot's own
        leaf, so what was generated (or prompted) conditions what follows.
        ``gap=(left words, right words)``: generate only the missing piece between
        them (infill; a prefix completion is right = []): the gap's surroundings are
        given, and a committed instance (a word, or a chunk then expanded) is drawn
        by its posterior of standing there (``_gap_fills``). ``gap_mode="sibling"``
        (a prefix, right = []): the prompt is parsed into one chunk, a stored whole
        experience is drawn by the posterior that its left part is such a chunk
        (``_sibling_fills``: its part name and content), and only its right part is
        generated, so the continuation is conditioned on the whole prompt chunk.

        ``sibling=k``: a composite's right part is conditioned on its generated (now
        frozen) left part. The partial content instance of that left part (its name
        and content facets) is sorted in the content tree; the concept ``k`` levels
        above where it ends predicts the right part's facets, and each candidate
        filler is weighted by that prediction over the root's, raised to
        ``sibling_beta`` (k sets how specific, beta how strongly it counts).
        ``sibling_mode="pair"``: the right part's slot itself comes from the content
        tree: a stored composite is drawn among those whose left parts sit under that
        concept, and its own right part is the slot (filled from its context leaf);
        ``sibling_facets`` ("L", "LC") are the left facets members are matched on and
        ``sibling_window=n`` keeps right parts that stood after the n words just
        generated and that end the experience exactly when their composite does.

        ``after``: a previous sentence (learned with ``follows``). It is parsed and its
        whole chunk sorted in the content tree; the first concept at or above
        ``after_level`` levels over its leaf that holds NEXT statistics gives the
        whole experience to expand (what followed sentences like it), in place of
        the content root's SENT. ``after_mode="pv"`` (with story_facet): every whole
        experience of SENT is weighted by how much more likely the prompt's words are as
        "pv" (what came before) at the context concept ``after_level`` levels above its
        own context leaf than at the root, raised to ``story_beta``. ``story_fill=b``
        (with after): every slot's fillers are also directed by the prompt, each
        weighted by exp(b * lift) at the context leaves of its records under the slot's
        concept (``_pv_fills``), so a general concept (level, backoff) keeps its members
        but favours those that stood after sentences like the prompt; ``story_window``:
        only records that stood right after the word just generated count (the frozen
        left neighbour), so members that never followed it drop out (all of them, if
        none did, are kept as without the prompt); ``story_window="both"``: also only
        records whose right neighbour was the stored slot's (a sentence end included).

        ``join_check``: a filler is kept only if the join it makes is attested: the
        learned category of the word just generated followed by the learned category of
        the filler's first word stood together in some stored experience (categories as
        window slots are named, read as they are now; all fillers are kept if none is)."""
        pv_lift = self._pv_lift(after) if after and story_fill is not None and self.story_facet else None
        fill_predict = isinstance(fill_name, str) and fill_name.endswith("+predict")
        if fill_predict:
            # "...+predict": a word slot also weights each candidate by the probability
            # of its learned category (word_cc="cat") at this part of the composite
            fill_name = fill_name[:-len("+predict")] or False
        if isinstance(fill_name, str) and fill_name.endswith("+peer"):
            # "both+peer": compare by the fine names, the slot word counting as its closest peer
            fill_name, fill_peer = fill_name[:-len("+peer")], True
        rng = rng or self.rng
        window = [a for a in self.ctx_attrs if a[0] in "lr" and a[1:].isdigit()]
        content = choose.endswith("+content")
        choose = choose.split("+")[0]
        cc_size = len(self.ctx.root.av.get("cc", {})) + 1
        root_n = max(self.ctx.root.count, 1e-9)
        sizes = {a: len(self.ctx.root.av.get(a, {})) + 1 for a in window}
        scored: Dict[int, List[Tuple[float, CobwebNode]]] = {}

        def path_scores(leaf: CobwebNode) -> List[Tuple[float, CobwebNode]]:
            if leaf.id not in scored:
                x = {a: max(leaf.av[a].items(), key=lambda kv: kv[1])[0] for a in window
                     if isinstance(leaf.av.get(a), dict) and leaf.av[a]}
                # with choose="...+content" the part's own content (the cc facet,
                # what stands there) counts too: the leaf's distribution of it
                own = {u: c / max(leaf.count, 1e-9) for u, c in leaf.av.get("cc", {}).items()} \
                    if content else {}
                out, node = [], leaf
                while node is not None:
                    s = math.log2(max(node.count, 1e-9) / root_n)
                    for a, v in x.items():
                        d = node.av.get(a, {})
                        s += math.log2((d.get(v, 0.0) + self.alpha) / (node.count + self.alpha * sizes[a]))
                    if own:
                        d = node.av.get("cc", {})
                        s += sum(p * math.log2((d.get(u, 0.0) + self.alpha) / (node.count + self.alpha * cc_size))
                                 for u, p in own.items())
                    out.append((s, node))
                    node = node.parent
                scored[leaf.id] = out
            return scored[leaf.id]

        def concept_for(leaf: CobwebNode, primitive: bool = False) -> CobwebNode:
            if choose == "backoff":
                # hierarchical back-off (Dirichlet smoothing along the path): stay at
                # a concept holding n committed instances of this kind with
                # probability n / (n + beta), else step up to its parent
                node = leaf
                while node.parent is not None:
                    n = sum(c for f, c in self.ctx.passive(node, FILL).items() if (f[0] == "w") == primitive)
                    if n > 0 and rng.random() < n / (n + beta):
                        break
                    node = node.parent
                return node
            if choose == "bits":
                # r233: the deepest ancestor whose information level, -log2 of its share of
                # the context root, is at most ``bits`` (the level read of the r214 dials)
                node, root_c = leaf, max(self.ctx.root.count, 1e-9)
                while node.parent is not None and -math.log2(max(node.count, 1e-9) / root_c) > bits:
                    node = node.parent
                return node
            if choose == "best":
                return max(path_scores(leaf), key=lambda t: t[0])[1]
            if choose == "match":
                ps = path_scores(leaf)
                m = max(s for s, _ in ps)
                return draw({id(n): 2.0 ** (s - m) for s, n in ps}, {id(n): n for _, n in ps})
            node = leaf
            for _ in range(level):
                node = node.parent or node
            return node

        def draw(d, items=None):
            tot = sum(v for v in d.values() if v > 0)
            if tot <= 0:
                return None
            t = rng.random() * tot
            for k, v in d.items():
                if v > 0:
                    t -= v
                    if t <= 0:
                        return items[k] if items else k
            return items[k] if items else k

        names: Dict[str, Dict[str, float]] = {}

        builds: Dict[str, Dict[str, float]] = {}

        def build_of(tok: str) -> Dict[str, float]:
            if tok not in builds:
                bag = self._word_content_bag(tok) or {}
                tot = sum(bag.values()) or 1.0
                builds[tok] = {u: p / tot for u, p in bag.items()}
            return builds[tok]

        def name_of(tok: str) -> Dict[str, float]:
            if tok not in names:
                # a slot accepts members of its category: compared as parts are named
                bag = self._ctx_name(Elem((0, 1), token=tok), part=not fill_peer) or {}
                if isinstance(bag, list):
                    real = [u for u in bag if u != BLANK]
                    bag = {u: real.count(u) / len(real) for u in set(real)} if real else {}
                tot = sum(bag.values()) or 1.0
                names[tok] = {u: p / tot for u, p in bag.items()}
            return names[tok]

        def cat_of(tok: str):
            if tok in (BOS, EOS):
                return tok
            bag = self._window_name(tok)
            return max(bag.items(), key=lambda kv: kv[1])[0] if bag else tok

        def first_word(f: tuple) -> Optional[str]:
            e = as_elem(f)
            while e is not None and e.token is None:
                e = e.left
            return e.token if e is not None else None

        joins = set()
        if join_check:
            for e in self.records:
                if e.token is not None and e.ctx and "l1" in e.ctx:
                    joins.add((cat_of(e.ctx["l1"]), cat_of(e.token)))

        out: List[str] = []
        pat = list(pattern) if pattern is not None else None
        window_attrs = [a for a in window if a in ("l1", "l2", "r1", "r2")]
        tries = [0]

        def states(toks) -> set:
            st = {0}
            for t in toks:
                nx = set()
                for q in st:
                    if q < len(pat):
                        if pat[q] == "*":
                            nx.update((q, q + 1))
                        elif pat[q] == "?" or pat[q] == t:
                            nx.add(q + 1)
                st = nx
                if not st:
                    break
            return st

        def viable() -> bool:
            return pat is None or bool(states(out))

        def surroundings_leaf(slot: Elem) -> Optional[List[CobwebNode]]:
            q = {}
            for a in window_attrs:
                k = int(a[1:])
                if a[0] == "l":
                    q[a] = out[-k] if len(out) >= k else BOS
                elif slot.ctx is not None and a in slot.ctx:
                    q[a] = slot.ctx[a]
            return self._query_path(q) if q else None

        last: List[Optional[tuple]] = [None]
        right_desc: Dict[tuple, dict] = {}

        _rw = self.__dict__.get("_r233_rep")
        if _rw is None or _rw[0] != len(self.records):
            _rw = (len(self.records), {})
            self.__dict__["_r233_rep"] = _rw
        rep_word: Dict[str, Elem] = _rw[1]

        def as_elem(f: tuple) -> Elem:
            if f[0] != "w":
                return self.records[f[1]]
            # r233: a word filler stands for one of its stored occurrences (the one in its most
            # populated context leaf), so it can be named and described as a part; a bare Elem
            # has no context instance to sort
            if not rep_word:
                for r_ in self.records:
                    if r_.token is not None and r_.leaf is not None and r_.ctx is not None:
                        o_ = rep_word.get(r_.token)
                        if o_ is None or r_.leaf.count > o_.leaf.count:
                            rep_word[r_.token] = r_
            return rep_word.get(f[1]) or Elem((0, 1), token=f[1])

        def sibling_concept() -> Optional[CobwebNode]:
            """Where the frozen left part's partial content instance sorts, ``sibling``
            levels above its end (never the root)."""
            if last[0] is None:
                return None
            left = as_elem(last[0])
            path = self.cnt.categorize(self._content(Elem((0, 2), left=left, right=left), sides="L"))
            return path[max(1, len(path) - 1 - sibling)] if len(path) > 1 else None

        def lift(node: CobwebNode, f: tuple) -> float:
            """P(the candidate's right-part facets | node) / P(them | root): Cobweb's
            prediction of the missing right part from the concept the left part sorts to."""
            if f not in right_desc:
                e = as_elem(f)
                right_desc[f] = self._content(Elem((0, 2), left=e, right=e), sides="R")
            out = 1.0
            for a, bag in right_desc[f].items():
                if not isinstance(bag, dict):
                    bag = {bag: 1.0}
                size = len(self.cnt.root.av.get(a, {})) + 1
                p = []
                for nd in (node, self.cnt.root):
                    d = nd.av.get(a, {})
                    p.append(sum(w * (d.get(v, 0.0) + self.alpha) / (nd.count + self.alpha * size) for v, w in bag.items()))
                out *= p[0] / max(p[1], 1e-12)
            return out

        left_bags: Dict[object, Dict[str, Dict[str, float]]] = {}

        def bags_of(e: Elem) -> Dict[str, Dict[str, float]]:
            """A part's left facets (its name ``L`` and content ``LC``) as normalised bags."""
            key = e.rid if e.rid is not None else ("w", e.token)
            if key not in left_bags:
                x = self._content(Elem((0, 2), left=e, right=e), sides="L")
                left_bags[key] = {a: (b if isinstance(b, dict) else ({b: 1.0} if b and b != BLANK else {}))
                                  for a, b in x.items()}
            return left_bags[key]

        def fits(ctx: dict, fin: bool) -> bool:
            """A stored right part fits where it would stand: it followed the last
            ``sibling_window`` words generated, and it ended its experience exactly when
            the composite being generated ends the experience."""
            for k in range(1, int(sibling_window) + 1):
                if ctx.get(f"l{k}") != (out[-k] if len(out) >= k else BOS):
                    return False
            return (ctx.get("r1") == EOS) == fin

        def paired_slots(h: Optional[int], fin: bool) -> Optional[Dict[tuple, float]]:
            """sibling_mode="pair": the right parts of the stored composites whose left
            parts sit under the concept the frozen left part sorts to (``sibling``
            levels above its end): a general concept, made specific by the sibling. A
            part is lower than the chunk it belongs to (height below ``h``). With
            ``sibling_window`` a right part must have stood after the word just generated."""
            node = sibling_concept()
            while node is not None and node.parent is not None:
                lefts = self.cnt.passive(node, LPART)
                if lefts:
                    owner = self._part_owner()
                    me = bags_of(as_elem(last[0])) if sibling_beta else None
                    slots: Dict[tuple, float] = {}
                    for (lrid, _), c in lefts.items():
                        e = owner.get(lrid)
                        if e is None or e.right.leaf is None or (h is not None and e.right.height >= h):
                            continue
                        if sibling_window and not fits(e.right.ctx or {}, fin):
                            continue
                        if me is not None:
                            # the concept parameterised by the sibling: each member counts
                            # by how well its own left part matches the frozen one, facet by facet
                            other = bags_of(e.left)
                            for a in sibling_facets:
                                c *= sum(min(p, other.get(a, {}).get(u, 0.0)) for u, p in me.get(a, {}).items()) ** sibling_beta
                        k = (e.right.rid, e.right.token is not None)
                        slots[k] = slots.get(k, 0.0) + c
                    if any(v > 0 for v in slots.values()):
                        return slots
                node = node.parent
            return None

        def expand(x: CobwebNode, d: int, h: Optional[int] = None, fin: bool = False) -> bool:
            if not part(x, LPART, d):
                return False
            if sibling is not None and sibling_mode == "pair":
                cands = paired_slots(h, fin)
                # a paired slot whose context leaf holds no filler of its kind is
                # passed over for another (at most five tries)
                for _ in range(5):
                    if not cands:
                        break
                    slot = draw(cands)
                    mark = len(out)
                    try:
                        return part(x, RPART, d, slots={slot: 1.0}, fin=fin)
                    except LookupError:
                        del out[mark:]
                        cands.pop(slot, None)
                return part(x, RPART, d, fin=fin)
            return part(x, RPART, d, sibling_concept() if sibling is not None else None, fin=fin)

        def part(x: CobwebNode, a: str, d: int, sib: Optional[CobwebNode] = None, fin: bool = False,
                 slots: Optional[Dict[tuple, float]] = None) -> bool:
            if True:
                where = draw(slots or self.cnt.passive(x, a))
                if where is None or self.records[where[0]].leaf is None:
                    raise LookupError
                leaf, primitive = self.records[where[0]].leaf, where[1] or d >= max_depth
                node = leaf if (primitive and primitive_leaf) else concept_for(leaf, primitive)
                fills = {f: c for f, c in self.ctx.passive(node, FILL).items() if (f[0] == "w") == primitive}
                if ctx_fill:
                    path = surroundings_leaf(self.records[where[0]])
                    for nd in reversed(path or []):
                        got = {f: c for f, c in self.ctx.passive(nd, FILL).items() if (f[0] == "w") == primitive}
                        if got:
                            node, fills = nd, got
                            break
                if kind is not None and not primitive and node is not leaf:
                    # the AND side agrees: keep composites of the same kind as the
                    # leaf's own, i.e. under the content concepts ``kind`` levels
                    # above the content concepts of the leaf's composite instances
                    kinds = set()
                    for g in self.ctx.passive(leaf, FILL):
                        if g[0] == "c" and self.records[g[1]].cleaf is not None:
                            y = self.records[g[1]].cleaf
                            for _ in range(kind):
                                y = y.parent or y
                            kinds.add(y.id)

                    def under(cid):
                        y = self.records[cid].cleaf
                        while y is not None:
                            if y.id in kinds:
                                return True
                            y = y.parent
                        return False
                    fills = {f: c for f, c in fills.items() if under(f[1])}
                if not fills:                      # the chosen concept holds none of this kind
                    node = leaf
                    fills = {f: c for f, c in self.ctx.passive(node, FILL).items() if (f[0] == "w") == primitive}
                if word_bits is not None and primitive and self.records[where[0]].token is not None \
                        and getattr(self, "word_tree", None) is not None:
                    # r233: a word part is named by the word-taxonomy class (at ``word_bits``) of
                    # the word stored there, and filled by any word of that class, in
                    # proportion to its count in the stream (the chunk keeps its structure,
                    # the concept supplies new fillers)
                    cls = self.__dict__.setdefault("_r233_cls", {})
                    if word_bits not in cls:
                        wt = self.word_tree
                        by = {}
                        for w_ in wt.words:
                            by.setdefault(wt.class_of(w_, b=word_bits), []).append(w_)
                        cls[word_bits] = ({w_: k_ for k_, ws_ in by.items() for w_ in ws_}, by)
                    of, by = cls[word_bits]
                    k_ = of.get(self.records[where[0]].token)
                    if k_ is not None:
                        ec = self.emit_counts or {}
                        fills = {("w", w_): float(ec.get(w_, 1)) for w_ in by[k_]}
                if fill_name and primitive and self.records[where[0]].token is not None:
                    # a word slot: weight each candidate word by how much its learned
                    # representation overlaps that of the word stored in the slot: its
                    # context name, or with fill_name="build" what it builds (the AND
                    # side: the content concepts of the composites it is a part of)
                    # with fill_name="both", the product of the two overlaps (a candidate
                    # must match the slot word in what it builds and where it stands)
                    reps = {"build": [build_of], "both": [name_of, build_of]}.get(fill_name, [name_of])
                    slot_tok = self.records[where[0]].token
                    sim = {}
                    for f in fills:
                        v = 1.0
                        for rep in reps:
                            own = rep(slot_tok)
                            v *= sum(min(p, rep(f[1]).get(u, 0.0)) for u, p in own.items())
                        sim[f] = v
                    if fill_peer and ("w", slot_tok) in sim:
                        # the slot word is one member of its category: it counts as much
                        # as its closest peer, not more for matching its own name
                        peers = [v for f, v in sim.items() if f[1] != slot_tok]
                        if peers and max(peers) > 0:
                            sim[("w", slot_tok)] = min(sim[("w", slot_tok)], max(peers))
                    weighted = {f: c * sim[f] for f, c in fills.items()}
                    if any(v > 0 for v in weighted.values()):
                        fills = weighted
                if fill_predict and primitive and fills:
                    # Cobweb prediction from the AND side: the categories of the words that
                    # stood in this part of the composite concept, each read as it is now
                    def kind_of(tok):
                        bag = self._window_name(tok)
                        return max(bag.items(), key=lambda kv: kv[1])[0] if bag else None
                    cats: Dict[str, float] = {}
                    for (rid, _), c in self.cnt.passive(x, a).items():
                        tok = self.records[rid].token
                        if tok is not None:
                            k = kind_of(tok)
                            cats[k] = cats.get(k, 0.0) + c
                    tot = sum(cats.values())
                    if tot > 0:
                        size = len(cats) + 1
                        weighted = {f: c * (cats.get(kind_of(f[1]), 0.0) + self.alpha) / (tot + self.alpha * size)
                                    for f, c in fills.items()}
                        fills = weighted
                if pv_lift is not None and fills:
                    # the prompt (what came before) directs the concept's members
                    # story_window="both": the slot's stored right neighbour must match too
                    weighted = self._pv_fills(node, fills, pv_lift, story_fill,
                                              (out[-1] if out else BOS) if story_window else None,
                                              (self.records[where[0]].ctx or {}).get("r1") if story_window == "both" else None)
                    if any(v > 0 for v in weighted.values()):
                        fills = weighted
                if join_check and fills:
                    # the join this filler makes with the word just generated is attested
                    prev = cat_of(out[-1] if out else BOS)
                    kept = {f: c for f, c in fills.items() if (prev, cat_of(first_word(f) or EOS)) in joins}
                    if kept:
                        fills = kept
                if sib is not None and fills:
                    # the frozen left sibling predicts the right part: each candidate
                    # weighted by how much more likely its facets are under that concept
                    weighted = {f: c * lift(sib, f) ** sibling_beta for f, c in fills.items()}
                    if any(v > 0 for v in weighted.values()):
                        fills = weighted
                if pat is None:
                    f = draw(fills)
                    entry = None
                    if trace is not None:
                        entry = {"depth": d, "composite": x.id, "part": "left" if a == LPART else "right",
                                 "leaf": leaf.id, "concept": node.id, "primitive": primitive,
                                 "instances": fills, "drawn": f, "slot": where[0], "start": len(out)}
                        trace.append(entry)
                    if f is None:
                        raise LookupError
                    if f[0] == "w":
                        out.append(f[1])
                    elif self.records[f[1]].cleaf is not None:
                        expand(self.records[f[1]].cleaf, d + 1, self.records[f[1]].height, fin)
                    else:
                        raise LookupError
                    if entry is not None:
                        entry["end"] = len(out)
                    last[0] = f
                    return True
                # prompted: fillers without replacement, backtracking on a dead end
                left = dict(fills)
                while left:
                    tries[0] += 1
                    if tries[0] > budget:
                        raise LookupError
                    f = draw(left)
                    if f is None:
                        break
                    del left[f]
                    mark = len(out)
                    if f[0] == "w":
                        out.append(f[1])
                        if viable():
                            return True
                    elif self.records[f[1]].cleaf is not None:
                        try:
                            if expand(self.records[f[1]].cleaf, d + 1) and viable():
                                return True
                        except LookupError:
                            if tries[0] > budget:
                                raise
                    del out[mark:]
                return False

        if gap is not None and gap_mode == "sibling" and not gap[1]:
            lw = list(gap[0])
            post = self._sibling_fills(lw, gap_beta)
            if trace is not None:
                top = sorted(post.items(), key=lambda kv: -kv[1])[:10]
                trace.append({"sibling sentences": [(" ".join(self._type_key(self.records[r])), round(v, 4)) for r, v in top]})
            for _ in range(20):
                r = draw(post)
                if r is None:
                    return None
                out.clear()
                try:
                    if part(self.records[r].cleaf, RPART, 1):
                        return lw + list(out)
                except (LookupError, RecursionError):
                    continue
            return None
        if gap is not None:
            lw, rw = list(gap[0]), list(gap[1])
            q = {}
            for a in window_attrs:
                k = int(a[1:])
                if a[0] == "l":
                    q[a] = lw[-k] if len(lw) >= k else BOS
                else:
                    q[a] = rw[k - 1] if len(rw) >= k else EOS
            nbq = self._gap_neighbours(lw, rw) if self.neighbour_chunks else None
            fills = self._gap_fills(q, gap_beta, nbq)
            if trace is not None:
                top = sorted(fills.items(), key=lambda kv: -kv[1])[:10]
                trace.append({"gap fillers": [(f, round(v, 4)) for f, v in top]})
            for _ in range(20):
                f = draw(fills)
                if f is None:
                    return None
                out.clear()
                try:
                    if f[0] == "w":
                        out.append(f[1])
                    elif self.records[f[1]].cleaf is not None:
                        expand(self.records[f[1]].cleaf, 1)
                    else:
                        continue
                except (LookupError, RecursionError):
                    continue
                return lw + list(out) + rw
            return None
        if pat is None:
            pool = (self._pv_pool(after, after_level, story_beta) if after_mode == "pv" else
                    self._next_pool(after, after_level)) if after else None
            root = draw(pool or self.cnt.passive(self.cnt.root, SENT))
            if root is None or self.records[root].cleaf is None:
                return None
            try:
                expand(self.records[root].cleaf, 0, self.records[root].height, True)
            except (LookupError, RecursionError):
                return None
            return out
        roots = {r: c for r, c in self.cnt.passive(self.cnt.root, SENT).items() if self.records[r].cleaf is not None}
        while roots:
            r = draw(roots)
            del roots[r]
            out.clear()
            try:
                if expand(self.records[r].cleaf, 0) and len(pat) in states(out):
                    return list(out)
            except LookupError:
                if tries[0] > budget:
                    return None
            except RecursionError:
                return None
        return None

    def _gap_neighbours(self, lw: Sequence[str], rw: Sequence[str], widths: int = 12) -> Dict[int, dict]:
        """With neighbour_chunks: the gap's same-level neighbours for a filler of
        each width m, as learning names them: the content concept of memory's best
        analysis of the m words before the gap (and after it), cut at the prompt's
        edge; blank where the prompt ends."""
        sides = {}
        for p, ws, at_end in (("lc", list(lw), True), ("rc", list(rw), False)):
            n = len(ws)
            if n == 0:
                sides[p] = {m: {BLANK: 1.0} for m in range(1, widths + 1)}
                continue
            self.parse(ws, search="chart")      # every prefix and suffix span named
            best = self._best
            out = {}
            for m in range(1, widths + 1):
                span = (max(0, n - m), n) if at_end else (0, min(n, m))
                x = {}
                self._facet(x, p, self._cc_ids(best[span][1]))
                v = x[p]
                out[m] = v if isinstance(v, dict) else {v: 1.0}
            sides[p] = out
        return {m: {p: sides[p][m] for p in sides} for m in range(1, widths + 1)}

    def type_licence(self, near: Optional[int] = None):
        """The context tree read by types, for every pair of filler words: (words, index, M)
        with M[ia, ib] the licence for b right after a.

        A context concept's members are the distinct words that filled the committed
        occurrences under it. b's side: the share of the members of each concept above
        b's occurrences (its own leaf left out) that a was stored right before, summed
        along the path and averaged over b's occurrences. a's side: likewise, the share of
        the members above a's occurrences that b was stored right after. M is the
        geometric mean of the two sides. Read by types, one frequent collocation counts
        as one member, not as its count."""
        import numpy as np
        key = (len(self.records), self.stats.get("experiences", 0), near)   # near: only the k concepts nearest each occurrence (r158)
        got = self.__dict__.get("_type_licence")
        if got is not None and got[0] == key:
            return got[1]
        members: Dict[int, set] = {}
        occ: Dict[str, List[List[int]]] = {}
        for e in self.records:
            if e.leaf is None:
                continue
            for which, attr, value, _ in e.pas:
                if which == "ctx" and attr == FILL and isinstance(value, tuple) and value[0] == "w":
                    path, nd = [], e.leaf
                    while nd is not None:
                        path.append(nd.id)
                        members.setdefault(nd.id, set()).add(value[1])
                        nd = nd.parent
                    occ.setdefault(value[1], []).append(path)
        words = sorted(occ)
        ix = {w: i for i, w in enumerate(words)}
        cids = sorted(members)
        cx = {c: k for k, c in enumerate(cids)}
        W = np.zeros((len(words), len(cids)))
        for w, ps in occ.items():
            for p in ps:
                for c in (p[1:] if near is None else p[1:1 + near]):
                    W[ix[w], cx[c]] += 1.0 / len(ps)
        pairs = self.__dict__.get("_pair_counts", {})
        after, before = np.zeros((len(words), len(words))), np.zeros((len(words), len(words)))
        for (a, b) in pairs:
            if a in ix and b in ix:
                after[ix[a], ix[b]] = 1.0          # after[a, m]: m was stored right after a
                before[ix[b], ix[a]] = 1.0         # before[b, m]: m was stored right before b
        Mem = np.zeros((len(cids), len(words)))
        for c, ms in members.items():
            for m in ms:
                Mem[cx[c], ix[m]] = 1.0 / len(ms)
        share_after = Mem @ after.T                # [c, a]: share of c's members stored right after a
        share_before = Mem @ before.T              # [c, b]: share of c's members stored right before b
        b_side = W @ share_after                   # [b, a]
        a_side = W @ share_before                  # [a, b]
        M = np.sqrt(b_side.T * a_side)
        out = (words, ix, M)
        self._type_licence = (key, out)
        return out

    def _type_index(self, attrs: tuple):
        """For _gap_fills(backoff="types"): per context concept, the distinct fillers whose
        occurrence had each value of ``attrs`` ({node: {(a, v): set}}), and per attribute the
        sum of those set sizes ({node: {a: n}}). Cached until memory changes."""
        key = (attrs, len(self.records), self.stats.get("experiences", 0))
        got = self.__dict__.get("_tix")
        if got is not None and got[0] == key:
            return got[1]
        sets: Dict[int, Dict[tuple, set]] = {}
        for e in self.records:
            if e.leaf is None:
                continue
            for which, attr, value, _ in e.pas:
                if which == "ctx" and attr == FILL:
                    vals = [(a, e.ctx.get(a)) for a in attrs if a in e.ctx]
                    nd = e.leaf
                    while nd is not None:
                        d = sets.setdefault(nd.id, {})
                        for av in vals:
                            d.setdefault(av, set()).add(value)
                        nd = nd.parent
        tot = {n: {a: sum(len(s) for (a2, _), s in d.items() if a2 == a) for a in attrs} for n, d in sets.items()}
        self._tix = (key, (sets, tot))
        return self._tix[1]

    def _gap_fills(self, q: dict, beta: float = 1.0, nbq: Optional[Dict[int, dict]] = None,
                   gamma: float = 1.0, backoff: str = "tokens") -> Dict[tuple, float]:
        """P(filler | surroundings q) over the committed instances: proportional to
        prod over q's attributes of P(value | the instance's context leaf), each
        estimated along the leaf's path with hierarchical Dirichlet back-off
        P(v | C) = (n_C(v) + beta P(v | parent)) / (n_C + beta) from a Laplace root,
        so a chunk is scored by how probably it stands in these surroundings and
        unseen combinations borrow from the concepts above its leaf.
        gamma (r177): a filler's mass is its mean instance likelihood times its weight
        to the power gamma; 1 is the token sum (the default), 0 reads by types (each
        filler by how typical q is of its own occurrences, its frequency left out).
        backoff "types" (r178, Kneser-Ney's principle): a concept backs off to its parent's
        TYPE distribution, P_T(v | C) = (t_C(v) + beta P_T(v | parent)) / (t_C + beta), t_C(v) the
        number of distinct fillers under C whose occurrence had value v (as type_licence reads
        the tree); the concept's own token counts are kept."""
        if self.__dict__.get("conj"):         # r194: the query also carries its joined histories
            q = self._joins(q)
        root = self.ctx.root
        sizes = {a: len(root.av.get(a, {})) + 1 for a in q}
        memo: Dict[int, Dict[str, float]] = {}

        def probs(node) -> Dict[str, float]:
            if node.id in memo:
                return memo[node.id]
            if node.parent is None:
                out = {a: (node.av.get(a, {}).get(v, 0.0) + self.alpha) / (node.count + self.alpha * sizes[a])
                       for a, v in q.items()}
            else:
                up = probs(node.parent) if backoff != "types" else tprobs(node.parent)
                out = {a: (node.av.get(a, {}).get(v, 0.0) + beta * up[a]) / (node.count + beta)
                       for a, v in q.items()}
            memo[node.id] = out
            return out

        tmemo: Dict[int, Dict[str, float]] = {}
        if backoff == "types":
            tix = self._type_index(tuple(sorted(q)))

        def tprobs(node) -> Dict[str, float]:
            if node.id not in tmemo:
                t, tt = tix[0].get(node.id, {}), tix[1].get(node.id, {})
                if node.parent is None:
                    tmemo[node.id] = {a: (len(t.get((a, v), ())) + self.alpha) / (tt.get(a, 0) + self.alpha * sizes[a])
                                      for a, v in q.items()}
                else:
                    up = tprobs(node.parent)
                    tmemo[node.id] = {a: (len(t.get((a, v), ())) + beta * up[a]) / (tt.get(a, 0) + beta)
                                      for a, v in q.items()}
            return tmemo[node.id]

        cache = self.__dict__.setdefault("_gap_cache", {})
        geo = self.__dict__.get("pool") == "geo"     # r197: geometric mean of the per-attribute factors
        key = (tuple(sorted(q.items())), repr(nbq), len(self.records), self.stats.get("experiences", 0), beta, gamma, backoff)
        if geo:
            key = key + ("geo",)
        if key in cache:
            return cache[key]
        if len(cache) > 256:
            cache.clear()
        # the neighbour facets are bags: expected log-probability under the same back-off
        nsize = {a: len(root.av.get(a, {})) + 1 for a in ("lc", "rc")}
        nmemo: Dict[Tuple[int, str, str], float] = {}

        def nprob(node, a, v) -> float:
            k = (node.id, a, v)
            if k not in nmemo:
                d = node.av.get(a, {})
                if node.parent is None:
                    nmemo[k] = (d.get(v, 0.0) + self.alpha) / (node.count + self.alpha * nsize[a])
                else:
                    nmemo[k] = (d.get(v, 0.0) + beta * nprob(node.parent, a, v)) / (node.count + beta)
            return nmemo[k]

        top = max(nbq) if nbq else 0
        mass: Dict[tuple, float] = {}
        wt: Dict[tuple, float] = {}
        for e in self.records:
            if e.leaf is None:
                continue
            for which, attr, value, w in e.pas:
                if which == "ctx" and attr == FILL:
                    lp = sum(math.log(max(v, 1e-300)) for v in probs(e.leaf).values())
                    if geo and q:
                        lp /= len(q)
                    if nbq:
                        for a, bag in nbq[min(e.span[1] - e.span[0], top)].items():
                            lp += sum(p * math.log(max(nprob(e.leaf, a, v), 1e-300)) for v, p in bag.items())
                    mass[value] = mass.get(value, 0.0) + w * math.exp(lp)
                    wt[value] = wt.get(value, 0.0) + w
        if gamma != 1.0:
            mass = {v: m / wt[v] * wt[v] ** gamma for v, m in mass.items() if wt[v] > 0}
        cache[key] = mass
        return mass

    def pivot_support(self, left: dict, pivots: Sequence[str], rights: Sequence[str],
                      kind: str = "pivot", slot: str = "r1") -> Dict[tuple, float]:
        """Both sides (r192): how a right neighbour x supports a word p (each of ``pivots``) standing
        in the surroundings ``left`` (l1..lk, and any right attributes already known, e.g. r1 when x
        goes in r2), read off the context tree as _gap_fills reads it (each committed word occurrence
        by the hierarchical back-off along its context leaf's path, beta 1, word fillers only); x
        fills the attribute ``slot`` (r1 by default). kind:

          "pivot"  log P(p | left, slot = x) / P(p | left): x makes p more probable than the other
                   words that stand in ``left`` (< 0: x pulls toward occurrences of other words)
          "left"   log P(x | left, p) / P(x | p): among p's own occurrences, those standing in
                   ``left`` are the ones that had x (< 0: p with x is a different use of p than p
                   in ``left``), i.e. the pointwise mutual information of left and x given p
          "both"   the smaller of the two

        Returns {(p, x): log ratio}; a p that never filled a context, or an x never stored in the
        slot, gets 0."""
        import numpy as np
        root, alpha = self.ctx.root, self.alpha
        key = (len(self.records), self.stats.get("experiences", 0))
        got = self.__dict__.get("_ps_index")
        if got is None or got[0] != key:
            leaves: Dict[int, object] = {}
            by_leaf: Dict[int, Dict[str, float]] = {}
            for e in self.records:
                if e.leaf is None:
                    continue
                for which, attr, value, w in e.pas:
                    if which == "ctx" and attr == FILL and value[0] == "w":
                        leaves[e.leaf.id] = e.leaf
                        d = by_leaf.setdefault(e.leaf.id, {})
                        d[value[1]] = d.get(value[1], 0.0) + w
            ids = sorted(leaves)
            nodes = [leaves[i] for i in ids]
            words = sorted({w for d in by_leaf.values() for w in d})
            wx = {w: k for k, w in enumerate(words)}
            Wm = np.zeros((len(ids), len(words)))
            for a, i in enumerate(ids):
                for w, c in by_leaf[i].items():
                    Wm[a, wx[w]] = c
            self._ps_index = got = (key, (nodes, wx, Wm, Wm.sum(1), {}))
            self.__dict__.pop("_ps_cache", None)
        nodes, wx, Wm, tot, slots = got[1]
        if slot not in slots:                    # P(slot = x | leaf) for every stored x, hierarchical back-off
            rvals = sorted(root.av.get(slot, {}), key=str)
            rx = {v: k for k, v in enumerate(rvals)}
            size = len(rvals) + 1
            rm: Dict[int, object] = {}

            def rprob(node):
                if node.id not in rm:
                    c = np.zeros(len(rvals))
                    for v, n in node.av.get(slot, {}).items():
                        c[rx[v]] = n
                    if node.parent is None:
                        rm[node.id] = (c + alpha) / (node.count + alpha * size)
                    else:
                        rm[node.id] = (c + rprob(node.parent)) / (node.count + 1.0)
                return rm[node.id]
            slots[slot] = (rx, np.stack([rprob(nd) for nd in nodes]))
        rx, Rm = slots[slot]
        cache = self.__dict__.setdefault("_ps_cache", {})
        if self.__dict__.get("conj"):     # r194: joined histories of the known left (and right) words
            left = self._joins(left)
        geo = self.__dict__.get("pool") == "geo"     # r197: geometric mean over the A attributes (left and the slot)
        Rm1 = Rm
        lk = (tuple(sorted(left.items())), slot) + (("geo",) if geo else ())
        if geo:
            Rm1 = Rm                                  # P(x | p) alone is a one-attribute read (kind "left")
            gk = ("geo", slot, len(left) + 1)
            if gk not in slots:
                slots[gk] = np.power(Rm, 1.0 / (len(left) + 1))
            Rm = slots[gk]
        if lk not in cache:
            if len(cache) > 4096:
                cache.clear()
            q = dict(left)
            sizes = {a: len(root.av.get(a, {})) + 1 for a in q}
            pm: Dict[int, Dict[str, float]] = {}

            def pv(node) -> Dict[str, float]:  # P(q_a | node) per attribute, hierarchical back-off
                if node.id not in pm:
                    if node.parent is None:
                        pm[node.id] = {a: (node.av.get(a, {}).get(v, 0.0) + alpha) / (node.count + alpha * sizes[a])
                                       for a, v in q.items()}
                    else:
                        up = pv(node.parent)
                        pm[node.id] = {a: (node.av.get(a, {}).get(v, 0.0) + up[a]) / (node.count + 1.0)
                                       for a, v in q.items()}
                return pm[node.id]
            Lg = np.array([sum(math.log(max(p, 1e-300)) for p in pv(nd).values()) for nd in nodes])
            Ll = np.exp(Lg - Lg.max())
            if geo:                      # P(x | left) joins one more attribute: its geometric mean runs over A + 1
                Lw = np.exp(Lg / (len(q) + 1))      # unshifted: the two powers must keep their common scale (kind "left")
                Ll = np.exp(Lg / max(len(q), 1))
            else:
                Lw = Ll
            cache[lk] = (Lw, (Lw * tot) @ Rm, Ll @ Wm / max(float(Ll @ tot), 1e-300), Ll)
        Lw, a_all, p1, Ll = cache[lk]
        out = {}
        for p in pivots:
            if p not in wx or p1[wx[p]] <= 0:
                out.update({(p, x): 0.0 for x in rights})
                continue
            col = Wm[:, wx[p]]
            a_p = (Lw * col) @ Rm                           # [x]  sum over p's occurrences of P(left) P(x)
            if kind != "pivot":
                s_l, s_r, n_p = float(Ll @ col), col @ Rm1, float(col.sum())
            for x in rights:
                if x not in rx:                              # never stored in the slot: the root's smoothing alone
                    out[(p, x)] = 0.0
                    continue
                k = rx[x]
                piv = math.log(max(a_p[k] / max(a_all[k], 1e-300), 1e-300)) - math.log(p1[wx[p]])
                if kind == "pivot":
                    out[(p, x)] = piv
                    continue
                lef = math.log(max(a_p[k] * n_p, 1e-300)) - math.log(max(s_l * s_r[k], 1e-300))
                out[(p, x)] = lef if kind == "left" else min(piv, lef)
        return out

    def stored_trigrams(self) -> set:
        """The (l2, l1, w) of every committed word occurrence, and (l1, w, r1) where r1 is the
        end marker: the word trigrams memory holds (BOS / EOS padded), cached until memory changes."""
        key = (len(self.records), self.stats.get("experiences", 0))
        got = self.__dict__.get("_tri_set")
        if got is None or got[0] != key:
            s = set()
            for e in self.records:
                if e.leaf is None or e.ctx is None:
                    continue
                for which, attr, value, _ in e.pas:
                    if which == "ctx" and attr == FILL and value[0] == "w":
                        s.add((e.ctx.get("l2", BOS), e.ctx.get("l1", BOS), value[1]))
                        if e.ctx.get("r1") == EOS:
                            s.add((e.ctx.get("l1", BOS), value[1], EOS))
            self._tri_set = got = (key, s)
        return got[1]

    def fill_words(self, q: dict) -> Dict[str, float]:
        """_gap_fills(q) for word fillers (beta 1, tokens), vectorized over context leaves (r193):
        each attribute value's back-off probability P(a = v | leaf) is computed once per memory
        state and kept, so a query is a product of a few vectors. Proportional to _gap_fills masses (one common factor), up to
        float rounding (tests/trellis2/test_r192_both_sides.py)."""
        import numpy as np
        self.pivot_support({}, [], [])           # builds / refreshes the leaf index
        nodes, wx, Wm, tot, _ = self._ps_index[1]
        key = self._ps_index[0]
        av = self.__dict__.get("_fw_av")
        if av is None or av[0] != key:
            av = self._fw_av = (key, {}, sorted(wx, key=wx.get))
        vec, words = av[1], av[2]
        if self.__dict__.get("conj"):
            q = self._joins(q)
        root, alpha = self.ctx.root, self.alpha
        lg = np.zeros(len(nodes), dtype=np.float64)
        for a, v in q.items():
            if (a, v) not in vec:
                size = len(root.av.get(a, {})) + 1
                memo: Dict[int, float] = {}

                def pr(node):
                    if node.id not in memo:
                        c = node.av.get(a, {}).get(v, 0.0)
                        if node.parent is None:
                            memo[node.id] = (c + alpha) / (node.count + alpha * size)
                        else:
                            memo[node.id] = (c + pr(node.parent)) / (node.count + 1.0)
                    return memo[node.id]
                vec[(a, v)] = np.log(np.maximum(np.array([pr(nd) for nd in nodes]), 1e-300)).astype(np.float32)
            lg = lg + vec[(a, v)]
        if self.__dict__.get("pool") == "geo" and q:     # r197: geometric mean of the A per-attribute factors
            lg = lg / len(q)
        m = Wm.T @ np.exp(lg - lg.max())        # masses up to one common factor (relative, as a distribution)
        return {w: float(m[k]) for k, w in enumerate(words) if m[k] > 0}

    def gibbs_repair(self, words: Sequence[str], rng, temp: float = 1.0, targeted: bool = False) -> Tuple[List[str], int]:
        """Two-sided repair (r193): revisit each position left to right and redraw its word from the
        context tree given BOTH windows (l1..lW and r1..rW, boundary-padded; fill_words), among words
        that keep both neighbouring pairs stored (at the first / last place: a word memory saw
        start / end a sentence; the current word always stays a candidate). Sweeps repeat until a
        sweep changes nothing, at most len(words) sweeps. targeted: only words inside a trigram memory
        never stored are redrawn. Returns (words, sweeps run)."""
        out = list(words)
        W = self.window
        pairs = self.__dict__.get("_pair_counts", {})
        tri = self.stored_trigrams()
        starts = {t[2] for t in tri if t[0] == BOS and t[1] == BOS}
        ends = {t[1] for t in tri if t[2] == EOS}
        n = len(out)
        for sweep in range(n):
            changed = False
            for i in range(n):
                if targeted:               # only the words inside a trigram memory never stored (BOS / EOS padded)
                    t3 = [BOS, BOS] + out + [EOS]
                    if all(tuple(t3[j:j + 3]) in tri for j in range(i, min(i + 3, n + 1))):
                        continue
                t = [BOS] * W + out + [EOS] * W
                q = {**{f"l{k}": t[W + i - k] for k in range(1, W + 1)},
                     **{f"r{k}": t[W + i + k] for k in range(1, W + 1)}}
                d = self.fill_words(q)
                left_ok = (lambda w: w in starts) if i == 0 else (lambda w: (out[i - 1], w) in pairs)
                right_ok = (lambda w: w in ends) if i == n - 1 else (lambda w: (w, out[i + 1]) in pairs)
                ok = lambda w: left_ok(w) and right_ok(w)
                cand = [(w, x) for w, x in d.items() if w == out[i] or ok(w)]
                if not cand:
                    continue
                ws = [x ** (1.0 / temp) if temp != 1.0 else x for _, x in cand]
                if sum(ws) <= 0:
                    continue
                w = rng.choices([c for c, _ in cand], weights=ws)[0]
                if w != out[i]:
                    out[i], changed = w, True
            if not changed:
                return out, sweep + 1
        return out, n

    def _next_pool(self, prev: Sequence[str], level: int = 0) -> Optional[Dict[int, float]]:
        """The whole experiences that followed sentences like ``prev`` (NEXT at the
        first concept from ``level`` above its content leaf up that has any; the root
        holds them all, so this ends at the unconditioned pool at worst)."""
        r = self.parse(list(prev))
        n = len(prev)
        el = next((r["comps"][k] for k in r["chosen"] if k[0] == 0 and k[2] == n), None)
        if el is None:
            return None
        path = self.cnt.categorize(self._content(el))
        for node in reversed(path[:max(1, len(path) - level)]):
            pool = {v: c for v, c in self.cnt.passive(node, NEXT).items() if self.records[v].cleaf is not None}
            if pool:
                return pool
        return None

    def _pv_lift(self, prev: Sequence[str]):
        """log lift of ``prev`` as "pv" (what came before) at a context concept: the sum
        over prev's words of log P(word | concept) / P(word | root), each estimated by
        hierarchical Dirichlet back-off along the path (as _left_part_post):
        P(w | C) = (n_C(w) + P(w | parent)) / (n_C + 1), the root smoothed by alpha."""
        root = self.ctx.root
        size = len(root.av.get("pv", {})) + 1
        memo: Dict[int, List[float]] = {}

        def probs(node):
            if node.id in memo:
                return memo[node.id]
            d = node.av.get("pv", {})
            if node.parent is None:
                out = [(d.get(w, 0.0) + self.alpha) / (node.count + self.alpha * size) for w in prev]
            else:
                up = probs(node.parent)
                out = [(d.get(w, 0.0) + u) / (node.count + 1.0) for w, u in zip(prev, up)]
            memo[node.id] = out
            return out

        base = sum(math.log(p) for p in probs(root))
        return lambda node: sum(math.log(p) for p in probs(node)) - base

    def _pv_pool(self, prev: Sequence[str], level: int = 0, beta: float = 1.0) -> Optional[Dict[int, float]]:
        """SENT's whole experiences, each weighted by the lift of ``prev`` as "pv" at the
        context concept ``level`` levels above its context leaf (``_pv_lift``, the
        posterior given what came before), raised to ``beta``. Round 57 used the
        geometric mean of the word lifts and round 58 a flat alpha; both left the pool flat."""
        if not self.story_facet:
            return None
        lift = self._pv_lift(prev)
        pool = {}
        for r, c in self.cnt.passive(self.cnt.root, SENT).items():
            node = self.records[r].leaf
            if node is None or self.records[r].cleaf is None:
                continue
            for _ in range(level):
                node = node.parent or node
            pool[r] = c * math.exp(beta * lift(node))
        return pool

    def _pv_fills(self, node, fills: Dict[tuple, float], lift, beta: float,
                  left: Optional[str] = None, right: Optional[str] = None) -> Dict[tuple, float]:
        """A general concept's fillers directed by what came before: each candidate
        (("w", token) or ("c", record id)) weighted by the mean, over its committed
        records stored under ``node``, of exp(beta * lift) at the record's own context
        leaf. Candidates with no record under the concept keep weight 0. ``left``: only
        records whose left neighbour (l1) was this word count; ``right``: and whose
        right neighbour (r1) was this word (the stored slot's, EOS at a sentence end)."""
        tot: Dict[tuple, float] = {}
        cnt: Dict[tuple, int] = {}
        stack = [node]
        while stack:
            n = stack.pop()
            if n.children:
                stack.extend(n.children)
                continue
            for r in self._at["ctx"].get(id(n), []):
                f = ("w", r.token) if r.token is not None else ("c", r.rid)
                if f in fills and (left is None or r.ctx.get("l1") == left) and (right is None or r.ctx.get("r1") == right):
                    tot[f] = tot.get(f, 0.0) + math.exp(beta * lift(n))
                    cnt[f] = cnt.get(f, 0) + 1
        return {f: c * tot[f] / cnt[f] for f, c in fills.items() if f in tot}

    def _sibling_fills(self, left: Sequence[str], beta: float = 1.0) -> Dict[int, float]:
        """P(committed composite | its left part is a chunk on the prompt's right
        edge): the prompt is parsed; a continuation attaches to one of the units
        ending at the prompt's end (the last word, each chosen composite ending
        there, up to the whole prompt), each described as a left part is (part name
        L, content LC). A committed composite is scored by the expected
        log-probability of such a description at its content leaf (hierarchical
        Dirichlet back-off along the leaf's path, as ``_gap_fills``), summed over the
        attachment points; its right part is then what the gap generates."""
        left = list(left)
        cache = self.__dict__.setdefault("_sib_cache", {})
        key = (tuple(left), len(self.records), self.stats.get("experiences", 0), beta)
        if key in cache:
            return cache[key]
        if len(cache) > 256:
            cache.clear()
        n = len(left)
        r = self.parse(left)
        units = [r["words"][-1]] + [r["comps"][k] for k in sorted(r["chosen"], key=lambda k: -k[0]) if k[2] == n]
        post: Dict[int, float] = {}
        for el in units:
            for rid, v in self._left_part_post(el, beta).items():
                post[rid] = post.get(rid, 0.0) + v
        cache[key] = post
        return post

    def _left_part_post(self, el: Elem, beta: float) -> Dict[int, float]:
        """Committed composites scored by P(their left part is ``el``) (see _sibling_fills)."""
        x = {}
        self._facet(x, "L", self._ctx_name(el, part=True))
        if self.donate_cnt:
            self._facet(x, "LC", self._cnt_name(el))
        q = {a: (v if isinstance(v, dict) else {v: 1.0}) for a, v in x.items()}
        tree = self.cnt
        sizes = {a: len(tree.root.av.get(a, {})) + 1 for a in q}
        memo: Dict[int, Dict[str, Dict]] = {}

        def probs(node):
            if node.id in memo:
                return memo[node.id]
            out = {}
            up = probs(node.parent) if node.parent is not None else None
            for a, bag in q.items():
                d = node.av.get(a, {})
                if up is None:
                    out[a] = {v: (d.get(v, 0.0) + self.alpha) / (node.count + self.alpha * sizes[a]) for v in bag}
                else:
                    out[a] = {v: (d.get(v, 0.0) + beta * up[a][v]) / (node.count + beta) for v in bag}
            memo[node.id] = out
            return out

        post: Dict[int, float] = {}
        for e in self.records:
            if e.cleaf is None:
                continue
            for which, attr, value, w in e.pas:
                if which == "ctx" and attr == FILL:
                    pr = probs(e.cleaf)
                    lp = sum(p * math.log(max(pr[a][v], 1e-300)) for a, bag in q.items() for v, p in bag.items())
                    post[e.rid] = post.get(e.rid, 0.0) + w * math.exp(lp)
        return post

    def _query_path(self, x: dict) -> List[CobwebNode]:
        """Sort a partial description by probability: at each concept the child
        maximising log share + sum over the given attributes of log P(value | child)
        (Laplace-smoothed with ``alpha``; attributes not given are not scored), so a
        query that leaves out some attributes still lands among instances that
        share the given ones."""
        tree = self.ctx
        node, path = tree.root, [tree.root]
        sizes = {a: len(tree.root.av.get(a, {})) + 1 for a in x}
        while node.children:
            def score(c):
                s = math.log(max(c.count, 1e-9))
                for a, v in x.items():
                    d = c.av.get(a, {})
                    s += math.log((d.get(v, 0.0) + self.alpha) / (c.count + self.alpha * sizes[a]))
                return s
            node = max(node.children, key=score)
            path.append(node)
        return path

    def generate_best(self, rng: Optional[random.Random] = None, members=None, k: int = 8,
                      up: int = 0, by: str = "weight") -> Optional[List[str]]:
        """Expand ``k`` candidate sentences, then draw one in proportion to how
        well memory recognises it: exp of the parser's log total weight over all
        analyses, per composite (so length does not decide). The parser acts as
        the critic of the generator; drawing in proportion keeps it novel."""
        rng = rng or self.rng
        if members is None:
            members = self._members(self.ctx, "ctx")
        cands = [s for s in (self.generate_expand(rng, members=members, up=up, by=by) for _ in range(k)) if s]
        if not cands:
            return None
        scores = []
        for s in cands:
            if len(s) < 2:
                scores.append(0.0)
                continue
            r = self.parse(s)
            scores.append(r["logZ"] / (len(s) - 1))
        m = max(scores)
        w = [math.exp(v - m) for v in scores]
        t = rng.random() * sum(w)
        for s, v in zip(cands, w):
            t -= v
            if t <= 0:
                return s
        return cands[-1]

    # ------------------------------------------------------------------ #
    # r195: a read that mixes levels (Witten-Bell / hierarchical Dirichlet)
    # ------------------------------------------------------------------ #
    def _hier_index(self):
        """r195: per history length k = 1..W, the word fillers memory committed after each exact history
        (l1..lk) ({k: {h: {w: c}}}), and per (w, l1..lk), k = 0..W-1, how often that occurrence of w ended
        the sentence ({k: {(w,) + h: [c_end, c]}}). Read off the committed occurrences (as stored_trigrams),
        cached until memory changes."""
        key = (len(self.records), self.stats.get("experiences", 0))
        got = self.__dict__.get("_hier_ix")
        if got is not None and got[0] == key:
            return got[1]
        W = self.window
        hist = {k: {} for k in range(1, W + 1)}
        ends = {k: {} for k in range(0, W)}
        for e in self.records:
            if e.leaf is None or e.ctx is None:
                continue
            for which, attr, value, w in e.pas:
                if which == "ctx" and attr == FILL and value[0] == "w":
                    ls = [e.ctx.get(f"l{i}", BOS) for i in range(1, W + 1)]
                    fin = 1.0 if e.ctx.get("r1") == EOS else 0.0
                    for k in range(1, W + 1):
                        d = hist[k].setdefault(tuple(ls[:k]), {})
                        d[value[1]] = d.get(value[1], 0.0) + w
                    for k in range(0, W):
                        c = ends[k].setdefault((value[1],) + tuple(ls[:k]), [0.0, 0.0])
                        c[0] += w * fin
                        c[1] += w
        self._hier_ix = (key, (hist, ends))
        return self._hier_ix[1]

    @staticmethod
    def _wb(counts: Optional[Dict], lower: Dict) -> Dict:
        """Witten-Bell interpolation: P(v) = (c(v) + T P_lower(v)) / (c + T), T the number of distinct
        values the level saw, c its total: a level escapes to the one below in proportion to how many
        new values it has met. A level that never saw its history leaves the lower one unchanged."""
        if not counts:
            return lower
        n, t = sum(counts.values()), len(counts)
        out = {v: t * p / (n + t) for v, p in lower.items()}
        for v, c in counts.items():
            out[v] = out.get(v, 0.0) + c / (n + t)
        return out

    def _hier_path_mix(self, x: dict, lower: Dict, counts_of, how: str) -> Dict:
        """r195 "path" / "post": the distribution counts_of(C) mixed over the concepts C on the context
        tree's sorting path of x (root to leaf). "path": hierarchical Dirichlet down the path with
        Witten-Bell concentration (_wb), the root over ``lower``. "post": each concept's own distribution
        weighted by Cobweb's posterior P(C | x) proportional to count(C) prod_a P(x_a | C), P(x_a | C) the
        hierarchical back-off of _gap_fills (beta 1, Laplace root)."""
        path = self._query_path(x)
        if how == "path":
            P = lower
            for nd in path:
                P = self._wb(counts_of(nd), P)
            return P
        root = self.ctx.root
        sizes = {a: len(root.av.get(a, {})) + 1 for a in x}
        lg, pv = [], None
        for nd in path:
            if pv is None:
                pv = {a: (nd.av.get(a, {}).get(v, 0.0) + self.alpha) / (nd.count + self.alpha * sizes[a]) for a, v in x.items()}
            else:
                pv = {a: (nd.av.get(a, {}).get(v, 0.0) + pv[a]) / (nd.count + 1.0) for a, v in x.items()}
            lg.append(math.log(max(nd.count, 1e-12)) + sum(math.log(max(p, 1e-300)) for p in pv.values()))
        m = max(lg)
        ws = [math.exp(v - m) for v in lg]
        out: Dict = {}
        for nd, wgt in zip(path, ws):
            d = counts_of(nd)
            n = sum(d.values())
            if n <= 0:
                continue
            for v, c in d.items():
                out[v] = out.get(v, 0.0) + wgt * c / n
        z = sum(out.values())
        return {v: p / z for v, p in out.items()} if z > 0 else lower

    def hier_fills(self, q: dict, how: str = "kn", only=None) -> Tuple[Dict[tuple, float], Dict[tuple, float]]:
        """r195: the causal word read P(w | l1..lW) and P(w, end | l1..lW) that MIXES levels, so a specific
        context dominates where memory has evidence for it and general ones take over otherwise, with each
        level's escape set by its own statistics (Witten-Bell: T distinct values over T + count); no tuned
        constant. Returns ({("w", w): P(w)}, {("w", w): P(w, end)}), P normalised over word fillers;
        ``only``: compute the end for these words only (the rest get no end entry).

          "kn"    levels = the exact histories l1, l2 l1, .., lW..l1 (memory's committed occurrences), each
                  backing off to the one below, the bottom one to the context tree's own read (_gap_fills of
                  the full window, words only, normalised): the tree is the class-based back-off where exact
                  histories run out. The end is read as the next token: P(end | lW-1..l1 w) with levels
                  (w), (l1 w), .., backing off to the tree's end share for w (its r1 = end marker read).
          "top"   as "kn" with the full-window history as the only exact level (and (lW-1..l1 w) for the end).
          "ngram" as "kn" over a uniform bottom instead of the tree (a Witten-Bell n-gram; the control for
                  what the tree adds).
          "path"  levels = the concepts on the context tree's sorting path of q (_query_path), each with its
                  own word-filler counts, P_C(w) = (c_C(w) + T_C P_parent(w)) / (c_C + T_C), the root over a
                  uniform base (hierarchical Dirichlet, Witten-Bell concentration); the end likewise along
                  the sorting path of q + the filler, on r1 = end marker.
          "post"  the same concepts mixed by Cobweb's posterior given q (_hier_path_mix).
          "knpost" as "kn" with the "post" read as the bottom level (exact histories over the posterior path mix)."""
        W = self.window
        ls = [q.get(f"l{i}", BOS) for i in range(1, W + 1)]
        cache = self.__dict__.setdefault("_hier_cache", {})
        key = (how, tuple(sorted(q.items())), None if only is None else tuple(sorted(only)),
               len(self.records), self.stats.get("experiences", 0))
        if key in cache:
            return cache[key]
        if len(cache) > 4096:
            cache.clear()
        hist, ends = self._hier_index()
        fill, end = {}, {}
        if how in ("kn", "top", "ngram", "knpost"):
            if how == "ngram":
                vocab = {w for d in hist[1].values() for w in d}
                P0 = {w: 1.0 / len(vocab) for w in vocab} if vocab else {}
                E0 = {}
            elif how == "knpost":            # r195 v2: the exact histories over the "post" read (the sorting
                b_, be_ = self.hier_fills(q, how="post")   # path mixed by Cobweb's posterior) as the bottom
                P0 = {v[1]: p for v, p in b_.items()}
                E0 = {v[1]: min(be_.get(v, 0.0) / p, 1.0) for v, p in b_.items() if p > 0}
            else:
                a_ = {v[1]: m for v, m in self._gap_fills(dict(q)).items() if v[0] == "w"}
                e_ = {v[1]: m for v, m in self._gap_fills({**q, "r1": EOS}).items() if v[0] == "w"}
                z = sum(a_.values())
                P0 = {w: m / z for w, m in a_.items()} if z > 0 else {}
                E0 = {w: min(e_.get(w, 0.0) / m, 1.0) for w, m in a_.items() if m > 0}
            P = P0
            for k in (range(1, W + 1) if how != "top" else (W,)):
                P = self._wb(hist[k].get(tuple(ls[:k])), P)
            for w, p in P.items():
                fill[("w", w)] = p
                if only is not None and w not in only:
                    continue
                pe = E0.get(w, 0.5 if how == "ngram" else 0.0)
                for k in (range(0, W) if how != "top" else (W - 1,)):
                    c = ends[k].get((w,) + tuple(ls[:k]))
                    if c and c[1] > 0:
                        t = (c[0] > 0) + (c[0] < c[1])
                        pe = (c[0] + t * pe) / (c[1] + t)
                end[("w", w)] = p * pe
        else:
            # the filler is a passive attribute (it does not shape sorting): the path is q's; the end is
            # P(end | q) (r1 along q's path) times P(w | q, end) (fills along the path of q + r1 = end marker)
            fills_of = self.ctx.passive
            root = self.ctx.root
            V = [v[1] for v in fills_of(root, FILL) if v[0] == "w"]
            base = {w: 1.0 / (len(V) + 1) for w in V}

            def own(nd):
                return {v[1]: c for v, c in fills_of(nd, FILL).items() if v[0] == "w" and c > 0}

            def endc(nd):
                d = nd.av.get("r1", {})
                n, c = sum(d.values()), d.get(EOS, 0.0)
                return {k: x for k, x in (("e", c), ("n", n - c)) if x > 0}
            P = self._hier_path_mix(dict(q), base, own, how)
            zp = sum(P.values())
            pe = self._hier_path_mix(dict(q), {"e": 0.5, "n": 0.5}, endc, how).get("e", 0.0)
            PE = self._hier_path_mix({**q, "r1": EOS}, base, own, how)
            ze = sum(PE.values())
            for w, p in P.items():
                if p <= 0:
                    continue
                fill[("w", w)] = p / zp
                if only is not None and w not in only:
                    continue
                end[("w", w)] = min(pe * PE.get(w, 0.0) / ze, p / zp) if ze > 0 else 0.0
        cache[key] = (fill, end)
        return cache[key]

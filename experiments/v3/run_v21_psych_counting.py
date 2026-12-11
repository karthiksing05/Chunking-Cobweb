"""Run exact run_snml_psych.py protocol under any control arm:
  counting   : Review v21 baseline — no categories (parse & score), no closure, merge commonest pair >= 2
  parse_off  : no categories during parsing, Full categories during scoring (P- S+)
  score_off  : Full categories during parsing, no categories during scoring (P+ S-)
  all_off    : no categories during parsing or scoring (P- S-)
  chunks_off : Full learner with committed chunk_span_counts zeroed during scoring

Saves JSON to: experiments/v3/results/snml_v2/v21_psych_{arm}.json
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.environ.setdefault("TRELLIS_CWP_BUILD", "/coc/flash10/ksingara3/cobweb-private-trellis-main/build-trellis-snml")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "v3"))

import run_snml_psych as RSP
from run_v21_grammar_suite import ControlledTrellis
from trellis2.trellis_snml import TrellisSNML


class AblationTrellis(ControlledTrellis):
    """Exact 2x2 parsing-vs-scoring + Counting + Chunks-Off ablation subclass."""

    def __init__(self, arm: str, seed: int = 0, **kw):
        self.arm = arm
        super().__init__(
            seed=seed,
            no_cat=(arm in ("counting", "parse_off", "all_off")),
            counting=(arm == "counting"),
            **kw,
        )
        self._in_score = False

    def coarse_node(self, u):
        if self._in_score:
            if self.arm in ("score_off", "all_off", "counting"):
                if u not in self.unit_counts and u not in self.unit_leaf:
                    return None
                nd = self._get_fnode(("S", u))
                self._fid_to_units[nd.id].add(u)
                return nd
            return TrellisSNML.coarse_node(self, u)
        return super().coarse_node(u)

    def score(self, *a, **kw):
        self._in_score = True
        self._invalidate_cache()
        saved_chunks = None
        if self.arm == "chunks_off":
            saved_chunks = self.chunk_span_counts
            self.chunk_span_counts = type(saved_chunks)()
        try:
            return super().score(*a, **kw)
        finally:
            if saved_chunks is not None:
                self.chunk_span_counts = saved_chunks
            self._in_score = False
            self._invalidate_cache()


def main():
    arm = sys.argv[1]
    assert arm in ("counting", "parse_off", "score_off", "all_off", "chunks_off"), arm
    print(f"=== Running full 7-paradigm human psych suite under arm={arm} ===", flush=True)
    RSP.TrellisSNML = lambda seed=0, **kw: AblationTrellis(arm=arm, seed=seed, **kw)

    # Redirect final save path so we never clobber psych_verified.json
    out_dir = os.path.join(ROOT, "experiments", "v3", "results", "snml_v2")
    target = os.path.join(out_dir, f"v21_psych_{arm}.json")
    orig_open = open

    def _patched_open(path, *a, **kw):
        if isinstance(path, str) and path.endswith("psych_verified.json") and a and "w" in a[0]:
            return orig_open(target, *a, **kw)
        return orig_open(path, *a, **kw)

    import builtins
    builtins.open = _patched_open
    try:
        RSP.main()
    finally:
        builtins.open = orig_open
    print(f"=== FINISHED arm={arm} -> {target} ===", flush=True)


if __name__ == "__main__":
    main()

"""R32 E2 / E3-generation driver: r240_r22b.py's BASE pipeline (the word generator, 1,600 attempts) with the learner replaced by the R32 cell's
wrapper subclass of Trellis3R233 (parse_min_bits=0 + cfg + cell options, r240_r32_arms.make_cls).  r240_r22b.py is not modified: it is imported
(its import-time code installs _R233 as the learner class in r214_story / r223 namespaces), the learner class is then overridden in the same two
places (R.Trellis3R214, used by r214_story._r214_make, and the Trellis3R223 name passed to the exec'd t3_story), and r240_r22b.py's own
__main__ block is executed verbatim from its source text.
usage: env R32_CELL=<cell> R22_ARM=base [R233_GRAMMAR=g2 R240_MAXLEN=14] r240_r32_gen.py <the same arguments as r240_r22b.py>"""
import os
import sys
import textwrap

sys.path.insert(0, "src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
assert os.environ.get("R22_ARM", "base") == "base"
import r240_r22b as B  # noqa: E402
import r240_r32_arms as ARMS  # noqa: E402
from trellis2.trellis3_r233 import Trellis3R233  # noqa: E402

CELL = os.environ["R32_CELL"]
CLS = ARMS.make_cls(CELL, Trellis3R233, {"parse_min_bits": 0})
B.R.Trellis3R214 = CLS
ns = dict(B.__dict__)
ns["Trellis3R223"] = CLS
ns["__name__"] = "__main__"
src = open(B.__file__, encoding="utf-8").read()
head = '\nif __name__ == "__main__":\n'
assert src.count(head) == 1
exec(compile(textwrap.dedent(src.split(head)[1]), B.__file__, "exec"), ns)

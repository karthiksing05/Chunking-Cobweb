"""R40 driver: r240_r40_run.py <e1|parse|gen> <args of the R32 script...>  -> runs r240_r32_{e1,parse,gen}.py UNCHANGED (as __main__) with the R40 arm cells installed."""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r240_r40_arms as A40  # noqa: E402

A40.install()
mode = sys.argv[1]
f = os.path.join(HERE, "r240_r32_%s.py" % mode)
sys.argv = [f] + sys.argv[2:]
runpy.run_path(f, run_name="__main__")

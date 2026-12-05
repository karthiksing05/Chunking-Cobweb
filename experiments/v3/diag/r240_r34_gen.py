"""R34 g1 generation for SNpF: registers the R34 cells in r240_r32_arms, then runs r240_r32_gen.py unchanged (same argv / env contract)."""
import os
import runpy
import sys

sys.path.insert(0, "src")
D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D)
import r240_r34_arms  # noqa: E402,F401
runpy.run_path(os.path.join(D, "r240_r32_gen.py"), run_name="__main__")

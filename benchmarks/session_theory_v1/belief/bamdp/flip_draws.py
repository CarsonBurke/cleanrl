"""Draws for `flip` (BamdpDelayedConstant, BamdpStretch): builds flip_draws.c in a scratch folder and runs it.

Arguments, if any, are the first agent and the one after the last. Run through mlq, from any folder.
"""
import pathlib, subprocess, sys, tempfile

here = pathlib.Path(__file__).resolve().parent
with tempfile.TemporaryDirectory(dir="/var/tmp") as d:
    exe = f"{d}/flip_draws"
    subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-fopenmp", str(here / "flip_draws.c"), "-o", exe, "-lm"], check=True)
    subprocess.run([exe, *sys.argv[1:]], check=True)

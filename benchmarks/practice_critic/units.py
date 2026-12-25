"""After the fact: how much of the ranking in the critic's own unit is the unit, and do claims order the other 32 wants?

usage (repo root): python benchmarks/practice_critic/units.py DIR_WITH_CLAIMS
"""

import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, "benchmarks/practice_critic")
from score import BACK, LIVES, PITCH, Life, practice, quantities, times_next  # noqa: E402

if __name__ == "__main__":
    others = np.setdiff1d(np.arange(34), (PITCH, BACK))
    print("life                      | times the next want: gap in own unit, the unit itself, gap / twins | rank correlation with the truth over the 32 others: gap, gap in own unit, gap / twins, change lived")
    kept = {}
    for step in (100, 200, 300):
        for name in LIVES:
            path = Path(sys.argv[1]) / f"{name}_{step}000.npz"
            if not path.exists():
                continue
            q = quantities(np.load(path))
            unit, lived = q["unit alone"], practice(Life(name), step)[1]
            order = [spearmanr(x[others], q["truth"][others])[0] for x in (q["gap"], q["gap, own unit"], q["gap / twins"], lived)]
            kept.setdefault(step, []).append(order)
            print(f"{name[9:]:20} {step}k | {times_next(q['gap, own unit']):5.2f} {unit[PITCH] / unit[others].max():5.2f} {times_next(q['gap / twins']):5.2f} |", " ".join(f"{x:+.2f}" for x in order))
    for step, rows in kept.items():
        print(step, "mean", np.mean(rows, 0).round(2))

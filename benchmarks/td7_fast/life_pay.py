"""Life pay L of every arm of a td7_practice_stack_v2 job, from episodes.jsonl: a broken episode counts 0, one above 26,000 counts 26,000 (benchmarks/one_rule/DESIGN.md).
Arms are repeats of a rule if their names differ only after the last "_"; p is by exact permutation of the arms of two rules, two-sided.
usage: python benchmarks/td7_fast/life_pay.py EXP_NAME [UP_TO_STEP]"""

import glob
import json
import os
import re
import sys
from itertools import combinations

import numpy as np

name, end = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 500000
newest = {}
for folder in sorted(glob.glob(f"runs/HalfCheetah-v4__{name}_*__*__*"), key=lambda f: int(f.rsplit("__", 1)[1])):
    newest[re.fullmatch(rf"HalfCheetah-v4__{re.escape(name)}_(.+)__\d+__\d+", os.path.basename(folder))[1]] = folder
rules = {}
print(f"steps 0 to {end}; pay in millions\n{'arm':14s} {'L':>6s} {'uncapped':>9s} episodes broken above 26k")
for arm, folder in newest.items():
    rows = [r for r in map(json.loads, open(f"{folder}/episodes.jsonl")) if r["step"] <= end]
    pay, broke = np.array([r["pay"] for r in rows]), np.array([r["broke"] for r in rows])
    life = (np.minimum(pay, 26000) * ~broke).sum() / 1e6
    whole = rows[-1]["step"] > end - 1000 and not os.path.exists(f"{folder}/failed.txt")
    print(f"{arm:14s} {life:6.2f} {(pay * ~broke).sum() / 1e6:9.2f} {len(rows):8d} {broke.sum():6d} {((pay > 26000) & ~broke).sum():9d}" + ("" if whole else f"  LEFT OUT: ends at step {rows[-1]['step']}"))
    if whole:
        rules.setdefault(arm.rsplit("_", 1)[0], []).append(life)
for rule, x in rules.items():
    print(f"{rule}: mean {np.mean(x):.2f}" + (f", sd {np.std(x, ddof=1):.2f}, {len(x)} arms" if len(x) > 1 else ", 1 arm"))
for a, b in combinations(rules, 2):
    both, n = np.array(rules[a] + rules[b]), len(rules[a])
    gap = lambda c: abs(both[list(c)].mean() - np.delete(both, list(c)).mean())  # noqa: E731
    splits = [gap(c) for c in combinations(range(len(both)), n)]
    print(f"{a} - {b}: {np.mean(rules[a]) - np.mean(rules[b]):+.2f}, p {np.mean(np.array(splits) >= gap(range(n)) - 1e-9):.3f} of {len(splits)} splits")

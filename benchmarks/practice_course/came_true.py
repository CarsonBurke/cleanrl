"""Exploratory: did the stated chances come true? For every want that did get 20k more own steps, was its pay over the last 2k of them at least 0.9 of the level asked for?

The question to the models allowed 50k life steps; here the 20k own steps may take longer. usage: python benchmarks/practice_course/came_true.py
"""

import json
import sys
from pathlib import Path

import numpy as np

here = Path(__file__).parent
sys.path.insert(0, str(here))
from data import LAST, SHORT, WANTS  # noqa: E402
from forecast import AHEAD, PAY, Life  # noqa: E402

F, C = (json.load(open(here / f)) for f in ("forecast.json", "chain.json"))
rows = []
for name in LAST:
    life, s = Life(name), SHORT[name]
    for a, b in zip(F[s]["chances"], C[s]["chances"]):
        for k in range(PAY):
            n, (T, S, P, _) = a["own"][k], life.runs[k]
            j = np.searchsorted(S, n + AHEAD)
            if n < 0.5 or j >= len(S) or T[j] > life.last:
                continue
            i = np.searchsorted(S, n + AHEAD - 2)
            y = (P[j] - P[i]) / max(S[j] - S[i], 1e-9)
            rows.append((s, k, y >= 0.9 * a["level"], a["both | wide"][k], a["both | lives"][k], b["chain"][k]))
y = np.array([r[2] for r in rows], float)
for col, label in ((3, "both | wide"), (4, "both | lives"), (5, "chain")):
    p = np.array([r[col] for r in rows])
    print(f"{label:14} Brier {((p - y) ** 2).mean():.3f} (always the mean rate: {y.mean() * (1 - y.mean()):.3f})")
    for lo, hi in ((0, 0.1), (0.1, 0.3), (0.3, 0.7), (0.7, 0.9), (0.9, 1.01)):
        m = (p >= lo) & (p < hi)
        if m.any():
            print(f"    {lo:.1f} to {min(hi, 1):.1f}: {m.sum():4d} cases, said {p[m].mean():.2f}, came true {y[m].mean():.2f}")
for s, k in dict.fromkeys(r[:2] for r in rows):
    hit = [r[2] for r in rows if r[:2] == (s, k)]
    print(f"{s:12}{WANTS[k]:>4} came true {sum(hit)} of {len(hit)}")

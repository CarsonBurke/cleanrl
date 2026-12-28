"""How sharp is a before/after comparison of pay inside one episode, against one between episodes?

Saved risen lives, episodes 60-99, turns 100-999 (the start-up is left out).  Blocks of K turns.
inside : mean pay of a block less that of the block a gap of 20 turns later, same episode;
between: the same turns of two episodes in a row.
Turns needed = turns lived on both sides to see a rise of .055 a turn at 80% power (2.8 errors).
The lives keep learning, so real change of the rule is in both; a slow rise is far below either spread.
Guess fixed beforehand: inside needs at least 5 times fewer turns than between (65%), at some K <= 200.
What it cannot say: a change of rule may take longer than the gap to show its full worth.
"""
import glob
import os
import sys

import numpy as np
import torch

sys.path[:0] = [os.getcwd(), "/var/tmp/oab/neon"]
from small_cases_vs_escape import LEAD, config_group, short_life_name  # noqa: E402

SKIP = ("handover", "routes", "newborn", "fresh", "neural_v4", "v4_long", "v4_random", "v4_u2h1a1", "one_life_v6")
Ks, GAP, G = (10, 25, 50, 100, 200, 400), 20, .055
out, names = [], []
for p in sorted(glob.glob(os.path.join(LEAD, "*", "life_rows.pt"))):
    bn = os.path.basename(os.path.dirname(p))
    if any(k in bn for k in SKIP):
        continue
    D = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
    er = np.asarray(D["ep_returns"], float)
    if len(er) < 95 or er[60:].min() < 1000 or er[60:].mean() < 3000:
        continue
    R = D["R"][:100000].reshape(100, 1000).double().numpy()[60:, 100:]
    c = np.concatenate((np.zeros((40, 1)), R.cumsum(1)), 1)
    row = []
    for K in Ks:
        s = np.arange(0, 900 - 2 * K - GAP + 1, max(K // 2, 5))
        a, b = (c[:, s + K] - c[:, s]) / K, (c[:, s + 2 * K + GAP] - c[:, s + K + GAP]) / K
        ins = (b - a).std()
        btw = np.sqrt(np.mean((a[1:] - a[:-1]) ** 2))
        row.append((ins, btw))
    out.append(row)
    names.append(short_life_name(bn))
A = np.array(out)
rate = A[:, :, 1]
print(f"{len(A)} lives that run steadily from episode 60")
print("   K | spread inside  between | turns needed inside  between | ratio of turns, quartiles over lives")
for i, K in enumerate(Ks):
    t = 2 * K * (2.8 * A[:, i] / G) ** 2
    q = np.quantile(t[:, 1] / t[:, 0], (.25, .5, .75))
    print(f"{K:4d} | {np.median(A[:, i, 0]):8.2f} {np.median(A[:, i, 1]):10.2f}   | {np.median(t[:, 0]):12,.0f} {np.median(t[:, 1]):12,.0f}  | {q[0]:.1f} {q[1]:.1f} {q[2]:.1f}")

"""How far the body turned forwards in the relived data, and who lived it.  usage (repo root): python benchmarks/practice_updates/rolls.py"""

import sys

import numpy as np
import torch

sys.path[:0] = [".", "benchmarks/practice_updates"]
from learn import FORK, WANT, recorded  # noqa: E402

rows = torch.load(FORK, map_location="cpu", weights_only=False)["storage"].numpy()
wants = recorded()[0]
turns = np.cumsum(rows[:, 57].reshape(100, 1000), 1) / (2 * np.pi)
parts = ((0, 26), (26, 50), (50, 75), (75, 95), (95, 100))
print("episodes", *parts)
for name, low, high in (("upside down, 0.4 to 0.6 turns", 0.4, 0.6), ("getting back on its feet, 0.6 to 0.95", 0.6, 0.95), ("round, above 0.95", 0.95, 99)):
    print(f"{name:40}", *(int(((turns[a:b] > low) & (turns[a:b] <= high)).sum()) for a, b in parts))
print(f"{'steps lived for forward pitch':40}", *(int((wants[1000 * a : 1000 * b, 1 + WANT] > 0).sum()) for a, b in parts))
print("furthest forward turn by episode from 75 on", dict(enumerate(turns[75:].max(1).round(2).tolist(), 75)))
print("furthest before 75", turns[:75].max().round(2))

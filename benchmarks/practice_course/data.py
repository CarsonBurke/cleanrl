"""Recorded practice lives: one row per stretch of a bare want, with what the agent knew.

Loading follows price_replay2.py of the price replay (own practice counted in 1000 steps of bare stretches). ``last`` cuts each life before its
policies begin to break the simulator (benchmarks/td7_selves/RESULTS.md: break counts); later pay is not a score.
"""

import glob
import json

import numpy as np

LAST = {"practice_value_v1": 1000, "practice_value_v1_pitchenc": 1000, "practice_value_v3": 310, "practice_value_v3_pitchenc": 92,
        "practice_value_v3_full": 450, "practice_value_v4": 1000, "practice_value_v5": 500, "practice_value_v7": 350,
        "practice_value_v8": 350, "practice_control_v1_fixedshare": 1000}
SHORT = {name: name.replace("practice_value_", "").replace("practice_control_v1_", "") for name in LAST}
PAY = 34
WANTS = [("+" if k < 17 else "-") + str(k % 17) for k in range(34)] + ["pay"]


def load(life):
    """dict of arrays over stretches in life order. want: 0..33, PAY, or -1 for a mixture; toward: change of the wanted coordinate in ranges."""
    folder = glob.glob(f"runs/HalfCheetah-v4__td7_{life}__1__*")[0]
    rows, before = [], 0.0
    for r in map(json.loads, open(f"{folder}/stretches.jsonl")):
        steps = r["steps"] / 1000
        rate = r["pay"] / r["steps"]
        fresh = (r["step"] - r["steps"]) % 1000 == 0
        want = -1 if r["ray"] is None else PAY if r["ray"] == -1 else r["ray"]
        k = r["coord"] + (17 if r["want"][1] < 0 else 0)
        toward = r["change"][k % 17] * (1 if k < 17 else -1)
        rows.append((r["step"] / 1000, want, k, steps, rate, toward, 0.0 if fresh else before, float(fresh)))
        before = rate
    a = np.array(rows)
    a = a[a[:, 0] <= LAST[life]]
    return dict(t=a[:, 0], want=a[:, 1].astype(int), ray=a[:, 2].astype(int), steps=a[:, 3], rate=a[:, 4], toward=a[:, 5], before=a[:, 6], fresh=a[:, 7])

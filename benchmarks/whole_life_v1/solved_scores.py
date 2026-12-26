"""The readings of td7_solved_claim_stack_v1: python benchmarks/whole_life_v1/solved_scores.py [exp_name]"""

import glob
import json
import sys

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

name, at = (sys.argv + ["solved_claim_v1"])[1], (50000, 75000, 100000)
RULES = ("td7", "critic4", "all4", "solved_today", "solved_lived")
pay, lived, claim, came, extra = ({rule: [] for rule in RULES} for _ in range(5))
for rule in RULES:
    for run in sorted(glob.glob(f"runs/HalfCheetah-v4__{name}_{rule}_4??__1__*")):
        log = EventAccumulator(run, size_guidance={"scalars": 0}).Reload()
        series = lambda tag: {x.step: x.value for x in log.Scalars(tag)} if tag in log.Tags()["scalars"] else {}  # noqa: E731
        ends = [json.loads(line) for line in open(f"{run}/episodes.jsonl")]
        evals, q = series("charts/episodic_return"), series("losses/q_values")
        per_act = 8 if rule.endswith("4") else 2
        pay[rule].append([evals.get(t, np.nan) for t in at])
        lived[rule].append([np.mean([e["pay"] for e in ends if t - 10000 < e["step"] <= t]) for t in at])
        rewards = np.load(f"{run}/steps.npy", mmap_mode="r")["pay"]
        going, ahead = 0.0, np.zeros(len(rewards))
        for t in range(len(rewards) - 1, -1, -1):
            going = rewards[t] + 0.99 * going * (t % 1000 != 999)
            ahead[t] = going
        came[rule].append([np.mean([ahead[e : e + 700].mean() for e in range(t - 5000, t, 1000)]) for t in at])
        claim[rule].append([q.get(max([u for u in q if u <= (t - 26000) * per_act], default=0), np.nan) for t in at])
        if rule.startswith("solved"):
            solves = [json.loads(line) for line in open(f"{run}/solves.jsonl")]
            extra[rule].append((run[-24:-14], solves))
for title, table in (("pay of 10 evaluation episodes", pay), ("pay lived in the ten episodes before", lived), ("TD7's own mean claim on its batches", claim), ("discounted pay that came, last five episodes", came)):
    print(f"\n{title}, at {at}")
    for rule in RULES:
        x = np.array(table[rule])
        if len(x):
            sd = x.std(0, ddof=1) if len(x) > 1 else 0 * x[0]
            print(f"{rule:13}", " | ".join(f"{m:7.0f} (sd {s:5.0f})  {' '.join(f'{v:6.0f}' for v in col)}" for m, s, col in zip(x.mean(0), sd, x.T)))
x = {rule: np.array(pay[rule]) for rule in RULES}
if all(len(x[rule]) > 1 for rule in ("critic4", "all4", "solved_today")):
    for i in (0, 2):
        best = max(("critic4", "all4"), key=lambda rule: x[rule][:, i].mean())
        spread = np.sqrt((x[best][:, i].var(ddof=1) + x["solved_today"][:, i].var(ddof=1)) / 2)
        gain = x["solved_today"][:, i].mean() - x[best][:, i].mean()
        print(f"mark at {at[i]}: solved_today less {best} = {gain:.0f}, spread between lives {spread:.0f}: {'passed' if gain > spread else 'FAILED'}; less td7 = {x['solved_today'][:, i].mean() - x['td7'][:, i].mean():.0f}")
print("\nsolves at the rows shown, mean over lives: miss, miss solved, claim, claim solved, largest claim solved; and the most of (claim solved / claim) over the life after 40k")
for rule in ("solved_today", "solved_lived"):
    for rows in (30000, 50000, 75000, 100000):
        near = [min(s, key=lambda r: abs(r["rows"] - rows)) for _, s in extra[rule]]
        if near:
            print(rule, rows, [round(float(np.mean([r[c] for r in near])), 2) for c in ("miss", "miss_solved", "claim", "claim_solved", "largest")], [round(max(r["claim_solved"] / r["claim"] for r in s if r["rows"] > 40000), 2) for _, s in extra[rule]])

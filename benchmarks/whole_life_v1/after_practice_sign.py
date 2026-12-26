"""Is there a sign in the life itself that a want has nothing more to teach? Fine drawn and lived lives (v5, v6; a version and a name part may be given).
All from steps.npy and stretches.jsonl, by 50k acts to 500k.
  own      whole turns per 1000 acts under bare forward wants
  pay      the same under pay; ``rest``: only the acts since a reset that fell under pay, so that rolling begun by a practised self doesn't count
  share    pay / own, and rest / own with both counted since a reset only: how much of what the want asks for the pay self does anyway
  growth   own of these 50k acts over own of the 50k before, less 1
  asked    along all bare wants, in the critic's units (a change over its rms): what the practised self does along its want an act, and what the pay self does
           along the same wants, by the sign of the want's pitch
D. Gain of the pay self's evaluations over the next 100k acts against forward practice in them, split by pay / own and by growth of the last 50k acts."""
import glob
import json
import re
import sys

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

pattern = sys.argv[1] if len(sys.argv) > 1 else "v[56]_*fine*"
ends, data = np.arange(50000, 500001, 50000), []
for run in sorted(glob.glob(f"runs/HalfCheetah-v4__td7_practice_stack_{pattern}__1__*")):
    name = re.search(r"stack_(v\d_.+)__1__", run)[1]
    if "beside" in name or "plain" in name:
        continue
    x = np.load(f"{run}/steps.npy", mmap_mode="r")
    turn, place = np.asarray(x["change"][:, 1], float) / 2 / np.pi, np.asarray(x["place"])
    n = len(turn)
    c, asked = np.asarray(x["change"], float), []
    rms = np.sqrt((c**2).mean(0))
    kind, rest, forward = np.zeros(n, int), np.zeros(n, bool), np.zeros(n, bool)  # 1 pay, 2 bare forward
    for s in (json.loads(line) for line in open(f"{run}/stretches.jsonl")):
        a, b = s["step"] - s["steps"], s["step"]
        kind[a:b] = 1 if s["ray"] == -1 else 2 if s["want"][0] == 0 and s["want"][2] > 0 else 0
        forward[a:b] = s["ray"] is None and s["want"][2] > 0
        if s["ray"] == -1 or s["want"][0] == 0:
            asked.append((b, s["ray"] == -1, s["steps"], np.array(s["want"][1:]), np.array(s["change"]) / rms))
        rest[a:b] = place[a:b] <= np.arange(b - a)  # the reset lies within this stretch
    rate = lambda keep: 1000 * turn[keep].mean() if keep.any() else np.nan
    at = np.arange(n)
    table = lambda a, b: [rate((at >= a) & (at < b) & keep) for keep in (kind == 2, kind == 1, (kind == 1) & rest, (kind == 2) & rest)]
    own, pay, fresh, first = np.array([table(e - 50000, e) for e in ends]).T
    show = lambda v, f: " ".join(f"{q:{f}}" for q in v)
    print(f"{name}\n   own      {show(own, '7.1f')}\n   pay      {show(pay, '7.1f')}\n   rest     {show(fresh, '7.1f')}\n   pay/own  {show(pay / own, '7.2f')}\n   rest/own {show(fresh / first, '7.2f')}   both since a reset\n"
          f"   growth           {show(own[1:] / own[:-1] - 1, '7.2f')}")
    for sign, text in ((1, "forward "), (-1, "backward")):
        did, pays = [], []
        for e in ends:
            here = [q for q in asked if e - 50000 < q[0] <= e]
            bare = [q for q in here if not q[1] and q[3][1] * sign > 0]
            acts = sum(q[2] for q in bare)
            want = sum(q[2] * q[3] for q in bare) / acts if acts else np.full(17, np.nan)
            did.append(sum(q[3] @ q[4] for q in bare) / acts if acts else np.nan)
            pays.append(want @ sum(q[4] for q in here if q[1]) / sum(q[2] for q in here if q[1]))
        print(f"   asked {text} practised {show(did, '6.2f')}\n                  pay self  {show(pays, '6.2f')}")
    events = EventAccumulator(run, size_guidance={"scalars": 0})
    events.Reload()
    step, value = np.array([(e.step, e.value) for e in events.Scalars("charts/episodic_return")]).T
    level = lambda a, b: value[(step > a) & (step <= b)].mean() / 1000
    for a in range(75000, 400001, 25000):
        o, p, f, g = table(a - 50000, a)
        data.append((name, (p / o, o / table(a - 100000, a - 50000)[0] - 1 if a >= 100000 else np.nan, f / g), level(a - 30000, a), forward[a : a + 100000].sum() / 1000, level(a + 70000, a + 100000) - level(a - 30000, a)))
print("D.")
for text, keep in (("pay / own below .5", lambda q: q[0] < 0.5), ("pay / own .5 to .9", lambda q: 0.5 <= q[0] < 0.9), ("pay / own .9 or more", lambda q: q[0] >= 0.9),
                   ("rest / own below .5", lambda q: q[2] < 0.5), ("rest / own .5 to .9", lambda q: 0.5 <= q[2] < 0.9), ("rest / own .9 or more", lambda q: q[2] >= 0.9),
                   ("growth .15 or more", lambda q: q[1] >= 0.15), ("growth .05 to .15", lambda q: 0.05 <= q[1] < 0.15), ("growth below .05", lambda q: q[1] < 0.05)):
    d = [q for q in data if keep(q[1])]
    if len({q[0] for q in d}) < 3:
        print(f"  {text}: {len(d)} windows, too few lives")
        continue
    X, y, g = np.array([[1, q[2], q[3]] for q in d]), np.array([q[4] for q in d]), np.array([q[0] for q in d])
    fit, names, rng = np.linalg.lstsq(X, y, rcond=None)[0], sorted(set(g)), np.random.default_rng(0)
    boot = [np.linalg.lstsq(X[k], y[k], rcond=None)[0][2] for k in (np.concatenate([np.flatnonzero(g == c) for c in rng.choice(names, len(names))]) for _ in range(2000))]
    print(f"  {text}: {len(d)} windows, {len(names)} lives, level {X[:, 1].mean():.1f}, gain {y.mean():+.1f}k; {fit[2]:+.3f}k per 1k acts forward (90% over lives {np.percentile(boot, 5):+.3f} to {np.percentile(boot, 95):+.3f})")

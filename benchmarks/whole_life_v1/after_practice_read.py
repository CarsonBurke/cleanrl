"""From the records only: what does practice still bring once the pay self rolls, and does the life itself show it? Fine lives (step / 8) of v1, v5 and v6.
A. By 50k acts: pay self's evaluations (thousands), acts on wants with a forward pitch part (thousands), and from the critic's own books, on the batches' pay rows:
   ``became``, the share of next states from which it would rather go on as the other drawn self, and ``gain``, how much more it says that is worth, over its value.
   Then what is lived: turns per 1000 acts under bare forward wants and under pay, and pay per 1000 acts under both.
B. Gain of the pay self over the next 100k acts against forward practice in those acts, all windows, before and after it first rolls (pay of 12.5k or more in
   evaluation stands for that, 11.5 to 12.5k being where plain running ends), with its present level taken out by regression.
C. The same by level: gain over the next 50k acts from a level of 13 to 15k, 15 to 17k and above, by rule."""
import glob
import json
import re

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

lives = {}
for run in sorted(glob.glob("runs/HalfCheetah-v4__td7_practice_stack_v[156]_*fine*__1__*")):
    name = re.search(r"stack_(v\d_.+)__1__", run)[1]
    if "one_update" in name:
        continue
    events = EventAccumulator(run, size_guidance={"scalars": 0})
    events.Reload()
    tags = events.Tags()["scalars"]
    scalar = {}
    for short, tag in (("pay", "charts/episodic_return"), ("became", "losses/pay_became"), ("gain", "losses/pay_gain"), ("q", "losses/q_values")):
        if tag in tags:
            x = events.Scalars(tag)
            scalar[short] = np.array([(e.step, e.value) for e in x]).T
    s = [json.loads(line) for line in open(f"{run}/stretches.jsonl")]
    lives[name] = dict(scalar=scalar, stretches=s, old=name.startswith("v1"))


def level(life, a, b):
    step, value = life["scalar"]["pay"]
    return value[(step > a) & (step <= b)].mean() / 1000


def forward(life, x):
    if life["old"]:
        return x["ray"] != -1 and x["coord"] == 1 and x["want"][1] > 0
    return x["ray"] is None and x["want"][2] > 0


def acts(life, a, b, keep):
    return sum(x["steps"] for x in life["stretches"] if a < x["step"] <= b and keep(x)) / 1000


ends = range(50000, 500001, 50000)
print("A. by 50k acts, 50k to 500k")
for name, life in lives.items():
    rows = {"pay self": [level(life, e - 50000, e) for e in ends], "fwd acts": [acts(life, e - 50000, e, lambda x: forward(life, x)) for e in ends]}
    if "became" in life["scalar"] and life["scalar"]["became"][1].max() > 0:
        mean = lambda key, e: (lambda s, v: v[(s > 2 * (e - 50000 - 25000)) & (s <= 2 * (e - 25000))].mean() if ((s > 2 * (e - 75000)) & (s <= 2 * (e - 25000))).any() else np.nan)(*life["scalar"][key])
        rows["became"] = [mean("became", e) for e in ends]
        rows["gain %"] = [100 * mean("gain", e) / max(abs(mean("q", e)), 1e-9) for e in ends]
    if not life["old"]:
        for what, value in (("turns", lambda x: x["change"][1] / 2 / np.pi), ("paid", lambda x: x["pay"] / 1000)):
            for who, keep in (("bare", lambda x: x["ray"] is None and x["want"][0] == 0 and x["want"][2] > 0), ("pay", lambda x: x["ray"] == -1)):
                rows[f"{what} {who}"] = []
                for e in ends:
                    of = [x for x in life["stretches"] if e - 50000 < x["step"] <= e and keep(x)]
                    rows[f"{what} {who}"].append(sum(value(x) for x in of) / max(sum(x["steps"] for x in of), 1) * 1000)
    print(name)
    for key, row in rows.items():
        print(f"   {key:11}" + " ".join(f"{x:7.2f}" if key in ("became", "gain %") else f"{x:7.1f}" for x in row))

print("\nB. gain of the pay self (evaluations, mean of 30k acts) over the next 100k acts")
data = []
for name, life in lives.items():
    rolled = False
    for a in range(75000, 400001, 25000):
        now, then = level(life, a - 30000, a), level(life, a + 70000, a + 100000)
        rolled = rolled or now >= 12.5
        kind = "plain" if "control" in name else "list" if "uniform" in name else "v11" if "v11" in name else "lived" if "lived" in name else "drawn"
        data.append((name, kind, rolled, now, acts(life, a, a + 100000, lambda x: forward(life, x)), acts(life, 0, a, lambda x: forward(life, x)), then - now))
for after in (False, True):
    d = [x for x in data if x[2] == after]
    X = np.array([[1, x[3], x[4]] for x in d])
    y = np.array([x[6] for x in d])
    groups = np.array([x[0] for x in d])
    fit = np.linalg.lstsq(X, y, rcond=None)[0]
    boot, names, rng = [], sorted(set(groups)), np.random.default_rng(0)
    for _ in range(2000):  # whole lives are drawn again, as windows of one life overlap
        pick = np.concatenate([np.flatnonzero(groups == g) for g in rng.choice(names, len(names))])
        boot.append(np.linalg.lstsq(X[pick], y[pick], rcond=None)[0][2])
    print(f"  {'after' if after else 'before'} it rolls: {len(d)} windows, {len(names)} lives; gain = {fit[0]:.1f} {fit[1]:+.2f} level {fit[2]:+.3f} per 1k acts forward "
          f"(90% over lives {np.percentile(boot, 5):+.3f} to {np.percentile(boot, 95):+.3f})")
    for kind in ("plain", "list", "v11", "drawn", "lived"):
        of = [x for x in d if x[1] == kind]
        if of:
            print(f"     {kind:6} windows {len(of):3}, lives {len({x[0] for x in of})}: forward acts {np.mean([x[4] for x in of]):5.1f}k, level {np.mean([x[3] for x in of]):5.1f}, gain {np.mean([x[6] for x in of]):+.1f}")

print("\nC. gain over the next 50k acts by level, after it rolls")
for lo, hi in ((12.5, 14), (14, 15.5), (15.5, 17), (17, 18.5)):
    line = ""
    for kind in ("v11", "drawn", "lived"):
        of = []
        for name, life in lives.items():
            if kind == ("v11" if "v11" in name else "lived" if "lived" in name else "drawn" if ("apart" in name or "drawn" in name or "beside" in name) else ""):
                for a in range(100000, 450001, 25000):
                    now = level(life, a - 30000, a)
                    if lo <= now < hi:
                        of.append((name, level(life, a + 20000, a + 50000) - now, acts(life, a, a + 50000, lambda x: forward(life, x))))
        if of:
            line += f" | {kind} {np.mean([x[1] for x in of]):+.2f} with {np.mean([x[2] for x in of]):.0f}k forward ({len(of)} windows, {len({x[0] for x in of})} lives)"
    print(f"  {lo} to {hi}k{line}")

"""Drawn wants (td7_practice_stack_v4) beside the stacked lives of v11 (plan), of the uniform list and of the control (td7_practice_stack_v1).
1. The pay self saved every 25k steps, 10 episodes: pay and full forward turns. Rolling: 50 turns or more an episode. 2. The pay self at 300k and 500k and the
best kept one, 100 fresh episodes at the benchmark's own physics step, and the same policies with the step divided by 8 (a diagnostic, not a score): pay of the
unbroken ones, broken of 100, and S of scores.py (broken or above 26,000 counts 0). 3. What the drawn arms lived.
usage: python benchmarks/whole_life_v1/drawn_wants_scores.py [--threads N]"""

import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
from cleanrl.shared.hc_lives import Bodies  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--threads", type=int, default=12)
threads = parser.parse_args().threads
CAP = 26000


def flat(saved):
    """The weights that act, as hc_lives.c reads them."""
    encoder, actor = saved["fixed_encoder"], saved["actor"]
    parts = [encoder[f"zs{i}.{p}"].T for i in (1, 2, 3) for p in ("weight", "bias")] + [actor[f"l{i}.{p}"].T for i in (0, 1, 2) for p in ("weight", "bias")]
    parts += [torch.cat([actor[f"l3.{p}"], actor[f"l3_logstd.{p}"]]).T for p in ("weight", "bias")]
    return torch.cat([x.reshape(-1) for x in parts]).numpy().astype(np.float32)


def live(bodies, n, path):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    lives, first, final = bodies.live(range(n), policy=[flat(saved)] * n, wants=[np.asarray(saved["want"], np.float32)] * n, threads=threads)
    return np.array([x.pay for x in lives]), (final - first)[:, 1] / (2 * np.pi), np.array([x.broke for x in lives], bool)


runs = {}
for name in ("v11", "ten_v11", "v11_stay", "ten_v11_stay", "uniform", "ten_uniform", "control", "ten_control"):
    runs[name] = glob.glob(f"runs/HalfCheetah-v4__td7_practice_stack_v1_{name}__1__*")[0]
for run in sorted(glob.glob("runs/HalfCheetah-v4__td7_practice_stack_v4_*__1__*")):
    runs[re.search(r"stack_v4_(.+)__1__", run)[1]] = run

steps, few = range(100000, 500001, 25000), Bodies([50000 + i for i in range(10)], [1] * 10)
print("pay self, thousands (turns; median episode; b: broken of 10)\n" + " " * 13 + "".join(f"{s // 1000:>13}k" for s in steps))
for name, run in runs.items():
    line, since = "", None
    for s in steps:
        path = f"{run}/pay_{s}.cleanrl_model"
        if not os.path.exists(path):
            line += f"{'-':>14}"
            continue
        pay, turns, broke = live(few, 10, path)
        good = ~broke if not broke.all() else np.ones(10, bool)
        line += f"{np.median(pay[good]) / 1000:6.1f} ({np.median(turns[good]):3.0f}{'b' + str(broke.sum()) if broke.any() else ''})".rjust(14)
        since = since or (s if np.median(turns[good]) >= 50 else None)
    print(f"{name:13}{line} | rolling from {since}", flush=True)

print("\n| life | policy | pay, own step | broken | S | pay, step / 8 | broken |\n|---|---|---|---|---|---|---|")
own, fine = (Bodies([70000 + i for i in range(100)], [d] * 100) for d in (1, 8))
for name, run in runs.items():
    for which in ("pay_300000", "best_unbroken", "pay_500000"):
        path = f"{run}/{which}.cleanrl_model"
        if os.path.exists(path):
            cells = []
            for bodies in (own, fine):
                pay, _, broke = live(bodies, 100, path)
                cells += [f"{pay[~broke].mean() if not broke.all() else np.nan:,.0f}", f"{broke.sum()}"]
                if bodies is own:
                    cells.append(f"{np.where(broke | (pay > CAP), 0, pay).mean():,.0f}")
            print(f"| {name} | {which} | " + " | ".join(cells) + " |", flush=True)

print("\nlived by the drawn arms, by 100k / 200k / 300k / end: acts for pay; acts on drawn wants under which the pitch part is forward, backward; whole forward turns in drawn stretches")
for name, run in runs.items():
    if "stack_v4" in run:
        s, out = [json.loads(line) for line in open(f"{run}/stretches.jsonl")], []
        for end in (100000, 200000, 300000, 10**9):
            rows = [x for x in s if x["step"] <= end]
            of = lambda keep: sum(x["steps"] for x in rows if keep(x)) // 1000
            turned = sum(max(x["change"][1], 0) for x in rows if x["ray"] is None) / (2 * np.pi)
            out.append(f"{of(lambda x: x['ray'] == -1)}k {of(lambda x: x['ray'] is None and x['want'][2] > 0)}k {of(lambda x: x['ray'] is None and x['want'][2] < 0)}k {turned:.0f}")
        spread = [json.loads(line) for line in open(f"{run}/spread.jsonl")]
        at = [min(spread, key=lambda x: abs(x["step"] - e)) for e in (26000, 50000, 100000, 200000, 300000)]
        print(f"{name:9} " + " / ".join(out) + " | first and second spread at 26k, 50k, 100k, 200k, 300k: " + ", ".join(f"{x['ratio'][0]:.2f} {x['ratio'][1]:.2f}" for x in at))

"""td7_practice_stack_v5 (own starts, told, fine physics) beside every stacked life on file (v1: v11, uniform, control; v4: drawn wants from one start).
1. The pay self saved every 25k steps, 10 episodes in the physics the life was lived in: median pay of the unbroken, median full forward turns, broken.
2. The pay self at 300k and 500k, 100 fresh episodes, at the benchmark's own step and with the step divided by 8. ``mean`` is of all episodes as the environment
   paid them, broken ones too, and is the benchmark's number; ``S`` counts broken ones and those above 26,000 as 0. Step / 8 is a diagnostic, not a score.
3. What the drawn and told lives practised.
usage: python benchmarks/whole_life_v1/drawn_starts_scores.py [--threads N]"""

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
for version in (1, 4, 5):
    for run in sorted(glob.glob(f"runs/HalfCheetah-v4__td7_practice_stack_v{version}_*__1__*")):
        name = re.search(r"stack_v\d_(.+)__1__", run)[1]
        if "one_update" not in name:
            runs[f"v{version} {name}"] = run
order = sorted(runs, key=lambda name: ("_fine" in name, name))

steps = range(100000, 500001, 25000)
few = {divide: Bodies([50000 + i for i in range(10)], [divide] * 10) for divide in (1, 8)}
print("## pay self in its own physics, thousands (turns; b: broken of 10)\n" + " " * 20 + "".join(f"{s // 1000:>13}k" for s in steps))
for name in order:
    line, since = "", None
    for s in steps:
        path = f"{runs[name]}/pay_{s}.cleanrl_model"
        if not os.path.exists(path):
            line += f"{'-':>14}"
            continue
        pay, turns, broke = live(few[8 if "_fine" in name else 1], 10, path)
        good = ~broke if not broke.all() else np.ones(10, bool)
        line += f"{np.median(pay[good]) / 1000:6.1f} ({np.median(turns[good]):3.0f}{'b' + str(broke.sum()) if broke.any() else ''})".rjust(14)
        since = since or (s if np.median(turns[good]) >= 50 else None)
    print(f"{name:20}{line} | rolling from {since}", flush=True)

print("\n| life | at | mean | broken | unbroken mean | S | step / 8 | broken there | turns, own step and step / 8 |\n|---|---|---|---|---|---|---|---|---|")
many = {divide: Bodies([70000 + i for i in range(100)], [divide] * 100) for divide in (1, 8)}
for name in order:
    for s in (300000, 500000):
        path = f"{runs[name]}/pay_{s}.cleanrl_model"
        if os.path.exists(path):
            (pay, turns, broke), (fine, fine_turns, fine_broke) = (live(many[divide], 100, path) for divide in (1, 8))
            whole = f"{pay[~broke].mean():,.0f}" if not broke.all() else "-"
            print(f"| {name} | {s // 1000}k | {pay.mean():,.0f} | {broke.sum()} | {whole} | {np.where(broke | (pay > CAP), 0, pay).mean():,.0f} | {fine.mean():,.0f} | {fine_broke.sum()} | "
                  f"{np.median(turns):.0f}, {np.median(fine_turns):.0f} |", flush=True)

print("\n## practised by 100k / 200k / 300k / end: acts for pay; on wants whose pitch part is forward; backward; whole forward turns; whole backward turns in drawn stretches")
for name in order:
    if os.path.exists(f"{runs[name]}/spread.jsonl"):
        s, out = [json.loads(line) for line in open(f"{runs[name]}/stretches.jsonl")], []
        for end in (100000, 200000, 300000, 10**9):
            rows = [x for x in s if x["step"] <= end]
            of = lambda keep: sum(x["steps"] for x in rows if keep(x)) / 1000
            turned = np.array([x["change"][1] for x in rows if x["ray"] is None]) / (2 * np.pi)
            out.append(f"{of(lambda x: x['ray'] == -1):.0f}k {of(lambda x: x['ray'] is None and x['want'][2] > 0):.0f}k {of(lambda x: x['ray'] is None and x['want'][2] < 0):.0f}k "
                       f"{turned.clip(0).sum():.0f} {-turned.clip(None, 0).sum():.0f}")
        spread = [json.loads(line) for line in open(f"{runs[name]}/spread.jsonl")]
        at = [min(spread, key=lambda x: abs(x["step"] - e))["ratio"] for e in (26000, 50000, 100000, 200000, 300000)]
        print(f"{name:20} " + " / ".join(out) + " | first, second spread at 26, 50, 100, 200, 300k: " + ", ".join(f"{a[0]:.2f} {a[1]:.2f}" for a in at))

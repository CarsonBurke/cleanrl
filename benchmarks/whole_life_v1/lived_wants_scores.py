"""lived_apart (td7_practice_stack_v6) against drawn_apart (v5, and v6 for streams 21 and 22), paired by stream. Pay in thousands, life pay in millions.
1. Life pay to 100k, 200k, ... as the environment paid it (broken episodes too), and with broken ones as 0 and 26,000 as the most an episode counts.
2. The pay self saved at 300k and 500k: 100 episodes at the benchmark's step (mean of all, broken, S) and at step / 8; for both of a pair from the same start poses.
3. The first saved pay self (25k apart) that turns 50 times or more, in its own physics, and what the pay self's own stretches paid per 50k acts lived.
4. What the lived wants are like, and whether anything narrows: spread.jsonl's ``own``; what was practised.
5. How far two runs of one and the same arm differ in life pay: v1's v11, v11_stay and their fine ones, each run twice (same seeds; the GPU's rounding differs).
usage: python benchmarks/whole_life_v1/lived_wants_scores.py [--threads N]"""

import argparse
import glob
import json
import sys

import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

sys.path.insert(0, ".")
from cleanrl.shared.hc_lives import Bodies  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--threads", type=int, default=12)
threads = parser.parse_args().threads
CAP = 26000
find = lambda name: glob.glob(f"runs/HalfCheetah-v4__td7_practice_stack_{name}__1__*")[0]
PAIRS = {("fine", 14): ("v5_apart_fine_1", "v6_lived_fine_14"), ("fine", 15): ("v5_apart_fine_2", "v6_lived_fine_15"), ("fine", 16): ("v5_apart_fine_3", "v6_lived_fine_16"),
         ("fine", 21): ("v6_drawn_fine_21", "v6_lived_fine_21"), ("fine", 22): ("v6_drawn_fine_22", "v6_lived_fine_22"),
         ("coarse", 11): ("v5_apart_1", "v6_lived_11"), ("coarse", 12): ("v5_apart_2", "v6_lived_12"), ("coarse", 13): ("v5_apart_3", "v6_lived_13")}


def flat(saved):
    """The weights that act, as hc_lives.c reads them."""
    encoder, actor = saved["fixed_encoder"], saved["actor"]
    parts = [encoder[f"zs{i}.{p}"].T for i in (1, 2, 3) for p in ("weight", "bias")] + [actor[f"l{i}.{p}"].T for i in (0, 1, 2) for p in ("weight", "bias")]
    parts += [torch.cat([actor[f"l3.{p}"], actor[f"l3_logstd.{p}"]]).T for p in ("weight", "bias")]
    return torch.cat([x.reshape(-1) for x in parts]).numpy().astype(np.float32)


def live(n, divide, path, seed):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    bodies = Bodies([seed + i for i in range(n)], [divide] * n, seeded_start=True)  # fresh ones, so that every policy starts from the same poses
    lives, first, final = bodies.live(range(n), policy=[flat(saved)] * n, wants=[np.asarray(saved["want"], np.float32)] * n, threads=threads)
    return np.array([x.pay for x in lives]), (final - first)[:, 1] / (2 * np.pi), np.array([x.broke for x in lives], bool)


def read(name, file):
    return [json.loads(line) for line in open(f"{find(name)}/{file}.jsonl")]


print("1. life pay, millions: to 100k 200k 300k 400k 500k, as paid | counted")
for (physics, stream), pair in PAIRS.items():
    whole = []
    for name in pair:
        rows = read(name, "episodes")
        step, pay, broke = (np.array([r[key] for r in rows], float) for key in ("step", "pay", "broke"))
        counted = np.minimum(pay, CAP) * (1 - broke)
        to = [(pay[step <= end].sum() / 1e6, counted[step <= end].sum() / 1e6) for end in range(100000, 500001, 100000)]
        whole.append(to[-1])
        print(f"  {physics:6} {stream} {name:18} " + " ".join(f"{x:6.2f}" for x, _ in to) + "  | " + " ".join(f"{x:6.2f}" for _, x in to) + f"  | lived episodes broken {broke.sum():.0f}")
    print(f"{'':12}lived over drawn: {100 * (whole[1][0] / whole[0][0] - 1):+.1f}% as paid, {100 * (whole[1][1] / whole[0][1] - 1):+.1f}% counted")

print("\n5. the same arm run twice, life/total_pay_steps at the end, millions")
for name in ("v11", "v11_stay", "v11_fine", "v11_stay_fine", "uniform", "uniform_fine", "control", "control_fine"):
    ends = []
    for run in (f"v1_{name}", f"v1_ten_{name}"):
        found = glob.glob(f"runs/HalfCheetah-v4__td7_practice_stack_{run}__1__*")
        if found:
            events = EventAccumulator(found[0], size_guidance={"scalars": 0})
            events.Reload()
            ends.append(events.Scalars("life/total_pay_steps")[-1].value / 1e6)
    if len(ends) == 2:
        print(f"  {name:14} {ends[0]:.2f} {ends[1]:.2f}  {100 * (max(ends) / min(ends) - 1):.1f}% apart")

print("\n3. pay self in its own physics every 25k acts from 100k, 10 episodes: median pay (turns); and the pay lived by the pay self per 1000 acts, by 50k acts")
for (physics, stream), pair in PAIRS.items():
    for name in pair:
        line, since = "", None
        for s in range(100000, 500001, 25000):
            pay, turns, broke = live(10, 8 if physics == "fine" else 1, f"{find(name)}/pay_{s}.cleanrl_model", 50000)
            good = ~broke if not broke.all() else np.ones(10, bool)
            line += f"{np.median(pay[good]) / 1000:6.1f} ({np.median(turns[good]):3.0f})"
            since = since or (s if np.median(turns[good]) >= 50 else None)
        rows = [x for x in read(name, "stretches") if x["ray"] == -1]
        by = [[x for x in rows if end - 50000 < x["step"] <= end] for end in range(50000, 500001, 50000)]
        print(f"  {name:18}{line} | rolling from {since}\n{'':20}lived: " + " ".join(f"{sum(x['pay'] for x in b) / sum(x['steps'] for x in b):5.1f}" for b in by), flush=True)

print("\n2. | stream | life | at | mean | broken | S | step / 8 |\n|---|---|---|---|---|---|---|")
for (physics, stream), pair in PAIRS.items():
    for s in (300000, 500000):
        for name in pair:
            (pay, _, broke), (fine, _, _) = (live(100, divide, f"{find(name)}/pay_{s}.cleanrl_model", 70000) for divide in (1, 8))
            print(f"| {physics} {stream} | {name} | {s // 1000}k | {pay.mean():,.0f} | {broke.sum()} | {np.where(broke | (pay > CAP), 0, pay).mean():,.0f} | {fine.mean():,.0f} |", flush=True)

print("\n4. wants of the life's own episodes, at 26k 50k 100k 200k 300k 400k 500k: episodes that count / directions / forward / of the last 50")
for pair in PAIRS.values():
    for name in pair:
        if name.startswith("v6"):
            rows = read(name, "spread")
            at = [min(rows, key=lambda x: abs(x["step"] - e))["own"] for e in (26000, 50000, 100000, 200000, 300000, 400000, 500000)]
            print(f"  {name:18} " + "  ".join(f"{x['episodes']:.0f}/{x['directions']:.2f}/{x['forward']:.2f}/{x['recent']:.2f}" for x in at))
print("practised, by 100k / 200k / 300k / end: k acts on wants forward, backward; whole turns forward, backward; pay per 1000 acts under drawn wants, thousands")
for pair in PAIRS.values():
    for name in pair:
        out = []
        for end in (100000, 200000, 300000, 10**9):
            rows = [x for x in read(name, "stretches") if x["step"] <= end and x["ray"] is None]
            turned = np.array([x["change"][1] for x in rows]) / (2 * np.pi)
            out.append(f"{sum(x['steps'] for x in rows if x['want'][2] > 0) / 1000:.0f} {sum(x['steps'] for x in rows if x['want'][2] < 0) / 1000:.0f}, {turned.clip(0).sum():.0f} "
                       f"{-turned.clip(None, 0).sum():.0f}, {sum(x['pay'] for x in rows) / sum(x['steps'] for x in rows):.1f}")
        print(f"  {name:18} " + " / ".join(out))

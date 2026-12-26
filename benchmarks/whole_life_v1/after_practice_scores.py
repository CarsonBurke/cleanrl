"""v7's fine lives beside v6's lived_apart, paired by stream: plain, told_forward (forward pitch given by hand), lived_apart with practice ended at 250k acts.
0. Up to where an ended life is v6's to the byte: steps.npy, all columns.
1. Life pay to 100k, 200k, ... in millions, over plain and over v6; the pay self's evaluated level over the last 50k acts to 250k and to 500k.
1b. From when on the life so far has paid more than plain's (the drawn wants' too).
2. The pay self saved at 300k and 500k: 100 episodes at the benchmark's step (mean of all, broken, S) and at step / 8, the same start poses for all.
3. The first saved pay self (25k apart) that turns 50 times or more in its own physics.
4. From 250k on, ended against v6: what each of the two paid per 1000 acts under pay and under practice.
usage: python benchmarks/whole_life_v1/after_practice_scores.py [--threads N]"""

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


STREAMS = {14: ("v7_plain_14", "v6_lived_fine_14", "v7_forward_14", "v7_ended_14"), 16: ("v7_plain_16", "v6_lived_fine_16", "v7_forward_16", "v7_ended_16"),
           21: ("v6_lived_fine_21", "v7_ended_21"), 22: ("v7_plain_22", "v6_lived_fine_22", "v7_forward_22", "v7_ended_22")}
ENDS = range(100000, 500001, 100000)

print("0. ended against v6")
for stream in STREAMS:
    a, b = (np.load(f"{find(name)}/steps.npy", mmap_mode="r") for name in (f"v7_ended_{stream}", f"v6_lived_fine_{stream}"))
    n = min(len(a), len(b))
    same = np.ones(n, bool)
    for field in a.dtype.names:
        same &= (np.asarray(a[field][:n]) == np.asarray(b[field][:n])).reshape(n, -1).all(1)
    print(f"  {stream}: {'all the same' if same.all() else f'first act that differs {np.argmin(same)}'} of {n}")

print("1. life pay, millions, to 100k 200k 300k 400k 500k | over plain | over v6 | level of the pay self's evaluations to 250k, 500k")
for stream, names in STREAMS.items():
    end = {}
    for name in names:
        rows = read(name, "episodes")
        step, pay = (np.array([r[key] for r in rows], float) for key in ("step", "pay"))
        to = [pay[step <= e].sum() / 1e6 for e in ENDS]
        end[name] = to[-1]
        events = EventAccumulator(find(name), size_guidance={"scalars": 0})
        events.Reload()
        at, value = np.array([(e.step, e.value) for e in events.Scalars("charts/episodic_return")]).T
        over = lambda other: f"{100 * (to[-1] / end[other] - 1):+6.1f}%" if other in end else "      -"
        print(f"  {stream} {name:18} " + " ".join(f"{x:5.2f}" for x in to) + f" | {over(f'v7_plain_{stream}')} | {over(f'v6_lived_fine_{stream}')} | "
              + " ".join(f"{value[(at > e - 50000) & (at <= e)].mean() / 1000:5.1f}" for e in (250000, 500000)) + f" | broken {sum(r['broke'] for r in rows):.0f}")

print("1b. from which act on the life so far has paid more than plain's, for good; how far it was behind at worst, millions")
for stream in (14, 16, 22):
    total = {}
    for name in (f"v5_apart_fine_{stream - 13}" if stream < 20 else f"v6_drawn_fine_{stream}",) + STREAMS[stream]:
        rows = read(name, "episodes")
        total[name] = np.interp(np.arange(0, 500001, 1000), [0] + [r["step"] for r in rows], np.cumsum([0] + [r["pay"] for r in rows]) / 1e6)
    for name, x in total.items():
        lead = x - total[f"v7_plain_{stream}"]
        if "plain" not in name:
            print(f"  {name:18} {f'{np.flatnonzero(lead <= 0)[-1] + 1}k' if lead[-1] > 0 else 'never'}  {lead.min():.2f}  at the end {lead[-1]:+.2f} ({100 * lead[-1] / total[f'v7_plain_{stream}'][-1]:+.0f}%)")

print("4. pay per 1000 acts from 250k on, thousands: under pay (k acts), under practice (k acts); life pay from 250k on, millions")
for stream, names in STREAMS.items():
    for name in names:
        if "plain" in name:
            continue
        rows = [x for x in read(name, "stretches") if x["step"] > 250000]
        parts = [[x for x in rows if (x["ray"] == -1) == kind] for kind in (True, False)]
        print(f"  {name:18} " + "  ".join(f"{sum(x['pay'] for x in p) / max(1, sum(x['steps'] for x in p)):5.1f} ({sum(x['steps'] for x in p) / 1000:3.0f}k)" for p in parts)
              + f"  {sum(x['pay'] for x in read(name, 'episodes') if x['step'] > 250000) / 1e6:.2f}")

print("3. pay self in step / 8 every 25k acts from 100k, 10 episodes: median pay (turns)")
for names in STREAMS.values():
    for name in names:
        line, since = "", None
        for s in range(100000, 500001, 25000):
            pay, turns, _ = live(10, 8, f"{find(name)}/pay_{s}.cleanrl_model", 50000)
            line += f"{np.median(pay) / 1000:6.1f} ({np.median(turns):3.0f})"
            since = since or (s if np.median(turns) >= 50 else None)
        print(f"  {name:18}{line} | rolling from {since}", flush=True)

print("2. | stream | life | at | mean | broken | S | step / 8 |\n|---|---|---|---|---|---|---|")
for stream, names in STREAMS.items():
    for s in (300000, 500000):
        for name in names:
            (pay, _, broke), (fine, _, _) = (live(100, divide, f"{find(name)}/pay_{s}.cleanrl_model", 70000) for divide in (1, 8))
            print(f"| {stream} | {name} | {s // 1000}k | {pay.mean():,.0f} | {broke.sum()} | {np.where(broke | (pay > CAP), 0, pay).mean():,.0f} | {fine.mean():,.0f} |", flush=True)

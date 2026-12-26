"""v8 on three bodies: plain, lived_apart and beyond, paired by stream. HalfCheetah: fine physics, beside the v6 and v7 lives of the same streams.
1. The benchmark: the pay self saved at 300k and 500k, 100 episodes at the benchmark's step, its mean act, the same start poses for all: mean pay, mean length, how many fell or broke; for
   HalfCheetah also at step / 8. And the mean of the 5-episode evaluations by 50k acts.
2. Life pay, all acts as paid, to 100k ... 500k, and against plain and lived_apart.
3. Share of life for practice (beyond), and what the rule would leave open in lived_apart; what the wants are.
4. Pay per 1000 acts by 100k acts in stretches under pay and under practice, and the length of the lived episodes.
usage: python benchmarks/whole_life_v1/three_bodies_scores.py ENV_ID [--threads N]"""

import argparse
import glob
import json
import sys

import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

sys.path.insert(0, ".")
from cleanrl.shared.body_lives import KINDS, Bodies  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("env_id")
parser.add_argument("--threads", type=int, default=12)
args = parser.parse_args()
kind, cheetah = KINDS[args.env_id], args.env_id == "HalfCheetah-v4"
STREAMS = {14: ["v7_plain_14", "v6_lived_fine_14", "v7_ended_14", "v8_beyond_fine_14"], 16: ["v7_plain_16", "v6_lived_fine_16", "v7_ended_16", "v8_beyond_fine_16"],
           21: ["v6_lived_fine_21", "v7_ended_21", "v8_beyond_fine_21"], 22: ["v7_plain_22", "v6_lived_fine_22", "v7_ended_22", "v8_beyond_fine_22"]}
if not cheetah:
    STREAMS = {s: [f"v8_{rule}_{s}" for rule in ("plain", "lived", "beyond")] for s in (14, 15, 16)}
find = lambda name: sorted(glob.glob(f"runs/{args.env_id}__td7_practice_stack_{name}__1__*"))[-1]
ENDS = range(100000, 500001, 100000)


def read(name, file):
    return [json.loads(line) for line in open(f"{find(name)}/{file}.jsonl")]


def flat(saved):
    """The weights that act, as body_lives.c reads them."""
    encoder, actor = saved["fixed_encoder"], saved["actor"]
    turn = lambda x: x.T if x.ndim == 2 else x
    parts = [turn(encoder[f"zs{i}.{p}"]) for i in (1, 2, 3) for p in ("weight", "bias")] + [turn(actor[f"l{i}.{p}"]) for i in (0, 1, 2) for p in ("weight", "bias")]
    parts += [turn(torch.cat([actor[f"l3.{p}"], actor[f"l3_logstd.{p}"]])) for p in ("weight", "bias")]
    return torch.cat([x.reshape(-1) for x in parts]).numpy().astype(np.float32)


def live(name, at, divide=1, n=100):
    saved = torch.load(f"{find(name)}/pay_{at}.cleanrl_model", map_location="cpu", weights_only=False)
    bodies = Bodies(args.env_id, [70000 + i for i in range(n)], [divide] * n, seeded_start=True)
    lives, *_ = bodies.live(range(n), policy=[flat(saved)] * n, wants=[np.asarray(saved["want"], np.float32)] * n, threads=args.threads)
    return tuple(np.array([getattr(x, key) for x in lives], float) for key in ("pay", "lived", "fell", "broke"))


print(f"{args.env_id}\n1. benchmark, 100 episodes: mean pay (mean length; fell, broke) at 300k | 500k" + (" | step / 8 at 300k, 500k" if cheetah else ""))
for stream, names in STREAMS.items():
    for name in names:
        out = []
        for at in (300000, 500000):
            pay, length, fell, broke = live(name, at)
            out.append(f"{pay.mean():8,.0f} ({length.mean():4.0f}; {fell.sum():3.0f} {broke.sum():3.0f})")
        fine = [f"{live(name, at, 8)[0].mean():8,.0f}" for at in (300000, 500000)] if cheetah else []
        print(f"  {stream} {name:18} " + " | ".join(out + fine), flush=True)
print("   evaluations on the way, mean by 50k acts")
for stream, names in STREAMS.items():
    for name in names:
        events = EventAccumulator(find(name), size_guidance={"scalars": 0})
        events.Reload()
        at, value = np.array([(e.step, e.value) for e in events.Scalars("charts/episodic_return")]).T
        print(f"  {stream} {name:18} " + " ".join(f"{value[(at > e - 50000) & (at <= e)].mean():7,.0f}" for e in range(50000, 500001, 50000)))

print("2. life pay, thousands, to 100k 200k 300k 400k 500k | over plain | over lived_apart")
for stream, names in STREAMS.items():
    end = {}
    for name in names:
        rows = read(name, "episodes")
        step, pay = (np.array([r[key] for r in rows], float) for key in ("step", "pay"))
        to = [pay[step <= e].sum() / 1e3 for e in ENDS]
        end["plain" if "plain" in name else "lived" if "lived" in name else name] = to[-1]
        over = lambda other: f"{100 * (to[-1] / end[other] - 1):+6.1f}%" if other in end else "      -"
        print(f"  {stream} {name:18} " + " ".join(f"{x:7.0f}" for x in to) + f" | {over('plain')} | {over('lived')} | lived episodes {len(rows)}, broken {sum(r['broke'] for r in rows)}")

print("3. share of life for practice by the rule, median by 50k acts from 50k (lived_apart: what it would have been) | wants, last 100k acts: directions, height and lean, joints, speeds, "
      "from episodes that fell; the mean want's largest parts")
for stream, names in STREAMS.items():
    for name in names:
        if not name.startswith("v8") or "plain" in name:
            continue
        rows = read(name, "spread")
        at = np.array([r["step"] for r in rows])
        share = 0.5 * np.array([r["beyond"]["left"] for r in rows])
        late = [r for r in rows if r["step"] > 400000]
        own = {key: np.mean([r["own"][key] for r in late]) for key in ("directions", "joints", "speeds", "short")}
        want = np.mean([r["want"] for r in late], 0)
        largest = " ".join(f"{i}:{want[i]:+.2f}" for i in np.argsort(-np.abs(want))[:4])
        print(f"  {stream} {name:18} " + " ".join(f"{np.median(share[(at > e - 50000) & (at <= e)]):.3f}" for e in range(50000, 500001, 50000))
              + f" | {own['directions']:.2f} {1 - own['joints'] - own['speeds']:.2f} {own['joints']:.2f} {own['speeds']:.2f} {own['short']:.2f} | {largest} | pay self's rate, episodes' {np.mean([r['beyond']['pay_self'] for r in late]):.3f} {np.mean([r['beyond']['size'] for r in late]):.3f}")

print("4. by 100k acts: pay per 1000 acts under pay / under practice (part of life for practice); length of the lived episodes")
for stream, names in STREAMS.items():
    for name in names:
        episodes = read(name, "episodes")
        rows = read(name, "stretches")
        out = []
        for e in ENDS:
            here = [r for r in rows if e - 100000 < r["step"] <= e]
            parts = [[r for r in here if (r["ray"] == -1) == pay] for pay in (True, False)]
            acts = [sum(r["steps"] for r in p) for p in parts]
            rates = [sum(r["pay"] for r in p) / n if n else np.nan for p, n in zip(parts, acts)]
            out.append(f"{1000 * rates[0]:6.0f}/{1000 * rates[1]:6.0f} ({acts[1] / max(1, sum(acts)):.2f}) {np.mean([r['steps'] for r in episodes if e - 100000 < r['step'] <= e]):4.0f}")
        print(f"  {stream} {name:18} " + " | ".join(out))

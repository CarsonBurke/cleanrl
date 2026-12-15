"""Compare static controllers on the same 64 native starts as the v17/v18 audit."""
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.rollout_graph import RolloutStepGraph
from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v19 import StaticPopulation


@torch.no_grad()
def main(short: Path, full: Path, baseline: Path):
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    seeds = np.random.default_rng(1).integers(2_000_000_000, 2_140_000_000, 64)
    bank, entries = [], []
    for label, folder, match in (("v1", baseline, None), ("short", short, 92), ("full", full, 6)):
        for gen in sorted({25, 50, 75, 100, 125} | ({1, 10, 20, 30, 35, 40, 45, match} if match else set())):
            obj = torch.load(folder / f"center_{gen}.pt", map_location="cuda", weights_only=False)
            if match:
                assert obj["version"] == 19
                genes = obj["selected"]
                step = obj["steps"]
            else:
                assert not obj["args"]["plastic"]
                genes = obj["center"][:108]
                step = gen * 64_000
            bank.append(genes)
            entries.append((label, folder, gen, step))
    n = len(entries) * len(seeds)
    pop = StaticPopulation(n)
    graph = RolloutStepGraph(pop.step, 1, n, (18,), "cuda")
    pop.reset(torch.stack(bank).repeat_interleave(len(seeds), dim=0))
    inputs = np.zeros((n, 18), np.float32)
    totals = np.zeros((len(entries), len(seeds)))
    cost = np.zeros_like(totals)
    snapshots = {}
    with closing(make_mujoco_vector_env("HalfCheetah-v4", n, num_threads=16,
                                       max_episode_steps=1001, copy=False)) as env:
        advance = make_rollout_step(env)
        obs, _ = env.reset(seed=seeds.tolist() * len(entries))
        np.testing.assert_array_equal(obs, np.tile(obs[:64], (len(entries), 1)))
        inputs[:, :17] = obs
        for t in range(1, 1001):
            action = graph.step(inputs)
            obs, reward, term, trunc, _ = advance(action)
            if term.any() or trunc.any() or not np.isfinite(reward).all():
                raise RuntimeError("Invalid evaluation trajectory")
            totals += reward.reshape(totals.shape)
            cost += 0.1 * np.square(action).sum(1).reshape(cost.shape)
            inputs[:, :17] = obs
            inputs[:, 17] = reward
            if t in (64, 250, 500, 1000):
                snapshots[t] = totals.copy()
    for folder in (baseline, short, full):
        ids = [j for j, entry in enumerate(entries) if entry[1] == folder]
        with SummaryWriter(str(folder)) as log:
            for j in ids:
                label, _, gen, step = entries[j]
                means = []
                for t, returns in snapshots.items():
                    mean = returns[j].mean()
                    log.add_scalar(f"native_static/return_{t}", mean, step)
                    means.append(round(mean, 2))
                print(label, gen, step, means, "SE1000", round(totals[j].std(ddof=1)/8, 2),
                      "cost", round(cost[j].mean(), 2))
        np.savez(folder / "static_comparison.npz", seeds=seeds, cost=cost[ids],
                 generations=[entries[j][2] for j in ids],
                 **{f"return_{t}": scores[ids] for t, scores in snapshots.items()})


if __name__ == "__main__":
    tyro.cli(main)

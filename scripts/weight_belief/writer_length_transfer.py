"""V31 reset timing intervention with matched native HalfCheetah starts.

Vary only the first four episode lengths. Run the fifth for 1000 controls
and measure reward in consecutive age ranges. Identical starts allow paired
tests without telling the agent which horizon it will experience.
"""
from contextlib import closing
from pathlib import Path
import sys

import numpy as np
import torch

from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.rollout_graph import RolloutStepGraph
from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v23 import SquaredPopulation


@torch.no_grad()
def evaluate(paths):
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    bank = torch.stack([torch.load(path, weights_only=True)["center"] for path in paths])
    k, lanes = len(bank), 32
    n = k * lanes
    pop = SquaredPopulation(n)
    graph = RolloutStepGraph(pop.step, 1, n, (18,), "cuda")
    starts = np.random.default_rng(1).integers(2_140_000_000, 2_147_483_647, (5, lanes))
    inputs = np.empty((n, 18), np.float32)
    lengths = (64, 63, 65, 48, 96, 128, 1000)
    rewards = np.empty((len(lengths), 1000, k, lanes))
    with closing(make_mujoco_vector_env("HalfCheetah-v4", n, num_threads=8,
                                       max_episode_steps=1001, copy=False)) as env:
        advance = make_rollout_step(env)
        for idx, length in enumerate(lengths):
            pop.reset(bank.repeat_interleave(lanes, dim=0))
            for ep, seeds in enumerate(starts):
                obs, _ = env.reset(seed=seeds.tolist()*k)
                pop.boundary()
                inputs[:, :17], inputs[:, 17] = obs, 0
                for t in range(length if ep < 4 else 1000):
                    obs, raw, term, trunc, _ = advance(graph.step(inputs))
                    if term.any() or trunc.any() or not np.isfinite(raw).all():
                        raise RuntimeError("Invalid native trial")
                    if ep == 4:
                        rewards[idx, t] = raw.reshape(k, lanes)
                    inputs[:, :17], inputs[:, 17] = obs, raw
                graph.step(inputs)
            for j, path in enumerate(paths):
                r = rewards[idx, :, j]
                change = (r - rewards[0, :, j])[:64].sum(0)
                print(path.stem, length, "fifth64", round(r[:64].sum(0).mean(), 2),
                      "paired SE vs 64", round(change.std(ddof=1)/np.sqrt(lanes), 2),
                      "next64", round(r[64:128].sum(0).mean(), 2),
                      "full", round(r.sum(0).mean(), 2))
    np.savez(paths[-1].parent / "length_transfer.npz", lengths=lengths, starts=starts,
             paths=[str(p) for p in paths], rewards=rewards)


if __name__ == "__main__":
    evaluate([Path(p) for p in sys.argv[1:]])

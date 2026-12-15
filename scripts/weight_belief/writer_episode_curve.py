"""Log full native episodes for the same monitoring centers as v23/v24.

The first episode starts from the checkpoint. The fifth carries weights
through four previous 1000-step episodes. Evaluation never enters fitness.
"""
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.rollout_graph import RolloutStepGraph
from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v23 import SquaredPopulation


@torch.no_grad()
def main(folder: Path):
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    files = sorted(folder.glob("center_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
    checkpoints = [torch.load(p, map_location="cuda", weights_only=False) for p in files]
    if not checkpoints or any(o["version"] not in (23, 24) for o in checkpoints):
        raise ValueError("Expected v23 or v24 checkpoints")
    args = checkpoints[0]["args"]
    k, lanes = len(checkpoints), 16
    n = k * lanes
    pop = SquaredPopulation(n, args["hidden"], args["width"])
    graph = RolloutStepGraph(pop.step, 1, n, (18,), "cuda")
    bank = torch.stack([o["center"] for o in checkpoints])
    pop.reset(bank.repeat_interleave(lanes, dim=0))
    starts = np.random.default_rng(args["seed"]).integers(2_000_000_000, 2_140_000_000, (5, 64))[:, :lanes]
    inputs = np.empty((n, 18), np.float32)
    returns = np.zeros((5, k, lanes))
    with closing(make_mujoco_vector_env("HalfCheetah-v4", n, num_threads=16,
                                       max_episode_steps=1001, copy=False)) as env:
        advance = make_rollout_step(env)
        for i, seeds in enumerate(starts):
            obs, _ = env.reset(seed=seeds.tolist()*k)
            pop.boundary()
            inputs[:, :17], inputs[:, 17] = obs, 0
            for _ in range(1000):
                obs, raw, term, trunc, _ = advance(graph.step(inputs))
                if term.any() or trunc.any() or not np.isfinite(raw).all():
                    raise RuntimeError("Invalid native episode")
                returns[i] += raw.reshape(k, lanes)
                inputs[:, :17], inputs[:, 17] = obs, raw
            graph.step(inputs)
    steps = [o["steps"] for o in checkpoints]
    with SummaryWriter(str(folder)) as log:
        for j, step in enumerate(steps):
            scores = returns[:, j].mean(1)
            log.add_scalar("eval/episodic_return", scores[-1], step)
            log.add_scalar("eval/episodic_length", 1000, step)
            log.add_scalar("eval/first_episode_return", scores[0], step)
            print(step, scores.round(2))
    np.savez(folder / "native_episodes.npz", starts=starts, steps=steps, returns=returns)


if __name__ == "__main__":
    tyro.cli(main)

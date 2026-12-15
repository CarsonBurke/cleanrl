"""Evaluate final inherited controllers on fresh, matched HalfCheetah starts."""
from pathlib import Path

import numpy as np
import torch
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.rollout_graph import RolloutStepGraph
from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v1 import HORIZON, Population


@torch.no_grad()
def main(plastic: Path, static: Path):
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    models = [torch.load(path, weights_only=False, map_location="cuda") for path in (plastic, static)]
    assert [m["args"]["plastic"] for m in models] == [True, False]
    groups = ["full", "frozen", "hidden", "other_reward", "erase_delta", "static"]
    lanes = 128
    n = lanes * len(groups)
    pop = Population(n)
    erase = slice(4 * lanes, 5 * lanes)

    def policy(x):
        pop.delta[erase].zero_()
        return pop.step(x)

    graph = RolloutStepGraph(policy, 1, n, (18,), "cuda")
    pop.reset(torch.stack([models[0]["center"]] * 5 + [models[1]["center"]]).repeat_interleave(lanes, 0))
    pop.enabled[lanes:2*lanes].zero_()
    pop.enabled[-lanes:].zero_()
    seeds = list(range(2_000_000_000, 2_000_000_000 + lanes))
    x = np.zeros((n, 18), dtype=np.float32)
    scores = np.zeros((len(groups), lanes))
    env = make_mujoco_vector_env("HalfCheetah-v4", n, num_threads=8)
    try:
        obs, _ = env.reset(seed=seeds * len(groups))
        np.testing.assert_array_equal(obs, np.tile(obs[:lanes], (len(groups), 1)))
        advance = make_rollout_step(env)
        for _ in range(HORIZON):
            x[:, :17] = obs
            obs, reward, term, trunc, _ = advance(graph.step(x))
            scores += reward.reshape(scores.shape)
            x[:, 17] = reward
            x[2*lanes:3*lanes, 17] = 0
            x[3*lanes:4*lanes, 17] = np.roll(reward[:lanes], 1)
        assert trunc.all() and not term.any() and np.isfinite(scores).all()
    finally:
        env.close()
    np.savez(plastic.parent / "comparison.npz", seeds=seeds, groups=groups, scores=scores,
             static=str(static), plastic=str(plastic))
    with SummaryWriter(str(plastic.parent)) as log:
        for name, row in zip(groups, scores):
            gap = scores[0] - row
            print(name, "mean", row.mean(), "gap", gap.mean(), "paired_se", gap.std(ddof=1)/np.sqrt(lanes))
            log.add_scalar("heldout/" + name, row.mean(), models[0]["args"]["total_timesteps"])


if __name__ == "__main__":
    tyro.cli(main)

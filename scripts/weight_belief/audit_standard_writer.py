"""Native MuJoCo held-out adaptation check for the standard 5,000-step task.

All branches use the same starts. Stochastic innovations are independent
between lanes and the fitness observations never feed back into selection.
"""
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.fast_sphere import FastPopulation
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.rollout_graph import RolloutStepGraph
from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v10 import episode_weights


@torch.no_grad()
def main(checkpoint: Path):
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    obj = torch.load(checkpoint, map_location="cuda", weights_only=False)
    args = obj["args"]
    assert obj["version"] == 14
    torch.manual_seed(args["seed"])
    m = 64
    names = ("live", "erase", "no_writes", "freeze_after_one")
    n = len(names)*m
    pop = FastPopulation(n, action_head=args["action_head"], midpoint=args["midpoint"])
    graph = RolloutStepGraph(pop.step, 1, n, (18,), "cuda")
    pop.reset(obj["center"].expand(n, -1))
    pop.enabled[2*m:3*m].zero_()
    x = np.zeros((n, 18), dtype=np.float32)
    starts = np.random.default_rng(args["seed"]).integers(2_000_000_000, 2_140_000_000, (5, m))
    returns = np.zeros((5, len(names), m))
    cost = np.zeros_like(returns)
    with closing(make_mujoco_vector_env("HalfCheetah-v4", n, num_threads=24, max_episode_steps=1001)) as env:
        advance = make_rollout_step(env)
        for i, seeds in enumerate(starts):
            obs, _ = env.reset(seed=seeds.tolist()*len(names))
            x[:, :17] = obs
            x[:, 17] = 0
            pop.boundary()
            if i:
                pop.w[m:2*m].copy_(pop.initial[m:2*m])
                pop.enabled[3*m:].zero_()
            for _ in range(1000):
                action = graph.step(x)
                if not np.isfinite(action).all():
                    raise FloatingPointError("Nonfinite action")
                obs, raw, term, trunc, _ = advance(action)
                assert not term.any() and not trunc.any()
                returns[i] += raw.reshape(-1, m)
                cost[i] += .1 * np.square(action).sum(1).reshape(-1, m)
                x[:, :17] = obs
                x[:, 17] = raw
            graph.step(x)
    torch.testing.assert_close(pop.w[2*m:3*m], pop.initial[2*m:3*m], rtol=0, atol=0)
    np.savez(checkpoint.with_suffix(".native.npz"), returns=returns, cost=cost, starts=starts, names=names)
    with SummaryWriter(str(checkpoint.parent)) as log:
        for i, name in enumerate(names):
            episodes = returns[:, i].mean(1)
            print(name, episodes.round(2), "weighted", round(episode_weights() @ episodes, 2),
                  "cost", cost[:, i].mean(1).round(2))
            for j, score in enumerate(episodes):
                log.add_scalar(f"native/{name}_episode_{j+1}", score, obj["steps"])
        delta = (returns[1:, 0] - returns[1:, 1]).mean(0)
        print("matched live minus erase episodes 2-5", delta.mean(), "se", delta.std(ddof=1)/np.sqrt(m))


if __name__ == "__main__":
    tyro.cli(main)

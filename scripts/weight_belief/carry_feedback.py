"""Intervene on the direct previous-action input to v27's writer only.

The acting policy and simulator always receive the original feedback.
Preserve all previous weights at the intervention. No reward or action is
replaced, and no future information enters training.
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

# First affected write index (0-based), exclusive end, multiplicative gain.
CONDITIONS = {
    "live": (0,1000,1.), "off": (0,1000,0.), "off_early": (0,64,0.),
    "off_after64": (64,1000,0.), "off_after96": (96,1000,0.),
    "off_after256": (256,1000,0.), "off_64_to96": (64,96,0.),
    "half_after64": (64,1000,.5), "three_quarters_after64": (64,1000,.75),
    "negative_after64": (64,1000,-1.),
}


@torch.no_grad()
def main(folder: Path):
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    checkpoints = [torch.load(folder/f"center_{g}.pt", map_location="cuda", weights_only=False)
                   for g in (135, 2000)]
    args = checkpoints[0]["args"]
    m, k, lanes = len(CONDITIONS), len(checkpoints), 64
    n = m*k*lanes
    bank = torch.stack([obj["center"] for obj in checkpoints]).repeat_interleave(lanes, dim=0)
    pop = SquaredPopulation(n, args["hidden"], args["width"])
    graph = RolloutStepGraph(pop.step, 1, n, (18,), "cuda")
    pop.reset(bank.repeat(m, 1))
    path = pop.encoder[:, 17:23].view(m,k,lanes,6,-1)
    original = path.clone()
    inputs = np.zeros((n,18), dtype=np.float32)
    seeds = np.random.default_rng(1).integers(2_140_000_000, 2_147_483_647, (2,5,64))[0,0]
    rewards = np.zeros((1000,m,k,lanes))
    velocities = np.zeros_like(rewards)
    with closing(make_mujoco_vector_env("HalfCheetah-v4", n, num_threads=16,
                                       max_episode_steps=1001, copy=False)) as env:
        advance = make_rollout_step(env)
        obs,_ = env.reset(seed=seeds.tolist()*(m*k))
        inputs[:,:17] = obs
        for t in range(1000):
            for i,(start,end,gain) in enumerate(CONDITIONS.values()):
                if t == start:
                    path[i].mul_(gain)
                if t == end:
                    path[i].copy_(original[i])
            obs,raw,term,trunc,_ = advance(graph.step(inputs))
            if term.any() or trunc.any() or not np.isfinite(raw).all():
                raise RuntimeError("Invalid native episode")
            inputs[:,:17], inputs[:,17] = obs,raw
            rewards[t] = raw.reshape(m,k,lanes)
            velocities[t] = obs[:,8].reshape(m,k,lanes)
    with SummaryWriter(str(folder)) as log:
        for j,obj in enumerate(checkpoints):
            print("generation",obj["generation"])
            totals = rewards[:,:,j].sum(0)
            for i,(name,(start,_,_)) in enumerate(CONDITIONS.items()):
                np.testing.assert_array_equal(rewards[:start+1,i,j], rewards[:start+1,0,j])
                se = (totals[i]-totals[0]).std(ddof=1)/np.sqrt(lanes)
                stalled = (abs(velocities[500:,i,j].mean(0))<.2).sum()
                print(name,"return",round(totals[i].mean(),1),"paired SE",round(se,1),"stalled",stalled)
                log.add_scalar(f"writer_previous_action/{name}",totals[i].mean(),obj["steps"])
    np.savez(folder/"writer_action_feedback.npz",names=list(CONDITIONS),seeds=seeds,
             rewards=rewards, velocities=velocities)


if __name__ == "__main__":
    tyro.cli(main)

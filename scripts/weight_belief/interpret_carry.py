"""Paired native interventions on v27 checkpoints.

Every intervention starts from the same physical state as live. Independent
donors supply open-loop motor commands, weights or reward at the same time.
The 1000-step evaluation starts from the checkpoint. Resetting weights every
64 steps leaves the physical state and sensory feedback uninterrupted.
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
from cleanrl.weight_belief.evolved_writer_hc_v23 import SquaredPopulation, episode_weights

N = 64
MODES = ("live", "donor", "actions", "weights", "erase", "freeze", "no_writer_reward",
         "donor_reward", "no_writer_obs", "no_writer_action", "no_writer_weights", "donor_boundary")


@torch.no_grad()
def main(folder: Path, generations: tuple[int, ...] = (135, 500, 2000)):
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    objs = [torch.load(folder/f"center_{g}.pt", map_location="cuda", weights_only=False) for g in generations]
    args = objs[0]["args"]
    k, m = len(objs), len(MODES)
    n = N*k*m
    bank = torch.stack([o["center"] for o in objs]).repeat_interleave(N, dim=0)
    pop = SquaredPopulation(n, args["hidden"], args["width"])
    graph = RolloutStepGraph(pop.step, 1, n, (18,), "cuda")
    inputs = np.empty((n,18), np.float32)
    feedback = inputs.reshape(m,k,N,18)
    controls = np.empty((m,k,N,6), np.float32)
    weights = pop.w.view(m,k,N,-1)
    enc = pop.encoder.view(m,k,N,*pop.encoder.shape[1:])
    # New independent starts outside the original evaluation bank.
    rng = np.random.default_rng(1)
    starts = rng.integers(2_140_000_000, 2_147_483_647, (2,5,N))
    output = dict(generations=generations, modes=MODES, starts=starts)
    with closing(make_mujoco_vector_env("HalfCheetah-v4", n, num_threads=16,
                                       max_episode_steps=1001, copy=False)) as env:
        advance = make_rollout_step(env)
        for horizon, episodes in ((64,5),(1000,1)):
            pop.reset(bank.repeat(m,1))
            enc[MODES.index("no_writer_reward"), :, :, 23] = 0
            enc[MODES.index("no_writer_obs"), :, :, :17] = 0
            enc[MODES.index("no_writer_action"), :, :, 17:23] = 0
            enc[MODES.index("no_writer_weights"), :, :, 25:] = 0
            pop.enabled.view(m,k,N)[MODES.index("freeze")] = 0
            traces = np.zeros((episodes,horizon,m,k,N), np.float32)
            stats = np.zeros((episodes,horizon,k,N,3), np.float32)
            actions = np.zeros((episodes,horizon,k,N,6), np.float32)
            for ep in range(episodes):
                seeds = np.broadcast_to(starts[0,ep],(m,k,N)).copy()
                seeds[1] = starts[1,ep]
                obs, _ = env.reset(seed=seeds.flatten().tolist())
                pop.boundary()
                inputs[:, :17], inputs[:, 17] = obs, 0
                np.testing.assert_array_equal(feedback[2:], np.broadcast_to(feedback[0],feedback[2:].shape))
                weights[MODES.index("donor_boundary")].copy_(weights[1])
                for t in range(horizon):
                    if t % 64 == 0:
                        weights[4].copy_(pop.initial.view(m,k,N,-1)[4])
                    weights[3].copy_(weights[1])
                    feedback[7,:,:,17] = feedback[1,:,:,17]
                    controls[:] = graph.step(inputs).reshape(controls.shape)
                    controls[2] = controls[1]
                    actions[ep,t] = controls[0]
                    obs, raw, term, trunc, _ = advance(controls.reshape(n,6))
                    if term.any() or trunc.any() or not np.isfinite(raw).all():
                        raise RuntimeError("Invalid native episode")
                    traces[ep,t] = raw.reshape(m,k,N)
                    inputs[:, :17], inputs[:, 17] = obs, raw
                    stats[ep,t,:,:,0] = np.cos(feedback[0,:,:,1]) < 0
                    stats[ep,t,:,:,1] = .1 * np.square(controls[0]).sum(-1)
                    stats[ep,t,:,:,2] = feedback[0,:,:,8]
                graph.step(inputs)
            np.testing.assert_array_equal(traces[0,:64,0], traces[0,:64,4])
            np.testing.assert_array_equal(traces[0,:,0], traces[0,:,11])
            output[f"rewards_{horizon}"] = traces
            output[f"live_inverted_cost_vx_{horizon}"] = stats
            output[f"actions_{horizon}"] = actions
    with SummaryWriter(str(folder)) as log:
        for j,g in enumerate(generations):
            print("generation",g)
            short = np.einsum("e,eml->ml", episode_weights(), output["rewards_64"][:,:,:,j].sum(1,dtype=float))
            full = output["rewards_1000"][0,:,:,j].sum(0,dtype=float)
            for i,name in enumerate(MODES):
                print(name, "short/full",short[i].mean().round(2),full[i].mean().round(2),
                      "paired SE",round((short[0]-short[i]).std(ddof=1)/8,2),round((full[0]-full[i]).std(ddof=1)/8,2))
                for key,data in (("short64",short),("native1000",full)):
                    log.add_scalar(f"intervention_{key}/{name}",data[i].mean(),objs[j]["steps"])
            a = output["actions_1000"][0,:64,j]
            a = a - a.mean(0)
            corr = [np.corrcoef(a[lag:].ravel(),a[:-lag].ravel())[0,1] for lag in range(3,33)]
            print("best early action lag 3-32", np.argmax(corr)+3,round(max(corr),3))
            for t,u in ((0,64),(64,128),(128,250),(250,500),(500,1000)):
                stats = output["live_inverted_cost_vx_1000"][0,t:u,j].mean((0,1))
                r = output["rewards_1000"][0,t:u,0,j].mean()
                print(t,u,"reward/step",r.round(3),"inverted,cost,vx",stats.round(3))
    np.savez(folder / "carry_interventions.npz",**output)


if __name__ == "__main__":
    tyro.cli(main)

"""Is the actor step's predicted gain real on fresh states of the SAME old policy, or fitted to its training batch?

usage: fresh_gain.py CHECKPOINT...
Mean Q gain of the actor's step (same critic, 32 Beta draws per state per policy), over:
  batch    the 8192 states the step was computed on
  indexed  new states from the old policy acting as in training (a random index per trajectory), started from the batch
  mean     new states from the old mean policy
No new policy ever acts here, so a gap between batch and indexed is overfitting to the batch, not state shift.
"""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch
from mujoco import rollout
from torch.distributions import Beta

from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import make_training_env
from cleanrl.ppo_continuous_action_qsd_fast_ens_speed_v1 import (
    FastEnsAgent,
    eval_heads_from_terms,
    precompute_ensemble_state_terms,
    sample_centered_gaussian_z,
)
from cleanrl.shared.runtime import configure_runtime

SCALES, STARTS, BURN, HORIZON, EVERY = (0.125, 0.5, 1.0), 1024, 100, 300, 25
parser = argparse.ArgumentParser()
parser.add_argument("checkpoints", type=Path, nargs="+")
opt = parser.parse_args()
configure_runtime(cudnn_deterministic=False, matmul_precision="high", allow_tf32=True)
threads = len(os.sched_getaffinity(0))
envs = None
for path in opt.checkpoints:
    ckpt = torch.load(path, map_location="cuda", weights_only=False)
    args = SimpleNamespace(**ckpt["args"])
    if envs is None:
        envs = make_training_env(args, "fresh_gain")
        model = envs._bases[0].model
        data = [mujoco.MjData(model) for _ in range(threads)]
    torch.manual_seed(1)
    agent = FastEnsAgent(envs, args).cuda()
    agent.load_state_dict(ckpt["agent"])
    generator = torch.Generator("cuda").manual_seed(1)
    parameters = list(agent.actor.parameters())
    new, ref = [p.detach().clone() for p in parameters], [w.float() for w in ckpt["actor_before_step"]]
    raw_all, owner_all = ckpt["raw_observations"].float(), ckpt["env_ids"].flatten().long()

    def normalize(raw, owner):
        return ((raw - ckpt["obs_means"][owner]) / ckpt["obs_scales"][owner]).clamp(-10.0, 10.0)

    @torch.no_grad()
    def law(weights, obs, z=None):
        for p, w in zip(parameters, weights):
            p.copy_(w)
        return agent.policy(obs, None, z)

    @torch.no_grad()
    def gains(obs):
        """[scale, state] Q gain over the old policy, independent Beta draws."""
        _, *terms = precompute_ensemble_state_terms(agent.fixed_encoder, agent.critic, obs, dtype=torch.float32)

        def value(weights):
            actions = 2 * Beta(*law(weights, obs)).sample((32,)).clamp(1e-6, 1 - 1e-6) - 1
            return eval_heads_from_terms(agent.fixed_encoder, agent.critic, actions, *terms, state_dim=17, zs_dim=args.zs_dim, dtype=torch.float32).mean((0, 2))

        base = value(ref)
        return torch.stack([value([a + s * (b - a) for a, b in zip(ref, new)]) - base for s in SCALES])

    def split(obs):
        return torch.cat([gains(o) for o in obs.split(4096)], 1)

    result = {"batch": split(normalize(raw_all, owner_all))}
    pick = torch.randperm(len(raw_all), device="cuda")[:STARTS]
    owner = owner_all[pick]
    for kind in ("indexed", "mean"):
        z = sample_centered_gaussian_z((STARTS,), args.ensemble_heads, device="cuda", generator=generator) if kind == "indexed" else None
        state = np.concatenate((np.zeros((STARTS, 1)), raw_all[pick].double().cpu().numpy()), 1)
        shards, fresh = np.array_split(np.arange(STARTS), threads), []

        def simulate(i):
            rows = shards[i]
            out, _ = rollout.rollout(model, data[i], state[rows], np.repeat(action[rows, None], 5, 1),
                                     initial_time=np.zeros((len(rows), 1)), initial_warmstart=np.zeros((len(rows), model.nv)))
            state[rows] = out[:, -1]

        with ThreadPoolExecutor(threads) as pool:
            for t in range(HORIZON):
                obs = normalize(torch.as_tensor(state[:, 1:], device="cuda", dtype=torch.float32), owner)
                if t >= BURN and t % EVERY == 0:
                    fresh.append(obs)
                action = (2 * Beta(*law(ref, obs, z)).sample().clamp(1e-6, 1 - 1e-6) - 1).double().cpu().numpy()
                list(pool.map(simulate, range(threads)))
        result[kind] = split(torch.cat(fresh))
    print(path.stem.split("_")[-1], *(f"{k} " + " ".join(f"{x:.4f}+-{e:.4f}" for x, e in zip(v.mean(1).tolist(), (v.std(1) / v.shape[1] ** 0.5).tolist())) for k, v in result.items()), sep=" | ", flush=True)
envs.close()

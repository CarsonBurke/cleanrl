"""How fast does the actor step's predicted gain fade as its training states move along under the old policy?

usage: gain_decay.py CHECKPOINT...   Prints mean / 1%-trimmed mean Q gain of the full step after LAGS environment steps.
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

SCALES, LAGS = (1.0,), (0, 1, 2, 4, 8, 16, 32, 64)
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

    # every batch state steps along under the old policy as it acted in training: rare states move with their neighbours
    z = sample_centered_gaussian_z((len(raw_all),), args.ensemble_heads, device="cuda", generator=generator)
    state = np.concatenate((np.zeros((len(raw_all), 1)), raw_all.double().cpu().numpy()), 1)
    shards, cells = np.array_split(np.arange(len(state)), threads), []

    def simulate(i):
        rows = shards[i]
        out, _ = rollout.rollout(model, data[i], state[rows], np.repeat(action[rows, None], 5, 1),
                                 initial_time=np.zeros((len(rows), 1)), initial_warmstart=np.zeros((len(rows), model.nv)))
        state[rows] = out[:, -1]

    with ThreadPoolExecutor(threads) as pool:
        for t in range(LAGS[-1] + 1):
            obs = normalize(torch.as_tensor(state[:, 1:], device="cuda", dtype=torch.float32), owner_all)
            if t in LAGS:
                g = split(obs)[-1].sort().values
                cells.append(f"{g.mean():.4f}/{g[82:-82].mean():.4f}")
            action = (2 * Beta(*law(ref, obs, z)).sample().clamp(1e-6, 1 - 1e-6) - 1).double().cpu().numpy()
            list(pool.map(simulate, range(threads)))
    print(path.stem.split("_")[-1], *cells, sep=" | ", flush=True)
envs.close()

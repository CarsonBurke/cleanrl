"""Equal per-step noise, different coherence: what does a rollout reach? See PREDICTIONS.md.

Weights are frozen, every rollout is an ordinary full episode, and each perturbation is scored twice
(rollouts A and B, different resets) so that selection on A can be checked on B without bias.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cleanrl import ppo_continuous_action_lifetime_q_v1 as m
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime

p = argparse.ArgumentParser()
p.add_argument("--arm", choices=("iid", "constant", "feature"), required=True)
p.add_argument("--checkpoint", choices=("middle", "final"), required=True)
p.add_argument("--exp-name", default="lifetime_q_v1_g99_nowrite")
p.add_argument("--scales", type=float, nargs="+", default=[0.02, 0.05, 0.1, 0.2])
p.add_argument("--envs", type=int, default=128)
o = p.parse_args()
configure_runtime()
path = sorted(Path("runs").glob(f"*__{o.exp_name}__*/{o.checkpoint}.pt"))[-1]
ckpt = torch.load(path, map_location="cpu", weights_only=False)
args = m.Args(**ckpt["args"])
n = o.envs
envs = make_mujoco_vector_env(args.env_id, n, num_threads=2)
obs_dim, act_dim = envs.single_observation_space.shape[0], envs.single_action_space.shape[0]
low, high = envs.single_action_space.low, envs.single_action_space.high
input_dim = obs_dim + act_dim + 2
agent = m.Agent(input_dim, act_dim, args.width, args.layers, args.heads, args.head_dim).cuda()
agent.load_state_dict(ckpt["agent"])
agent.requires_grad_(False)
features = {}
agent.actor.register_forward_pre_hook(lambda _, inputs: features.update(h=inputs[0]))
tile = [t.cuda().repeat(n // args.num_envs, *[1] * (t.dim() - 1)) for t in ckpt["state"]]
mean, scale = ckpt["obs_mean"], np.sqrt(ckpt["obs_variance"] + ckpt["obs_epsilon"])
mean, scale = (np.tile(v, (n // args.num_envs, 1)) for v in (mean, scale))  # one normalizer per training stream
normalize = lambda obs: np.clip((obs - mean) / scale, -10, 10).astype(np.float32)  # noqa: E731


@torch.no_grad()
def rollout(size, z, seed):
    obs, _ = envs.reset(seed=seed)
    noise = torch.Generator("cuda").manual_seed(seed)
    state = [t.clone() for t in tile]
    x = m.encode_input(np.zeros((n, input_dim), np.float32), normalize(obs), np.full((n, act_dim), 0.5), np.zeros(n), np.ones(n))
    total, angle, used = np.zeros(n), np.zeros((1000, n)), 0.0
    for t in range(1000):
        logits, _, state = m.peek(agent, torch.as_tensor(x, device="cuda"), state)
        a, b = (1 + F.softplus(logits)).chunk(2, -1)
        if o.arm == "iid":
            e = torch.randn(n, act_dim, device="cuda", generator=noise)
        elif o.arm == "constant":
            e = z[..., 0]
        else:
            e = torch.einsum("nad,nd->na", z, F.normalize(features["h"], dim=-1))
        used += e.square().mean().item() / 1000
        native = (a / (a + b) + size * e).clamp(1e-6, 1 - 1e-6).cpu().numpy()
        obs, reward, terminated, truncated, _ = envs.step(low + (high - low) * native)
        total += reward
        angle[t] = obs[:, 1]
        done = np.logical_or(terminated, truncated)
        m.encode_input(x, normalize(obs), native, reward, done)
    assert done.all()
    return total, angle, used


draw = torch.Generator("cuda").manual_seed(1)
zero = torch.zeros(n, act_dim, args.width, device="cuda")
base = np.concatenate([rollout(0.0, zero, s)[0] for s in (101, 202)])
result = {"arm": o.arm, "checkpoint": o.checkpoint, "base": base.tolist(), "cells": {}}
print(f"{o.arm} {o.checkpoint}: unperturbed {base.mean():.0f} sd {base.std(ddof=1):.0f}")
print("  size  rms  meanA   sdA   maxA  corrAB  top10%:A     B   gain over base [95%]  flipped")
top = max(1, n // 10)
for size in o.scales:
    z = torch.randn(n, act_dim, args.width, device="cuda", generator=draw)
    (A, angle, used), (B, _, _) = rollout(size, z, 101), rollout(size, z, 202)
    best = np.argsort(-A)[:top]
    gain = B[best].mean() - base.mean()
    half = 1.96 * np.sqrt(B[best].var(ddof=1) / top + base.var(ddof=1) / len(base))
    flipped = float((np.abs(angle[500:]).mean(0) > 1.5).mean())
    print(f"{size:6.2f} {used**.5:4.2f} {A.mean():6.0f} {A.std(ddof=1):5.0f} {A.max():6.0f} {np.corrcoef(A, B)[0, 1]:7.2f}"
          f" {A[best].mean():9.0f} {B[best].mean():6.0f} {gain:8.0f} [{gain - half:.0f}, {gain + half:.0f}] {flipped:8.2f}", flush=True)
    result["cells"][str(size)] = {"A": A.tolist(), "B": B.tolist(), "angle_mean": angle[500:].mean(0).tolist()}
Path(__file__).with_name(f"reach_{o.checkpoint}_{o.arm}.json").write_text(json.dumps(result))

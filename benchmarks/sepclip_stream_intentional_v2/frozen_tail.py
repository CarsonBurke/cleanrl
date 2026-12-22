"""Where do Intentional's low-return episodes come from? Freezes checkpoints, with paired noise, at amplitudes 1, .5 and 0.

Training has about 8% of episodes below 7000 at 11-14M. Same tail frozen at amplitude 1: not update churn. Gone at amplitude 0:
exploration noise. Gone at amplitude 1: updates made during the episode. Physics and the inverse CDF run on the host; the actor is on CUDA.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import betaincinv

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cleanrl.stream_intentional import ppo_continuous_action_sepclip_stream_intentional_v2 as trial
from cleanrl.shared import landscape as ls
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime

# (noise amplitude around the center, multiplier k in alpha = 1 + k softplus(y)). The first three shrink the sample linearly;
# the others are the Beta a trainer could actually sample and score, on-policy.
CELLS = ((1.0, 1.0), (0.5, 1.0), (0.0, 1.0), (1.0, 2.0), (1.0, 4.0), (1.0, 8.0))
LOW_RETURN = 7000.0


class BetaHead(nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.actor = actor

    def forward(self, observations):
        return F.softplus(self.actor.tape(observations)["y"]) + 1.0


def adapter_for(path, device):
    state = torch.load(path, map_location="cpu", weights_only=False)
    envs = make_mujoco_vector_env("HalfCheetah-v4", 1, num_threads=1)
    agent = trial.Agent(envs).to(device)
    envs.close()
    agent.actor.load_state_dict(state["actor"], strict=True)
    low, span = agent.action_low, agent.action_high - agent.action_low

    amplitudes, multipliers = torch.tensor(CELLS, dtype=torch.float32, device=device).unbind(-1)

    def act(outputs, noise, cell):
        scale, k = amplitudes[cell.long()], multipliers[cell.long()]
        alpha, beta = torch.broadcast_tensors(*outputs.chunk(2, dim=-1))
        alpha, beta = 1.0 + k * (alpha - 1.0), 1.0 + k * (beta - 1.0)
        x = torch.as_tensor(betaincinv(alpha.double().cpu().numpy(), beta.double().cpu().numpy(),
                                       noise.expand_as(alpha).double().cpu().numpy()), dtype=torch.float32, device=device)
        center = alpha / (alpha + beta)
        return low + span * (center + scale * (x - center)).clamp(0.0, 1.0)

    means, variances = state["obs_norm"]["means"][0], state["obs_norm"]["variances"][0]
    adapter = ls.Adapter(module=BetaHead(agent.actor), obs_mean=torch.as_tensor(means, dtype=torch.float32, device=device),
                         obs_inv_std=torch.as_tensor(1.0 / np.sqrt(variances + 1e-8), dtype=torch.float32, device=device),
                         obs_clip=10.0, action_dim=agent.action_dim, act=act, base_noise="uniform")
    return adapter, int(state["global_step"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--episodes", type=int, default=256)
    parser.add_argument("--out", required=True)
    options = parser.parse_args()
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    device = torch.device("cuda")

    def make_env(count):
        return make_mujoco_vector_env("HalfCheetah-v4", count, num_threads=2)

    record = []
    for path in options.checkpoints:
        adapter, step = adapter_for(path, device)
        base = ls.base_parameters(adapter.module)
        points = {name: value[None].repeat(len(CELLS), *([1] * value.dim())) for name, value in base.items()}
        rollouts = ls.episode_returns(make_env, adapter, points, options.episodes, list(range(len(CELLS))), seed=10_000,
                                      max_envs=len(CELLS) * options.episodes)
        for (scale, k), returns in zip(CELLS, rollouts.returns, strict=True):
            row = dict(step=step, scale=scale, k=k, mean=float(returns.mean()), median=float(np.median(returns)),
                       se=float(returns.std(ddof=1) / np.sqrt(len(returns))), p10=float(np.percentile(returns, 10)),
                       minimum=float(returns.min()), maximum=float(returns.max()), low_frac=float((returns < LOW_RETURN).mean()),
                       returns=returns.tolist())
            record.append(row)
            print({key: round(value, 3) for key, value in row.items() if key != "returns"}, flush=True)
        for cell in range(1, len(CELLS)):
            paired = rollouts.returns[cell] - rollouts.returns[0]
            print(f"step {step} {CELLS[cell]} minus trained: {paired.mean():.1f} +- {1.96 * paired.std(ddof=1) / np.sqrt(len(paired)):.1f}", flush=True)
    Path(options.out).write_text(json.dumps(record))


if __name__ == "__main__":
    main()

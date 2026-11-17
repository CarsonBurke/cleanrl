"""Pick tPC inference settings the paper's way: gradient cosine to BP on one untrained batch.

Potter & Rhodes tune iterations and momentum to maximise this cosine (sections 3.4, 5.3); here the
free scale is also the output nudge. One 16x1024 HalfCheetah rollout of the untrained stochastic policy,
with observations normalized and returns from plain GAE: a diagnostic batch, not a training run.
"""
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cleanrl import ppo_continuous_action_sepclip_rglru_tpc_v1 as trial
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.vector_norm import VectorObsNorm, VectorRewardNorm


def main():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    np.random.seed(1)
    args = trial.validate_args(trial.Args(history="rtrl", norm_adv=False, clip_vloss=False, clip_coef_upper=0.2,
                                          compile=False))
    T, N = args.num_steps, args.num_envs
    device = torch.device("cuda")
    envs = make_mujoco_vector_env(args.env_id, N, backend="native", num_threads=2)
    agent = trial.Agent(envs, args).to(device)
    agent.normalize_matrices()
    trainable = tuple(p for p in agent.parameters() if p.requires_grad)
    obs_norm, rew_norm = VectorObsNorm(N, envs.single_observation_space.shape), VectorRewardNorm(N, args.gamma)
    raw, _ = envs.reset(seed=1)
    next_obs = obs_norm.normalize(raw)
    stored, natives, rewards, dones = [], [], [], []
    with torch.no_grad():
        for _ in range(T):
            obs = torch.as_tensor(np.array(next_obs), device=device, dtype=torch.float32)
            # The closed gate means the untrained actor ignores the cell, so no state is needed here.
            alpha, beta = (F.softplus(agent.actor._output(agent.actor.hidden(obs))) + 1.0).chunk(2, dim=-1)
            native = torch.distributions.Beta(alpha, beta).sample().clamp(1e-6, 1 - 1e-6)
            action = (agent.action_low + agent.action_scale * native).cpu().numpy()
            raw, reward, terms, truncs, infos = envs.step(action)
            reward = rew_norm.normalize(reward, terms)
            next_obs, _ = obs_norm.normalize_step(raw, terms, truncs, infos)
            stored.append(obs)
            natives.append(native)
            rewards.append(torch.as_tensor(np.array(reward), device=device, dtype=torch.float32))
            dones.append(torch.as_tensor(np.logical_or(terms, truncs), device=device, dtype=torch.float32))
        obs_t = torch.stack(stored)
        b_obs, b_native = obs_t.flatten(0, 1), torch.stack(natives).flatten(0, 1)
        ended = torch.stack(dones)
        live = trial.link_flags(torch.zeros(N, device=device), ended, True)
        start = torch.zeros(N, args.cell_units, device=device)
        for trunk in (agent.actor, agent.critic):
            trunk.cell.track(b_obs.unflatten(0, (T, N)), live, start)
            # A closed gate carries no output credit, so measure with the branch open.
            trunk.cell.gate.fill_(0.2)
        alpha, beta, values = agent.get_policy_and_value(b_obs)
        logprobs = agent.action_logprob(alpha, beta, b_native)
        values_t = values.flatten().view(T, N)
        advantages, last = torch.zeros(T, N, device=device), torch.zeros(N, device=device)
        for t in reversed(range(T)):
            following = values_t[t + 1] if t + 1 < T else values_t[t]
            delta = rewards[t] + args.gamma * following * (1.0 - dones[t]) - values_t[t]
            last = delta + args.gamma * args.gae_lambda * (1.0 - dones[t]) * last
            advantages[t] = last
        returns = advantages + values_t
    batch = (b_obs, b_native, logprobs, advantages.flatten(), returns.flatten(), values.flatten())
    reference = torch.autograd.grad(trial.ppo_loss(agent, *batch, args)[0], trainable, allow_unused=True)
    reference = dict(zip(trainable, reference))

    def compare(pc, parameters):
        pc_flat = torch.cat([pc[p].flatten() for p in parameters])
        bp_flat = torch.cat([reference[p].flatten() for p in parameters])
        return (F.cosine_similarity(pc_flat, bp_flat, dim=0, eps=1e-30).item(),
                (pc_flat.norm() / bp_flat.norm()).item())

    rows = []
    for iterations in (1, 2, 3):
        for momentum in (0.0, 0.9):
            for nudge in (1e-3, 1e-2, 1e-1, 1.0):
                local = replace(args, pc_iterations=iterations, pc_momentum=momentum, pc_nudge=nudge)
                grads = torch.autograd.grad(trial.pc_loss(agent, *batch, local)[0], trainable, allow_unused=True)
                pc = dict(zip(trainable, grads))
                row = {"iterations": iterations, "momentum": momentum, "nudge": nudge}
                for label in ("actor", "critic"):
                    trunk = getattr(agent, label)
                    for block, parameters in trial.audit_blocks(trunk).items():
                        row[f"{label}_{block}"] = compare(pc, parameters)
                rows.append(row)
                print(json.dumps(row), flush=True)
    Path("benchmarks/tpc_rtrl_v1/operating_point.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()

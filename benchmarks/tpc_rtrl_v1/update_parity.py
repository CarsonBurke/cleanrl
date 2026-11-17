"""Every-step BP and fixed-prediction PC parity on one fixed real rollout, as the trainer applies updates.

Two agents start from identical parameters and Adam state, one per credit rule, each replaying its own
captured graph and applying per-group clipping, fused Adam and matrix normalization. Each step records:
- same-parameter derivative parity: PC's replayed gradient against an eager reverse pass at PC's parameters;
- replay parity: each rule's replayed gradient against the same rule run eagerly;
- trajectory parity: clip norms, clipped gradients, Adam state and parameters between the two agents.
float64 tests the algebra, float32 adds the rounding the trainer sees. A diagnostic, not a training run.
"""
import argparse
import copy
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, optim

from cleanrl import ppo_continuous_action_sepclip_rglru_tpc_v1 as trial
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.vector_norm import VectorObsNorm, VectorRewardNorm


def collect_rollout(agent, envs, args, device):
    """One 16x1024 rollout of the untrained stochastic policy, as in select_operating_point."""
    T, N = args.num_steps, args.num_envs
    obs_norm, rew_norm = VectorObsNorm(N, envs.single_observation_space.shape), VectorRewardNorm(N, args.gamma)
    raw, _ = envs.reset(seed=1)
    next_obs = obs_norm.normalize(raw)
    stored, natives, rewards, dones = [], [], [], []
    with torch.no_grad():
        for _ in range(T):
            obs = torch.as_tensor(np.array(next_obs), device=device, dtype=torch.float32)
            alpha, beta = (F.softplus(agent.actor._output(agent.actor.hidden(obs))) + 1.0).chunk(2, dim=-1)
            native = torch.distributions.Beta(alpha, beta).sample().clamp(1e-6, 1 - 1e-6)
            raw, reward, terms, truncs, infos = envs.step((agent.action_low + agent.action_scale * native).cpu().numpy())
            reward = rew_norm.normalize(reward, terms)
            next_obs, _ = obs_norm.normalize_step(raw, terms, truncs, infos)
            stored.append(obs)
            natives.append(native)
            rewards.append(torch.as_tensor(np.array(reward), device=device, dtype=torch.float32))
            dones.append(torch.as_tensor(np.logical_or(terms, truncs), device=device, dtype=torch.float32))
    return torch.stack(stored), torch.stack(natives), torch.stack(rewards), torch.stack(dones)


def prepare(template, rollout, args, dtype, device):
    """A copy of the agent at `dtype`, with open gates, traces and PPO targets computed at that precision."""
    agent = copy.deepcopy(template).to(dtype=dtype)
    observations, natives, rewards, dones = (tensor.to(dtype=dtype) for tensor in rollout)
    T, N = args.num_steps, args.num_envs
    b_obs, b_native = observations.flatten(0, 1), natives.flatten(0, 1)
    with torch.no_grad():
        live = trial.link_flags(torch.zeros(N, device=device, dtype=dtype), dones, True)
        start = torch.zeros(N, args.cell_units, device=device, dtype=dtype)
        for trunk in (agent.actor, agent.critic):
            trunk.cell.track(observations, live, start)
            trunk.cell.gate.fill_(0.2)
        alpha, beta, values = agent.get_policy_and_value(b_obs)
        logprobs = agent.action_logprob(alpha, beta, b_native)
        values_t = values.flatten().view(T, N)
        advantages, last = torch.zeros(T, N, device=device, dtype=dtype), torch.zeros(N, device=device, dtype=dtype)
        for t in reversed(range(T)):
            following = values_t[t + 1] if t + 1 < T else values_t[t]
            delta = rewards[t] + args.gamma * following * (1.0 - dones[t]) - values_t[t]
            last = delta + args.gamma * args.gae_lambda * (1.0 - dones[t]) * last
            advantages[t] = last
    return agent, (b_obs, b_native, logprobs, advantages.flatten(), (advantages + values_t).flatten(), values.flatten())


class Arm:
    """One agent updated exactly as the trainer's captured loop updates it."""

    def __init__(self, agent, batch, loss, args):
        self.agent, self.batch, self.loss, self.args = agent, batch, loss, args
        self.trainable = tuple(p for p in agent.parameters() if p.requires_grad)
        agent.normalize_matrices()
        self.optimizer = optim.Adam(self.trainable, lr=args.learning_rate, eps=1e-5, fused=True)
        self.groups = (agent.actor.trunk_parameters(), agent.critic.trunk_parameters(),
                       agent.actor.recurrent_parameters(), agent.critic.recurrent_parameters(),
                       (agent.actor.cell.gate,), (agent.critic.cell.gate,))
        for parameter in self.trainable:
            parameter.grad = torch.zeros_like(parameter)
        for _ in range(3):
            self.gradients()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.gradients()

    def gradients(self):
        self.optimizer.zero_grad(set_to_none=False)
        self.loss(self.agent, *self.batch, self.args)[0].backward()

    def eager(self, loss):
        grads = torch.autograd.grad(loss(self.agent, *self.batch, self.args)[0], self.trainable, allow_unused=True)
        return [torch.zeros_like(p) if g is None else g for p, g in zip(self.trainable, grads)]

    def step(self):
        raw = [p.grad.clone() for p in self.trainable]
        norms = torch.stack([nn.utils.clip_grad_norm_(group, self.args.max_grad_norm, foreach=True) for group in self.groups])
        clipped = [p.grad.clone() for p in self.trainable]
        self.optimizer.step()
        self.agent.normalize_matrices()
        return raw, norms, clipped

    def adam(self, key):
        return [self.optimizer.state[p][key] for p in self.trainable]


@torch.no_grad()
def relative(a, b):
    a, b = torch.cat([x.flatten() for x in a]), torch.cat([x.flatten() for x in b])
    return (torch.linalg.vector_norm(a - b) / torch.linalg.vector_norm(b).clamp_min(1e-300)).item()


def blocks(arm_bp, values_bp, arm_pc, values_pc):
    """Worst relative difference by parameter, since a global norm hides small parameters."""
    worst, name = 0.0, ""
    bp_names = {id(p): n for n, p in arm_bp.agent.named_parameters()}
    for p, a, b in zip(arm_bp.trainable, values_bp, values_pc):
        if torch.linalg.vector_norm(a) == 0 and torch.linalg.vector_norm(b) == 0:
            continue
        gap = (torch.linalg.vector_norm(a - b) / torch.linalg.vector_norm(a).clamp_min(1e-300)).item()
        if gap > worst:
            worst, name = gap, bp_names[id(p)]
    return worst, name


def run(template, rollout, args, pc_args, dtype, steps, device):
    agent, batch = prepare(template, rollout, args, dtype, device)
    bp = Arm(agent, batch, trial.ppo_loss, args)
    pc = Arm(copy.deepcopy(agent), batch, trial.pc_loss, pc_args)
    start = [p.detach().clone() for p in bp.trainable]
    rows = []
    for step in range(steps):
        bp.graph.replay()
        pc.graph.replay()
        replay_bp, replay_pc = [p.grad.clone() for p in bp.trainable], [p.grad.clone() for p in pc.trainable]
        eager_bp = bp.eager(trial.ppo_loss)
        eager_pc = pc.eager(trial.pc_loss)
        reverse_at_pc = pc.eager(trial.ppo_loss)
        same_params, same_name = blocks(pc, reverse_at_pc, pc, replay_pc)
        raw_bp, norms_bp, clipped_bp = bp.step()
        raw_pc, norms_pc, clipped_pc = pc.step()
        row = {
            "step": step,
            "same_params_grad": relative(replay_pc, reverse_at_pc),
            "same_params_grad_worst": same_params, "same_params_worst_name": same_name,
            "same_params_cos": F.cosine_similarity(torch.cat([g.flatten() for g in replay_pc]),
                                                   torch.cat([g.flatten() for g in reverse_at_pc]), dim=0).item(),
            "replay_vs_eager_bp": relative(replay_bp, eager_bp),
            "replay_vs_eager_pc": relative(replay_pc, eager_pc),
            "traj_raw_grad": relative(raw_pc, raw_bp),
            "traj_clip_norms": (torch.abs(norms_pc - norms_bp) / norms_bp.clamp_min(1e-300)).max().item(),
            "clipped_groups_bp": int((norms_bp > args.max_grad_norm).sum()),
            "clipped_groups_pc": int((norms_pc > args.max_grad_norm).sum()),
            "traj_clipped_grad": relative(clipped_pc, clipped_bp),
            "traj_adam_m1": relative(pc.adam("exp_avg"), bp.adam("exp_avg")),
            "traj_adam_m2": relative(pc.adam("exp_avg_sq"), bp.adam("exp_avg_sq")),
            "traj_params": relative(pc.trainable, bp.trainable),
            "travel": relative(bp.trainable, start),
        }
        rows.append(row)
        if step % 40 == 0 or step == steps - 1:
            print(json.dumps({"dtype": str(dtype), **row}), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=320)
    parser.add_argument("--output", default="benchmarks/tpc_rtrl_v1/update_parity.json")
    options = parser.parse_args()
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    np.random.seed(1)
    args = trial.validate_args(trial.Args(history="rtrl", norm_adv=False, clip_vloss=False, clip_coef_upper=0.2,
                                          compile=False, learning_rate=0.0024, credit="bp"))
    pc_args = trial.validate_args(replace(args, credit="pc", pc_fixed_prediction=True, pc_iterations=2,
                                          pc_nudge=1.0, pc_momentum=0.0))
    device = torch.device("cuda")
    envs = make_mujoco_vector_env(args.env_id, args.num_envs, backend="native", num_threads=2)
    template = trial.Agent(envs, args).to(device)
    template.normalize_matrices()
    rollout = collect_rollout(template, envs, args, device)
    envs.close()
    results = {"pc_args": {"iterations": pc_args.pc_iterations, "nudge": pc_args.pc_nudge, "momentum": pc_args.pc_momentum}}
    for dtype in (torch.float64, torch.float32):
        results[str(dtype)] = run(template, rollout, args, pc_args, dtype, options.steps, device)
    Path(options.output).write_text(json.dumps(results))


if __name__ == "__main__":
    main()

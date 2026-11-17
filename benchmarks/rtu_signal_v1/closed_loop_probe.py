"""Do the clones of extraction_probe.py act? Open-loop R^2 cannot rank memory delivery by what it earns, so this runs DAgger with a fixed recurrence.

Same expert labels, same trunk and same untrained recurrence across arms, no PPO. Prediction if the RL signal is what fails: z_cat and late reach differences' return
here, though PPO gets ~100 of its ~2250 gain. If they stay near masked, small action errors from memory delivery do cost return, and extraction is still the limit.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from extraction_probe import ACTIONS, INPUT, POSITIONS, UNITS, expert_trial, normalize_rows, ridge_r2, rtu_trial
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime

ROUNDS, STEPS_PER_ROUND, ROLLOUT, EVAL_STEPS, NUM_ENVS, HELD_OUT_ENVS, LR = 4, 2000, 2048, 4000, 16, 4, 0.0024
ARMS = ("masked", "full_obs", "differences", "z_cat", "late")


class Memory:
    """An untrained recurrence, one instance shared by every arm."""

    def __init__(self, device):
        self.project = nn.init.orthogonal_(torch.empty(POSITIONS, INPUT, device=device))
        inject = torch.randn(2 * UNITS, INPUT, device=device)
        row = (inject[:UNITS].square().sum(1, keepdim=True) + inject[UNITS:].square().sum(1, keepdim=True)).sqrt()
        self.inject = inject / torch.cat((row, row))
        nu_log = torch.log(-0.5 * torch.empty(UNITS, device=device).uniform_(1e-4, 0.998).log())
        omega_log = torch.log(2.0 * np.pi * torch.empty(UNITS, device=device).uniform_(1e-4, 1.0))
        self.a, self.b, self.gamma, *_ = rtu_trial.polar(nu_log, omega_log)

    def reset(self, num_envs):
        self.re = torch.zeros(num_envs, UNITS, device=self.a.device)
        self.im = torch.zeros_like(self.re)

    def __call__(self, positions, live):
        joined = (positions @ self.project) @ self.inject.T
        self.re, self.im = (live * (self.a * self.re - self.b * self.im) + self.gamma * joined[:, :UNITS],
                            live * (self.a * self.im + self.b * self.re) + self.gamma * joined[:, UNITS:])
        return torch.cat((self.re, self.im), dim=-1)


class Delivery:
    """Online features for one arm; `late` is z when it bypasses the input."""

    def __init__(self, arm, memory, difference_scale):
        self.arm, self.memory, self.scale = arm, memory, difference_scale

    def reset(self, num_envs):
        self.memory.reset(num_envs)
        self.previous = None

    def __call__(self, observation, ended):
        live = 1.0 - ended[:, None]
        positions = observation[:, :POSITIONS]
        blank = torch.zeros_like(observation[:, POSITIONS:])
        z = self.memory(positions, live)
        delta = torch.zeros_like(positions) if self.previous is None else live * (positions - self.previous)
        self.previous = positions
        masked = torch.cat((positions, blank), dim=-1)
        if self.arm == "full_obs":
            return observation, None
        if self.arm == "differences":
            return torch.cat((positions, delta / self.scale, blank[:, POSITIONS:]), dim=-1), None
        if self.arm == "z_cat":
            return torch.cat((masked, z), dim=-1), None
        return masked, z if self.arm == "late" else None


class Expert:
    def __init__(self, path, device):
        state = torch.load(path, map_location="cpu", weights_only=False)
        envs = make_mujoco_vector_env("HalfCheetah-v4", 1, num_threads=1)
        self.agent = expert_trial.Agent(envs).to(device)
        envs.close()
        self.agent.actor.load_state_dict(state["actor"], strict=True)
        self.mean = torch.as_tensor(state["obs_norm"]["means"][0], dtype=torch.float32, device=device)
        self.inv_std = torch.as_tensor(1.0 / np.sqrt(state["obs_norm"]["variances"][0] + 1e-8), dtype=torch.float32, device=device)

    def normalize(self, raw):
        return ((torch.as_tensor(raw, dtype=torch.float32, device=self.mean.device) - self.mean) * self.inv_std).clamp(-10.0, 10.0)

    def beta(self, observation):
        return torch.broadcast_tensors(*(F.softplus(self.agent.actor.tape(observation)["y"]) + 1.0).chunk(2, dim=-1))


@torch.no_grad()
def rollout(make_env, expert, delivery, behavior, num_envs, steps, seed):
    envs = make_env(num_envs)
    raw, _ = envs.reset(seed=seed)
    delivery.reset(num_envs)
    device = expert.mean.device
    ended = torch.ones(num_envs, device=device)
    low, span = expert.agent.action_low, expert.agent.action_high - expert.agent.action_low
    features, lates, centers, velocities, returns = [], [], [], [], []
    running = np.zeros(num_envs)
    for _ in range(steps):
        observation = expert.normalize(raw)
        feature, late = delivery(observation, ended)
        alpha, beta = expert.beta(observation)
        features.append(feature)
        lates.append(late)
        centers.append(alpha / (alpha + beta))
        velocities.append(observation[:, POSITIONS:])
        raw, reward, terms, truncs, _ = envs.step((low + span * behavior(feature, late, alpha, beta)).cpu().numpy())
        done = np.logical_or(terms, truncs)
        running += reward
        returns.extend(running[done].tolist())
        running[done] = 0.0
        ended = torch.as_tensor(done, dtype=torch.float32, device=device)
    envs.close()
    return (torch.stack(features), None if lates[0] is None else torch.stack(lates), torch.stack(centers), torch.stack(velocities), returns)


def run_arm(arm, make_env, expert, memory, scale, device):
    torch.manual_seed(1)
    generator = torch.Generator(device=device).manual_seed(1)

    def noisy_expert(_feature, _late, alpha, beta):
        left, right = torch._standard_gamma(alpha, generator=generator), torch._standard_gamma(beta, generator=generator)
        return left / (left + right)

    delivery = Delivery(arm, memory, scale)
    feature, late, center, velocity, _ = rollout(make_env, expert, delivery, noisy_expert, NUM_ENVS, ROLLOUT, 1)
    train = NUM_ENVS - HELD_OUT_ENVS
    held_feature, held_late, held_center = feature[:, train:].flatten(0, 1), None if late is None else late[:, train:].flatten(0, 1), center[:, train:].flatten(0, 1)
    flat_probe = feature.flatten(0, 1) if late is None else torch.cat((feature.flatten(0, 1), late.flatten(0, 1)), dim=-1)
    slots = torch.arange(ROLLOUT * NUM_ENVS, device=device).view(ROLLOUT, NUM_ENVS)
    fit, score = slots[:, :train].flatten(), slots[:, train:].flatten()
    velocity_r2 = ridge_r2(flat_probe, velocity.flatten(0, 1), fit, score)
    target_mean, target_std = center[:, :train].mean((0, 1)), center[:, :train].std((0, 1))

    trunk = rtu_trial.ResidualMLP(feature.shape[-1], ACTIONS, output_std=0.01).to(device)
    if late is not None:
        trunk.rtu = rtu_trial.RecurrentTraceUnit(64, UNITS, INPUT, 1, 1, history="off", epoch_state="linearized").to(device)
    normalize_rows(trunk)
    parameters = [p for p in trunk.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(parameters, lr=LR, eps=1e-5, fused=True)

    def predict(x, z):
        return trunk(x) if z is None else trunk._output(trunk.hidden(x), trunk.rtu.read(*z.chunk(2, dim=-1)))

    def learner(x, z, _alpha, _beta):
        return (target_mean + target_std * predict(x, z)).clamp(0.0, 1.0)

    data_x, data_z, data_y = [feature[:, :train].flatten(0, 1)], [] if late is None else [late[:, :train].flatten(0, 1)], [center[:, :train].flatten(0, 1)]
    curve, updates = [], 0
    for round_index in range(ROUNDS):
        x, z, y = torch.cat(data_x), torch.cat(data_z) if data_z else None, (torch.cat(data_y) - target_mean) / target_std
        for _ in range(STEPS_PER_ROUND):
            optimizer.param_groups[0]["lr"] = (1.0 - updates / (ROUNDS * STEPS_PER_ROUND)) * LR
            loss = F.mse_loss(predict(x, z), y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(parameters, 0.5, foreach=True)
            optimizer.step()
            normalize_rows(trunk)
            updates += 1
        with torch.no_grad():
            held = (held_center - target_mean) / target_std
            r2 = (1.0 - (predict(held_feature, held_late) - held).square().sum(0) / (held - held.mean(0)).square().sum(0)).mean()
        *_, returns = rollout(make_env, expert, delivery, learner, NUM_ENVS, EVAL_STEPS, 10_000)
        curve.append(dict(round=round_index, heldout_bc_r2=float(r2), return_mean=float(np.mean(returns)),
                          return_se=float(np.std(returns, ddof=1) / np.sqrt(len(returns))), episodes=len(returns), transitions=len(x)))
        print(arm, curve[-1], flush=True)
        if round_index + 1 < ROUNDS:
            visited, visited_late, labels, *_ = rollout(make_env, expert, delivery, learner, NUM_ENVS, ROLLOUT, 100 + round_index)
            data_x.append(visited.flatten(0, 1))
            data_y.append(labels.flatten(0, 1))
            if visited_late is not None:
                data_z.append(visited_late.flatten(0, 1))
    return dict(velocity_forward_r2=float(velocity_r2[0]), velocity_rest_median_r2=float(velocity_r2[1:].median()), rounds=curve)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    options = parser.parse_args()
    configure_runtime()
    device = torch.device("cuda")
    torch.manual_seed(1)

    def make_env(count):
        return make_mujoco_vector_env("HalfCheetah-v4", count, num_threads=2)

    expert = Expert(options.checkpoint, device)
    memory = Memory(device)

    @torch.no_grad()
    def center_action(_feature, _late, alpha, beta):
        return alpha / (alpha + beta)

    measure = Delivery("masked", memory, None)
    observed, _, _, _, expert_returns = rollout(make_env, expert, measure, center_action, NUM_ENVS, EVAL_STEPS, 10_000)
    positions = observed[..., :POSITIONS]
    # HalfCheetah only truncates, every 1000 steps in all envs, so these are the only differences that cross a reset.
    change = positions[1:] - positions[:-1]
    change = change[torch.arange(1, EVAL_STEPS, device=device) % 1000 != 0]
    scale = change.square().mean((0, 1)).sqrt() + 1e-8
    record = dict(expert_center_return=float(np.mean(expert_returns)), arms={})
    print("expert", record["expert_center_return"], flush=True)
    out = Path(options.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for arm in ARMS:
        record["arms"][arm] = run_arm(arm, make_env, expert, memory, scale, device)
        out.write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()

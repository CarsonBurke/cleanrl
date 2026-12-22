"""Masked HalfCheetah: z already decodes joint velocity at R^2 .93 at init, yet memory earns ~100 while position differences earn ~2250. Why?

Removes RL noise and RTRL: an untrained recurrence and the real SepClip trunk regress an unmasked expert's actions by behavior cloning.
Identical supervised signal, identical trunk, differing only in how memory is delivered. Ridge R^2 says the information is present; BC R^2 says
the trunk can extract it. Trunk rows are unit-norm and Adam is scale-blind per weight, so a small velocity component buried in a position-dominated z should
train slowly. Prediction if conditioning is the limit: z_cat and late sit near masked, residual near differences. If z_cat matches differences,
extraction is not the limit and the failure is in the RL signal.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cleanrl import ppo_continuous_action_sepclip_rtu_rtrl_v4 as rtu_trial
from cleanrl.stream_intentional import ppo_continuous_action_sepclip_stream_intentional_v2 as expert_trial
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime

POSITIONS, OBSERVATION, ACTIONS, UNITS, INPUT = 8, 17, 6, 32, 16
HELD_OUT_ENVS = 4
CHECKPOINT_STEPS = (250, 1000, 4000, 8000)


@torch.no_grad()
def collect(path, num_envs, steps, device):
    """Normalized observations, cuts and the expert's Beta centers along its own stochastic behavior."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    envs = make_mujoco_vector_env("HalfCheetah-v4", num_envs, num_threads=2)
    agent = expert_trial.Agent(envs).to(device)
    agent.actor.load_state_dict(state["actor"], strict=True)
    mean = torch.as_tensor(state["obs_norm"]["means"][0], dtype=torch.float32, device=device)
    inv_std = torch.as_tensor(1.0 / np.sqrt(state["obs_norm"]["variances"][0] + 1e-8), dtype=torch.float32, device=device)
    low, span = agent.action_low, agent.action_high - agent.action_low
    raw, _ = envs.reset(seed=1)
    generator = torch.Generator(device=device).manual_seed(1)
    observations, centers, cuts = [], [], []
    ended = torch.ones(num_envs, device=device)
    for _ in range(steps):
        observation = ((torch.as_tensor(raw, dtype=torch.float32, device=device) - mean) * inv_std).clamp(-10.0, 10.0)
        alpha, beta = torch.broadcast_tensors(*(F.softplus(agent.actor.tape(observation)["y"]) + 1.0).chunk(2, dim=-1))
        observations.append(observation)
        centers.append(alpha / (alpha + beta))
        cuts.append(ended)
        gamma_a, gamma_b = torch._standard_gamma(alpha, generator=generator), torch._standard_gamma(beta, generator=generator)
        action = low + span * gamma_a / (gamma_a + gamma_b)
        raw, _, terms, truncs, _ = envs.step(action.cpu().numpy())
        ended = torch.as_tensor(np.logical_or(terms, truncs), dtype=torch.float32, device=device)
    envs.close()
    return torch.stack(observations), torch.stack(centers), torch.stack(cuts), int(state["global_step"])


@torch.no_grad()
def reservoir(observations, cuts, device):
    """v3's linear recurrence at its own initialization: z_t = lambda z_{t-1} + gamma W P o_t, never trained."""
    project = torch.empty(POSITIONS, INPUT, device=device)
    nn.init.orthogonal_(project)
    inject = torch.randn(2 * UNITS, INPUT, device=device)
    row = (inject[:UNITS].square().sum(1, keepdim=True) + inject[UNITS:].square().sum(1, keepdim=True)).sqrt()
    inject /= torch.cat((row, row))
    nu_log = torch.log(-0.5 * torch.empty(UNITS, device=device).uniform_(1e-4, 0.998).log())
    omega_log = torch.log(2.0 * np.pi * torch.empty(UNITS, device=device).uniform_(1e-4, 1.0))
    a, b, gamma, *_ = rtu_trial.polar(nu_log, omega_log)
    inputs = (observations[..., :POSITIONS] @ project) @ inject.T
    re, im = torch.zeros_like(inputs[0, :, :UNITS]), torch.zeros_like(inputs[0, :, :UNITS])
    states = []
    for t, joined in enumerate(inputs):
        live = 1.0 - cuts[t, :, None]
        re, im = (live * (a * re - b * im) + gamma * joined[:, :UNITS],
                  live * (a * im + b * re) + gamma * joined[:, UNITS:])
        states.append(torch.cat((re, im), dim=-1))
    return torch.stack(states), gamma.median().item()


def position_differences(observations, cuts):
    positions = observations[..., :POSITIONS]
    delta = (1.0 - cuts[..., None]) * (positions - torch.cat((positions[:1], positions[:-1])))
    return delta / (delta.square().mean((0, 1), keepdim=True).sqrt() + 1e-8)


@torch.no_grad()
def residual_channels(z, positions, train, k=POSITIONS):
    """Top-k whitened components of z after regressing out the current observation: what memory knows that the input does not."""
    flat_z, flat_o = z.flatten(0, 1).double(), positions.flatten(0, 1).double()
    design = torch.cat((flat_o, torch.ones_like(flat_o[:, :1])), dim=-1)
    fit = train.flatten()
    coefficients = torch.linalg.lstsq(design[fit], flat_z[fit]).solution
    residual = flat_z - design @ coefficients
    covariance = residual[fit].T @ residual[fit] / fit.sum()
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    top_values, top_vectors = eigenvalues[-k:], eigenvectors[:, -k:]
    channels = residual @ top_vectors / top_values.sqrt()
    whitened = channels[fit].T @ channels[fit] / fit.sum()
    if (whitened - torch.eye(k, device=z.device, dtype=whitened.dtype)).abs().max() > 1e-6:
        raise AssertionError("residual channels are not white on the fit split")
    explained = float(top_values.sum() / eigenvalues.clamp_min(0.0).sum())
    return channels.float().view(*z.shape[:2], k), explained


@torch.no_grad()
def normalize_rows(trunk):
    for module in (trunk.first[0], trunk.second[0], *((trunk.rtu.readout[0],) if trunk.rtu is not None else ())):
        for weight, dim in ((module.gate.weight, 1), (module.up.weight, 1), (module.down.weight, 0)):
            weight.div_(torch.linalg.vector_norm(weight, dim=dim, keepdim=True))
    weight = trunk.head[0].weight
    weight.div_(torch.linalg.vector_norm(weight, dim=1, keepdim=True))


def ridge_r2(features, targets, fit, score, ridge=1e-3):
    features, targets = features.double(), targets.double()
    mean, std = features[fit].mean(0), features[fit].std(0).clamp_min(1e-8)
    design = torch.cat(((features - mean) / std, torch.ones_like(features[:, :1])), dim=-1)
    gram = design[fit].T @ design[fit] + ridge * fit.numel() * torch.eye(design.shape[1], device=design.device, dtype=design.dtype)
    weights = torch.linalg.solve(gram, design[fit].T @ targets[fit])
    error = (design[score] @ weights - targets[score]).square().sum(0)
    return 1.0 - error / (targets[score] - targets[score].mean(0)).square().sum(0)


def clone(features, targets, fit, score, device, *, late_z=None, steps=CHECKPOINT_STEPS[-1], lr=0.0024):
    """Regress the expert's centers with the real trunk, optimizer rule and row normalization of the control."""
    torch.manual_seed(1)
    trunk = rtu_trial.ResidualMLP(features.shape[-1], ACTIONS, output_std=0.01).to(device)
    if late_z is not None:
        trunk.rtu = rtu_trial.RecurrentTraceUnit(64, UNITS, INPUT, 1, 1, history="off", epoch_state="linearized").to(device)
    normalize_rows(trunk)
    parameters = [p for p in trunk.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(parameters, lr=lr, eps=1e-5)

    def predict(index):
        if late_z is None:
            return trunk(features[index])
        hidden = trunk.hidden(features[index])
        return trunk._output(hidden, trunk.rtu.read(*late_z[index].chunk(2, dim=-1)))

    target_mean, target_std = targets[fit].mean(0), targets[fit].std(0)
    standard = (targets - target_mean) / target_std
    curve = {}
    for step in range(1, steps + 1):
        optimizer.param_groups[0]["lr"] = (1.0 - (step - 1.0) / steps) * lr
        loss = F.mse_loss(predict(fit), standard[fit])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(parameters, 0.5, foreach=True)
        optimizer.step()
        normalize_rows(trunk)
        if step in CHECKPOINT_STEPS:
            with torch.no_grad():
                error = (predict(score) - standard[score]).square().sum(0)
                total = (standard[score] - standard[score].mean(0)).square().sum(0)
            curve[step] = float((1.0 - error / total).mean())
    return curve


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--steps", type=int, default=2048)
    parser.add_argument("--out", required=True)
    options = parser.parse_args()
    configure_runtime()
    device = torch.device("cuda")
    torch.manual_seed(1)

    observations, centers, cuts, expert_step = collect(options.checkpoint, options.num_envs, options.steps, device)
    positions = observations[..., :POSITIONS]
    velocities = observations[..., POSITIONS:]
    z, gamma_median = reservoir(observations, cuts, device)
    is_train = torch.zeros(observations.shape[:2], dtype=torch.bool, device=device)
    is_train[:, :-HELD_OUT_ENVS] = True
    channels, explained = residual_channels(z, positions, is_train)
    differences = position_differences(observations, cuts)
    blank = torch.zeros_like(velocities)

    def slots(values):
        """The reference's own input layout: memory occupies the velocity slots, so the network is the same width."""
        return torch.cat((positions, values, blank[..., values.shape[-1]:]), dim=-1)

    standard_z = (z - z[is_train].mean(0)) / z[is_train].std(0).clamp_min(1e-8)
    arms = {
        "masked": dict(features=slots(blank[..., :0])),
        "full_obs": dict(features=observations),
        "differences": dict(features=slots(differences)),
        "residual": dict(features=slots(channels)),
        "z_cat": dict(features=torch.cat((slots(blank[..., :0]), z), dim=-1)),
        "z_std_cat": dict(features=torch.cat((slots(blank[..., :0]), standard_z), dim=-1)),
        "late": dict(features=slots(blank[..., :0]), late_z=z),
    }
    fit, score = is_train.flatten().nonzero().flatten(), (~is_train).flatten().nonzero().flatten()
    flat_velocity, flat_centers = velocities.flatten(0, 1), centers.flatten(0, 1)
    summary = dict(expert_step=expert_step, residual_variance_kept=explained, gamma_median=gamma_median)
    records = {}
    for name, arm in arms.items():
        flat = arm["features"].flatten(0, 1)
        late = arm.get("late_z")
        flat_late = None if late is None else late.flatten(0, 1)
        probe_input = flat if flat_late is None else torch.cat((flat, flat_late), dim=-1)
        velocity_r2 = ridge_r2(probe_input, flat_velocity, fit, score)
        action_r2 = ridge_r2(probe_input, flat_centers, fit, score)
        records[name] = dict(velocity_forward_r2=float(velocity_r2[0]), velocity_rest_median_r2=float(velocity_r2[1:].median()),
                             action_ridge_r2=float(action_r2.mean()),
                             bc_r2=clone(flat, flat_centers, fit, score, device, late_z=flat_late))
        print(name, json.dumps(records[name]), flush=True)
    Path(options.out).parent.mkdir(parents=True, exist_ok=True)
    Path(options.out).write_text(json.dumps(dict(summary=summary, arms=records), indent=1))


if __name__ == "__main__":
    main()

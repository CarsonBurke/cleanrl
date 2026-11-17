"""Shoot a compact phase controller in MuJoCo from matched running states.

Seed a Fourier control primitive from observed motion and bounded commands.
Then search the primitive's coefficients against real closed-loop dynamics.
Only the final full-reset evaluation optionally uses PPO for takeoff/recovery.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from analysis.weight_programming_sol61.compiled import ConcentrationReference
from analysis.weight_programming_sol61.events import log_evaluation
from analysis.weight_programming_sol61.graph import CapturedActor
from analysis.weight_space import core

BRANCH_STEPS = 128
POPULATION = 16
BRANCHES = 6


def features(obs):
    phase = torch.stack((obs[:, 2], obs[:, 11], obs[:, 5], obs[:, 14]), -1).reshape(-1, 2, 2)
    x, y = F.normalize(phase, dim=-1).unbind(-1)
    harmonics = torch.stack((x, y, x.square() - y.square(), 2 * x * y), -1).flatten(1)
    torso = torch.stack((obs[:, 0], obs[:, 1], obs[:, 8], obs[:, 9], obs[:, 10]), -1)
    return torch.cat((torch.ones_like(obs[:, :1]), harmonics, torso.clamp(-3, 3)), -1)


class Orbit(torch.nn.Module):
    def __init__(self, coefficients, actor=None, speed_mean=None, speed_scale=None):
        super().__init__()
        self.actor = actor
        self.register_buffer("coefficients", coefficients)
        self.register_buffer("speed_mean", speed_mean)
        self.register_buffer("speed_scale", speed_scale)

    def forward(self, obs):
        x = features(obs)
        if self.coefficients.ndim == 2:
            primitive = (x @ self.coefficients).tanh()
        else:
            primitive = torch.bmm(x.unsqueeze(1), self.coefficients).squeeze(1).tanh()
        if self.actor is None:
            return primitive
        alpha, beta = (F.softplus(self.actor(obs)) + 1).chunk(2, -1)
        source = 2 * core.beta_mode(alpha, beta) - 1
        speed = obs[:, 8:9] * self.speed_scale + self.speed_mean
        gate = ((speed - 5) / 3).clamp(0, 1)
        gate = gate.square() * (3 - 2 * gate)
        return source + gate * (primitive - source)


@torch.no_grad()
def shoot(ckpt, states, rows, center, rng):
    n = POPULATION * BRANCHES
    envs = core.make_mujoco_vector_env("HalfCheetah-v4", n, backend="native", num_threads=2)
    norm = core.FrozenObsNorm(ckpt, n, rows=np.tile(rows, POPULATION))
    device = core.DEVICE
    incumbent = center
    spread = np.full_like(center, 0.25)
    spread[0] *= 0.5
    spread[-5:] *= 0.5
    history = []
    try:
        envs.reset(seed=610480)
        initial_states = np.tile(states, (POPULATION, 1))
        raw = core.restore_states(envs, initial_states)
        obs = torch.as_tensor(norm(raw), device=device)
        weights = torch.zeros((n, *center.shape), device=device)
        actor = Orbit(weights)
        graph = CapturedActor(actor, obs)
        for iteration in range(6):
            directions = rng.standard_normal((7, *center.shape)) * spread
            candidates = np.concatenate((incumbent[None], center[None],
                                         center + directions, center - directions))
            weights.copy_(torch.as_tensor(np.repeat(candidates, BRANCHES, axis=0), device=device))
            raw = core.restore_states(envs, initial_states)
            ret = np.zeros(n)
            for _ in range(BRANCH_STEPS):
                obs = torch.as_tensor(norm(raw), device=device)
                action = graph(obs).cpu().numpy()
                raw, reward, terms, truncs, _ = envs.step(action)
                if terms.any() or truncs.any():
                    raise RuntimeError("Unexpected shooting boundary")
                ret += reward
            scores = ret.reshape(POPULATION, BRANCHES) / BRANCH_STEPS
            # A controller must maintain motion across phase and reset rows.
            quality = 0.75 * scores.mean(1) + 0.25 * scores.min(1)
            elite = np.argsort(quality)[-4:]
            incumbent = candidates[elite[-1]]
            center = 0.5 * center + 0.5 * candidates[elite].mean(0)
            spread *= 0.85
            history.append({"iteration": iteration, "scores": scores.tolist(),
                            "elite": elite.tolist(), "incumbent": incumbent.tolist()})
            print(f"shoot {iteration} best={scores[elite[-1]].mean():.3f} "
                  f"worst_branch={scores[elite[-1]].min():.3f}", flush=True)
    finally:
        envs.close()
    return incumbent, history


@torch.no_grad()
def full_eval(ckpt, source, coefficients, episodes, seed, variant):
    envs = core.make_mujoco_vector_env("HalfCheetah-v4", episodes, backend="native", num_threads=2)
    norm = core.FrozenObsNorm(ckpt, episodes)
    device = core.DEVICE
    try:
        raw, _ = envs.reset(seed=seed)
        obs = torch.as_tensor(norm(raw), device=device)
        weights = torch.as_tensor(coefficients, dtype=obs.dtype, device=device)
        speed_mean = torch.as_tensor(norm.mean[:, 8:9], dtype=obs.dtype, device=device)
        speed_scale = torch.as_tensor(norm.scale[:, 8:9], dtype=obs.dtype, device=device)
        if variant == "source_c8":
            class Reference(torch.nn.Module):
                def forward(self, x):
                    a, b = (F.softplus(source(x)) + 1).chunk(2, -1)
                    return 2 * core.beta_mode(a, b) - 1
            actor = Reference()
        elif variant == "primitive_reset":
            actor = Orbit(weights)
        else:
            actor = Orbit(weights, source, speed_mean, speed_scale)
        graph = CapturedActor(actor, obs)
        ret, ctrl, over_eight = (np.zeros(episodes) for _ in range(3))
        for _ in range(1000):
            over_eight += raw[:, 8] >= 8
            obs = torch.as_tensor(norm(raw), device=device)
            action = graph(obs).cpu().numpy()
            raw, reward, terms, truncs, _ = envs.step(action)
            ret += reward
            ctrl -= core.CTRL_COST * np.square(action).sum(-1)
            if terms.any():
                raise RuntimeError("Unexpected termination")
        if not truncs.all():
            raise RuntimeError("Unexpected episode horizon")
    finally:
        envs.close()
    return {"return": ret, "ctrl": ctrl, "run": ret - ctrl, "fraction_at_8_mps": over_eight / 1000}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=610512)
    parser.add_argument("--episodes", type=int, default=24)
    args = parser.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    source = core.build_agent(ckpt.model)
    reference = ConcentrationReference(source.actor, 8).eval()
    trace = core.REPO / "benchmarks/weight_programming_sol61/baseline_1_mode.npz"
    with np.load(trace) as data:
        obs = torch.as_tensor(data["obs"][:, 100:900:3].reshape(-1, 17), device=core.DEVICE)
        action = torch.as_tensor(data["action"][:, 100:900:3].reshape(-1, 6), device=core.DEVICE)
    with torch.no_grad():
        x = features(obs)
        seed_weights = torch.linalg.solve(x.T @ x + torch.eye(x.shape[1], device=x.device) * (0.01 * len(x)),
                                         x.T @ (0.97 * action).atanh()).cpu().numpy()
    states = []

    def capture(t, envs):
        if t == 200:
            states.extend(core.capture_states(envs, np.arange(BRANCHES)))

    baseline = core.rollout(source, ckpt, episodes=BRANCHES, seed=610448, mode="mode", on_step=capture)
    from types import SimpleNamespace
    reference_agent = SimpleNamespace(actor=reference, action_low=source.action_low, action_scale=source.action_scale)
    reference_branch = core.branch_rollout(reference_agent, ckpt, states, np.arange(BRANCHES),
                                           steps=BRANCH_STEPS, mode="mode", seed=610480)
    start = time.perf_counter()
    weights, history = shoot(ckpt, np.asarray(states), np.arange(BRANCHES), seed_weights,
                             np.random.default_rng(61))
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "episodes": args.episodes, "trace_sha256": core.sha256(trace),
              "code_sha256": core.sha256(__file__), "calibration_seed": 610448,
              "calibration_source_mode_returns": baseline["return"].tolist(),
              "source_branch_return_per_step": (reference_branch["return"] / BRANCH_STEPS).tolist(),
              "shoot_steps": BRANCH_STEPS, "shoot_wall_seconds": time.perf_counter() - start,
              "seed_weights": seed_weights.tolist(), "shoot_weights": weights.tolist(),
              "shoot_history": history, "arms": {}}
    core.write_json(args.output, report)
    for variant, parameters in (("source_c8", weights), ("primitive_seed_hybrid", seed_weights),
                                ("primitive_shot_hybrid", weights), ("primitive_reset", weights)):
        start = time.perf_counter()
        result = full_eval(ckpt, reference, parameters, args.episodes, args.seed, variant)
        ret = result["return"]
        entry = {key: core.summarize(value) for key, value in result.items()}
        entry.update(seconds=time.perf_counter() - start, returns=ret.tolist(),
                     fails=int((ret < 5000).sum()))
        if variant != "source_c8":
            entry["paired_vs_source_c8"] = core.paired(ret, report["arms"]["source_c8"]["modes"]["mode"]["returns"])
        size = 13263 if variant == "source_c8" else parameters.size
        if variant.endswith("hybrid"):
            size += 13263
        report["arms"][variant] = {"manifest": {"actor_scalars": int(size)}, "modes": {"mode": entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, variant, "mode", entry)
        print(variant, entry["return"], entry.get("paired_vs_source_c8"), flush=True)


if __name__ == "__main__":
    main()

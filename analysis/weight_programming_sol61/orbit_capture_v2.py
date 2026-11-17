"""Test whether fast periodic controllers can acquire from ordinary resets.

Rebuild every saved continuation orbit, compare its basin, and let the frozen
actor handle takeoff and recovery. A CUDA phase tracker switches only near an
orbit and keeps the selected clock until tracking error crosses the exit radius.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from analysis.weight_programming_sol61.compiled import ConcentrationReference
from analysis.weight_programming_sol61.events import log_evaluation
from analysis.weight_programming_sol61.graph import CapturedActor
from analysis.weight_programming_sol61.periodic_lqr_v1 import (
    DIM, MOTORS, STATE_COLUMNS, TICKS, linearize, periodic_gains, shoot,
)
from analysis.weight_space import core


def rebuild(saved):
    scale = np.asarray(saved["scale"])
    selected = min(saved["optimization"], key=lambda e: e["defect_rms"] - 0.15 * e["actual_return_per_step"])
    anchor = np.asarray(saved["physics"][0])
    anchor[STATE_COLUMNS] -= np.asarray(selected["point"][:DIM]) * scale
    envs = core.make_mujoco_vector_env("HalfCheetah-v4", 1, backend="native", num_threads=2)
    try:
        envs.reset(seed=610752)
        orbits = {}
        for entry in saved["optimization"]:
            point = np.asarray(entry["point"])
            tape = point[DIM:].reshape(TICKS, MOTORS)
            _, _, path, physics = shoot(envs, anchor, point[None, :DIM], scale, tape[None])
            a, b = linearize(physics, tape, scale)
            controllers = {}
            for cost in (0.08, 0.5, 3.0):
                gain = periodic_gains(a, b, cost)
                transition = np.eye(DIM)
                for ap, bp, kp in zip(a, b, gain):
                    transition = (ap - bp @ kp) @ transition
                controllers[cost] = {"gain": gain.tolist(),
                                     "spectral_radius": float(np.abs(np.linalg.eigvals(transition)).max())}
            orbits[entry["target"]] = {"path": path[:, 0].tolist(), "tape": tape.tolist(),
                                        "physics": physics.tolist(), "scale": scale.tolist(),
                                        "controllers": controllers}
    finally:
        envs.close()
    return orbits


class Tracker(torch.nn.Module):
    def __init__(self, source, orbit, cost, episodes, radius):
        super().__init__()
        self.source = source
        self.radius = radius
        self.register_buffer("phase", torch.full((episodes,), -1, device=core.DEVICE, dtype=torch.long))
        for name, value in (("path", orbit["path"]), ("tape", orbit["tape"]),
                            ("scale", orbit["scale"]), ("gain", orbit["controllers"][cost]["gain"])):
            self.register_buffer(name, torch.tensor(value, device=core.DEVICE, dtype=torch.float32))

    def forward(self, inputs):
        obs, raw = inputs.split(DIM, -1)
        alpha, beta = (F.softplus(self.source(obs)) + 1).chunk(2, -1)
        fallback = 2 * core.beta_mode(alpha, beta) - 1
        error = (raw[:, None] - self.path) / self.scale
        distance = error.square().mean(-1).sqrt()
        nearest_distance, nearest = distance.min(-1)
        was_active = self.phase >= 0
        phase = torch.where(was_active, self.phase, nearest)
        dist = distance.gather(1, phase[:, None]).squeeze(1)
        active = dist < torch.where(was_active, 0.85, self.radius)
        deviation = error.gather(1, phase[:, None, None].expand(-1, 1, DIM)).transpose(1, 2)
        correction = torch.bmm(self.gain[phase], deviation).squeeze(-1)
        action = (self.tape[phase] - correction.clamp(-0.45, 0.45)).clamp(-1, 1)
        self.phase.copy_(torch.where(active, (phase + 1) % TICKS, -1))
        action = torch.where(active[:, None], action, fallback)
        return torch.cat((action, active[:, None], (active & ~was_active)[:, None],
                          nearest_distance[:, None]), -1)


class Reference(torch.nn.Module):
    def __init__(self, source, rule):
        super().__init__()
        self.source = source
        self.rule = rule

    def forward(self, inputs):
        a, b = (F.softplus(self.source(inputs[:, :DIM])) + 1).chunk(2, -1)
        action = 2 * self.rule(a, b) - 1
        return torch.cat((action, torch.zeros_like(action[:, :3])), -1)


@torch.no_grad()
def evaluate(actor, ckpt, episodes, seed, *, startup_metrics=False, observe=None, on_state=None, capture_factory=CapturedActor):
    envs = core.make_mujoco_vector_env("HalfCheetah-v4", episodes, backend="native", num_threads=2)
    norm = core.FrozenObsNorm(ckpt, episodes)
    try:
        raw, _ = envs.reset(seed=seed)
        graph = capture_factory(actor, torch.zeros((episodes, 2 * DIM), device=core.DEVICE))
        if isinstance(actor, Tracker):
            actor.phase.fill_(-1)
        elif hasattr(actor, "reset"):
            actor.reset()
        ret, ctrl, active, entries, streak, longest = (np.zeros(episodes) for _ in range(6))
        nearest = np.full(episodes, np.inf)
        if startup_metrics:
            first_fast = np.full(episodes, 1000)
            early_return = np.zeros(episodes)
        for tick in range(1000):
            if on_state is not None:
                on_state(tick, envs)
            obs = np.concatenate((norm(raw), raw.astype(np.float32)), axis=1)
            output = graph(torch.as_tensor(obs, device=core.DEVICE)).cpu().numpy()
            action = output[:, :MOTORS]
            if observe is not None:
                before = raw.copy()
            raw, reward, term, trunc, _ = envs.step(action)
            if observe is not None:
                observe(tick, before, action, reward)
            ret += reward
            if startup_metrics:
                first_fast = np.where((raw[:, 8] >= 8) & (first_fast == 1000), tick + 1, first_fast)
                if tick < 100:
                    early_return += reward
            ctrl -= core.CTRL_COST * np.square(action).sum(-1)
            active += output[:, MOTORS]
            entries += output[:, MOTORS + 1]
            streak = (streak + 1) * output[:, MOTORS]
            longest = np.maximum(longest, streak)
            nearest = np.minimum(nearest, output[:, MOTORS + 2])
            if term.any():
                raise RuntimeError("Unexpected termination")
        if not trunc.all():
            raise RuntimeError("Unexpected episode horizon")
    finally:
        envs.close()
    result = {"return": ret, "run": ret - ctrl, "ctrl": ctrl,
              "orbit_fraction": active / 1000, "orbit_entries": entries,
              "longest_orbit_streak": longest, "nearest_orbit_rms": nearest}
    if startup_metrics:
        result.update(first_8_mps=first_fast, return_first_100=early_return)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("orbits", type=Path)
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--seed", type=int, default=610800)
    args = parser.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    saved = json.loads(args.orbits.read_text())
    if saved["sha256"] != ckpt.file_sha256:
        raise ValueError("Orbit checkpoint mismatch")
    orbits = rebuild(saved)
    source = ConcentrationReference(core.build_agent(ckpt.model).actor, 8).eval()
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "episodes": args.episodes, "code_sha256": core.sha256(__file__),
              "orbit_report_sha256": core.sha256(args.orbits), "orbits": orbits, "arms": {}}
    arms = [("source_c8_mode", Reference(source, core.beta_mode), "mode", 13263),
            ("source_c8_mean", Reference(source, core.beta_mean), "mean", 13263)]
    for target, orbit in orbits.items():
        for cost, radius in ((0.08, 0.30), (0.5, 0.55)):
            name = f"orbit_{target:g}_r{cost:g}_entry{radius:g}"
            arms.append((name, Tracker(source, orbit, cost, args.episodes, radius), "mode", 14033))
    for name, actor, mode, scalars in arms:
        start = time.perf_counter()
        result = evaluate(actor, ckpt, args.episodes, args.seed)
        ret = result["return"]
        entry = {key: core.summarize(values) for key, values in result.items()}
        entry.update(seconds=time.perf_counter() - start, returns=ret.tolist(), fails=int((ret < 5000).sum()),
                     orbit_fraction_by_episode=result["orbit_fraction"].tolist(),
                     longest_orbit_streak_by_episode=result["longest_orbit_streak"].tolist())
        if name.startswith("orbit_"):
            for rule in ("mode", "mean"):
                entry[f"paired_vs_source_c8_{rule}"] = core.paired(
                    ret, report["arms"][f"source_c8_{rule}"]["modes"][rule]["returns"])
        report["arms"][name] = {"manifest": {"actor_scalars": scalars}, "modes": {mode: entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, name, mode, entry)
        print(name, entry["return"], entry["orbit_fraction"],
              entry.get("paired_vs_source_c8_mode"), flush=True)


if __name__ == "__main__":
    main()

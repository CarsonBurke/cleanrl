"""Write a low-rank controller for reachable section-state changes.

Estimate the one-stride Poincare map under frozen PPO and the effect of an
initial motor pulse. Project out the gait tangent. A ridge inverse prices
speed and transverse shape in the directions with measured motor authority.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from analysis.weight_programming_sol61.compiled import ConcentrationReference
from analysis.weight_programming_sol61.events import log_evaluation
from analysis.weight_programming_sol61.graph import CapturedActor
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference, evaluate
from analysis.weight_programming_sol61.orbit_policy_continuation_v1 import Mode
from analysis.weight_programming_sol61.orbit_section_feedback_v1 import SECTION, collect, crossing
from analysis.weight_space import core

DIM = 17
MOTORS = 6


@torch.no_grad()
def branch(source, ckpt, rows, states, pulses, crossings=1):
    n = len(rows) * len(pulses)
    envs = core.make_mujoco_vector_env("HalfCheetah-v4", n, backend="native", num_threads=2)
    norm = core.FrozenObsNorm(ckpt, n, rows=np.tile(rows, len(pulses)))
    try:
        envs.reset(seed=611520)
        raw = core.restore_states(envs, np.tile(states, (len(pulses), 1)))
        graph = CapturedActor(source, torch.zeros(n, DIM, device=core.DEVICE))
        end = raw.copy()
        completed = np.zeros(n, bool)
        visits = np.zeros(n, np.int64)
        delta = np.repeat(pulses, len(rows), axis=0)
        for tick in range(18 + 8 * (crossings - 1)):
            source_action = graph(torch.as_tensor(norm(raw), device=core.DEVICE)).cpu().numpy()
            action = source_action if tick else (source_action + delta).clip(-1, 1).astype(np.float32)
            if tick == 0:
                actual = action - source_action
            previous = raw.copy()
            raw, _, term, trunc, _ = envs.step(action)
            if term.any() or trunc.any():
                raise RuntimeError("Unexpected section boundary")
            visits += crossing(previous, raw)
            crossed = (visits == crossings) & ~completed
            end[crossed] = raw[crossed]
            completed |= crossed
            if completed.all():
                break
        end[~completed] = raw[~completed]
    finally:
        envs.close()
    return (end.reshape(len(pulses), len(rows), DIM),
            actual.reshape(len(pulses), len(rows), MOTORS), completed.reshape(len(pulses), len(rows)))


def estimate(source, ckpt, rows, states, raw, orbit):
    path, scale = np.asarray(orbit["path"]), np.asarray(orbit["scale"])
    tangent = (path[1] - path[-1]) / scale
    tangent /= np.linalg.norm(tangent)
    projection = np.eye(DIM) - np.outer(tangent, tangent)
    center = raw.mean(0)
    # Keep physical speed as an explicit slow coordinate, independent of
    # the transverse PCA's preferred scaling.
    velocity = projection[8].copy()
    velocity /= np.linalg.norm(velocity)
    remaining = projection - np.outer(velocity, velocity)
    deviations = ((raw - center) / scale) @ remaining
    _, _, vh = np.linalg.svd(deviations, full_matrices=False)
    basis = np.column_stack((velocity, vh[:4].T))

    def project(data):
        return ((data - center) / scale) @ basis

    next_raw, _, complete = branch(source, ckpt, rows, states, np.zeros((1, MOTORS)))
    x, y = project(raw), project(next_raw[0])
    valid = complete[0]
    design = np.column_stack((np.ones(len(x)), x))
    reg = np.eye(design.shape[1]) * 0.25
    reg[0, 0] = 0.0
    dynamics = np.linalg.solve(design[valid].T @ design[valid] + reg, design[valid].T @ y[valid])
    b, counts = [], []
    for i in range(MOTORS):
        pulses = np.zeros((2, MOTORS))
        pulses[:, i] = (-0.24, 0.24)
        end, applied, done = branch(source, ckpt, rows, states, pulses)
        dx = applied[1, :, i] - applied[0, :, i]
        dy = project(end[1]) - project(end[0])
        both = done.all(0)
        b.append(np.linalg.solve(np.array([[dx[both] @ dx[both] + 0.15]]),
                                 (dx[both] @ dy[both])[None])[0])
        counts.append(int(both.sum()))
    return center, scale, basis, dynamics, np.asarray(b), counts


class ReachController(torch.nn.Module):
    def __init__(self, source, mean, scale, policy, bias, episodes):
        super().__init__()
        self.source = source
        for name, val in (("mean", mean), ("scale", scale), ("policy", policy), ("bias", bias)):
            self.register_buffer(name, torch.tensor(val, device=core.DEVICE, dtype=torch.float32))
        self.register_buffer("previous", torch.full((episodes,), SECTION, device=core.DEVICE))

    def forward(self, inputs):
        obs, raw = inputs.split(DIM, -1)
        base = self.source(obs)
        active = (self.previous > SECTION) & (raw[:, 2] <= SECTION) & (raw[:, 11] < 0) & (raw[:, 8] >= 7)
        self.previous.copy_(raw[:, 2])
        pulse = (((raw - self.mean) / self.scale) @ self.policy + self.bias).clamp(-0.30, 0.30)
        action = (base + active[:, None] * pulse).clamp(-1, 1)
        return torch.cat((action, active[:, None], active[:, None], torch.zeros_like(raw[:, :1])), -1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("capture", type=Path)
    p.add_argument("--seed", type=int, default=611552)
    p.add_argument("--episodes", type=int, default=32)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    saved = json.loads(args.capture.read_text())
    if saved["sha256"] != ckpt.file_sha256:
        raise ValueError("Orbit checkpoint mismatch")
    agent = core.build_agent(ckpt.model)
    ref = ConcentrationReference(agent.actor, 8).eval()
    source = Mode(ref)
    rows, states, raw = collect(SimpleNamespace(actor=ref, action_low=agent.action_low,
                                                action_scale=agent.action_scale), ckpt, 611504)
    center, scale, basis, dynamics, actuation, counts = estimate(
        source, ckpt, rows, states, raw, saved["orbits"]["11.0"])
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "episodes": args.episodes, "code_sha256": core.sha256(__file__),
              "capture_sha256": core.sha256(args.capture), "calibration_seed": 611504,
              "calibration_count": len(raw), "paired_completion_counts": counts,
              "basis": basis.tolist(), "dynamics": dynamics.tolist(), "actuation": actuation.tolist(),
              "actuation_singular_values": np.linalg.svd(actuation, compute_uv=False).tolist(), "arms": {}}
    arms = [("source_c8_mode", Reference(ref, core.beta_mode), "mode", None),
            ("source_c8_mean", Reference(ref, core.beta_mean), "mean", None)]
    for target, cost in ((11.0, 0.8), (11.7, 0.8), (11.7, 3.0)):
        waypoint = np.asarray(saved["orbits"][str(target)]["path"][0])
        goal = ((waypoint - center) / scale) @ basis
        q = np.diag([5, 1, 1, 0.5, 0.5])
        inverse = np.linalg.solve(actuation @ q @ actuation.T + cost * np.eye(MOTORS), actuation @ q)
        policy = -basis @ dynamics[1:] @ inverse.T
        bias = inverse @ (goal - dynamics[0])
        cfg = {"target": target, "cost": cost, "policy": policy.tolist(), "bias": bias.tolist(),
               "mean": center.tolist(), "scale": scale.tolist()}
        arms.append((f"reach_{target:g}_r{cost:g}",
                     ReachController(source, center, scale, policy, bias, args.episodes), "mode", cfg))
    for name, actor, mode, config in arms:
        start = time.perf_counter()
        result = evaluate(actor, ckpt, args.episodes, args.seed)
        ret = result["return"]
        entry = {key: core.summarize(values) for key, values in result.items()}
        entry.update(seconds=time.perf_counter() - start, returns=ret.tolist(), fails=int((ret < 5000).sum()))
        if config:
            entry["section_fraction"] = entry.pop("orbit_fraction")
            for rule in ("mode", "mean"):
                entry[f"paired_vs_source_c8_{rule}"] = core.paired(
                    ret, report["arms"][f"source_c8_{rule}"]["modes"][rule]["returns"])
        scalars = 13263 + (2 * DIM + DIM * MOTORS + MOTORS if config else 0)
        report["arms"][name] = {"manifest": {"actor_scalars": scalars}, "config": config,
                                "modes": {mode: entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, name, mode, entry)
        print(name, entry["return"], entry.get("paired_vs_source_c8_mode"), flush=True)


if __name__ == "__main__":
    main()

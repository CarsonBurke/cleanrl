"""Find where a pulse gains forward speed without disrupting gait shape.

Compare motor secants from naturally reached states at six phases. Read the
response after two observed section crossings, then cancel its transverse
shape component using the measured motor response matrix.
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
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference, evaluate
from analysis.weight_programming_sol61.orbit_policy_continuation_v1 import Mode
from analysis.weight_programming_sol61.orbit_section_reach_v2 import branch
from analysis.weight_space import core

SLOTS = 12
DIM, MOTORS = 17, 6


def collect(agent, ckpt, path, scale, seed=611600):
    distances = np.full((SLOTS, len(path)), np.inf)
    samples = {}

    def inspect(t, envs):
        if not 130 <= t < 630:
            return
        raw = envs.observations
        errors = np.square((raw[:, None] - path) / scale)
        errors[..., 8] *= 0.15
        distance = errors.mean(-1)
        phase = distance.argmin(1)
        rows = np.arange(SLOTS)
        score = distance[rows, phase]
        selected = np.flatnonzero((raw[:, 8] >= 7) & (score < distances[rows, phase]))
        if len(selected):
            states = core.capture_states(envs, selected)
            for row, state in zip(selected, states):
                k = phase[row]
                distances[row, k] = distance[row, k]
                samples[row, k] = state

    core.rollout(agent, ckpt, episodes=SLOTS, mode="mode", seed=seed, on_step=inspect)
    ids = sorted(samples)
    return (np.array([i[0] for i in ids]), np.array([i[1] for i in ids]),
            np.asarray([samples[i] for i in ids]), distances)


def identify(source, ckpt, path, scale, rows, phases, states):
    tangent = (path[1] - path[-1]) / scale
    tangent /= np.linalg.norm(tangent)
    proj = np.eye(DIM) - np.outer(tangent, tangent)
    vel = proj[8].copy()
    vel /= np.linalg.norm(vel)
    shape = proj - np.outer(vel, vel)
    jac = np.zeros((len(path), MOTORS, DIM))
    counts = np.zeros((len(path), MOTORS), int)
    for j in range(MOTORS):
        pulse = np.zeros((2, MOTORS))
        pulse[:, j] = (-0.22, 0.22)
        end, applied, complete = branch(source, ckpt, rows, states, pulse, crossings=2)
        dx = applied[1, :, j] - applied[0, :, j]
        dy = (end[1] - end[0]) / scale
        for phase in range(len(path)):
            mask = complete.all(0) & (phases == phase)
            counts[phase, j] = mask.sum()
            jac[phase, j] = dx[mask] @ dy[mask] / (dx[mask] @ dx[mask] + 0.1)
    speed = jac @ vel
    disruption = jac @ shape
    directions = np.linalg.solve(disruption @ disruption.transpose(0, 2, 1) + 0.35 * np.eye(MOTORS),
                                 speed[..., None]).squeeze(-1)
    directions /= np.maximum(np.abs(directions).max(1, keepdims=True), 1e-6)
    speed_gain = (directions * speed).sum(1)
    shape_cost = np.linalg.norm((directions[:, None] @ disruption).squeeze(1), axis=1)
    return directions, speed_gain, shape_cost, counts


class Authority(torch.nn.Module):
    def __init__(self, source, path, scale, directions, episodes, amplitude):
        super().__init__()
        self.source = source
        self.amplitude = amplitude
        for key, value in (("path", path), ("scale", scale), ("directions", directions)):
            self.register_buffer(key, torch.tensor(value, dtype=torch.float32, device=core.DEVICE))
        self.register_buffer("phase", torch.full((episodes,), -1, device=core.DEVICE, dtype=torch.long))

    def forward(self, inputs):
        obs, raw = inputs.split(DIM, -1)
        base = self.source(obs)
        errors = (raw[:, None] - self.path) / self.scale
        speed_weight = 0.85 * errors[..., 8].square()
        distance, phase = (errors.square().sum(-1) - speed_weight).div(DIM).min(-1)
        active = (phase != self.phase) & (raw[:, 8] > 7.0) & (distance < 0.45**2)
        self.phase.copy_(phase)
        direction = self.directions[phase]
        pulse = self.amplitude * direction
        action = (base + active[:, None] * pulse).clamp(-1, 1)
        applied = active & (direction.abs().sum(-1) > 0)
        return torch.cat((action, applied[:, None], applied[:, None], distance.sqrt()[:, None]), -1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("capture", type=Path)
    p.add_argument("--seed", type=int, default=611632)
    p.add_argument("--episodes", type=int, default=32)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    saved = json.loads(args.capture.read_text())
    if saved["sha256"] != ckpt.file_sha256:
        raise ValueError("Orbit checkpoint mismatch")
    orbit = saved["orbits"]["11.0"]
    path, scale = np.asarray(orbit["path"]), np.asarray(orbit["scale"])
    agent = core.build_agent(ckpt.model)
    ref = ConcentrationReference(agent.actor, 8).eval()
    source = Mode(ref)
    rows, phases, states, _ = collect(
        SimpleNamespace(actor=ref, action_low=agent.action_low, action_scale=agent.action_scale),
        ckpt, path, scale)
    directions, speed, shape, counts = identify(source, ckpt, path, scale, rows, phases, states)
    order = np.argsort(speed / (0.35 + shape))[::-1]
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "episodes": args.episodes, "code_sha256": core.sha256(__file__),
              "capture_sha256": core.sha256(args.capture), "calibration_seed": 611600,
              "source_phase_counts": np.bincount(phases, minlength=len(path)).tolist(),
              "completed_counts": counts.tolist(), "directional_speed_response": speed.tolist(),
              "directional_shape_response": shape.tolist(), "selected_phase_order": order.tolist(),
              "arms": {}}
    print("phase responses", speed, shape, counts, flush=True)
    arms = [("source_c8_mode", Reference(ref, core.beta_mode), "mode", None),
            ("source_c8_mean", Reference(ref, core.beta_mean), "mean", None)]
    for n, amp in ((1, 0.13), (1, 0.28), (2, 0.13)):
        field = np.zeros_like(directions)
        field[order[:n]] = directions[order[:n]]
        config = {"phase_count": n, "amplitude": amp, "directions": field.tolist(),
                  "path": path.tolist(), "scale": scale.tolist()}
        arms.append((f"authority_{n}_a{amp:g}",
                     Authority(source, path, scale, field, args.episodes, amp), "mode", config))
    for name, actor, mode, config in arms:
        start = time.perf_counter()
        result = evaluate(actor, ckpt, args.episodes, args.seed)
        ret = result["return"]
        entry = {key: core.summarize(values) for key, values in result.items()}
        entry.update(seconds=time.perf_counter() - start, returns=ret.tolist(), fails=int((ret < 5000).sum()))
        if config:
            entry["pulse_fraction"] = entry.pop("orbit_fraction")
            for rule in ("mode", "mean"):
                entry[f"paired_vs_source_c8_{rule}"] = core.paired(
                    ret, report["arms"][f"source_c8_{rule}"]["modes"][rule]["returns"])
        scalars = 13263 + (sum(v.numel() for k, v in actor.named_buffers() if k != "phase") + 1 if config else 0)
        report["arms"][name] = {"manifest": {"actor_scalars": scalars}, "config": config,
                                "modes": {mode: entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, name, mode, entry)
        print(name, entry["return"], entry.get("paired_vs_source_c8_mode"), flush=True)


if __name__ == "__main__":
    main()

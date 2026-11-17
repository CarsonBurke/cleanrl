"""Program a motor pulse from matched Poincare-section response.

Compare the displacement and control cost over three complete rear-leg cycles.
A pulse that merely advances the clock has little differential value. The
deployed controller uses one observable crossing and a small linear feedback.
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
from analysis.weight_space import core

SECTION = -0.10
DIM = 17
MOTORS = 6
PULSE = 0.22
SLOTS = 16


def crossing(before, after):
    return (before[:, 2] > SECTION) & (after[:, 2] <= SECTION) & (after[:, 11] < 0)


def collect(agent, ckpt, seed):
    samples = {}
    previous = None

    def inspect(t, envs):
        nonlocal previous
        raw = envs.observations
        if previous is not None and 100 <= t < 600:
            group = int(t >= 350)
            slots = [row for row in np.flatnonzero(crossing(previous, raw) & (raw[:, 8] >= 7.0))
                     if (group, row) not in samples]
            if slots:
                for row, state in zip(slots, core.capture_states(envs, slots)):
                    samples[group, row] = state, raw[row].copy()
        previous = raw.copy()

    core.rollout(agent, ckpt, episodes=SLOTS, mode="mode", seed=seed, on_step=inspect)
    rows = np.array([k[1] for k in samples])
    states, raw = (np.asarray(value) for value in zip(*samples.values()))
    return rows, states, raw


@torch.no_grad()
def branches(source, ckpt, rows, states, pulses):
    m = len(rows)
    n = m * len(pulses)
    envs = core.make_mujoco_vector_env("HalfCheetah-v4", n, backend="native", num_threads=2)
    norm = core.FrozenObsNorm(ckpt, n, rows=np.tile(rows, len(pulses)))
    try:
        envs.reset(seed=611216)
        raw = core.restore_states(envs, np.tile(states, (len(pulses), 1)))
        graph = CapturedActor(source, torch.zeros(n, DIM, device=core.DEVICE))
        ret, steps = np.zeros(n), np.zeros(n, np.int64)
        sections, speed = np.zeros(n, np.int64), raw[:, 8].copy()
        applied = np.zeros((n, MOTORS))
        for t in range(36):
            live = sections < 3
            if not live.any():
                break
            base = graph(torch.as_tensor(norm(raw), device=core.DEVICE)).cpu().numpy()
            action = base if t else (base + np.repeat(pulses, m, axis=0)).clip(-1, 1).astype(np.float32)
            if t == 0:
                applied[:] = action - base
            previous = raw.copy()
            raw, reward, term, trunc, _ = envs.step(action)
            if term.any() or trunc.any():
                raise RuntimeError("Unexpected section branch boundary")
            sections += live & crossing(previous, raw)
            ret += live * reward
            steps += live
            speed[live] = raw[live, 8]
    finally:
        envs.close()
    return (ret.reshape(-1, m), steps.reshape(-1, m), speed.reshape(-1, m),
            sections.reshape(-1, m), applied.reshape(-1, m, MOTORS))


def section_features(raw):
    return torch.stack((torch.ones_like(raw[:, 0]), (raw[:, 8] - 11) / 2,
                        raw[:, 1] * 2, (raw[:, 2] + 0.30) * 2,
                        (raw[:, 11] + 12) / 10, raw[:, 14] / 20), -1)


class SectionController(torch.nn.Module):
    def __init__(self, source, weights, episodes, amplitude):
        super().__init__()
        self.source = source
        self.amplitude = amplitude
        self.register_buffer("weights", torch.tensor(weights, device=core.DEVICE, dtype=torch.float32))
        self.register_buffer("previous_q", torch.full((episodes,), SECTION, device=core.DEVICE))

    def forward(self, inputs):
        obs, raw = inputs.split(DIM, -1)
        base = self.source(obs)
        active = (self.previous_q > SECTION) & (raw[:, 2] <= SECTION) & (raw[:, 11] < 0) & (raw[:, 8] >= 7)
        self.previous_q.copy_(raw[:, 2])
        correction = self.amplitude * (section_features(raw) @ self.weights).tanh()
        action = (base + active[:, None] * correction).clamp(-1, 1)
        return torch.cat((action, active[:, None], active[:, None], torch.zeros_like(raw[:, :1])), -1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=611248)
    p.add_argument("--episodes", type=int, default=32)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    agent = core.build_agent(ckpt.model)
    ref = ConcentrationReference(agent.actor, 8).eval()
    source = Mode(ref)
    rows, states, raw = collect(SimpleNamespace(actor=ref, action_low=agent.action_low,
                                                action_scale=agent.action_scale), ckpt, 611200)
    zeros = np.zeros((1, MOTORS))
    baseline_ret, baseline_steps, baseline_speed, baseline_count, _ = branches(source, ckpt, rows, states, zeros)
    source_rate = baseline_ret[0] / baseline_steps[0]
    fields, diagnostics = [], {}
    for joint in range(MOTORS):
        pulses = np.zeros((2, MOTORS))
        pulses[:, joint] = [-PULSE, PULSE]
        ret, steps, speed, count, applied = branches(source, ckpt, rows, states, pulses)
        advantage = ret - source_rate * steps + 0.8 * (speed - baseline_speed)
        # Penalize a branch that never completed the requested cycles.
        advantage -= 2.0 * (3 - count)
        width = applied[1, :, joint] - applied[0, :, joint]
        response = (advantage[1] - advantage[0]) / np.maximum(width, 0.1)
        fields.append(response)
        diagnostics[core.JOINTS[joint]] = {"mean_response": float(response.mean()),
                                          "branch_completions": (count == 3).sum(1).tolist(),
                                          "paired_advantages": advantage.tolist()}
    field = np.stack(fields, -1)
    scale = np.maximum(np.quantile(np.abs(field), 0.8, axis=0), 1e-3)
    y = torch.as_tensor((field / scale).clip(-2, 2), device=core.DEVICE, dtype=torch.float32)
    x = section_features(torch.as_tensor(raw, device=core.DEVICE, dtype=torch.float32))
    fit = torch.linalg.solve(x.T @ x + torch.eye(x.shape[1], device=core.DEVICE) * (0.12 * len(x)), x.T @ y)
    simple = torch.zeros_like(fit)
    simple[0] = y.mean(0)
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "episodes": args.episodes, "code_sha256": core.sha256(__file__),
              "calibration_seed": 611200, "calibration_count": len(rows),
              "baseline_completed": int((baseline_count == 3).sum()),
              "response_diagnostics": diagnostics, "arms": {}}
    arms = [("source_c8_mode", Reference(ref, core.beta_mode), "mode", None),
            ("source_c8_mean", Reference(ref, core.beta_mean), "mean", None)]
    for name, weights in (("constant", simple), ("state", fit)):
        for amplitude in (0.12, 0.35):
            config = {"weights": weights.tolist(), "amplitude": amplitude}
            arms.append((f"section_{name}_a{amplitude:g}",
                         SectionController(source, config["weights"], args.episodes, amplitude),
                         "mode", config))
    for name, actor, mode, config in arms:
        start = time.perf_counter()
        result = evaluate(actor, ckpt, args.episodes, args.seed)
        ret = result["return"]
        entry = {key: core.summarize(values) for key, values in result.items()}
        entry.update(seconds=time.perf_counter() - start, returns=ret.tolist(), fails=int((ret < 5000).sum()))
        if config:
            entry["section_fraction"] = entry.pop("orbit_fraction")
            entry["section_count"] = entry.pop("orbit_entries")
            for key in ("longest_orbit_streak", "nearest_orbit_rms"):
                entry.pop(key)
            for rule in ("mode", "mean"):
                entry[f"paired_vs_source_c8_{rule}"] = core.paired(
                    ret, report["arms"][f"source_c8_{rule}"]["modes"][rule]["returns"])
        report["arms"][name] = {"manifest": {"actor_scalars": 13301 if config else 13263},
                                "config": config, "modes": {mode: entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, name, mode, entry)
        print(name, entry["return"], entry.get("paired_vs_source_c8_mode"), flush=True)


if __name__ == "__main__":
    main()

"""Allocate available motor headroom to reject predicted forward rotation.

A paired one-step MuJoCo model estimates next-step pitch risk and its
derivative with respect to each bounded motor. A scalar dual solve distributes
the smallest feasible command change that reduces predicted risk.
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
from analysis.weight_programming_sol61.launch_endpoint_v1 import load_policy
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference, evaluate
from analysis.weight_programming_sol61.orbit_value_confirm_v1 import SourceRule
from analysis.weight_programming_sol61.pitch_guard_v1 import collect
from analysis.weight_programming_sol61.pitch_recovery_witness_v1 import TICKS, replay
from analysis.weight_space import core

DIM, MOTORS = 17, 6


def risk(raw):
    return raw[:, 1] + 0.10 * raw[:, 10]


def features(raw):
    return torch.stack((torch.ones_like(raw[:, 0]), raw[:, 0] * 4,
                        raw[:, 1] * 2, raw[:, 10] / 6,
                        raw[:, 2], raw[:, 5], raw[:, 11] / 15,
                        raw[:, 14] / 15, (raw[:, 8] - 9) / 3), -1).clamp(-2, 2)


@torch.no_grad()
def identify(source, ckpt, rows, states):
    n = len(rows)
    envs = core.make_mujoco_vector_env("HalfCheetah-v4", 2 * n, backend="native", num_threads=2)
    norm = core.FrozenObsNorm(ckpt, 2 * n, rows=np.tile(rows, 2))
    repeated = np.tile(states, (2, 1))
    derivatives = []
    try:
        envs.reset(seed=613040)
        raw = core.restore_states(envs, repeated)
        graph = CapturedActor(source, torch.zeros((2 * n, DIM), device=core.DEVICE))
        action = graph(torch.as_tensor(norm(raw), device=core.DEVICE)).cpu().numpy()
        initial_risk = risk(raw[:n])
        following, _, _, _, _ = envs.step(action)
        delta_risk = risk(following[:n]) - initial_risk
        for joint in range(MOTORS):
            core.restore_states(envs, repeated)
            pulse = action.copy()
            pulse[:n, joint] -= 0.14
            pulse[n:, joint] += 0.14
            pulse = pulse.clip(-1, 1)
            following, _, _, _, _ = envs.step(pulse)
            out = risk(following)
            derivatives.append((out[n:] - out[:n]) / (pulse[n:, joint] - pulse[:n, joint]))
    finally:
        envs.close()
    return np.column_stack((delta_risk, *derivatives))


class Barrier(torch.nn.Module):
    def __init__(self, source, weights, authority, threshold):
        super().__init__()
        self.source = source
        self.authority = authority
        self.threshold = threshold
        self.register_buffer("weights", torch.tensor(weights, dtype=torch.float32, device=core.DEVICE))

    def forward(self, inputs):
        obs, raw = inputs.split(DIM, -1)
        base = self.source(obs)
        estimate = features(raw) @ self.weights
        current = risk(raw)
        needed = (current + estimate[:, 0] - self.threshold).clamp(0, 0.40)
        gate = (current > self.threshold) & (raw[:, 10] > 0) & (raw[:, 1] > 0.23) & (raw[:, 1] < 1.6) & (raw[:, 8] > 4)
        b = estimate[:, 1:]
        lower = (-1 - base).clamp_min(-self.authority)
        upper = (1 - base).clamp_max(self.authority)
        lo = torch.zeros_like(needed[:, None])
        hi = torch.full_like(lo, 64.0)
        for _ in range(7):
            dual = (lo + hi) / 2
            change = (-dual * b).clamp(lower, upper)
            feasible = (-change * b).sum(-1, keepdim=True) >= needed[:, None]
            hi = torch.where(feasible, dual, hi)
            lo = torch.where(feasible, lo, dual)
        change = (-hi * b).clamp(lower, upper)
        active = gate & (needed > 0)
        action = base + active[:, None] * change
        return torch.cat((action, active[:, None], torch.zeros_like(needed[:, None]),
                          torch.zeros_like(needed[:, None])), -1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("endpoint", type=Path)
    p.add_argument("--seed", type=int, default=613088)
    p.add_argument("--episodes", type=int, default=96)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    agent = core.build_agent(ckpt.model)
    ref = ConcentrationReference(agent.actor, 8).eval()
    source = SourceRule(ref, core.beta_mean)
    states, raw, rows = collect(SimpleNamespace(actor=ref, action_low=agent.action_low,
                                               action_scale=agent.action_scale), ckpt)
    outputs = identify(source, ckpt, rows, states)
    x = features(torch.as_tensor(raw, device=core.DEVICE, dtype=torch.float32)).cpu().numpy()
    reg = np.eye(x.shape[1]) * (0.035 * len(x))
    reg[0, 0] = 0.01
    w = np.linalg.solve(x.T @ x + reg, x.T @ outputs)
    endpoint = json.loads(args.endpoint.read_text())
    artifact, _ = load_policy(endpoint["artifact"])
    known = np.asarray(endpoint["arms"]["launch_c8_mean"]["modes"]["mean"]["returns"])
    row = int(known.argmin())
    snapshots = []

    def capture(tick, envs):
        if tick in TICKS:
            snapshots.extend(core.capture_states(envs, [row]))

    diagnostic = evaluate(artifact.actor, artifact, endpoint["episodes"], endpoint["seed"], on_state=capture)
    if not np.array_equal(diagnostic["return"], known):
        raise RuntimeError("Known trajectory failed exact replay")
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "episodes": args.episodes, "code_sha256": core.sha256(__file__),
              "diagnostic_endpoint_sha256": core.sha256(args.endpoint),
              "calibration_count": len(rows), "calibration_motor_mean": outputs.mean(0).tolist(),
              "weights": w.tolist(), "witness": {}, "arms": {}}
    arms = [("source_c8_mode", Reference(ref, core.beta_mode), "mode", None),
            ("source_c8_mean", Reference(ref, core.beta_mean), "mean", None)]
    for authority, threshold in ((0.55, 0.76), (1.0, 0.70)):
        name = f"barrier_u{authority:g}_r{threshold:g}"
        actor = Barrier(source, report["weights"], authority, threshold)
        config = {"authority": authority, "threshold": threshold}
        branch = replay(actor, ckpt, np.asarray(snapshots), row % len(ckpt.obs_means),
                        endpoint["episodes"], endpoint["seed"])
        report["witness"][name] = branch
        print(name, "pre-flip returns", branch["return_per_step"], flush=True)
        arms.append((name, actor, "mean", config))
    for name, actor, mode, config in arms:
        start = time.perf_counter()
        result = evaluate(actor, ckpt, args.episodes, args.seed)
        ret = result["return"]
        entry = {key: core.summarize(values) for key, values in result.items()}
        entry.update(seconds=time.perf_counter() - start, returns=ret.tolist(), fails=int((ret < 5000).sum()))
        if config:
            for rule in ("mode", "mean"):
                entry[f"paired_vs_source_c8_{rule}"] = core.paired(
                    ret, report["arms"][f"source_c8_{rule}"]["modes"][rule]["returns"])
        scalars = 13263 + (w.size + 2 if config else 0)
        report["arms"][name] = {"manifest": {"actor_scalars": scalars}, "config": config,
                                "modes": {mode: entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, name, mode, entry)
        print(name, entry["return"], entry.get("paired_vs_source_c8_mean"), flush=True)


if __name__ == "__main__":
    main()

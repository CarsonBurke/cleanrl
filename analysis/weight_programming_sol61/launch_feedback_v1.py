"""Program a takeoff correction from the source's finite-time motor response.

A one-decision impulse is evaluated through a fixed acceleration window with
the frozen source in the loop. The compiled correction fades out once the
animal is running and is disabled after the takeoff interval.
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
from analysis.weight_programming_sol61.orbit_value_confirm_v1 import SourceRule
from analysis.weight_space import core

DIM, MOTORS = 17, 6
SLOTS = 12
CHECKPOINTS = (0, 8, 20, 36, 48)


def collect(agent, ckpt):
    states, observations = [], []

    def inspect(t, envs):
        if t in CHECKPOINTS:
            states.extend(core.capture_states(envs, np.arange(SLOTS)))
            observations.extend(envs.observations.copy())

    core.rollout(agent, ckpt, episodes=SLOTS, mode="mean", seed=612112, on_step=inspect)
    return np.asarray(states), np.asarray(observations), np.tile(np.arange(SLOTS), len(CHECKPOINTS))


def feedback_features(raw):
    speed = (raw[:, 8] / 8).clamp(-0.2, 1.2)
    return torch.stack((torch.ones_like(speed), speed, speed.square(),
                        (raw[:, 1] * 2).clamp(-2, 2),
                        (raw[:, 10] / 5).clamp(-2, 2),
                        (raw[:, 2] * 2).clamp(-2, 2),
                        (raw[:, 5] * 2).clamp(-2, 2)), -1)


@torch.no_grad()
def estimate(source, ckpt, states, rows):
    count = len(rows)
    envs = core.make_mujoco_vector_env("HalfCheetah-v4", 2 * count, backend="native", num_threads=2)
    norm = core.FrozenObsNorm(ckpt, 2 * count, rows=np.tile(rows, 2))
    repeated = np.tile(states, (2, 1))
    fields = []
    try:
        envs.reset(seed=612128)
        graph = CapturedActor(source, torch.zeros((2 * count, DIM), device=core.DEVICE))
        for joint in range(MOTORS):
            raw = core.restore_states(envs, repeated)
            ret = np.zeros(2 * count)
            for tick in range(24):
                base = graph(torch.as_tensor(norm(raw), device=core.DEVICE)).cpu().numpy()
                if tick == 0:
                    action = base.copy()
                    action[:count, joint] -= 0.18
                    action[count:, joint] += 0.18
                    np.clip(action, -1, 1, out=action)
                    width = action[count:, joint] - action[:count, joint]
                else:
                    action = base
                raw, reward, term, trunc, _ = envs.step(action)
                if term.any() or trunc.any():
                    raise RuntimeError("Unexpected takeoff branch boundary")
                ret += reward
            value = ret + 0.7 * raw[:, 8]
            fields.append((value[count:] - value[:count]) / width)
    finally:
        envs.close()
    return np.stack(fields, -1)


class Launch(torch.nn.Module):
    def __init__(self, source, weights, amplitude):
        super().__init__()
        self.source = source
        self.amplitude = amplitude
        self.register_buffer("weights", torch.tensor(weights, dtype=torch.float32, device=core.DEVICE))
        self.register_buffer("tick", torch.zeros((), dtype=torch.long, device=core.DEVICE))

    def reset(self):
        self.tick.zero_()

    def forward(self, inputs):
        obs, raw = inputs.split(DIM, -1)
        base = self.source(obs)
        taper = ((8.5 - raw[:, 8]) / 2.0).clamp(0, 1)
        weight = taper * ((70 - self.tick) / 12).clamp(0, 1)
        self.tick.add_(1)
        action = (base + self.amplitude * weight[:, None] * (feedback_features(raw) @ self.weights).tanh()).clamp(-1, 1)
        return torch.cat((action, (weight > 0)[:, None], torch.zeros_like(weight[:, None]),
                          torch.zeros_like(weight[:, None])), -1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=612160)
    p.add_argument("--episodes", type=int, default=48)
    p.add_argument("--weights-from", type=Path)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    agent = core.build_agent(ckpt.model)
    ref = ConcentrationReference(agent.actor, 8).eval()
    source = SourceRule(ref, core.beta_mean)
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "episodes": args.episodes, "code_sha256": core.sha256(__file__), "arms": {}}
    if args.weights_from:
        saved = json.loads(args.weights_from.read_text())
        if saved["sha256"] != ckpt.file_sha256:
            raise ValueError("Takeoff checkpoint mismatch")
        report.update(weights=saved["weights"], weights_report_sha256=core.sha256(args.weights_from))
    else:
        states, raw, rows = collect(SimpleNamespace(actor=ref, action_low=agent.action_low,
                                                   action_scale=agent.action_scale), ckpt)
        field = estimate(source, ckpt, states, rows)
        scaling = np.maximum(np.quantile(np.abs(field), 0.8, axis=0), 0.1)
        x = feedback_features(torch.as_tensor(raw, dtype=torch.float32, device=core.DEVICE))
        y = torch.as_tensor((field / scaling).clip(-2, 2), dtype=torch.float32, device=core.DEVICE)
        w = torch.linalg.solve(x.T @ x + torch.eye(x.shape[1], device=core.DEVICE) * (0.09 * len(x)), x.T @ y)
        report.update(calibration_seed=612112, calibration_ticks=CHECKPOINTS,
                      cohort_response=field.reshape(len(CHECKPOINTS), SLOTS, MOTORS).mean(1).tolist(),
                      weights=w.tolist())
    arms = [("source_c8_mode", Reference(ref, core.beta_mode), "mode", None),
            ("source_c8_mean", Reference(ref, core.beta_mean), "mean", None)]
    for amp in ((0.20,) if args.weights_from else (0.08, 0.20, -0.20)):
        arms.append((f"launch_{amp:+g}", Launch(source, report["weights"], amp), "mean", amp))
    for name, actor, mode, amp in arms:
        start = time.perf_counter()
        result = evaluate(actor, ckpt, args.episodes, args.seed, startup_metrics=True)
        ret = result["return"]
        entry = {key: core.summarize(values) for key, values in result.items()}
        entry.update(seconds=time.perf_counter() - start, returns=ret.tolist(),
                     fails=int((ret < 5000).sum()),
                     first_8_mps_by_episode=result["first_8_mps"].tolist(),
                     return_first_100_by_episode=result["return_first_100"].tolist())
        if amp is not None:
            for rule in ("mode", "mean"):
                ref_result = report["arms"][f"source_c8_{rule}"]["modes"][rule]
                entry[f"paired_vs_source_c8_{rule}"] = core.paired(ret, ref_result["returns"])
                entry[f"paired_early_vs_source_c8_{rule}"] = core.paired(
                    result["return_first_100"], ref_result["return_first_100_by_episode"])
                entry[f"paired_late_vs_source_c8_{rule}"] = core.paired(
                    ret - result["return_first_100"],
                    np.asarray(ref_result["returns"]) - ref_result["return_first_100_by_episode"])
                entry[f"paired_first_8_mps_vs_source_c8_{rule}"] = core.paired(
                    result["first_8_mps"], ref_result["first_8_mps_by_episode"])
        scalars = 13263 + (actor.weights.numel() + 1 if amp is not None else 0)
        report["arms"][name] = {"manifest": {"actor_scalars": scalars}, "amplitude": amp,
                                "modes": {mode: entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, name, mode, entry)
        print(name, entry["return"], entry["first_8_mps"]["mean"],
              entry.get("paired_vs_source_c8_mean"), flush=True)


if __name__ == "__main__":
    main()

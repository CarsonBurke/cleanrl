"""Program sparse forward-flip rejection from matched MuJoCo branches."""
from __future__ import annotations

import argparse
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
SLOTS = 16


def collect(agent, ckpt):
    states, poses = [], []
    last = np.full(SLOTS, -30)
    count = np.zeros(SLOTS, dtype=int)
    rows = []

    def inspect(t, envs):
        if t < 70 or t >= 850:
            return
        x = envs.observations
        risk = x[:, 1] + 0.10 * x[:, 10]
        eligible = (risk > 0.71) & (x[:, 1] > 0.24) & (x[:, 1] < 1.10)
        slots = np.flatnonzero(eligible & (x[:, 10] > 0) & (t - last >= 35) & (count < 4))
        if len(slots):
            states.extend(core.capture_states(envs, slots))
            poses.extend(x[slots].copy())
            rows.extend(slots.tolist())
            last[slots] = t
            count[slots] += 1

    core.rollout(agent, ckpt, episodes=SLOTS, mode="mean", seed=612704, on_step=inspect)
    return np.asarray(states), np.asarray(poses), np.asarray(rows)


def features(raw):
    return torch.stack((torch.ones_like(raw[:, 0]), raw[:, 2], raw[:, 5],
                        raw[:, 11] / 18, raw[:, 14] / 18,
                        (raw[:, 8] - 9) / 4), -1).clamp(-2, 2)


@torch.no_grad()
def response(source, ckpt, rows, states):
    n = len(rows)
    envs = core.make_mujoco_vector_env("HalfCheetah-v4", 2 * n, backend="native", num_threads=2)
    norm = core.FrozenObsNorm(ckpt, 2 * n, rows=np.tile(rows, 2))
    repeated = np.tile(states, (2, 1))
    results = []
    try:
        envs.reset(seed=612736)
        graph = CapturedActor(source, torch.zeros((2 * n, DIM), device=core.DEVICE))
        for joint in range(MOTORS):
            raw = core.restore_states(envs, repeated)
            value = np.zeros(2 * n)
            for tick in range(4):
                base = graph(torch.as_tensor(norm(raw), device=core.DEVICE)).cpu().numpy()
                if tick == 0:
                    action = base.copy()
                    action[:n, joint] -= 0.20
                    action[n:, joint] += 0.20
                    action = action.clip(-1, 1)
                    width = action[n:, joint] - action[:n, joint]
                else:
                    action = base
                raw, reward, term, trunc, _ = envs.step(action)
                if term.any() or trunc.any():
                    raise RuntimeError("Unexpected guard calibration boundary")
                risk = np.maximum(raw[:, 1] + 0.10 * raw[:, 10] - 0.40, 0)
                value += 0.2 * reward - 7 * risk**2
            results.append((value[n:] - value[:n]) / width)
    finally:
        envs.close()
    return np.stack(results, -1)


class PitchGuard(torch.nn.Module):
    def __init__(self, source, weights, amplitude):
        super().__init__()
        self.source = source
        self.amplitude = amplitude
        self.register_buffer("weights", torch.tensor(weights, dtype=torch.float32, device=core.DEVICE))

    def forward(self, inputs):
        obs, raw = inputs.split(DIM, -1)
        base = self.source(obs)
        risk = raw[:, 1] + 0.10 * raw[:, 10]
        gain = ((risk - 0.78) / 0.24).clamp(0, 1) * ((raw[:, 1] - 0.23) / 0.17).clamp(0, 1)
        gain *= (raw[:, 10] > 0) & (raw[:, 1] < 1.50)
        gain *= ((raw[:, 8] - 4) / 3).clamp(0, 1)
        pulse = self.amplitude * (features(raw) @ self.weights).tanh()
        action = (base + gain[:, None] * pulse).clamp(-1, 1)
        return torch.cat((action, (gain > 0)[:, None], torch.zeros_like(gain[:, None]),
                          torch.zeros_like(gain[:, None])), -1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=612768)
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
    field = response(source, ckpt, rows, states)
    scale = max(float(np.quantile(np.abs(field), 0.82)), 0.2)
    x = features(torch.as_tensor(raw, device=core.DEVICE, dtype=torch.float32))
    y = torch.as_tensor((field / scale).clip(-3, 3), device=core.DEVICE, dtype=torch.float32)
    w = torch.linalg.solve(x.T @ x + torch.eye(x.shape[1], device=core.DEVICE) * (0.08 * len(x)), x.T @ y)
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "episodes": args.episodes, "code_sha256": core.sha256(__file__),
              "calibration_seed": 612704, "calibration_count": len(rows),
              "mean_motor_response": field.mean(0).tolist(), "weights": w.tolist(), "arms": {}}
    print("pitch calibration", len(rows), field.mean(0), flush=True)
    arms = [("source_c8_mode", Reference(ref, core.beta_mode), "mode", None),
            ("source_c8_mean", Reference(ref, core.beta_mean), "mean", None)]
    for amp in (0.20, 0.45):
        arms.append((f"guard_a{amp:g}", PitchGuard(source, report["weights"], amp), "mean", amp))
    for name, actor, mode, amp in arms:
        start = time.perf_counter()
        result = evaluate(actor, ckpt, args.episodes, args.seed)
        ret = result["return"]
        entry = {key: core.summarize(values) for key, values in result.items()}
        entry.update(seconds=time.perf_counter() - start, returns=ret.tolist(), fails=int((ret < 5000).sum()))
        if amp is not None:
            entry["guard_fraction"] = entry.pop("orbit_fraction")
            for rule in ("mode", "mean"):
                entry[f"paired_vs_source_c8_{rule}"] = core.paired(
                    ret, report["arms"][f"source_c8_{rule}"]["modes"][rule]["returns"])
        report["arms"][name] = {"manifest": {"actor_scalars": 13263 + (w.numel() + 1 if amp else 0)},
                                "amplitude": amp, "modes": {mode: entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, name, mode, entry)
        print(name, entry["return"], entry.get("paired_vs_source_c8_mean"), flush=True)


if __name__ == "__main__":
    main()

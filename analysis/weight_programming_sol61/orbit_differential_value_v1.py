"""Prefer reachable fast source motion using a fitted differential value.

Fit future forward progress from existing source traces. Use paired one-step
MuJoCo motor probes to turn its change into a phase-local torque field. The
frozen source supplies all other action components and handles recovery.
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
from analysis.weight_programming_sol61.orbit_phase_authority_v1 import collect
from analysis.weight_programming_sol61.orbit_policy_continuation_v1 import Mode
from analysis.weight_space import core

DIM, MOTORS = 17, 6
HORIZON = 48
LEFT, RIGHT = np.triu_indices(DIM)


def features(x):
    x = np.clip(x, -3, 3)
    return np.concatenate((np.ones((*x.shape[:-1], 1)), x, x[..., LEFT] * x[..., RIGHT]), axis=-1)


def fit_value(trace):
    with np.load(trace) as data:
        normalized = data["obs"]
        raw = data["raw_obs"]
        action = data["action"]
    # End-of-frame velocity is an approximation of the integrated forward
    # reward. Over the window the body oscillation largely averages out.
    immediate = raw[:, 1:, 8] - core.CTRL_COST * np.square(action[:, :-1]).sum(-1)
    cumsum = np.cumsum(np.pad(immediate, ((0, 0), (1, 0))), axis=1)
    target = (cumsum[:, HORIZON:] - cumsum[:, :-HORIZON]) / HORIZON
    target = target[:, 100::2].astype(np.float64)
    obs = normalized[:, 100:100 + 2 * target.shape[1]:2]
    x = features(obs)
    n = len(x) - 4
    train = x[:n].reshape(-1, x.shape[-1])
    labels = target[:n].ravel()
    reg = np.eye(train.shape[1]) * (0.025 * len(train))
    reg[0, 0] = 0.0
    weight = np.linalg.solve(train.T @ train + reg, train.T @ labels)
    error = target[n:] - x[n:] @ weight
    base_error = target[n:] - labels.mean()
    return weight, {"r2_last_four_episodes": float(1 - np.square(error).sum() / np.square(base_error).sum()),
                    "prediction_rms_error": float(np.sqrt(np.square(error).mean())),
                    "trace_episodes": len(x), "training_samples": len(train)}


@torch.no_grad()
def motor_response(source, ckpt, rows, states, weight):
    n = 2 * len(rows)
    envs = core.make_mujoco_vector_env("HalfCheetah-v4", n, backend="native", num_threads=2)
    norm = core.FrozenObsNorm(ckpt, n, rows=np.tile(rows, 2))
    try:
        envs.reset(seed=611784)
        repeated = np.tile(states, (2, 1))
        raw = core.restore_states(envs, repeated)
        graph = CapturedActor(source, torch.zeros(n, DIM, device=core.DEVICE))
        base = graph(torch.as_tensor(norm(raw), device=core.DEVICE)).cpu().numpy()
        sensitivities = []
        for joint in range(MOTORS):
            core.restore_states(envs, repeated)
            action = base.copy()
            action[:len(rows), joint] -= 0.15
            action[len(rows):, joint] += 0.15
            action = action.clip(-1, 1)
            following, reward, term, trunc, _ = envs.step(action)
            if term.any() or trunc.any():
                raise RuntimeError("Unexpected motor-probe boundary")
            value = features(norm(following)) @ weight
            score = reward + HORIZON * value
            dx = action[len(rows):, joint] - action[:len(rows), joint]
            sensitivities.append((score[len(rows):] - score[:len(rows)]) / dx)
    finally:
        envs.close()
    return np.stack(sensitivities, -1)


def compile_field(raw, phases, sensitivities, path, scale):
    gain = np.empty((len(path), DIM, MOTORS))
    bias = np.empty((len(path), MOTORS))
    pooled_scale = np.maximum(np.quantile(np.abs(sensitivities), 0.8, axis=0), 0.05)
    target = (sensitivities / pooled_scale).clip(-2, 2)
    for k in range(len(path)):
        e = ((raw[phases == k] - path[k]) / scale).clip(-2, 2)
        y = target[phases == k]
        x = np.column_stack((np.ones(len(e)), e))
        reg = np.diag([0.2, *([1.5] * DIM)])
        fit = np.linalg.solve(x.T @ x + reg, x.T @ y)
        bias[k], gain[k] = fit[0], fit[1:]
    return bias, gain


class ValueField(torch.nn.Module):
    def __init__(self, source, path, scale, bias, gain, amplitude):
        super().__init__()
        self.source = source
        self.amplitude = amplitude
        for name, value in (("path", path), ("scale", scale), ("bias", bias), ("gain", gain)):
            self.register_buffer(name, torch.tensor(value, dtype=torch.float32, device=core.DEVICE))

    def forward(self, inputs):
        obs, raw = inputs.split(DIM, -1)
        base = self.source(obs)
        error = (raw[:, None] - self.path) / self.scale
        distance, phase = (error.square().sum(-1) - 0.85 * error[..., 8].square()).div(DIM).min(1)
        e = error.gather(1, phase[:, None, None].expand(-1, 1, DIM)).clamp(-2, 2)
        direction = (e @ self.gain[phase]).squeeze(1) + self.bias[phase]
        z = ((0.65**2 - distance) / (0.65**2 - 0.30**2)).clamp(0, 1)
        steady = ((raw[:, 8] - 7.5) / 1.5).clamp(0, 1)
        weight = z.square() * (3 - 2 * z) * steady
        action = (base + self.amplitude * weight[:, None] * direction.tanh()).clamp(-1, 1)
        return torch.cat((action, (weight > 0)[:, None], torch.zeros_like(weight[:, None]),
                          distance.sqrt()[:, None]), -1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("capture", type=Path)
    p.add_argument("--seed", type=int, default=611824)
    p.add_argument("--episodes", type=int, default=32)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    saved = json.loads(args.capture.read_text())
    if saved["sha256"] != ckpt.file_sha256:
        raise ValueError("Orbit checkpoint mismatch")
    trace = core.REPO / "benchmarks/weight_programming_sol61/baseline_1_mode.npz"
    weight, diagnostics = fit_value(trace)
    print("value", diagnostics, flush=True)
    orbit = saved["orbits"]["11.0"]
    path, scale = np.asarray(orbit["path"]), np.asarray(orbit["scale"])
    agent = core.build_agent(ckpt.model)
    ref = ConcentrationReference(agent.actor, 8).eval()
    source = Mode(ref)
    rows, phases, states, _ = collect(SimpleNamespace(actor=ref, action_low=agent.action_low,
                                                       action_scale=agent.action_scale), ckpt, path, scale)
    sensitivity = motor_response(source, ckpt, rows, states, weight)
    bias, gain = compile_field(states[:, 2:19], phases, sensitivity, path, scale)
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "episodes": args.episodes, "code_sha256": core.sha256(__file__),
              "capture_sha256": core.sha256(args.capture), "trace_sha256": core.sha256(trace),
              "value_fit": diagnostics, "value_weights": weight.tolist(),
              "program": {"path": path.tolist(), "scale": scale.tolist(), "bias": bias.tolist(),
                          "gain": gain.tolist()},
              "mean_response_by_phase": [sensitivity[phases == k].mean(0).tolist() for k in range(len(path))],
              "arms": {}}
    arms = [("source_c8_mode", Reference(ref, core.beta_mode), "mode", None),
            ("source_c8_mean", Reference(ref, core.beta_mean), "mean", None)]
    for amp in (0.03, 0.08, 0.16, -0.08):
        config = {"amplitude": amp}
        arms.append((f"value_a{amp:g}", ValueField(source, path, scale, bias, gain, amp), "mode", config))
    for name, actor, mode, config in arms:
        start = time.perf_counter()
        result = evaluate(actor, ckpt, args.episodes, args.seed)
        ret = result["return"]
        entry = {key: core.summarize(values) for key, values in result.items()}
        entry.update(seconds=time.perf_counter() - start, returns=ret.tolist(), fails=int((ret < 5000).sum()))
        if config:
            entry["correction_fraction"] = entry.pop("orbit_fraction")
            for rule in ("mode", "mean"):
                entry[f"paired_vs_source_c8_{rule}"] = core.paired(
                    ret, report["arms"][f"source_c8_{rule}"]["modes"][rule]["returns"])
        scalars = 13263 + (sum(v.numel() for v in actor.buffers()) + 1 if config else 0)
        report["arms"][name] = {"manifest": {"actor_scalars": scalars}, "config": config,
                                "modes": {mode: entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, name, mode, entry)
        print(name, entry["return"], entry.get("paired_vs_source_c8_mode"), flush=True)


if __name__ == "__main__":
    main()

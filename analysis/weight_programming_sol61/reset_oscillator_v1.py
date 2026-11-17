"""Build a reset-to-running controller from an independent torque oscillator.

A two-harmonic command wave gives each motor a continuous phase profile.
Native trajectory sensitivities adjust the profile from four ordinary resets.
A hip torque reflex supplies torso attitude feedback throughout the episode.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
import torch

from analysis.weight_programming_sol61.compiled import ConcentrationReference
from analysis.weight_programming_sol61.events import log_evaluation
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference, evaluate
from analysis.weight_space import core

PERIOD = 8
CALIBRATION = 615808
RESET_COUNT = 4
HORIZON = 88
DIMS = 30


def basis():
    phase = 2 * np.pi * np.arange(PERIOD) / PERIOD
    return np.column_stack((np.ones(PERIOD), np.sin(phase), np.cos(phase),
                            np.sin(2 * phase), np.cos(2 * phase)))


def initial():
    # Extend both limbs while their hips sweep backward. The opposite leg
    # unloads and folds during recovery, with half a cycle of separation.
    return np.array([[0, 0, 0, 0, 0, 0],
                     [0.65, -0.40, 0.30, -0.65, 0.40, -0.30],
                     [0, 0.28, -0.22, 0, -0.28, 0.22],
                     [0, 0, 0, 0, 0, 0],
                     [0, 0, 0, 0, 0, 0]], dtype=np.float64).ravel()


def tapes(points):
    return np.tanh(basis() @ points.reshape(-1, 5, 6))


def scores(envs, points, states):
    raw = core.restore_states(envs, states)
    command = np.repeat(tapes(points), RESET_COUNT, axis=0)
    return_sum = np.zeros(len(raw))
    for tick in range(HORIZON):
        action = command[:, tick % PERIOD].copy()
        reflex = 0.21 * raw[:, 1] + 0.032 * raw[:, 10]
        action[:, [0, 3]] += reflex[:, None]
        raw, reward, term, trunc, _ = envs.step(action.clip(-1, 1).astype(np.float32))
        if term.any() or trunc.any():
            raise RuntimeError("Unexpected oscillator calibration boundary")
        if tick >= 24:
            return_sum += reward - 0.3 * raw[:, 1]**2
    result = return_sum.reshape(-1, RESET_COUNT).mean(1) / (HORIZON - 24)
    return result


def solve():
    count = (2 * DIMS + 1) * RESET_COUNT
    envs = core.make_mujoco_vector_env("HalfCheetah-v4", count, backend="native", num_threads=2)
    try:
        envs.reset(seed=CALIBRATION)
        states = np.tile(core.capture_states(envs, np.arange(RESET_COUNT)), (2 * DIMS + 1, 1))
        start = initial()
        delta = np.eye(DIMS) * 0.015

        def local(point):
            grid = np.vstack((point, point + delta, point - delta))
            values = scores(envs, grid, states)
            penalty = 0.012 * (point @ point)
            gradient = (values[1:1 + DIMS] - values[1 + DIMS:]) / 0.03
            return penalty - values[0], 0.024 * point - gradient

        solution = minimize(local, start, jac=True, method="L-BFGS-B",
                            bounds=[(-2.0, 2.0)] * DIMS,
                            options={"maxiter": 14, "maxfun": 26, "maxls": 6})
        return solution.x, {"calibration_objective": -float(solution.fun),
                            "evaluations": int(solution.nfev), "iterations": int(solution.nit),
                            "status": str(solution.message)}
    finally:
        envs.close()


class Oscillator(torch.nn.Module):
    def __init__(self, tape):
        super().__init__()
        self.register_buffer("tape", torch.as_tensor(tape, dtype=torch.float32, device=core.DEVICE))
        self.register_buffer("phase", torch.zeros(1, dtype=torch.long, device=core.DEVICE))
        self.register_buffer("hips", torch.tensor([1, 0, 0, 1, 0, 0], dtype=torch.float32,
                                                   device=core.DEVICE))

    def reset(self):
        self.phase.zero_()

    def forward(self, inputs):
        raw = inputs[:, 17:]
        reflex = (0.21 * raw[:, 1] + 0.032 * raw[:, 10])[:, None]
        action = (self.tape[self.phase] + reflex * self.hips).clamp(-1, 1)
        self.phase.copy_((self.phase + 1) % PERIOD)
        return torch.cat((action, torch.zeros_like(raw[:, :3])), dim=1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=615840)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    points, fit = solve()
    print(fit, flush=True)
    # Load the frozen policy only after the independent program is fixed.
    ckpt = core.load_control()
    source = ConcentrationReference(core.build_agent(ckpt.model).actor, 8)
    n = 64
    report = {"seed": args.seed, "episodes": n, "calibration_seed": CALIBRATION,
              "code_sha256": core.sha256(__file__), "source_sha256": ckpt.file_sha256,
              "fit": fit, "period": PERIOD, "tape": tapes(points)[0].tolist(), "arms": {}}
    arms = (("source_mean", "mean", Reference(source, core.beta_mean), 13263),
            ("source_mode", "mode", Reference(source, core.beta_mode), 13263),
            ("analytic_oscillator", "mean", Oscillator(tapes(initial())[0]), 48),
            ("dynamics_oscillator", "mean", Oscillator(tapes(points)[0]), 48))
    for name, mode, actor, size in arms:
        start = time.perf_counter()
        result = evaluate(actor, ckpt, n, args.seed)
        returns = result["return"]
        entry = {key: core.summarize(value) for key, value in result.items()}
        entry.update(returns=returns.tolist(), seconds=time.perf_counter() - start,
                     fails=int((returns < 5000).sum()))
        report["arms"][name] = {"manifest": {"actor_scalars": size}, "modes": {mode: entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, name, mode, entry)
        print(name, entry["return"], flush=True)


if __name__ == "__main__":
    main()

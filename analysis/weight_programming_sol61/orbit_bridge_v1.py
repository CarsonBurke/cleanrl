"""Test six-command acquisition bridges from naturally reached source states.

Offline shooting observes full simulator state. A solved tape is an
acquisition feasibility witness, not a deployable reset policy.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.optimize import least_squares
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.compiled import ConcentrationReference
from analysis.weight_programming_sol61.periodic_lqr_v1 import (
    DIM, MOTORS, TICKS, perturbations, shoot,
)
from analysis.weight_space import core

BRANCHES = 10
HORIZON = 240


def collect(agent, ckpt, path, scale, seed):
    states = [None] * BRANCHES
    best = np.full(BRANCHES, np.inf)
    phases = np.zeros(BRANCHES, np.int64)
    steps = np.zeros(BRANCHES, np.int64)

    def inspect(t, envs):
        if not 80 <= t < 800:
            return
        error = (envs.observations[:, None] - path) / scale
        distance = np.sqrt(np.square(error).mean(-1))
        phase = distance.argmin(1)
        selected = distance[np.arange(len(distance)), phase]
        improved = np.flatnonzero(selected < best)
        if len(improved):
            for row, state in zip(improved, core.capture_states(envs, improved)):
                states[row] = state
                phases[row] = phase[row]
                steps[row] = t
                best[row] = selected[row]

    baseline = core.rollout(agent, ckpt, episodes=BRANCHES, mode="mode", seed=seed, on_step=inspect)
    return np.asarray(states), phases, steps, best, baseline["return"]


def finish(envs, states, phases, tape, path, nominal, scale, gain):
    n = len(tape)
    raw = core.restore_states(envs, states)
    device = core.DEVICE
    path_t = torch.as_tensor(path, device=device, dtype=torch.float32)
    nominal_t = torch.as_tensor(nominal, device=device, dtype=torch.float32)
    scale_t = torch.as_tensor(scale, device=device, dtype=torch.float32)
    gain_t = torch.as_tensor(gain, device=device, dtype=torch.float32)
    phase_t = torch.as_tensor(phases, device=device)
    returns = np.zeros(n)
    successor_distance = None
    for step in range(TICKS + HORIZON):
        phase = (phase_t + step) % TICKS
        if step < TICKS:
            action = tape[:, step]
        else:
            obs = torch.as_tensor(raw, device=device, dtype=torch.float32)
            error = (obs - path_t[phase]) / scale_t
            if step == TICKS:
                successor_distance = error.square().mean(-1).sqrt().cpu().numpy().tolist()
            correction = torch.bmm(gain_t[phase], error[..., None]).squeeze(-1)
            action = (nominal_t[phase] - correction.clamp(-0.45, 0.45)).clamp(-1, 1).cpu().numpy()
        raw, reward, term, trunc, _ = envs.step(action)
        if term.any() or trunc.any():
            raise RuntimeError("Unexpected bridge boundary")
        returns += reward
    return returns / (TICKS + HORIZON), successor_distance


def solve(envs, state, phase, path, nominal, scale):
    tape = np.roll(nominal, -phase, axis=0)
    target = path[phase]
    start = tape.flatten()
    upper = np.ones_like(start)
    n = 2 * len(start)

    def residual(points):
        commands = points.reshape(-1, TICKS, MOTORS)
        defect, ret, states, _ = shoot(envs, state, np.zeros((n, DIM)), scale, commands)
        terminal = states[0] + defect * scale
        return np.column_stack(((terminal - target) / scale, 0.04 * (points - start),
                                0.12 * np.maximum(10.0 - ret, 0)))

    def fun(point):
        return residual(np.repeat(point[None], n, axis=0))[0]

    def jac(point):
        perturbed, delta = perturbations(point, -upper, upper)
        plus, minus = np.split(residual(perturbed), 2)
        return ((plus - minus) / delta[:, None]).T

    result = least_squares(fun, start, jac=jac, bounds=(-upper, upper),
                           max_nfev=20, ftol=1e-4, xtol=1e-4, gtol=1e-4)
    return tape, result.x.reshape(TICKS, MOTORS), int(result.nfev)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--seed", type=int, default=610864)
    args = parser.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    saved = json.loads(args.capture.read_text())
    if saved["sha256"] != ckpt.file_sha256:
        raise ValueError("Orbit checkpoint mismatch")
    orbit = saved["orbits"]["12.4"]
    path, nominal, scale = (np.asarray(orbit[key]) for key in ("path", "tape", "scale"))
    gain = np.asarray(orbit["controllers"]["0.5"]["gain"])
    source = core.build_agent(ckpt.model)
    agent = SimpleNamespace(actor=ConcentrationReference(source.actor, 8),
                            action_low=source.action_low, action_scale=source.action_scale)
    states, phases, steps, distance, baseline = collect(agent, ckpt, path, scale, args.seed)
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "capture_sha256": core.sha256(args.capture), "code_sha256": core.sha256(__file__),
              "source_reset_returns": baseline.tolist(), "source_steps": steps.tolist(),
              "source_orbit_rms": distance.tolist(), "phases": phases.tolist(), "branches": []}
    reference = core.branch_rollout(agent, ckpt, states, np.arange(BRANCHES),
                                   steps=TICKS + HORIZON, mode="mode", seed=args.seed)
    report["source_branch_return_per_step"] = (reference["return"] / (TICKS + HORIZON)).tolist()
    envs = core.make_mujoco_vector_env("HalfCheetah-v4", 2 * TICKS * MOTORS, backend="native", num_threads=2)
    try:
        envs.reset(seed=args.seed)
        original, fitted = [], []
        for i, (state, phase) in enumerate(zip(states, phases)):
            tape, solution, evaluations = solve(envs, state, phase, path, nominal, scale)
            original.append(tape)
            fitted.append(solution)
            report["branches"].append({"row": i, "state": state.tolist(), "tape": solution.tolist(),
                                       "evaluations": evaluations})
            core.write_json(args.output, report)
            print(f"solved row={i} distance={distance[i]:.3f} phase={phase} evals={evaluations}", flush=True)
    finally:
        envs.close()

    envs = core.make_mujoco_vector_env("HalfCheetah-v4", BRANCHES, backend="native", num_threads=2)
    try:
        envs.reset(seed=args.seed)
        for name, tape in (("nominal_tape", original), ("shot_bridge", fitted)):
            ret, defect = finish(envs, states, phases, np.asarray(tape), path, nominal, scale, gain)
            report[name] = {"return_per_step": ret.tolist(), "entry_defect": defect}
            print(name, core.summarize(ret), defect, flush=True)
    finally:
        envs.close()
    run = core.REPO / "runs" / f"HalfCheetah-v4__weight_programming_sol61_bridge_diagnostic__1__{int(time.time())}"
    report["tensorboard_run"] = str(run)
    core.write_json(args.output, report)
    with SummaryWriter(str(run)) as writer:
        writer.add_text("protocol/x_axis", "Each step is a matched state from a natural rollout. No full-reset return is recorded here.", 0)
        for index, source_return in enumerate(report["source_branch_return_per_step"]):
            writer.add_scalar("diagnostics/source/return_per_step", source_return, index)
            for name in ("nominal_tape", "shot_bridge"):
                for key, values in report[name].items():
                    writer.add_scalar(f"diagnostics/{name}/{key}", values[index], index)


if __name__ == "__main__":
    main()

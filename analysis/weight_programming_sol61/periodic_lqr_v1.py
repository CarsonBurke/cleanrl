"""Solve a fast periodic orbit and stabilize its transverse errors.

The native MuJoCo cycle map supplies finite-difference derivatives. Direct
shooting adjusts the initial state and bounded command tape together. A
periodic Riccati sweep programs a phase-indexed linear feedback controller.
This evaluates captured-state branches, separate from the reset benchmark.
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
from analysis.weight_space import core

DIM = 17
MOTORS = 6
STATE_COLUMNS = np.arange(2, 19)
TICKS = 6
VARIABLES = DIM + TICKS * MOTORS
EPSILON = 2e-4


def perturbations(point, lower, upper):
    diagonal = np.eye(len(point)) * EPSILON
    plus = np.minimum(point + diagonal, upper)
    minus = np.maximum(point - diagonal, lower)
    return np.concatenate((plus, minus)), (plus - minus).diagonal()


def shoot(envs, anchor, offset, scale, tape):
    states = np.repeat(anchor[None], len(offset), axis=0)
    states[:, STATE_COLUMNS] += offset * scale
    initial = raw = core.restore_states(envs, states)
    if not np.array_equal(initial, states[:, STATE_COLUMNS]):
        raise RuntimeError("Unexpected MuJoCo integration state layout")
    returns = np.zeros(len(states))
    path, physics = [], []
    for action in tape.transpose(1, 0, 2):
        path.append(raw.copy())
        physics.append(core.capture_states(envs, [0])[0])
        raw, reward, terminated, truncated, _ = envs.step(action)
        if terminated.any() or truncated.any():
            raise RuntimeError("Unexpected orbit evaluation boundary")
        returns += reward
    return (raw - initial) / scale, returns / tape.shape[1], np.stack(path), np.stack(physics)


def optimize(ckpt, anchor, row, tape, targets, *, action_limit=1.0, max_nfev=28, speed_weight=0.65):
    n = 2 * VARIABLES
    scale = np.sqrt(ckpt.obs_variances[row] + core.OBS_EPS)
    envs = core.make_mujoco_vector_env("HalfCheetah-v4", n, backend="native", num_threads=2)
    x0 = np.r_[np.zeros(DIM), tape.ravel().clip(-action_limit, action_limit)]
    lower = np.r_[np.full(DIM, -1.25), np.full(tape.size, -action_limit)]
    upper = -lower
    history = []

    def residual(points, target):
        offsets = points[:, :DIM]
        commands = points[:, DIM:].reshape(-1, TICKS, MOTORS)
        defect, returns, _, _ = shoot(envs, anchor, offsets, scale, commands)
        return np.column_stack((defect, (returns - target) * speed_weight,
                                0.025 * offsets, 0.045 * (points[:, DIM:] - x0[DIM:])))

    try:
        envs.reset(seed=610752)
        point = x0
        for target in targets:
            def fun(candidate):
                return residual(np.repeat(candidate[None], n, axis=0), target)[0]

            def jac(candidate):
                candidates, delta = perturbations(candidate, lower, upper)
                plus, minus = np.split(residual(candidates, target), 2)
                return ((plus - minus) / delta[:, None]).T

            solution = least_squares(fun, point, jac=jac, bounds=(lower, upper), max_nfev=max_nfev,
                                     ftol=2e-5, xtol=2e-5, gtol=2e-5)
            point = solution.x
            defect, returns, _, _ = shoot(
                envs, anchor, np.repeat(point[None, :DIM], n, axis=0), scale,
                np.repeat(point[None, DIM:].reshape(1, TICKS, MOTORS), n, axis=0))
            result = {"target": target, "actual_return_per_step": float(returns[0]),
                      "defect_rms": float(np.sqrt(np.mean(defect[0]**2))),
                      "evaluations": solution.nfev, "status": solution.status,
                      "point": point.tolist()}
            history.append(result)
            print("orbit", target, result["actual_return_per_step"], result["defect_rms"],
                  solution.nfev, flush=True)
        best = min(history, key=lambda e: e["defect_rms"] - 0.15 * e["actual_return_per_step"])
        point = np.asarray(best["point"])
        commands = point[DIM:].reshape(TICKS, MOTORS)
        _, _, path, physics = shoot(
            envs, anchor, np.repeat(point[None, :DIM], n, axis=0), scale,
            np.repeat(commands[None], n, axis=0))
    finally:
        envs.close()
    return path[:, 0], physics, commands, scale, history


def linearize(physics, commands, scale):
    width = DIM + MOTORS
    envs = core.make_mujoco_vector_env("HalfCheetah-v4", 2 * width, backend="native", num_threads=2)
    a, b = [], []
    try:
        envs.reset(seed=610752)
        for state, command in zip(physics, commands):
            point = np.r_[np.zeros(DIM), command]
            upper = np.r_[np.ones(DIM), np.ones(MOTORS)]
            points, delta = perturbations(point, -upper, upper)
            offsets = points[:, :DIM]
            tape = points[:, None, DIM:]
            defect, _, _, _ = shoot(envs, state, offsets, scale, tape)
            # shoot returns terminal-minus-initial. Restore the initial perturbation.
            plus, minus = np.split(defect + offsets, 2)
            derivative = ((plus - minus) / delta[:, None]).T
            a.append(derivative[:, :DIM])
            b.append(derivative[:, DIM:])
    finally:
        envs.close()
    return np.asarray(a), np.asarray(b)


def periodic_gains(a, b, control_cost):
    q = np.eye(DIM)
    r = np.eye(MOTORS) * control_cost
    gains = np.empty((len(a), MOTORS, DIM))
    p = q.copy()
    for _ in range(60):
        for i in reversed(range(len(a))):
            ap, bp = a[i], b[i]
            gain = np.linalg.solve(r + bp.T @ p @ bp, bp.T @ p @ ap)
            closed = ap - bp @ gain
            p = q + gain.T @ r @ gain + closed.T @ p @ closed
            gains[i] = gain
    return gains


def validate(physics, path, commands, scale, gain_sets):
    branches = 12
    names = list(gain_sets)
    n = len(names) * branches
    envs = core.make_mujoco_vector_env("HalfCheetah-v4", n, backend="native", num_threads=2)
    try:
        envs.reset(seed=610752)
        start = np.repeat(physics[:1], n, axis=0)
        noise = np.random.default_rng(61).standard_normal((branches, DIM))
        noise *= np.r_[0, np.repeat(0.025, 5), np.repeat(0.10, 6)][:, None]
        start[:, STATE_COLUMNS] += np.tile(noise, (len(names), 1)) * scale
        raw = core.restore_states(envs, start)
        gains = np.repeat(np.stack(list(gain_sets.values())), branches, axis=0)
        rewards = np.zeros(n)
        defect_sum = np.zeros(n)
        checkpoints = {}
        for step in range(384):
            phase = step % TICKS
            deviation = (raw - path[phase]) / scale
            defect_sum += np.sqrt(np.square(deviation).mean(1))
            correction = np.einsum("nai,ni->na", gains[:, phase], deviation)
            action = (commands[phase] - correction.clip(-0.45, 0.45)).clip(-1, 1).astype(np.float32)
            raw, reward, term, trunc, _ = envs.step(action)
            if term.any() or trunc.any():
                raise RuntimeError("Unexpected orbit validation boundary")
            rewards += reward
            if step + 1 in (24, 120, 384):
                checkpoints[step + 1] = {
                    name: {"return_per_step": (rewards[i*branches:(i+1)*branches] / (step+1)).tolist(),
                           "defect_rms_avg": (defect_sum[i*branches:(i+1)*branches] / (step+1)).tolist()}
                    for i, name in enumerate(names)}
    finally:
        envs.close()
    return checkpoints


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("tape_report", type=Path)
    args = parser.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    saved = json.loads(args.tape_report.read_text())
    if saved["sha256"] != ckpt.file_sha256:
        raise ValueError("Tape checkpoint mismatch")
    source = core.build_agent(ckpt.model)
    agent = SimpleNamespace(actor=ConcentrationReference(source.actor, 8),
                            action_low=source.action_low, action_scale=source.action_scale)
    selected = [entry for entry in saved["anchors"] if entry["period"] == TICKS]
    entry = max(selected, key=lambda e: e["open_loop_replay"]["4"]["shot_return_per_step"])
    row, tick = entry["row"], entry["time"]
    states = []

    def capture(t, envs):
        if t == tick:
            states.extend(core.capture_states(envs, [row]))

    core.rollout(agent, ckpt, episodes=6, seed=saved["source_seed"], mode="mode", on_step=capture)
    path, physics, commands, scale, history = optimize(
        ckpt, states[0], row, np.asarray(entry["tape"]), (11.0, 11.7, 12.4))
    a, b = linearize(physics, commands, scale)
    gains = {"open_loop": np.zeros((TICKS, MOTORS, DIM))}
    for cost in (0.5, 3.0, 18.0):
        gains[f"lqr_{cost:g}"] = periodic_gains(a, b, cost)
    branches = validate(physics, path, commands, scale, gains)
    run = core.REPO / "runs" / f"HalfCheetah-v4__weight_programming_sol61_lqr_diagnostic__1__{int(time.time())}"
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "code_sha256": core.sha256(__file__),
              "tape_report_sha256": core.sha256(args.tape_report), "tensorboard_run": str(run),
              "source_row": row, "source_tick": tick, "optimization": history,
              "path": path.tolist(), "physics": physics.tolist(), "commands": commands.tolist(),
              "scale": scale.tolist(), "gains": {key: value.tolist() for key, value in gains.items()},
              "branches": branches}
    core.write_json(args.output, report)
    with SummaryWriter(str(run)) as writer:
        writer.add_text("protocol/x_axis", "Branch horizon in control decisions from a synthesized orbit. These are not reset returns.", 0)
        for length, trials in branches.items():
            for name, values in trials.items():
                returns = np.asarray(values["return_per_step"])
                print(length, name, core.summarize(returns), flush=True)
                writer.add_scalar(f"diagnostics/{name}/return_per_step", returns.mean(), length)
                writer.add_scalar(f"diagnostics/{name}/defect_rms", np.mean(values["defect_rms_avg"]), length)


if __name__ == "__main__":
    main()

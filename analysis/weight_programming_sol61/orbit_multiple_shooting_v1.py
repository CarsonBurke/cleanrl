"""Test whether a longer transition can reach the fast periodic orbit.

Three short shooting segments share intermediate physical states. A structured
finite-difference Jacobian fits the continuity constraints. The fitted tape is
then replayed without any intermediate state restore before orbit feedback.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import least_squares
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.graph import CapturedActor
from analysis.weight_programming_sol61.orbit_box_feedback_v1 import BoxFeedback
from analysis.weight_programming_sol61.periodic_lqr_v1 import (
    DIM, MOTORS, STATE_COLUMNS, TICKS, perturbations, shoot,
)
from analysis.weight_space import core

SEGMENTS = 3
ACTIONS = TICKS * MOTORS
STATE_VARS = (SEGMENTS - 1) * DIM
VARIABLES = STATE_VARS + SEGMENTS * ACTIONS


def solve(envs, state, nominal_state, tape, first_plan, scale):
    limit = np.r_[np.full(STATE_VARS, 1.25), np.ones(SEGMENTS * ACTIONS)]
    initial = np.r_[np.zeros(STATE_VARS), first_plan.ravel(), np.tile(tape.ravel(), SEGMENTS - 1)]
    nominal_raw = nominal_state[STATE_COLUMNS]
    nominal_commands = np.tile(tape.ravel(), SEGMENTS)
    seeds = (state, nominal_state, nominal_state)
    local_limit = np.r_[np.full(DIM, 1.25), np.ones(ACTIONS)]
    local_size = len(local_limit)
    n = 2 * local_size
    diagonal = np.eye(VARIABLES)
    controls_penalty = 0.025
    states_penalty = 0.01

    def local_indices(segment):
        state_cols = np.arange((segment - 1) * DIM, segment * DIM) if segment else np.empty(0, np.int64)
        start = STATE_VARS + segment * ACTIONS
        return state_cols, np.arange(start, start + ACTIONS)

    def endpoint(segment, points):
        offsets = points[:, :DIM]
        commands = points[:, DIM:].reshape(n, TICKS, MOTORS)
        defect, _, _, _ = shoot(envs, seeds[segment], offsets, scale, commands)
        return defect + offsets + (seeds[segment][STATE_COLUMNS] - nominal_raw) / scale

    def local_point(candidate, segment):
        state_cols, command_cols = local_indices(segment)
        start = candidate[state_cols] if segment else np.zeros(DIM)
        return np.r_[start, candidate[command_cols]]

    def fun(candidate):
        ends = [endpoint(i, np.repeat(local_point(candidate, i)[None], n, axis=0))[0]
                for i in range(SEGMENTS)]
        desired = np.r_[candidate[:STATE_VARS], np.zeros(DIM)].reshape(SEGMENTS, DIM)
        return np.r_[(np.asarray(ends) - desired).ravel(), states_penalty * candidate[:STATE_VARS],
                     controls_penalty * (candidate[STATE_VARS:] - nominal_commands)]

    def jac(candidate):
        matrix = np.zeros((SEGMENTS * DIM + VARIABLES, VARIABLES))
        for i in range(SEGMENTS):
            points, delta = perturbations(local_point(candidate, i), -local_limit, local_limit)
            plus, minus = np.split(endpoint(i, points), 2)
            block = ((plus - minus) / delta[:, None]).T
            start = i * DIM
            rows = slice(start, start + DIM)
            state_cols, command_cols = local_indices(i)
            matrix[rows, command_cols] = block[:, DIM:]
            if i:
                matrix[rows, state_cols] = block[:, :DIM]
            if i < SEGMENTS - 1:
                matrix[rows, start:start + DIM] -= np.eye(DIM)
        regularization = np.r_[np.full(STATE_VARS, states_penalty),
                               np.full(SEGMENTS * ACTIONS, controls_penalty)]
        matrix[SEGMENTS * DIM:] = diagonal * regularization[:, None]
        return matrix

    solution = least_squares(fun, initial, jac=jac, bounds=(-limit, limit), max_nfev=35,
                             ftol=2e-5, xtol=2e-5, gtol=2e-5)
    defects = solution.fun[:SEGMENTS * DIM].reshape(SEGMENTS, DIM)
    return {"tape": solution.x[STATE_VARS:].reshape(-1, MOTORS).tolist(),
            "segment_rms": np.sqrt(np.square(defects).mean(1)).tolist(),
            "evaluations": solution.nfev, "status": solution.status}


@torch.no_grad()
def replay(orbit, states, phases, tapes, control, horizon):
    n, bridge_steps, _ = tapes.shape
    envs = core.make_mujoco_vector_env("HalfCheetah-v4", n, backend="native", num_threads=2)
    path, scale = np.asarray(orbit["path"]), np.asarray(orbit["scale"])
    try:
        envs.reset(seed=610992)
        raw = core.restore_states(envs, states)
        ret = np.zeros(n)
        for action in tapes.transpose(1, 0, 2):
            raw, reward, term, trunc, _ = envs.step(action)
            ret += reward
            if term.any() or trunc.any():
                raise RuntimeError("Unexpected bridge boundary")
        defect = np.sqrt(np.square((raw - path[phases]) / scale).mean(-1))
        actor = BoxFeedback(orbit, [control] * n, phases, projected=False)
        obs = torch.as_tensor(raw, dtype=torch.float32, device=core.DEVICE)
        graph = CapturedActor(actor, obs)
        actor.phase.copy_(torch.as_tensor(phases, device=core.DEVICE))
        after = np.zeros(n)
        for _ in range(horizon):
            action = graph(torch.as_tensor(raw, dtype=torch.float32, device=core.DEVICE)).cpu().numpy()
            raw, reward, term, trunc, _ = envs.step(action)
            if term.any() or trunc.any():
                raise RuntimeError("Unexpected replay boundary")
            after += reward
    finally:
        envs.close()
    return {"entry_rms": defect.tolist(), "bridge_return_per_step": (ret / bridge_steps).tolist(),
            "tracking_return_per_step": (after / horizon).tolist()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("capture", type=Path)
    p.add_argument("bridge", type=Path)
    p.add_argument("feedback", type=Path)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    capture = json.loads(args.capture.read_text())
    bridge = json.loads(args.bridge.read_text())
    feedback = json.loads(args.feedback.read_text())
    if (bridge["capture_sha256"] != core.sha256(args.capture)
            or feedback["bridge_sha256"] != core.sha256(args.bridge)):
        raise ValueError("Mismatched orbit artifacts")
    orbit = capture["orbits"]["12.4"]
    scale = np.asarray(orbit["scale"])
    physics = np.asarray(orbit["physics"])
    nominal_tape = np.asarray(orbit["tape"])
    # Pick from natural states that had the smallest observed state error.
    rows = np.argsort(bridge["source_orbit_rms"])[:5]
    phases = np.asarray(bridge["phases"])[rows]
    states = np.asarray([bridge["branches"][row]["state"] for row in rows])
    envs = core.make_mujoco_vector_env("HalfCheetah-v4", 2 * (DIM + ACTIONS),
                                     backend="native", num_threads=2)
    report = {"code_sha256": core.sha256(__file__), "capture_sha256": core.sha256(args.capture),
              "bridge_sha256": core.sha256(args.bridge), "feedback_sha256": core.sha256(args.feedback),
              "rows": rows.tolist(), "solutions": []}
    try:
        envs.reset(seed=610992)
        for row, phase, state in zip(rows, phases, states):
            tape = np.roll(nominal_tape, -phase, axis=0)
            first_plan = np.asarray(bridge["branches"][row]["tape"])
            solution = solve(envs, state, physics[phase], tape, first_plan, scale)
            report["solutions"].append(solution)
            core.write_json(args.output, report)
            print("bridge row", int(row), solution["segment_rms"], solution["evaluations"], flush=True)
    finally:
        envs.close()
    tapes = np.asarray([solution["tape"] for solution in report["solutions"]])
    control = feedback["controllers"]["exact_r0.5"]
    result = replay(orbit, states, phases, tapes, control, horizon=240)
    run = core.REPO / "runs" / f"HalfCheetah-v4__weight_programming_sol61_multishoot_diagnostic__1__{int(time.time())}"
    report["replay"] = result
    report["tensorboard_run"] = str(run)
    core.write_json(args.output, report)
    print(result, flush=True)
    with SummaryWriter(str(run)) as writer:
        writer.add_text("protocol/x_axis", "Each step is a natural source state with a fitted 18-command bridge.", 0)
        for key, values in result.items():
            for i, value in enumerate(values):
                writer.add_scalar(f"diagnostics/{key}", value, i)


if __name__ == "__main__":
    main()

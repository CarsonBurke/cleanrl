"""Solve a finite handoff between the two measured closed-loop gaits."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
import torch
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.events import ROOT
from analysis.weight_programming_sol61.orbit_contact_boundary_v1 import restore_realized
from analysis.weight_programming_sol61.orbit_reserve_ramp_v1 import branch
from analysis.weight_space import core


def solve(base, start, goal, scale, origin, destination, phase, steps):
    import mujoco

    commands = np.stack([np.interp(np.arange(steps), [0, steps - 1], [0, 1])] * 6, axis=1)
    indices = (phase + np.arange(steps)) % len(destination)
    seed = (1 - commands) * origin[indices] + commands * destination[indices]

    def rollout(tape, capture=False):
        core.control.set_integration_state(base, start)
        mujoco.mj_forward(base.model, base.data)
        core.control.set_integration_state(base, start)
        physics = []
        for action in tape:
            if capture:
                physics.append(core.control.integration_state(base))
            base.data.ctrl[:] = action
            mujoco.mj_step(base.model, base.data, nstep=base.frame_skip)
        return base._get_obs().copy(), physics, core.control.integration_state(base)

    def fun(flat):
        final, _, _ = rollout(flat.reshape(steps, 6))
        return np.r_[(final - goal) / scale, 0.015 * (flat - seed.ravel())]

    fit = least_squares(fun, seed.ravel(), bounds=(-1.0, 1.0),
                        max_nfev=22, diff_step=2e-4, ftol=2e-5, xtol=2e-5,
                        tr_solver="lsmr")
    tape = fit.x.reshape(steps, 6)
    final, physics, end = rollout(tape, True)
    return tape, np.asarray(physics), end, float(np.sqrt(np.square((final - goal) / scale).mean())), fit.nfev


def main():
    import gymnasium

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("bridge", type=Path)
    p.add_argument("ladder", type=Path)
    p.add_argument("reserve", type=Path)
    args = p.parse_args()
    bridge = json.loads(args.bridge.read_text())
    ladder = json.loads(args.ladder.read_text())
    if (bridge["ladder_sha256"] != core.sha256(args.ladder)
            or ladder["reserve_sha256"] != core.sha256(args.reserve)):
        raise ValueError("Transition lineage mismatch")
    core.configure()
    torch.set_num_threads(1)
    reserve = json.loads(args.reserve.read_text())
    initial = np.asarray(reserve["programs"]["0.85"]["orbit"]["physics"][0])
    stable = restore_realized(ladder, initial)
    origin = np.asarray(stable["tape"] * 2)
    destination = np.asarray(bridge["realized"]["tape"])
    path = np.asarray(bridge["realized"]["path"])
    scale = np.asarray(bridge["realized"]["scale"])
    error = (np.asarray(stable["path"] * 2) - path) / scale
    phase = int(np.argmin(np.square(error).mean(1)))
    start = np.asarray(stable["physics"][phase % 6])
    bank = {key: [value[-1], value[-1]] if key != "scale" else value
            for key, value in bridge["bank"].items()}
    run = ROOT / "runs" / f"HalfCheetah-v4__weight_programming_sol61_subharmonic_shuttle__1__{int(time.time())}"
    report = dict(bridge_sha256=core.sha256(args.bridge), code_sha256=core.sha256(__file__),
                  tensorboard_run=str(run), phase=phase, trials=[])
    env = gymnasium.make("HalfCheetah-v4")
    try:
        with SummaryWriter(str(run)) as writer:
            writer.add_text("protocol/x_axis", "One candidate transition from the established gait.", 0)
            for i, steps in enumerate((12, 24)):
                before = time.perf_counter()
                tape, states, end, rms, evaluations = solve(
                    env.unwrapped, start, path[phase], scale, origin, destination, phase, steps)
                elapsed = time.perf_counter() - before
                hold = branch(bank, end[None], np.array([phase]), 0.0)
                late = hold["late_return_per_step"][0]
                report["trials"].append(dict(steps=steps, rms=rms, late=late, evaluations=evaluations,
                                             solve_seconds=elapsed, tape=tape.tolist(), physics=states.tolist(),
                                             terminal=end.tolist()))
                core.write_json(args.output, report)
                writer.add_scalar("diagnostics/terminal_rms", rms, i)
                writer.add_scalar("diagnostics/late_return", late, i)
                writer.flush()
                print(steps, "rms", rms, "late", late, "solve_seconds", elapsed, flush=True)
                if late > 13.5 and rms < 0.025:
                    break
    finally:
        env.close()


if __name__ == "__main__":
    main()

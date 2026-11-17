"""Polish the collocated bridge through its actual feedback-controlled dynamics."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import gymnasium
import mujoco
import numpy as np
from scipy.optimize import least_squares
import torch
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.events import ROOT
from analysis.weight_programming_sol61.orbit_shuttle_collocation_v1 import verify
from analysis.weight_space import core


def polish(base, physical, path, tape, gain, scale, goal):
    steps = len(tape)
    start = physical[0]
    nominal = tape.ravel()
    width = nominal.size
    shifts = np.eye(width) * 0.002

    def residual(flat):
        core.control.set_integration_state(base, start)
        mujoco.mj_forward(base.model, base.data)
        core.control.set_integration_state(base, start)
        for t, command in enumerate(flat.reshape(steps, 6)):
            error = (base._get_obs() - path[t]) / scale
            delta = (gain[t] @ error).clip(-0.45, 0.45)
            base.data.ctrl[:] = (command - delta).clip(-1, 1)
            mujoco.mj_step(base.model, base.data, nstep=base.frame_skip)
        return np.r_[(base._get_obs() - goal) / scale, 0.012 * (flat - nominal)]

    def jacobian(flat):
        baseline = residual(flat)
        out = np.empty((len(baseline), width))
        for k, step in enumerate(shifts):
            direction = -1 if flat[k] >= 0 else 1
            out[:, k] = (residual(flat + direction * step) - baseline) / (direction * 0.002)
        return out

    before = residual(nominal)
    fit = least_squares(residual, nominal, jac=jacobian, bounds=(-1.0, 1.0),
                        max_nfev=28, ftol=2e-6, xtol=2e-6, gtol=2e-6,
                        tr_solver="lsmr")
    return fit.x.reshape(steps, 6), np.linalg.norm(before[:17]) / np.sqrt(17), fit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("bridge", type=Path)
    p.add_argument("collocation", type=Path)
    args = p.parse_args()
    bridge = json.loads(args.bridge.read_text())
    collocation = json.loads(args.collocation.read_text())
    if collocation["bridge_sha256"] != core.sha256(args.bridge):
        raise ValueError("Transfer lineage mismatch")
    core.configure()
    torch.set_num_threads(1)
    bank = {key: [value[-1], value[-1]] if key != "scale" else value
            for key, value in bridge["bank"].items()}
    phase = collocation["phase"]
    scale = np.asarray(bank["scale"])
    goal = np.asarray(bank["path"][0][phase])
    trial = min(collocation["trials"], key=lambda x: x["terminal_rms"][0])
    physical, path, tape, gain = (np.asarray(trial[key]) for key in ("physics", "path", "tape", "gain"))
    env = gymnasium.make("HalfCheetah-v4")
    try:
        before = time.perf_counter()
        commands, rms_before, fit = polish(env.unwrapped, physical, path, tape, gain, scale, goal)
        solve_ms = (time.perf_counter() - before) * 1000
    finally:
        env.close()
    terminal, hold = verify(physical, path, commands, scale, gain, bank, phase)
    run = ROOT / "runs" / f"HalfCheetah-v4__weight_programming_sol61_shuttle_polish__1__{int(time.time())}"
    report = dict(code_sha256=core.sha256(__file__), bridge_sha256=core.sha256(args.bridge),
                  collocation_sha256=core.sha256(args.collocation), tensorboard_run=str(run), phase=phase,
                  original_rms=rms_before, terminal_rms=terminal, hold=hold, solve_ms=solve_ms,
                  evaluations=int(fit.nfev), path=path.tolist(), physics=physical.tolist(),
                  tape=commands.tolist(), gain=gain.tolist())
    core.write_json(args.output, report)
    with SummaryWriter(str(run)) as writer:
        writer.add_scalar("diagnostics/terminal_rms_original", rms_before, 0)
        writer.add_scalar("diagnostics/terminal_rms_polished", terminal[0], 0)
        for i, late in enumerate(hold["late_return_per_step"]):
            writer.add_scalar("diagnostics/late_return", late, i)
    print("terminal RMS", terminal, "late", hold["late_return_per_step"], "solve ms", solve_ms, flush=True)


if __name__ == "__main__":
    main()

"""Constrain both ends of a finite gait transfer using native transition maps."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import diags, lil_matrix
import torch
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.events import ROOT
from analysis.weight_programming_sol61.orbit_contact_boundary_v1 import restore_realized
from analysis.weight_programming_sol61.orbit_free_shoot_v1 import Shooting
from analysis.weight_programming_sol61.orbit_reserve_ramp_v1 import branch
from analysis.weight_programming_sol61.periodic_lqr_v1 import DIM, linearize
from analysis.weight_space import core


class Transfer(Shooting):
    def __init__(self, seed, goal):
        super().__init__(seed, len(seed["path"]))
        self.goal = goal
        self.speed_weight = 0.0
        self.shape_prior = 0.004
        self.control_prior = 0.012
        self.lower[0, :DIM] = -1e-9
        self.upper[0, :DIM] = 1e-9

    def fun(self, vector, target):
        residual = super().fun(vector, target)
        end = slice((self.n - 1) * DIM, self.n * DIM)
        residual[end] += (self.seed[0] - self.goal) / self.scale + vector[:DIM]
        residual[end] *= 2
        return residual

    def jac(self, vector, target):
        jacobian = super().jac(vector, target)
        correction = lil_matrix(jacobian.shape)
        end = slice((self.n - 1) * DIM, self.n * DIM)
        correction[end, :DIM] = np.eye(DIM)
        weights = np.ones(jacobian.shape[0])
        weights[end] = 2
        return diags(weights) @ (jacobian + correction.tocsr())

    def fit(self):
        return least_squares(self.fun, self.initial.ravel(), self.jac,
                             bounds=(self.lower.ravel(), self.upper.ravel()), args=(0.0,),
                             max_nfev=45, tr_solver="lsmr", ftol=3e-6, xtol=3e-6, gtol=3e-6)


def gains(physics, tape, scale):
    a, b = linearize(physics, tape, scale)
    p = np.eye(DIM) * 12
    q = np.eye(DIM) * 0.15
    r = np.eye(6) * 0.5
    result = np.empty((len(a), 6, DIM))
    for i in reversed(range(len(a))):
        bp = b[i].T @ p
        k = np.linalg.solve(r + bp @ b[i], bp @ a[i])
        closed = a[i] - b[i] @ k
        result[i] = k
        p = q + k.T @ r @ k + closed.T @ p @ closed
    return result


def verify(physical, path, tape, scale, gain, bank, terminal_phase):
    n = 7
    env = core.make_mujoco_vector_env("HalfCheetah-v4", n, backend="native", num_threads=2)
    starts = np.repeat(physical[:1], n, axis=0)
    noise = np.random.default_rng(61).normal(size=(n, DIM))
    noise *= np.array([0, 0.004, 0.004, 0.008, 0.008, 0.015, 0.015])[:, None]
    starts[:, 2:19] += scale * noise
    try:
        env.reset(seed=616256)
        raw = core.restore_states(env, starts)
        for i, action in enumerate(tape):
            delta = ((raw - path[i]) / scale) @ gain[i].T
            raw, _, term, trunc, _ = env.step((action - delta.clip(-0.45, 0.45)).clip(-1, 1))
            if term.any() or trunc.any():
                raise RuntimeError("Unexpected transfer boundary")
        final = core.capture_states(env, np.arange(n))
    finally:
        env.close()
    rms = np.sqrt(np.square((raw - np.asarray(bank["path"][-1])[terminal_phase]) / scale).mean(1))
    hold = branch(bank, final, np.full(n, terminal_phase), 0.0)
    return rms.tolist(), hold


def main():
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
        raise ValueError("Transfer lineage mismatch")
    core.configure()
    torch.set_num_threads(1)
    reserve = json.loads(args.reserve.read_text())
    initial = np.asarray(reserve["programs"]["0.85"]["orbit"]["physics"][0])
    origin = restore_realized(ladder, initial)
    target = bridge["realized"]
    scale = np.asarray(target["scale"])
    old = np.asarray(origin["path"] * 2)
    new = np.asarray(target["path"])
    phase = int(np.argmin(np.square((old - new) / scale).mean(1)))
    bank = {key: [value[-1], value[-1]] if key != "scale" else value
            for key, value in bridge["bank"].items()}
    run = ROOT / "runs" / f"HalfCheetah-v4__weight_programming_sol61_shuttle_collocation__1__{int(time.time())}"
    report = dict(code_sha256=core.sha256(__file__), bridge_sha256=core.sha256(args.bridge),
                  tensorboard_run=str(run), phase=phase, trials=[])
    with SummaryWriter(str(run)) as writer:
        writer.add_text("protocol/x_axis", "Transfer horizon candidate, each measured on restored states.", 0)
        for i, steps in enumerate((12, 24)):
            idx = (phase + np.arange(steps)) % 12
            fraction = np.linspace(0, 1, steps)[:, None]
            seed = {"scale": scale}
            for key in ("physics", "path", "tape"):
                first, last = np.asarray(origin[key] * 2)[idx], np.asarray(target[key])[idx]
                seed[key] = first + fraction * (last - first)
            solver = Transfer(seed, new[phase])
            try:
                fit = solver.fit()
                rms = float(np.sqrt(np.square(solver.fun(fit.x, 0)[:steps * DIM]).mean()))
                physics, path, tape = solver.orbit(fit.x)
            finally:
                solver.close()
            gain = gains(physics, tape, scale)
            terminal, outcome = verify(physics, path, tape, scale, gain, bank, phase)
            late = np.asarray(outcome["late_return_per_step"])
            report["trials"].append(dict(steps=steps, fit_rms=rms, terminal_rms=terminal, hold=outcome,
                                         path=path.tolist(), physics=physics.tolist(), tape=tape.tolist(),
                                         gain=gain.tolist(), evaluations=fit.nfev))
            core.write_json(args.output, report)
            writer.add_scalar("diagnostics/fit_rms", rms, i)
            writer.add_scalar("diagnostics/mean_late", late.mean(), i)
            writer.flush()
            print(steps, "fit", rms, "terminal", terminal, "late", late.tolist(), flush=True)
            if np.all(late > 13.5):
                break


if __name__ == "__main__":
    main()

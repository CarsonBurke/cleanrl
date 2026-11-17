"""Program a periodic trajectory by matching native inverse forces to held torques.

A periodic Hermite state curve supplies position, velocity, and acceleration.
Native inverse dynamics must require zero root force and one bounded motor
command per environment decision. Forward native replay is the final check.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import gymnasium
import mujoco
import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
import torch
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.events import ROOT
from analysis.weight_programming_sol61.orbit_free_shoot_v1 import replay
from analysis.weight_space import core


class InverseCycle:
    def __init__(self, orbit, speed):
        self.env = gymnasium.make("HalfCheetah-v4")
        self.base = self.env.unwrapped
        self.model, self.data = self.base.model, self.base.data
        self.count = len(orbit["path"])
        self.dt = self.base.dt
        self.period = self.count * self.dt
        self.times = np.arange(self.count + 1) * self.dt
        self.samples = np.arange(self.count * self.base.frame_skip) * self.model.opt.timestep
        raw = np.asarray(orbit["path"])
        mean_speed = raw[:, 8].mean()
        displacement = np.r_[0, np.cumsum((raw[:-1, 8] + raw[1:, 8]) * 0.5 * self.dt)]
        self.pose = np.column_stack((displacement - mean_speed * self.times[:-1], raw[:, :8]))
        self.velocity = raw[:, 8:].copy()
        self.velocity[:, 0] -= mean_speed
        self.speed = speed
        self.gears = self.model.actuator_gear[:, 0]
        self.mass = self.model.body_mass.sum()
        self.scales = np.r_[np.array([0.04, 0.04, 0.08, *([0.25] * 6)]),
                            np.array([1.2, 1.5, 3.0, *([6.0] * 6)])]
        self.width = len(self.scales)

    def close(self):
        self.env.close()

    def trajectory(self, point):
        changes = (point.reshape(self.count, self.width) - 1) * self.scales
        pose = self.pose + changes[:, :9]
        velocity = self.velocity + changes[:, 9:]
        positions = np.concatenate((pose, pose[:1]), axis=0)
        velocities = np.concatenate((velocity, velocity[:1]), axis=0)
        spline = CubicHermiteSpline(self.times, positions, velocities)
        q = spline(self.samples)
        v = spline(self.samples, 1)
        a = spline(self.samples, 2)
        q[:, 0] += self.speed * self.samples
        v[:, 0] += self.speed
        return q, v, a

    def forces(self, point):
        q, v, a = self.trajectory(point)
        forces = []
        for position, velocity, acceleration in zip(q, v, a):
            self.data.qpos[:] = position
            self.data.qvel[:] = velocity
            self.data.qacc[:] = acceleration
            mujoco.mj_inverse(self.model, self.data)
            forces.append(self.data.qfrc_inverse.copy())
        return np.asarray(forces), q, v

    def residual(self, point):
        force, _, _ = self.forces(point)
        motor = force[:, 3:] / self.gears
        held = motor.reshape(self.count, self.base.frame_skip, 6).mean(1)
        deviation = motor - np.repeat(held, self.base.frame_skip, axis=0)
        return np.r_[(force[:, :3] / (self.mass * 10)).ravel(),
                     (0.25 * deviation).ravel(),
                     np.maximum(abs(motor) - 1, 0).ravel(),
                     0.003 * (point - 1)]

    def sparsity(self):
        samples = len(self.samples)
        rows = samples * 15 + self.count * self.width
        out = lil_matrix((rows, self.count * self.width), dtype=int)
        for interval in range(self.count):
            times = np.arange(interval * self.base.frame_skip, (interval + 1) * self.base.frame_skip)
            root_rows = (times[:, None] * 3 + np.arange(3)).ravel()
            torque_rows = (samples * 3 + times[:, None] * 6 + np.arange(6)).ravel()
            bound_rows = (samples * 9 + times[:, None] * 6 + np.arange(6)).ravel()
            affected = np.concatenate((root_rows, torque_rows, bound_rows))
            columns = np.r_[np.arange(interval * self.width, (interval + 1) * self.width),
                            np.arange(((interval + 1) % self.count) * self.width,
                                      ((interval + 1) % self.count + 1) * self.width)]
            out[np.ix_(affected, columns)] = 1
        start = samples * 15
        for index in range(self.count * self.width):
            out[start + index, index] = 1
        return out.tocsr()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("homotopy", type=Path)
    args = p.parse_args()
    previous = json.loads(args.homotopy.read_text())
    orbit = previous["design_stages"][-1]["orbit"]
    core.configure()
    torch.set_num_threads(1)
    inverse = InverseCycle(orbit, 20.0)
    try:
        point = np.ones(inverse.count * inverse.width)
        initial = inverse.residual(point)
        start = time.perf_counter()
        result = least_squares(inverse.residual, point, jac_sparsity=inverse.sparsity(),
                               bounds=(np.full_like(point, 0.1), np.full_like(point, 1.9)),
                               max_nfev=24, diff_step=1e-5, ftol=2e-6, xtol=2e-6, gtol=2e-6)
        force, positions, velocity = inverse.forces(result.x)
        commands = (force[:, 3:] / inverse.gears).reshape(inverse.count, inverse.base.frame_skip, 6).mean(1).clip(-1, 1)
        physics = np.repeat(np.asarray(orbit["physics"][:1]), inverse.count, axis=0)
        index = np.arange(inverse.count) * inverse.base.frame_skip
        path = np.column_stack((positions[index, 1:], velocity[index]))
        physics[:, 1:10] = positions[index]
        physics[:, 10:19] = velocity[index]
        elapsed = time.perf_counter() - start
    finally:
        inverse.close()
    forward = replay(physics, path, commands, np.asarray(orbit["scale"]))
    run = ROOT / "runs" / f"HalfCheetah-v4__weight_programming_sol61_inverse_cycle__1__{int(time.time())}"
    report = dict(code_sha256=core.sha256(__file__), homotopy_sha256=core.sha256(args.homotopy),
                  tensorboard_run=str(run), evaluations=int(result.nfev), solve_seconds=elapsed,
                  initial_norm=float(np.linalg.norm(initial)), solved_norm=float(np.linalg.norm(result.fun)),
                  root_force_rms=float(np.sqrt(np.square(force[:, :3]).mean())),
                  tape=commands.tolist(), path=path.tolist(), physics=physics.tolist(), forward=forward)
    core.write_json(args.output, report)
    with SummaryWriter(str(run)) as writer:
        writer.add_scalar("diagnostics/inverse_residual_before", report["initial_norm"], 0)
        writer.add_scalar("diagnostics/inverse_residual_after", report["solved_norm"], 0)
        for i, value in enumerate(forward["late_return_per_step"]):
            writer.add_scalar("diagnostics/native_late_pace_1000", value * 1000, i)
    print("inverse residual", report["initial_norm"], report["solved_norm"],
          "rootforce", report["root_force_rms"], "native", forward["late_return_per_step"],
          "seconds", elapsed, flush=True)


if __name__ == "__main__":
    main()

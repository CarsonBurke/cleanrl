"""Synthesize an exactly discretized native stride from inverse-force constraints.

Each physics substep has independent positions and velocities. Discrete
kinematics and inverse forces connect them, with one bounded motor command
held across each group of five substeps. Implicit Euler damping is included.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import gymnasium
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
import torch
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.events import ROOT
from analysis.weight_programming_sol61.orbit_free_shoot_v1 import replay
from analysis.weight_space import core


class DiscreteCycle:
    def __init__(self, orbit):
        self.env = gymnasium.make("HalfCheetah-v4")
        self.base = self.env.unwrapped
        self.model, self.data = self.base.model, self.base.data
        self.commands = np.asarray(orbit["tape"])
        self.physics = np.asarray(orbit["physics"])
        self.scale = np.asarray(orbit["scale"])
        self.n = len(self.commands) * self.base.frame_skip
        self.steps = len(self.commands)
        self.dt = self.model.opt.timestep
        self.period = self.n * self.dt
        self.gears = self.model.actuator_gear[:, 0]
        self.inertia = np.empty((self.model.nv, self.model.nv))
        self.pose_scale = np.array([0.05, 0.04, 0.08, *([0.25] * 6)])
        self.velocity_scale = np.array([2.0, 2.0, 6.0, *([10.0] * 6)])
        self.force_scale = np.r_[self.model.body_mass.sum() * np.array([10, 10, 5]), self.gears]
        self.times = np.arange(self.n) * self.dt
        core.control.set_integration_state(self.base, self.physics[0])
        mujoco.mj_forward(self.model, self.data)
        core.control.set_integration_state(self.base, self.physics[0])
        q, v = [], []
        x0 = self.data.qpos[0]
        for action in self.commands:
            self.data.ctrl[:] = action
            for _ in range(self.base.frame_skip):
                q.append(self.data.qpos.copy())
                v.append(self.data.qvel.copy())
                mujoco.mj_step(self.model, self.data)
        self.speed = float((self.data.qpos[0] - x0) / self.period)
        self.pose = np.asarray(q)
        self.pose[:, 0] -= x0 + self.speed * self.times
        self.velocity = np.asarray(v)
        self.velocity[:, 0] -= self.speed

    def close(self):
        self.env.close()

    def unpack(self, point, speed):
        state_variables = point[:self.n * 18].reshape(self.n, 18) - 1
        q = self.pose + state_variables[:, :9] * self.pose_scale
        v = self.velocity + state_variables[:, 9:] * self.velocity_scale
        q[:, 0] += speed * self.times
        v[:, 0] += speed
        action = self.commands + point[self.n * 18:].reshape(self.steps, 6) - 1
        return q, v, action

    def residual(self, point, speed):
        q, v, action = self.unpack(point, speed)
        following_q = np.roll(q, -1, axis=0)
        following_q[-1, 0] += speed * self.period
        following_v = np.roll(v, -1, axis=0)
        kinematic = (following_q - q - self.dt * following_v) / self.pose_scale
        force = self.force_errors(q, v, following_v, action)
        return np.r_[kinematic.ravel(), force.ravel(), 0.0001 * (point - 1)]

    def force_errors(self, q, v, following_v, action):
        acceleration = (following_v - v) / self.dt
        force = []
        for i in range(self.n):
            self.data.qpos[:] = q[i]
            self.data.qvel[:] = v[i]
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            mujoco.mj_crb(self.model, self.data)
            mujoco.mj_fullM(self.model, self.inertia, self.data.qM)
            correction = np.linalg.solve(self.inertia, self.dt * self.model.dof_damping * acceleration[i])
            self.data.qacc[:] = acceleration[i] + correction
            mujoco.mj_inverse(self.model, self.data)
            expected = np.r_[np.zeros(3), action[i // self.base.frame_skip] * self.gears]
            force.append((self.data.qfrc_inverse - expected) / self.force_scale)
        return np.asarray(force)

    def bounds(self):
        size = self.n * 18 + self.steps * 6
        low, high = np.full(size, -1.5), np.full(size, 3.5)
        low[0], high[0] = 1 - 1e-8, 1 + 1e-8
        low[self.n * 18:] = (-self.commands).ravel()
        high[self.n * 18:] = (2 - self.commands).ravel()
        return low, high

    def sparsity(self):
        columns = self.n * 18 + self.steps * 6
        rows = 18 * self.n + columns
        out = lil_matrix((rows, columns), dtype=int)
        for i in range(self.n):
            indices = np.r_[np.arange(i * 18, (i + 1) * 18),
                            np.arange(((i + 1) % self.n) * 18, ((i + 1) % self.n + 1) * 18)]
            kinematic_rows = np.arange(i * 9, (i + 1) * 9)
            force_rows = np.arange(self.n * 9 + i * 9, self.n * 9 + (i + 1) * 9)
            out[np.ix_(np.r_[kinematic_rows, force_rows], indices)] = 1
            motor = self.n * 18 + (i // self.base.frame_skip) * 6
            out[np.ix_(force_rows, np.arange(motor, motor + 6))] = 1
        for i in range(columns):
            out[self.n * 18 + i, i] = 1
        return out.tocsr()

    def native_cycle(self, q, v, action):
        state = self.physics[0].copy()
        state[1:10], state[10:19] = q[0], v[0]
        core.control.set_integration_state(self.base, state)
        mujoco.mj_forward(self.model, self.data)
        core.control.set_integration_state(self.base, state)
        x0 = self.data.qpos[0]
        states, samples = [], []
        for command in action:
            states.append(core.control.integration_state(self.base))
            samples.append(self.base._get_obs().copy())
            self.data.ctrl[:] = command
            mujoco.mj_step(self.model, self.data, nstep=self.base.frame_skip)
        last = self.base._get_obs()
        rms = float(np.sqrt(np.square((last - samples[0]) / self.scale).mean()))
        pace = float((self.data.qpos[0] - x0) / self.period - 0.1 * np.square(action).sum(1).mean())
        return np.asarray(states), np.asarray(samples), rms, pace


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("continuation", type=Path)
    args = p.parse_args()
    previous = json.loads(args.continuation.read_text())
    orbit = next(row["realized"] for row in reversed(previous["directions"]["up"]) if row["accepted"])
    core.configure()
    torch.set_num_threads(1)
    cycle = DiscreteCycle(orbit)
    run = ROOT / "runs" / f"HalfCheetah-v4__weight_programming_sol61_discrete_inverse__1__{int(time.time())}"
    report = dict(code_sha256=core.sha256(__file__), continuation_sha256=core.sha256(args.continuation),
                  tensorboard_run=str(run), trials=[])
    point = np.ones(cycle.n * 18 + cycle.steps * 6)
    initial = cycle.residual(point, cycle.speed)
    report["initial_native_constraint_max"] = float(abs(initial).max())
    if report["initial_native_constraint_max"] > 0.01:
        cycle.close()
        core.write_json(args.output, report)
        raise ValueError("Discrete inverse constraints do not reconstruct the verified seed")
    try:
        with SummaryWriter(str(run)) as writer:
            writer.add_text("protocol/x_axis", "Native discrete-constraint continuation target index.", 0)
            sparsity = cycle.sparsity()
            for i, speed in enumerate((14.5, 15.5, 17.5, 20.5)):
                start = time.perf_counter()
                result = least_squares(cycle.residual, point, args=(speed,), jac_sparsity=sparsity,
                                       bounds=cycle.bounds(), max_nfev=32, diff_step=1e-5,
                                       ftol=5e-7, xtol=5e-7, gtol=5e-7)
                point = result.x
                q, v, action = cycle.unpack(point, speed)
                physics, path, rms, pace = cycle.native_cycle(q, v, action)
                fit_rms = float(np.sqrt(np.square(result.fun[:cycle.n * 18]).mean()))
                record = dict(speed=speed, fit_rms=fit_rms, native_closure=rms, native_pace=pace,
                              solve_seconds=time.perf_counter() - start, evaluations=result.nfev,
                              path=path.tolist(), physics=physics.tolist(), tape=action.tolist())
                if rms < 0.008:
                    record["feedback"] = replay(physics, path, action, cycle.scale)
                report["trials"].append(record)
                core.write_json(args.output, report)
                writer.add_scalar("diagnostics/native_cycle_pace_1000", pace * 1000, i)
                writer.add_scalar("diagnostics/native_cycle_closure", rms, i)
                writer.add_scalar("diagnostics/discrete_fit_rms", fit_rms, i)
                writer.flush()
                print(speed, "fit", fit_rms, "native", pace, "closure", rms,
                      "seconds", record["solve_seconds"], flush=True)
                if fit_rms > 0.03 or rms > 0.03:
                    break
    finally:
        cycle.close()


if __name__ == "__main__":
    main()

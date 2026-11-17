"""Program a low-dimensional foot ellipse using native causal sensitivities.

The parameters control forward/recovery excursion, lift, front-leg timing,
hip preload, stride frequency, and torso attitude. No source-policy actions
or weights enter this controller.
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

from analysis.weight_programming_sol61.elliptic_shape_launch_v1 import program

WIDTH, RESETS, STEPS = 7, 4, 120
INITIAL = np.array([1, 1, 0, 0, 0, 1, 0.0])
LOWER = np.array([0.4, 0.4, -1.7, -0.38, -0.38, 0.55, -0.08])
UPPER = np.array([2.0, 2.0, 1.7, 0.38, 0.38, 1.25, 0.25])


class Program:
    def __init__(self):
        env = gymnasium.make("HalfCheetah-v4")
        model = env.unwrapped.model
        self.inertia, self.x, self.z, self.omega = program(model, mujoco.MjData(model))
        self.stiffness, self.damping = model.jnt_stiffness[3:].copy(), model.dof_damping[3:].copy()
        self.gears = model.actuator_gear[:, 0].copy()
        self.dt = env.unwrapped.dt
        env.close()

    def actions(self, raw, parameters, tick):
        scale_x, scale_z, front_shift, rear, front, rate, lean = parameters.T
        omega = self.omega * rate
        phase = np.repeat((omega * self.dt * tick)[:, None], 6, axis=1)
        phase[:, 3:] += front_shift[:, None]
        a = np.minimum(1, (tick + 1) / 12)
        x = scale_x[:, None] * self.x
        z = scale_z[:, None] * self.z
        desired = a * (x * np.sin(phase) + z * np.cos(phase))
        velocity = a * omega[:, None] * (x * np.cos(phase) - z * np.sin(phase))
        acceleration = -omega[:, None]**2 * desired
        desired[:, 0] += rear
        desired[:, 3] += front
        torque = (acceleration @ self.inertia.T + self.stiffness * desired
                  + self.damping * velocity + 35 * (desired - raw[:, 2:8])
                  + 3 * (velocity - raw[:, 11:17]))
        attitude = 30 * (raw[:, 1] - lean) + 9 * raw[:, 10]
        torque[:, [0, 3]] += attitude[:, None]
        return np.clip(torque / self.gears, -1, 1).astype(np.float32)


def main():
    from analysis.weight_programming_sol61.events import log_evaluation
    from analysis.weight_space import core

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    core.configure()
    generator = Program()
    n = (2 * WIDTH + 1) * RESETS
    env = core.make_mujoco_vector_env("HalfCheetah-v4", n, backend="native", num_threads=2)
    cache = {}
    try:
        env.reset(seed=616640)
        starts = np.tile(core.capture_states(env, np.arange(RESETS)), (2 * WIDTH + 1, 1))

        def measure(points):
            parameters = np.repeat(points, RESETS, axis=0)
            raw = core.restore_states(env, starts)
            reward, pitch, low = np.zeros(n), np.zeros(n), np.zeros(n)
            for tick in range(STEPS):
                action = generator.actions(raw, parameters, tick)
                raw, values, term, trunc, _ = env.step(action)
                if term.any() or trunc.any():
                    raise RuntimeError("Unexpected ellipse programming boundary")
                if tick >= 40:
                    reward += values
                    pitch += np.square(raw[:, 1])
                    low += np.maximum(-0.22 - raw[:, 0], 0)
            count = STEPS - 40
            per_reset = np.column_stack(((reward / count - 4.0) * 0.3,
                                         np.sqrt(pitch / count + 1e-8) * 0.8, low / count * 3))
            return per_reset.reshape(len(points), -1)

        def ensure(point):
            key = point.tobytes()
            if key not in cache:
                plus = np.minimum(point + np.eye(WIDTH) * 0.018, UPPER)
                minus = np.maximum(point - np.eye(WIDTH) * 0.018, LOWER)
                values = measure(np.vstack((point, plus, minus)))
                derivative = ((values[1:1 + WIDTH] - values[1 + WIDTH:])
                              / (plus - minus).diagonal()[:, None]).T
                cache.clear()
                cache[key] = values[0], derivative
            return cache[key]

        fit = least_squares(lambda point: ensure(point)[0], INITIAL,
                            jac=lambda point: ensure(point)[1], bounds=(LOWER, UPPER),
                            max_nfev=18, ftol=5e-5, xtol=5e-5, gtol=5e-5)
    finally:
        env.close()
    print("parameters", fit.x.tolist(), "cost", fit.cost, "evaluations", fit.nfev, flush=True)
    report = dict(seed=616704, episodes=32, code_sha256=core.sha256(__file__),
                  calibration_seed=616640, calibration_episodes=RESETS, parameters=fit.x.tolist(),
                  evaluations=int(fit.nfev), calibration_cost=float(fit.cost), arms={})
    for name, point in (("derived_ellipse", INITIAL), ("programmed_ellipse", fit.x)):
        n = report["episodes"]
        env = core.make_mujoco_vector_env("HalfCheetah-v4", n, backend="native", num_threads=2)
        returns, pitch, speed = np.zeros(n), np.zeros(n), np.zeros(n)
        before = time.perf_counter()
        try:
            raw, _ = env.reset(seed=report["seed"])
            parameters = np.repeat(point[None], n, axis=0)
            for tick in range(1000):
                action = generator.actions(raw, parameters, tick)
                raw, reward, term, trunc, _ = env.step(action)
                if term.any() or (trunc.any() and tick != 999):
                    raise RuntimeError("Unexpected ellipse full episode boundary")
                returns += reward
                speed += raw[:, 8]
                pitch += abs(raw[:, 1])
        finally:
            env.close()
        entry = dict(return_=core.summarize(returns), returns=returns.tolist(),
                     seconds=time.perf_counter() - before, fails=int((returns < 5000).sum()),
                     mean_velocity=(speed / 1000).tolist(), mean_abs_pitch=(pitch / 1000).tolist())
        entry["return"] = entry.pop("return_")
        report["arms"][name] = {"manifest": {"actor_scalars": 55}, "modes": {"mean": entry}}
        core.write_json(args.output, report)
        log_evaluation(args.output, report, name, "mean", entry)
        print(name, entry["return"], flush=True)


if __name__ == "__main__":
    main()

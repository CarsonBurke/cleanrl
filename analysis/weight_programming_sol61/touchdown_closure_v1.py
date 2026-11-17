"""Close the contact-repaired stride with a short native Newton solve."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import gymnasium
import mujoco
import numpy as np
from scipy.optimize import least_squares


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ladder", type=Path)
    parser.add_argument("correction", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    orbit = json.loads(args.ladder.read_text())["steps"][-1]["orbit"]
    correction = json.loads(args.correction.read_text())
    if not correction["pre_impact"]:
        raise ValueError("Expected predecessor torque correction")
    state = np.asarray(orbit["physics"][0])
    scale = np.asarray(orbit["scale"])
    tape = np.asarray(orbit["tape"])
    tape[-1] += correction["correction"]
    env = gymnasium.make("HalfCheetah-v4")
    base = env.unwrapped
    model, data = base.model, base.data
    names = ("qpos", "qvel", "act", "qacc_warmstart", "ctrl", "qfrc_applied",
             "xfrc_applied", "mocap_pos", "mocap_quat", "userdata", "plugin_state", "eq_active")
    fields = [getattr(data, name) for name in names if hasattr(data, name)]
    offsets = np.cumsum([1, *(field.size for field in fields)])
    if len(state) != offsets[-1]:
        raise ValueError("Stored state does not match native integration state")

    def restore(initial):
        data.time = float(initial[0])
        for i, field in enumerate(fields):
            field[:] = initial[offsets[i]:offsets[i + 1]].reshape(field.shape)

    def stride(commands):
        x0 = data.qpos[0]
        for action in commands:
            data.ctrl[:] = action
            mujoco.mj_step(model, data, nstep=base.frame_skip)
        return float((data.qpos[0] - x0) / (base.dt * len(commands))
                     - 0.1 * np.square(commands).sum(axis=1).mean())

    seed = np.r_[np.zeros(17), tape.ravel()]
    count = 0

    def setup(point):
        initial = state.copy()
        initial[2:19] += point[:17] * scale
        restore(initial)
        mujoco.mj_forward(model, data)
        restore(initial)
        return initial, point[17:].reshape(tape.shape)

    def evaluate(point):
        nonlocal count
        count += 1
        initial, commands = setup(point)
        reward = stride(commands)
        return (base._get_obs() - initial[2:19]) / scale, reward

    def residual(point):
        error, reward = evaluate(point)
        return np.r_[error, 0.08 * (reward - 13.15), 0.006 * (point - seed)]

    def replay(point):
        initial, commands = setup(point)
        rewards, defects = [], []
        for _ in range(20):
            rewards.append(stride(commands))
            defects.append(float(np.linalg.norm((base._get_obs() - initial[2:19]) / scale) / np.sqrt(17)))
        return dict(rewards=rewards, rms=defects)

    try:
        start = time.perf_counter()
        lower = np.r_[np.full(17, -0.25), np.full(tape.size, -1.0)]
        result = least_squares(residual, seed, bounds=(lower, -lower),
                               max_nfev=12, diff_step=2e-5, ftol=1e-6, xtol=1e-6)
        def closure(point):
            error, reward = evaluate(point)
            return np.r_[error, 0.1 * (reward - 13.13)]

        polished = least_squares(closure, result.x, bounds=(lower, -lower),
                                 max_nfev=12, diff_step=2e-5,
                                 ftol=1e-9, xtol=1e-9, gtol=1e-9)
        elapsed_ms = (time.perf_counter() - start) * 1000
        initial, commands = setup(polished.x)
        report = dict(native_solve_ms=elapsed_ms, evaluations=count,
                      state=initial.tolist(), tape=commands.tolist(),
                      starting=replay(seed), solved=replay(result.x), polished=replay(polished.x))
    finally:
        env.close()
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

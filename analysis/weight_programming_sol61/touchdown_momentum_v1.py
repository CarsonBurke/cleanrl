"""Target body momentum after the impact, where external forces can change it."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import gymnasium
import mujoco
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ladder", type=Path)
    p.add_argument("bridge", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    ladder = json.loads(args.ladder.read_text())
    slow = next(s["orbit"] for s in reversed(ladder["steps"]) if s["accepted"])
    bridge = json.loads(args.bridge.read_text())
    fast = bridge["realized"]
    bank = {key: np.asarray(value[-1]) if key != "scale" else np.asarray(value)
            for key, value in bridge["bank"].items()}
    env = gymnasium.make("HalfCheetah-v4")
    base = env.unwrapped
    model, data = base.model, base.data
    names = ("qpos", "qvel", "act", "qacc_warmstart", "ctrl", "qfrc_applied",
             "xfrc_applied", "mocap_pos", "mocap_quat", "userdata", "plugin_state", "eq_active")
    fields = [getattr(data, name) for name in names if hasattr(data, name)]
    offsets = np.cumsum([1, *(field.size for field in fields)])
    scale = np.array([0.7, 0.8, 0.035, 1.5, 0.012])

    def restore(state):
        if len(state) != offsets[-1]:
            raise ValueError("Unexpected integration state")
        data.time = state[0]
        for i, field in enumerate(fields):
            field[:] = np.asarray(state[offsets[i]:offsets[i + 1]]).reshape(field.shape)

    def touchdown(state, commands):
        restore(state)
        mujoco.mj_forward(model, data)
        restore(state)
        for action in commands[:-1]:
            data.ctrl[:] = action
            mujoco.mj_step(model, data, nstep=base.frame_skip)
        data.ctrl[:] = commands[-1]
        mujoco.mj_step(model, data, nstep=2)
        return np.array([data.qvel[0], data.qvel[1], data.qpos[2], data.qvel[2], data.qpos[1]])


    def capture(state, commands, phase):
        restore(state)
        mujoco.mj_forward(model, data)
        restore(state)
        for action in commands[:2]:
            data.ctrl[:] = action
            mujoco.mj_step(model, data, nstep=base.frame_skip)
        returns = []
        entry = (base._get_obs() - bank["path"][phase]) / bank["scale"]
        for tick in range(180):
            k = (phase + tick) % len(bank["path"])
            error = (base._get_obs() - bank["path"][k]) / bank["scale"]
            tape = bank["tape"][k]
            lower, upper = np.maximum(-0.45, -1 - tape), np.minimum(0.45, 1 - tape)
            delta = np.clip(-bank["gain"][k] @ error, lower, upper)
            gradient = bank["gradient"][k] @ error
            for _ in range(5):
                delta = np.clip(bank["transition"][k] @ delta - gradient, lower, upper)
            action = tape + delta
            x = data.qpos[0]
            data.ctrl[:] = action
            mujoco.mj_step(model, data, nstep=base.frame_skip)
            returns.append(float((data.qpos[0] - x) / base.dt - 0.1 * (action @ action)))
        return {"entry_rms": float(np.linalg.norm(entry) / np.sqrt(len(entry))),
                "early_return": float(np.mean(returns[:12])), "late_return": float(np.mean(returns[-60:]))}

    report = {"coordinates": ["body_vx", "body_vz", "pitch", "pitch_rate", "height"],
              "target_source": str(args.bridge), "origin_source": str(args.ladder), "parities": []}
    try:
        before = time.perf_counter()
        commands = np.asarray([slow["tape"][4], slow["tape"][5], slow["tape"][0]])
        state = slow["physics"][4]
        baseline = touchdown(state, commands)
        dimensions = 12
        seeds = 0.018 * np.eye(dimensions)
        measurements = []
        for perturbation in seeds:
            offset = np.r_[perturbation, np.zeros(6)].reshape(3, 6)
            plus = (commands + offset).clip(-1, 1)
            minus = (commands - offset).clip(-1, 1)
            derivative = (touchdown(state, plus) - touchdown(state, minus)) / (plus - minus).sum()
            measurements.append(derivative / scale)
        a = np.asarray(measurements).T
        for phase in (0, 6):
            target = touchdown(fast["physics"][phase - 2],
                               np.asarray([fast["tape"][phase - 2], fast["tape"][phase - 1], fast["tape"][phase]]))
            error = (baseline - target) / scale
            step = -a.T @ np.linalg.solve(a @ a.T + 0.12 * np.eye(len(error)), error)
            step = step.clip(-0.22, 0.22)
            best = (np.linalg.norm(error), baseline, commands)
            for fraction in (0.35, 0.7, 1.0):
                candidate = commands.copy()
                candidate[:2] = (commands[:2] + fraction * step.reshape(2, 6)).clip(-1, 1)
                measured = touchdown(state, candidate)
                norm = float(np.linalg.norm((measured - target) / scale))
                if norm < best[0]:
                    best = norm, measured, candidate
            report["parities"].append(dict(phase=phase, target=target.tolist(), baseline=baseline.tolist(),
                                           corrected=best[1].tolist(), baseline_error=float(np.linalg.norm(error)),
                                           corrected_error=float(best[0]), tape=best[2].tolist(),
                                           direct=capture(state, commands, phase),
                                           pulsed=capture(state, best[2], phase)))
        report["native_ms"] = (time.perf_counter() - before) * 1000
    finally:
        env.close()
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

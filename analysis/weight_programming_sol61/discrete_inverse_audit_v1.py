"""Verify native discrete inverse forces against actual actuator commands."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import gymnasium
import mujoco
import numpy as np

from analysis.weight_programming_sol61.touchdown_feedback_v1 import FIELDS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bridge", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    orbit = json.loads(args.bridge.read_text())["realized"]
    env = gymnasium.make("HalfCheetah-v4")
    base, model, data = env.unwrapped, env.unwrapped.model, env.unwrapped.data
    fields = [getattr(data, name) for name in FIELDS if hasattr(data, name)]
    offsets = np.cumsum([1, *(field.size for field in fields)])
    full = np.empty((model.nv, model.nv))
    records = []

    def restore(state):
        data.time = state[0]
        for i, field in enumerate(fields):
            field[:] = state[offsets[i]:offsets[i + 1]].reshape(field.shape)

    def snapshot():
        return np.concatenate(([data.time], *(field.ravel() for field in fields)))

    start = time.perf_counter()
    try:
        for phase in (0, 2, 6, 8):
            initial = np.asarray(orbit["physics"][phase])
            action = np.asarray(orbit["tape"][phase])
            restore(initial)
            mujoco.mj_forward(model, data)
            restore(initial)
            data.ctrl[:] = action
            for tick in range(2):
                state = snapshot()
                velocity = data.qvel.copy()
                mujoco.mj_forward(model, data)
                mujoco.mj_fullM(model, full, data.qM)
                mujoco.mj_step(model, data)
                physical = data.qacc.copy()
                following = snapshot()
                acceleration = (data.qvel - velocity) / model.opt.timestep
                corrected = acceleration + np.linalg.solve(full, model.opt.timestep * model.dof_damping * acceleration)
                target = np.r_[np.zeros(3), action * model.actuator_gear[:, 0]]
                errors = {}
                for name, value in (("physical", physical), ("raw_discrete", acceleration), ("corrected", corrected)):
                    restore(state)
                    data.qacc[:] = value
                    mujoco.mj_inverse(model, data)
                    errors[name] = float(np.max(abs(data.qfrc_inverse - target)))
                records.append(dict(phase=phase, tick=tick, errors=errors,
                                    correction_error=float(np.max(abs(corrected - physical)))))
                restore(following)
    finally:
        env.close()
    report = dict(native_ms=(time.perf_counter() - start) * 1000, trials=records)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

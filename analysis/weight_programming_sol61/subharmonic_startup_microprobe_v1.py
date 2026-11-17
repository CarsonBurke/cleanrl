"""Inspect the first 120 decisions of autonomous reset acquisition."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import gymnasium
import mujoco
import numpy as np

from analysis.weight_programming_sol61.touchdown_feedback_v1 import FIELDS, controller


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lower", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    lower = json.loads(args.lower.read_text())
    orbit = next(t["realized"] for t in reversed(lower["trials"]) if t["accepted"])
    physical, path, tape, scale = (np.asarray(orbit[key]) for key in ("physics", "path", "tape", "scale"))
    env = gymnasium.make("HalfCheetah-v4")
    base = env.unwrapped
    model, data = base.model, base.data
    fields = [getattr(data, name) for name in FIELDS if hasattr(data, name)]
    offsets = np.cumsum([1, *(field.size for field in fields)])
    if physical.shape[1] != offsets[-1]:
        raise ValueError("Unexpected integration state")

    def restore(state):
        data.time = state[0]
        for i, field in enumerate(fields):
            field[:] = state[offsets[i]:offsets[i + 1]].reshape(field.shape)

    def transition(state, command, change):
        initial = state.copy()
        initial[2:19] += change[:17] * scale
        restore(initial)
        mujoco.mj_forward(model, data)
        restore(initial)
        data.ctrl[:] = np.clip(command + change[17:], -1, 1)
        mujoco.mj_step(model, data, nstep=base.frame_skip)
        return base._get_obs().copy() / scale

    start = time.perf_counter()
    variations = np.eye(23) * 0.00015
    a, b = [], []
    try:
        for state, command in zip(physical, tape):
            derivative = np.stack([(transition(state, command, shift) - transition(state, command, -shift))
                                   / 0.0003 for shift in variations], axis=1)
            a.append(derivative[:, :17])
            b.append(derivative[:, 17:])
        gain, _ = controller(np.asarray(a), np.asarray(b), np.zeros_like(path), tape)
        records = {}
        for strategy in ("clock", "pose_phase"):
            raw, _ = env.reset(seed=616320)
            phase = int(np.square((raw - path) / scale).mean(1).argmin())
            rows = []
            for tick in range(120):
                if strategy == "pose_phase":
                    candidates = np.array([phase, (phase + 1) % len(path)])
                    # Body translation speed is an acquisition objective, not phase.
                    weights = np.ones(17)
                    weights[8] = 0
                    distance = np.square((raw - path[candidates]) * weights / scale).mean(1)
                    phase = int(candidates[distance.argmin()])
                error = (raw - path[phase]) / scale
                action = np.clip(tape[phase] - gain[phase] @ error, -1, 1)
                raw, reward, term, trunc, _ = env.step(action)
                rows.append([float(reward), float(raw[8]), float(raw[0]), float(raw[1]), phase])
                if term or trunc:
                    raise RuntimeError("Unexpected startup boundary")
                if strategy == "clock":
                    phase = (phase + 1) % len(path)
            records[strategy] = rows
    finally:
        env.close()
    report = dict(source=str(args.lower), native_ms=(time.perf_counter() - start) * 1000,
                  columns=["reward", "forward_velocity", "height", "pitch", "phase"], strategies=records)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

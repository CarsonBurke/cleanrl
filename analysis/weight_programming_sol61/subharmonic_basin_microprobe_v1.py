"""Measure which physical errors the 13.99 gait can recover from."""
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
    bridge = json.loads(args.bridge.read_text())
    orbit = bridge["realized"]
    bank = {key: np.asarray(value[-1]) if key != "scale" else np.asarray(value)
            for key, value in bridge["bank"].items()}
    env = gymnasium.make("HalfCheetah-v4")
    base = env.unwrapped
    model, data = base.model, base.data
    fields = [getattr(data, name) for name in FIELDS if hasattr(data, name)]
    offsets = np.cumsum([1, *(field.size for field in fields)])
    cases = (("control", 8, 0.0), ("slower", 8, -1.0), ("higher", 0, 0.01), ("less_pitch", 1, -0.04))

    def restore(state):
        if len(state) != offsets[-1]:
            raise ValueError("Unexpected native integration state")
        data.time = state[0]
        for i, field in enumerate(fields):
            field[:] = state[offsets[i]:offsets[i + 1]].reshape(field.shape)

    def probe(initial_phase, index, shift):
        state = np.asarray(orbit["physics"][initial_phase]).copy()
        state[2 + index] += shift
        restore(state)
        mujoco.mj_forward(model, data)
        restore(state)
        rms, speed, rewards = [], [], []
        for tick in range(240):
            phase = (initial_phase + tick) % len(bank["path"])
            raw = base._get_obs()
            error = (raw - bank["path"][phase]) / bank["scale"]
            tape = bank["tape"][phase]
            lower, upper = np.maximum(-0.45, -1 - tape), np.minimum(0.45, 1 - tape)
            delta = np.clip(-bank["gain"][phase] @ error, lower, upper)
            gradient = bank["gradient"][phase] @ error
            for _ in range(5):
                delta = np.clip(bank["transition"][phase] @ delta - gradient, lower, upper)
            action = tape + delta
            rms.append(float(np.linalg.norm(error) / np.sqrt(len(error))))
            speed.append(float(raw[8]))
            x = data.qpos[0]
            data.ctrl[:] = action
            mujoco.mj_step(model, data, nstep=base.frame_skip)
            rewards.append(float((data.qpos[0] - x) / base.dt - 0.1 * (action @ action)))
        return dict(phase=initial_phase, early_rms=rms[:12], early_speed=speed[:12],
                    late_return=float(np.mean(rewards[-60:])),
                    max_rms=float(max(rms)), return_blocks=np.asarray(rewards).reshape(-1, 12).mean(1).tolist())

    start = time.perf_counter()
    try:
        results = {label: [probe(phase, index, shift) for phase in (0, 2, 6, 8)]
                   for label, index, shift in cases}
    finally:
        env.close()
    report = dict(source=str(args.bridge), native_ms=(time.perf_counter() - start) * 1000, cases=results)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

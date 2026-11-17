"""Measure the bounded torque authority over one front-foot impact."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import gymnasium
import mujoco
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ladder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pre-impact", action="store_true",
                        help="Adjust phase five before the failed second-cycle impact")
    args = parser.parse_args()
    orbit = json.loads(args.ladder.read_text())["steps"][-1]["orbit"]
    phase = -1 if args.pre_impact else 0
    state = np.asarray(orbit["physics"][phase])
    command = np.asarray(orbit["tape"][phase])
    env = gymnasium.make("HalfCheetah-v4")
    try:
        base = env.unwrapped
        model, data = base.model, base.data
        floor, front = (model.geom(name).id for name in ("floor", "ffoot"))
        names = ("qpos", "qvel", "act", "qacc_warmstart", "ctrl", "qfrc_applied",
                 "xfrc_applied", "mocap_pos", "mocap_quat", "userdata", "plugin_state", "eq_active")
        fields = [getattr(data, name) for name in names if hasattr(data, name)]
        offsets = np.cumsum([1, *(field.size for field in fields)])
        if len(state) != offsets[-1]:
            raise ValueError("Stored state does not match native integration state")

        def restore():
            data.time = float(state[0])
            for i, field in enumerate(fields):
                field[:] = state[offsets[i]:offsets[i + 1]].reshape(field.shape)

        force = np.zeros(6)

        def measure(action):
            restore()
            mujoco.mj_forward(model, data)
            restore()
            data.ctrl[:] = action
            if args.pre_impact:
                for _ in range(base.frame_skip):
                    mujoco.mj_step(model, data)
                data.ctrl[:] = orbit["tape"][0]
            impulse = np.zeros(3)
            ticks = []
            for tick in range(base.frame_skip):
                mujoco.mj_step(model, data)
                for i, contact in enumerate(data.contact):
                    geoms = (contact.geom1, contact.geom2)
                    if set(geoms) != {floor, front}:
                        continue
                    mujoco.mj_contactForce(model, data, i, force)
                    if force[0] > 0:
                        sign = 1 if geoms[0] == floor else -1
                        impulse += sign * model.opt.timestep * (contact.frame.reshape(3, 3).T @ force[:3])
                        ticks.append(tick)
            return impulse, ticks

        start = time.perf_counter_ns()
        baseline, ticks = measure(command)
        jacobian = []
        timings = []
        for direction in 0.025 * np.eye(6):
            plus, minus = (command + direction).clip(-1, 1), (command - direction).clip(-1, 1)
            ip, tp = measure(plus)
            im, tm = measure(minus)
            jacobian.append((ip - im) / (plus - minus).sum())
            timings.append([tp, tm])
        jacobian = np.asarray(jacobian).T
        # Preserve vertical impulse to first order while increasing forward impulse.
        normal = jacobian[2]
        direction = jacobian[0] - normal * ((normal @ jacobian[0]) / max(normal @ normal, 1e-12))
        correction = 0.07 * direction / max(np.abs(direction).max(), 1e-12)
        action = (command + correction).clip(-1, 1)
        observed, revised_ticks = measure(action)
        elapsed_ms = (time.perf_counter_ns() - start) / 1e6
    finally:
        env.close()
    report = dict(pre_impact=args.pre_impact, native_loop_ms=elapsed_ms, model_transitions=14, baseline=baseline.tolist(),
                  observed=observed.tolist(), predicted=(baseline + jacobian @ (action - command)).tolist(),
                  baseline_ticks=ticks, revised_ticks=revised_ticks, derivative_ticks=timings,
                  jacobian=jacobian.tolist(), correction=(action - command).tolist())
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

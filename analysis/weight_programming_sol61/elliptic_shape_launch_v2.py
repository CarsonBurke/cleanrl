"""Reverse the observed backward ellipse while retaining the same plant-derived shape."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import gymnasium
import mujoco
import numpy as np

from analysis.weight_programming_sol61.spring_mode_launch_v1 import modes


def program(model, data):
    inertia, frequencies, _, _, _ = modes(model, data)
    jac = np.zeros((3, model.nv))
    feet = []
    for name in ("bfoot", "ffoot"):
        geom, pose = model.geom(name), data.geom(name)
        axis = pose.xmat.reshape(3, 3)[:, 2]
        point = pose.xpos - np.copysign(geom.size[1], axis[2]) * axis - [0, 0, geom.size[0]]
        mujoco.mj_jac(model, data, jac, None, point, int(geom.bodyid[0]))
        feet.append(jac[[0, 2], 3:].copy())
    j = np.concatenate(feet, axis=0)
    elastic_inverse = np.diag(1 / model.jnt_stiffness[3:])
    inverse = elastic_inverse @ j.T @ np.linalg.inv(j @ elastic_inverse @ j.T + 1e-6 * np.eye(4))
    horizontal = inverse @ np.array([0.14, 0, -0.14, 0])
    vertical = inverse @ np.array([0, 0.075, 0, -0.075])
    maximum = np.sqrt(horizontal**2 + vertical**2).max()
    factor = min(1.0, 0.5 / maximum)
    return inertia, horizontal * factor, vertical * factor, 0.9 * np.sqrt(frequencies[0])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    env = gymnasium.make("HalfCheetah-v4")
    base, model = env.unwrapped, env.unwrapped.model
    inertia, horizontal, vertical, omega = program(model, mujoco.MjData(model))
    stiffness = model.jnt_stiffness[3:]
    damping = model.dof_damping[3:]
    gears = model.actuator_gear[:, 0]
    omega = -omega
    raw, _ = env.reset(seed=616576)
    rows = []
    start = time.perf_counter()
    try:
        for tick in range(180):
            phase = omega * base.dt * tick
            amplitude = min(1.0, (tick + 1) / 12)
            desired = amplitude * (horizontal * np.sin(phase) + vertical * np.cos(phase))
            velocity = amplitude * omega * (horizontal * np.cos(phase) - vertical * np.sin(phase))
            acceleration = -omega**2 * desired
            torque = (inertia @ acceleration + stiffness * desired + damping * velocity
                      + 35 * (desired - raw[2:8]) + 3 * (velocity - raw[11:17]))
            torque[[0, 3]] += 30 * raw[1] + 9 * raw[10]
            action = (torque / gears).clip(-1, 1)
            raw, reward, term, trunc, _ = env.step(action)
            rows.append(dict(step=tick, reward=float(reward), vx=float(raw[8]), height=float(raw[0]),
                             pitch=float(raw[1]), action=action.tolist()))
            if term or trunc:
                raise RuntimeError("Unexpected ellipse diagnostic boundary")
    finally:
        env.close()
    report = dict(native_ms=(time.perf_counter() - start) * 1000, horizontal=horizontal.tolist(),
                  vertical=vertical.tolist(), omega=float(omega), inertia=inertia.tolist(),
                  seed=616576, trace=rows)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

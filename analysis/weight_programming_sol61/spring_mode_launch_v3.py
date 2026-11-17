"""Bias the energy-pumped stride toward a forward torso attitude."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import gymnasium
import mujoco
import numpy as np
from scipy.linalg import eigh


def modes(model, data):
    data.qpos[:] = model.qpos0
    data.qvel[:] = 0
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_crb(model, data)
    full = np.empty((model.nv, model.nv))
    mujoco.mj_fullM(model, full, data.qM)
    inertia = full[3:, 3:] - full[3:, :3] @ np.linalg.solve(full[:3, :3], full[:3, 3:])
    stiffness = np.diag(model.jnt_stiffness[3:])
    values, vectors = eigh(stiffness, inertia)
    jac = np.zeros((3, model.nv))
    feet = []
    for name in ("bfoot", "ffoot"):
        geom, pose = model.geom(name), data.geom(name)
        axis = pose.xmat.reshape(3, 3)[:, 2]
        radius, half = geom.size[:2]
        point = pose.xpos - np.copysign(half, axis[2]) * axis - [0, 0, radius]
        mujoco.mj_jac(model, data, jac, None, point, int(geom.bodyid[0]))
        feet.append(jac[[0, 2], 3:].copy())
    effect = np.stack(feet) @ vectors
    # Opposite fore-aft motion with enough vertical motion to unload a foot.
    opposed = -effect[0, 0] * effect[1, 0]
    swing = np.abs(effect[:, 1]).sum(0)
    scores = opposed * swing
    chosen = np.argsort(scores)[-2:][::-1]
    return inertia, values, vectors, effect, chosen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    env = gymnasium.make("HalfCheetah-v4")
    base = env.unwrapped
    model = base.model
    scratch = mujoco.MjData(model)
    inertia, frequencies, vectors, effect, selected = modes(model, scratch)
    gears = model.actuator_gear[:, 0]
    passive_damping = np.diag(model.dof_damping[3:])
    results = []
    start = time.perf_counter()
    try:
        for index in selected[:1]:
            vector = vectors[:, index]
            omega = np.sqrt(frequencies[index])
            amplitude = 0.45 / abs(vector).max()
            energy_target = 0.5 * omega**2 * amplitude**2
            dual = inertia @ vector
            damping = float(vector @ passive_damping @ vector)
            raw, _ = env.reset(seed=616512)
            rows = []
            for tick in range(160):
                position, velocity = raw[2:8], raw[11:17]
                z, dz = dual @ position, dual @ velocity
                energy = 0.5 * (dz**2 + omega**2 * z**2)
                growth = 6.0 * omega * (energy_target - energy) / (energy_target + energy + 1e-8)
                modal_force = (damping + growth) * dz
                # Seed the selected mode through a small initial displacement pulse.
                if tick < 2:
                    modal_force += 0.10 * omega**2 * amplitude
                torque = dual * modal_force
                attitude = 30 * (raw[1] - 0.12) + 9 * raw[10]
                torque[[0, 3]] += attitude
                action = (torque / gears).clip(-1, 1)
                raw, reward, term, trunc, _ = env.step(action)
                rows.append(dict(step=tick, reward=float(reward), vx=float(raw[8]), height=float(raw[0]),
                                 pitch=float(raw[1]), energy=float(energy), action=action.tolist()))
                if term or trunc:
                    raise RuntimeError("Unexpected spring-mode boundary")
            results.append(dict(mode=int(index), frequency_hz=float(omega / (2 * np.pi)),
                                target_energy=float(energy_target), mode_vector=vector.tolist(),
                                dual=dual.tolist(), damping=damping, trace=rows))
    finally:
        env.close()
    report = dict(native_ms=(time.perf_counter() - start) * 1000,
                  eigenfrequencies_hz=(np.sqrt(frequencies) / (2 * np.pi)).tolist(),
                  foot_mode_effect=effect.tolist(), selected_modes=selected.tolist(), trials=results)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

"""Measure whether a native forward roll can recover its losses with bounded motor work.

The initial state is an energized geometric rolling seed. These results
are feasibility diagnostics, never ordinary-reset benchmark returns.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import gymnasium
import mujoco
import numpy as np
from scipy.optimize import brentq


def geometry(model, data, angle):
    data.qpos[:] = model.qpos0
    data.qpos[2] = angle
    data.qvel[:] = 0
    mujoco.mj_kinematics(model, data)
    support = []
    for index in range(model.ngeom):
        if model.geom_type[index] != mujoco.mjtGeom.mjGEOM_CAPSULE:
            continue
        axis = data.geom_xmat[index].reshape(3, 3)[:, 2]
        radius, half = model.geom_size[index, :2]
        point = data.geom_xpos[index] - np.copysign(half, axis[2]) * axis - [0, 0, radius]
        support.append((point[2], point, index))
    floor, point, index = min(support, key=lambda row: row[0])
    data.qpos[1] -= floor - 0.002
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_crb(model, data)
    inertia = np.empty((model.nv, model.nv))
    mujoco.mj_fullM(model, inertia, data.qM)
    shifted = point + np.array([0, 0, -floor + 0.002])
    arm = shifted - data.xpos[1]
    tangent = np.r_[-arm[2], arm[0], 1.0, np.zeros(6)]
    effective = float(tangent @ inertia @ tangent)
    potential = float(model.body_mass.sum() * 9.81 * data.subtree_com[1, 2])
    return data.qpos.copy(), tangent, effective, potential, int(index)


def energy(model, data):
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_crb(model, data)
    inertia = np.empty((model.nv, model.nv))
    mujoco.mj_fullM(model, inertia, data.qM)
    kinetic = 0.5 * data.qvel @ inertia @ data.qvel
    gravity = model.body_mass.sum() * 9.81 * data.subtree_com[1, 2]
    spring = 0.5 * (model.jnt_stiffness[3:] * np.square(data.qpos[3:] - model.qpos_spring[3:])).sum()
    return float(kinetic + gravity + spring)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    env = gymnasium.make("HalfCheetah-v4")
    base, model, data = env.unwrapped, env.unwrapped.model, env.unwrapped.data
    angles = np.linspace(0, 2 * np.pi, 361)
    samples = [geometry(model, data, angle) for angle in angles]
    effective = np.array([row[2] for row in samples])
    potential = np.array([row[3] for row in samples])
    period = 12 * base.dt

    def elapsed(total):
        return float(np.trapz(np.sqrt(effective / (2 * (total - potential))), angles))

    low = float(potential.max() + 1e-8)
    high = low + 100
    while elapsed(high) > period:
        high = low + 2 * (high - low)
    total_energy = brentq(lambda value: elapsed(value) - period, low, high)
    initial_q, tangent, coefficient, height_energy, contact_geom = samples[0]
    omega = np.sqrt(2 * (total_energy - height_energy) / coefficient)
    initial_v = omega * tangent
    gear = model.actuator_gear[:, 0]
    inertia_start = time.perf_counter()

    def rollout(pulse):
        mujoco.mj_resetData(model, data)
        data.qpos[:], data.qvel[:] = initial_q, initial_v
        mujoco.mj_forward(model, data)
        first_energy = energy(model, data)
        start_x, start_angle = data.qpos[0], data.qpos[2]
        work, damping = 0.0, 0.0
        trajectory = []
        for decision in range(12):
            action = pulse if decision == 0 else np.zeros(6)
            data.ctrl[:] = action
            for _ in range(base.frame_skip):
                old_q, old_v = data.qpos.copy(), data.qvel.copy()
                mujoco.mj_step(model, data)
                work += float((action * gear) @ (data.qpos[3:] - old_q[3:]))
                damping += float(model.opt.timestep * np.sum(
                    model.dof_damping * 0.5 * (old_v**2 + data.qvel**2)))
            trajectory.append([float(data.qpos[2]), float(data.qvel[0]), float(data.qvel[2]),
                               float(data.qpos[1])])
        last_energy = energy(model, data)
        return dict(displacement=float(data.qpos[0] - start_x),
                    turns=float((data.qpos[2] - start_angle) / (2 * np.pi)),
                    final_vx=float(data.qvel[0]), final_omega=float(data.qvel[2]),
                    energy_initial=first_energy, energy_final=last_energy,
                    motor_work=work, damping_loss=damping,
                    constraint_and_numeric_loss=float(first_energy + work - damping - last_energy),
                    trace=trajectory)

    try:
        baseline = rollout(np.zeros(6))
        gradient = []
        for motor in range(6):
            pulse = np.eye(6)[motor] * 0.2
            plus, minus = rollout(pulse), rollout(-pulse)
            score_plus = plus["final_vx"] + 0.4 * plus["final_omega"]
            score_minus = minus["final_vx"] + 0.4 * minus["final_omega"]
            gradient.append((score_plus - score_minus) / 0.4)
        gradient = np.asarray(gradient)
        pulse = 0.4 * gradient / max(abs(gradient).max(), 1e-12)
        revised = rollout(pulse)
    finally:
        env.close()
    report = dict(diagnostic_restored_state=True, native_branches_ms=(time.perf_counter() - inertia_start) * 1000,
                  period=period, model_energy=total_energy, initial_q=initial_q.tolist(),
                  initial_v=initial_v.tolist(), initial_support_geom=contact_geom,
                  support_radius_range=[float(min(-row[1][0] for row in samples)),
                                        float(max(-row[1][0] for row in samples))],
                  passive=baseline, pulse=pulse.tolist(), pulsed=revised)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

"""Causal high-speed contact check, without changing the native plant.

Lift forward velocity at actual touchdown states. Compare a raw root boost
with a minimum-energy joint velocity change preserving the contacting point's
velocity. Energized states are diagnostics, never reset benchmark results.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import gymnasium
import mujoco
import numpy as np


def energy(model, data):
    mujoco.mj_energyPos(model, data)
    mujoco.mj_energyVel(model, data)
    return float(data.energy.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--orbit', type=Path, default=Path('benchmarks/weight_programming_sol61/native_cycle_confirm_accepted_v1.json'))
    args = parser.parse_args()
    payload = json.loads(args.orbit.read_text())
    orbit = payload['realized']
    env = gymnasium.make('HalfCheetah-v4')
    model, data = env.unwrapped.model, env.unwrapped.data
    commands = np.asarray(orbit['tape'])
    state = np.asarray(orbit['physics'][0])
    data.qpos[:], data.qvel[:] = state[1:10], state[10:19]
    mujoco.mj_forward(model, data)
    contacts, before_contacts, snapshots = [], set(), []
    before = time.perf_counter()
    for substep in range(len(commands) * 5):
        mujoco.mj_forward(model, data)
        active = {int(c.geom2 if c.geom1 == 0 else c.geom1): c.pos.copy()
                  for c in data.contact if c.geom1 == 0 or c.geom2 == 0}
        if set(active) - before_contacts:
            contacts.append((substep, data.qpos.copy(), data.qvel.copy(), active))
        before_contacts = set(active)
        snapshots.append((data.qpos.copy(), data.qvel.copy()))
        data.ctrl[:] = commands[substep // 5]
        mujoco.mj_step(model, data)
    records = []
    for substep, q, v, active in contacts:
        data.qpos[:], data.qvel[:] = q, v
        mujoco.mj_forward(model, data)
        inertia = np.empty((model.nv, model.nv))
        mujoco.mj_fullM(model, inertia, data.qM)
        jacobians = []
        for geom, point in active.items():
            jac = np.zeros((3, model.nv))
            mujoco.mj_jac(model, data, jac, None, point, int(model.geom_bodyid[geom]))
            jacobians.append(jac[[0, 2]])
        jac = np.concatenate(jacobians)
        inverse_metric = np.linalg.inv(inertia[3:, 3:])
        local = jac[:, 3:]
        lift = -inverse_metric @ local.T @ np.linalg.pinv(local @ inverse_metric @ local.T, rcond=1e-10) @ jac[:, 0]
        for target in (float(v[0]), 20.0, 25.0):
            increment = target - v[0]
            for compatible in (False, True):
                if increment == 0 and compatible:
                    continue
                boosted = v.copy()
                boosted[0] += increment
                if compatible:
                    boosted[3:] += increment * lift
                mujoco.mj_resetData(model, data)
                data.qpos[:], data.qvel[:] = q, boosted
                mujoco.mj_forward(model, data)
                initial_energy = energy(model, data)
                mujoco.mj_subtreeVel(model, data)
                initial_com_vx = float(data.subtree_linvel[1, 0])
                motor_work, damping, impulse = 0.0, 0.0, np.zeros(2)
                path = []
                for offset in range(10):
                    action = commands[((substep + offset) // 5) % len(commands)]
                    data.ctrl[:] = action
                    old_q, old_v = data.qpos.copy(), data.qvel.copy()
                    mujoco.mj_step(model, data)
                    motor_work += float((action * model.actuator_gear[:, 0]) @ (data.qpos[3:] - old_q[3:]))
                    damping += float(model.opt.timestep * np.sum(model.dof_damping * 0.5 * (old_v**2 + data.qvel**2)))
                    # Forward refresh also makes energy/COM/contact-force metrics
                    # describe the state after this integration substep.
                    mujoco.mj_forward(model, data)
                    force_world = np.zeros(3)
                    for c_index, contact in enumerate(data.contact):
                        if contact.geom1 != 0 and contact.geom2 != 0:
                            continue
                        force = np.zeros(6)
                        mujoco.mj_contactForce(model, data, c_index, force)
                        force_world += (1 if contact.geom1 == 0 else -1) * (contact.frame.reshape(3, 3).T @ force[:3])
                    impulse += model.opt.timestep * force_world[[0, 2]]
                    mujoco.mj_subtreeVel(model, data)
                    final_energy = energy(model, data)
                    path.append(dict(substeps=offset + 1, com_vx=float(data.subtree_linvel[1, 0]),
                                     torso_vx=float(data.qvel[0]), pitch=float(data.qpos[2]),
                                     energy=final_energy, motor_work=motor_work, damping_loss=damping,
                                     residual_energy_loss=initial_energy + motor_work - damping - final_energy,
                                     ground_impulse_xz=impulse.tolist()))
                records.append(dict(substep=substep, contact_geoms=[model.geom(g).name for g in active],
                                    target_root_vx=target, compatible=compatible,
                                    contact_velocity_change=(jac @ (boosted - v)).tolist(),
                                    joint_velocity_change=(boosted[3:] - v[3:]).tolist(),
                                    max_joint_speed=float(abs(boosted[3:]).max()),
                                    initial_energy=initial_energy, initial_com_vx=initial_com_vx, trace=path))
    env.close()
    report = dict(protocol='energized actual-touchdown native microprobe; not ordinary-reset return',
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  orbit_sha256=hashlib.sha256(args.orbit.read_bytes()).hexdigest(),
                  native_ms=(time.perf_counter() - before) * 1000, records=records)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'native_ms': report['native_ms'], 'contact_events': len(contacts),
                      'branches': len(records)}))
    for r in records:
        if r['target_root_vx'] != 20:
            continue
        end = r['trace'][4]
        print(r['substep'], r['contact_geoms'], r['compatible'], 'dcomvx',round(end['com_vx']-r['initial_com_vx'],3),
              'loss',round(end['residual_energy_loss'],2),'damping',round(end['damping_loss'],2),
              'max_joint_speed',round(r['max_joint_speed'],1))


if __name__ == '__main__':
    main()

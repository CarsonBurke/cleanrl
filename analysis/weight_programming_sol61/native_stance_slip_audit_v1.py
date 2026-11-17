"""Measure actual forward contact slip and horizontal impulse at cyclic seeds.

This distinguishes local force closure from a friction plateau: forward-sliding
loaded feet brake, and saturated friction can have little local velocity slope.
No reset score or dynamically feasible cycle is inferred from this audit.
"""
import hashlib
import json
import os
import time
from pathlib import Path

import gymnasium
import mujoco
import numpy as np


def audit(model, q, v, u, deadline):
    data = mujoco.MjData(model)
    rows = []
    jac = np.empty((3, 9))
    torque = np.empty((3, 9))
    force = np.empty(6)
    for i in range(len(q)-1):
        if time.perf_counter() >= deadline:
            raise TimeoutError('Native contact audit exceeded its finite budget')
        data.qpos[:], data.qvel[:], data.ctrl[:] = q[i], v[i], u[i//5]
        data.qacc_warmstart[:] = 0
        mujoco.mj_forward(model, data)
        samples = []
        for k, contact in enumerate(data.contact):
            if 0 not in (contact.geom1, contact.geom2):
                continue
            mujoco.mj_contactForce(model, data, k, force)
            if force[0] <= 1e-6:
                continue
            geom = contact.geom2 if contact.geom1 == 0 else contact.geom1
            mujoco.mj_jac(model, data, jac, torque, contact.pos, model.geom_bodyid[geom])
            velocity = jac@v[i]
            world_force = contact.frame.reshape(3, 3).T@force[:3]
            if contact.geom2 == 0:
                world_force *= -1
            samples.append(dict(geom=model.geom(geom).name, gap=float(contact.dist),
                                normal_force=float(force[0]), world_force=world_force.tolist(),
                                material_velocity=velocity.tolist(), solimp=contact.solimp.tolist()))
        rows.append(dict(phase=i, ground_root_x_force=float(data.qfrc_constraint[0]), contacts=samples))
    weights = np.array([s['normal_force'] for row in rows for s in row['contacts']])
    speeds = np.array([s['material_velocity'][0] for row in rows for s in row['contacts']])
    horizontal = np.array([row['ground_root_x_force'] for row in rows])
    return dict(mean_horizontal_ground_force=float(horizontal.mean()),
                horizontal_impulse=float(horizontal.sum()*model.opt.timestep),
                normal_impulse=float(weights.sum()*model.opt.timestep),
                normal_weighted_slip_vx=float(weights@speeds/max(weights.sum(), 1e-12)),
                normal_impulse_fraction_sliding_forward_gt_1ms=float(weights[speeds>1].sum()/max(weights.sum(), 1e-12)),
                rows=rows)


def main():
    root = Path('benchmarks/weight_programming_sol61')
    env = gymnasium.make('HalfCheetah-v4')
    before = time.perf_counter()
    deadline = before+.2
    source_path = root/'native_gravity_cadence_v1.json'
    source = json.loads(source_path.read_text())['audits'][0]
    tape = np.asarray(json.loads((root/'native_cycle_confirm_accepted_v1.json').read_text())['realized']['tape'])
    arms = {'source': audit(env.unwrapped.model, np.asarray(source['q']), np.asarray(source['v']), tape, deadline)}
    provenance = {}
    for name in ('native_isochronous_seed_v1', 'native_isochronous_closure_v2'):
        path = root/f'{name}.npz'
        saved = np.load(path)
        q = saved['q']
        previous = np.roll(q[:-1], 1, axis=0)
        previous[0] -= q[-1]-q[0]
        v = (q[:-1]-previous)/env.unwrapped.model.opt.timestep
        arms[name] = audit(env.unwrapped.model, q, v, saved['u'], deadline)
        provenance[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    report = dict(protocol='Forward contact audit at candidate phase states; not uninterrupted trajectories or reset returns',
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  inputs_sha256=provenance, arms=arms, native_ms=(time.perf_counter()-before)*1000,
                  blas_environment={k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})
    (root/'native_stance_slip_audit_v1.json').write_text(json.dumps(report, indent=2)+'\n')
    env.close()
    print(json.dumps({k:{m:v for m,v in a.items() if m!='rows'} for k,a in arms.items()}, indent=2))
    print('native_ms', report['native_ms'])


if __name__ == '__main__':
    main()

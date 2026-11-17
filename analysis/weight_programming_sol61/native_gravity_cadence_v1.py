"""Audit gravity-similar low-bounce seeds for faster native gait cadence.

Torso height/pitch oscillations shrink by r^-2 while horizontal displacement
per cycle stays fixed. Leg IK retains native near-ground gaps and horizontal
foot excursions. Exact discrete inverse dynamics audits root feasibility,
bounded held motor authority, contact velocity, and power requirements.
These are kinematic initialization seeds, never validated locomotion scores.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import gymnasium
import mujoco
import numpy as np


def capsule(model, data, name, endpoint_sign=None):
    geom = model.geom(name)
    index = int(geom.id)
    axis = data.geom_xmat[index].reshape(3, 3)[:, 2]
    radius, half = model.geom_size[index, :2]
    side = np.copysign(1., axis[2]) if endpoint_sign is None else endpoint_sign
    center = data.geom_xpos[index] - side * half * axis
    surface = center - np.array([0., 0., radius])
    return center, surface, int(model.geom_bodyid[index])


def geometry(model, data, q):
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)


def interpolate(values, velocities, phase, dt):
    index = min(len(values) - 2, int(phase))
    s = phase - index
    return ((2*s**3-3*s*s+1)*values[index] + (s**3-2*s*s+s)*dt*velocities[index]
            + (-2*s**3+3*s*s)*values[index+1] + (s**3-s*s)*dt*velocities[index+1])


def leg_ik(model, data, q, targets, endpoint_signs):
    q = q.copy()
    jacobian = np.zeros((3, model.nv))
    evaluations = 0
    for leg, name in enumerate(('bfoot', 'ffoot')):
        columns = slice(3 + 3*leg, 6 + 3*leg)
        for _ in range(12):
            geometry(model, data, q)
            center, surface, body = capsule(model, data, name, endpoint_signs[leg])
            error = targets[leg] - surface[[0, 2]]
            evaluations += 1
            if abs(error).max() < 1e-8:
                break
            # The capsule support offset -radius*z is world-fixed. Its
            # geometric Jacobian belongs at the endpoint center, not at a
            # material sphere-surface point that rotates with the foot.
            mujoco.mj_jac(model, data, jacobian, None, center, body)
            local = jacobian[[0, 2], columns]
            change = local.T @ np.linalg.solve(local @ local.T + 1e-10*np.eye(2), error)
            scale = min(1., .2 / max(abs(change).max(), 1e-12))
            previous = float(error @ error)
            for _ in range(8):
                proposal = q.copy()
                proposal[columns] += scale * change
                geometry(model, data, proposal)
                _, point, _ = capsule(model, data, name, endpoint_signs[leg])
                if np.square(targets[leg]-point[[0, 2]]).sum() < previous:
                    q = proposal
                    break
                scale *= .5
            else:
                break
    geometry(model, data, q)
    residual = np.asarray([capsule(model, data, name, endpoint_signs[leg])[1][[0, 2]]
                           for leg,name in enumerate(('bfoot','ffoot'))]) - targets
    return q, residual, evaluations


def audit(model, data, q, v, action, label, seed_metadata=None):
    count = len(q)-1
    dt, gears = model.opt.timestep, model.actuator_gear[:, 0]
    mass = np.empty((model.nv, model.nv))
    jac = np.zeros((3, model.nv))
    required, material, geometric, gaps, com_z, normal = [], [], [], [], [], []
    inverse_acceleration, force_error = [], []
    for i in range(count):
        geometry(model, data, q[i])
        data.qvel[:] = v[i]
        mujoco.mj_crb(model, data)
        mujoco.mj_fullM(model, mass, data.qM)
        acceleration = (v[i+1]-v[i])/dt
        corrected = acceleration + np.linalg.solve(mass, dt*model.dof_damping*acceleration)
        data.qacc[:] = corrected
        mujoco.mj_inverse(model, data)
        required.append(data.qfrc_inverse.copy())
        inverse_acceleration.append(corrected)
        local_surface, local_material, local_geometry = [], [], []
        for name in ('bfoot','ffoot'):
            center, surface, body = capsule(model, data, name)
            local_surface.append(surface[2])
            mujoco.mj_jac(model, data, jac, None, surface, body)
            local_material.append((jac@v[i])[[0,2]])
            mujoco.mj_jac(model, data, jac, None, center, body)
            local_geometry.append((jac@v[i])[[0,2]])
        gaps.append(local_surface);material.append(local_material);geometric.append(local_geometry)
        com_z.append(float(data.subtree_com[1,2]))
        total_normal = 0.
        force = np.empty(6)
        for j, contact in enumerate(data.contact):
            if 0 not in (contact.geom1,contact.geom2):
                continue
            mujoco.mj_contactForce(model,data,j,force)
            total_normal += force[0]
        normal.append(total_normal)
        if action is not None:
            expected=np.r_[np.zeros(3),action[i//5]*gears]
            force_error.append(float(abs(data.qfrc_inverse-expected).max()))
    required=np.asarray(required);gaps=np.asarray(gaps);material=np.asarray(material);geometric=np.asarray(geometric)
    instant_actions=required[:,3:]/gears
    held=instant_actions.reshape(-1,5,6).mean(1)
    variation=instant_actions-np.repeat(held,5,axis=0)
    force_scale=model.body_mass.sum()*np.array([9.81,9.81,9.81*.5])
    velocity=v[:-1,3:]
    damping=(model.dof_damping[3:]*velocity**2).sum(1)
    motor_power=(required[:,3:]*velocity).sum(1)
    pointwise_upper=(gears*abs(velocity)).sum(1)-damping
    uniform_upper=float(np.sum(gears**2/(4*model.dof_damping[3:])))
    band=max(2*model.geom_solimp[model.geom('bfoot').id,2],model.geom_margin[model.geom('bfoot').id])
    near=gaps<=band
    contact_velocity=material[near]
    closure=q[-1]-q[0];closure[0]=0
    z=np.asarray(com_z)
    com_acceleration=(np.roll(z,-1)-2*z+np.roll(z,1))/dt**2
    limits=model.jnt_range[3:]
    limit_excess=np.maximum(limits[:,0]-q[:,:][...,3:],0)+np.maximum(q[:,3:]-limits[:,1],0)
    row=dict(label=label,kinematic_seed=action is None,native_substeps=count,decisions=count//5,
             mean_horizontal_speed=float((q[-1,0]-q[0,0])/(count*dt)),
             torso_height_peak_to_peak=float(np.ptp(q[:-1,1])),torso_pitch_peak_to_peak=float(np.ptp(q[:-1,2])),
             com_height_peak_to_peak=float(np.ptp(z)),
             estimated_com_vertical_acceleration_rms=float(np.sqrt(np.mean(com_acceleration**2))),
             estimated_com_required_normal_peak=float(model.body_mass.sum()*(9.81+com_acceleration.max())),
             inverse_total_normal_peak=float(max(normal)),
             root_force_rms=np.sqrt(np.mean(required[:,:3]**2,axis=0)).tolist(),
             root_force_max_abs=abs(required[:,:3]).max(0).tolist(),
             normalized_root_force_rms=float(np.sqrt(np.mean((required[:,:3]/force_scale)**2))),
             required_motor_action_max_abs=abs(instant_actions).max(0).tolist(),
             required_motor_action_outside_bounds_fraction=float(np.mean(abs(instant_actions)>1+1e-6)),
             required_held_action_max_abs=abs(held).max(0).tolist(),
             required_within_decision_action_rms=float(np.sqrt(np.mean(variation**2))),
             required_within_decision_action_max_abs=float(abs(variation).max()),
             maximum_joint_speed=abs(velocity).max(0).tolist(),
             maximum_soft_joint_limit_excess=limit_excess.max(0).tolist(),
             native_inverse_force_max_error=max(force_error) if force_error else None,
             mean_damping_power=float(damping.mean()),required_mean_motor_power=float(motor_power.mean()),
             required_mean_motor_net_damping_power=float((motor_power-damping).mean()),
             bounded_motor_net_power_uniform_upper=uniform_upper,
             bounded_motor_net_power_at_seed_mean_upper=float(pointwise_upper.mean()),
             minimum_foot_gaps=gaps.min(0).tolist(),near_ground_band=float(band),near_ground_samples=int(near.sum()),
             near_ground_material_tangential_velocity_rms=float(np.sqrt(np.mean(contact_velocity[:,0]**2))) if len(contact_velocity) else None,
             near_ground_material_normal_velocity_rms=float(np.sqrt(np.mean(contact_velocity[:,1]**2))) if len(contact_velocity) else None,
             position_cycle_defect=closure.tolist(),velocity_cycle_defect=(v[-1]-v[0]).tolist(),
             kinematic_residual_max=float(abs(q[1:]-q[:-1]-dt*v[1:]).max()),
             q=q.tolist(),v=v.tolist(),required_generalized_forces=required.tolist(),
             required_held_actions=held.tolist(),foot_gaps=gaps.tolist(),
             foot_material_velocity=material.tolist(),foot_geometric_velocity=geometric.tolist(),
             com_z=z.tolist(),inverse_normal_force=normal)
    if seed_metadata is not None:row['seed_construction']=seed_metadata
    return row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--orbit',type=Path,default=Path('benchmarks/weight_programming_sol61/native_cycle_confirm_accepted_v1.json'))
    args=parser.parse_args();source=json.loads(args.orbit.read_text())
    if not source.get('confirmed'):raise ValueError('Need confirmed native source gait')
    orbit=source['realized'];env=gymnasium.make('HalfCheetah-v4');model,data=env.unwrapped.model,env.unwrapped.data
    initial=np.asarray(orbit['physics'][0]);data.qpos[:],data.qvel[:]=initial[1:10],initial[10:19]
    commands=np.asarray(orbit['tape']);q,v=[],[]
    before=time.perf_counter()
    for command in commands:
        data.ctrl[:]=command
        for _ in range(5):
            q.append(data.qpos.copy());v.append(data.qvel.copy());mujoco.mj_step(model,data)
    q.append(data.qpos.copy());v.append(data.qvel.copy());q,v=np.asarray(q),np.asarray(v)
    report=dict(protocol='gravity-similar cadence kinematic seeds and native inverse-force audits; not performance evidence',
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                source_sha256=hashlib.sha256(args.orbit.read_bytes()).hexdigest(),source_confirmed_pace=source['native_pace'],
                blas_environment={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')},audits=[])
    try:
        base=audit(model,data,q,v,commands,'native_12decision_positive_control');report['audits'].append(base)
        if base['native_inverse_force_max_error']>1e-5:raise RuntimeError('Native discrete inverse reconstruction failed')
        for decisions in (10,8):
            count=decisions*5;r=len(commands)/decisions
            interpolated=np.asarray([interpolate(q,v,i*(len(q)-1)/count,model.opt.timestep) for i in range(count+1)])
            proposed=interpolated.copy()
            proposed[:,1]=q[:-1,1].mean()+(proposed[:,1]-q[:-1,1].mean())/r**2
            proposed[:,2]=q[:-1,2].mean()+(proposed[:,2]-q[:-1,2].mean())/r**2
            residuals,iterations,targets,old_gaps=[],[],[],[]
            reach_excess,root_lowering=[],[]
            band=max(2*model.geom_solimp[model.geom('bfoot').id,2],model.geom_margin[model.geom('bfoot').id])
            for i,old in enumerate(interpolated):
                geometry(model,data,old)
                target=np.asarray([capsule(model,data,name)[1][[0,2]] for name in ('bfoot','ffoot')])
                endpoint_signs=[float(np.copysign(1.,data.geom_xmat[model.geom(name).id].reshape(3,3)[2,2]))
                                for name in ('bfoot','ffoot')]
                old_gaps.append(target[:,1].copy())
                target[:,0]+=proposed[i,0]-old[0]
                # Preserve native penetration and small positive contact gaps.
                target[:,1]=np.where(target[:,1]<=band,target[:,1],band+(target[:,1]-band)/r**2)
                geometry(model,data,proposed[i])
                local_excess,local_lowering=[],[]
                for leg,prefix in enumerate(('b','f')):
                    geom=model.geom(prefix+'foot');axis=np.empty(9)
                    mujoco.mju_quat2Mat(axis,model.geom_quat[geom.id])
                    endpoint=model.geom_pos[geom.id]-endpoint_signs[leg]*model.geom_size[geom.id,1]*axis.reshape(3,3)[:,2]
                    reach=(np.linalg.norm(model.body_pos[model.body(prefix+'shin').id])
                           +np.linalg.norm(model.body_pos[model.body(prefix+'foot').id])+np.linalg.norm(endpoint))
                    hip=data.xpos[model.body(prefix+'thigh').id][[0,2]]
                    center_target=target[leg]+[0.,model.geom_size[geom.id,0]]
                    arm=center_target-hip
                    local_excess.append(max(0.,float(np.linalg.norm(arm)-reach)))
                    vertical=np.sqrt(max(0.,reach**2-arm[0]**2))
                    local_lowering.append(max(0.,float(hip[1]-center_target[1]-vertical)))
                reach_excess.append(local_excess);root_lowering.append(local_lowering)
                proposed[i],residual,evaluations=leg_ik(model,data,proposed[i],target,endpoint_signs)
                targets.append(target);residuals.append(residual);iterations.append(evaluations)
            displacement=q[-1,0]-q[0,0]
            previous=proposed[-2].copy();previous[0]-=displacement
            velocities=np.vstack(((proposed[0]-previous)/model.opt.timestep,np.diff(proposed,axis=0)/model.opt.timestep))
            metadata=dict(speed_factor=r,root_oscillation_factor=1/r**2,root_velocity_factor=1/r,
                          ik_max_error=float(abs(np.asarray(residuals)).max()),ik_geometry_evaluations=int(sum(iterations)),
                          foot_world_targets=np.asarray(targets).tolist(),interpolated_old_foot_gaps=np.asarray(old_gaps).tolist(),
                          ik_nullspace='Minimum-norm local Jacobian steps from native interpolated pose; no joint or torso pose bounds.',
                          ik_landmark='Original native lowest endcap identity retained per phase; actual minimum gap audited independently.',
                          unconstrained_planar_reach_excess=np.asarray(reach_excess).tolist(),
                          maximum_unconstrained_planar_reach_excess=float(np.max(reach_excess)),
                          necessary_uniform_root_lowering=float(np.max(root_lowering)),
                          reach_bound='Sum of native link lengths to retained material endcap; ignores joint limits, hence necessary only.',
                          velocity_definition='Backward position difference divided by native dt; exact semiimplicit kinematic consistency.',
                          contact_band=band,root_scaling='Torso root, not whole-body COM; COM motion audited separately.')
            row=audit(model,data,proposed,velocities,None,f'gravity_similar_{decisions}decision_seed',metadata)
            report['audits'].append(row)
            print(row['label'],'root_rms',row['root_force_rms'],'maxaction',row['required_motor_action_max_abs'],
                  'ikerror',metadata['ik_max_error'],flush=True)
    finally:
        report['native_ms']=(time.perf_counter()-before)*1000
        args.output.write_text(json.dumps(report,indent=2)+'\n');env.close()
        print('native_ms',report['native_ms'])


if __name__=='__main__':main()

"""Two tiny fixed-weight tests releasing the interior centrifugal shape cage.

From the identical original restored launch, one policy has six zero weights;
the other has six velocity weights2D/gear followed by tanh. Native springs,
damping and joint stops determine actual shape and angular-speed evolution.
No body model, qshape target, phase clock, neural asset or optimizer is inside
the deployed activation. Two declared causal structural ablations, no gainsweep.
Restored-state results are not ordinary-reset scores.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import time
from pathlib import Path

import gymnasium
import mujoco
import numpy as np

from analysis.weight_programming_sol61.native_planar_geometry_v1 import PlanarGeometry
from analysis.weight_programming_sol61.native_spoke_replay_v1 import energy


def policy(raw17,velocity_weights):
    """Only public observation and six frozen FP32 scalars; physical bounds."""
    raw=np.asarray(raw17,np.float32)
    return np.tanh(velocity_weights*raw[11:17]).astype(np.float32)


def metrics(geometry,data):
    com=geometry.total_com(data.qpos,order=1)
    return dict(COMposition=com.position.tolist(),COMvelocity=(com.jacobian@data.qvel).tolist(),
        centroidal_Hy=float(geometry.centroidal_connection(data.qpos)@data.qvel),root_omega=float(data.qvel[2]))


def joint_limits(model,data):
    indices=np.flatnonzero(data.efc_type[:data.nefc]==int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT))
    return [dict(joint_id=int(data.efc_id[i]),joint_name=model.joint(int(data.efc_id[i])).name,
        state=int(data.efc_state[i]),distance=float(data.efc_pos[i]),force=float(data.efc_force[i])) for i in indices]


def main():
    root=Path('benchmarks/weight_programming_sol61')
    source=root/'native_spoke_replay_v2.npz'
    output=root/'programmed_passive_gyro_v1.json'
    contents=source.read_bytes()
    saved=np.load(io.BytesIO(contents))
    initial=saved['initial_state'].copy()
    originalshape=saved['qshape'].copy()
    env=gymnasium.make('HalfCheetah-v4');model,data=env.unwrapped.model,env.unwrapped.data
    before=time.perf_counter();deadline=before+.24
    geometry=PlanarGeometry(model)
    gear=model.actuator_gear[:,0].copy();damping=model.dof_damping[3:].copy()
    declared={'zero_motor_weights':np.zeros(6,np.float32),'active_velocity_elasticity':(2*damping/gear).astype(np.float32)}
    report=dict(protocol='Two declared restored-state720-decision fixed6-weight ablations; not full-reset scores',
        source=str(source),source_sha256=hashlib.sha256(contents).hexdigest(),
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),budget_ms=250,declared_horizon_each=720,
        runtime='tanh(six fixed velocity weights * public joint velocity); zero weights give exactly zero motor action. No model, optimizer, clock, body-shape target or lookahead.',
        initial_state=initial.tolist(),native_damping=damping.tolist(),motor_gears=gear.tolist(),
        native_joint_ranges=model.jnt_range[3:].tolist(),native_joint_stiffness=model.jnt_stiffness[3:].tolist(),
        hypothesis='Releasing an interior held shape may allow centrifugal extension/preload at native joint stops. Active2D has small-velocity growth after nativeD but saturates at motor limits; it can also flail or lose support.',
        contact_event_definition='First two new loaded floor-contact geom-pair activations; normal force>1e-6. May differ from full flight-to-stance cycles.',
        damping_work_protocol='Native implicit Euler right-endpoint -D*v_after dot joint displacement every native substep',
        arms={},blas_environment={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})
    arrays={}
    try:
        for name,weights in declared.items():
            if time.perf_counter()>deadline:
                report['arms'][name]=dict(status='combined_budget_before_arm',decisions=0,velocity_weights=weights.tolist())
                break
            armstart=time.perf_counter()
            mujoco.mj_resetData(model,data);data.qpos[:],data.qvel[:]=initial[:9],initial[9:];mujoco.mj_forward(model,data)
            initialenergy=energy(model,data)
            states=[];commands=[];rewards=[];works=[];dampworks=[];timings=[];limitrows=[];periodic=[]
            firstcontacts=[];windows=[];previousloaded=set()
            total_present=np.zeros(6,int);total_active=np.zeros(6,int);limit_impulse=np.zeros(6)
            force=np.empty(6)
            arm=dict(velocity_weights=weights.tolist(),initial_native_energy=initialenergy.tolist(),initial_body=metrics(geometry,data))
            report['arms'][name]=arm
            for tick in range(720):
                if time.perf_counter()>deadline:arm['status']='combined_native_budget_partial';break
                state=np.r_[data.qpos,data.qvel].copy();states.append(state)
                t=time.perf_counter_ns();command=policy(state[1:],weights);timings.append((time.perf_counter_ns()-t)/1000)
                commands.append(command)
                if not np.isfinite(command).all() or abs(data.qvel).max()>1e4:arm['status']='nonfinite_or_extreme_velocity_collapse';break
                data.ctrl[:]=command;x0=data.qpos[0];work=loss=0.
                present=np.zeros(6,int);active=np.zeros(6,int);impulse=np.zeros(6)
                for substep in range(5):
                    physicalstep=tick*5+substep
                    jointbefore=data.qpos[3:].copy();vbefore=data.qvel.copy()
                    pre=np.r_[data.qpos,data.qvel].copy() if len(firstcontacts)<2 else None
                    mujoco.mj_step(model,data)
                    displacement=data.qpos[3:]-jointbefore
                    work+=float((gear*command)@displacement);loss+=float((-damping*data.qvel[3:])@displacement)
                    limits=joint_limits(model,data)
                    for item in limits:
                        j=item['joint_id']-3
                        if 0<=j<6:
                            present[j]+=1;active[j]+=abs(item['force'])>1e-6;impulse[j]+=abs(item['force'])*model.opt.timestep
                    if len(firstcontacts)<2:
                        loaded=set()
                        for contactindex,contact in enumerate(data.contact):
                            if 0 not in (contact.geom1,contact.geom2):continue
                            mujoco.mj_contactForce(model,data,contactindex,force)
                            if force[0]<=1e-6:continue
                            pair=(int(contact.geom1),int(contact.geom2));loaded.add(pair)
                            if pair not in previousloaded and len(firstcontacts)<2:
                                firstcontacts.append(dict(physicalstep=physicalstep,decision=tick,substep=substep,time=physicalstep*model.opt.timestep,
                                    geoms=list(pair),names=[model.geom(pair[0]).name,model.geom(pair[1]).name],distance=float(contact.dist),
                                    contact_frame_force=force.copy().tolist(),before_state=pre.tolist(),after_state=np.r_[data.qpos,data.qvel].tolist(),
                                    joint_velocity_kick=(data.qvel[3:]-vbefore[3:]).tolist(),joint_limits=limits,
                                    root_constraint_force=data.qfrc_constraint[:3].tolist()))
                        previousloaded=loaded
                    if any(0<=physicalstep-event['physicalstep']<10 for event in firstcontacts):
                        windows.append(dict(physicalstep=physicalstep,state=np.r_[data.qpos,data.qvel].tolist(),joint_limits=limits))
                total_present+=present;total_active+=active;limit_impulse+=impulse
                limitrows.append(np.r_[present,active,impulse]);works.append(work);dampworks.append(loss)
                rewards.append(float((data.qpos[0]-x0)/.05-.1*command@command))
                if tick%12==11:periodic.append(dict(decision=tick+1,**metrics(geometry,data),native_energy=energy(model,data).tolist(),
                    cumulative_motor_work=float(sum(works)),cumulative_damping_work=float(sum(dampworks))))
            else:arm['status']='720_uninterrupted_fixed_policy_decisions_completed'
            finalenergy=energy(model,data)
            arm.update(decisions=len(rewards),initial_pace=float(np.mean(rewards[:48])) if rewards else None,
                late_pace=float(np.mean(rewards[-120:])) if rewards else None,total_turns=float((data.qpos[2]-initial[2])/(2*np.pi)),
                final_body=metrics(geometry,data),native_final_energy=finalenergy.tolist(),energy_change=float(finalenergy.sum()-initialenergy.sum()),
                motor_work=float(sum(works)),implicit_euler_damping_work=float(sum(dampworks)),
                final_joint_shape=data.qpos[3:].tolist(),shape_distance_from_original_rms=float(np.sqrt(np.mean((data.qpos[3:]-originalshape)**2))),
                total_joint_limit_constraint_samples=total_present.tolist(),total_joint_limit_positive_force_samples=total_active.tolist(),joint_limit_abs_torque_impulse=limit_impulse.tolist(),
                saturation_fraction=float(np.mean(abs(np.asarray(commands))>=1-1e-7)) if commands else None,
                first_two_contacts=firstcontacts,first_contact_jointlimit_windows=windows,periodic_body_energy=periodic,
                inference=dict(median_us=float(np.median(timings)) if timings else None,p95_us=float(np.percentile(timings,95)) if timings else None),
                native_ms=(time.perf_counter()-armstart)*1000)
            arrays.update({name+'__'+k:v for k,v in dict(velocity_weights=weights,states=np.asarray(states),actions=np.asarray(commands),rewards=np.asarray(rewards),
                motor_work=np.asarray(works),damping_work=np.asarray(dampworks),joint_limit_samples=np.asarray(limitrows),final_state=np.r_[data.qpos,data.qvel]).items()})
    finally:
        report['combined_native_ms']=(time.perf_counter()-before)*1000
        np.savez_compressed(output.with_suffix('.npz'),initial_state=initial,original_qshape=originalshape,**arrays)
        report['artifact_sha256']=hashlib.sha256(output.with_suffix('.npz').read_bytes()).hexdigest()
        report['combined_through_artifact_ms']=(time.perf_counter()-before)*1000
        output.write_text(json.dumps(report,indent=2)+'\n')
        for name,arm in report['arms'].items():print(name,json.dumps({k:v for k,v in arm.items() if k not in ('first_two_contacts','first_contact_jointlimit_windows','periodic_body_energy')},indent=2))
        print('combined_native_ms',report['combined_native_ms'],'through_artifact_ms',report['combined_through_artifact_ms']);env.close()


if __name__=='__main__':main()

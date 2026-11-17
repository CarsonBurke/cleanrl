"""Replay one source-free angular-speed-dependent centrifugal shape controller.

The original motor-feasible v1 six-angle shape is used without optimization.
Three native air calls identify its torque law when the v2 shape differs.
The only policy is FP32 clip(A*observed_root_omega**2+B). The start is an ideal
post-front-contact ballistic launch, with true COM outgoing velocity. Native
contacts, shape drift, motor work and energy decide what actually survives.
Restored-state scores are not ordinary-reset returns.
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

from analysis.weight_programming_sol61.native_centrifugal_spoke_v1 import Spoke


def energy(model,data):
    # Energy routines return zeros when the diagnostic enable flag is off.
    # Measure on independent data so neither solver warm-start nor trajectory
    # state is touched; restore the model flag before any physical step.
    observer=mujoco.MjData(model)
    observer.qpos[:],observer.qvel[:]=data.qpos,data.qvel
    previous=int(model.opt.enableflags)
    try:
        model.opt.enableflags=previous|int(mujoco.mjtEnableBit.mjENBL_ENERGY)
        mujoco.mj_forward(model,observer)
        mujoco.mj_energyPos(model,observer)
        mujoco.mj_energyVel(model,observer)
        return observer.energy.copy()
    finally:
        model.opt.enableflags=previous


def main():
    root=Path('benchmarks/weight_programming_sol61')
    output=root/'native_spoke_replay_v1.json'
    paths={name:root/(name+'.npz') for name in ('native_centrifugal_spoke_v1','native_centrifugal_spoke_v2')}
    snapshots={name:path.read_bytes() for name,path in paths.items()}
    saved={name:np.load(io.BytesIO(contents)) for name,contents in snapshots.items()}
    original=saved['native_centrifugal_spoke_v1']
    other=saved['native_centrifugal_spoke_v2']
    shape=original['qshape'].copy()
    shapehash=hashlib.sha256(shape.tobytes()).hexdigest()
    env=gymnasium.make('HalfCheetah-v4')
    model,data=env.unwrapped.model,env.unwrapped.data
    before=time.perf_counter()
    deadline=before+.22
    spoke=Spoke(model,deadline)
    omega=2*np.pi/.3
    spoke.omega=omega
    report=dict(protocol='One source-free native centrifugal rotor replay from ideal outgoing front-contact state; not reset performance',
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),budget_ms=250,
        inputs={name:dict(path=str(paths[name]),sha256=hashlib.sha256(contents).hexdigest()) for name,contents in snapshots.items()},
        qshape=shape.tolist(),qshape_sha256=shapehash,source_neural_policy=False,
        operating_omega=omega,operating_speed=spoke.speed,
        operating_point_criterion='Original declared period0.3 seconds, unchanged; no selection or grid.',
        policy='FP32 clip(A*FP32(observed root omega)**2+B,-1,1); no angle or joint feedback',
        motor_work='For each held interval, exact hinge work sum(gear*u)*(qjoint_after-qjoint_before); no power quadrature approximation',
        energy='Native mj_energyPos/mj_energyVel, unchanged physical model',
        blas_environment={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})
    states,commands,rewards,works,energies,shape_errors,com_velocities=[],[],[],[],[],[],[]
    traces=[]
    firstreaction=None
    try:
        same=np.array_equal(shape,other['qshape'])
        if same:
            slope,offset=other['motor_A'].copy(),other['motor_B'].copy()
            spoke.omega=omega
            reference=spoke.air(shape)
            report['coefficient_source']='Snapshot v2 NPZ with exact matching shape'
        else:
            spoke.omega=0.;zero=spoke.air(shape)
            spoke.omega=omega;reference=spoke.air(shape)
            slope=(reference['u']-zero['u'])/omega**2
            offset=zero['u']
            spoke.omega=omega/np.sqrt(2);check=spoke.air(shape)
            report['quadratic_identity_max_error']=float(abs(check['u']-(slope*spoke.omega**2+offset)).max())
            spoke.omega=omega
            report['coefficient_source']='Three native air calls for original v1 shape; v2 snapshot shape does not match'
        report['v2_shape_matches']=same
        report['motor_A'],report['motor_B']=slope.tolist(),offset.tolist()
        report['required_initial_air_u']=(slope*omega**2+offset).tolist()
        angles=np.mod(np.arctan2(reference['arms'][:,2],reference['arms'][:,0])+np.pi/2,2*np.pi)
        order=np.argsort(angles)
        sortedangles=angles[order]
        heights=reference['radii'][order]
        intervals=np.diff(np.r_[sortedangles,sortedangles[0]+2*np.pi])/omega
        outgoing=(np.roll(heights,-1)-heights)/intervals+.5*(-model.opt.gravity[2])*intervals
        frontindex=int(np.flatnonzero(order==1)[0])
        angle=float(sortedangles[frontindex])
        outgoing_vz=float(outgoing[frontindex])
        if outgoing_vz<=0:
            raise ValueError('The chosen front event must have positive outgoing COM velocity')
        q=np.r_[0.,0.,angle,shape]
        com=spoke.geometry.total_com(q,order=1)
        q[0]=-com.position[0]
        q[1]=heights[frontindex]-com.position[2]
        com=spoke.geometry.total_com(q,order=1)
        v=np.zeros(9)
        v[2]=omega
        v[0]=spoke.speed-com.jacobian[0,2]*omega
        v[1]=outgoing_vz-com.jacobian[2,2]*omega
        mujoco.mj_resetData(model,data)
        data.qpos[:],data.qvel[:]=q,v
        mujoco.mj_forward(model,data)
        initialstate=np.r_[q,v]
        initialenergy=energy(model,data)
        report['initial']=dict(state=initialstate.tolist(),com_position=com.position.tolist(),
            com_velocity=(com.jacobian@v).tolist(),front_support_height=float(heights[frontindex]),
            front_event_angle=angle,outgoing_com_vz=outgoing_vz,
            sorted_event_legs=[('bfoot','ffoot')[i] for i in order],
            event_intervals=intervals.tolist(),native_energy=initialenergy.tolist())
        a32,b32=slope.astype(np.float32),offset.astype(np.float32)
        gear=spoke.gears
        for tick in range(720):
            if time.perf_counter()>deadline:
                report['status']='native_wall_budget_partial_replay'
                break
            state=np.r_[data.qpos,data.qvel].copy()
            observed=np.float32(data.qvel[2])
            command=np.clip(a32*observed*observed+b32,np.float32(-1),np.float32(1)).astype(np.float32)
            if not np.isfinite(command).all() or abs(data.qvel).max()>1e4:
                report['status']='nonfinite_or_extreme_velocity_collapse'
                break
            states.append(state);commands.append(command)
            shape_errors.append(float(np.sqrt(np.mean((data.qpos[3:]-shape)**2))))
            c=spoke.geometry.total_com(data.qpos,order=1)
            com_velocities.append(c.jacobian@data.qvel)
            data.ctrl[:]=command
            qbefore=data.qpos.copy()
            details=[]
            for substep in range(5):
                pre=np.r_[data.qpos,data.qvel].copy() if tick<12 else None
                mujoco.mj_step(model,data)
                contacts=[]
                if tick<12 or firstreaction is None:
                    force=np.empty(6)
                    for k,contact in enumerate(data.contact):
                        mujoco.mj_contactForce(model,data,k,force)
                        contacts.append(dict(geoms=[int(contact.geom1),int(contact.geom2)],
                            names=[model.geom(contact.geom1).name,model.geom(contact.geom2).name],
                            distance=float(contact.dist),contact_frame_force=force.copy().tolist()))
                    loaded=[x for x in contacts if x['contact_frame_force'][0]>1e-6]
                    if firstreaction is None and loaded:
                        firstreaction=dict(decision=tick,native_substep=substep,time=(tick*5+substep)*model.opt.timestep,
                            contacts=loaded,root_constraint_force=data.qfrc_constraint[:3].tolist(),
                            state_before_native_substep=pre.tolist() if pre is not None else None)
                if tick<12:
                    details.append(dict(substep=substep,pre_state=pre.tolist(),contacts=contacts,
                        root_constraint_force=data.qfrc_constraint[:3].tolist()))
            work=float((gear*command)@(data.qpos[3:]-qbefore[3:]))
            works.append(work)
            rewards.append(float((data.qpos[0]-qbefore[0])/(5*model.opt.timestep)-.1*command@command))
            if tick<12:
                traces.append(dict(decision=tick,state_before=state.tolist(),command=command.tolist(),
                    state_after=np.r_[data.qpos,data.qvel].tolist(),motor_work=work,native_substeps=details))
            if tick%12==11:
                energies.append(dict(decision=tick+1,energy=energy(model,data).tolist(),
                    com_vx=float(com_velocities[-1][0]),omega=float(data.qvel[2]),
                    shape_error=shape_errors[-1],cumulative_motor_work=float(sum(works))))
        else:
            report['status']='720_uninterrupted_native_decisions_completed'
        finalenergy=energy(model,data)
        report['final']=dict(state=np.r_[data.qpos,data.qvel].tolist(),decisions=len(rewards),initial_pace=float(np.mean(rewards[:48])) if rewards else None,
            late_pace=float(np.mean(rewards[-120:])) if rewards else None,
            root_velocity=float(data.qvel[0]),root_omega=float(data.qvel[2]),pitch=float(data.qpos[2]),
            total_body_turns=float((data.qpos[2]-q[2])/(2*np.pi)),
            shape_error_rms=float(np.sqrt(np.mean((data.qpos[3:]-shape)**2))),
            maximum_shape_error=max(shape_errors) if shape_errors else None,
            saturation_fraction=float(np.mean(abs(np.asarray(commands))>=1-1e-7)) if commands else None,
            motor_work=float(sum(works)),native_energy=finalenergy.tolist(),
            native_total_energy_change=float(finalenergy.sum()-initialenergy.sum()),
            first_decision_omega_below_half_operating=next((i for i,s in enumerate(states) if s[11]<omega*.5),None))
        report['first_native_contact_reaction']=firstreaction
        report['first_twelve_decision_traces']=traces
        report['periodic_energy']=energies
        report['native_inverse_calls']=spoke.calls
    finally:
        report['native_ms']=(time.perf_counter()-before)*1000
        np.savez_compressed(output.with_suffix('.npz'),qshape=shape,motor_A=slope.astype(np.float32),motor_B=offset.astype(np.float32),
            initial_state=initialstate,final_state=np.r_[data.qpos,data.qvel],replay_states=np.asarray(states),replay_commands=np.asarray(commands),
            rewards=np.asarray(rewards),held_interval_motor_work=np.asarray(works),com_velocities=np.asarray(com_velocities))
        report['artifact_sha256']=hashlib.sha256(output.with_suffix('.npz').read_bytes()).hexdigest()
        report['wall_through_artifact_ms']=(time.perf_counter()-before)*1000
        output.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k not in ('first_twelve_decision_traces','periodic_energy')},indent=2))
        env.close()


if __name__=='__main__':
    main()

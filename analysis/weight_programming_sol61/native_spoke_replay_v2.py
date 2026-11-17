"""Counterprobe the identical rotor with model-derived viscous compensation.

Only D_joint*qdot_joint/gear is added to the frozen v1 air torque program.
Commands remain FP32, physically bounded, and held for five native steps.
This cancels the observed viscous torque algebraically before clipping, not
unobserved changes during the hold. Native substep work and real replay expose
whether impact recovery benefits. Restored-state scores are not reset returns.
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

from analysis.weight_programming_sol61.native_spoke_replay_v1 import energy
from analysis.weight_programming_sol61.native_planar_geometry_v1 import PlanarGeometry


def main():
    root=Path('benchmarks/weight_programming_sol61')
    source=root/'native_spoke_replay_v1.npz'
    output=root/'native_spoke_replay_v2.json'
    snapshot=source.read_bytes()
    saved=np.load(io.BytesIO(snapshot))
    shape,a,b,initial=(saved[k].copy() for k in ('qshape','motor_A','motor_B','initial_state'))
    baseline=json.loads(source.with_suffix('.json').read_text())
    env=gymnasium.make('HalfCheetah-v4')
    model,data=env.unwrapped.model,env.unwrapped.data
    before=time.perf_counter()
    deadline=before+.22
    geometry=PlanarGeometry(model)
    damping=model.dof_damping[3:].copy()
    gears=model.actuator_gear[:,0].copy()
    factor=(damping/gears).astype(np.float32)
    mujoco.mj_resetData(model,data)
    data.qpos[:],data.qvel[:]=initial[:9],initial[9:]
    mujoco.mj_forward(model,data)
    initialenergy=energy(model,data)
    report=dict(protocol='One same-state native rotor counterprobe with model viscous compensation; not reset performance',
        source=str(source),source_sha256=hashlib.sha256(snapshot).hexdigest(),
        baseline_report_sha256=hashlib.sha256(source.with_suffix('.json').read_bytes()).hexdigest(),
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),budget_ms=250,
        qshape=shape.tolist(),motor_A=a.tolist(),motor_B=b.tolist(),initial_state=initial.tolist(),
        source_neural_policy=False,only_policy_change='Add model.dof_damping[3:]*observed_joint_qvel/gear, then clip full motor bounds and round FP32',
        native_joint_damping=damping.tolist(),native_motor_gears=gears.tolist(),
        held_action_caveat='Viscous compensation is exact at observed decision velocity before clipping. It is held for five steps, so neither changing velocity nor clipped torque is fully compensated.',
        motor_work_protocol='Exact held hinge work: sum(gear*u)*joint-angle displacement, accumulated over native substeps',
        damping_work_protocol='Native implicit Euler right-endpoint damping force -D*v_after dotted with joint displacement at every native step; equivalent to -dt*sum(D*v_after^2)',
        initial_native_energy=initialenergy.tolist(),baseline_final=baseline['final'],
        blas_environment={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})
    states,commands,rewards,motorworks,dampingworks,compworks,shape_errors,comvels=[],[],[],[],[],[],[],[]
    firstreaction=None
    traces=[]
    periodic=[]
    try:
        for tick in range(720):
            if time.perf_counter()>deadline:
                report['status']='native_wall_budget_partial_replay'
                break
            state=np.r_[data.qpos,data.qvel].copy()
            omega=np.float32(data.qvel[2])
            base=a*omega*omega+b
            compensation=factor*data.qvel[3:].astype(np.float32)
            command=np.clip(base+compensation,np.float32(-1),np.float32(1)).astype(np.float32)
            clippedbase=np.clip(base,-1,1)
            if not np.isfinite(command).all() or abs(data.qvel).max()>1e4:
                report['status']='nonfinite_or_extreme_velocity_collapse'
                break
            states.append(state);commands.append(command)
            shape_errors.append(float(np.sqrt(np.mean((data.qpos[3:]-shape)**2))))
            comvels.append(geometry.total_com(data.qpos,order=1).jacobian@data.qvel)
            data.ctrl[:]=command
            x0=data.qpos[0]
            intervalmotor=intervaldamping=intervalcomp=0.
            details=[]
            for substep in range(5):
                jointbefore=data.qpos[3:].copy()
                pre=np.r_[data.qpos,data.qvel].copy() if tick<12 else None
                mujoco.mj_step(model,data)
                displacement=data.qpos[3:]-jointbefore
                work=float((gears*command)@displacement)
                loss=float((-damping*data.qvel[3:])@displacement)
                added=float((gears*(command-clippedbase))@displacement)
                intervalmotor+=work;intervaldamping+=loss;intervalcomp+=added
                contacts=[]
                if tick<12 or firstreaction is None:
                    force=np.empty(6)
                    for k,c in enumerate(data.contact):
                        mujoco.mj_contactForce(model,data,k,force)
                        contacts.append(dict(geoms=[int(c.geom1),int(c.geom2)],names=[model.geom(c.geom1).name,model.geom(c.geom2).name],
                            distance=float(c.dist),contact_frame_force=force.copy().tolist()))
                    loaded=[x for x in contacts if x['contact_frame_force'][0]>1e-6]
                    if firstreaction is None and loaded:
                        firstreaction=dict(decision=tick,native_substep=substep,time=(tick*5+substep)*model.opt.timestep,
                            contacts=loaded,state_before=pre.tolist() if pre is not None else None,
                            root_constraint_force=data.qfrc_constraint[:3].tolist())
                if tick<12:
                    details.append(dict(substep=substep,state_before=pre.tolist(),state_after=np.r_[data.qpos,data.qvel].tolist(),
                        motor_work=work,implicit_euler_damping_work=loss,contacts=contacts))
            motorworks.append(intervalmotor);dampingworks.append(intervaldamping);compworks.append(intervalcomp)
            rewards.append(float((data.qpos[0]-x0)/(5*model.opt.timestep)-.1*command@command))
            if tick<12:
                traces.append(dict(decision=tick,state_before=state.tolist(),command=command.tolist(),
                    clipped_base_command=clippedbase.tolist(),requested_compensation=compensation.tolist(),
                    state_after=np.r_[data.qpos,data.qvel].tolist(),motor_work=intervalmotor,
                    implicit_euler_damping_work=intervaldamping,native_substeps=details))
            if tick%12==11:
                periodic.append(dict(decision=tick+1,native_energy=energy(model,data).tolist(),
                    omega=float(data.qvel[2]),root_vx=float(data.qvel[0]),shape_error=shape_errors[-1],
                    cumulative_motor_work=float(sum(motorworks)),cumulative_damping_work=float(sum(dampingworks)),
                    cumulative_added_motor_work_over_clipped_base=float(sum(compworks))))
        else:
            report['status']='720_uninterrupted_native_decisions_completed'
        finalenergy=energy(model,data)
        report['final']=dict(decisions=len(rewards),initial_pace=float(np.mean(rewards[:48])) if rewards else None,
            late_pace=float(np.mean(rewards[-120:])) if rewards else None,root_vx=float(data.qvel[0]),root_omega=float(data.qvel[2]),
            total_body_turns=float((data.qpos[2]-initial[2])/(2*np.pi)),
            shape_error_rms=float(np.sqrt(np.mean((data.qpos[3:]-shape)**2))),maximum_shape_error=max(shape_errors) if shape_errors else None,
            native_energy=finalenergy.tolist(),native_total_energy_change=float(finalenergy.sum()-initialenergy.sum()),
            motor_work=float(sum(motorworks)),implicit_euler_damping_work=float(sum(dampingworks)),
            added_motor_work_over_clipped_base=float(sum(compworks)),
            saturation_fraction=float(np.mean(abs(np.asarray(commands))>=1-1e-7)) if commands else None,
            first_decision_omega_below_half_operating=next((i for i,s in enumerate(states) if s[11]<initial[11]*.5),None))
        report['first_native_contact_reaction']=firstreaction
        report['first_twelve_decision_traces']=traces
        report['periodic_energy_work']=periodic
    finally:
        report['native_ms']=(time.perf_counter()-before)*1000
        np.savez_compressed(output.with_suffix('.npz'),qshape=shape,motor_A=a,motor_B=b,initial_state=initial,
            final_state=np.r_[data.qpos,data.qvel],replay_states=np.asarray(states),replay_commands=np.asarray(commands),
            rewards=np.asarray(rewards),held_interval_motor_work=np.asarray(motorworks),
            native_euler_damping_work=np.asarray(dampingworks),added_work_over_clipped_base=np.asarray(compworks),
            com_velocities=np.asarray(comvels),native_joint_damping=damping)
        report['artifact_sha256']=hashlib.sha256(output.with_suffix('.npz').read_bytes()).hexdigest()
        report['wall_through_artifact_ms']=(time.perf_counter()-before)*1000
        output.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k not in ('first_twelve_decision_traces','periodic_energy_work','baseline_final')},indent=2))
        env.close()


if __name__=='__main__':
    main()

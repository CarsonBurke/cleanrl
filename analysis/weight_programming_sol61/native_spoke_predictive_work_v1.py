"""One-lookahead held-work activation for the source-free centrifugal rotor.

A scratch five-step forecast under the v2 base policy supplies joint
 displacement and native energy loss. The smallest action displacement meeting
that predicted work requirement is found by bounded scalar water filling.
The horizon is declared180 decisions; lookahead is prototype actor overhead,
not a cheap final compiled-controller claim. Restored-state only.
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


TARGET_ENERGY=4900.131943033904
HORIZON=180
LATE_WINDOW=60
RESTORATION_PERIOD=.3


def work_projection(base,w,requested):
    current=float(w@base)
    maximum=float(abs(w).sum())
    if current>=requested:
        return base.copy(),dict(mode='base_sufficient',iterations=0,maximum_work=maximum)
    if requested>=maximum:
        answer=np.where(w>0,1.,np.where(w<0,-1.,base))
        return answer,dict(mode='request_exceeds_authority',iterations=0,maximum_work=maximum)
    nonzero=abs(w)>0
    distances=np.where(w[nonzero]>0,1-base[nonzero],1+base[nonzero])
    high=float(np.max(distances/abs(w[nonzero])))
    low=0.
    for _ in range(30):
        mid=.5*(low+high)
        if float(w@np.clip(base+mid*w,-1,1))<requested:
            low=mid
        else:
            high=mid
    answer=np.clip(base+high*w,-1,1)
    return answer,dict(mode='water_filled',iterations=30,maximum_work=maximum,lagrange=high,
        predicted_constraint_slack=float(w@answer-requested))


def main():
    root=Path('benchmarks/weight_programming_sol61')
    source=root/'native_spoke_replay_v2.npz'
    output=root/'native_spoke_predictive_work_v1.json'
    snapshot=source.read_bytes()
    saved=np.load(io.BytesIO(snapshot))
    shape,a,b,initial=(saved[k].copy() for k in ('qshape','motor_A','motor_B','initial_state'))
    env=gymnasium.make('HalfCheetah-v4')
    model,data=env.unwrapped.model,env.unwrapped.data
    before=time.perf_counter()
    deadline=before+.22
    geometry=PlanarGeometry(model)
    scratch=mujoco.MjData(model)
    damping=model.dof_damping[3:].copy()
    gear=model.actuator_gear[:,0].copy()
    factor=(damping/gear).astype(np.float32)
    mujoco.mj_resetData(model,data)
    data.qpos[:],data.qvel[:]=initial[:9],initial[9:]
    mujoco.mj_forward(model,data)
    initialenergy=energy(model,data)
    report=dict(protocol='Single180-decision source-free predictive-work prototype from restored launch; no reset return',
        source=str(source),source_sha256=hashlib.sha256(snapshot).hexdigest(),
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),budget_ms=250,
        declared_horizon=HORIZON,late_window=LATE_WINDOW,energy_target=TARGET_ENERGY,
        target_provenance='Physical energy of the fixed original launch state, encoded as one constant before this probe',
        restoration_period=RESTORATION_PERIOD,initial_state=initial.tolist(),qshape=shape.tolist(),
        initial_native_energy=initialenergy.tolist(),
        base_policy='Original FP32 A*Omega^2+B plus exact model D*qdot/gear, clipped full motor box',
        activation='One five-native-step base-policy forecast; least Euclidean action displacement satisfying predicted held work, or maxwork saturation when impossible',
        actor_cost='One scratch five-step native forecast and isolated native energy measurements per decision, plus <=30 scalar water-fill iterations; prototype, not compiled deployment cost',
        motor_work_protocol='Exact held torque dotted with actual joint displacement per native substep',
        damping_work_protocol='Implicit Euler right-endpoint -D*v_after dotted with actual joint displacement per native substep',
        physics='Scratch caches reset each decision. ENERGY flag temporary only during isolated observer evaluations, restored before all world/scratch integration.',
        blas_environment={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})
    states,commands,rewards,motorworks,dampingworks,forecastcosts,shapes,comvels=[],[],[],[],[],[],[],[]
    diagnostics=[]
    traces=[]
    firstreaction=None
    try:
        for tick in range(HORIZON):
            if time.perf_counter()>deadline:
                report['status']='native_wall_budget_partial_replay'
                break
            lookahead_start=time.perf_counter()
            state=np.r_[data.qpos,data.qvel].copy()
            omega=np.float32(data.qvel[2])
            base=np.clip(a*omega*omega+b+factor*data.qvel[3:].astype(np.float32),-1,1).astype(np.float32)
            e_before=float(energy(model,data).sum())
            # Translation is deliberately omitted in public raw17 forecast.
            mujoco.mj_resetData(model,scratch)
            scratch.qpos[:]=np.r_[0.,data.qpos[1:]]
            scratch.qvel[:]=data.qvel
            scratch.ctrl[:]=base
            scratch.qacc_warmstart[:]=0
            forecast_joint_initial=scratch.qpos[3:].copy()
            mujoco.mj_step(model,scratch,nstep=5)
            displacement=scratch.qpos[3:]-forecast_joint_initial
            w=gear*displacement
            basework=float(w@base)
            e_after_base=float(energy(model,scratch).sum())
            loss=max(0.,e_before+basework-e_after_base)
            requested=loss+(TARGET_ENERGY-e_before)*(5*model.opt.timestep)/RESTORATION_PERIOD
            selected,projection=work_projection(base.astype(float),w,requested)
            command=np.clip(selected,-1,1).astype(np.float32)
            predictedwork=float(w@command)
            cost_us=(time.perf_counter()-lookahead_start)*1e6
            forecastcosts.append(cost_us)
            if not np.isfinite(command).all() or abs(data.qvel).max()>1e4:
                report['status']='nonfinite_or_extreme_velocity_collapse'
                break
            states.append(state);commands.append(command)
            shapes.append(float(np.sqrt(np.mean((data.qpos[3:]-shape)**2))))
            comvels.append(geometry.total_com(data.qpos,order=1).jacobian@data.qvel)
            data.ctrl[:]=command
            x0=data.qpos[0]
            work=damp=0.
            for substep in range(5):
                jointbefore=data.qpos[3:].copy()
                pre=np.r_[data.qpos,data.qvel].copy() if tick<12 else None
                mujoco.mj_step(model,data)
                actual_displacement=data.qpos[3:]-jointbefore
                work+=float((gear*command)@actual_displacement)
                damp+=float((-damping*data.qvel[3:])@actual_displacement)
                if firstreaction is None:
                    force=np.empty(6)
                    loaded=[]
                    for k,contact in enumerate(data.contact):
                        mujoco.mj_contactForce(model,data,k,force)
                        if force[0]>1e-6:
                            loaded.append(dict(geoms=[int(contact.geom1),int(contact.geom2)],distance=float(contact.dist),force=force.copy().tolist()))
                    if loaded:
                        firstreaction=dict(decision=tick,substep=substep,contacts=loaded,state_before=pre.tolist() if pre is not None else None)
            motorworks.append(work);dampingworks.append(damp)
            rewards.append(float((data.qpos[0]-x0)/(5*model.opt.timestep)-.1*command@command))
            afterenergy=energy(model,data)
            diagnostics.append(dict(decision=tick,energy_before=e_before,predicted_base_energy_after=e_after_base,
                predicted_base_work=basework,predicted_passive_loss=loss,requested_work=requested,
                predicted_selected_work=predictedwork,actual_work=work,work_prediction_error=work-predictedwork,
                actual_damping_work=damp,native_energy_after=afterenergy.tolist(),
                base_command=base.tolist(),command=command.tolist(),lookahead_microseconds=cost_us,projection=projection,
                omega=float(data.qvel[2]),root_vx=float(data.qvel[0]),shape_rms=shapes[-1]))
            if tick<12:
                traces.append(dict(decision=tick,state_before=state.tolist(),state_after=np.r_[data.qpos,data.qvel].tolist(),
                    forecast_state=np.r_[scratch.qpos,scratch.qvel].tolist(),forecast_joint_displacement=displacement.tolist()))
        else:
            report['status']='180_uninterrupted_native_decisions_completed'
        finalenergy=energy(model,data)
        report['final']=dict(decisions=len(rewards),initial_pace=float(np.mean(rewards[:48])) if rewards else None,
            late_pace=float(np.mean(rewards[-LATE_WINDOW:])) if rewards else None,
            root_vx=float(data.qvel[0]),root_omega=float(data.qvel[2]),
            total_body_turns=float((data.qpos[2]-initial[2])/(2*np.pi)),
            shape_error_rms=float(np.sqrt(np.mean((data.qpos[3:]-shape)**2))),maximum_shape_error=max(shapes+[float(np.sqrt(np.mean((data.qpos[3:]-shape)**2)))]) if shapes else None,
            native_energy=finalenergy.tolist(),energy_change=float(finalenergy.sum()-initialenergy.sum()),
            motor_work=float(sum(motorworks)),implicit_euler_damping_work=float(sum(dampingworks)),
            saturation_fraction=float(np.mean(abs(np.asarray(commands))>=1-1e-7)) if commands else None,
            mean_lookahead_microseconds=float(np.mean(forecastcosts)) if forecastcosts else None,
            max_lookahead_microseconds=max(forecastcosts) if forecastcosts else None,
            work_prediction_rmse=float(np.sqrt(np.mean([(d['actual_work']-d['predicted_selected_work'])**2 for d in diagnostics]))) if diagnostics else None,
            impossible_request_fraction=float(np.mean([d['projection']['mode']=='request_exceeds_authority' for d in diagnostics])) if diagnostics else None)
        report['decision_diagnostics']=diagnostics
        report['first_twelve_decision_traces']=traces
        report['first_native_contact_reaction']=firstreaction
    finally:
        report['native_ms']=(time.perf_counter()-before)*1000
        np.savez_compressed(output.with_suffix('.npz'),qshape=shape,motor_A=a,motor_B=b,initial_state=initial,
            final_state=np.r_[data.qpos,data.qvel],replay_states=np.asarray(states),replay_commands=np.asarray(commands),
            rewards=np.asarray(rewards),held_interval_motor_work=np.asarray(motorworks),native_euler_damping_work=np.asarray(dampingworks),
            com_velocities=np.asarray(comvels))
        report['artifact_sha256']=hashlib.sha256(output.with_suffix('.npz').read_bytes()).hexdigest()
        report['wall_through_artifact_ms']=(time.perf_counter()-before)*1000
        output.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k not in ('decision_diagnostics','first_twelve_decision_traces','first_native_contact_reaction')},indent=2))
        env.close()


if __name__=='__main__':
    main()

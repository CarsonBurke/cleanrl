"""Counterprobe the frozen affine controller with exact bounded motor solves.

Reference, scale, cost, gains and model come unchanged from v1. Only its five
projected motor iterations are replaced by diagonally scaled Cholesky/BVLS.
Commands are rounded to FP32. This diagnostic CPU QP is not a deployment-speed
claim; restored-state replay is not a benchmark return.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import gymnasium
import mujoco
import numpy as np
from scipy.optimize import lsq_linear
from scipy.linalg import solve_triangular

from analysis.weight_programming_sol61.native_affine_cycle_feedback_v1 import wrap_difference


def check_riccati(a,b,d):
    p,linear=np.eye(17),np.zeros(17)
    history=[]
    for sweep in range(61):
        oldp,oldlinear=p.copy(),linear.copy()
        for i in reversed(range(len(a))):
            h=.08*np.eye(6)+b[i].T@p@b[i]
            g=b[i].T@p@a[i]
            offset=p@d[i]+linear
            solved=np.linalg.solve(h,np.column_stack((g,b[i].T@offset)))
            p=np.eye(17)+a[i].T@p@a[i]-g.T@solved[:,:17]
            p=.5*(p+p.T)
            linear=a[i].T@offset-g.T@solved[:,17]
        if sweep>=59:
            history.append(dict(sweep=sweep+1,value_absolute_max=float(abs(p-oldp).max()),
                affine_absolute_max=float(abs(linear-oldlinear).max()),
                value_relative_max=float(abs(p-oldp).max()/max(1.,abs(oldp).max())),
                affine_relative_max=float(abs(linear-oldlinear).max()/max(1.,abs(oldlinear).max()))))
        if sweep==59:
            finalp,finallinear=p.copy(),linear.copy()
    return history,finalp,finallinear


def prepare_qp(h):
    inverse_scale=1/np.sqrt(np.diag(h))
    scaled=h*inverse_scale[:,None]*inverse_scale[None,:]
    return inverse_scale,scaled,np.linalg.cholesky(scaled)


def box_qp(prepared,g,lower,upper):
    inverse_scale,h,factor=prepared
    sg=g*inverse_scale
    low,high=lower/inverse_scale,upper/inverse_scale
    target=solve_triangular(factor,-sg,lower=True,check_finite=False)
    answer=lsq_linear(factor.T,target,bounds=(low,high),method='bvls',tol=1e-12,max_iter=100)
    z=answer.x
    projected=z-np.clip(z-(h@z+sg),low,high)
    relative=float(abs(projected).max()/max(1.,abs(z).max()+abs(sg).max()))
    if not np.isfinite(relative) or relative>1e-10:
        raise np.linalg.LinAlgError(f'Scaled box QP relative KKT {relative}')
    return np.clip(inverse_scale*z,lower,upper),relative,answer.nit


def main():
    root=Path('benchmarks/weight_programming_sol61')
    source=root/'native_affine_cycle_feedback_v1.npz'
    output=root/'native_affine_cycle_feedback_v2.json'
    saved=np.load(source)
    policy_keys=('path','tape','scale','hessian','gradient','constant','gain','feedforward',
                 'transition','projected_gradient','projected_constant')
    policy={key:saved[key].copy() for key in policy_keys}
    a,b,d=(saved[key] for key in ('model_a','model_b','defect'))
    initial=saved['replay_states'][0].copy()
    env=gymnasium.make('HalfCheetah-v4')
    model,data=env.unwrapped.model,env.unwrapped.data
    before=time.perf_counter()
    deadline=before+.215
    report=dict(protocol='Same frozen FP32 affine policy, exact bounded motor QP counterprobe; restored state, not reset return',
        source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),budget_ms=250,
        changed='Only runtime projected motor solve replaced by exact scaled BVLS; action rounded FP32',
        blas_environment={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})
    trajectory,commands,rewards,errors,relatives,iterations=[],[],[],[],[],[]
    diagnostics=[]
    extra={}
    try:
        convergence,finalp,finallinear=check_riccati(a,b,d)
        report['riccati_exact_cycle_residual']=convergence
        report['riccati60_underconverged_absolute_1e9']=max(convergence[0]['value_absolute_max'],convergence[0]['affine_absolute_max'])>=1e-9
        report['riccati60_underconverged_relative_1e9']=max(convergence[0]['value_relative_max'],convergence[0]['affine_relative_max'])>=1e-9
        extra=dict(riccati60_value=finalp,riccati60_linear=finallinear)
        prepared=[prepare_qp(h.astype(float)) for h in policy['hessian']]
        mujoco.mj_resetData(model,data)
        data.qpos[:],data.qvel[:]=initial[:9],initial[9:]
        mujoco.mj_forward(model,data)
        for tick in range(720):
            if time.perf_counter()>deadline:
                report['status']='native_replay_budget_partial'
                break
            phase=tick%12
            state=np.r_[data.qpos,data.qvel]
            raw=state[1:].astype(np.float32)
            error=raw-policy['path'][phase]
            error[1]=(error[1]+np.float32(np.pi))%np.float32(2*np.pi)-np.float32(np.pi)
            error/=policy['scale']
            base=policy['tape'][phase].astype(float)
            gradient=policy['gradient'][phase].astype(float)@error.astype(float)+policy['constant'][phase].astype(float)
            delta,relative,nit=box_qp(prepared[phase],gradient,-1-base,1-base)
            command=(base+delta).astype(np.float32)
            if not np.isfinite(command).all() or abs(data.qvel).max()>1e4:
                report['status']='clear_nonfinite_or_velocity_collapse'
                break
            trajectory.append(state);commands.append(command);errors.append(float(np.sqrt(np.mean(error**2))))
            relatives.append(relative);iterations.append(nit)
            data.ctrl[:]=command
            x0=data.qpos[0]
            mujoco.mj_step(model,data,nstep=5)
            following=np.r_[data.qpos,data.qvel]
            rewards.append(float((following[0]-x0)/(5*model.opt.timestep)-.1*command@command))
            if tick<10:
                prediction=a[phase]@error+b[phase]@(command.astype(float)-base)+d[phase]
                next_error=wrap_difference(following[1:]-policy['path'][(phase+1)%12])/policy['scale']
                diagnostics.append(dict(tick=tick,state=state.tolist(),command=command.tolist(),actual_next_state=following.tolist(),
                    reference_defect=d[phase].tolist(),linear_predicted_next_normalized_error=prediction.tolist(),
                    actual_next_normalized_error=next_error.tolist(),
                    local_model_prediction_error_rms=float(np.sqrt(np.mean((next_error-prediction)**2))),
                    normalized_error=error.astype(float).tolist(),relative_motor_kkt=relative))
        else:
            report['status']='720_uninterrupted_native_decisions_completed'
    except np.linalg.LinAlgError as exception:
        report['status']=str(exception)
    finally:
        report['replay']=dict(completed_decisions=len(rewards),
            initial_pace=float(np.mean(rewards[:48])) if rewards else None,
            late_pace=float(np.mean(rewards[-120:])) if rewards else None,
            first_error_over_one=next((i for i,e in enumerate(errors) if e>1),None),
            final_normalized_error=errors[-1] if errors else None,
            maximum_relative_motor_kkt=max(relatives) if relatives else None,
            saturation_fraction=float(np.mean(abs(np.asarray(commands))>=1-1e-7)) if commands else None,
            final_root_velocity=float(data.qvel[0]),final_pitch=float(data.qpos[2]),
            cycle_pace=[float(np.mean(rewards[i:i+12])) for i in range(0,len(rewards),12)],
            normalized_errors=errors,first_ten_steps=diagnostics)
        if len(trajectory)>=24:
            last=np.asarray(trajectory)[-12:,1:];previous=np.asarray(trajectory)[-24:-12,1:]
            report['replay']['last_two_cycles_recurrence_rms']=float(np.sqrt(np.mean((wrap_difference(last-previous)/policy['scale'])**2)))
        report['native_ms']=(time.perf_counter()-before)*1000
        np.savez_compressed(output.with_suffix('.npz'),**policy,**extra,model_a=a,model_b=b,defect=d,
            replay_states=np.asarray(trajectory),replay_actions=np.asarray(commands),replay_rewards=np.asarray(rewards))
        report['artifact_sha256']=hashlib.sha256(output.with_suffix('.npz').read_bytes()).hexdigest()
        # Reserve >30ms for artifact and JSON serialization within the 250ms task budget.
        report['wall_through_artifact_ms']=(time.perf_counter()-before)*1000
        output.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k!='replay'},indent=2))
        print(json.dumps({k:v for k,v in report['replay'].items() if k not in ('first_ten_steps','cycle_pace','normalized_errors')},indent=2))
        env.close()


if __name__=='__main__':
    main()

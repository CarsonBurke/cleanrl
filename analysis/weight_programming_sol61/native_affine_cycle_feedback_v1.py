"""Test finite defect-aware periodic feedback around an approximate native cycle.

The reference need not close exactly: its measured native defects enter an
otherwise conventional affine periodic LQR value. One declared R=.08I and five
FP32 projected torque-QP iterations use the complete physical motor bounds.
Only uninterrupted native replay establishes whether a nearby orbit survives.
Restored-state diagnostics are not ordinary-reset returns.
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
from mujoco.rollout import rollout


def full_step(model, data, states, actions):
    result, _ = rollout(model, data, np.ascontiguousarray(states),
                         np.ascontiguousarray(np.repeat(actions[:, None], 5, axis=1)))
    return result.reshape(len(states), 5, 18)[:, -1]


def wrap_difference(values):
    values = values.copy()
    values[..., 1] = (values[..., 1]+np.pi)%(2*np.pi)-np.pi
    return values


def local_model(model, data, states, actions, scale):
    physical = np.column_stack((states[:, 1:], actions))
    pairs = physical[:, None]+1e-6*np.r_[np.eye(23), -np.eye(23)][None]
    pairs[:, :, 17:] = np.clip(pairs[:, :, 17:], -1., 1.)
    denominator = (pairs[:, :23]-pairs[:, 23:]).diagonal(axis1=1, axis2=2)
    initial = np.empty((len(states), 46, 18))
    initial[:, :, 0] = states[:, None, 0]
    initial[:, :, 1:] = pairs[:, :, :17]
    final = full_step(model, data, initial.reshape(-1, 18), pairs[:, :, 17:].reshape(-1, 6))
    final = final[:, 1:].reshape(len(states), 46, 17)
    derivative = (wrap_difference(final[:, :23]-final[:, 23:])/denominator[:, :, None]).transpose(0,2,1)
    return derivative[:, :, :17]*scale[None,None]/scale[None,:,None], derivative[:, :, 17:]/scale[None,:,None]


def periodic_affine(a, b, defect, deadline):
    p, linear = np.eye(17), np.zeros(17)
    rows = [None]*len(a)
    history = []
    for sweep in range(60):
        if time.perf_counter() > deadline:
            raise TimeoutError('Budget ended during Riccati iteration')
        oldp, oldlinear = p.copy(), linear.copy()
        for phase in reversed(range(len(a))):
            h = .08*np.eye(6)+b[phase].T@p@b[phase]
            g = b[phase].T@p@a[phase]
            offset = p@defect[phase]+linear
            constant = b[phase].T@offset
            solution = np.linalg.solve(h,np.column_stack((g,constant)))
            k, feedforward = solution[:,:17], -solution[:,17]
            rows[phase] = (h,g,constant,k,feedforward)
            p = np.eye(17)+a[phase].T@p@a[phase]-g.T@k
            p = .5*(p+p.T)
            linear = a[phase].T@offset+g.T@feedforward
        dp, dl = float(abs(p-oldp).max()), float(abs(linear-oldlinear).max())
        history.append(dict(sweep=sweep+1, value_change=dp, affine_change=dl))
        if max(dp,dl)<1e-9:
            break
    closed = np.eye(17)
    for phase, row in enumerate(rows):
        closed = (a[phase]-b[phase]@row[3])@closed
    return rows, history, float(abs(np.linalg.eigvals(closed)).max())


def main():
    root = Path('benchmarks/weight_programming_sol61')
    source = root/'native_stance_warp_closure_v3.npz'
    scale_source = root/'orbit_new_branch_entry_v1.json'
    output = root/'native_affine_cycle_feedback_v1.json'
    saved = np.load(source)
    scale = np.asarray(json.loads(scale_source.read_text())['bank']['scale'])
    states = np.column_stack((saved['q'][::5],saved['v'][::5]))
    tape = saved['u']
    if len(states) != len(tape)+1 or len(tape)!=12:
        raise ValueError('Expected 12 held decisions and 13 boundary states')
    env = gymnasium.make('HalfCheetah-v4')
    model, data = env.unwrapped.model, env.unwrapped.data
    before = time.perf_counter()
    deadline = before+.24
    report = dict(protocol='Uninterrupted native FP32 affine cycle feedback from restored phase0; not a reset return',
                  source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  scale_source=str(scale_source), scale_sha256=hashlib.sha256(scale_source.read_bytes()).hexdigest(),
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  budget_ms=250, R=.08, Q='identity', projected_iterations=5,
                  torque_delta_bounds='physical full box: -1-u <= delta <= 1-u',
                  blas_environment={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})
    policy, arrays = {}, {}
    try:
        actual = full_step(model,data,states[:-1],tape)
        defect = wrap_difference(actual[:,1:]-states[1:,1:])/scale
        a,b = local_model(model,data,states[:-1],tape,scale)
        report['native_defect_rms'] = float(np.sqrt(np.mean(defect**2)))
        # A deterministic feasible direction checks physical FD and normalization.
        de = np.sin(np.arange(17)+1)*.1
        du = np.cos(np.arange(tape.size)).reshape(tape.shape)*.05
        du = np.where(tape>=1-1e-8,-abs(du),np.where(tape<=-1+1e-8,abs(du),du))
        eps = 1e-6
        perturbed = states[:-1].copy()
        perturbed[:,1:] += eps*scale*de
        outcome = full_step(model,data,perturbed,tape+eps*du)
        derivative = wrap_difference(outcome[:,1:]-actual[:,1:])/(scale*eps)
        predicted = np.einsum('tij,j->ti',a,de)+np.einsum('tij,tj->ti',b,du)
        report['model_directional_relative_error'] = float(np.linalg.norm(derivative-predicted)/max(np.linalg.norm(predicted),1e-12))
        if report['model_directional_relative_error'] > .01:
            report['status']='native_derivative_check_failed'
            return
        rows,history,radius = periodic_affine(a,b,defect,deadline)
        report['riccati_history'], report['linear_floquet_radius'] = history,radius
        report['riccati_converged'] = max(history[-1]['value_change'],history[-1]['affine_change'])<1e-9
        h,g,c,k,ff = [np.asarray(x) for x in zip(*rows)]
        curvature = np.linalg.eigvalsh(h)[:,-1]
        policy = {name:value.astype(np.float32) for name,value in dict(path=states[:-1,1:],tape=tape,scale=scale,
                    hessian=h,gradient=g,constant=c,gain=k,feedforward=ff,
                    transition=np.eye(6)[None]-h/curvature[:,None,None],
                    projected_gradient=g/curvature[:,None,None],projected_constant=c/curvature[:,None]).items()}
        arrays = dict(model_a=a,model_b=b,defect=defect)
        if not np.isfinite(radius) or radius>=1:
            report['status']='linear_periodic_feedback_unstable'
            return
        mujoco.mj_resetData(model,data)
        data.qpos[:],data.qvel[:]=states[0,:9],states[0,9:]
        mujoco.mj_forward(model,data)
        rewards,errors,actions,trajectory,kkt = [],[],[],[],[]
        for tick in range(720):
            if time.perf_counter()>deadline:
                report['status']='replay_wall_budget_partial'
                break
            phase=tick%12
            raw=np.r_[data.qpos[1:],data.qvel].astype(np.float32)
            error=raw-policy['path'][phase]
            error[1]=(error[1]+np.float32(np.pi))%np.float32(2*np.pi)-np.float32(np.pi)
            error/=policy['scale']
            base=policy['tape'][phase]
            lower,upper=np.float32(-1)-base,np.float32(1)-base
            delta=np.clip(-policy['gain'][phase]@error+policy['feedforward'][phase],lower,upper)
            gradient=policy['projected_gradient'][phase]@error+policy['projected_constant'][phase]
            for _ in range(5):
                delta=np.clip(policy['transition'][phase]@delta-gradient,lower,upper)
            command=base+delta
            full_gradient=policy['hessian'][phase]@delta+policy['gradient'][phase]@error+policy['constant'][phase]
            kkt.append(float(abs(delta-np.clip(delta-full_gradient,lower,upper)).max()))
            errors.append(float(np.sqrt(np.mean(error**2))))
            trajectory.append(np.r_[data.qpos,data.qvel].copy())
            actions.append(command.copy())
            if not np.isfinite(command).all() or abs(data.qvel).max()>1e4:
                report['status']='clear_nonfinite_or_velocity_collapse'
                break
            data.ctrl[:]=command
            x0=data.qpos[0]
            mujoco.mj_step(model,data,nstep=5)
            rewards.append(float((data.qpos[0]-x0)/(5*model.opt.timestep)-.1*command@command))
        else:
            report['status']='720_uninterrupted_native_decisions_completed'
        cycle_pace=[float(np.mean(rewards[i:i+12])) for i in range(0,len(rewards),12)]
        report['replay']=dict(decisions=len(rewards),initial_pace=float(np.mean(rewards[:48])),
            late_pace=float(np.mean(rewards[-120:])),maximum_normalized_error=max(errors),final_normalized_error=errors[-1],
            first_error_over_one=next((i for i,e in enumerate(errors) if e>1),None),
            maximum_runtime_projected_kkt=max(kkt),saturation_fraction=float(np.mean(abs(np.asarray(actions))>=1-1e-7)),
            cycle_pace=cycle_pace,normalized_errors=errors, final_root_velocity=float(data.qvel[0]),
            final_pitch=float(data.qpos[2]))
        if len(rewards)>=24:
            rawlast=np.asarray(trajectory)[-12:,1:]
            rawprevious=np.asarray(trajectory)[-24:-12,1:]
            report['replay']['last_two_cycles_recurrence_rms']=float(np.sqrt(np.mean((wrap_difference(rawlast-rawprevious)/scale)**2)))
        arrays.update(replay_states=np.asarray(trajectory),replay_actions=np.asarray(actions),replay_rewards=np.asarray(rewards))
    except TimeoutError as error:
        report['status']=str(error)
    finally:
        report['native_ms']=(time.perf_counter()-before)*1000
        np.savez_compressed(output.with_suffix('.npz'),**policy,**arrays)
        report['artifact_sha256']=hashlib.sha256(output.with_suffix('.npz').read_bytes()).hexdigest()
        output.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({key:value for key,value in report.items() if key not in ('riccati_history','replay')},indent=2))
        if 'replay' in report:
            print(json.dumps({k:v for k,v in report['replay'].items() if k not in ('cycle_pace','normalized_errors')},indent=2))
        env.close()


if __name__=='__main__':
    main()

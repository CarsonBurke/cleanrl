"""Synthesize fixed rotor weights/state using actual native cycle values.

The42-scalar observation-only policy is unchanged. Offline unknowns are its24
harmonic weights and17 free initial-state coordinates; the ideal ballistic
launch is an initializer, not a required endpoint. Six real held decisions
must return to that same state with one full body turn and target progress.
The synthesized state is an orbit-location artifact, never a runtime input.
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
from mujoco.rollout import rollout

from analysis.weight_programming_sol61.native_spoke_weight_program_v2 import policy,PERIOD,SPEED


class JointCycle:
    def __init__(self,model,initial,a,b,d,scale,deadline):
        self.model,self.data=model,mujoco.MjData(model)
        self.initialraw=initial[1:].copy()
        self.a,self.b,self.d,self.scale=a,b,d,scale
        self.deadline=deadline
        self.stride=PERIOD*SPEED
        self.winding=np.zeros(17);self.winding[1]=2*np.pi

    def advance(self,states,actions):
        out,_=rollout(self.model,self.data,np.ascontiguousarray(states),
            np.ascontiguousarray(np.repeat(actions[:,None],5,axis=1)))
        return out.reshape(len(states),5,18)[:,-1]

    def unpack(self,parameters):
        weights=parameters[...,:24].reshape(-1,6,4).astype(np.float32)
        raw=self.initialraw+parameters[...,24:]*self.scale
        return weights,raw

    def cycles(self,parameters):
        if time.perf_counter()>self.deadline:
            raise TimeoutError('bounded_offline_cycle_budget_exhausted')
        weights,raw=self.unpack(parameters)
        states=np.column_stack((np.zeros(len(raw)),raw))
        for _ in range(6):
            actions=policy(states[:,1:],self.a,self.b,self.d,weights)
            states=self.advance(states,actions)
        return np.column_stack(((states[:,1:]-raw-self.winding)/self.scale,
            states[:,0]/self.stride-1)),states


def summarize(program,parameters,r,terminal):
    _,raw=program.unpack(parameters[None])
    return dict(cycle_residual_rms=float(np.sqrt(np.mean(r**2))),normalized_terminal_state_rms=float(np.sqrt(np.mean(r[:17]**2))),
        normalized_progress_error=float(r[-1]),native_progress=float(terminal[0]),native_mean_speed=float(terminal[0]/PERIOD),
        pitch_rotation=float(terminal[2]-raw[0,1]),target_pitch_rotation=2*np.pi,
        orbit_initial_raw17=raw[0].tolist(),terminal_state=terminal.tolist(),normalized_residual=r.tolist())


def main():
    root=Path('benchmarks/weight_programming_sol61')
    source=root/'native_spoke_weight_program_v3.npz'
    output=root/'native_spoke_weight_program_v4.json'
    contents=source.read_bytes()
    saved=np.load(io.BytesIO(contents))
    initial,a,b,d,scale=(saved[k].copy() for k in ('initial_state','motor_A','motor_B','damping_over_gear','scale'))
    env=gymnasium.make('HalfCheetah-v4')
    before=time.perf_counter()
    deadline=before+.225
    program=JointCycle(env.unwrapped.model,initial,a,b,d,scale,before+.16)
    parameters=np.r_[saved['weights'].ravel().astype(float),np.zeros(17)]
    report=dict(protocol='Offline fixed-policy periodic-state synthesis; restored-state analysis only, no reset performer',
        source=str(source),source_sha256=hashlib.sha256(contents).hexdigest(),
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),budget_ms=250,
        deployed_policy_scalars=42,offline_unknowns=dict(harmonic_weights=24,free_initial_raw_state=17),
        runtime='Same current observation -> fixed42scalars/trig -> action; optimized orbit state is not a runtime input',
        state_bounds_or_pose_priors=False,rootx_gauge=0.,physical_weight_fd_epsilon=.001,physical_state_fd_epsilon=1e-6,
        ridge=.001,period_seconds=PERIOD,target_speed=SPEED,steps=[],
        blas_environment={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})
    accepted=[parameters.copy()]
    r=terminal=None
    lastmodel={}
    replaystates,replayactions,rewards=[],[],[]
    try:
        rs,ts=program.cycles(parameters[None]);r,terminal=rs[0],ts[0]
        report['initial']=summarize(program,parameters,r,terminal)
        repeat,_=program.cycles(parameters[None])
        report['repeat_baseline_residual_max_error']=float(abs(repeat[0]-r).max())
        report['repeat_baseline_cost_error']=abs(.5*float(repeat[0]@repeat[0])-.5*float(r@r))
        report['acceptance_rule']='Strict true native cycle-cost reduction exceeding measured repeat noise and8float64costULPs; no slope or vector-model cutoff.'
        for index in range(8):
            if time.perf_counter()>program.deadline-.014:
                report['optimization_status']='bounded_offline_budget_exhausted'
                break
            tick=time.perf_counter()
            if index==0:
                # Reuse exactly the failed direction/model supplied by v3.
                j=saved['cycle_jacobian'].copy()
                delta=saved['proposed_delta'].copy()
                report['first_direction_reused_exactly_from_source']=True
                report['source_linearization_baseline_residual_max_difference']=float(abs(saved['linearization_residual']-r).max())
            else:
                eps=np.r_[np.full(24,.001),1e-6/scale]
                perturb=np.diag(eps)
                packet=np.vstack((parameters,parameters+perturb,parameters-perturb))
                rs,ts=program.cycles(packet)
                r,terminal=rs[0],ts[0]
                j=((rs[1:42]-rs[42:])/np.diag(packet[1:42]-packet[42:])[:,None]).T
                norm=np.maximum(np.linalg.norm(j,axis=0),1e-10)
                scaled=j/norm
                delta=-np.linalg.solve(scaled.T@scaled+.001*np.eye(41),scaled.T@r)/norm
            mapped=j@delta
            lastmodel=dict(linearization_parameters=parameters.copy(),cycle_jacobian=j.copy(),
                proposed_delta=delta.copy(),linearization_residual=r.copy())
            closed=np.eye(17)+j[:17,24:]
            eigen=np.linalg.eigvals(closed)
            row=dict(index=index,checks=[],linear_floquet_radius=float(abs(eigen).max()),
                linear_floquet_eigenvalues=[[float(v.real),float(v.imag)] for v in eigen])
            report['steps'].append(row)
            amplitude=max(float(abs(delta[:24]).max()),float(abs(delta[24:]*scale).max()),1e-12)
            probe=min(.01,1e-4/amplitude)
            check,_=program.cycles((parameters+probe*delta)[None])
            half,_=program.cycles((parameters+.5*probe*delta)[None])
            actual=(check[0]-r)/probe
            half_actual=(half[0]-r)/(.5*probe)
            slope,half_slope=float(r@actual),float(r@half_actual)
            row['actual_directional_cost_slope'],row['half_probe_directional_cost_slope']=slope,half_slope
            row['directional_vector_model_relative_error']=float(np.linalg.norm(actual-mapped)/max(np.linalg.norm(mapped),1e-12))
            row['observed_slope_halving_difference']=abs(slope-half_slope)
            row['negative_slope_with_observed_difference_margin']=max(slope,half_slope)+abs(slope-half_slope)
            row['inexact_model_direction_only']=True
            cost=.5*float(r@r)
            noise=max(report['repeat_baseline_cost_error'],8*abs(float(np.spacing(cost))))
            row['actual_cost_noise_threshold']=noise
            fractions=sorted(set([.5**k for k in range(21)]+[probe,probe*.5]),reverse=True)
            for alpha in fractions:
                candidate=parameters+alpha*delta
                candidate[:24]=candidate[:24].astype(np.float32)
                rt,tt=program.cycles(candidate[None])
                new=.5*float(rt[0]@rt[0])
                row['checks'].append(dict(alpha=alpha,actual_cost_reduction=cost-new,
                    predicted_reduction=-alpha*float(r@mapped)-.5*alpha**2*float(mapped@mapped),
                    **summarize(program,candidate,rt[0],tt[0])))
                if cost-new>noise:
                    parameters,r,terminal=candidate,rt[0],tt[0]
                    accepted.append(parameters.copy())
                    row['accepted_alpha']=alpha
                    row['physical_weight_or_state_step_max']=alpha*amplitude
                    # Actual/predicted reductions are also preserved per check.
                    row['accepted_actual_reduction']=cost-new
                    break
            else:
                report['optimization_status']='no_actual_closed_loop_cycle_descent'
                break
            row['offline_native_ms']=(time.perf_counter()-tick)*1000
        else:
            report['optimization_status']='eight_bounded_joint_synthesis_steps_complete'
    except TimeoutError:
        report['optimization_status']='bounded_offline_budget_exhausted'
    finally:
        weights,raw=program.unpack(parameters[None]);weights,raw=weights[0],raw[0]
        report['accepted_joint_steps']=len(accepted)-1
        if r is not None:
            report['final_cycle']=summarize(program,parameters,r,terminal)
        report['floquet_caveat']='Derivative at an approximate moving reference is not proof of orbit stability; reported linearization_parameters may precede final accepted step.'
        if len(accepted)>1 and time.perf_counter()<deadline-.02:
            state=np.r_[0.,raw]
            for tick in range(720):
                if time.perf_counter()>deadline:
                    report['replay_status']='wall_budget_partial_replay'
                    break
                action=policy(state[None,1:],a,b,d,weights)[0]
                replaystates.append(state.copy());replayactions.append(action)
                following=program.advance(state[None],action[None])[0]
                rewards.append(float((following[0]-state[0])/.05-.1*action@action))
                state=following
                if not np.isfinite(state).all() or abs(state[9:]).max()>1e4:
                    report['replay_status']='nonfinite_or_extreme_velocity_collapse'
                    break
            else:
                report['replay_status']='720_uninterrupted_fixed_policy_decisions_complete'
            report['replay']=dict(decisions=len(rewards),initial_pace=float(np.mean(rewards[:48])),late_pace=float(np.mean(rewards[-120:])),
                total_pitch_turns=float((state[2]-raw[1])/(2*np.pi)),final_state=state.tolist(),
                saturation_fraction=float(np.mean(abs(np.asarray(replayactions))>=1-1e-7)))
        else:
            report['replay_status']='not_run_without_new_solution_or_remaining_budget'
        report['native_ms']=(time.perf_counter()-before)*1000
        np.savez_compressed(output.with_suffix('.npz'),motor_A=a,motor_B=b,damping_over_gear=d,weights=weights,
            initial_state=np.r_[0.,raw],initializer_state=initial,accepted_parameters=np.asarray(accepted),parameters=parameters,
            scale=scale,terminal_cycle_state=terminal,replay_states=np.asarray(replaystates),replay_commands=np.asarray(replayactions),
            rewards=np.asarray(rewards),**lastmodel)
        report['artifact_sha256']=hashlib.sha256(output.with_suffix('.npz').read_bytes()).hexdigest()
        report['wall_through_artifact_ms']=(time.perf_counter()-before)*1000
        output.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k!='steps'},indent=2))
        env.close()


if __name__=='__main__':
    main()

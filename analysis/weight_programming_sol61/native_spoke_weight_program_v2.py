"""Program fixed rotor weights using actual closed-loop directional descent.

Runtime uses only public raw17 observations, fixed A/B/D and24 harmonic
weights. Native closed-loop cycle sensitivities are computed offline; ridge
Gauss-Newton writes weights and actual policy rollouts accept them. No runtime
simulator, planner, optimizer, clock, neural finetuning or PPO launcher exists.
The artificial post-contact start remains distinct from ordinary-reset scores.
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


PERIOD=.3
SPEED=22.31043855945458


def policy(raw,a,b,d,weights):
    """Deployed circuit: only raw17 and42 frozen scalars; all math FP32."""
    raw=np.asarray(raw,dtype=np.float32)
    angle=raw[...,1]
    omega=raw[...,10]
    harmonic=np.stack((np.sin(angle),np.cos(angle),np.sin(np.float32(2)*angle),np.cos(np.float32(2)*angle)),axis=-1)
    return np.clip(a*omega[...,None]**np.float32(2)+b+d*raw[...,11:17]
        +np.einsum('...ij,...j->...i',weights,harmonic),np.float32(-1),np.float32(1)).astype(np.float32)


class CycleProgram:
    def __init__(self,model,initial,a,b,d,scale,deadline):
        self.model,self.data=model,mujoco.MjData(model)
        self.initial=initial.copy()
        self.a,self.b,self.d,self.scale=a,b,d,scale
        self.deadline=deadline
        self.target=initial[1:].copy()
        self.target[1]+=2*np.pi
        self.stride=SPEED*PERIOD
        self.calls=0

    def advance(self,states,actions):
        result,_=rollout(self.model,self.data,np.ascontiguousarray(states),
            np.ascontiguousarray(np.repeat(actions[:,None,:],5,axis=1)))
        self.calls+=len(states)*5
        return result.reshape(len(states),5,18)[:,-1]

    def cycles(self,weights):
        if time.perf_counter()>=self.deadline:
            raise TimeoutError('offline_cycle_budget_exhausted')
        states=np.repeat(self.initial[None],len(weights),axis=0)
        for _ in range(6):
            actions=policy(states[:,1:],self.a,self.b,self.d,weights)
            states=self.advance(states,actions)
        residual=np.column_stack(((states[:,1:]-self.target)/self.scale,
            ((states[:,0]-self.initial[0])-self.stride)/self.stride))
        return residual,states


def metrics(program,residual,terminal):
    return dict(cycle_residual_rms=float(np.sqrt(np.mean(residual**2))),
        normalized_terminal_state_rms=float(np.sqrt(np.mean(residual[:17]**2))),
        normalized_progress_error=float(residual[-1]),native_progress=float(terminal[0]-program.initial[0]),
        native_mean_speed=float((terminal[0]-program.initial[0])/PERIOD),
        pitch_rotation=float(terminal[2]-program.initial[2]),target_pitch_rotation=2*np.pi,
        terminal_state=terminal.tolist(),normalized_residual=residual.tolist())


def main():
    root=Path('benchmarks/weight_programming_sol61')
    source=root/'native_spoke_replay_v2.npz'
    scale_source=root/'orbit_new_branch_entry_v1.json'
    output=root/'native_spoke_weight_program_v2.json'
    contents=source.read_bytes()
    saved=np.load(io.BytesIO(contents))
    a,b,initial=(saved[k].copy() for k in ('motor_A','motor_B','initial_state'))
    scale=np.asarray(json.loads(scale_source.read_text())['bank']['scale'])
    env=gymnasium.make('HalfCheetah-v4')
    model=env.unwrapped.model
    before=time.perf_counter()
    deadline=before+.225
    d=(model.dof_damping[3:]/model.actuator_gear[:,0]).astype(np.float32)
    program=CycleProgram(model,initial,a,b,d,scale,before+.165)
    weights=np.zeros((6,4),np.float32)
    report=dict(protocol='Offline numerical fixed-weight programming from native closed-loop cycle equations; restored-state only, not reset score',
        source=str(source),source_sha256=hashlib.sha256(contents).hexdigest(),
        scale_source=str(scale_source),scale_sha256=hashlib.sha256(scale_source.read_bytes()).hexdigest(),
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),budget_ms=250,
        circuit_scalars=42,programmed_scalars=24,frozen_a=a.tolist(),frozen_b=b.tolist(),frozen_d=d.tolist(),
        runtime_inputs='Only current raw17 observation plus frozen42scalars; no future state/model/optimizer/phase clock',
        harmonics=[1,2],policy_dtype='float32',native_physics_dtype='float64',
        horizon_decisions=6,period_seconds=PERIOD,target_speed=SPEED,physical_weight_epsilon=.001,
        relative_column_scaled_ridge=.001,initial_state=initial.tolist(),steps=[],
        direction_guard='Actual cycle cost slopes at epsilon and epsilon/2 must remain negative even after adding their observed difference as a margin; vector model mismatch is logged, never a cutoff.',
        blas_environment={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})
    accepted=[weights.copy()]
    r=terminal=None
    states,actions,rewards=[],[],[]
    diagnostic_failed=False
    try:
        initialr,initialterminal=program.cycles(weights[None])
        r,terminal=initialr[0],initialterminal[0]
        report['initial']=metrics(program,r,terminal)
        for iteration in range(8):
            if time.perf_counter()>program.deadline-.012:
                report['optimization_status']='bounded_offline_budget_exhausted'
                break
            tick=time.perf_counter()
            perturb=.001*np.eye(24).reshape(24,6,4)
            packet=np.concatenate((weights[None],weights[None]+perturb,weights[None]-perturb)).astype(np.float32)
            outputs,terminals=program.cycles(packet)
            r,terminal=outputs[0],terminals[0]
            denominator=(packet[1:25]-packet[25:]).reshape(24,24).diagonal()
            j=((outputs[1:25]-outputs[25:])/denominator[:,None]).T
            norm=np.maximum(np.linalg.norm(j,axis=0),1e-10)
            scaled=j/norm
            h=scaled.T@scaled+.001*np.eye(24)
            delta=(-np.linalg.solve(h,scaled.T@r)/norm).reshape(6,4)
            mapped=j@delta.ravel()
            row=dict(index=iteration,checks=[],jacobian_column_norm=norm.tolist())
            report['steps'].append(row)
            epsilon=min(.01,1e-4/max(float(abs(delta).max()),1e-12))
            check,_=program.cycles((weights+epsilon*delta).astype(np.float32)[None])
            actual=(check[0]-r)/epsilon
            row['directional_probe_max_weight_step']=epsilon*float(abs(delta).max())
            row['directional_relative_error']=float(np.linalg.norm(actual-mapped)/max(np.linalg.norm(mapped),1e-12))
            half,_=program.cycles((weights+.5*epsilon*delta).astype(np.float32)[None])
            half_actual=(half[0]-r)/(.5*epsilon)
            slope=float(r@actual)
            half_slope=float(r@half_actual)
            uncertainty=abs(half_slope-slope)
            conservative_upper=max(slope,half_slope)+uncertainty
            row['actual_directional_cost_slope']=slope
            row['half_probe_directional_cost_slope']=half_slope
            row['observed_slope_halving_difference']=uncertainty
            row['negative_slope_with_observed_difference_margin']=conservative_upper
            row['linear_model_cost_slope']=float(r@mapped)
            if slope>=0 or half_slope>=0 or conservative_upper>=0:
                row['actual_directional_derivative']=actual.tolist()
                row['half_probe_directional_derivative']=half_actual.tolist()
                row['linear_directional_derivative']=mapped.tolist()
                report['optimization_status']='actual_direction_non_descent_or_halving_inconsistent'
                diagnostic_failed=True
                break
            cost=.5*float(r@r)
            for backtrack in range(25):
                alpha=.5**backtrack
                candidate=(weights+alpha*delta).astype(np.float32)
                rt,tt=program.cycles(candidate[None])
                newcost=.5*float(rt[0]@rt[0])
                row['checks'].append(dict(alpha=alpha,cost_reduction=cost-newcost,
                    predicted_reduction=-alpha*float(r@mapped)-.5*alpha**2*float(mapped@mapped),
                    **metrics(program,rt[0],tt[0])))
                if newcost<cost-1e-20:
                    weights,r,terminal=candidate,rt[0],tt[0]
                    accepted.append(weights.copy())
                    row['accepted_alpha']=alpha
                    row['accepted_weights']=weights.tolist()
                    break
            else:
                report['optimization_status']='no_actual_closed_loop_cycle_descent'
                break
            row['offline_native_ms']=(time.perf_counter()-tick)*1000
        else:
            report['optimization_status']='eight_bounded_weight_programming_steps_complete'
    except TimeoutError:
        report['optimization_status']='bounded_offline_budget_exhausted'
    finally:
        if r is not None:
            report['final_cycle']=metrics(program,r,terminal)
        report['accepted_weight_steps']=len(accepted)-1
        report['final_weights']=weights.tolist()
        # One uninterrupted replay of the written circuit, never a torque tape.
        if len(accepted)>1 and time.perf_counter()<deadline-.02:
            state=initial.copy()
            for tick in range(720):
                if time.perf_counter()>deadline:
                    report['replay_status']='native_replay_budget_partial'
                    break
                command=policy(state[None,1:],a,b,d,weights)[0]
                states.append(state.copy());actions.append(command)
                following=program.advance(state[None],command[None])[0]
                rewards.append(float((following[0]-state[0])/(5*model.opt.timestep)-.1*command@command))
                state=following
                if not np.isfinite(state).all() or abs(state[9:]).max()>1e4:
                    report['replay_status']='nonfinite_or_extreme_velocity_collapse'
                    break
            else:
                report['replay_status']='720_uninterrupted_native_decisions_completed'
            report['replay']=dict(decisions=len(rewards),initial_pace=float(np.mean(rewards[:48])),
                late_pace=float(np.mean(rewards[-120:])),native_final_state=state.tolist(),
                total_pitch_turns=float((state[2]-initial[2])/(2*np.pi)),
                saturation_fraction=float(np.mean(abs(np.asarray(actions))>=1-1e-7)))
        else:
            report['replay_status']='not_run_without_new_weights_or_budget'
        report['native_ms']=(time.perf_counter()-before)*1000
        np.savez_compressed(output.with_suffix('.npz'),motor_A=a,motor_B=b,damping_over_gear=d,weights=weights,
            accepted_weights=np.asarray(accepted),initial_state=initial,scale=scale,
            terminal_cycle_state=terminal if terminal is not None else np.empty(0),
            replay_states=np.asarray(states),replay_commands=np.asarray(actions),rewards=np.asarray(rewards))
        report['artifact_sha256']=hashlib.sha256(output.with_suffix('.npz').read_bytes()).hexdigest()
        report['wall_through_artifact_ms']=(time.perf_counter()-before)*1000
        output.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k!='steps'},indent=2))
        env.close()


if __name__=='__main__':
    main()

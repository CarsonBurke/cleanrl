"""Continue native decision closure with branch-local per-phase derivatives.

The source's final accepted damping update is inherited exactly. Twelve free
raw17 states and bounded held motor actions close native five-substep dynamics;
measured segment speed has its own linearized equality. Independent-segment
reward is diagnostic only: each interval begins at its own reference node.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import gymnasium
import numpy as np

from analysis.weight_programming_sol61.native_decision_cycle_v1 import (
    DecisionCycle as BaseDecisionCycle,TARGET_SPEED,SPEED_SCALE,equality_qp,summarize as base_summary)


class DecisionCycle(BaseDecisionCycle):
    def __init__(self,*args,phase_epsilon=None):
        super().__init__(*args)
        self.phase_epsilon=np.full(self.n,1e-6) if phase_epsilon is None else phase_epsilon.copy()

    def derivatives(self,point):
        self.check(.025)
        raw,tape=self.unpack(point)
        physical=np.column_stack((raw,tape))
        batch=physical[:,None]+self.phase_epsilon[:,None,None]*np.r_[np.eye(23),-np.eye(23)][None]
        batch[:,:,17:]=np.clip(batch[:,:,17:],-1,1)
        denom=(batch[:,:23]-batch[:,23:]).diagonal(axis1=1,axis2=2)
        output=self.advance(batch[:,:,:17].reshape(-1,17),batch[:,:,17:].reshape(-1,6))
        output=output.reshape(self.n,46,18)
        derivative=((output[:,:23]-output[:,23:])/denom[:,:,None]).transpose(0,2,1)
        a=derivative[:,1:,:17]*self.scale[None,None,:]/self.scale[None,:,None]
        b=derivative[:,1:,17:]/self.scale[None,:,None]
        j=np.zeros((self.n*17,len(point)))
        e=np.zeros((1,len(point)))
        for phase in range(self.n):
            rows=slice(phase*17,(phase+1)*17)
            j[rows,phase*17:(phase+1)*17]+=a[phase]
            nextphase=(phase+1)%self.n
            j[rows,nextphase*17:(nextphase+1)*17]-=np.eye(17)
            offset=self.n*17+phase*6
            j[rows,offset:offset+6]=b[phase]
            e[0,phase*17:(phase+1)*17]=derivative[phase,0,:17]*self.scale/(self.n*self.dt*SPEED_SCALE)
            e[0,offset:offset+6]=derivative[phase,0,17:]/(self.n*self.dt*SPEED_SCALE)
        return j,e,a,b


def summarize(cycle,point,r,c,speed):
    raw,tape=cycle.unpack(point)
    defect=r.reshape(-1,17)
    physical=defect*cycle.scale
    return dict(**base_summary(cycle,point,r,c,speed),
        position_defect_normalized_rms=float(np.sqrt(np.mean(defect[:,:8]**2))),
        velocity_defect_normalized_rms=float(np.sqrt(np.mean(defect[:,8:]**2))),
        position_defect_physical_rms=float(np.sqrt(np.mean(physical[:,:8]**2))),
        velocity_defect_physical_rms=float(np.sqrt(np.mean(physical[:,8:]**2))),
        independent_segment_reward_per_decision=float(speed-.1*np.mean(np.square(tape).sum(axis=1))))


def winding(cycle,point):
    raw,tape=cycle.unpack(point)
    pitch=raw[:,1]
    shortest=(np.roll(pitch,-1)-pitch+np.pi)%(2*np.pi)-np.pi
    following=cycle.advance(raw,tape)
    actual_dpitch=following[:,2]-pitch
    return dict(reference_shortest_increment_winding=float(shortest.sum()/(2*np.pi)),
        native_segment_total_pitch_turns=float(actual_dpitch.sum()/(2*np.pi)),
        pitch_range=[float(pitch.min()),float(pitch.max())],
        maximum_reference_shortest_pitch_increment=float(abs(shortest).max()),
        explicit_raw_node_wrap='last successor is first raw node, pitch residual modulo full 2pi')


def inherited_damping(metadata):
    if metadata['steps'] and 'accepted_alpha' not in metadata['steps'][-1]:
        pending=metadata['steps'][-1]
        return float(pending['damping']),dict(index=pending['index'],damping=pending['damping'],pending_unaccepted_row=True)
    accepted=[row for row in metadata['steps'] if 'accepted_alpha' in row]
    if not accepted:
        return float(metadata['initial_damping']),None
    last=accepted[-1]
    value=float(last['damping'])*(10 if last['accepted_alpha']<.25 else .3)
    return value,dict(index=last['index'],damping=last['damping'],accepted_alpha=last['accepted_alpha'])


def main():
    root=Path('benchmarks/weight_programming_sol61')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=root/'native_decision_cycle_v2.npz')
    parser.add_argument('--output',type=Path,default=root/'native_decision_cycle_v3.json')
    parser.add_argument('--iterations',type=int,default=20)
    args=parser.parse_args()
    if not 1<=args.iterations<=20:
        raise ValueError('At most20 accepted-step attempts in one250ms calculation')
    saved=np.load(args.source)
    meta=json.loads(args.source.with_suffix('.json').read_text())
    damping,previous=inherited_damping(meta)
    env=gymnasium.make('HalfCheetah-v4')
    before=time.perf_counter()
    cycle=DecisionCycle(env.unwrapped.model,saved['raw_nodes'],saved['tape'],saved['scale'],before+.225,
        phase_epsilon=saved['phase_epsilon'] if 'phase_epsilon' in saved else None)
    point=np.zeros(cycle.n*23)
    report=dict(protocol='Native decision-node closure continuation; independent-segment reward is not a forward/reset result',
        source=str(args.source),source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
        source_metadata_sha256=hashlib.sha256(args.source.with_suffix('.json').read_bytes()).hexdigest(),
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),budget_ms=250,
        max_iterations=args.iterations,initial_damping=damping,inherited_from_last_accepted=previous,
        target_speed=TARGET_SPEED,speed_normalization=SPEED_SCALE,free_raw_states=cycle.n*17,
        bounded_held_torques=int(cycle.tape.size),pose_priors_or_bounds=False,steps=[],
        score_protocol='Each native five-substep segment is restarted at its independent reference node; average native dx/dt minus actual .1 motor effort. This is not an uninterrupted trajectory or full episode.',
        blas_environment={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})
    r=c=None
    lastmodel={}
    penalty=1.
    try:
        r,c,speed=cycle.evaluate(point)
        report['initial']=summarize(cycle,point,r,c,speed)
        report['initial_winding']=winding(cycle,point)
        for iteration in range(args.iterations):
            cycle.check(.027)
            tick=time.perf_counter()
            row=dict(index=iteration,damping=damping,checks=[],derivative_attempts=[])
            report['steps'].append(row)
            derivative_ok=False
            for refinement in range(4):
                cycle.check(.020)
                j,e,a,b=cycle.derivatives(point)
                nominalraw,nominaltape=cycle.unpack(point)
                lastmodel=dict(model_a=a,model_b=b,model_defect=r.reshape(-1,17),
                    model_raw_nodes=nominalraw,model_tape=nominaltape,model_point=point.copy(),speed_jacobian=e,
                    model_phase_epsilon=cycle.phase_epsilon.copy())
                delta,dual,qp=equality_qp(j,r,e,c,nominaltape,damping)
                mapped,ec=j@delta,e@delta
                lastmodel.update(last_delta=delta,last_jdelta=mapped,last_speed_jdelta=ec)
                physical=delta[:cycle.n*17].reshape(cycle.n,17)*cycle.scale
                eps=min(1e-5,1e-7/max(float(abs(physical).max()),1e-12))
                rt,ct,_=cycle.evaluate(point+eps*delta)
                actual=(rt-r)/eps
                mismatch=actual-mapped
                relative=float(np.linalg.norm(mismatch)/max(np.linalg.norm(mapped),1e-12))
                speed_error=float(abs((ct-c)/eps-ec).max())
                phase_errors=np.linalg.norm(mismatch.reshape(cycle.n,17),axis=1)
                attempt=dict(refinement=refinement,phase_epsilon=cycle.phase_epsilon.tolist(),
                    probe_epsilon=eps,state_relative_error=relative,speed_absolute_error=speed_error,
                    phase_error_norm=phase_errors.tolist(),qp=qp)
                row['derivative_attempts'].append(attempt)
                row['qp']=qp
                row['directional_state_relative_error']=relative
                row['directional_speed_absolute_error']=speed_error
                if relative<=.01 and speed_error<=1e-4:
                    derivative_ok=True
                    break
                # Verify that the actual directional secant itself converges before
                # interpreting a component-Jacobian disagreement as refinable.
                rh,ch,_=cycle.evaluate(point+.5*eps*delta)
                half_actual=(rh-r)/(.5*eps)
                convergence=float(np.linalg.norm(half_actual-actual)/max(np.linalg.norm(half_actual),1e-12))
                speed_convergence=float(abs((ch-c)/(.5*eps)-(ct-c)/eps).max())
                attempt['tiny_direction_halving_relative_error']=convergence
                attempt['tiny_direction_halving_speed_error']=speed_convergence
                attempt['actual_directional_derivative']=actual.tolist()
                attempt['half_step_directional_derivative']=half_actual.tolist()
                if convergence>.01 or speed_convergence>1e-4:
                    report['status']='actual_tiny_direction_not_converged'
                    break
                phase=int(np.argmax(phase_errors))
                old=float(cycle.phase_epsilon[phase])
                if refinement>=3 or old<=1e-8*(1+1e-9):
                    report['status']='phase_fd_floor_or_refinement_limit'
                    break
                new=max(1e-8,old/10)
                attempt['refined_phase']=phase
                attempt['old_phase_epsilon'],attempt['new_phase_epsilon']=old,new
                cycle.phase_epsilon[phase]=new
            if not derivative_ok:
                report.setdefault('status','native_direction_validation_failed')
                break
            penalty=max(penalty,1.5*float(abs(dual).max()))
            oldcost=.5*float(r@r)
            oldmerit=oldcost+penalty*float(abs(c).sum())
            slope=float(r@mapped)-penalty*float(abs(c).sum())
            row['exact_penalty'],row['merit_slope']=penalty,slope
            if slope>=0:
                report['status']='non_descent_equality_direction'
                break
            for backtrack in range(25):
                cycle.check(.004)
                alpha=.5**backtrack
                candidate=point+alpha*delta
                rt,ct,st=cycle.evaluate(candidate)
                newcost=.5*float(rt@rt)
                newmerit=newcost+penalty*float(abs(ct).sum())
                row['checks'].append(dict(alpha=alpha,cost_reduction=oldcost-newcost,merit_reduction=oldmerit-newmerit,
                    predicted_cost_reduction=-alpha*float(r@mapped)-.5*alpha**2*float(mapped@mapped),
                    predicted_speed_error=float((c+alpha*ec)[0]),**summarize(cycle,candidate,rt,ct,st)))
                if newmerit<=oldmerit+1e-4*alpha*slope:
                    point,r,c,speed=candidate,rt,ct,st
                    damping*=10 if alpha<.25 else .3
                    row['accepted_alpha']=alpha
                    break
            else:
                report['status']='no_native_merit_descent'
                break
            row['native_ms']=(time.perf_counter()-tick)*1000
            if np.sqrt(np.mean(r**2))<1e-8 and abs(c[0])<1e-8:
                report['status']='native_decision_cycle_closed'
                break
        else:
            report['status']='bounded_steps_complete'
    except TimeoutError:
        report['status']='wall_budget_partial_calculation'
    finally:
        finalraw,finaltape=cycle.unpack(point)
        if r is not None:
            report['final']=summarize(cycle,point,r,c,speed)
            report['final_winding']=winding(cycle,point)
        report['next_damping']=damping
        report['phase_epsilon']=cycle.phase_epsilon.tolist()
        report['native_ms']=(time.perf_counter()-before)*1000
        np.savez_compressed(args.output.with_suffix('.npz'),raw_nodes=finalraw,tape=finaltape,scale=cycle.scale,
            decision_defect=r.reshape(-1,17) if r is not None else np.empty((0,17)),speed_error=c,point=point,
            phase_epsilon=cycle.phase_epsilon,**lastmodel)
        report['artifact_sha256']=hashlib.sha256(args.output.with_suffix('.npz').read_bytes()).hexdigest()
        report['wall_through_artifact_ms']=(time.perf_counter()-before)*1000
        args.output.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k!='steps'},indent=2))
        env.close()


if __name__=='__main__':
    main()

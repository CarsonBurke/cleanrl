"""Continue actual decision-node closure from a saved bounded Newton endpoint.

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
    DecisionCycle,TARGET_SPEED,SPEED_SCALE,equality_qp,summarize as base_summary)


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
    accepted=[row for row in metadata['steps'] if 'accepted_alpha' in row]
    if not accepted:
        return float(metadata['initial_damping']),None
    last=accepted[-1]
    value=float(last['damping'])*(10 if last['accepted_alpha']<.25 else .3)
    return value,dict(index=last['index'],damping=last['damping'],accepted_alpha=last['accepted_alpha'])


def main():
    root=Path('benchmarks/weight_programming_sol61')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=root/'native_decision_cycle_v1.npz')
    parser.add_argument('--output',type=Path,default=root/'native_decision_cycle_v2.json')
    parser.add_argument('--iterations',type=int,default=20)
    args=parser.parse_args()
    if not 1<=args.iterations<=20:
        raise ValueError('At most20 accepted-step attempts in one250ms calculation')
    saved=np.load(args.source)
    meta=json.loads(args.source.with_suffix('.json').read_text())
    damping,previous=inherited_damping(meta)
    env=gymnasium.make('HalfCheetah-v4')
    before=time.perf_counter()
    cycle=DecisionCycle(env.unwrapped.model,saved['raw_nodes'],saved['tape'],saved['scale'],before+.225)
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
            j,e,a,b=cycle.derivatives(point)
            nominalraw,nominaltape=cycle.unpack(point)
            lastmodel=dict(model_a=a,model_b=b,model_defect=r.reshape(-1,17),
                model_raw_nodes=nominalraw,model_tape=nominaltape,model_point=point.copy(),speed_jacobian=e)
            delta,dual,qp=equality_qp(j,r,e,c,nominaltape,damping)
            mapped,ec=j@delta,e@delta
            row=dict(index=iteration,damping=damping,qp=qp,checks=[])
            report['steps'].append(row)
            lastmodel.update(last_delta=delta,last_jdelta=mapped,last_speed_jdelta=ec)
            physical=delta[:cycle.n*17].reshape(cycle.n,17)*cycle.scale
            eps=min(1e-5,1e-7/max(float(abs(physical).max()),1e-12))
            rt,ct,_=cycle.evaluate(point+eps*delta)
            row['directional_state_relative_error']=float(np.linalg.norm((rt-r)/eps-mapped)/max(np.linalg.norm(mapped),1e-12))
            row['directional_speed_relative_error']=float(np.linalg.norm((ct-c)/eps-ec)/max(np.linalg.norm(ec),1e-10))
            row['directional_speed_absolute_error']=float(abs((ct-c)/eps-ec).max())
            if row['directional_state_relative_error']>.01 or row['directional_speed_absolute_error']>1e-4:
                report['status']='native_directional_validation_failed_no_damping_change'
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
        report['native_ms']=(time.perf_counter()-before)*1000
        np.savez_compressed(args.output.with_suffix('.npz'),raw_nodes=finalraw,tape=finaltape,scale=cycle.scale,
            decision_defect=r.reshape(-1,17) if r is not None else np.empty((0,17)),speed_error=c,point=point,**lastmodel)
        report['artifact_sha256']=hashlib.sha256(args.output.with_suffix('.npz').read_bytes()).hexdigest()
        report['wall_through_artifact_ms']=(time.perf_counter()-before)*1000
        args.output.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k!='steps'},indent=2))
        env.close()


if __name__=='__main__':
    main()
